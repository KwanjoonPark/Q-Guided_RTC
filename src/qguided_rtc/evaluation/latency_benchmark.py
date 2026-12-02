"""Controlled chunk-latency benchmark (EXP003 Experiment E): plain sampling vs RTC on identical inputs.

All variants run in one process on the same GPU, checkpoint and precision, on the same recorded observations (the
first observation of every task in the config's eval scope), with the same noise and the same previous chunk.
Timing is CUDA-synchronised around ``predict_action_chunk`` (the call the chunk scheduler times in rollouts), after a
warm-up, and the variant order is rotated per observation. Variants:
  base_inference_mode  plain sampling inside torch.inference_mode (what sync / naive / delayed-sync rollouts use)
  base_no_grad         plain sampling under no_grad outside inference_mode (the context guided sampling needs)
  rtc_identity         LeRobot v0.7.0 RTCProcessor (correction = weighted error, no network Jacobian)
  rtc_full             paper / official RTC (one VJP through the action expert per flow step)
  qgf                  QGF without RTC (critic forward + backward per flow step; latency_benchmark.qgf: checkpoint_dir,
                       weight; the task's critic is loaded per input)
  official_qgf         official QGF of the AGF repository (configs/method/official_qgf.yaml: the task's official critic,
                       the suite's weight; released loop over the 10 critic members)
  official_agf         official AGF (configs/method/official_agf.yaml: the task's official guidance network)
  hook_no_guidance     the sampling path of the guided variants without any guidance (LeRobot's RTC-enabled Euler loop with
                       our processor, no prefix, no_grad outside inference mode): the baseline that isolates guidance cost
  rtc_official_qgf     RTC-Identity + official QGF, both corrections added to the base velocity (EXP010)
  rtc_official_agf     RTC-Identity + official AGF (EXP010)
  rtc_official_qgf_da  as rtc_official_qgf with the hard mask and the delay-aligned window (EXP010 Phase C): the value
  rtc_official_agf_da  guidance acts on chunk indices [d, d + 10) instead of [0, 10)
latency_benchmark.collect_corrections: true makes the processor accumulate the correction statistics the EXP010 rollouts
record (inside the timed call, as in the rollouts); the default leaves the earlier experiments' benchmark unchanged.
For the official variants the guidance objects are loaded only while their variant is timed (peak memory per variant is
then its own), and every timed call also records the time spent inside the guidance (CUDA-synchronised around each
guided flow step): one guidance step = that time / guided steps. Chunk latency, guidance-step latency and the overhead
against base_inference_mode are three separate columns.
RTC uses method.rtc (beta, schedule), method.execution.horizon (s) and latency_benchmark.delay (d) of the config:
prefix = previous chunk[s:], inference_delay = d, guided region H - s.

Outputs, in a new run directory $QRTC_OUTPUT_ROOT/<EXP>/<benchmark>/latency_benchmark/seed_<s>/run_<id>/:
  latency.csv   one row per timed call (variant, task, repetition, ms)
  summary.json  per variant: latency stats, overhead vs base_inference_mode, NFE and VJP per chunk, peak GPU memory,
                prefix adherence, and the delay d = ceil(latency x control_hz) a real-time controller would see
  metadata.json, config_resolved.yaml (like every run)
Usage:  python -m qguided_rtc.evaluation.latency_benchmark --config configs/experiment/exp003_e_measured.yaml
        (set CUDA_VISIBLE_DEVICES / MUJOCO_EGL_DEVICE_ID with `python -m qguided_rtc.utils.egl --env-for-gpu <g>`)
"""

import argparse
import contextlib
import csv
import datetime as dt
import gc
import json
import os
import sys
import time
from pathlib import Path

import torch
import yaml

from qguided_rtc.evaluation.libero_eval import (_parse_lerobot_config, _stats, _to_plain, build_lerobot_eval_args,
                                                check_policy_expectations, collect_metadata, make_run_dir)  # fmt: skip
from qguided_rtc.execution.chunk_scheduler import delay_steps
from qguided_rtc.guidance.rtc import install_rtc
from qguided_rtc.utils.config import load_experiment_config

VARIANTS = ("base_inference_mode", "base_no_grad", "rtc_identity", "rtc_full")
OFFICIAL = {"official_qgf": "qgf", "official_agf": "agf"}  # variant (= method config name) -> mode of guidance.agf_official
COMBINED = {"rtc_official_qgf": "official_qgf", "rtc_official_agf": "official_agf",  # RTC-Identity + official guidance
            "rtc_official_qgf_da": "official_qgf", "rtc_official_agf_da": "official_agf"}  # + hard mask, delay-aligned window
GUIDED = ("qgf", *OFFICIAL, *COMBINED)  # value guidance through the Euler-loop hook
HOOKED = ("qgf", *OFFICIAL, "hook_no_guidance")  # sampled through the hook without an RTC prefix
LOGGED = (*OFFICIAL, *COMBINED)  # the official adapter times its own guidance calls


def official_guidance(config: str, overrides: list[str], variant: str, suite: str, task_id: int):
    """The guidance object the rollouts use for this task: official checkpoints, the method config's suite weight."""
    from qguided_rtc.guidance import agf_official as official

    method = COMBINED.get(variant, variant)
    g = load_experiment_config(config, overrides, groups={"method": method})["method"]["guidance"]
    mode = OFFICIAL[method]
    critic, net = official.load_official(suite, task_id, m=g.get("m") if mode == "agf" else None, device="cuda")
    return official.OfficialAGFGuidance(mode, float(g["weights"][suite]), critic, net, horizon=int(g["horizon"]), qgf_max_norm=g["qgf_max_norm"])


def to_policy_batch(observation, env, env_pre, pre):
    """Same observation path as lerobot_eval.rollout()."""
    from lerobot.envs.utils import prepare_canonical_observation, preprocess_observation

    prepare = prepare_canonical_observation if env.metadata.get("canonical_observations", False) else preprocess_observation
    obs = prepare(observation)
    obs["task"] = list(env.call("task_description"))
    return pre(env_pre(obs))


def build_policy(lerobot_cfg):
    """(policy, preprocessor, postprocessor, env_preprocessor, env_postprocessor), built like lerobot_eval.eval_main."""
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.policies.factory import make_policy, make_pre_post_processors

    torch.manual_seed(lerobot_cfg.seed)
    env_pre, env_post = make_env_pre_post_processors(env_cfg=lerobot_cfg.env, policy_cfg=lerobot_cfg.policy)
    policy = make_policy(cfg=lerobot_cfg.policy, env_cfg=lerobot_cfg.env, rename_map=lerobot_cfg.rename_map)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy_cfg=lerobot_cfg.policy,
        pretrained_path=lerobot_cfg.policy.pretrained_path,
        pretrained_revision=lerobot_cfg.policy.pretrained_revision,
        preprocessor_overrides={
            "device_processor": {"device": str(policy.config.device)},
            "rename_observations_processor": {"rename_map": lerobot_cfg.rename_map},
        },
    )
    return policy, pre, post, env_pre, env_post


@contextlib.contextmanager
def sampling_context(variant: str):
    if variant == "base_inference_mode":
        with torch.inference_mode():
            yield
    else:
        with torch.inference_mode(False), torch.no_grad():
            yield


def set_variant(policy, variant: str, rtc: dict, guided_horizon: int, guidance=None, collect: bool = False):
    """base_*: plain sampling; rtc_<jacobian>: RTC; qgf / official_*: guidance without RTC (hook carrier + `guidance`);
    rtc_official_*: RTC-Identity with the guidance added."""
    if variant.startswith("base"):
        policy.config.rtc_config = None
        policy.init_rtc_processor()
        return None
    jacobian = "identity" if (variant in HOOKED or variant in COMBINED) else variant.removeprefix("rtc_")
    proc = install_rtc(policy, max_guidance_weight=float(rtc.get("max_guidance_weight", 5.0)),
                       schedule=rtc.get("schedule", "exp"), execution_horizon=guided_horizon, jacobian=jacobian)  # fmt: skip
    proc.extra_guidance = guidance if variant in GUIDED else None
    proc.collect = collect
    if variant.endswith("_da"):
        proc.hard_mask, proc.value_window = True, "delay_aligned"
    return proc


def timed_chunk(policy, batch, noise, variant: str, prefix, d: int, guidance=None, proc=None) -> tuple[torch.Tensor, float]:
    kwargs = {} if variant.startswith("base") or variant in HOOKED else {"inference_delay": d, "prev_chunk_left_over": prefix,
                                                             "execution_horizon": prefix.shape[1]}  # fmt: skip
    with sampling_context(variant):
        torch.cuda.synchronize()
        if proc is not None:
            proc.begin_chunk()  # as the chunk scheduler does before every timed chunk
        start = time.perf_counter()
        if variant in GUIDED:
            guidance.begin_chunk(batch)  # critic image encoding is part of the guidance cost
        actions = policy.predict_action_chunk(dict(batch), noise=noise.clone(), **kwargs)
        torch.cuda.synchronize()
    return actions, (time.perf_counter() - start) * 1e3


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--config", required=True)
    cli.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = cli.parse_args(argv)
    cfg = load_experiment_config(args.config, args.set)
    bench, execution, rtc = cfg["latency_benchmark"], cfg["method"]["execution"], cfg["method"]["rtc"]
    variants = list(bench.get("variants") or VARIANTS)
    chunk_size, s, d, hz = cfg["policy"]["expected"]["chunk_size"], execution["horizon"], bench["delay"], execution["control_hz"]
    cfg["method"] = {**cfg["method"], "name": "latency_benchmark"}  # run directory .../latency_benchmark/seed_<s>/
    run_id, run_dir = make_run_dir(cfg)
    metadata = collect_metadata(cfg, run_id, dt.datetime.now().astimezone().isoformat())
    metadata["command"] = [sys.executable, "-m", "qguided_rtc.evaluation.latency_benchmark", *sys.argv[1:]]
    (run_dir / "metadata.json").write_text(json.dumps(_to_plain(metadata), indent=2))
    try:
        from lerobot.envs.factory import make_env
        from lerobot.utils.import_utils import register_third_party_plugins

        register_third_party_plugins()
        lerobot_args = build_lerobot_eval_args(cfg, run_dir)
        lerobot_cfg = _parse_lerobot_config(lerobot_args)
        checked = check_policy_expectations(cfg, lerobot_cfg)
        (run_dir / "config_resolved.yaml").write_text(yaml.safe_dump(_to_plain(
            {"experiment": cfg, "lerobot_eval_command": ["lerobot-eval", *lerobot_args], "checked_policy_fields": checked}),
            sort_keys=False))  # fmt: skip
        policy, pre, _, env_pre, _ = build_policy(lerobot_cfg)
        policy.requires_grad_(False)
        inputs = []  # (suite, task_id, batch): first observation of each task, init state 0
        for suite, tasks in make_env(lerobot_cfg.env, n_envs=1, use_async_envs=False).items():
            for task_id, env in tasks.items():
                obs, _ = env.reset(seed=[cfg["seed"]])
                inputs.append((suite, int(task_id), to_policy_batch(obs, env, env_pre, pre)))
                env.close()
        param = next(policy.parameters())
        rows, per_input = [], []
        for k, (suite, task_id, batch) in enumerate(inputs):
            g = torch.Generator().manual_seed(cfg["seed"] + k)
            noise_prev = torch.randn(1, chunk_size, policy.config.max_action_dim, generator=g)
            noise = torch.randn(1, chunk_size, policy.config.max_action_dim, generator=g)
            set_variant(policy, "base_inference_mode", rtc, chunk_size - s)
            prev, _ = timed_chunk(policy, batch, noise_prev, "base_inference_mode", None, d)
            prefix = prev[:, s:].clone()  # unexecuted rest of the previous chunk when the request is made at index s
            guidance = None
            if "qgf" in variants:
                from qguided_rtc.critics.model import load_critic
                from qguided_rtc.guidance.qgf import QGFGuidance

                q = bench["qgf"]
                critic = load_critic(Path(q["checkpoint_dir"]) / f"{suite}_{task_id}" / "critic.pt", device="cuda")
                guidance = QGFGuidance(critic, float(q["weight"]))
            qgf_guidance = guidance
            for variant in variants[k % len(variants):] + variants[: k % len(variants)]:
                guidance = official_guidance(args.config, args.set, variant, suite, task_id) if variant in LOGGED else qgf_guidance
                proc = set_variant(policy, variant, rtc, chunk_size - s, guidance, bool(bench.get("collect_corrections", False)))
                for _ in range(bench["n_warmup"]):
                    timed_chunk(policy, batch, noise, variant, prefix, d, guidance, proc)
                calls0 = (proc.denoiser_calls, proc.vjp_calls) if proc else (0, 0)
                critic0 = guidance.critic_calls if guidance is not None else 0
                torch.cuda.synchronize()
                allocated_before = torch.cuda.memory_allocated()  # policy weights + this variant's guidance networks
                torch.cuda.reset_peak_memory_stats()
                for rep in range(bench["n_timed"]):
                    actions, ms = timed_chunk(policy, batch, noise, variant, prefix, d, guidance, proc)
                    log = guidance.end_chunk() if variant in LOGGED else {}
                    rows.append({"variant": variant, "suite": suite, "task_id": task_id, "rep": rep, "chunk_ms": ms,
                                 "guidance_ms": log.get("critic_ms"), "guidance_steps": log.get("guided_steps")})  # fmt: skip
                err = (actions[0, : chunk_size - s].float() - prefix[0].float()).norm(dim=-1)
                per_input.append({
                    "variant": variant, "suite": suite, "task_id": task_id,
                    "peak_mem_allocated_gb": torch.cuda.max_memory_allocated() / 1e9,
                    "nfe_per_chunk": (proc.denoiser_calls - calls0[0]) / bench["n_timed"] if proc else policy.config.num_steps,
                    "vjp_per_chunk": (proc.vjp_calls - calls0[1]) / bench["n_timed"] if proc else 0,
                    "frozen_prefix_error": float(err[:d].mean()), "overlap_error": float(err[d:].mean()),
                    "finite": bool(torch.isfinite(actions).all()),
                    "critic_calls_per_chunk": (guidance.critic_calls - critic0) / bench["n_timed"] if variant in GUIDED else 0,
                    "allocated_before_gb": allocated_before / 1e9,
                })  # fmt: skip
                if variant in LOGGED:  # free this variant's networks before the next variant is measured
                    proc.extra_guidance = None
                    set_variant(policy, "base_inference_mode", rtc, chunk_size - s)
                    del guidance, proc
                    gc.collect()
                    torch.cuda.empty_cache()
            guidance = qgf_guidance
        set_variant(policy, "base_inference_mode", rtc, chunk_size - s)
        with open(run_dir / "latency.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        base_mean = _stats([r["chunk_ms"] for r in rows if r["variant"] == "base_inference_mode"])["mean"]
        summary = {"settings": {
            "gpu": torch.cuda.get_device_name(), "devices": metadata["system"].get("devices"), "dtype": str(param.dtype),
            "chunk_size": chunk_size, "num_flow_steps": policy.config.num_steps, "execution_horizon_s": s,
            "inference_delay_d": d, "guided_region_H_minus_s": chunk_size - s, "control_hz": hz,
            "max_guidance_weight": rtc.get("max_guidance_weight"), "schedule": rtc.get("schedule"),
            "n_inputs": len(inputs), "n_warmup": bench["n_warmup"], "n_timed_per_input": bench["n_timed"],
            "inputs": [f"{suite}/{task_id}" for suite, task_id, _ in inputs], "variant_order": "rotated per input",
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }, "variants": {}}  # fmt: skip
        for variant in variants:
            lat = _stats([r["chunk_ms"] for r in rows if r["variant"] == variant])
            info = [p for p in per_input if p["variant"] == variant]
            summary["variants"][variant] = {
                "chunk_latency_ms": lat,
                "overhead_vs_base_ms": lat["mean"] - base_mean if base_mean is not None else None,
                "overhead_vs_base_ratio": lat["mean"] / base_mean if base_mean else None,
                "nfe_per_chunk": max(p["nfe_per_chunk"] for p in info), "vjp_per_chunk": max(p["vjp_per_chunk"] for p in info),
                "critic_calls_per_chunk": max(p["critic_calls_per_chunk"] for p in info),
                "peak_mem_allocated_gb": max(p["peak_mem_allocated_gb"] for p in info),
                "allocated_before_gb": max(p["allocated_before_gb"] for p in info),
                "guidance_ms_per_chunk": _stats([r["guidance_ms"] for r in rows if r["variant"] == variant and r["guidance_ms"] is not None]),
                "guidance_step_ms": _stats([r["guidance_ms"] / r["guidance_steps"] for r in rows if r["variant"] == variant and r["guidance_steps"]]),
                "frozen_prefix_error_mean": sum(p["frozen_prefix_error"] for p in info) / len(info),
                "overlap_error_mean": sum(p["overlap_error"] for p in info) / len(info),
                "all_finite": all(p["finite"] for p in info),
                "implied_delay_steps_mean": delay_steps(lat["mean"], hz), "implied_delay_steps_p95": delay_steps(lat["p95"], hz),
                "fits_rtc_constraint_p95": delay_steps(lat["p95"], hz) <= min(s, chunk_size - s),
            }  # fmt: skip
        summary["per_input"] = per_input
        (run_dir / "summary.json").write_text(json.dumps(_to_plain(summary), indent=2))
        metadata["status"] = "completed"
        for v, r in summary["variants"].items():
            lat = r["chunk_latency_ms"]
            print(f"[latency] {v:20s} mean {lat['mean']:7.1f} ms  p95 {lat['p95']:7.1f} ms  x{r['overhead_vs_base_ratio']:.2f}"
                  f"  NFE {r['nfe_per_chunk']:.0f} VJP {r['vjp_per_chunk']:.0f}  peak {r['peak_mem_allocated_gb']:.2f} GB"
                  f"  d@{hz}Hz {r['implied_delay_steps_mean']}/{r['implied_delay_steps_p95']} (p95)", flush=True)
        print(f"[latency] -> {run_dir}", flush=True)
    except BaseException as exc:
        metadata["status"], metadata["error"] = "failed", repr(exc)
        raise
    finally:
        metadata["end_time"] = dt.datetime.now().astimezone().isoformat()
        (run_dir / "metadata.json").write_text(json.dumps(_to_plain(metadata), indent=2))


if __name__ == "__main__":
    main()
