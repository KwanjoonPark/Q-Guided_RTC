"""EXP010 pre-flight: RTC-Identity + official value guidance on the real model, one chunk per representative task.

Inputs: the first observation of task 0 of each suite (as the latency benchmark builds it), a fixed noise per input, and
as RTC prefix the rest of a plain chunk sampled from another noise (prefix = chunk[s:], inference delay d).

  shipped        our processor with statistics collection = LeRobot's RTCProcessor as shipped, bit for bit
  weight 0       RTC + QGF / AGF at weight 0 = RTC alone;  QGF / AGF at weight 0 without prefix = plain sampling
  rtc 0          RTC with max_guidance_weight 1e-30 (LeRobot's config rejects 0; the RTC term is then below float
                 resolution) + value guidance = value guidance without a prefix (naive async + guidance)
  sum rule       at every flow step of a combined chunk, recomputed independently on the same x_t: base velocity v,
                 LeRobot's RTC result r, the official guidance term g(x_t, v):  combined velocity = r + g(x_t, v)
  sign           the RTC term moves the chunk towards the prefix (frozen-prefix error falls), the value term raises the
                 official critic value against the same chunk without it
  region         the value term is zero outside chunk indices 0-9 x action dims 0-6 (padding dims 7-31 untouched)
  first chunk    without a prefix the value term acts in all 10 flow steps
  by index       |chunk with value guidance - chunk without| per chunk index, without and with the RTC prefix: what the
                 guidance changes on the indices it does not act on directly (informative)
Usage: source scripts/setup/env.sh; eval "$(python -m qguided_rtc.utils.egl --env-for-gpu <gpu>)"
       python scripts/evaluation/verify_exp010_integration.py --config configs/experiment/exp010_phase_b.yaml --out <json>
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from lerobot.policies.rtc.modeling_rtc import RTCProcessor

from qguided_rtc.evaluation.latency_benchmark import build_policy, official_guidance, to_policy_batch
from qguided_rtc.evaluation.libero_eval import _parse_lerobot_config, build_lerobot_eval_args, check_policy_expectations
from qguided_rtc.guidance import agf_official as A
from qguided_rtc.guidance.rtc import install_rtc
from qguided_rtc.utils.config import load_experiment_config

MODES = {"qgf": "official_qgf", "agf": "official_agf"}
RTC_OFF = 1e-30  # max_guidance_weight that switches the RTC correction off (RTCConfig requires a positive value)
GROUPS = {"0-9 (guided)": (0, 10), "10-17": (10, 18), "18-27 (executed at s=10, d=18)": (18, 28), "28-49": (28, 50)}


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--config", required=True)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--horizon", type=int, default=10, help="s: the prefix is the previous chunk from index s")
    cli.add_argument("--delay", type=int, default=18, help="d: inference delay passed to RTC")
    args = cli.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists (outputs are never overwritten)")
    overrides = ["eval.task_ids=[0]"]
    cfg = load_experiment_config(args.config, overrides)
    rtc = load_experiment_config(args.config, overrides, groups={"method": "rtc_identity"})["method"]["rtc"]
    s, d, H = args.horizon, args.delay, cfg["policy"]["expected"]["chunk_size"]

    from lerobot.envs.factory import make_env
    from lerobot.utils.import_utils import register_third_party_plugins

    register_third_party_plugins()
    lerobot_cfg = _parse_lerobot_config(build_lerobot_eval_args(cfg, args.out.parent))
    check_policy_expectations(cfg, lerobot_cfg)
    policy, pre, _, env_pre, _ = build_policy(lerobot_cfg)
    policy.requires_grad_(False)
    inputs = []
    for suite, tasks in make_env(lerobot_cfg.env, n_envs=1, use_async_envs=False).items():
        for task_id, env in tasks.items():
            obs, _ = env.reset(seed=[cfg["seed"]])
            inputs.append((suite, int(task_id), to_policy_batch(obs, env, env_pre, pre)))
            env.close()

    def install(beta: float, guidance=None, collect: bool = False):
        proc = install_rtc(policy, max_guidance_weight=beta, schedule=rtc["schedule"], execution_horizon=H - s, jacobian="identity")
        proc.extra_guidance, proc.collect = guidance, collect
        return proc

    def sample(batch, noise, proc=None, prefix=None, guidance=None):
        kwargs = {} if prefix is None else {"inference_delay": d, "prev_chunk_left_over": prefix, "execution_horizon": prefix.shape[1]}
        with torch.inference_mode(False), torch.no_grad():
            if proc is not None:
                proc.begin_chunk()
            if guidance is not None:
                guidance.begin_chunk(batch)
            chunk = policy.predict_action_chunk(dict(batch), noise=noise.clone(), **kwargs)
        return chunk.float()

    def plain(batch, noise):  # the Vanilla arms: no processor, inference mode
        policy.config.rtc_config = None
        policy.init_rtc_processor()
        with torch.inference_mode():
            return policy.predict_action_chunk(dict(batch), noise=noise.clone()).float().clone()

    beta = float(rtc["max_guidance_weight"])
    rows = []
    for k, (suite, task_id, batch) in enumerate(inputs):
        g = torch.Generator().manual_seed(cfg["seed"] + k)
        noise_prev = torch.randn(1, H, policy.config.max_action_dim, generator=g)
        noise = torch.randn(1, H, policy.config.max_action_dim, generator=g)
        vanilla = plain(batch, noise)
        prefix = plain(batch, noise_prev)[:, s:].clone()
        row: dict = {"suite": suite, "task_id": task_id, "horizon": s, "delay": d, "prefix_len": int(prefix.shape[1])}

        shipped = sample(batch, noise, install(beta), prefix)  # RTC alone: LeRobot's processor, nothing collected
        proc = install(beta, collect=True)
        collected = sample(batch, noise, proc, prefix)
        stats = proc.end_chunk()
        row["rtc_collect_vs_shipped_max_abs_diff"] = float((collected - shipped).abs().max())
        row["rtc_alone_corr_norm"], row["rtc_alone_velocity_ratio"] = stats["rtc_corr_norm"], stats["rtc_velocity_ratio"]
        row["rtc_changes_the_chunk"] = float((shipped - vanilla).abs().max())
        frozen = lambda c: float((c[0, :d, :7] - prefix[0, :d, :7]).norm(dim=-1).mean())  # noqa: E731
        row["frozen_prefix_error_vanilla"], row["frozen_prefix_error_rtc"] = frozen(vanilla), frozen(shipped)

        for mode, method in MODES.items():
            guide = official_guidance(args.config, overrides, method, suite, task_id)
            weight = guide.weight
            # --- without a prefix (first chunk / naive async / delayed sync)
            proc = install(beta, guide, collect=True)
            value_only = sample(batch, noise, proc, None, guide)
            log, stats = guide.end_chunk(), proc.end_chunk()
            row[f"{mode}_weight"] = weight
            row[f"{mode}_first_chunk_guided_steps"] = log["guided_steps"]
            row[f"{mode}_value_outside_region_max"] = stats["value_corr_outside_max"]
            row[f"{mode}_value_changes_the_chunk"] = float((value_only - vanilla).abs().max())
            row[f"{mode}_value_velocity_ratio"] = stats["value_velocity_ratio_region"]
            delta = (value_only - vanilla)[0, :, :7].norm(dim=-1).cpu().numpy()
            row[f"{mode}_delta_by_index_no_prefix"] = {name: float(delta[a:b].mean()) for name, (a, b) in GROUPS.items()}
            # --- RTC + value guidance, with an independent recomputation of every flow step
            reference = A.OfficialAGFGuidance(mode, weight, guide.critic, guide.net, horizon=guide.horizon, qgf_max_norm=guide.max_norm)
            reference.begin_chunk(batch)
            shipped_proc = RTCProcessor(policy.config.rtc_config)
            proc = install(beta, guide, collect=True)
            real, errors = proc.denoise_step, []

            def spy(x_t, prev_chunk_left_over, inference_delay, time, original_denoise_step_partial, execution_horizon=None,
                    real=real, shipped_proc=shipped_proc, reference=reference, errors=errors):  # fmt: skip
                out = real(x_t, prev_chunk_left_over, inference_delay, time, original_denoise_step_partial, execution_horizon)
                v = original_denoise_step_partial(x_t)
                r = shipped_proc.denoise_step(x_t, prev_chunk_left_over, inference_delay, time, original_denoise_step_partial, execution_horizon)
                value = reference(x_t=x_t.detach(), v_t=v.detach(), time=time)
                errors.append({"sum": float((out - (r + value)).abs().max()), "scale": float(out.abs().max()),
                               "rtc": float((r - v)[0, :, :7].norm()), "value": float(value[0, :10, :7].norm())})  # fmt: skip
                return out

            proc.denoise_step = spy
            combined = sample(batch, noise, proc, prefix, guide)
            del proc.denoise_step
            log, stats = guide.end_chunk(), proc.end_chunk()
            row[f"{mode}_sum_rule_steps"] = len(errors)
            row[f"{mode}_sum_rule_max_abs_error"] = max(e["sum"] for e in errors)
            row[f"{mode}_combined_guided_steps"] = log["guided_steps"]
            row[f"{mode}_combined_rtc_corr_norm"], row[f"{mode}_combined_value_corr_norm"] = stats["rtc_corr_norm_region"], stats["value_corr_norm"]
            row[f"{mode}_rtc_value_cosine"], row[f"{mode}_rtc_value_disp_cosine"] = stats["rtc_value_cosine"], stats["disp_cosine"]
            row[f"{mode}_net_over_value_disp"] = float(stats["net_disp_by_index"].sum() / stats["value_disp_by_index"].sum())
            row[f"{mode}_frozen_prefix_error_combined"] = frozen(combined)
            guide.begin_chunk(batch)
            q = lambda c: float(guide.q_value(c.to(next(policy.parameters()).device)).mean())  # noqa: E731
            row[f"{mode}_q_rtc"], row[f"{mode}_q_combined"], row[f"{mode}_q_vanilla"], row[f"{mode}_q_value_only"] = q(shipped), q(combined), q(vanilla), q(value_only)
            delta = (combined - shipped)[0, :, :7].norm(dim=-1).cpu().numpy()
            row[f"{mode}_delta_by_index_with_prefix"] = {name: float(delta[a:b].mean()) for name, (a, b) in GROUPS.items()}
            # --- weight 0, and RTC switched off by beta = 0
            guide.weight = 0.0
            row[f"{mode}_w0_rtc_vs_shipped_max_abs_diff"] = float((sample(batch, noise, install(beta, guide, True), prefix, guide) - shipped).abs().max())
            row[f"{mode}_w0_vs_plain_max_abs_diff"] = float((sample(batch, noise, install(beta, guide, True), None, guide) - vanilla).abs().max())
            guide.weight = weight
            row[f"{mode}_rtc0_vs_value_only_max_abs_diff"] = float((sample(batch, noise, install(RTC_OFF, guide, True), prefix, guide) - value_only).abs().max())
            del guide, reference
            torch.cuda.empty_cache()
        rows.append(row)
        print(f"[exp010] {suite}/{task_id}: sum-rule error qgf {row['qgf_sum_rule_max_abs_error']:.2e} agf {row['agf_sum_rule_max_abs_error']:.2e}; "
              f"cos(rtc, value) qgf {row['qgf_rtc_value_cosine']:+.3f} agf {row['agf_rtc_value_cosine']:+.3f}", flush=True)

    every = lambda f: all(f(r) for r in rows)  # noqa: E731
    checks = {
        "collecting_statistics_keeps_rtc_bit_identical": every(lambda r: r["rtc_collect_vs_shipped_max_abs_diff"] == 0.0),
        "weight_zero_with_rtc_equals_rtc_bitwise": every(lambda r: r["qgf_w0_rtc_vs_shipped_max_abs_diff"] == 0.0 and r["agf_w0_rtc_vs_shipped_max_abs_diff"] == 0.0),
        "weight_zero_without_prefix_equals_plain_bitwise": every(lambda r: r["qgf_w0_vs_plain_max_abs_diff"] == 0.0 and r["agf_w0_vs_plain_max_abs_diff"] == 0.0),
        "rtc_beta_zero_plus_value_equals_value_only_bitwise": every(lambda r: r["qgf_rtc0_vs_value_only_max_abs_diff"] == 0.0 and r["agf_rtc0_vs_value_only_max_abs_diff"] == 0.0),
        "sum_rule_holds_at_every_flow_step": every(lambda r: r["qgf_sum_rule_steps"] == 10 == r["agf_sum_rule_steps"]
                                                   and max(r["qgf_sum_rule_max_abs_error"], r["agf_sum_rule_max_abs_error"]) <= 1e-5),
        "value_term_is_zero_outside_the_guided_region": every(lambda r: r["qgf_value_outside_region_max"] == 0.0 and r["agf_value_outside_region_max"] == 0.0),
        "first_chunk_value_guidance_acts_in_all_flow_steps": every(lambda r: r["qgf_first_chunk_guided_steps"] == 10 == r["agf_first_chunk_guided_steps"]
                                                                   and min(r["qgf_value_changes_the_chunk"], r["agf_value_changes_the_chunk"]) > 0),
        "combined_chunks_are_guided_in_all_flow_steps": every(lambda r: r["qgf_combined_guided_steps"] == 10 == r["agf_combined_guided_steps"]),
        "rtc_term_moves_the_chunk_towards_the_prefix": every(lambda r: r["frozen_prefix_error_rtc"] < r["frozen_prefix_error_vanilla"]
                                                             and max(r["qgf_frozen_prefix_error_combined"], r["agf_frozen_prefix_error_combined"]) < r["frozen_prefix_error_vanilla"]),
    }  # fmt: skip
    informative = {
        "q_gain_of_value_guidance_without_prefix": {m: [r[f"{m}_q_value_only"] - r[f"{m}_q_vanilla"] for r in rows] for m in MODES},
        "q_gain_of_value_guidance_with_rtc": {m: [r[f"{m}_q_combined"] - r[f"{m}_q_rtc"] for r in rows] for m in MODES},
        "rtc_value_cosine": {m: [r[f"{m}_rtc_value_cosine"] for r in rows] for m in MODES},
        "net_over_value_displacement_on_guided_region": {m: [r[f"{m}_net_over_value_disp"] for r in rows] for m in MODES},
        "delta_by_index_no_prefix_mean": {m: {name: float(np.mean([r[f"{m}_delta_by_index_no_prefix"][name] for r in rows])) for name in GROUPS} for m in MODES},
        "delta_by_index_with_prefix_mean": {m: {name: float(np.mean([r[f"{m}_delta_by_index_with_prefix"][name] for r in rows])) for name in GROUPS} for m in MODES},
    }  # fmt: skip
    report = {"config": args.config, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "horizon": s, "delay": d,
              "rtc": {"max_guidance_weight": beta, "schedule": rtc["schedule"], "jacobian": "identity"},
              "passed": all(checks.values()), "checks": checks, "informative": informative, "rows": rows}  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"passed": report["passed"], "checks": checks, "informative": informative}, indent=2))
    if not report["passed"]:
        raise SystemExit("[exp010] integration checks failed")


if __name__ == "__main__":
    main()
