"""EXP011 pre-flight: what RTC's max guidance weight (beta) does, on the real model, one chunk per input and geometry.

Inputs: the first observation of task 0 of each suite (as the latency benchmark builds it), a fixed noise per input, and
as RTC prefix the rest of a plain chunk sampled from another noise. Geometries (request index r, prefix = chunk[r:],
delay estimate d), all with the exponential mask and the identity Jacobian:
  exp010   r = 10, d = 18   EXP010's pre-flight input: beta = 5 must reproduce its recorded numbers
  s10      r = 20, d = 20   the main runs at s = 10 (d > s: a chunk starts at its index d, the next request is made there)
  s25      r = 25, d = 20   the main runs at s = 25

  shipped        beta = 5 with statistics and per-step recording = LeRobot's RTCProcessor as shipped: every flow-step
                 velocity and the chunk, bit for bit
  exp010         beta = 5 reproduces the numbers of EXP010's pre-flight (outputs/EXP010/verification/integration_checks.json).
                 A check between two runs on one machine: floating point differs between GPUs. It is skipped (null in
                 the report) with --skip-exp010-reference or when that file does not exist
  beta 0         beta = 0 (set on the config object; LeRobot's RTCConfig rejects 0 at construction) and beta = 1e-30
                 (what a config file can ask for): every flow-step velocity equals the base velocity exactly, and the
                 chunk is the one plain sampling (naive async's path) gives from the same input and noise, bit for bit
  weights        for beta = 1, 3, 5, 10: the weight LeRobot applied in every flow step (recorded through its own
                 tracking call) = min(beta, ((1 - tau)^2 + tau^2) / (tau (1 - tau))), tau = 1 - time; the number of
                 steps in which beta is the weight = 10, 5, 3, 1 of 10
  bound          beta is an upper bound, not a factor: every flow-step velocity recomputed independently on the same x_t
                 equals v_base - weight x mask x (prefix - x1); and on one and the same x_t the correction at beta'
                 relative to beta = 5 is min(beta', free) / min(5, free), not beta' / 5
  mask           prefix weights = the official formula; 1 on the first d indices (frozen), strictly between 0 and 1 and
                 decreasing up to the end of the prefix (intermediate), 0 after it (new); the RTC term is exactly zero
                 on the new indices at every beta
  direction      at every beta > 0 the chunk is closer to the prefix on the frozen indices than the unguided chunk
Informative, per beta and region (frozen / intermediate / new) and for the indices the robot would execute: distance to
the prefix, distance to the unguided chunk, share of the way from the unguided chunk to the prefix, correction norms and
their ratio to the base velocity per flow step.
Usage: source scripts/setup/env.sh; eval "$(python -m qguided_rtc.utils.egl --env-for-gpu <gpu>)"
       python scripts/evaluation/verify_exp011_rtc_strength.py --config configs/experiment/exp011_rtc_guidance_strength.yaml --out <json>
"""

import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from lerobot.policies.rtc.modeling_rtc import RTCProcessor

from qguided_rtc.evaluation.latency_benchmark import build_policy, to_policy_batch
from qguided_rtc.evaluation.libero_eval import _parse_lerobot_config, build_lerobot_eval_args, check_policy_expectations
from qguided_rtc.guidance.rtc import install_rtc
from qguided_rtc.utils.config import load_experiment_config

BETAS = (1.0, 3.0, 5.0, 10.0)
REFERENCE_BETA = 5.0  # EXP010
GEOMETRIES = {"exp010": (10, 18, 10), "s10": (20, 20, 20), "s25": (25, 20, 25)}  # request index, delay estimate, actions executed
CAPPED_STEPS = {1.0: 10, 3.0: 5, 5.0: 3, 10.0: 1}
A = 7  # action dimensions of LIBERO (the model pads to max_action_dim)


def free_weight(time: float) -> float:
    """The paper's guidance weight before the bound: ((1 - tau)^2 + tau^2) / (tau (1 - tau)), infinite at tau = 0."""
    tau = 1.0 - time
    return math.inf if tau == 0 else ((1 - tau) ** 2 + tau**2) / (tau * (1 - tau))


def official_prefix_weights(start: int, end: int, total: int) -> np.ndarray:
    """real-time-chunking-kinetix src/model.py:get_prefix_weights, schedule "exp"."""
    start = min(start, end)
    i = np.arange(total)
    w = np.clip((start - 1 - i) / (end - start + 1) + 1, 0, 1)
    w = w * np.expm1(w) / (math.e - 1)
    return np.where(i >= end, 0.0, w)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--config", required=True)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--exp010-checks", type=Path, default=None, help="EXP010's integration_checks.json (default: under the output root)")
    cli.add_argument("--skip-exp010-reference", action="store_true", help="do not compare with EXP010's recorded pre-flight (another machine)")
    args = cli.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists (outputs are never overwritten)")
    overrides = ["eval.task_ids=[0]"]
    cfg = load_experiment_config(args.config, overrides)
    rtc = load_experiment_config(args.config, overrides, groups={"method": "rtc_identity"})["method"]["rtc"]
    H = cfg["policy"]["expected"]["chunk_size"]
    old_path = args.exp010_checks or Path(cfg["output"]["root"]) / "EXP010/verification/integration_checks.json"
    old = None  # EXP010's pre-flight rows by input; None: not compared
    if not args.skip_exp010_reference and old_path.exists():
        old = {(r["suite"], r["task_id"]): r for r in json.loads(old_path.read_text())["rows"]}

    from lerobot.envs.factory import make_env
    from lerobot.utils.import_utils import register_third_party_plugins

    register_third_party_plugins()
    lerobot_cfg = _parse_lerobot_config(build_lerobot_eval_args(cfg, args.out.parent))
    check_policy_expectations(cfg, lerobot_cfg)
    policy, pre, _, env_pre, _ = build_policy(lerobot_cfg)
    policy.requires_grad_(False)
    device = next(policy.parameters()).device
    inputs = []
    for suite, tasks in make_env(lerobot_cfg.env, n_envs=1, use_async_envs=False).items():
        for task_id, env in tasks.items():
            obs, _ = env.reset(seed=[cfg["seed"]])
            inputs.append((suite, int(task_id), to_policy_batch(obs, env, env_pre, pre)))
            env.close()

    def install(beta: float, collect: bool = True):
        proc = install_rtc(policy, max_guidance_weight=5.0, schedule=rtc["schedule"], execution_horizon=H, jacobian="identity")
        proc.rtc_config.max_guidance_weight = float(beta)  # set on the object: 0 is rejected at construction only
        proc.collect = collect
        return proc

    def sample(batch, noise, prefix, d, proc=None):
        with torch.inference_mode(False), torch.no_grad():
            if proc is not None and proc.collect:
                proc.begin_chunk()
            chunk = policy.predict_action_chunk(dict(batch), noise=noise.clone(), inference_delay=d, prev_chunk_left_over=prefix,
                                                execution_horizon=prefix.shape[1])  # fmt: skip
        return chunk.float()

    def plain(batch, noise):  # the Vanilla / naive async arms: no processor, inference mode
        policy.config.rtc_config = None
        policy.init_rtc_processor()
        with torch.inference_mode():
            return policy.predict_action_chunk(dict(batch), noise=noise.clone()).float().clone()

    rows = []
    for k, (suite, task_id, batch) in enumerate(inputs):
        g = torch.Generator().manual_seed(cfg["seed"] + k)  # the same noises as EXP010's pre-flight
        noise_prev = torch.randn(1, H, policy.config.max_action_dim, generator=g)
        noise = torch.randn(1, H, policy.config.max_action_dim, generator=g)
        vanilla, previous = plain(batch, noise), plain(batch, noise_prev)
        for name, (r, d, executed) in GEOMETRIES.items():
            prefix = previous[:, r:].clone()
            end = prefix.shape[1]
            frozen_n = min(d, end)
            regions = {"frozen": slice(0, frozen_n), "intermediate": slice(frozen_n, end), "new": slice(end, H),
                       "executed": slice(d, min(d + executed, H))}  # fmt: skip
            row: dict = {"suite": suite, "task_id": task_id, "geometry": name, "request_index": r, "delay": d, "prefix_len": end,
                         "region_sizes": {n: len(range(*s.indices(H))) for n, s in regions.items()}}  # fmt: skip
            dist = lambda a, b, s: float((a[0, s, :A] - b[0, s, :A]).norm(dim=-1).mean()) if s.stop > s.start else float("nan")  # noqa: E731
            target = torch.zeros_like(vanilla)  # the prefix on the chunk's index grid (frozen and intermediate indices)
            target[:, :end] = prefix

            # --- mask: LeRobot's prefix weights against the official formula, and their three regions
            weights = install(REFERENCE_BETA).get_prefix_weights(d, end, H).double().numpy()
            inter = weights[frozen_n:end]
            row["mask_max_abs_diff_to_official"] = float(np.abs(weights - official_prefix_weights(d, end, H)).max())
            row["mask_regions_ok"] = bool((weights[:frozen_n] == 1).all() and (weights[end:] == 0).all() and ((inter > 0) & (inter < 1)).all()
                                          and (np.diff(inter) < 0).all())  # fmt: skip

            # --- beta = 5: LeRobot's processor as shipped, per flow step and for the chunk; every step recomputed
            shipped_proc = RTCProcessor(install(REFERENCE_BETA).rtc_config)
            policy.rtc_processor = policy.model.rtc_processor = shipped_proc
            shipped = sample(batch, noise, prefix, d)
            proc = install(REFERENCE_BETA)
            real, steps = proc.denoise_step, []

            def spy(x_t, prev_chunk_left_over, inference_delay, time, original_denoise_step_partial, execution_horizon=None,
                    real=real, steps=steps, weights=weights, base_cfg=proc.rtc_config):  # fmt: skip
                out = real(x_t, prev_chunk_left_over, inference_delay, time, original_denoise_step_partial, execution_horizon)
                v = original_denoise_step_partial(x_t)
                padded = torch.zeros_like(x_t)
                padded[:, : prev_chunk_left_over.shape[1], : prev_chunk_left_over.shape[2]] = prev_chunk_left_over
                err = (padded - (x_t - time * v)) * torch.as_tensor(weights, dtype=x_t.dtype, device=x_t.device)[None, :, None]
                step = {"time": float(time), "free": free_weight(float(time)), "shipped_diff": {}, "formula_error": {}, "corr_ratio_to_5": {}}
                corr5 = None
                for b in (REFERENCE_BETA, *[x for x in BETAS if x != REFERENCE_BETA], 0.0, 1e-30):
                    ref_cfg = copy.copy(base_cfg)  # LeRobot's own processor on the same x_t, at another max guidance weight
                    ref_cfg.max_guidance_weight = b
                    ref = RTCProcessor(ref_cfg).denoise_step(x_t, prev_chunk_left_over, inference_delay, time, original_denoise_step_partial, execution_horizon)
                    w = min(b, step["free"])
                    step["formula_error"][str(b)] = float((ref - (v - w * err)).abs().max())
                    corr = float((ref - v)[0, :, :A].norm())
                    if b == REFERENCE_BETA:
                        corr5, step["shipped_diff"] = corr, float((out - ref).abs().max())
                    elif b in BETAS:
                        step["corr_ratio_to_5"][str(b)] = {"measured": corr / corr5, "expected": w / min(REFERENCE_BETA, step["free"])}
                    else:
                        step[f"beta_{b:g}_velocity_minus_base_max"] = float((ref - v).abs().max())
                steps.append(step)
                return out

            proc.denoise_step = spy
            collected = sample(batch, noise, prefix, d, proc)
            del proc.denoise_step
            stats5 = proc.end_chunk()
            row["beta5_chunk_vs_shipped_max_abs_diff"] = float((collected - shipped).abs().max())
            row["beta5_velocity_vs_shipped_max_abs_diff"] = max(s["shipped_diff"] for s in steps)
            row["flow_steps"] = len(steps)
            row["formula_max_abs_error"] = max(max(s["formula_error"].values()) for s in steps)
            row["velocity_scale"] = float(collected.abs().max())
            row["corr_ratio_max_abs_error"] = max(abs(x["measured"] - x["expected"]) for s in steps for x in s["corr_ratio_to_5"].values())
            row["corr_ratio_to_5_by_step"] = {b: [s["corr_ratio_to_5"][b]["measured"] for s in steps] for b in steps[0]["corr_ratio_to_5"]}
            row["beta0_velocity_minus_base_max"] = max(s["beta_0_velocity_minus_base_max"] for s in steps)
            row["beta1e-30_velocity_minus_base_max"] = max(s["beta_1e-30_velocity_minus_base_max"] for s in steps)
            if name == "exp010" and old is not None:  # the same input, noise and prefix as EXP010's pre-flight
                o = old[(suite, task_id)]
                assert (o["horizon"], o["delay"], o["prefix_len"]) == (r, d, end)
                mine = {"rtc_alone_corr_norm": stats5["rtc_corr_norm"], "rtc_alone_velocity_ratio": stats5["rtc_velocity_ratio"],
                        "rtc_changes_the_chunk": float((shipped - vanilla).abs().max()),
                        "frozen_prefix_error_vanilla": float((vanilla[0, :d, :A] - prefix[0, :d, :A]).norm(dim=-1).mean()),
                        "frozen_prefix_error_rtc": float((shipped[0, :d, :A] - prefix[0, :d, :A]).norm(dim=-1).mean())}  # fmt: skip
                row["exp010_reference"] = {key: {"exp010": o[key], "now": v, "identical": o[key] == v} for key, v in mine.items()}

            # --- every beta: chunk, recorded weights and corrections; beta = 0 against plain sampling
            row["by_beta"] = {}
            for b in (0.0, 1e-30, *BETAS):
                proc = install(b)
                chunk = sample(batch, noise, prefix, d, proc)
                st = proc.end_chunk()
                times = st["rtc_flow_time_by_step"]
                want = np.array([min(b, free_weight(float(t))) for t in times])
                entry = {"weights": st["rtc_weight_by_step"].tolist(), "weights_max_abs_error": float(np.abs(st["rtc_weight_by_step"] - want).max()),
                         "steps_at_beta": int((st["rtc_weight_by_step"] == np.float32(b)).sum()), "guided_steps": int(st["rtc_steps"]),
                         "corr_norm_by_step": st["rtc_corr_norm_by_step"].tolist(), "velocity_norm_by_step": st["velocity_norm_by_step"].tolist(),
                         "corr_over_velocity_by_step": (st["rtc_corr_norm_by_step"] / st["velocity_norm_by_step"]).tolist(),
                         "rtc_corr_norm": st["rtc_corr_norm"], "rtc_velocity_ratio": st["rtc_velocity_ratio"],
                         "rtc_disp_new_region_max": float(st["rtc_disp_by_index"][end:].max()) if end < H else 0.0,
                         "chunk_vs_plain_max_abs_diff": float((chunk - vanilla).abs().max())}  # fmt: skip
                for n, s in regions.items():
                    gap = dist(vanilla, target, s) if n != "new" and not (n == "executed" and s.stop > end) else float("nan")
                    entry[f"{n}_distance_to_prefix"] = dist(chunk, target, s) if n in ("frozen", "intermediate") else float("nan")
                    entry[f"{n}_distance_to_unguided"] = dist(chunk, vanilla, s)
                    entry[f"{n}_unguided_distance_to_prefix"] = gap
                # the executed indices that overlap the previous chunk: how far the chunk moved from the unguided one towards it
                ov = slice(d, min(d + executed, end))
                if ov.stop > ov.start:
                    to_prev, moved = (target - vanilla)[0, ov, :A], (chunk - vanilla)[0, ov, :A]
                    entry["executed_overlap_pull_fraction"] = float((moved * to_prev).sum() / to_prev.square().sum())
                row["by_beta"]["0" if b == 0 else f"{b:g}"] = entry
            rows.append(row)
        print(f"[exp011] {suite}/{task_id}: " + "; ".join(
            f"{r['geometry']} frozen error " + " / ".join(f"{r['by_beta'][b]['frozen_distance_to_prefix']:.3f}" for b in ("0", "1", "3", "5", "10"))
            for r in rows[-len(GEOMETRIES):]), flush=True)  # fmt: skip

    every = lambda f: all(f(r) for r in rows)  # noqa: E731
    each = lambda f: every(lambda r: all(f(b, e, r) for b, e in r["by_beta"].items()))  # noqa: E731
    positive = [f"{b:g}" for b in BETAS]
    checks = {
        "beta5_with_recording_equals_lerobot_as_shipped_bitwise": every(lambda r: r["beta5_chunk_vs_shipped_max_abs_diff"] == 0.0
                                                                        and r["beta5_velocity_vs_shipped_max_abs_diff"] == 0.0 and r["flow_steps"] == 10),
        "beta5_reproduces_exp010_preflight_numbers": None if old is None else every(
            lambda r: r["geometry"] != "exp010" or all(x["identical"] for x in r["exp010_reference"].values())),
        "beta0_velocity_is_the_base_velocity_exactly": every(lambda r: r["beta0_velocity_minus_base_max"] == 0.0 and r["beta1e-30_velocity_minus_base_max"] == 0.0),
        "beta0_chunk_is_plain_sampling_bitwise": every(lambda r: r["by_beta"]["0"]["chunk_vs_plain_max_abs_diff"] == 0.0
                                                       and r["by_beta"]["1e-30"]["chunk_vs_plain_max_abs_diff"] == 0.0),
        "recorded_weight_is_min_of_beta_and_the_flow_time_weight": each(lambda b, e, r: e["weights_max_abs_error"] <= 1e-5 * max(1.0, float(b)) and e["guided_steps"] == 10),
        "steps_at_beta_are_10_5_3_1_of_10": each(lambda b, e, r: b not in positive or e["steps_at_beta"] == CAPPED_STEPS[float(b)]),
        "every_flow_step_velocity_is_base_minus_weight_times_masked_error": every(lambda r: r["formula_max_abs_error"] <= 1e-4 * max(1.0, r["velocity_scale"])),
        "beta_is_a_bound_not_a_factor_on_the_same_x_t": every(lambda r: r["corr_ratio_max_abs_error"] <= 1e-4),
        "prefix_mask_is_the_official_formula_with_three_regions": every(lambda r: r["mask_max_abs_diff_to_official"] <= 1e-6 and r["mask_regions_ok"]),
        "rtc_term_is_zero_on_the_new_indices": each(lambda b, e, r: e["rtc_disp_new_region_max"] == 0.0),
        "rtc_changes_the_chunk_at_every_positive_beta": each(lambda b, e, r: b not in positive or e["chunk_vs_plain_max_abs_diff"] > 0),
        "rtc_moves_the_frozen_indices_towards_the_prefix": each(lambda b, e, r: b not in positive or e["frozen_distance_to_prefix"] < e["frozen_unguided_distance_to_prefix"]),
    }  # fmt: skip
    mean = lambda geometry, beta, key: float(np.nanmean([r["by_beta"][beta][key] for r in rows if r["geometry"] == geometry]))  # noqa: E731
    keys = ("frozen_distance_to_prefix", "intermediate_distance_to_prefix", "frozen_distance_to_unguided", "intermediate_distance_to_unguided",
            "new_distance_to_unguided", "executed_distance_to_unguided", "executed_overlap_pull_fraction", "rtc_corr_norm", "rtc_velocity_ratio")  # fmt: skip
    informative = {
        "weights_by_step": {b: rows[0]["by_beta"][b]["weights"] for b in positive},
        "free_weight_by_step": [free_weight(1.0 + k * (-1.0 / 10)) for k in range(10)],
        "mean_over_inputs": {geometry: {b: {key: mean(geometry, b, key) for key in keys} for b in ("0", *positive)} for geometry in GEOMETRIES},
        "corr_over_velocity_by_step": {geometry: {b: np.mean([r["by_beta"][b]["corr_over_velocity_by_step"] for r in rows if r["geometry"] == geometry], axis=0).tolist()
                                                  for b in positive} for geometry in GEOMETRIES},
        "unguided_distance_to_prefix": {geometry: {n: float(np.nanmean([r["by_beta"]["0"][f"{n}_unguided_distance_to_prefix"] for r in rows if r["geometry"] == geometry]))
                                                   for n in ("frozen", "intermediate")} for geometry in GEOMETRIES},
    }  # fmt: skip
    report = {"config": args.config, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "device": str(device),
              "rtc": {"schedule": rtc["schedule"], "jacobian": "identity", "betas": list(BETAS), "reference_beta": REFERENCE_BETA},
              "geometries": {n: {"request_index": r, "delay": d, "executed": e} for n, (r, d, e) in GEOMETRIES.items()},
              "exp010_checks": str(old_path) if old is not None else None, "passed": all(v for v in checks.values() if v is not None),
              "checks": checks, "informative": informative, "rows": rows}  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"passed": report["passed"], "checks": checks, "informative": informative}, indent=2))
    if not report["passed"]:
        raise SystemExit("[exp011] pre-flight checks failed")


if __name__ == "__main__":
    main()
