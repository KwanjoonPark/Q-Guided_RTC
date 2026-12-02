"""EXP010 Phase C pre-flight: hard mask and delay-aligned window of the value guidance under RTC-Identity, on the real
model, one chunk per representative task (first observation of task 0 of each suite, fixed noise, prefix = the rest of
a plain chunk sampled from another noise).

  C0 mask only     window 0-9, hard mask: at d = 18 nothing of the value guidance is left (chunk = RTC alone, bitwise);
                   at d = 5 every flow step equals RTC + m * value with m = 0 on indices 0-4 and 1 elsewhere
  C1 delay-aligned every flow step equals RTC + the value term of chunk indices [d, d + 10), recomputed independently:
                   QGF  critic on the Tweedie estimate of indices d .. d + 9, gradient put on those indices, official clip
                   AGF  guidance network fed indices d .. d + 9 in its input region, output put back, official clamp
                        with the base velocity of those indices
                   nothing on the frozen indices 0 .. d - 1, nothing outside the window
  d_est = 0        delay-aligned hard mask = the simple sum of Phase B (bitwise)
  weight 0         = RTC-Identity alone (bitwise)
  no window        d + 10 > 50: the value guidance is omitted (chunk = RTC alone, 10 omitted steps)
  informative      critic value of the guided window with and without the guidance, action change per index group,
                   cosine and norms of the RTC and value corrections on the window, next to the simple sum
The official critics / guidance networks were trained on the first 10 actions after the observation: values for a
shifted window are outside that distribution and are reported as measured, not as a validated quantity.
Usage: source scripts/setup/env.sh; eval "$(python -m qguided_rtc.utils.egl --env-for-gpu <gpu>)"
       python scripts/evaluation/verify_exp010_phase_c.py --config configs/experiment/exp010_phase_c.yaml --out <json>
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
H_REGION, A_DIM = 10, 7


def reference_term(mode: str, guide, batch_images, x_t, v, time, offset: int) -> torch.Tensor:
    """The value term -w g of chunk indices [offset, offset + 10), written out without the adapter's rotation."""
    t = float(time.flatten()[0]) if torch.is_tensor(time) else float(time)
    image, image2 = batch_images
    lo, hi = offset, offset + H_REGION
    g = torch.zeros_like(v)
    if mode == "qgf":
        with torch.enable_grad():
            x = x_t.detach().clone().requires_grad_(True)
            clean = x - t * v.detach()
            q = guide.critic.reward(image, image2, clean[:, lo:hi, :A_DIM]).mean()
            grad = torch.autograd.grad(q, x)[0]
        region = grad[:, lo:hi, :A_DIM]
        if guide.max_norm is not None:
            region = region * (guide.max_norm / region.norm(dim=(1, 2), keepdim=True).clamp(min=1e-6)).clamp(max=1.0)
        g[:, lo:hi, :A_DIM] = region
    else:
        fed = torch.zeros_like(x_t)
        fed[:, :H_REGION] = x_t[:, lo:hi]  # the network reads the first 10 actions of its input
        raw = guide.net(image, image2, fed, torch.full((x_t.shape[0],), t, device=x_t.device)).detach()[:, :H_REGION, :A_DIM]
        bound = v[:, lo:hi, :A_DIM].flatten(1).norm(dim=-1)
        g[:, lo:hi, :A_DIM] = raw * (bound / raw.flatten(1).norm(dim=-1).clamp_min(1e-8)).clamp(max=1.0).view(-1, 1, 1)
    return -guide.weight * g


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--config", required=True)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--horizon", type=int, default=10, help="s: the prefix is the previous chunk from index s")
    cli.add_argument("--delay", type=int, default=18, help="d: the delay estimate passed to RTC (frozen indices)")
    args = cli.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists (outputs are never overwritten)")
    overrides = ["eval.task_ids=[0]"]
    cfg = load_experiment_config(args.config, overrides)
    rtc = load_experiment_config(args.config, overrides, groups={"method": "rtc_identity"})["method"]["rtc"]
    s, d, H = args.horizon, args.delay, cfg["policy"]["expected"]["chunk_size"]
    beta = float(rtc["max_guidance_weight"])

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

    def install(guidance=None, hard_mask=False, window="fixed"):
        proc = install_rtc(policy, max_guidance_weight=beta, schedule=rtc["schedule"], execution_horizon=H - s, jacobian="identity")
        proc.extra_guidance, proc.collect, proc.hard_mask, proc.value_window = guidance, True, hard_mask, window
        return proc

    def sample(batch, noise, proc, prefix, delay, guidance=None):
        with torch.inference_mode(False), torch.no_grad():
            proc.begin_chunk()
            if guidance is not None:
                guidance.begin_chunk(batch)
            chunk = policy.predict_action_chunk(dict(batch), noise=noise.clone(), inference_delay=delay, prev_chunk_left_over=prefix,
                                                execution_horizon=prefix.shape[1])  # fmt: skip
        return chunk.float()

    def plain(batch, noise):
        policy.config.rtc_config = None
        policy.init_rtc_processor()
        with torch.inference_mode():
            return policy.predict_action_chunk(dict(batch), noise=noise.clone()).float().clone()

    def spied(batch, noise, prefix, delay, guide, mode, hard_mask, window):
        """Sample one chunk and recompute every flow step independently: LeRobot's RTC result + m * value term."""
        reference = A.OfficialAGFGuidance(mode, guide.weight, guide.critic, guide.net, horizon=guide.horizon, qgf_max_norm=guide.max_norm)
        reference.begin_chunk(batch)
        shipped = RTCProcessor(policy.config.rtc_config)
        proc = install(guide, hard_mask, window)
        real, errors = proc.denoise_step, []

        def spy(x_t, prev_chunk_left_over, inference_delay, time, original_denoise_step_partial, execution_horizon=None):
            out = real(x_t, prev_chunk_left_over, inference_delay, time, original_denoise_step_partial, execution_horizon)
            v = original_denoise_step_partial(x_t).detach()
            r = shipped.denoise_step(x_t, prev_chunk_left_over, inference_delay, time, original_denoise_step_partial, execution_horizon)
            frozen = min(int(inference_delay), prev_chunk_left_over.shape[1])
            offset = frozen if window == "delay_aligned" else 0
            term = reference_term(mode, guide, reference.images, x_t.detach(), v, time, offset)
            unmasked = term.clone()
            if hard_mask:
                term[:, :frozen] = 0
            errors.append({"sum": float((out - (r + term)).abs().max()), "frozen": float((out - r)[:, :frozen].abs().max()) if frozen else 0.0,
                           "kept": float(((out - r) - unmasked)[:, frozen:].abs().max()), "value_norm": float(term[:, :, :A_DIM].norm()),
                           "unmasked_norm": float(unmasked[:, :, :A_DIM].norm())})  # fmt: skip
            return out

        proc.denoise_step = spy
        chunk = sample(batch, noise, proc, prefix, delay, guide)
        del proc.denoise_step
        return chunk, guide.end_chunk(), proc.end_chunk(), errors

    rows = []
    for k, (suite, task_id, batch) in enumerate(inputs):
        gen = torch.Generator().manual_seed(cfg["seed"] + k)
        noise_prev = torch.randn(1, H, policy.config.max_action_dim, generator=gen)
        noise = torch.randn(1, H, policy.config.max_action_dim, generator=gen)
        previous = plain(batch, noise_prev)
        prefix, long_prefix = previous[:, s:].clone(), previous[:, 5:].clone()
        row: dict = {"suite": suite, "task_id": task_id, "horizon": s, "delay": d, "prefix_len": int(prefix.shape[1])}
        rtc_only = {delay: sample(batch, noise, install(), prefix, delay) for delay in (0, 5, d)}
        rtc_late = sample(batch, noise, install(), long_prefix, 44)
        device = next(policy.parameters()).device
        groups = {"frozen 0..d-1": (0, d), "window d..d+9": (d, d + H_REGION), "after the window": (d + H_REGION, H)}
        by_group = lambda delta: {name: float(delta[a:b].mean()) for name, (a, b) in groups.items()}  # noqa: E731
        for mode, method in MODES.items():
            guide = official_guidance(args.config, overrides, method, suite, task_id)
            weight = guide.weight
            proc = install(guide)  # the simple sum of Phase B, for comparison
            simple = sample(batch, noise, proc, prefix, d, guide)
            guide.end_chunk()
            simple_stats = proc.end_chunk()
            # --- C0: mask only
            masked18, _, stats18, _ = spied(batch, noise, prefix, d, guide, mode, True, "fixed")
            masked5, _, stats5, errors5 = spied(batch, noise, prefix, 5, guide, mode, True, "fixed")
            row[f"{mode}_c0_d{d}_vs_rtc_max_abs_diff"] = float((masked18 - rtc_only[d]).abs().max())
            row[f"{mode}_c0_d{d}_premask_norm"], row[f"{mode}_c0_d{d}_applied_norm"] = stats18["value_corr_norm_premask"], stats18["value_corr_norm_applied"]
            row[f"{mode}_c0_d5_sum_error"] = max(e["sum"] for e in errors5)
            row[f"{mode}_c0_d5_frozen_max"] = max(e["frozen"] for e in errors5)
            row[f"{mode}_c0_d5_kept_error"] = max(e["kept"] for e in errors5)
            row[f"{mode}_c0_d5_premask_norm"], row[f"{mode}_c0_d5_applied_norm"] = stats5["value_corr_norm_premask"], stats5["value_corr_norm_applied"]
            row[f"{mode}_c0_d5_changes_the_chunk"] = float((masked5 - rtc_only[5]).abs().max())
            # --- C1: delay-aligned hard mask
            aligned, log, stats, errors = spied(batch, noise, prefix, d, guide, mode, True, "delay_aligned")
            row[f"{mode}_c1_steps"], row[f"{mode}_c1_sum_error"] = len(errors), max(e["sum"] for e in errors)
            row[f"{mode}_c1_frozen_max"] = max(max(e["frozen"] for e in errors), stats["value_frozen_max"])
            row[f"{mode}_c1_window_start"], row[f"{mode}_c1_log_window_start"] = stats["value_window_start"], log["window_start"]
            row[f"{mode}_c1_outside_window_max"], row[f"{mode}_c1_guided_steps"] = stats["value_corr_outside_max"], log["guided_steps"]
            row[f"{mode}_c1_changes_the_chunk"] = float((aligned - rtc_only[d]).abs().max())
            row[f"{mode}_c1_value_norm"], row[f"{mode}_c1_rtc_norm_on_window"] = stats["value_corr_norm"], stats["rtc_corr_norm_region"]
            row[f"{mode}_c1_rtc_value_cosine"], row[f"{mode}_c1_value_velocity_ratio"] = stats["rtc_value_cosine"], stats["value_velocity_ratio_region"]
            row[f"{mode}_simple_value_norm"], row[f"{mode}_simple_rtc_norm_on_window"] = simple_stats["value_corr_norm"], simple_stats["rtc_corr_norm_region"]
            row[f"{mode}_simple_rtc_value_cosine"] = simple_stats["rtc_value_cosine"]
            guide.begin_chunk(batch)
            q = lambda chunk, start: float(guide.q_value(chunk[:, start:].to(device)).mean())  # noqa: E731
            row[f"{mode}_q_window_rtc"], row[f"{mode}_q_window_aligned"], row[f"{mode}_q_window_simple"] = q(rtc_only[d], d), q(aligned, d), q(simple, d)
            row[f"{mode}_q_first10_rtc"], row[f"{mode}_q_first10_simple"] = q(rtc_only[d], 0), q(simple, 0)
            row[f"{mode}_delta_aligned_by_group"] = by_group((aligned - rtc_only[d])[0, :, :A_DIM].norm(dim=-1).cpu().numpy())
            row[f"{mode}_delta_simple_by_group"] = by_group((simple - rtc_only[d])[0, :, :A_DIM].norm(dim=-1).cpu().numpy())
            # --- d_est = 0, weight 0, a window that does not fit
            zero_simple = sample(batch, noise, install(guide), prefix, 0, guide)
            zero_aligned = sample(batch, noise, install(guide, True, "delay_aligned"), prefix, 0, guide)
            row[f"{mode}_d0_aligned_vs_simple_max_abs_diff"] = float((zero_aligned - zero_simple).abs().max())
            row[f"{mode}_d0_simple_vs_rtc"] = float((zero_simple - rtc_only[0]).abs().max())
            guide.weight = 0.0
            row[f"{mode}_w0_vs_rtc_max_abs_diff"] = float((sample(batch, noise, install(guide, True, "delay_aligned"), prefix, d, guide) - rtc_only[d]).abs().max())
            guide.weight = weight
            proc = install(guide, True, "delay_aligned")
            late = sample(batch, noise, proc, long_prefix, 44, guide)
            late_log, late_stats = guide.end_chunk(), proc.end_chunk()
            row[f"{mode}_no_window_vs_rtc_max_abs_diff"] = float((late - rtc_late).abs().max())
            row[f"{mode}_no_window_guided_steps"], row[f"{mode}_no_window_omitted_steps"] = late_log["guided_steps"], late_stats["value_skipped_steps"]
            del guide
            torch.cuda.empty_cache()
        rows.append(row)
        print(f"[phase c] {suite}/{task_id}: sum error qgf {row['qgf_c1_sum_error']:.1e} agf {row['agf_c1_sum_error']:.1e}; Q(window) gain qgf "
              f"{row['qgf_q_window_aligned'] - row['qgf_q_window_rtc']:+.4f} agf {row['agf_q_window_aligned'] - row['agf_q_window_rtc']:+.4f}", flush=True)

    every = lambda f: all(f(r, m) for r in rows for m in MODES)  # noqa: E731
    checks = {
        "c0_window_inside_frozen_leaves_no_guidance": every(lambda r, m: r[f"{m}_c0_d{d}_vs_rtc_max_abs_diff"] == 0.0 and r[f"{m}_c0_d{d}_applied_norm"] == 0.0
                                                            and r[f"{m}_c0_d{d}_premask_norm"] > 0),
        "c0_partial_mask_is_zero_on_frozen_and_untouched_elsewhere": every(lambda r, m: r[f"{m}_c0_d5_frozen_max"] == 0.0 and r[f"{m}_c0_d5_kept_error"] <= 1e-6
                                                                           and r[f"{m}_c0_d5_sum_error"] <= 1e-6 and 0 < r[f"{m}_c0_d5_applied_norm"] < r[f"{m}_c0_d5_premask_norm"]
                                                                           and r[f"{m}_c0_d5_changes_the_chunk"] > 0),
        "c1_every_flow_step_is_rtc_plus_the_window_term": every(lambda r, m: r[f"{m}_c1_steps"] == 10 and r[f"{m}_c1_sum_error"] <= 1e-6),
        "c1_nothing_on_frozen_indices_or_outside_the_window": every(lambda r, m: r[f"{m}_c1_frozen_max"] == 0.0 and r[f"{m}_c1_outside_window_max"] == 0.0),
        "c1_window_starts_at_the_delay_estimate": every(lambda r, m: r[f"{m}_c1_window_start"] == d == r[f"{m}_c1_log_window_start"] and r[f"{m}_c1_guided_steps"] == 10
                                                        and r[f"{m}_c1_changes_the_chunk"] > 0),
        "delay_zero_equals_the_simple_sum_bitwise": every(lambda r, m: r[f"{m}_d0_aligned_vs_simple_max_abs_diff"] == 0.0 and r[f"{m}_d0_simple_vs_rtc"] > 0),
        "weight_zero_equals_rtc_bitwise": every(lambda r, m: r[f"{m}_w0_vs_rtc_max_abs_diff"] == 0.0),
        "window_that_does_not_fit_is_omitted": every(lambda r, m: r[f"{m}_no_window_vs_rtc_max_abs_diff"] == 0.0 and r[f"{m}_no_window_guided_steps"] == 0
                                                     and r[f"{m}_no_window_omitted_steps"] == 10),
    }  # fmt: skip
    per_mode = lambda key: {m: [r[f"{m}_{key}"] for r in rows] for m in MODES}  # noqa: E731
    informative = {
        "q_gain_on_window_delay_aligned": {m: [r[f"{m}_q_window_aligned"] - r[f"{m}_q_window_rtc"] for r in rows] for m in MODES},
        "q_gain_on_window_simple_sum": {m: [r[f"{m}_q_window_simple"] - r[f"{m}_q_window_rtc"] for r in rows] for m in MODES},
        "q_gain_on_first10_simple_sum": {m: [r[f"{m}_q_first10_simple"] - r[f"{m}_q_first10_rtc"] for r in rows] for m in MODES},
        "rtc_value_cosine_delay_aligned": per_mode("c1_rtc_value_cosine"), "rtc_value_cosine_simple_sum": per_mode("simple_rtc_value_cosine"),
        "value_norm_delay_aligned": per_mode("c1_value_norm"), "rtc_norm_on_window_delay_aligned": per_mode("c1_rtc_norm_on_window"),
        "value_norm_simple_sum": per_mode("simple_value_norm"), "rtc_norm_on_window_simple_sum": per_mode("simple_rtc_norm_on_window"),
        "action_change_delay_aligned": {m: {g: float(np.mean([r[f"{m}_delta_aligned_by_group"][g] for r in rows])) for g in rows[0][f"{m}_delta_aligned_by_group"]} for m in MODES},
        "action_change_simple_sum": {m: {g: float(np.mean([r[f"{m}_delta_simple_by_group"][g] for r in rows])) for g in rows[0][f"{m}_delta_simple_by_group"]} for m in MODES},
    }  # fmt: skip
    report = {"config": args.config, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "horizon": s, "delay": d,
              "passed": all(checks.values()), "checks": checks, "informative": informative, "rows": rows}  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps({"passed": report["passed"], "checks": checks, "informative": informative}, indent=2))
    if not report["passed"]:
        raise SystemExit("[phase c] checks failed")


if __name__ == "__main__":
    main()
