"""RTC on the real SmolVLA (GPU): mask, gradient path, prefix adherence, cost.

Same observation and noise for every variant; previous chunk A_old from plain sampling; new chunk requested at
index s = 25 with delay d = 10 and prefix A_old[s:] (length H - s = 25).
"""

import time

import torch

from qguided_rtc.guidance.rtc import install_rtc

from .conftest import to_policy_batch


def _timed(fn, n=3):
    out, times = None, []
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return out, times


def test_rtc_guidance_on_smolvla(bundle, vec_env, lerobot_cfg):
    policy, pre, _, env_pre, _ = bundle
    cfg = policy.config
    obs, _ = vec_env.reset(seed=[lerobot_cfg.seed])
    batch = to_policy_batch(obs, vec_env, env_pre, pre)
    g = torch.Generator().manual_seed(0)
    noise_old = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, generator=g)
    noise_new = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, generator=g)
    s, d = 25, 10
    with torch.inference_mode():
        a_old = policy.predict_action_chunk(dict(batch), noise=noise_old)
    prefix = a_old[:, s:].clone()
    report = {}
    try:
        for variant in ("none", "identity", "full"):
            if variant == "none":
                policy.config.rtc_config = None
                policy.init_rtc_processor()
                proc = None
                fn = lambda: policy.predict_action_chunk(dict(batch), noise=noise_new)  # noqa: E731
                with torch.inference_mode():
                    a_new, times = _timed(fn)
            else:
                policy.requires_grad_(False)
                proc = install_rtc(policy, max_guidance_weight=5.0, schedule="exp", execution_horizon=cfg.chunk_size - s,
                                   jacobian=variant)  # fmt: skip
                fn = lambda: policy.predict_action_chunk(dict(batch), noise=noise_new, inference_delay=d,  # noqa: E731
                                                         prev_chunk_left_over=prefix, execution_horizon=cfg.chunk_size - s)  # fmt: skip
                torch.cuda.reset_peak_memory_stats()
                with torch.inference_mode(False), torch.no_grad():
                    a_new, times = _timed(fn)
            diff = (a_new[0, : cfg.chunk_size - s] - prefix[0]).norm(dim=-1)
            report[variant] = {
                "frozen_err": float(diff[:d].mean()), "overlap_err": float(diff[d:].mean()),
                "ms": times, "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
                "vjp_per_chunk": None if proc is None else proc.vjp_calls / len(times),
                "nfe_per_chunk": cfg.num_steps if proc is None else proc.denoiser_calls / len(times),
                "finite": bool(torch.isfinite(a_new).all()), "shape": tuple(a_new.shape),
            }  # fmt: skip
    finally:
        policy.config.rtc_config = None
        policy.init_rtc_processor()
    for v, r in report.items():
        print(f"\n[rtc] {v:8s} frozen-prefix err {r['frozen_err']:.4f} | overlap err {r['overlap_err']:.4f} | "
              f"chunk ms {[round(x) for x in r['ms']]} | NFE/chunk {r['nfe_per_chunk']} VJP/chunk {r['vjp_per_chunk']} | "
              f"peak {r['peak_gb']:.2f} GB | {r['shape']}")
    assert all(r["finite"] and r["shape"] == (1, cfg.chunk_size, 7) for r in report.values())
    assert report["full"]["vjp_per_chunk"] == cfg.num_steps and report["identity"]["vjp_per_chunk"] == 0
    assert report["full"]["nfe_per_chunk"] == report["identity"]["nfe_per_chunk"] == cfg.num_steps
    assert report["full"]["frozen_err"] < report["none"]["frozen_err"]
    assert report["identity"]["frozen_err"] < report["none"]["frozen_err"]
