"""QGF on the real SmolVLA (GPU) with an untrained critic: w = 0 is the base sampler bitwise, w > 0 raises Q̄, cost."""

import time

import torch

from qguided_rtc.critics.model import ChunkCritic, CriticConfig
from qguided_rtc.guidance.qgf import QGFGuidance
from qguided_rtc.guidance.rtc import install_rtc

from .conftest import to_policy_batch


def _chunk(policy, batch, noise, guided: bool):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    if guided:
        with torch.inference_mode(False), torch.no_grad():
            out = policy.predict_action_chunk(dict(batch), noise=noise.clone())
    else:
        with torch.inference_mode():
            out = policy.predict_action_chunk(dict(batch), noise=noise.clone())
    torch.cuda.synchronize()
    return out, (time.perf_counter() - t0) * 1e3


def test_qgf_on_smolvla(bundle, vec_env, lerobot_cfg):
    policy, pre, _, env_pre, _ = bundle
    cfg = policy.config
    obs, _ = vec_env.reset(seed=[lerobot_cfg.seed])
    batch = to_policy_batch(obs, vec_env, env_pre, pre)
    noise = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, generator=torch.Generator().manual_seed(0))
    torch.manual_seed(0)
    critic = ChunkCritic(CriticConfig()).cuda().eval().requires_grad_(False)
    base, _ = _chunk(policy, batch, noise, guided=False)
    report = {}
    try:
        policy.requires_grad_(False)
        proc = install_rtc(policy, max_guidance_weight=5.0, schedule="exp", execution_horizon=cfg.chunk_size,
                           jacobian="identity")  # hook carrier only: no prefix is passed  # fmt: skip
        for w in (0.0, 1.0, 4.0):
            g = QGFGuidance(critic, w)
            proc.extra_guidance = g
            g.begin_chunk(batch)
            for _ in range(2):  # warm-up
                _chunk(policy, batch, noise, guided=True)
            g.begin_chunk(batch)
            calls0 = g.critic_calls
            out, ms = _chunk(policy, batch, noise, guided=True)
            q = g.score(batch, out[0].float().cpu().numpy())["q0"]
            report[w] = {"chunk": out, "ms": ms, "q": q, "calls": g.critic_calls - calls0, "stats": g.end_chunk()}
    finally:
        policy.config.rtc_config = None
        policy.init_rtc_processor()
    _, base_ms = _chunk(policy, batch, noise, guided=False)
    q_base = QGFGuidance(critic, 0.0).score(batch, base[0].float().cpu().numpy())["q0"]
    for w, r in report.items():
        print(f"\n[qgf] w={w}: chunk ms {r['ms']:.0f} (base {base_ms:.0f}) | critic calls {r['calls']} | "
              f"Q̄ {r['q']:.4f} (base {q_base:.4f}) | |g_hat| {r['stats'].get('guidance_norm', 0):.3f} "
              f"|v| {r['stats'].get('base_velocity_norm', 0):.3f} | max |a - a_base| {float((r['chunk'] - base).abs().max()):.4f}")
    assert torch.equal(report[0.0]["chunk"], base), "w = 0 must reproduce the base sampler bitwise"
    assert all(r["calls"] == cfg.num_steps for r in report.values())
    assert all(torch.isfinite(r["chunk"]).all() for r in report.values())
    assert report[4.0]["q"] > q_base and not torch.equal(report[1.0]["chunk"], base)
