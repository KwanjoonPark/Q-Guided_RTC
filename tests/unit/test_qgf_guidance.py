"""CPU checks of QGF guidance: convention, direction, norm matching, masking, w = 0 identity, processor hook."""

import pytest
import torch

from lerobot.configs.types import RTCAttentionSchedule
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from qguided_rtc.critics.model import ChunkCritic, CriticConfig
from qguided_rtc.guidance.qgf import QGFGuidance
from qguided_rtc.guidance.rtc import GuidedRTCProcessor

H, D, h, A = 50, 32, 25, 7


def make_guidance(weight=1.0, **kw):
    torch.manual_seed(0)
    critic = ChunkCritic(CriticConfig(n_members=3, image_size=16, channels=4, feature_dim=8, hidden=(16,)))
    critic.eval().requires_grad_(False)
    g = QGFGuidance(critic, weight, **kw)
    batch = {"observation.images.camera1": torch.rand(1, 3, 32, 32), "observation.images.camera2": torch.rand(1, 3, 32, 32),
             "observation.state": torch.randn(1, 8)}  # fmt: skip
    g.begin_chunk(batch)
    return g, critic


def qbar(g, critic, x0):
    return critic.aggregate(critic.q_from_features(g._feats, x0[:, :h, :A]))


def test_guidance_moves_tweedie_estimate_uphill_and_matches_velocity_norm():
    g, critic = make_guidance(weight=0.5)
    x_t, v = torch.randn(1, H, D), torch.randn(1, H, D)
    time, dt = 0.6, -0.1
    u = g(x_t=x_t, v_t=v, time=time)
    assert u.shape == v.shape and torch.isfinite(u).all()
    assert torch.equal(u[:, h:], torch.zeros_like(u[:, h:])) and torch.equal(u[..., A:], torch.zeros_like(u[..., A:]))
    torch.testing.assert_close(u[..., :A].norm(), 0.5 * v[..., :A].norm(), rtol=1e-4, atol=0)  # |w g_hat| = w |v| (eps aside)
    x0 = (x_t - time * v).requires_grad_(True)  # LeRobot convention: noise at time 1, x0_hat = x_t - time * v
    (grad,) = torch.autograd.grad(qbar(g, critic, x0).sum(), x0)
    # the guided Euler step x + dt (v + u) differs from the base step by dt * u = -dt * w * g_hat: along +grad Q
    assert float((dt * u * grad).sum()) > 0
    cos = torch.nn.functional.cosine_similarity((-u).flatten(), grad.flatten(), dim=0)
    assert float(cos) > 0.999  # identity Jacobian: direction = critic gradient at x0_hat


def test_zero_weight_is_exactly_zero_and_still_logs():
    g, _ = make_guidance(weight=0.0)
    u = g(x_t=torch.randn(1, H, D), v_t=torch.randn(1, H, D), time=0.3)
    assert torch.equal(u, torch.zeros_like(u)) and g.critic_calls == 1
    stats = g.end_chunk()
    assert stats["guided_steps"] == 1 and stats["guidance_norm"] == 0.0 and stats["q_grad_norm"] > 0


def test_skip_first_step_and_unnormalised_variant():
    g, critic = make_guidance(weight=1.0, skip_first_step=True)
    assert torch.equal(g(x_t=torch.randn(1, H, D), v_t=torch.randn(1, H, D), time=1.0), torch.zeros(1, H, D))
    g2, critic2 = make_guidance(weight=2.0, normalize=False)
    x_t, v = torch.randn(1, H, D), torch.randn(1, H, D)
    u = g2(x_t=x_t, v_t=v, time=0.5)
    x0 = (x_t - 0.5 * v).requires_grad_(True)
    (grad,) = torch.autograd.grad(qbar(g2, critic2, x0).sum(), x0)
    torch.testing.assert_close(u, -2.0 * grad)


def test_committed_prefix_fraction_is_logged():
    g, _ = make_guidance(weight=1.0, committed=10)
    g(x_t=torch.randn(1, H, D), v_t=torch.randn(1, H, D), time=0.5)
    frac = g.end_chunk()["committed_grad_fraction"]
    assert 0.0 < frac < 1.0


def test_processor_applies_extra_guidance_without_prefix_and_adds_it_to_identity_rtc_with_prefix():
    g, _ = make_guidance(weight=1.0)
    cfg = RTCConfig(prefix_attention_schedule=RTCAttentionSchedule.EXP, max_guidance_weight=5.0, execution_horizon=25)
    x_t = torch.randn(1, H, D)
    denoise = lambda z: 0.3 * z  # noqa: E731
    proc = GuidedRTCProcessor(cfg, jacobian="identity")
    base = proc.denoise_step(x_t, None, 0, 0.5, denoise)
    torch.testing.assert_close(base, denoise(x_t))  # no hook: plain velocity
    proc.extra_guidance = g
    guided = proc.denoise_step(x_t, None, 0, 0.5, denoise)
    torch.testing.assert_close(guided, denoise(x_t) + g(x_t=x_t, v_t=denoise(x_t), time=0.5))
    prev = torch.randn(1, 25, 7)  # with a prefix: RTC result + the value term evaluated on the base velocity (EXP010)
    rtc_only = GuidedRTCProcessor(cfg, jacobian="identity").denoise_step(x_t, prev, 10, 0.5, denoise, 25)
    torch.testing.assert_close(proc.denoise_step(x_t, prev, 10, 0.5, denoise, 25), rtc_only + g(x_t=x_t, v_t=denoise(x_t), time=0.5))
    g0, _ = make_guidance(weight=0.0)
    proc.extra_guidance = g0
    assert torch.equal(proc.denoise_step(x_t, None, 0, 0.5, denoise), denoise(x_t))  # w = 0: bitwise base velocity
