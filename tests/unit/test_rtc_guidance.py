"""CPU-only checks of RTC guidance: prefix mask vs the official implementation, guidance weight, and the gradient.

Linear toy denoiser v(x) = x Aᵀ, so x̂₁ = x − time·v(x) and ∂x̂₁/∂x = I − time·A: the full-Jacobian correction is
err (I − time·A) (row vectors), the identity correction is err.
"""

import math

import numpy as np
import pytest
import torch
from lerobot.policies.rtc.modeling_rtc import RTCProcessor

from qguided_rtc.guidance.rtc import GuidedRTCProcessor, install_rtc  # noqa: F401
from lerobot.configs.types import RTCAttentionSchedule
from lerobot.policies.rtc.configuration_rtc import RTCConfig


def official_prefix_weights(start, end, total, schedule):
    """real-time-chunking-kinetix src/model.py:get_prefix_weights, in numpy."""
    start = min(start, end)
    i = np.arange(total)
    w = np.clip((start - 1 - i) / (end - start + 1) + 1, 0, 1)
    if schedule == "exp":
        w = w * np.expm1(w) / (math.e - 1)
    return w


@pytest.mark.parametrize("schedule", ["linear", "exp"])
@pytest.mark.parametrize(("d", "end"), [(0, 25), (5, 25), (10, 25), (20, 25), (5, 40), (10, 40)])
def test_prefix_weights_match_official(schedule, d, end):
    proc = RTCProcessor(RTCConfig(prefix_attention_schedule=RTCAttentionSchedule[schedule.upper()]))
    ours = proc.get_prefix_weights(d, end, 50).numpy()
    ref = official_prefix_weights(d, end, 50, schedule)
    if schedule == "exp":  # official: frozen rows get 1*expm1(1)/(e-1) ~ 1 (float rounding); LeRobot sets exactly 1
        ref[:min(d, end)] = 1.0
    np.testing.assert_allclose(ours, ref, atol=1e-6)
    assert (ours[:d] == 1).all() and (ours[end:] == 0).all()


def _toy(seed=0, B=1, T=50, A=8):
    g = torch.Generator().manual_seed(seed)
    mat = torch.randn(A, A, generator=g) * 0.3
    x = torch.randn(B, T, A, generator=g)
    prev = torch.randn(B, 25, 5, generator=g)  # shorter and narrower than x: padded like LeRobot does
    return mat, x, prev


@pytest.mark.parametrize("time", [1.0, 0.7, 0.3, 0.1])
def test_full_jacobian_correction_matches_analytic(time):
    mat, x, prev = _toy()
    cfg = RTCConfig(prefix_attention_schedule=RTCAttentionSchedule.EXP, max_guidance_weight=5.0, execution_horizon=25)
    denoise = lambda z: z @ mat.T  # noqa: E731
    proc = GuidedRTCProcessor(cfg, jacobian="full")
    out = proc.denoise_step(x, prev, inference_delay=10, time=time, original_denoise_step_partial=denoise, execution_horizon=25)
    # analytic
    v = denoise(x)
    x1 = x - time * v
    padded = torch.zeros_like(x)
    padded[:, :25, :5] = prev
    w = proc.get_prefix_weights(10, 25, 50)[None, :, None]
    err = (padded - x1) * w
    correction = err @ (torch.eye(8) - time * mat)
    tau = torch.tensor(1 - time)
    beta = torch.tensor(5.0)
    c = torch.nan_to_num((1 - tau) / tau, posinf=5.0)
    gw = torch.minimum(torch.nan_to_num(c * ((1 - tau) ** 2 + tau**2) / (1 - tau) ** 2, posinf=5.0), beta)
    torch.testing.assert_close(out, v - gw * correction, rtol=1e-5, atol=1e-5)
    assert proc.vjp_calls == 1 and proc.denoiser_calls == 1


def test_identity_variant_is_lerobot_rtcprocessor_and_drops_the_jacobian():
    mat, x, prev = _toy(1)
    cfg = RTCConfig(prefix_attention_schedule=RTCAttentionSchedule.EXP, max_guidance_weight=5.0, execution_horizon=25)
    denoise = lambda z: z @ mat.T  # noqa: E731
    lerobot = RTCProcessor(cfg).denoise_step(x, prev, 10, 0.5, denoise, 25)
    ours = GuidedRTCProcessor(cfg, jacobian="identity").denoise_step(x, prev, 10, 0.5, denoise, 25)
    assert torch.equal(lerobot, ours)
    full = GuidedRTCProcessor(cfg, jacobian="full").denoise_step(x, prev, 10, 0.5, denoise, 25)
    assert not torch.allclose(full, lerobot)  # LeRobot's correction misses (I - time A)
    # LeRobot correction == weighted error exactly
    v = denoise(x)
    padded = torch.zeros_like(x)
    padded[:, :25, :5] = prev
    err = (padded - (x - 0.5 * v)) * RTCProcessor(cfg).get_prefix_weights(10, 25, 50)[None, :, None]
    gw = min(5.0, (0.5 / 0.5) * ((0.5**2 + 0.5**2) / 0.5**2))
    torch.testing.assert_close(lerobot, v - gw * err)


def test_no_prefix_means_no_guidance():
    mat, x, _ = _toy(2)
    proc = GuidedRTCProcessor(RTCConfig(), jacobian="full")
    out = proc.denoise_step(x, None, 0, 0.5, lambda z: z @ mat.T)
    torch.testing.assert_close(out, x @ mat.T)
    assert proc.vjp_calls == 0


def _value_term(scale=0.25):
    seen = {}

    def value(x_t, v_t, time):
        seen["x"], seen["v"] = x_t.clone(), v_t.clone()
        out = torch.zeros_like(v_t)
        out[:, :10, :7] = scale  # the official guidance acts on chunk indices 0-9, action dims 0-6
        return out

    return value, seen


def test_identity_rtc_plus_value_guidance_adds_both_corrections_to_the_base_velocity():
    mat, x, prev = _toy(3)
    cfg = RTCConfig(prefix_attention_schedule=RTCAttentionSchedule.EXP, max_guidance_weight=5.0, execution_horizon=25)
    denoise = lambda z: z @ mat.T  # noqa: E731
    v = denoise(x)
    rtc_only = RTCProcessor(cfg).denoise_step(x, prev, 10, 0.5, denoise, 25)
    proc = GuidedRTCProcessor(cfg, jacobian="identity")
    proc.extra_guidance, seen = _value_term()
    proc.collect = True
    proc.begin_chunk()
    out = proc.denoise_step(x, prev, 10, 0.5, denoise, 25)
    assert torch.equal(seen["v"], v) and torch.equal(seen["x"], x)  # value guidance sees the base velocity, not the RTC result
    c_rtc, c_val = rtc_only - v, proc.extra_guidance(x_t=x, v_t=v, time=0.5)
    assert torch.equal(out, rtc_only + c_val)  # v_base + c_rtc + c_value
    stats = proc.end_chunk()
    assert stats["steps"] == 1 and stats["rtc_steps"] == 1 and stats["value_corr_outside_max"] == 0.0
    assert stats["rtc_corr_norm"] == pytest.approx(float(c_rtc[0, :, :7].norm()), rel=1e-5)
    assert stats["value_corr_norm"] == pytest.approx(0.25 * math.sqrt(70), rel=1e-6)
    cos = float((c_rtc[0, :10, :7] * c_val[0, :10, :7]).sum() / (c_rtc[0, :10, :7].norm() * c_val[0, :10, :7].norm()))
    assert stats["rtc_value_cosine"] == pytest.approx(cos, abs=1e-5) == pytest.approx(stats["disp_cosine"], abs=1e-5)
    np.testing.assert_allclose(stats["value_disp_by_index"], np.full(10, 0.25 * math.sqrt(7)), rtol=1e-6)
    np.testing.assert_allclose(stats["rtc_disp_by_index"], c_rtc[0, :, :7].norm(dim=1).numpy(), rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(stats["net_disp_by_index"], (c_rtc + c_val)[0, :10, :7].norm(dim=1).numpy(), rtol=1e-5)


def test_collecting_statistics_or_zero_value_guidance_leaves_identity_rtc_bit_identical():
    mat, x, prev = _toy(4)
    cfg = RTCConfig(prefix_attention_schedule=RTCAttentionSchedule.EXP, max_guidance_weight=5.0, execution_horizon=25)
    denoise = lambda z: z @ mat.T  # noqa: E731
    shipped = RTCProcessor(cfg).denoise_step(x, prev, 10, 0.5, denoise, 25)
    proc = GuidedRTCProcessor(cfg, jacobian="identity")
    proc.collect = True
    proc.begin_chunk()
    assert torch.equal(proc.denoise_step(x, prev, 10, 0.5, denoise, 25), shipped)
    stats = proc.end_chunk()
    assert stats["rtc_steps"] == 1 and stats["value_corr_norm"] == 0.0 and math.isnan(stats["rtc_value_cosine"])
    proc.extra_guidance = lambda x_t, v_t, time: torch.zeros_like(v_t)  # value guidance at weight 0
    assert torch.equal(proc.denoise_step(x, prev, 10, 0.5, denoise, 25), shipped)
    assert proc.end_chunk() is None  # nothing collected without begin_chunk


def test_full_jacobian_value_guidance_also_receives_the_base_velocity():
    mat, x, prev = _toy(5)
    cfg = RTCConfig(prefix_attention_schedule=RTCAttentionSchedule.EXP, max_guidance_weight=5.0, execution_horizon=25)
    denoise = lambda z: z @ mat.T  # noqa: E731
    rtc_only = GuidedRTCProcessor(cfg, jacobian="full").denoise_step(x, prev, 10, 0.5, denoise, 25)
    proc = GuidedRTCProcessor(cfg, jacobian="full")
    proc.extra_guidance, seen = _value_term()
    out = proc.denoise_step(x, prev, 10, 0.5, denoise, 25)
    torch.testing.assert_close(seen["v"], denoise(x))
    torch.testing.assert_close(out - rtc_only, proc.extra_guidance(x_t=x, v_t=seen["v"], time=0.5))


def test_value_statistics_without_a_prefix_and_displacement_is_the_mean_over_flow_steps():
    mat, x, _ = _toy(6)
    proc = GuidedRTCProcessor(RTCConfig(), jacobian="identity")
    proc.collect = True
    signs = iter([1.0, -1.0, 1.0, 1.0])

    def value(x_t, v_t, time):
        out = torch.zeros_like(v_t)
        out[:, :10, :7] = 0.5 * next(signs)
        return out

    proc.extra_guidance = value
    proc.begin_chunk()
    for _ in range(4):  # first chunk of an episode / naive async: no prefix, the value term still acts
        out = proc.denoise_step(x, None, 0, 0.5, lambda z: z @ mat.T)
        assert not torch.equal(out, x @ mat.T)
    stats = proc.end_chunk()
    assert stats["steps"] == 4 and stats["rtc_steps"] == 0 and stats["rtc_corr_norm"] == 0.0
    assert stats["value_corr_norm"] == pytest.approx(0.5 * math.sqrt(70), rel=1e-6)  # mean norm over the steps
    np.testing.assert_allclose(stats["value_disp_by_index"], np.full(10, 0.25 * math.sqrt(7)), rtol=1e-6)  # mean of +,-,+,+
    assert math.isnan(stats["rtc_value_cosine"])
