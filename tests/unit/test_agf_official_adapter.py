"""CPU checks of the official-AGF adapter's sampling rules with stand-in critic / guidance modules (no checkpoints)."""

import pytest
import torch

from qguided_rtc.guidance.agf_official import IMAGE_KEYS, OfficialAGFGuidance, critic_images


class LinearCritic(torch.nn.Module):
    """Q = sum(c * a[:, :10, :7]) per sample: gradient w.r.t. the action region is c everywhere."""

    def __init__(self, c: float):
        super().__init__()
        self.c = c

    def reward(self, image, image2, action):
        assert action.shape[1:] == (10, 7)
        return self.c * action.flatten(1).sum(dim=1) + 0.0 * image.mean()


class ConstantNet(torch.nn.Module):
    def __init__(self, value: float):
        super().__init__()
        self.value = value

    def forward(self, image, image2, x_t, t):
        out = torch.zeros_like(x_t)
        out[:, :10, :7] = self.value
        return out


def batch(b=2):
    return {IMAGE_KEYS[0]: torch.rand(b, 3, 256, 256), IMAGE_KEYS[1]: torch.rand(b, 3, 256, 256)}


def test_critic_images_resize_to_64_and_scale_255():
    b = {IMAGE_KEYS[0]: torch.full((1, 3, 256, 256), 255.0), IMAGE_KEYS[1]: torch.rand(1, 3, 64, 64)}
    i1, i2 = critic_images(b)
    assert i1.shape == (1, 3, 64, 64) and torch.allclose(i1, torch.ones_like(i1)) and torch.equal(i2, b[IMAGE_KEYS[1]])


def test_qgf_masks_region_clips_absolute_norm_and_ascends_q():
    g = OfficialAGFGuidance("qgf", weight=2.0, critic=LinearCritic(c=1.0), qgf_max_norm=1.0)
    g.begin_chunk(batch())
    x, v = torch.randn(2, 50, 32), torch.randn(2, 50, 32)
    term = g(x, v, 0.7)
    region, outside = term[:, :10, :7], term.clone()
    outside[:, :10, :7] = 0
    assert torch.count_nonzero(outside) == 0  # only chunk indices 0-9 and action dims 0-6
    # raw gradient = 1 / batch (mean over the batch) per element; region norm sqrt(70) / 2 > 1 -> clipped to norm 1
    assert torch.allclose(region.flatten(1).norm(dim=1), torch.full((2,), 2.0), atol=1e-5)  # -w g with ||g|| = 1
    assert (region < 0).all()  # v - w g with dQ/dx > 0: the Euler step x + dt (v - w g), dt < 0, increases Q


def test_agf_clamps_to_velocity_norm_and_keeps_small_outputs():
    v = torch.zeros(1, 50, 32)
    v[:, :10, :7] = 0.01  # region norm sqrt(70) * 0.01
    big = OfficialAGFGuidance("agf", weight=1.0, critic=None, guidance_net=ConstantNet(5.0))
    big.begin_chunk(batch(1))
    t_big = big(torch.zeros(1, 50, 32), v, 0.5)
    assert torch.allclose(t_big[:, :10, :7].norm(), v[:, :10, :7].norm(), rtol=1e-5)  # scaled down to ||v_region||
    small = OfficialAGFGuidance("agf", weight=3.0, critic=None, guidance_net=ConstantNet(1e-4))
    small.begin_chunk(batch(1))
    t_small = small(torch.zeros(1, 50, 32), v, 0.5)
    assert torch.allclose(t_small[:, :10, :7], torch.full((1, 10, 7), -3e-4))  # never scaled up


def test_agf_needs_a_guidance_network():
    try:
        OfficialAGFGuidance("agf", weight=1.0, critic=None)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_chunk_log_reports_region_norms_ratio_and_active_bound():
    g = OfficialAGFGuidance("qgf", weight=2.0, critic=LinearCritic(c=1.0), qgf_max_norm=1.0)
    g.begin_chunk(batch(1))
    x, v = torch.randn(1, 50, 32), torch.ones(1, 50, 32)
    for t in (1.0, 0.9):
        g(x, v, t)
    log = g.end_chunk()
    assert log["guided_steps"] == 2 and log["clip_active_steps"] == 2  # raw norm sqrt(70) > 1 at both steps
    assert abs(log["q_grad_norm"] - 70**0.5) < 1e-4 and abs(log["region_guidance_norm"] - 1.0) < 1e-5
    assert abs(log["region_velocity_norm"] - 70**0.5) < 1e-4 and abs(log["guidance_velocity_ratio"] - 70**-0.5) < 1e-5
    assert abs(log["guidance_norm"] - 2.0) < 1e-5 and g.critic_calls == 2 and g.nonfinite_grads == 0
    a = OfficialAGFGuidance("agf", weight=3.0, critic=None, guidance_net=ConstantNet(1e-4))
    a.begin_chunk(batch(1))
    a(torch.zeros(1, 50, 32), v, 0.5)
    log = a.end_chunk()
    assert log["clip_active_steps"] == 0 and log["q_tweedie_first"] != log["q_tweedie_first"]  # no clamp; no Q for AGF


def test_weight_zero_returns_exact_zeros_or_a_term_that_leaves_the_velocity_unchanged():
    v = torch.randn(1, 50, 32)
    q = OfficialAGFGuidance("qgf", weight=0.0, critic=LinearCritic(c=1.0))
    q.begin_chunk(batch(1))
    assert torch.count_nonzero(q(torch.randn(1, 50, 32), v, 0.3)) == 0 and q.critic_calls == 0  # official: no critic call
    a = OfficialAGFGuidance("agf", weight=0.0, critic=None, guidance_net=ConstantNet(0.5))
    a.begin_chunk(batch(1))
    assert torch.equal(v + a(torch.zeros(1, 50, 32), v, 0.3), v)  # v + (-0 * g) is v bit for bit


class QuadraticCritic(torch.nn.Module):
    """Q = sum(c * a^2) over the 10 x 7 window it is given: the gradient depends on which actions it sees."""

    def reward(self, image, image2, action):
        assert action.shape[1:] == (10, 7)
        return (action**2).flatten(1).sum(dim=1) + 0.0 * image.mean()


class EchoNet(torch.nn.Module):
    """Returns the first 10 x 7 actions it is given (like the official net: reads only that region, zero elsewhere)."""

    def forward(self, image, image2, x_t, t):
        out = torch.zeros_like(x_t)
        out[:, :10, :7] = x_t[:, :10, :7]
        return out


def test_delay_aligned_window_maps_gradient_and_network_output_back_to_their_indices():
    x, v, d, t = torch.randn(1, 50, 32), torch.randn(1, 50, 32), 18, 0.6
    # QGF: the critic sees the Tweedie estimate of chunk indices 18-27; the gradient lands on those indices only
    g = OfficialAGFGuidance("qgf", weight=2.0, critic=QuadraticCritic(), qgf_max_norm=None)
    g.begin_chunk(batch(1))
    term = g(x, v, t, offset=d)
    clean = (x - t * v)[:, d:d + 10, :7]
    assert torch.allclose(term[:, d:d + 10, :7], -2.0 * 2.0 * clean, atol=1e-5)  # -w dQ/dx = -w * 2 * (x - t v) on the window
    outside = term.clone()
    outside[:, d:d + 10, :7] = 0
    assert torch.count_nonzero(outside) == 0  # nothing on the frozen indices 0-17, the later indices or the padding dims
    log = g.end_chunk()
    assert log["window_start"] == d and log["guided_steps"] == 1
    # norms are those of the window (to float rounding: the adapter takes the norm of its own copy of the window)
    assert log["region_velocity_norm"] == pytest.approx(torch.linalg.vector_norm(v[:, d:d + 10, :7]).item(), rel=1e-6)
    # AGF: the network is fed the window in its input region; its output returns to the window; clamp uses the window's velocity
    a = OfficialAGFGuidance("agf", weight=1.0, critic=None, guidance_net=EchoNet())
    a.begin_chunk(batch(1))
    out = a(x, 100.0 * v, t, offset=d)  # large velocity: the clamp is inactive
    assert torch.allclose(out[:, d:d + 10, :7], -x[:, d:d + 10, :7])
    assert torch.count_nonzero(out[:, :d]) == 0 and torch.count_nonzero(out[:, d + 10:]) == 0 and torch.count_nonzero(out[:, :, 7:]) == 0
    small = torch.zeros_like(v)
    small[:, d:d + 10, :7] = 1e-3
    clamped = a(x, small, t, offset=d)
    assert torch.allclose(clamped[:, d:d + 10, :7].norm(), small[:, d:d + 10, :7].norm(), rtol=1e-4)  # min(1, |v_window| / |g|)
    assert a.end_chunk()["window_start"] == d


def test_offset_zero_is_the_plain_rule_and_an_impossible_window_is_rejected():

    x, v = torch.randn(1, 50, 32), torch.randn(1, 50, 32)
    g = OfficialAGFGuidance("qgf", weight=1.5, critic=QuadraticCritic(), qgf_max_norm=1.0)
    g.begin_chunk(batch(1))
    assert torch.equal(g(x, v, 0.4), g(x, v, 0.4, offset=0))
    assert g.end_chunk()["window_start"] == 0
    with pytest.raises(ValueError):
        g(x, v, 0.4, offset=41)  # [41, 51) does not fit 50 actions
