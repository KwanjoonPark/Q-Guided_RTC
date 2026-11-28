"""Real-Time Chunking guidance (Black, Galliker, Levine 2025) on top of LeRobot's `RTCProcessor`.

LeRobot v0.7.0 `RTCProcessor.denoise_step` (policies/rtc/modeling_rtc.py:122-253) evaluates the denoiser *before*
`x_t.requires_grad_(True)`, so the "VJP" it takes of x̂₁ = x_t − time·v_t is with respect to the explicit x_t term only:
the network Jacobian is dropped and the correction equals the weighted error itself. The paper (Eq. 2, ΠGDM guidance
with ∂Â₁/∂A_τ) and the official implementation (`jax.vjp(denoiser, x_t)` in real-time-chunking-kinetix
src/model.py:realtime_action) pull the error back through the denoiser.

`GuidedRTCProcessor` keeps everything else of LeRobot's processor (prefix weights / schedule, guidance-weight clip,
padding of the previous chunk, debug tracking) and only selects how the correction is computed:
  jacobian="full"      paper / official: correction = (∂x̂₁/∂x_t)ᵀ err  (one backward pass through the expert per step)
  jacobian="identity"  LeRobot as shipped: correction = err
Flow-time convention: LeRobot uses NOISE_AT_ONE (time 1 → 0); the paper's τ = 1 − time (handled by the parent formula).
Critic guidance (QGF, `guidance/qgf.py`; later AGF) is added through `extra_guidance` at this same point of the
Euler loop, also when no RTC prefix is given.
"""

from collections.abc import Callable

import torch
from lerobot.policies.rtc.configuration_rtc import RTCConfig
from lerobot.policies.rtc.modeling_rtc import RTCProcessor
from torch import Tensor


class GuidedRTCProcessor(RTCProcessor):
    def __init__(self, rtc_config: RTCConfig, jacobian: str = "full"):
        super().__init__(rtc_config)
        if jacobian not in ("full", "identity"):
            raise ValueError(f"jacobian must be 'full' or 'identity', got {jacobian!r}")
        self.jacobian = jacobian
        self.denoiser_calls = 0  # velocity evaluations made through this processor
        self.vjp_calls = 0  # backward passes through the denoiser (0 for the identity variant)
        # Additive velocity term (QGF / AGF): extra_guidance(x_t=, v_t=, time=) with v_t the *base* velocity; it is
        # applied with and without an RTC prefix (first chunk, or RTC not used: sync / naive async + guidance).
        self.extra_guidance: Callable[..., Tensor] | None = None

    def denoise_step(self, x_t, prev_chunk_left_over, inference_delay, time, original_denoise_step_partial,
                     execution_horizon=None) -> Tensor:  # fmt: skip
        if prev_chunk_left_over is None:
            self.denoiser_calls += 1
            v_t = original_denoise_step_partial(x_t)  # what RTCProcessor returns without a prefix
            if self.extra_guidance is not None:
                v_t = v_t + self.extra_guidance(x_t=x_t, v_t=v_t, time=time)
            return v_t
        if self.jacobian == "identity":
            if self.extra_guidance is not None:  # LeRobot's processor does not expose the base velocity
                raise NotImplementedError("extra guidance with the identity RTC variant and a prefix (RTC+QGF: next phase)")
            self.denoiser_calls += 1
            return super().denoise_step(x_t, prev_chunk_left_over, inference_delay, time,
                                        original_denoise_step_partial, execution_horizon)  # fmt: skip
        # --- identical to RTCProcessor.denoise_step except that v_t is computed with x_t requiring grad ---
        tau = 1 - time
        x_t = x_t.clone().detach()
        squeezed = x_t.ndim < 3
        if squeezed:
            x_t = x_t.unsqueeze(0)
        if prev_chunk_left_over.ndim < 3:
            prev_chunk_left_over = prev_chunk_left_over.unsqueeze(0)
        if execution_horizon is None:
            execution_horizon = self.rtc_config.execution_horizon
        execution_horizon = min(execution_horizon, prev_chunk_left_over.shape[1])
        batch_size, chunk, action_dim = x_t.shape
        if prev_chunk_left_over.shape[1] < chunk or prev_chunk_left_over.shape[2] < action_dim:
            padded = torch.zeros(batch_size, chunk, action_dim, device=x_t.device, dtype=x_t.dtype)
            padded[:, : prev_chunk_left_over.shape[1], : prev_chunk_left_over.shape[2]] = prev_chunk_left_over
            prev_chunk_left_over = padded
        weights = self.get_prefix_weights(inference_delay, execution_horizon, chunk).to(x_t.device)[None, :, None]
        with torch.enable_grad():
            x_t.requires_grad_(True)
            v_t = original_denoise_step_partial(x_t)
            x1_t = x_t - time * v_t
            err = (prev_chunk_left_over - x1_t) * weights
            correction = torch.autograd.grad(x1_t, x_t, err.detach(), retain_graph=False)[0]
        self.denoiser_calls += 1
        self.vjp_calls += 1
        v_t, x1_t, err = v_t.detach(), x1_t.detach(), err.detach()
        max_w = torch.as_tensor(self.rtc_config.max_guidance_weight)
        tau_t = torch.as_tensor(tau)
        inv_r2 = ((1 - tau_t) ** 2 + tau_t**2) / ((1 - tau_t) ** 2)
        c = torch.nan_to_num((1 - tau_t) / tau_t, posinf=max_w)
        guidance_weight = torch.minimum(torch.nan_to_num(c * inv_r2, posinf=max_w), max_w)
        result = v_t - guidance_weight * correction
        if self.extra_guidance is not None:
            result = result + self.extra_guidance(x_t=x_t.detach(), v_t=v_t, time=time)
        if squeezed:
            result, correction, x1_t, err = (t.squeeze(0) for t in (result, correction, x1_t, err))
        self.track(time=time, x1_t=x1_t, correction=correction, err=err, weights=weights,
                   guidance_weight=guidance_weight, inference_delay=inference_delay,
                   execution_horizon=execution_horizon)  # fmt: skip
        return result


def install_rtc(policy, *, max_guidance_weight: float, schedule: str, execution_horizon: int, jacobian: str,
                enabled: bool = True) -> GuidedRTCProcessor:  # fmt: skip
    """Enable RTC on a loaded LeRobot SmolVLA policy with our processor (no LeRobot source change)."""
    from lerobot.configs.types import RTCAttentionSchedule

    cfg = RTCConfig(enabled=enabled, mode="guided", prefix_attention_schedule=RTCAttentionSchedule[schedule.upper()],
                    max_guidance_weight=max_guidance_weight, execution_horizon=execution_horizon)  # fmt: skip
    policy.config.rtc_config = cfg  # VLAFlowMatching reads the same config object (_rtc_enabled)
    processor = GuidedRTCProcessor(cfg, jacobian=jacobian)
    policy.rtc_processor = processor
    policy.model.rtc_processor = processor
    return processor
