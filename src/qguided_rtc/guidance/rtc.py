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
Critic guidance (QGF, `guidance/qgf.py`; official QGF / AGF, `guidance/agf_official.py`) is added through
`extra_guidance` at this same point of the Euler loop, also when no RTC prefix is given.

RTC + value guidance (EXP010): both corrections are computed from the same noisy action x_t and the same base velocity
v_base, and added:  v = v_base + c_rtc + c_value.  `extra_guidance` always receives v_base (the velocity before the RTC
correction), so QGF's Tweedie estimate and AGF's velocity-norm clamp do not see the RTC term. With `collect` set the
processor also accumulates, per chunk, the norms of the two corrections, their cosine on the value-guided region and
the direct displacement each puts on every chunk index (`end_chunk`); nothing of this changes the sampled chunk.

Hard mask and delay-aligned window (EXP010 Phase C), only with an RTC prefix:
  hard_mask                       v = v_base + c_rtc + m * c_value with m = 0 on the frozen indices (the first
                                  min(inference_delay, prefix length) indices, where RTC's prefix weight is 1) and 1 elsewhere
  value_window = "delay_aligned"  the value guidance acts on chunk indices [frozen, frozen + h) instead of [0, h): the
                                  guidance receives offset = frozen (the estimate RTC itself uses, known at request time);
                                  if that window does not fit the chunk the value term of the step is omitted and counted
The first chunk of an episode (no prefix) keeps the plain value guidance on indices [0, h).

Guidance weight (EXP011). In LeRobot's processor and in the official implementation alike the weight of a flow step is
min(beta, ((1 - tau)^2 + tau^2) / (tau (1 - tau))) with tau = 1 - time: `max_guidance_weight` (beta) is an upper bound
of a flow-time dependent weight, not a factor on the correction. With `collect` set, the weight LeRobot applied in
every guided flow step is kept (`track`, which the processor calls with it) next to the per-step norms of the RTC
correction and of the base velocity; they are converted after the chunk is sampled (`end_chunk`), so nothing is added
to the timed sampling.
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
        self.collect = False  # accumulate correction statistics per chunk (begin_chunk / end_chunk)
        self.region = (10, 7)  # value-guided region: h chunk indices from the window start, action dims < a
        self.hard_mask = False  # with a prefix: no value guidance on the frozen indices
        self.value_window = "fixed"  # fixed: indices [0, h) | delay_aligned: [frozen, frozen + h) with a prefix
        self._acc: dict | None = None

    # ------------------------------------------------------------------ per-chunk correction statistics
    def begin_chunk(self) -> None:
        self._acc = ({"rtc_steps": 0, "scalars": [], "sum_rtc": None, "sum_val": None, "offset": 0, "frozen": 0, "skipped": 0,
                      "weights": []} if self.collect else None)  # fmt: skip

    def track(self, time, guidance_weight=None, **kwargs) -> None:
        """LeRobot's processor reports every guided flow step here, with the guidance weight it applied: keep it per chunk."""
        if self._acc is not None and guidance_weight is not None:
            self._acc["weights"].append((float(time), guidance_weight))  # a host float and a CPU scalar: no device sync
        super().track(time=time, guidance_weight=guidance_weight, **kwargs)

    def _log(self, v_base: Tensor, c_rtc: Tensor | None, c_val: Tensor | None, premask: Tensor | None = None, offset: int = 0,
             frozen: int = 0, skipped: bool = False) -> None:  # fmt: skip
        """One flow step: base velocity and the two additive corrections (None: not applied). Tensors stay on device.

        `c_val` is the value term as applied, `premask` the term before the hard mask (the same tensor without a mask);
        `offset` the first chunk index of the value-guided window, `frozen` the number of frozen indices of this chunk.
        """
        acc = self._acc
        if acc is None:
            return
        h, a = self.region
        o = int(offset)
        v = v_base.detach().float().reshape(-1, *v_base.shape[-2:])[0]
        zero = torch.zeros_like(v)
        r = zero if c_rtc is None else c_rtc.detach().float().reshape(-1, *v.shape)[0]
        g = zero if c_val is None else c_val.detach().float().reshape(-1, *v.shape)[0]
        pre = g if premask is None else premask.detach().float().reshape(-1, *v.shape)[0]
        rr, gr, vr = r[o:o + h, :a], g[o:o + h, :a], v[o:o + h, :a]
        outside = (g[:o].square().sum() + g[o + h:].square().sum() + g[o:o + h, a:].square().sum()).sqrt()
        acc["scalars"].append(torch.stack([
            r[:, :a].norm(), rr.norm(), gr.norm(), outside,  # outside: the applied value term beyond its window (must be 0)
            (rr * gr).sum(), v[:, :a].norm(), vr.norm(), pre[:, :a].norm(), g[:, :a].norm(),
            g[:frozen].abs().max() if frozen > 0 else gr.new_zeros(())]))  # fmt: skip
        acc["sum_rtc"] = r[:, :a].clone() if acc["sum_rtc"] is None else acc["sum_rtc"] + r[:, :a]
        acc["sum_val"] = gr.clone() if acc["sum_val"] is None else acc["sum_val"] + gr
        acc["rtc_steps"] += c_rtc is not None
        acc["offset"], acc["frozen"] = o, int(frozen)
        acc["skipped"] += bool(skipped)

    def end_chunk(self) -> dict | None:
        """Statistics of the chunk sampled since `begin_chunk` (None if nothing was collected).

        Norms are means over the chunk's flow steps. `*_disp_by_index`: norm, per chunk index, of the mean correction
        over the flow steps = the direct displacement the correction puts on that action (the flow covers unit time).
        `rtc_value_cosine`: cosine of the two corrections on the value-guided region, averaged over the flow steps in
        which both are non-zero; `disp_cosine`: the same for the two accumulated displacements.
        """
        acc, self._acc = self._acc, None
        if not acc or not acc["scalars"]:
            return None
        s = torch.stack(acc["scalars"]).double().cpu()
        n = s.shape[0]
        rtc_all, rtc_reg, val_reg, val_out, dot, v_all, v_reg, pre_all, val_all, frozen_max = s.unbind(1)
        both = (rtc_reg > 0) & (val_reg > 0)
        cos = dot[both] / (rtc_reg[both] * val_reg[both])
        mean_rtc, mean_val = (acc["sum_rtc"] / n).double().cpu(), (acc["sum_val"] / n).double().cpu()
        flow_time = torch.tensor([t for t, _ in acc["weights"]], dtype=torch.float64)
        weight = torch.tensor([float(w) for _, w in acc["weights"]], dtype=torch.float64)
        h, o = mean_val.shape[0], acc["offset"]
        dr, dv = mean_rtc[o:o + h].flatten(), mean_val.flatten()
        nan = float("nan")
        return {
            "steps": n, "rtc_steps": int(acc["rtc_steps"]),
            # window of the value guidance, frozen indices, and what the hard mask removed (norms over the whole chunk)
            "value_window_start": int(o), "frozen_indices": int(acc["frozen"]), "value_skipped_steps": int(acc["skipped"]),
            "value_corr_norm_premask": float(pre_all.mean()), "value_corr_norm_applied": float(val_all.mean()),
            "value_frozen_max": float(frozen_max.max()),
            "rtc_corr_norm": float(rtc_all.mean()), "rtc_corr_norm_region": float(rtc_reg.mean()),
            "value_corr_norm": float(val_reg.mean()), "value_corr_outside_max": float(val_out.max()),
            "rtc_velocity_ratio": float((rtc_all / v_all).mean()), "rtc_velocity_ratio_region": float((rtc_reg / v_reg).mean()),
            "value_velocity_ratio_region": float((val_reg / v_reg).mean()),
            "rtc_value_cosine": float(cos.mean()) if len(cos) else nan, "rtc_value_cosine_min": float(cos.min()) if len(cos) else nan,
            "disp_cosine": float(dr @ dv / (dr.norm() * dv.norm())) if (dr.norm() > 0 and dv.norm() > 0) else nan,
            "rtc_disp_by_index": mean_rtc.norm(dim=1).numpy(), "value_disp_by_index": mean_val.norm(dim=1).numpy(),
            "net_disp_by_index": (mean_rtc[o:o + h] + mean_val).norm(dim=1).numpy(),
            # per flow step (EXP011): RTC correction and base velocity norms of every step, and for the guided steps the
            # flow time and the guidance weight LeRobot applied (empty without a prefix)
            "rtc_corr_norm_by_step": rtc_all.numpy(), "velocity_norm_by_step": v_all.numpy(),
            "rtc_flow_time_by_step": flow_time.numpy(), "rtc_weight_by_step": weight.numpy(),
        }  # fmt: skip

    def denoise_step(self, x_t, prev_chunk_left_over, inference_delay, time, original_denoise_step_partial,
                     execution_horizon=None) -> Tensor:  # fmt: skip
        if prev_chunk_left_over is None:
            self.denoiser_calls += 1
            v_t = original_denoise_step_partial(x_t)  # what RTCProcessor returns without a prefix
            extra = self.extra_guidance(x_t=x_t, v_t=v_t, time=time) if self.extra_guidance is not None else None
            self._log(v_t, None, extra)  # no prefix: nothing is frozen, the value guidance keeps its window [0, h)
            return v_t if extra is None else v_t + extra
        if self.jacobian == "identity":
            self.denoiser_calls += 1
            if self.extra_guidance is None and self._acc is None:  # LeRobot's processor as shipped (EXP003 / EXP007)
                return super().denoise_step(x_t, prev_chunk_left_over, inference_delay, time,
                                            original_denoise_step_partial, execution_horizon)  # fmt: skip
            # The same call, with the base velocity kept: LeRobot's processor does not return it. The wrapper only
            # stores what the denoiser returned, so the RTC result is the shipped one bit for bit.
            base: dict[str, Tensor] = {}

            def keep_base(x: Tensor) -> Tensor:
                base["v"] = original_denoise_step_partial(x)
                return base["v"]

            result = super().denoise_step(x_t, prev_chunk_left_over, inference_delay, time, keep_base, execution_horizon)
            v_base = base["v"].detach().reshape(result.shape)
            # frozen indices = where LeRobot's prefix weight is 1: the first min(inference_delay, guided horizon, prefix length)
            horizon = self.rtc_config.execution_horizon if execution_horizon is None else execution_horizon
            frozen = int(min(int(inference_delay), int(horizon), prev_chunk_left_over.shape[-2]))
            extra = premask = None
            offset, skipped = 0, False
            if self.extra_guidance is not None:
                offset = frozen if self.value_window == "delay_aligned" else 0
                if offset + self.region[0] > result.shape[-2]:  # no 10-action window left in the chunk: omit and count
                    offset, skipped = 0, True
                else:
                    kwargs = {"offset": offset} if offset else {}
                    extra = premask = self.extra_guidance(x_t=x_t.detach(), v_t=v_base, time=time, **kwargs)
                    if self.hard_mask and frozen > 0:  # m = 0 on the frozen indices, 1 on the intermediate and new ones
                        extra = premask.clone()
                        extra[..., :frozen, :] = 0
            self._log(v_base, result.detach() - v_base, extra, premask, offset, frozen, skipped)
            return result if extra is None else result + extra  # v_base + c_rtc + m * c_value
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
        extra = self.extra_guidance(x_t=x_t.detach(), v_t=v_t, time=time) if self.extra_guidance is not None else None
        self._log(v_t, result - v_t, extra)
        if extra is not None:
            result = result + extra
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
