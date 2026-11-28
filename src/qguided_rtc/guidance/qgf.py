"""Q-guided flow (QGF, Zhou et al. 2026) for a frozen LeRobot flow policy, plus critic scoring of generated chunks.

Guidance at every Euler step (LeRobot convention: time 1 = noise -> 0 = clean, x_{t+dt} = x_t + dt·v, dt < 0):
    x̂₀ = x_t − time·v_t                                   (Tweedie / one-step estimate; v_t detached)
    g  = ∇_{x̂₀} Q̄(s, x̂₀[:, :h, :A])                       (identity Jacobian: no backward pass through the VLA)
    ĝ  = g · ‖v_t‖ / (‖g‖ + ε)                             (norm matching, QPILOTS Eq. 17 / AGF App. C.5)
    v' = v_t − w·ĝ                                         (AGF Algorithm 2; QGF Algorithm 1 in its own convention)
so a step moves x towards higher Q̄. Norms are per sample over the real action dims of the whole chunk (padding dims
excluded, our choice); ĝ is zero outside the critic's window (chunk indices ≥ h and padding dims). The weight w is
constant over flow steps (QGF / AGF); `skip_first_step` reproduces QPILOTS (no steering at the noise end).

Hooked into LeRobot's Euler loop through `GuidedRTCProcessor.extra_guidance` (guidance/rtc.py).
"""

import time
from typing import Any

import numpy as np
import torch
from torch import Tensor

from qguided_rtc.critics.model import ChunkCritic, preprocess_images

IMAGE_KEYS = ("observation.images.camera1", "observation.images.camera2")
STATE_KEY = "observation.state"


def critic_inputs(batch: dict, image_size: int) -> tuple[Tensor, Tensor]:
    """The critic sees exactly SmolVLA's preprocessed inputs: both camera views in [0, 1] and the normalised state."""
    images = torch.stack([batch[k] for k in IMAGE_KEYS], dim=1).float()  # (B, V, 3, H, W)
    return preprocess_images(images, image_size), batch[STATE_KEY].float()


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class CriticScorer:
    """Scores generated chunks with a trained critic (no effect on actions)."""

    def __init__(self, critic: ChunkCritic):
        self.critic = critic
        self.h, self.a = critic.cfg.action_horizon, critic.cfg.action_dim
        self._feats: Tensor | None = None

    def set_observation(self, batch: dict) -> None:
        with torch.inference_mode(False), torch.no_grad():
            images, state = critic_inputs(batch, self.critic.cfg.image_size)
            self._feats = self.critic.encode(images, state).detach()

    def score(self, batch: dict, actions: np.ndarray, starts: tuple[int, ...] = (0,)) -> dict[str, float]:
        """Q̄ and ensemble std of actions[start:start+h] for each start (normalised (H, A) chunk)."""
        self.set_observation(batch)
        out = {}
        dev = self._feats.device
        with torch.inference_mode(False), torch.no_grad():
            for s in starts:
                window = torch.as_tensor(actions[s:s + self.h, : self.a], device=dev, dtype=torch.float32)[None]
                if window.shape[1] < self.h:  # not enough planned actions after `start` (cannot happen for s + h <= H)
                    continue
                qs = self.critic.q_from_features(self._feats, window)
                out[f"q{s}"], out[f"q{s}_std"] = float(self.critic.aggregate(qs)[0]), float(qs.std(0, correction=0)[0])
        return out


class QGFGuidance(CriticScorer):
    def __init__(self, critic: ChunkCritic, weight: float, eps: float = 1e-6, skip_first_step: bool = False,
                 normalize: bool = True, committed: int = 0):  # fmt: skip
        super().__init__(critic)
        self.weight, self.eps, self.skip_first_step, self.normalize = float(weight), eps, skip_first_step, normalize
        self.committed = committed  # diagnostic only: chunk indices the controller will not execute from this chunk
        self.critic_calls = 0  # critic forward + backward evaluations (one per guided flow step)
        self.nonfinite_grads = 0  # guided steps whose critic gradient had NaN / Inf (guidance set to 0 there)
        self._steps: list[dict[str, float]] = []
        self._critic_ms = 0.0

    # -- called by the scheduler around one chunk generation
    def begin_chunk(self, batch: dict) -> None:
        _sync()
        start = time.perf_counter()
        self.set_observation(batch)
        _sync()
        self._critic_ms = (time.perf_counter() - start) * 1e3
        self._steps = []

    def end_chunk(self) -> dict[str, Any]:
        s = self._steps
        if not s:
            return {"guided_steps": 0, "critic_ms": self._critic_ms}
        mean = lambda k: float(np.mean([x[k] for x in s]))  # noqa: E731
        return {"guided_steps": len(s), "critic_ms": self._critic_ms, "q_grad_norm": mean("g_norm"),
                "base_velocity_norm": mean("v_norm"), "guidance_norm": mean("u_norm"),
                "q_tweedie_first": s[0]["q"], "q_tweedie_last": s[-1]["q"],
                "committed_grad_fraction": mean("committed_frac")}  # fmt: skip

    # -- called inside the Euler loop (GuidedRTCProcessor.extra_guidance)
    def __call__(self, x_t: Tensor, v_t: Tensor, time: float) -> Tensor:
        if self.skip_first_step and float(time) >= 1.0 - 1e-6:
            return torch.zeros_like(v_t)
        _sync()
        start = time_mod()
        h, a = self.h, self.a
        with torch.enable_grad():
            x0 = (x_t - time * v_t).detach().float()
            window = x0[:, :h, :a].clone().requires_grad_(True)
            qs = self.critic.q_from_features(self._feats, window)
            q = self.critic.aggregate(qs)
            (grad,) = torch.autograd.grad(q.sum(), window)
        self.critic_calls += 1
        g = torch.zeros_like(x0)
        g[:, :h, :a] = grad
        b = x0.shape[0]
        v_norm = v_t[..., :a].float().reshape(b, -1).norm(dim=1)
        g_norm = grad.reshape(b, -1).norm(dim=1)
        scale = (v_norm / (g_norm + self.eps)) if self.normalize else torch.ones_like(v_norm)
        finite = bool(torch.isfinite(grad).all() and torch.isfinite(scale).all())
        self.nonfinite_grads += not finite
        # w = 0 (or a non-finite gradient) returns exact zeros: the sampler is then bitwise the base policy's.
        u = -self.weight * g * scale[:, None, None] if (self.weight != 0 and finite) else torch.zeros_like(g)
        committed = grad[:, : self.committed].reshape(b, -1).pow(2).sum(1) / grad.reshape(b, -1).pow(2).sum(1).clamp_min(1e-30)
        _sync()
        self._critic_ms += (time_mod() - start) * 1e3
        self._steps.append({"g_norm": float(g_norm[0]), "v_norm": float(v_norm[0]), "q": float(q[0].detach()),
                            "u_norm": float(u[..., :a].reshape(b, -1).norm(dim=1)[0]),
                            "committed_frac": float(committed[0]) if self.committed else 0.0})  # fmt: skip
        return u.to(v_t.dtype)


time_mod = time.perf_counter  # `time` is also the flow-time argument name in __call__
