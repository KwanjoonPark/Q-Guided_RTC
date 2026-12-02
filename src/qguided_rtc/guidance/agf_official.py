"""Adapter: the official AGF critic and guidance network as guidance terms of our SmolVLA sampling pipeline.

The official implementation (third_party/reference_impl/agf @ 09ed9a9, read-only) is imported, not copied: its critic
(`critics.libero.QPILOTSLiberoCritic`, an ensemble of 10 image + action-chunk Q networks) and guidance network
(`guidance.networks_libero.GuidanceNet`) are loaded with its own loaders from `checkpoints/agf_official`. This module
only reproduces the official *sampling-time rules* (`guidance/sampling_smolvla.py`) in the interface of our Euler-loop
hook (`guidance.rtc.GuidedRTCProcessor.extra_guidance(x_t=, v_t=, time=)`, whose result is added to the velocity):

  critic input  both camera images of the policy batch ("observation.images.image" / "image2", post-preprocessor),
                bilinear-resized to 64 x 64 (no antialias, /255 if stored as 0-255), and the first `horizon` = 10
                actions x 7 dims; Q = ensemble mean - 0.5 x population std of the *target* network.
  QGF           x0 = x_t - time * v_t (v detached), g = dQ(x0[:, :10, :7]) / dx_t, kept on chunk indices 0-9 / action
                dims 0-6 only, region L2 norm clipped to <= max_norm (1.0, absolute), velocity v - w g.
  AGF           g = GuidanceNet(image, image2, x_t, time) (non-zero on indices 0-9 / dims 0-6 only), scaled by
                min(1, ||v_region|| / ||g_region||), velocity v - w g.
Guidance is applied at every flow step (time 1 = noise ... 0.1), and only to the first 10 actions of the 50-action
chunk: what is executed of them depends on the execution scheduler (see EXP008 README, "guidance region").

Flow-time convention is LeRobot's (time 1 = noise -> 0 = clean, dt < 0), the same as the official code.
"""

from __future__ import annotations

import os
import sys
import time as _time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

IMAGE_KEYS = ("observation.images.image", "observation.images.image2")  # HuggingFaceVLA/smolvla_libero cameras


def official_root() -> Path:
    ws = os.environ.get("QRTC_WORKSPACE") or str(Path(__file__).resolve().parents[4])
    return Path(ws) / "third_party/reference_impl/agf"


def _import_official():
    root = str(official_root())
    if root not in sys.path:
        sys.path.append(root)  # appended: never shadows our own or installed packages
    previous, sys.dont_write_bytecode = sys.dont_write_bytecode, True  # no __pycache__ in the read-only official repository
    try:
        from critics.libero import load_critic  # noqa: PLC0415
        from guidance.networks_libero import image_encoders_from_critic, load_guidance_checkpoint  # noqa: PLC0415
    finally:
        sys.dont_write_bytecode = previous
    return load_critic, image_encoders_from_critic, load_guidance_checkpoint


def checkpoint_paths(suite: str, task_id: int, m: int | None = None, root: Path | None = None) -> tuple[Path, Path | None]:
    root = root or Path(os.environ.get("QRTC_WORKSPACE", official_root().parents[2])) / "checkpoints/agf_official"
    critic = root / f"critics/smolvla_libero/{suite}_{task_id}/qpilots_libero_q_step010000.pt"
    agf = root / f"agf/smolvla_libero/{suite}_{task_id}/m{m}/ckpt_step_5000.pt" if m else None
    return critic, agf


def load_official(suite: str, task_id: int, m: int | None = None, device: str = "cuda"):
    """(critic, guidance net or None) with the official loaders; all parameters frozen."""
    load_critic, encoders_from_critic, load_guidance = _import_official()
    critic_path, agf_path = checkpoint_paths(suite, task_id, m)
    critic = load_critic(str(critic_path), device=device).eval()
    for p in critic.parameters():
        p.requires_grad_(False)
    net = None
    if agf_path is not None:
        net, _, _ = load_guidance(str(agf_path), encoders_from_critic(critic, ensemble_size=1), device=device)
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
    return critic, net


def critic_images(batch: dict, image_size: int = 64) -> tuple[Tensor, Tensor]:
    def resize(x: Tensor) -> Tensor:
        x = x.float()
        if x.max() > 2.0:
            x = x / 255.0
        if tuple(x.shape[-2:]) != (image_size, image_size):
            x = F.interpolate(x, size=(image_size, image_size), mode="bilinear", align_corners=False)
        return x

    return resize(batch[IMAGE_KEYS[0]]), resize(batch[IMAGE_KEYS[1]])


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class OfficialAGFGuidance:
    """`extra_guidance` hook with the official QGF / AGF rules, and the chunk scheduler's guidance interface.

    Per guided flow step it logs (scalars; tensors as well with `record=True`): the raw guidance norm before the official
    clip / clamp, the applied guidance norm and the base velocity norm on the guided region (chunk indices 0-9, action
    dims 0-6), their ratio, whether the official bound was active, and the critic value (QGF). Nothing is altered
    relative to the official rules; a non-finite guidance vector is counted, not replaced.
    """

    def __init__(self, mode: str, weight: float, critic, guidance_net=None, horizon: int = 10, action_dim: int = 7,
                 image_size: int = 64, qgf_max_norm: float | None = 1.0, record: bool = False):  # fmt: skip
        if mode not in ("qgf", "agf"):
            raise ValueError(f"mode must be qgf or agf, got {mode!r}")
        if mode == "agf" and guidance_net is None:
            raise ValueError("mode agf needs the guidance network")
        self.mode, self.weight, self.critic, self.net = mode, float(weight), critic, guidance_net
        self.horizon, self.action_dim, self.image_size, self.max_norm = horizon, action_dim, image_size, qgf_max_norm
        self.record, self.steps, self.images = record, [], None
        self.critic_calls = 0  # guided flow steps evaluated (critic forward + backward, or guidance-network forward)
        self.nonfinite_grads = 0  # guided steps whose guidance vector had NaN / Inf (counted only)
        self._ms = 0.0
        self.weight_name = "agf_weight" if mode == "agf" else "qgf_weight"  # QGFGuidance compatibility (logging)

    # -- called by the scheduler around one chunk generation
    def begin_chunk(self, batch: dict) -> None:
        _sync()
        start = _time.perf_counter()
        self.images = critic_images(batch, self.image_size)
        _sync()
        self.steps, self._ms = [], (_time.perf_counter() - start) * 1e3

    def end_chunk(self) -> dict:
        s = self.steps
        if not s:
            return {"guided_steps": 0, "critic_ms": self._ms}
        mean = lambda k: float(sum(x[k] for x in s) / len(s))  # noqa: E731
        out = {"guided_steps": len(s), "critic_ms": self._ms,
               "q_grad_norm": mean("raw_norm"),  # guidance vector before the official clip / clamp (guided region)
               "guidance_norm": self.weight * mean("g_norm"),  # applied term w g (guided region)
               "base_velocity_norm": mean("v_norm_chunk"),  # whole chunk, real action dims (as QGFGuidance logs it)
               "region_guidance_norm": mean("g_norm"), "region_velocity_norm": mean("v_norm"),
               "guidance_velocity_ratio": mean("ratio"), "guidance_velocity_ratio_max": max(x["ratio"] for x in s),
               "clip_active_steps": int(sum(x["active"] for x in s)),
               "q_tweedie_first": s[0].get("q", float("nan")), "q_tweedie_last": s[-1].get("q", float("nan")),
               "committed_grad_fraction": 0.0, "window_start": int(s[0].get("offset", 0))}  # fmt: skip
        if self.record:
            out["steps"] = s
        return out

    def q_value(self, actions: Tensor) -> Tensor:
        image, image2 = self.images
        return self.critic.reward(image, image2, actions[:, : self.horizon, : self.action_dim])

    # -- called inside the Euler loop (GuidedRTCProcessor.extra_guidance)
    def __call__(self, x_t: Tensor, v_t: Tensor, time, offset: int = 0) -> Tensor:
        """Guidance term -w g. `offset` > 0 (EXP010 Phase C, delay-aligned window): chunk indices [offset, offset + h) take
        the place of [0, h). The critic / guidance network read exactly the first h actions of what they are given, so the
        chunk is rotated by `offset`, the unchanged official rule is applied, and its output (zero outside the first h
        actions) is rotated back: the gradient / network output lands on the indices its input came from. The networks
        were trained on the first h actions after the observation; a shifted window is outside that distribution."""
        if offset:
            if offset < 0 or offset + self.horizon > x_t.shape[1]:
                raise ValueError(f"guidance window [{offset}, {offset + self.horizon}) does not fit a chunk of {x_t.shape[1]} actions")
            logged = len(self.steps)
            out = self(torch.roll(x_t, -offset, dims=1), torch.roll(v_t, -offset, dims=1), time)
            for info in self.steps[logged:]:
                info["offset"] = int(offset)
            return torch.roll(out, offset, dims=1)
        if self.mode == "qgf" and self.weight == 0.0:  # official qgf_velocity: no critic call at weight 0
            return torch.zeros_like(v_t)
        _sync()
        start = _time.perf_counter()
        t = float(time.flatten()[0]) if torch.is_tensor(time) else float(time)
        h, a = self.horizon, self.action_dim
        tensors: dict = {}
        if self.mode == "qgf":
            with torch.enable_grad():
                x = x_t.detach().clone().requires_grad_(True)
                x0 = x - t * v_t.detach()
                q = self.q_value(x0[:, :, :a]).mean()
                grad = torch.autograd.grad(q, x)[0]
            g = torch.zeros_like(grad)
            g[:, :h, :a] = grad[:, :h, :a]
            raw_norm = g[:, :h, :a].norm(dim=(1, 2))
            if self.max_norm is not None:
                region = g[:, :h, :a]
                norm = region.norm(dim=(1, 2), keepdim=True).clamp(min=1e-6)
                g[:, :h, :a] = region * (self.max_norm / norm).clamp(max=1.0)
            bound = torch.full_like(raw_norm, float("inf") if self.max_norm is None else self.max_norm)
            if self.record:
                tensors = {"grad": grad[:, :h, :a].detach().cpu(), "g": g[:, :h, :a].detach().cpu()}
        else:
            image, image2 = self.images
            t_tensor = torch.full((x_t.shape[0],), t, device=x_t.device)
            g = self.net(image, image2, x_t, t_tensor).detach()
            raw = g[:, :h, :a]
            raw_norm = raw.flatten(1).norm(dim=-1)
            g_norm = raw_norm.clamp_min(1e-8)
            bound = v_t[:, :h, :a].flatten(1).norm(dim=-1)
            g = g * (bound / g_norm).clamp(max=1.0).view(-1, 1, 1)
            q = None
            if self.record:
                tensors = {"g_raw": raw.detach().cpu(), "g": g[:, :h, :a].detach().cpu()}
        v_region = v_t[:, :h, :a].flatten(1).norm(dim=-1).float()
        scalars = torch.stack([raw_norm.float().mean(), g[:, :h, :a].flatten(1).norm(dim=-1).float().mean(), v_region.mean(),
                               v_t[:, :, :a].flatten(1).norm(dim=-1).float().mean(), (raw_norm.float() > bound.float()).float().sum(),
                               torch.zeros((), device=x_t.device) if q is None else q.detach().float()])  # fmt: skip
        raw_n, g_n, v_n, v_chunk, active, q_val = scalars.tolist()  # one device sync for all logged values
        info = {"t": t, "raw_norm": raw_n, "g_norm": g_n, "v_norm": v_n, "v_norm_chunk": v_chunk,
                "ratio": g_n / v_n if v_n > 0 else float("nan"), "active": int(active > 0)}  # fmt: skip
        if q is not None:
            info["q"] = q_val
        self.nonfinite_grads += not (raw_n == raw_n and abs(raw_n) != float("inf"))
        self.critic_calls += 1
        if self.record:
            info.update(tensors, x_t=x_t[:, :h, :a].detach().cpu(), v_t=v_t[:, :h, :a].detach().cpu())
        out = -self.weight * g.detach()
        _sync()
        self._ms += (_time.perf_counter() - start) * 1e3
        self.steps.append(info)
        return out
