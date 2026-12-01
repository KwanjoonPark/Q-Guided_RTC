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


class OfficialAGFGuidance:
    """`extra_guidance` hook with the official QGF / AGF rules; records per-step diagnostics for verification."""

    def __init__(self, mode: str, weight: float, critic, guidance_net=None, horizon: int = 10, action_dim: int = 7,
                 image_size: int = 64, qgf_max_norm: float | None = 1.0, record: bool = False):  # fmt: skip
        if mode not in ("qgf", "agf"):
            raise ValueError(f"mode must be qgf or agf, got {mode!r}")
        if mode == "agf" and guidance_net is None:
            raise ValueError("mode agf needs the guidance network")
        self.mode, self.weight, self.critic, self.net = mode, float(weight), critic, guidance_net
        self.horizon, self.action_dim, self.image_size, self.max_norm = horizon, action_dim, image_size, qgf_max_norm
        self.record, self.steps, self.images = record, [], None
        self._ms = 0.0
        self.weight_name = "agf_weight" if mode == "agf" else "qgf_weight"  # QGFGuidance compatibility (logging)

    def begin_chunk(self, batch: dict) -> None:
        self.images = critic_images(batch, self.image_size)
        self.steps, self._ms = [], 0.0

    def end_chunk(self) -> dict:
        return {"guided_steps": len(self.steps), "critic_ms": self._ms, "steps": self.steps if self.record else None}

    def q_value(self, actions: Tensor) -> Tensor:
        image, image2 = self.images
        return self.critic.reward(image, image2, actions[:, : self.horizon, : self.action_dim])

    def __call__(self, x_t: Tensor, v_t: Tensor, time) -> Tensor:
        start = _time.perf_counter()
        t = float(time.flatten()[0]) if torch.is_tensor(time) else float(time)
        h, a = self.horizon, self.action_dim
        if self.mode == "qgf":
            with torch.enable_grad():
                x = x_t.detach().clone().requires_grad_(True)
                x0 = x - t * v_t.detach()
                q = self.q_value(x0[:, :, :a]).mean()
                grad = torch.autograd.grad(q, x)[0]
            g = torch.zeros_like(grad)
            g[:, :h, :a] = grad[:, :h, :a]
            if self.max_norm is not None:
                region = g[:, :h, :a]
                norm = region.norm(dim=(1, 2), keepdim=True).clamp(min=1e-6)
                g[:, :h, :a] = region * (self.max_norm / norm).clamp(max=1.0)
            info = {"t": t, "q": float(q.detach()), "grad": grad[:, :h, :a].detach().cpu(), "g": g[:, :h, :a].detach().cpu()}
        else:
            image, image2 = self.images
            t_tensor = torch.full((x_t.shape[0],), t, device=x_t.device)
            g = self.net(image, image2, x_t, t_tensor).detach()
            raw = g[:, :h, :a].detach().cpu()
            g_norm = g[:, :h, :a].flatten(1).norm(dim=-1).clamp_min(1e-8)
            b_norm = v_t[:, :h, :a].flatten(1).norm(dim=-1)
            g = g * (b_norm / g_norm).clamp(max=1.0).view(-1, 1, 1)
            info = {"t": t, "g_raw": raw, "g": g[:, :h, :a].detach().cpu()}
        self._ms += (_time.perf_counter() - start) * 1e3
        if self.record:
            info.update(x_t=x_t[:, :h, :a].detach().cpu(), v_t=v_t[:, :h, :a].detach().cpu())
        self.steps.append(info)
        return -self.weight * g.detach()
