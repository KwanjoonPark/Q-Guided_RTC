"""Run provenance: git state, package versions and hardware, written to every run's metadata.json."""

from __future__ import annotations

import importlib.metadata as md
import os
import platform
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

KEY_PACKAGES = (
    "lerobot", "hf-libero", "torch", "torchvision", "transformers", "huggingface-hub", "safetensors",
    "mujoco", "robosuite", "numpy", "gymnasium", "av",
)  # fmt: skip


def _git(path: Path, *args: str) -> str | None:
    result = subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def git_state(path: str | Path) -> dict[str, Any]:
    """Commit, describe and dirty flag of the git repository containing ``path``."""
    path = Path(path)
    status = _git(path, "status", "--porcelain", "--untracked-files=no")
    return {
        "path": str(path),
        "commit": _git(path, "rev-parse", "HEAD"),
        "describe": _git(path, "describe", "--tags", "--always", "--dirty"),
        "branch": _git(path, "rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status) if status is not None else None,
        "untracked_files": bool(_git(path, "ls-files", "--others", "--exclude-standard")),
    }


def package_versions(names: tuple[str, ...] = KEY_PACKAGES) -> dict[str, str | None]:
    versions = {}
    for name in names:
        try:
            versions[name] = md.version(name)
        except md.PackageNotFoundError:
            versions[name] = None
    return versions


def system_info() -> dict[str, Any]:
    import torch

    info: dict[str, Any] = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "python_executable": sys.executable,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
        "mujoco_egl_device_id": os.environ.get("MUJOCO_EGL_DEVICE_ID"),  # None: robosuite uses CUDA_VISIBLE_DEVICES as EGL index
        # Batch-1 chunk latency is host-bound and depends on where the process runs (K65): the CPUs it may use.
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "cpu_count": os.cpu_count(),
        "gpus": [],
    }
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            info["gpus"].append(
                {"index": index, "name": props.name, "capability": f"{props.major}.{props.minor}",
                 "total_memory_gb": round(props.total_memory / 1e9, 2)}  # fmt: skip
            )
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True
    )
    info["nvidia_driver"] = smi.stdout.strip().splitlines()[0] if smi.returncode == 0 and smi.stdout else None
    return info
