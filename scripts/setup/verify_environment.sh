#!/usr/bin/env bash
# Verify the installed environment against dependencies.lock.yaml and run the Phase-0 Test-1 checks
# (imports, CUDA, LIBERO env init, headless EGL rendering).
#   bash scripts/setup/verify_environment.sh            # environment checks only (~1-2 min)
#   bash scripts/setup/verify_environment.sh --smoke    # + GPU smoke tests 1-3 (tests/smoke, ~5 min)
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$QRTC_REPO"

python - <<'EOF'
import importlib.metadata as md
import os
import subprocess
import sys

import yaml

lock = yaml.safe_load(open("dependencies.lock.yaml"))
failures = []

def check(name, ok, detail=""):
    print(f"[{'OK' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        failures.append(name)

check("python", sys.version.split()[0] == lock["environment"]["python"], sys.version.split()[0])
for pkg, want in lock["python_packages"].items():
    try:
        have = md.version(pkg)
    except md.PackageNotFoundError:
        have = None
    check(f"package {pkg}", have == want, f"installed={have} locked={want}")

ws = os.environ["QRTC_WORKSPACE"]
for repo in lock["repositories"]:
    if repo["name"] == "lerobot":
        path = os.path.join(ws, repo["local_path"])
        head = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", path, "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        check("lerobot commit", head == repo["git_commit"], head)
        check("lerobot clean working tree", not dirty)
        import lerobot
        check("lerobot import path", lerobot.__file__.startswith(path), lerobot.__file__)
    if repo["name"] == "agf":  # read-only reference clone, imported at runtime by the official QGF / AGF guidance
        path = os.path.join(ws, repo["local_path"])
        head = subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        check("agf reference commit", head == repo["git_commit"], head or f"no clone at {path}")
    if repo["name"] == "hf-libero":
        check("hf-libero version", md.version("hf-libero") == repo["installed_version"], md.version("hf-libero"))

import torch
check("torch.cuda.is_available", torch.cuda.is_available(), f"devices={torch.cuda.device_count()}")
if torch.cuda.is_available():
    cap = torch.cuda.get_device_capability(0)
    arch = f"sm_{cap[0]}{cap[1]}"
    check("torch has kernels for this GPU", arch in torch.cuda.get_arch_list(), f"{torch.cuda.get_device_name(0)} {arch}")
    x = torch.randn(512, 512, device="cuda")
    check("cuda matmul", bool(torch.isfinite(x @ x).all()))

cfg = os.path.join(os.environ["LIBERO_CONFIG_PATH"], "config.yaml")
check("LIBERO config.yaml present", os.path.exists(cfg), cfg)
check("MUJOCO_GL=egl", os.environ.get("MUJOCO_GL") == "egl", os.environ.get("MUJOCO_GL", ""))

# LIBERO env init + headless render through LeRobot's integration (same code path as lerobot-eval).
import numpy as np
from lerobot.sim.integrations import libero as lib

env = lib.env_fns("libero_spatial", n_envs=1, gym_kwargs={"task_ids": [0]})["libero_spatial"][0][0]()
obs, _ = env.reset(seed=0)
obs, _, terminated, _, info = env.step(np.zeros(7, dtype=np.float32))
img = env.render()
env.close()
check("LIBERO reset/step", isinstance(info.get("is_success"), (bool, np.bool_)), f"task='{env.task_description}'")
check("headless render", img.ndim == 3 and img.std() > 0, f"frame={img.shape} std={img.std():.1f}")

print(f"\n{len(failures)} failure(s)" + (f": {failures}" if failures else ""))
sys.exit(1 if failures else 0)
EOF

if [[ "${1:-}" == "--smoke" ]]; then
    python -m pytest tests/smoke -s -q
fi
