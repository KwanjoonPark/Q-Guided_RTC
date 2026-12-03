#!/usr/bin/env bash
# Separate environment for the official AGF code (EXP008): python 3.12.9 + the repo's full pip freeze (lerobot @ 58ccc015,
# lerobot-libero @ 14fd6f0, torch 2.8.0+cu126), installed with pip as the AGF README says (uv's resolver rejects the
# freeze's local-version torch pins). Lives in the workspace (envs/agf_lerobot), not in any repository. Needs the
# official clone at third_party/reference_impl/agf (commit 09ed9a9); EXP009-EXP011 do not need this environment.
set -euo pipefail
WS="${QRTC_WORKSPACE:-$(cd "$(dirname "$0")/../../.." && pwd)}"   # workspace = parent of this repository
ENV="$WS/envs/agf_lerobot"
[ -x "$ENV/bin/python" ] || uv venv --python 3.12.9 "$ENV"
"$ENV/bin/python" -m pip --version >/dev/null 2>&1 || uv pip install --python "$ENV/bin/python" pip
# egl_probe 1.0.2 declares cmake_minimum_required < 3.5, which CMake >= 4 refuses; allow it without touching its source
export CMAKE_POLICY_VERSION_MINIMUM=3.5
"$ENV/bin/python" -m pip install -r "$WS/third_party/reference_impl/agf/envs/requirements-lerobot.txt" \
  --extra-index-url https://download.pytorch.org/whl/cu126
"$ENV/bin/python" -c "import torch, lerobot, libero; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'arch', torch.cuda.get_arch_list(), 'lerobot', lerobot.__file__)"
echo "[agf-env] done"
