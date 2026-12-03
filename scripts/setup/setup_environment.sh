#!/usr/bin/env bash
# Re-runnable setup of the Phase-0 environment (SmolVLA + LIBERO through official LeRobot).
#   bash scripts/setup/setup_environment.sh [--no-download]
# Never uses sudo and never modifies an existing external clone: it only verifies it.
# Pins below must match dependencies.lock.yaml (verify_environment.sh checks the installed result).
set -euo pipefail

LEROBOT_URL="https://github.com/huggingface/lerobot.git"
LEROBOT_TAG="v0.7.0"
LEROBOT_COMMIT="410c095eacc0011d998a73383eb94abed2715af0"
POLICY_REPO="lerobot/smolvla_libero"
POLICY_REVISION="a24f1f380461b665158d52acd140152c79e8b36d"
VLM_REPO="HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
VLM_REVISION="4cde9d208e19519c36917aa170fffc7e381aa0ad"
# Phase 2 (EXP008+): the official AGF code (read-only reference, imported at runtime by the official QGF / AGF guidance)
# and its base policy. Its VLM backbone files (HuggingFaceTB/SmolVLM2-500M-Instruct) are fetched when the policy loads.
AGF_URL="https://github.com/jeongsol-kim/agf.git"
AGF_COMMIT="09ed9a9e72ad9d3b13b063029794856ee1317d09"
HF_POLICY_REPO="HuggingFaceVLA/smolvla_libero"
HF_POLICY_REVISION="6721902bc4d61e50a3bfdb11dfb4cb626f05d102"

DOWNLOAD=1
[[ "${1:-}" == "--no-download" ]] && DOWNLOAD=0

source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
log() { echo "[setup] $*"; }

command -v uv >/dev/null || { echo "uv is required (https://docs.astral.sh/uv/)"; exit 1; }
command -v nvidia-smi >/dev/null || log "WARNING: nvidia-smi not found; GPU evaluation will not work."
ldconfig -p 2>/dev/null | grep -q libEGL_nvidia || log "WARNING: libEGL_nvidia not found; headless MuJoCo (MUJOCO_GL=egl) may fail."

mkdir -p "$QRTC_THIRD_PARTY/dependencies" "$QRTC_THIRD_PARTY/reference_impl" \
         "$QRTC_DATA_ROOT" "$QRTC_CHECKPOINT_ROOT" "$QRTC_OUTPUT_ROOT" "$QRTC_SCRATCH"

# 1) Official LeRobot clone (outside the main repo), pinned to a release tag.
LEROBOT_DIR="$QRTC_THIRD_PARTY/dependencies/lerobot"
if [[ ! -d "$LEROBOT_DIR/.git" ]]; then
    log "cloning LeRobot $LEROBOT_TAG -> $LEROBOT_DIR"
    git clone --quiet "$LEROBOT_URL" "$LEROBOT_DIR"
    git -C "$LEROBOT_DIR" checkout --quiet "$LEROBOT_TAG"
fi
head_commit="$(git -C "$LEROBOT_DIR" rev-parse HEAD)"
if [[ "$head_commit" != "$LEROBOT_COMMIT" ]]; then
    echo "LeRobot clone is at $head_commit, expected $LEROBOT_COMMIT ($LEROBOT_TAG)."
    echo "Not touching it. Check it out manually if this is intended: git -C $LEROBOT_DIR checkout $LEROBOT_TAG"
    exit 1
fi
if [[ -n "$(git -C "$LEROBOT_DIR" status --porcelain --untracked-files=no)" ]]; then
    log "WARNING: LeRobot clone has local modifications; record them in docs/decisions.md with a patch."
fi
log "LeRobot OK ($LEROBOT_TAG, $head_commit)"

# 1b) Official AGF clone (outside the main repo), pinned to the commit EXP008-EXP011 used. Never modified.
AGF_DIR="$QRTC_THIRD_PARTY/reference_impl/agf"
if [[ ! -d "$AGF_DIR/.git" ]]; then
    log "cloning the official AGF code -> $AGF_DIR"
    git clone --quiet "$AGF_URL" "$AGF_DIR"
    git -C "$AGF_DIR" checkout --quiet "$AGF_COMMIT"
fi
agf_head="$(git -C "$AGF_DIR" rev-parse HEAD)"
if [[ "$agf_head" != "$AGF_COMMIT" ]]; then
    echo "AGF clone is at $agf_head, expected $AGF_COMMIT."
    echo "Not touching it. Check it out manually if this is intended: git -C $AGF_DIR checkout $AGF_COMMIT"
    exit 1
fi
log "AGF reference OK ($agf_head)"

# 2) Project venv from the committed lock (torch cu126 for V100; see docs/decisions.md).
(cd "$QRTC_REPO" && uv sync --frozen)
source "$QRTC_REPO/.venv/bin/activate"

# 3) hf-libero path config, written non-interactively (it calls input() when the file is missing).
LIBERO_PKG="$(python -c 'import importlib.util,os; print(os.path.dirname(importlib.util.find_spec("libero").origin))')/libero"
mkdir -p "$LIBERO_CONFIG_PATH" "$QRTC_DATA_ROOT/libero/datasets"
if [[ ! -f "$LIBERO_CONFIG_PATH/config.yaml" ]]; then
    cat > "$LIBERO_CONFIG_PATH/config.yaml" <<EOF
benchmark_root: $LIBERO_PKG
bddl_files: $LIBERO_PKG/bddl_files
init_states: $LIBERO_PKG/init_files
datasets: $QRTC_DATA_ROOT/libero/datasets
assets: $LIBERO_PKG/assets
EOF
    log "wrote $LIBERO_CONFIG_PATH/config.yaml"
else
    log "LIBERO config exists: $LIBERO_CONFIG_PATH/config.yaml"
fi

# 4) Assets and checkpoints into the shared caches (skipped when already present).
if [[ "$DOWNLOAD" == 1 ]]; then
    export HF_HUB_DISABLE_PROGRESS_BARS=1
    hf download "$POLICY_REPO" --revision "$POLICY_REVISION" >/dev/null
    hf download "$VLM_REPO" --revision "$VLM_REVISION" --exclude "onnx/*" >/dev/null
    hf download "$HF_POLICY_REPO" --revision "$HF_POLICY_REVISION" >/dev/null
    # hf-libero downloads lerobot/libero-assets into ~/.cache/libero/assets on first use.
    python -c "from libero.libero import get_assets_path; print('[setup] LIBERO assets:', get_assets_path())"
    log "checkpoints cached: $POLICY_REPO@$POLICY_REVISION, $VLM_REPO@$VLM_REVISION, $HF_POLICY_REPO@$HF_POLICY_REVISION"
fi

# 5) Checkpoints that cannot be downloaded by this script (docs/handoff.md section 4): only reported.
if [[ ! -f "$QRTC_CHECKPOINT_ROOT/agf_official/metadata/MD5SUMS" ]]; then
    log "NOTE: $QRTC_CHECKPOINT_ROOT/agf_official is missing (official critics and AGF networks, needed by every QGF / AGF"
    log "      condition of EXP008-EXP011). Copy it from the previous server and check it (docs/handoff.md section 2.2)."
fi

log "done. Activate with: source scripts/setup/env.sh ; verify with: bash scripts/setup/verify_environment.sh"
