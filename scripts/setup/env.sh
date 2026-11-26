# Source this file (do not execute it):  source scripts/setup/env.sh
# Defines every path the project uses through environment variables and activates the project venv.
# Any variable that is already set is respected, so paths can be overridden per machine.

_qrtc_this="${BASH_SOURCE[0]:-$0}"
export QRTC_REPO="${QRTC_REPO:-$(cd "$(dirname "$_qrtc_this")/../.." && pwd)}"
export QRTC_WORKSPACE="${QRTC_WORKSPACE:-$(dirname "$QRTC_REPO")}"
export QRTC_THIRD_PARTY="${QRTC_THIRD_PARTY:-$QRTC_WORKSPACE/third_party}"
export QRTC_DATA_ROOT="${QRTC_DATA_ROOT:-$QRTC_WORKSPACE/data}"
export QRTC_CHECKPOINT_ROOT="${QRTC_CHECKPOINT_ROOT:-$QRTC_WORKSPACE/checkpoints}"
export QRTC_OUTPUT_ROOT="${QRTC_OUTPUT_ROOT:-$QRTC_WORKSPACE/outputs}"
export QRTC_SCRATCH="${QRTC_SCRATCH:-$QRTC_WORKSPACE/scratch}"

# hf-libero reads its path config from $LIBERO_CONFIG_PATH/config.yaml (it prompts interactively
# when the file is missing, so setup_environment.sh writes it). Keep it out of $HOME.
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-$QRTC_DATA_ROOT/libero/config}"
# Headless MuJoCo rendering through the NVIDIA EGL driver (no X server needed).
export MUJOCO_GL="${MUJOCO_GL:-egl}"

if [ -f "$QRTC_REPO/.venv/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "$QRTC_REPO/.venv/bin/activate"
fi
unset _qrtc_this
