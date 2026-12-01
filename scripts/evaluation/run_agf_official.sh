#!/usr/bin/env bash
# EXP008: run the official AGF evaluate.py (third_party/reference_impl/agf, unmodified) for one (mode, suite, task) on one
# GPU in the separate AGF environment ($QRTC_WORKSPACE/envs/agf_lerobot), and record provenance next to its results.
# Usage: run_agf_official.sh <gpu> <none|qgf|agf_m1|agf_m4> <suite> <task_id> <n_episodes> <output_dir> [guidance weight]
# Writes <output_dir>/{results.json (official), videos/ (official raw agentview mp4s), metadata.json, command.txt}.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
WS="$(cd "$REPO/.." && pwd)"
AGF="$WS/third_party/reference_impl/agf"
PY="$WS/envs/agf_lerobot/bin/python"
GPU=$1; MODE=$2; SUITE=$3; TASK=$4; N=$5; OUT=$6; W=${7:-}
[ -e "$OUT/results.json" ] && { echo "refusing to overwrite $OUT/results.json"; exit 1; }
eval "$("$REPO/.venv/bin/python" -m qguided_rtc.utils.egl --env-for-gpu "$GPU")"  # CUDA + EGL rendering on one physical GPU
export MUJOCO_GL=egl LIBERO_CONFIG_PATH="$WS/envs/agf_libero_config" TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1  # keep the official repository clean (no __pycache__ next to its sources)
GIT_AGF="$(git -C "$AGF" rev-parse HEAD) $( [ -z "$(git -C "$AGF" status --porcelain)" ] && echo clean || echo dirty)"
GIT_MAIN="$(git -C "$REPO" rev-parse HEAD) $( [ -z "$(git -C "$REPO" status --porcelain)" ] && echo clean || echo dirty)"
CRIT="$WS/checkpoints/agf_official/critics/smolvla_libero/${SUITE}_${TASK}/qpilots_libero_q_step010000.pt"
GRAD=""
ARGS=(--vla smolvla --env libero --suite "$SUITE" --task_ids "$TASK" --n_episodes "$N" --output_dir "$OUT" --save_video)
case "$MODE" in
  none)   ARGS+=(--mode none); CRIT="" ;;
  qgf)    ARGS+=(--mode qgf --critic_ckpt "$CRIT" --qgf_weight "$W") ;;
  agf_m1) GRAD="$WS/checkpoints/agf_official/agf/smolvla_libero/${SUITE}_${TASK}/m1/ckpt_step_5000.pt"
          ARGS+=(--mode agf --critic_ckpt "$CRIT" --gradnet_ckpt "$GRAD" --agf_weight "$W") ;;
  agf_m4) GRAD="$WS/checkpoints/agf_official/agf/smolvla_libero/${SUITE}_${TASK}/m4/ckpt_step_5000.pt"
          ARGS+=(--mode agf --critic_ckpt "$CRIT" --gradnet_ckpt "$GRAD" --agf_weight "$W") ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac
mkdir -p "$OUT"
START=$(date -Is)
echo "$PY evaluate.py ${ARGS[*]}" > "$OUT/command.txt"
(cd "$AGF" && "$PY" evaluate.py "${ARGS[@]}")
END=$(date -Is)
"$PY" - "$OUT" "$MODE" "$SUITE" "$TASK" "$N" "$W" "$GPU" "$START" "$END" "$CRIT" "$GRAD" "$AGF" "$REPO" "$GIT_AGF" "$GIT_MAIN" <<'PYEOF'
import hashlib, json, sys, platform
out, mode, suite, task, n, w, gpu, start, end, crit, grad, agf, repo, git_agf, git_main = sys.argv[1:]
import torch, lerobot, transformers
def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest() if p else None
from huggingface_hub import snapshot_download
snap = snapshot_download("HuggingFaceVLA/smolvla_libero", local_files_only=True)
meta = {"experiment_id": "EXP008", "run": "official_reproduction", "mode": mode, "suite": suite, "task_id": int(task),
        "n_episodes": int(n), "guidance_weight": float(w) if w else None, "physical_gpu": int(gpu), "start_time": start, "end_time": end,
        "agf_repo": {"path": agf, "commit": git_agf.split()[0], "dirty": git_agf.split()[1] == "dirty"},  # state at start
        "main_repo": {"path": repo, "commit": git_main.split()[0], "dirty": git_main.split()[1] == "dirty"},
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                        "lerobot": getattr(lerobot, "__version__", None), "transformers": transformers.__version__},
        "pretrained": {"repo_id": "HuggingFaceVLA/smolvla_libero", "snapshot": snap.rsplit("/", 1)[-1]},
        "critic_ckpt": crit or None, "critic_md5": md5(crit), "gradnet_ckpt": grad or None, "gradnet_md5": md5(grad),
        "command": open(f"{out}/command.txt").read().strip()}
json.dump(meta, open(f"{out}/metadata.json", "w"), indent=2)
print("[run] metadata", out)
PYEOF
