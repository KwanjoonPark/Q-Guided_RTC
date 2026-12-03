#!/usr/bin/env bash
# EXP008 demo and comparison videos from the recorded official rollouts (CPU only; nothing is re-rolled).
# Demo videos: one process per run directory in parallel, then one pass over all runs that only writes the index.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/setup/env.sh >/dev/null
export CUDA_VISIBLE_DEVICES=""
ROOT=$QRTC_OUTPUT_ROOT/EXP008/official
RUNS=()
for m in none qgf agf_m1 agf_m4; do for s in libero_spatial_0 libero_object_0 libero_goal_0 libero_10_0; do RUNS+=("$ROOT/$m/$s"); done; done
for r in "${RUNS[@]}"; do
  python -m qguided_rtc.evaluation.official_demo_videos "$r" --label official > /dev/null &
done
wait
python -m qguided_rtc.evaluation.official_demo_videos "${RUNS[@]}" --label official
python -m qguided_rtc.evaluation.official_demo_videos --compare "$ROOT" --label official
echo "[videos] all done"
