#!/usr/bin/env bash
# Orchestration as run (EXP004): validation sweeps (weight sweep, then candidate test) once all 4 Q critics exist.
cd "$(dirname "$0")/../.." || exit 1
source scripts/setup/env.sh
QRUN=$1; LOG=$QRTC_OUTPUT_ROOT
until [ -f "$QRUN/libero_10_0/metrics.json" ] && [ -f "$QRUN/libero_goal_0/metrics.json" ]; do sleep 30; done
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp004_val_qgf.yaml --gpus 1,1,2,2,3,3 > "$LOG/EXP004_scheduler_val_$(date +%Y%m%d-%H%M%S).log" 2>&1
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp004_val_candidates.yaml --gpus 1,1,2,2,3,3 > "$LOG/EXP004_scheduler_cand_$(date +%Y%m%d-%H%M%S).log" 2>&1
echo "done $(date)" > "$LOG/EXP004_validation_sweeps.done"
