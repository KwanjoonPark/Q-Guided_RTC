#!/usr/bin/env bash
# EXP006 correctness checks: part 2 (budget protocol, libero_object / libero_10 task 0), then part 1 (sync / time mode).
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/setup/env.sh >/dev/null
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp006_verify_budget.yaml --gpus 1,2,3
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp006_verify_time_and_sync.yaml --gpus 1,2,3
echo "[verify] all done"
