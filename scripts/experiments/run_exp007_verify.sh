#!/usr/bin/env bash
# EXP007 correctness checks: part 2 (protocol equivalence, s = 50 underflow, s = 10 late chunks), then EXP003 A repro.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/setup/env.sh >/dev/null
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp007_verify_budget.yaml --gpus 0,1,2,3
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp007_verify_exp003.yaml --gpus 0,1,2,3
echo "[verify] all done"
