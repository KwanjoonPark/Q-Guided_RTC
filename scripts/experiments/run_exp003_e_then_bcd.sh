#!/usr/bin/env bash
# Orchestration as run for EXP003 (D22): E alone (1 job / GPU), then B, C, D (2 jobs / GPU), GPUs 1-3 only.
cd "$(dirname "$0")/../.." || exit 1
source scripts/setup/env.sh
LOG=$QRTC_OUTPUT_ROOT
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp003_e_measured.yaml --gpus 1,2,3 > "$LOG/EXP003_scheduler_E_$(date +%Y%m%d-%H%M%S).log" 2>&1
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp003_b_delay_sweep.yaml --gpus 1,1,2,2,3,3 > "$LOG/EXP003_scheduler_B_$(date +%Y%m%d-%H%M%S).log" 2>&1
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp003_c_main.yaml --gpus 1,1,2,2,3,3 > "$LOG/EXP003_scheduler_C_$(date +%Y%m%d-%H%M%S).log" 2>&1
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp003_d_short_horizon.yaml --gpus 1,1,2,2,3,3 > "$LOG/EXP003_scheduler_D_$(date +%Y%m%d-%H%M%S).log" 2>&1
echo "all done $(date)" > "$LOG/EXP003_scheduler_EBCD.done"
