#!/usr/bin/env bash
# EXP009 benchmark: 3 arms x 4 suites = 12 jobs, one job per GPU (resumable; never overwrites).
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/setup/env.sh >/dev/null
LOG=$QRTC_OUTPUT_ROOT/EXP009_scheduler_main_$(date +%Y%m%d-%H%M%S).log
nohup setsid python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp009_official_guidance.yaml --gpus 0,1,2,3 > "$LOG" 2>&1 < /dev/null &
echo "$LOG"
