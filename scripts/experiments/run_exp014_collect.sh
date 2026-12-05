#!/usr/bin/env bash
# EXP014 data collection: fixed-delay RTC-Identity rollouts (d = 0, 5, 10, 15, 20, 25) of task 0 of each suite, 50 episodes
# each (init states 10-49 and 0-9), with the critic's input images of every env step. 24 jobs, one per GPU, resumable.
# Usage: bash scripts/experiments/run_exp014_collect.sh [gpus, default: sweep.gpus of the config]
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/setup/env.sh >/dev/null
say() { echo "[exp014] $(date '+%m-%d %H:%M:%S') $*"; }
say "sweep exp014_collect"
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp014_collect.yaml ${1:+--gpus "$1"} || { say "SWEEP FAILED"; exit 1; }
say "collection complete: 6 delays x 4 tasks x 50 episodes"
