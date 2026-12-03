#!/usr/bin/env bash
# EXP007 main run: 5 arms x 4 suites x 10 tasks x 10 episodes (2,000), one job per GPU on GPUs 0-3 (resumable).
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/setup/env.sh >/dev/null
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp007_async_horizon_sweep.yaml --gpus 0,1,2,3
echo "[main] all done"
