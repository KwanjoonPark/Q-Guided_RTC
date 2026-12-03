#!/usr/bin/env bash
# EXP006 main run: 3 arms x 4 suites x 10 tasks x 10 episodes, one job per GPU on GPUs 0-3 (resumable).
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/setup/env.sh >/dev/null
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp006_action_budget_matched.yaml --gpus 0,1,2,3
echo "[main] all done"
