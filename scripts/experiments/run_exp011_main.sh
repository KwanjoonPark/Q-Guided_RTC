#!/usr/bin/env bash
# EXP011 main sweep: RTC-Identity, beta = 1 / 3 / 10 at s = 10 / 25 (6 arms x 4 suites = 24 jobs, 2,400 episodes), measured
# latency. One rollout job per GPU; resumable. The gate report goes outside the repository so that the tree stays clean
# while jobs record their provenance.
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/setup/env.sh >/dev/null
C=configs/experiment/exp011_rtc_guidance_strength.yaml
GATES=$QRTC_OUTPUT_ROOT/EXP011/gates
say() { echo "[main] $(date '+%m-%d %H:%M:%S') $*"; }
say "sweep --config $C"
python -m qguided_rtc.evaluation.sweep --gpus 0,1,2,3 --config $C
say "gate: --config exp011_rtc_guidance_strength"
python -m qguided_rtc.analysis.rtc_guidance_strength --gate-only --reports-dir "$GATES/main" --config exp011_rtc_guidance_strength \
  || { say "GATE FAILED"; exit 1; }
say "EXP011 main sweep complete: 6 conditions, 2,400 episodes"
