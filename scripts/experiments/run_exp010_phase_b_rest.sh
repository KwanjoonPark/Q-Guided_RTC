#!/usr/bin/env bash
# EXP010: the eight remaining Phase B conditions (project lead, 2026-12-03: "run all of EXP010"): AB delayed sync and
# naive async + QGF / + AGF M=4 at s = 10 and 25, 3,200 episodes. One rollout job per GPU; resumable (the four RTC arms
# are complete and are not repeated). The gate report goes outside the repository so that the tree stays clean while
# jobs record their provenance.
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/setup/env.sh >/dev/null
B=configs/experiment/exp010_phase_b.yaml
GATES=$QRTC_OUTPUT_ROOT/EXP010/gates
say() { echo "[phase b] $(date '+%m-%d %H:%M:%S') $*"; }
say "sweep --config $B"
python -m qguided_rtc.evaluation.sweep --gpus 0,1,2,3 --config $B
say "gate stage4: --config exp010_phase_b"
python -m qguided_rtc.analysis.guided_realtime_evaluation --gate-only --reports-dir "$GATES/stage4" --config exp010_phase_b \
  || { say "GATE FAILED at stage4"; exit 1; }
say "Phase B complete: all 23 conditions of EXP010 are run"
