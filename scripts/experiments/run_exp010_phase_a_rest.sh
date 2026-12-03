#!/usr/bin/env bash
# EXP010: the rest of Phase A only (project lead, 2026-12-02: "phase C 끝나고 Phase A만 돌려줘").
# Waits for the Phase C chain to end, then runs the Phase A conditions that are still missing (naive async S10 / S25
# first, then AB-delayed sync S10 / S25 and ideal sync S25) and their gate. The rest of Phase B (AB-delayed sync /
# naive async + QGF / AGF) is NOT run. Replaces scripts/experiments/run_exp010_main.sh, which would have continued into Phase B.
# The Phase A runs do not depend on Phase C, so they start whatever the outcome of the Phase C chain was; that outcome
# is logged. One rollout job per GPU; resumable (completed jobs are never repeated). Gate reports go outside the
# repository.
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/setup/env.sh >/dev/null
A=configs/experiment/exp010_phase_a.yaml
GATES=$QRTC_OUTPUT_ROOT/EXP010/gates
PHASE_C_PID=${1:?pid of the Phase C launcher}
PHASE_C_LOG=${2:?log of the Phase C launcher}
say() { echo "[phase a] $(date '+%m-%d %H:%M:%S') $*"; }
sweep() { say "sweep $*"; python -m qguided_rtc.evaluation.sweep --gpus 0,1,2,3 "$@"; }
say "waiting for the Phase C chain (pid $PHASE_C_PID)"
while [ -e "/proc/$PHASE_C_PID" ]; do sleep 30; done
if grep -q "Phase C main done" "$PHASE_C_LOG"; then say "Phase C chain ended: main sweep and gate done"
else say "Phase C chain ended WITHOUT 'Phase C main done' (see $PHASE_C_LOG); Phase A starts anyway"; fi
sweep --config $A --arms naive_s10,naive_s25
sweep --config $A
say "gate stage3: --config exp010_phase_a"
python -m qguided_rtc.analysis.guided_realtime_evaluation --gate-only --reports-dir "$GATES/stage3" --config exp010_phase_a \
  || { say "GATE FAILED at stage3"; exit 1; }
say "Phase A complete; the rest of Phase B is not run (project lead)"
