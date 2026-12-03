#!/usr/bin/env bash
# EXP010 Phase C (RTC-Identity + QGF / AGF M=4, delay-aligned hard mask), inserted after stage 2 of the main chain
# (the RTC conditions first, project lead 2026-12-02). Pre-flight -> two verification sweeps -> gates -> latency
# microbenchmark -> main sweep (1,600 episodes) -> gate -> resume the paused main chain (stages 3 and 4).
# Stops at the first failure; gate reports go outside the repository.
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/setup/env.sh >/dev/null
GATES=$QRTC_OUTPUT_ROOT/EXP010/gates
MAIN_CHAIN_PID=${1:-}
say() { echo "[phase c] $(date '+%m-%d %H:%M:%S') $*"; }
sweep() { say "sweep $*"; python -m qguided_rtc.evaluation.sweep --gpus 0,1,2,3 "$@"; }
gate() {
  local stage=$1; shift
  say "gate $stage: $*"
  python -m qguided_rtc.analysis.guided_realtime_evaluation --gate-only --reports-dir "$GATES/$stage" "$@" || { say "GATE FAILED at $stage"; exit 1; }
}
say "pre-flight"
(eval "$(python -m qguided_rtc.utils.egl --env-for-gpu 1)"; python scripts/evaluation/verify_exp010_phase_c.py \
   --config configs/experiment/exp010_phase_c.yaml --out $QRTC_OUTPUT_ROOT/EXP010/verification/phase_c_checks.json \
   > $QRTC_OUTPUT_ROOT/EXP010/verification/phase_c_checks.log 2>&1) || { say "PRE-FLIGHT FAILED"; exit 1; }
say "pre-flight passed"
sweep --config configs/experiment/exp010_verify_c_fixed.yaml
sweep --config configs/experiment/exp010_verify_c_measured.yaml
gate phase_c_verify --config exp010_verify_c_fixed
gate phase_c_verify --config exp010_verify_c_measured
say "verification passed"
say "latency microbenchmark"
(eval "$(python -m qguided_rtc.utils.egl --env-for-gpu 1)"; python -m qguided_rtc.evaluation.latency_benchmark \
   --config configs/experiment/exp010_phase_c.yaml --set eval.task_ids=[0] method.execution.horizon=10 \
   > $QRTC_OUTPUT_ROOT/EXP010_latency_benchmark_phase_c.log 2>&1) || say "latency microbenchmark failed (not blocking)"
sweep --config configs/experiment/exp010_phase_c.yaml
gate phase_c --config exp010_phase_c
say "Phase C main done"
if [ -n "$MAIN_CHAIN_PID" ] && [ -e /proc/$MAIN_CHAIN_PID ]; then
  kill -CONT "$MAIN_CHAIN_PID" && say "main chain $MAIN_CHAIN_PID resumed (stages 3 and 4)"
fi
