#!/usr/bin/env bash
# EXP010 main runs. Order set by the project lead (2026-12-02): the RTC-Identity conditions first, then the rest of
# Phase A (naive async first), then the rest of Phase B. One rollout job per GPU; resumable (completed jobs are never
# repeated). A gate follows every stage and the chain stops at the first failure. Gate reports go outside the
# repository so that the tree stays clean while jobs record their provenance.
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/setup/env.sh >/dev/null
A=configs/experiment/exp010_phase_a.yaml
B=configs/experiment/exp010_phase_b.yaml
GATES=$QRTC_OUTPUT_ROOT/EXP010/gates
RTC_A=rtc_s10,rtc_s25
RTC_B=rtc_qgf_s10,rtc_qgf_s25,rtc_agf_m4_s10,rtc_agf_m4_s25
sweep() { echo "[main] $(date '+%m-%d %H:%M:%S') sweep $*"; python -m qguided_rtc.evaluation.sweep --gpus 0,1,2,3 "$@"; }
gate() {
  local stage=$1; shift
  echo "[main] $(date '+%m-%d %H:%M:%S') gate $stage: $*"
  python -m qguided_rtc.analysis.guided_realtime_evaluation --gate-only --reports-dir "$GATES/$stage" "$@" \
    || { echo "[main] GATE FAILED at $stage"; exit 1; }
}
sweep --config $A --arms $RTC_A
gate stage1 --config exp010_phase_a --arms $RTC_A
echo "[main] $(date '+%m-%d %H:%M:%S') stage 1 done (RTC-Identity)"
sweep --config $B --arms $RTC_B
gate stage2 --config exp010_phase_b --arms $RTC_B
echo "[main] $(date '+%m-%d %H:%M:%S') stage 2 done (RTC + QGF / AGF)"
sweep --config $A --arms naive_s10,naive_s25
sweep --config $A
gate stage3 --config exp010_phase_a
echo "[main] $(date '+%m-%d %H:%M:%S') stage 3 done (Phase A complete)"
sweep --config $B
gate stage4 --config exp010_phase_b
echo "[main] $(date '+%m-%d %H:%M:%S') stage 4 done (Phase B complete): all sweeps ended"
