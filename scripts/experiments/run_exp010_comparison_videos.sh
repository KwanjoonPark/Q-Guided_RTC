#!/usr/bin/env bash
# EXP010 comparison videos (recorded rollouts, 20 fps, same task / init state / seeds in every panel); CPU only.
# Episodes are chosen by rule, never by hand: the lowest episode per suite that satisfies the rule. Transition rules
# (recovery / regression) compare the first panel with the last one, so the panel order decides which condition the
# transition is selected by. Only conditions that were run appear (AB delayed sync / naive async + guidance were dropped
# from the plan on 2026-12-02). Usage: bash scripts/experiments/run_exp010_comparison_videos.sh [max parallel jobs, default 6]
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/setup/env.sh >/dev/null
export CUDA_VISIBLE_DEVICES=""
JOBS=${1:-6}
E9=exp009_official_guidance; A=exp010_phase_a; P=exp010_phase_b; C=exp010_phase_c
OUT=$QRTC_OUTPUT_ROOT/EXP010/comparison_videos
NOTE="Recorded rollouts at 20 fps. Delay = measured chunk latency; the action budget counts non-hold actions. Same task, init state, reset seed and sampling seed in every panel."
run() {  # name, panels, labels, rules...
  local name=$1 panels=$2 labels=$3; shift 3
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 2; done
  python -m qguided_rtc.evaluation.comparison_video --out-dir "$OUT" --overwrite --name "$name" --note "$NOTE" --panels "$panels" --labels "$labels" --select "$@" &
}
for s in 10 25; do
  SYNC=$([ $s = 10 ] && echo "$E9:vanilla_s10" || echo "$A:sync_s25")
  # 1. execution modes without guidance
  run execution_s$s "$SYNC,$A:ds_s$s,$A:naive_s$s,$A:rtc_s$s" "Ideal sync,AB delayed sync,Naive async,RTC-Identity" success failure recovery regression deadline_miss underflow
  # 2. RTC: Vanilla / + QGF / + AGF M=4, simple sum (transitions selected by AGF, then by QGF)
  run rtc_guidance_s$s "$A:rtc_s$s,$P:rtc_qgf_s$s,$P:rtc_agf_m4_s$s" "RTC,RTC + QGF,RTC + AGF M=4" success failure recovery regression guidance_skip deadline_miss
  run rtc_guidance_by_qgf_s$s "$A:rtc_s$s,$P:rtc_agf_m4_s$s,$P:rtc_qgf_s$s" "RTC,RTC + AGF M=4,RTC + QGF" recovery regression underflow
  # 3. Phase C: RTC / simple sum / delay-aligned hard mask (transitions selected by the delay-aligned condition)
  run rtc_qgf_delay_aligned_s$s "$A:rtc_s$s,$P:rtc_qgf_s$s,$C:rtc_qgf_da_s$s" "RTC,RTC + QGF (simple sum),RTC + QGF (delay-aligned)" success failure recovery regression deadline_miss underflow
  run rtc_agf_delay_aligned_s$s "$A:rtc_s$s,$P:rtc_agf_m4_s$s,$C:rtc_agf_m4_da_s$s" "RTC,RTC + AGF M=4 (simple sum),RTC + AGF M=4 (delay-aligned)" success failure recovery regression deadline_miss
  # 4. simple sum vs delay-aligned only (transitions between the two)
  run qgf_simple_vs_delay_aligned_s$s "$P:rtc_qgf_s$s,$C:rtc_qgf_da_s$s" "RTC + QGF (simple sum),RTC + QGF (delay-aligned)" recovery regression guidance_skip
  run agf_simple_vs_delay_aligned_s$s "$P:rtc_agf_m4_s$s,$C:rtc_agf_m4_da_s$s" "RTC + AGF M=4 (simple sum),RTC + AGF M=4 (delay-aligned)" recovery regression guidance_skip
done
# 5. s = 10 (top row) vs s = 25 (bottom row)
run horizon_vanilla "$E9:vanilla_s10,$A:ds_s10,$A:naive_s10,$A:rtc_s10|$A:sync_s25,$A:ds_s25,$A:naive_s25,$A:rtc_s25" \
  "Ideal sync S10,AB-DS S10,Naive S10,RTC S10|Ideal sync S25,AB-DS S25,Naive S25,RTC S25" success failure
run horizon_rtc_guidance "$P:rtc_qgf_s10,$C:rtc_qgf_da_s10,$P:rtc_agf_m4_s10,$C:rtc_agf_m4_da_s10|$P:rtc_qgf_s25,$C:rtc_qgf_da_s25,$P:rtc_agf_m4_s25,$C:rtc_agf_m4_da_s25" \
  "RTC + QGF S10,RTC + QGF (DA) S10,RTC + AGF S10,RTC + AGF (DA) S10|RTC + QGF S25,RTC + QGF (DA) S25,RTC + AGF S25,RTC + AGF (DA) S25" success failure
wait
echo "[videos] all done"
