#!/usr/bin/env bash
# EXP010 comparison videos that need the eight Phase B conditions restored on 2026-12-03 (AB delayed sync / naive async
# + QGF / + AGF M=4). Same tool, note and selection rules as scripts/experiments/run_exp010_comparison_videos.sh; the sets rendered
# there are not rendered again. Episodes are chosen by rule, never by hand: the lowest episode per suite that satisfies
# the rule; transition rules (recovery / regression) compare the first panel with the last one.
# Usage: bash scripts/experiments/run_exp010_comparison_videos_phase_b.sh [max parallel jobs, default 6]
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/setup/env.sh >/dev/null
export CUDA_VISIBLE_DEVICES=""
JOBS=${1:-6}
E9=exp009_official_guidance; A=exp010_phase_a; P=exp010_phase_b
OUT=$QRTC_OUTPUT_ROOT/EXP010/comparison_videos
NOTE="Recorded rollouts at 20 fps. Delay = measured chunk latency; the action budget counts non-hold actions. Same task, init state, reset seed and sampling seed in every panel."
run() {  # name, panels, labels, rules...
  local name=$1 panels=$2 labels=$3; shift 3
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 2; done
  python -m qguided_rtc.evaluation.comparison_video --out-dir "$OUT" --overwrite --name "$name" --note "$NOTE" --panels "$panels" --labels "$labels" --select "$@" &
}
for s in 10 25; do
  # 1. AB delayed sync: Vanilla / + QGF / + AGF M=4 (transitions selected by AGF, then by QGF)
  run ds_guidance_s$s "$A:ds_s$s,$P:ds_qgf_s$s,$P:ds_agf_m4_s$s" "AB delayed sync,AB delayed sync + QGF,AB delayed sync + AGF M=4" success failure recovery regression
  run ds_guidance_by_qgf_s$s "$A:ds_s$s,$P:ds_agf_m4_s$s,$P:ds_qgf_s$s" "AB delayed sync,AB delayed sync + AGF M=4,AB delayed sync + QGF" recovery regression
  # 2. naive async: Vanilla / + QGF / + AGF M=4
  run naive_guidance_s$s "$A:naive_s$s,$P:naive_qgf_s$s,$P:naive_agf_m4_s$s" "Naive async,Naive async + QGF,Naive async + AGF M=4" success failure recovery regression guidance_skip
  run naive_guidance_by_qgf_s$s "$A:naive_s$s,$P:naive_agf_m4_s$s,$P:naive_qgf_s$s" "Naive async,Naive async + AGF M=4,Naive async + QGF" recovery regression
  # 3. naive async + guidance vs RTC + guidance (transitions from naive to RTC)
  run naive_vs_rtc_qgf_s$s "$P:naive_qgf_s$s,$P:rtc_qgf_s$s" "Naive async + QGF,RTC + QGF" success failure recovery regression underflow
  run naive_vs_rtc_agf_s$s "$P:naive_agf_m4_s$s,$P:rtc_agf_m4_s$s" "Naive async + AGF M=4,RTC + AGF M=4" success failure recovery regression
  # 4. one guidance, every real-time execution mode
  run execution_qgf_s$s "$P:ds_qgf_s$s,$P:naive_qgf_s$s,$P:rtc_qgf_s$s" "AB delayed sync + QGF,Naive async + QGF,RTC + QGF" success failure deadline_miss underflow
  run execution_agf_s$s "$P:ds_agf_m4_s$s,$P:naive_agf_m4_s$s,$P:rtc_agf_m4_s$s" "AB delayed sync + AGF M=4,Naive async + AGF M=4,RTC + AGF M=4" success failure deadline_miss
done
# 5. ideal sync + guidance (EXP009, s = 10 only) next to the real-time modes
run sync_to_realtime_qgf_s10 "$E9:qgf_s10,$P:ds_qgf_s10,$P:naive_qgf_s10,$P:rtc_qgf_s10" "Ideal sync + QGF,AB delayed sync + QGF,Naive async + QGF,RTC + QGF" success failure regression
run sync_to_realtime_agf_s10 "$E9:agf_m4_s10,$P:ds_agf_m4_s10,$P:naive_agf_m4_s10,$P:rtc_agf_m4_s10" "Ideal sync + AGF M=4,AB delayed sync + AGF M=4,Naive async + AGF M=4,RTC + AGF M=4" success failure regression
# 6. s = 10 (top row) vs s = 25 (bottom row)
run horizon_qgf "$P:ds_qgf_s10,$P:naive_qgf_s10,$P:rtc_qgf_s10|$P:ds_qgf_s25,$P:naive_qgf_s25,$P:rtc_qgf_s25" \
  "AB-DS + QGF S10,Naive + QGF S10,RTC + QGF S10|AB-DS + QGF S25,Naive + QGF S25,RTC + QGF S25" success failure
run horizon_agf "$P:ds_agf_m4_s10,$P:naive_agf_m4_s10,$P:rtc_agf_m4_s10|$P:ds_agf_m4_s25,$P:naive_agf_m4_s25,$P:rtc_agf_m4_s25" \
  "AB-DS + AGF S10,Naive + AGF S10,RTC + AGF S10|AB-DS + AGF S25,Naive + AGF S25,RTC + AGF S25" success failure
wait
echo "[videos] all done"
