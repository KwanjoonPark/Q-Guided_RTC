#!/usr/bin/env bash
# EXP007 comparison videos (recorded rollouts, 20 fps, same episodes; nothing inserted or re-timed); CPU only.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/setup/env.sh >/dev/null
export CUDA_VISIBLE_DEVICES=""
E6=exp006_action_budget_matched; E7=exp007_async_horizon_sweep
OUT=$QRTC_OUTPUT_ROOT/EXP007/comparison_videos
CV="python -m qguided_rtc.evaluation.comparison_video --out-dir $OUT"
NOTE="Recorded rollouts at 20 fps, measured latency, step limit counted in non-hold actions. Delayed sync holds for every chunk; naive async / RTC execute the current chunk while the next is computed (hold only for the first chunk and on buffer underflow)."
$CV --name naive_s50_s25_s10 --note "$NOTE" --select success failure \
  --panels "$E7:naive_s50_action_budget,$E7:naive_s25_action_budget,$E7:naive_s10_action_budget" \
  --labels "Naive-S50 (EXP007),Naive-S25 (EXP007),Naive-S10 (EXP007)" &
$CV --name rtc_s25_s10 --note "$NOTE" --select success failure \
  --panels "$E7:rtcid_s25_action_budget,$E7:rtcid_s10_action_budget" --labels "RTC-Id-S25 (EXP007),RTC-Id-S10 (EXP007)" &
for s in 25 10; do
  $CV --name ds_naive_rtc_s$s --note "$NOTE" --select success failure \
    --panels "$E6:ds_s${s}_action_budget,$E7:naive_s${s}_action_budget,$E7:rtcid_s${s}_action_budget" \
    --labels "AB-DS-S$s (EXP006),Naive-S$s (EXP007),RTC-Id-S$s (EXP007)" &
done
$CV --name ds_vs_naive_s50 --note "$NOTE" --select success failure \
  --panels "$E6:ds_s50_action_budget,$E7:naive_s50_action_budget" --labels "AB-DS-S50 (EXP006),Naive-S50 (EXP007)" &
$CV --name s10_deadline_miss_underflow --note "$NOTE" --select deadline_miss underflow \
  --panels "$E7:naive_s10_action_budget,$E7:rtcid_s10_action_budget" --labels "Naive-S10 (EXP007),RTC-Id-S10 (EXP007)" &
wait
echo "[videos] all done"
