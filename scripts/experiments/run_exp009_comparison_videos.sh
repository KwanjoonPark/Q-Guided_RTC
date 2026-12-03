#!/usr/bin/env bash
# EXP009 comparison videos (recorded rollouts, 20 fps, same task / init state / seeds in every panel); CPU only.
# Episodes are chosen by rule, never by hand: the lowest episode per suite that satisfies the rule.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/setup/env.sh >/dev/null
export CUDA_VISIBLE_DEVICES=""
E9=exp009_official_guidance
OUT=$QRTC_OUTPUT_ROOT/EXP009/comparison_videos
CV="python -m qguided_rtc.evaluation.comparison_video --out-dir $OUT"
NOTE="Recorded rollouts at 20 fps, ideal sync (the simulator waits for the policy; inference time is not shown). Same task, init state, reset seed and sampling seed in every panel."
# Every video shows all three methods. Transition rules compare the first panel (Vanilla) with the last one, so the
# panel order decides which guided method the recovery / regression is selected by.
$CV --name vanilla_qgf_agf --note "$NOTE" --select success failure recovery regression \
  --panels "$E9:vanilla_s10,$E9:qgf_s10,$E9:agf_m4_s10" --labels "Vanilla,QGF (official),AGF M=4 (official)" &
$CV --name vanilla_agf_qgf --note "$NOTE" --select recovery regression \
  --panels "$E9:vanilla_s10,$E9:agf_m4_s10,$E9:qgf_s10" --labels "Vanilla,AGF M=4 (official),QGF (official)" &
wait
echo "[videos] all done"
