#!/usr/bin/env bash
# EXP011 comparison videos (recorded rollouts, 20 fps, same task / init state / seeds in every panel); CPU only.
# Episodes are chosen by rule, never by hand: the lowest episode per suite that satisfies the rule. Transition rules
# (recovery / regression / smoother_but_failed) compare the first panel with the last one, so the panel order decides
# which condition a transition is selected by. beta = 5 and naive async are EXP010's runs.
# Usage: bash scripts/experiments/run_exp011_comparison_videos.sh [max parallel jobs, default 6]
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/setup/env.sh >/dev/null
export CUDA_VISIBLE_DEVICES=""
JOBS=${1:-6}
E10=exp010_phase_a; E11=exp011_rtc_guidance_strength
OUT=$QRTC_OUTPUT_ROOT/EXP011/comparison_videos
NOTE="Recorded rollouts at 20 fps. RTC-Identity with the measured chunk latency; beta = max guidance weight (beta 5 and naive async: EXP010). Same task, init state, reset seed and sampling seed in every panel."
run() {  # name, panels, labels, rules...
  local name=$1 panels=$2 labels=$3; shift 3
  while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do sleep 2; done
  python -m qguided_rtc.evaluation.comparison_video --out-dir "$OUT" --overwrite --name "$name" --note "$NOTE" --panels "$panels" --labels "$labels" --select "$@" &
}
arm() { [ "$1" = 5 ] && echo "$E10:rtc_s$2" || echo "$E11:rtc_b$1_s$2"; }   # beta, horizon
for s in 10 25; do
  B1=$(arm 1 $s); B3=$(arm 3 $s); B5=$(arm 5 $s); B10=$(arm 10 $s); NV=$E10:naive_s$s
  # 1. the four guidance scales (transitions: beta 1 against beta 10)
  run beta_s$s "$B1,$B3,$B5,$B10" "RTC beta 1,RTC beta 3,RTC beta 5 (EXP010),RTC beta 10" success failure recovery regression deadline_miss
  # 2. no RTC, weak RTC, EXP010's RTC (transitions: naive async against beta 5)
  run naive_beta1_beta5_s$s "$NV,$B1,$B5" "Naive async (EXP010),RTC beta 1,RTC beta 5 (EXP010)" success failure recovery regression
  # 3. episodes only the lowest / only the highest scale solves
  run only_low_beta_succeeds_s$s "$B10,$B1" "RTC beta 10,RTC beta 1" recovery
  run only_high_beta_succeeds_s$s "$B1,$B10" "RTC beta 1,RTC beta 10" recovery
  # 4. the stronger guidance made the chunk switches smoother and the episode failed all the same
  run smoother_but_failed_s$s "$B1,$B10" "RTC beta 1,RTC beta 10" smoother_but_failed
done
# 5. the same scale at s = 10 and s = 25
for b in 1 3 5 10; do
  L=$([ $b = 5 ] && echo "RTC beta 5 (EXP010)" || echo "RTC beta $b")
  run horizon_beta$b "$(arm $b 10),$(arm $b 25)" "$L S10,$L S25" success failure recovery regression
done
# 6. every scale at s = 10 (top row) and s = 25 (bottom row)
run horizon_all "$(arm 1 10),$(arm 3 10),$(arm 5 10),$(arm 10 10)|$(arm 1 25),$(arm 3 25),$(arm 5 25),$(arm 10 25)" \
  "beta 1 S10,beta 3 S10,beta 5 S10,beta 10 S10|beta 1 S25,beta 3 S25,beta 5 S25,beta 10 S25" success failure
wait
echo "[videos] all done"
