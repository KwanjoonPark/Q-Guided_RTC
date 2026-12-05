#!/usr/bin/env bash
# A6000 server, step 2 of the plan agreed with the project lead on 2026-12-04 (D65): the ideal-sync runs, which do not
# depend on the latency. EXP013 (official checkpoint, exp013_official_horizon_sweep.yaml, 1,200 episodes) on GPUs 4-7;
# meanwhile the reproduction of EXP000 (exp000_baseline_reproduction.yaml, 30 episodes) on GPU 0, then of EXP002
# (exp002_baseline_horizon_sweep.yaml, 1,200 episodes) on GPUs 0-3. The V100's configs are used as they are; jobs are
# not pinned (EXP012). Resumable. The analyses write outside the repository; they are regenerated into reports/a6000.
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/setup/env.sh >/dev/null
say() { echo "[ideal-sync] $(date '+%m-%d %H:%M:%S') $*"; }
# Written for the A6000 server (eight GPUs). On a machine with fewer GPUs it stops before anything is started:
# docs/handoff.md section 17 says what to run there instead.
[ "$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)" -ge 8 ] || {
    echo "[ideal-sync] this launcher is the A6000 server's plan (GPUs 0-7) and this machine has fewer GPUs; see docs/handoff.md section 17"
    exit 1
}
(
    say "EXP013 sweep on GPUs 4-7"
    python -m qguided_rtc.evaluation.sweep --gpus 4,5,6,7 --config configs/experiment/exp013_official_horizon_sweep.yaml \
      || say "SWEEP FAILED: EXP013"
    python -m qguided_rtc.analysis.horizon_sweep --config configs/experiment/exp013_official_horizon_sweep.yaml \
      --reports-dir "$QRTC_OUTPUT_ROOT/EXP013/report" || say "ANALYSIS FAILED: EXP013"
    say "EXP013 finished"
) &
say "EXP000 on GPU 0"
( eval "$(python -m qguided_rtc.utils.egl --env-for-gpu 0)"
  python -m qguided_rtc.evaluation.libero_eval --config configs/experiment/exp000_baseline_reproduction.yaml ) \
  || say "RUN FAILED: EXP000"
say "EXP002 sweep on GPUs 0-3"
python -m qguided_rtc.evaluation.sweep --gpus 0,1,2,3 --config configs/experiment/exp002_baseline_horizon_sweep.yaml \
  || say "SWEEP FAILED: EXP002"
python -m qguided_rtc.analysis.horizon_sweep --config configs/experiment/exp002_baseline_horizon_sweep.yaml \
  --reports-dir "$QRTC_OUTPUT_ROOT/EXP002/report" || say "ANALYSIS FAILED: EXP002"
say "EXP002 finished"
wait
say "all ideal-sync runs finished"
