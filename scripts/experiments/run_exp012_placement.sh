#!/usr/bin/env bash
# EXP012 (A6000 server): CPU placement of measured-latency jobs. Four sweeps of eight jobs each, one at a time on all
# eight GPUs (the load of a main run), unpinned and pinned alternating per policy, then the analysis with the decision
# rule fixed in D65. Nothing else should run on the machine meanwhile. Resumable: a finished sweep is skipped.
# The report goes outside the repository; it is regenerated into reports/a6000 for the commit.
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/setup/env.sh >/dev/null
say() { echo "[exp012] $(date '+%m-%d %H:%M:%S') $*"; }
# Written for the A6000 server (eight GPUs). On a machine with fewer GPUs it stops before anything is started:
# docs/handoff.md section 17 says what to run there instead.
[ "$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)" -ge 8 ] || {
    echo "[exp012] this launcher is the A6000 server's plan (GPUs 0-7) and this machine has fewer GPUs; see docs/handoff.md section 17"
    exit 1
}
for c in 605m_unpinned 605m_pinned 450m_unpinned 450m_pinned; do
    say "sweep exp012_placement_$c"
    python -m qguided_rtc.evaluation.sweep --gpus 0,1,2,3,4,5,6,7 --config configs/experiment/exp012_placement_$c.yaml \
      || say "SWEEP FAILED: $c"
done
say "analysis"
python -m qguided_rtc.analysis.placement_check --reports-dir "$QRTC_OUTPUT_ROOT/EXP012/report" || { say "ANALYSIS FAILED"; exit 1; }
say "EXP012 complete: 4 sweeps, 320 episodes"
