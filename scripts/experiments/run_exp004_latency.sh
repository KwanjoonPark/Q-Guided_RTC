#!/usr/bin/env bash
# Orchestration as run (EXP004): latency benchmark + AGF cost probe alone on GPU 1 after the test sweeps.
cd "$(dirname "$0")/../.." || exit 1
source scripts/setup/env.sh
LOG=$QRTC_OUTPUT_ROOT
until [ -f "$LOG/EXP004_test.done" ]; do sleep 30; done
TS=$(date +%Y%m%d-%H%M%S)
eval "$(python -m qguided_rtc.utils.egl --env-for-gpu 1)"; export OMP_NUM_THREADS=8
python -m qguided_rtc.evaluation.latency_benchmark --config configs/experiment/exp004_a_sync_qgf.yaml > "$LOG/EXP004_latency_benchmark_$TS.log" 2>&1
cd "$QRTC_SCRATCH" && python probe_agf_update_cost.py > "$LOG/EXP004_agf_probe_$TS.log" 2>&1
echo "done $(date)" > "$LOG/EXP004_latency.done"
