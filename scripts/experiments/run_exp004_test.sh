#!/usr/bin/env bash
# Orchestration as run (EXP004): controlled latency benchmark and AGF cost probe alone on GPU 1, then test sweeps A, B.
cd "$(dirname "$0")/../.." || exit 1
source scripts/setup/env.sh
LOG=$QRTC_OUTPUT_ROOT; TS=$(date +%Y%m%d-%H%M%S)
(eval "$(python -m qguided_rtc.utils.egl --env-for-gpu 1)"; export OMP_NUM_THREADS=8
 python -m qguided_rtc.evaluation.latency_benchmark --config configs/experiment/exp004_a_sync_qgf.yaml > "$LOG/EXP004_latency_benchmark_$TS.log" 2>&1
 cd "$QRTC_SCRATCH" && python probe_agf_update_cost.py > "$LOG/EXP004_agf_probe_$TS.log" 2>&1)
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp004_a_sync_qgf.yaml --gpus 1,1,2,2,3,3 > "$LOG/EXP004_scheduler_A_$TS.log" 2>&1
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp004_b_async_qgf.yaml --gpus 1,1,2,2,3,3 > "$LOG/EXP004_scheduler_B_$TS.log" 2>&1
echo "done $(date)" > "$LOG/EXP004_test.done"
