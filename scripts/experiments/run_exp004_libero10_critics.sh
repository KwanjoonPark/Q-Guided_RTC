#!/usr/bin/env bash
# Orchestration as run (EXP004): train the libero_10 Q critic and V control as soon as its collection record exists.
cd "$(dirname "$0")/../.." || exit 1
source scripts/setup/env.sh
QRUN=$1; VRUN=$2; LOG=$QRTC_OUTPUT_ROOT
until ls $QRTC_OUTPUT_ROOT/EXP004/libero/collect_s25/seed_1000/run_*_collect_*/tasks_completed.jsonl 2>/dev/null | xargs grep -l '"libero_10"' >/dev/null 2>&1; do sleep 30; done
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 python -m qguided_rtc.critics.train --config configs/training/critic_exp004.yaml --tasks libero_10/0 --run-dir "$QRUN" > "$LOG/EXP004_critic_Q_libero10.log" 2>&1 &
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 python -m qguided_rtc.critics.train --config configs/training/critic_exp004.yaml --tasks libero_10/0 --run-dir "$VRUN" --set critic.use_action=false > "$LOG/EXP004_critic_V_libero10.log" 2>&1 &
wait
echo "done $(date)" > "$LOG/EXP004_critic_libero10.done"
