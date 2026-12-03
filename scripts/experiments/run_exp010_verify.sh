#!/usr/bin/env bash
# EXP010 verification sweeps, one after the other (each: one rollout job per GPU; resumable, never overwrites).
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/setup/env.sh >/dev/null
for c in exp010_verify_exp007 exp010_verify_fixed exp010_verify_measured; do
  echo "[verify] $(date +%H:%M:%S) start $c"
  python -m qguided_rtc.evaluation.sweep --config configs/experiment/$c.yaml --gpus 0,1,2,3 || echo "[verify] $c: sweep returned $?"
done
echo "[verify] $(date +%H:%M:%S) all sweeps ended"
