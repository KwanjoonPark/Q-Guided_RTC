#!/usr/bin/env bash
# EXP011 verification before the main run: pre-flight on the real model (GPU 0) next to the fixed-delay verify sweep
# (GPUs 1-3; fixed delays do not depend on the machine load), then the measured-latency verify sweep on all four GPUs
# (the main run's load). Gate reports go outside the repository so that the tree stays clean while jobs record provenance.
set -uo pipefail
cd "$(dirname "$0")/../.."
source scripts/setup/env.sh >/dev/null
GATES=$QRTC_OUTPUT_ROOT/EXP011/gates
say() { echo "[verify] $(date '+%m-%d %H:%M:%S') $*"; }
say "pre-flight on GPU 0"
( eval "$(python -m qguided_rtc.utils.egl --env-for-gpu 0)"
  python scripts/evaluation/verify_exp011_rtc_strength.py --config configs/experiment/exp011_rtc_guidance_strength.yaml \
    --out "$QRTC_OUTPUT_ROOT/EXP011/verification/rtc_strength_checks.json" > "$QRTC_OUTPUT_ROOT/EXP011_preflight.log" 2>&1
  echo "[verify] pre-flight exit $?" ) &
say "sweep exp011_verify_fixed on GPUs 1,2,3"
python -m qguided_rtc.evaluation.sweep --gpus 1,2,3 --config configs/experiment/exp011_verify_fixed.yaml
wait
say "gate exp011_verify_fixed"
python -m qguided_rtc.analysis.rtc_guidance_strength --gate-only --reports-dir "$GATES/verify_fixed" --config exp011_verify_fixed || say "GATE FAILED: exp011_verify_fixed"
say "sweep exp011_verify_measured on GPUs 0,1,2,3"
python -m qguided_rtc.evaluation.sweep --gpus 0,1,2,3 --config configs/experiment/exp011_verify_measured.yaml
say "gate exp011_verify_measured"
python -m qguided_rtc.analysis.rtc_guidance_strength --gate-only --reports-dir "$GATES/verify_measured" --config exp011_verify_measured || say "GATE FAILED: exp011_verify_measured"
say "verification finished"
