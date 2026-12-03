#!/usr/bin/env bash
# EXP006 comparison videos (recorded rollouts, 20 fps, same episodes); CPU only, after the main run.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/setup/env.sh >/dev/null
export CUDA_VISIBLE_DEVICES=""
E2=exp002_baseline_horizon_sweep; E5=exp005_delayed_sync_measured; E6=exp006_action_budget_matched
OUT=$QRTC_OUTPUT_ROOT/EXP006/comparison_videos
CV="python -m qguided_rtc.evaluation.comparison_video --out-dir $OUT"
NOTE="Recorded rollouts at 20 fps; holds are real env steps (zero end-effector delta). EXP005: step limit counts holds; EXP006: it counts actions only. EXP002: simulator paused during inference."
$CV --name ab_ds_s50_s25_s10 --note "$NOTE" --select success failure \
  --panels "$E6:ds_s50_action_budget,$E6:ds_s25_action_budget,$E6:ds_s10_action_budget" \
  --labels "AB-DS-S50 (EXP006),AB-DS-S25 (EXP006),AB-DS-S10 (EXP006)" &
$CV --name tc_vs_ab_ds --note "$NOTE" --select success failure \
  --panels "$E5:ds_s50_measured,$E5:ds_s25_measured,$E5:ds_s10_measured|$E6:ds_s50_action_budget,$E6:ds_s25_action_budget,$E6:ds_s10_action_budget" \
  --labels "TC-DS-S50 (EXP005),TC-DS-S25 (EXP005),TC-DS-S10 (EXP005)|AB-DS-S50 (EXP006),AB-DS-S25 (EXP006),AB-DS-S10 (EXP006)" &
$CV --name sync_tc_ab_3x3 --note "$NOTE" --select success failure \
  --panels "$E2:base_s50,$E2:base_s25,$E2:base_s10|$E5:ds_s50_measured,$E5:ds_s25_measured,$E5:ds_s10_measured|$E6:ds_s50_action_budget,$E6:ds_s25_action_budget,$E6:ds_s10_action_budget" \
  --labels "Sync-S50 (EXP002),Sync-S25 (EXP002),Sync-S10 (EXP002)|TC-DS-S50 (EXP005),TC-DS-S25 (EXP005),TC-DS-S10 (EXP005)|AB-DS-S50 (EXP006),AB-DS-S25 (EXP006),AB-DS-S10 (EXP006)" &
for s in 10 25; do  # recovery_s$s (rule recovery) was rendered first, while the S50 jobs were still running
  $CV --name recovery_after_limit_s$s --note "$NOTE" --select recovery_after_limit \
    --panels "$E5:ds_s${s}_measured,$E6:ds_s${s}_action_budget" --labels "TC-DS-S$s (EXP005),AB-DS-S$s (EXP006)" &
done
wait
echo "[videos] all done"
