# Research log

Chronological, factual. Every result line points to a run directory under `$QRTC_OUTPUT_ROOT`.

## 2026-11-26 — Phase 0: project initialisation and SmolVLA LIBERO baseline

**Inspection.** DGX Station, 4× V100-32GB (sm_70), driver 570 (CUDA 12.8), Ubuntu 20.04, 40 threads, 251 GiB RAM,
1.2 TB free. No LeRobot, LIBERO data or SmolVLA files on the machine. Full record: `docs/environment.md`.

**Sources verified.**
- LeRobot (github.com/huggingface/lerobot): SmolVLA in `src/lerobot/policies/smolvla/`, LIBERO integration in
  `src/lerobot/sim/integrations/libero.py`, evaluation `lerobot-eval` (`scripts/lerobot_eval.py`), RTC in
  `src/lerobot/policies/rtc/`. Pinned release v0.7.0.
- LIBERO for LeRobot = PyPI `hf-libero` (github.com/huggingface/LIBERO), installed by `lerobot[libero]`.
- Checkpoints: `lerobot/smolvla_base` (generic, not LIBERO-finetuned), `lerobot/smolvla_libero` (LIBERO-finetuned,
  revision pinned by LeRobot's LIBERO CI), `HuggingFaceVLA/smolvla_libero` (older, different architecture),
  `lerobot/smolvla_libero_plus` (for LIBERO-Plus later). Chosen: `lerobot/smolvla_libero` @ `a24f1f38` (D3).
- Official config of the chosen checkpoint: chunk 50, execute 50, 10 Euler steps, 2 cameras 256² in training
  (env renders 360², policy resizes/pads to 512²), 8-D state, 7-D action, MEAN_STD normalisation.
- SmolVLA paper (arXiv 2506.01844, Table 2), SmolVLA 0.45B on LIBERO: Spatial 90, Object 96, Goal 92, Long 71,
  avg 87.3 (10 trials per task). Different training recipe from the chosen checkpoint (K9).

**Environment.** torch 2.14.1+cu126 (PyPI 2.15 is CUDA 13: no sm_70, needs driver ≥ 580), other packages pinned to
LeRobot v0.7.0's lock, hf-libero 0.1.5. `verify_environment.sh`: 0 failures.

**Smoke tests.**
- Tests 1–3 (`tests/smoke`, 6 tests): pass. Checkpoint: 500 tensors loaded exactly, 450.0 M params
  (446.8 M bf16, 3.3 M fp32), 0.93 GB after load, 1.08 GB peak. Chunk (1, 50, 7), finite; env-space actions
  within ≈[−1.03, 1.03]. Re-planning happens at steps 0 and 50, as the queue semantics require.
- Test 4 (`configs/experiment/smoke_test.yaml`, libero_spatial task 0, 5 episodes, seed 42), two runs:
  - `EXP000/libero/base/seed_42/run_20261126-172804_smoke_1cc9ff` (before the first commit): 4/5, chunk latency
    mean 468.9 ms, p95 487.6 ms, warm-up chunk 765 ms.
  - `EXP000/libero/base/seed_42/run_20261126-173044_smoke_b6ae83` (commit `93cd8d0`, clean): 4/5, mean 473.0 ms,
    p95 514.1 ms, warm-up 742 ms.
  - Both runs: episodes 0–3 succeed in 82/79/78/83 steps, episode 4 times out at 280 steps; identical per-episode
    outcomes and step counts across the two runs (same seed), latency differs by a few ms.

**EXP000 small-scale baseline** (`EXP000/libero/base/seed_42/run_20261126-173148_baseline3x10_ad2263`, commit
`93cd8d0`, task 0 of libero_spatial / libero_goal / libero_10, 10 episodes each, seed 42):
- Success: spatial 8/10, goal 10/10, libero_10 1/10, overall 19/30 = 63.3% (Wilson 95% CI 45.5–78.1%).
- Inference latency (162 steady-state chunks): mean 472.3 ms, median 466.4 ms, p95 504.0 ms; policy forward
  471.8 ms; warm-up chunk 776.6 ms; model load 5.6 s; GPU peak 1.08 GB; 414 s wall for 30 episodes.
- libero_10 failures all reach the 520-step cap. Videos show policy failures (hovering without grasping, dropping the
  can, wandering), not pipeline faults. One task is not comparable with the paper's Long-suite average (71%).
- Full four-suite cost estimate: ≈1.1–1.5 h per seed per V100 (upper bound ≈2.2 h). Not run (needs approval).

**Diagnostics** (scratch, not part of the baseline):
- EGL device *k* = CUDA device 3−*k* on this machine, so rendering ran on physical GPU 2 while CUDA used GPU 1 (K3);
  added `scripts/setup/egl_devices.py` and `mujoco_egl_device_id` in `metadata.json`.
- Latency profile: bf16 GEMMs use a MAGMA fallback kernel (≈76% of GPU time), ≈14k kernel launches per chunk, GPU
  busy ≈287 ms of ≈450 ms; a float32 cast gives ≈477 ms (K2).

## 2026-11-26 — Demo video convention

Project lead's format for demo videos: instruction at the very top, VLA information top-left, task information
top-right, success/failure shown at the end. Implemented as `qguided_rtc.evaluation.demo_video` (post-processes
LeRobot's raw renders using the run's own records; raw videos untouched) and called automatically by
`libero_eval` (`output.demo_videos: true`). Generated for all completed EXP000 runs (40 videos; 30 for the
baseline run). Runner integration checked with `run_20261126-181954_demo_check_7532bd` (1 episode, dirty tree,
not for reporting).
