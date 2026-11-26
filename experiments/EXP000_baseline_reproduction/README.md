# EXP000 — SmolVLA LIBERO baseline reproduction (E0)

**Status: small-scale evaluation completed (2026-11-26). Full four-suite evaluation not run (awaiting approval).**

## Objective

Establish a trustworthy, reproducible E0 baseline: the LIBERO-finetuned SmolVLA evaluated with LeRobot's official
LIBERO pipeline, unchanged, with success, latency and provenance recorded. All later methods (E1–E5) are compared
against this pipeline.

## Experimental configuration

| Item | Value |
|---|---|
| Configs | `configs/experiment/smoke_test.yaml`, `configs/experiment/exp000_baseline_reproduction.yaml` (+ `policy/smolvla`, `benchmark/libero`, `method/base`) |
| Code | main repo commit `93cd8d0` (clean tree), LeRobot v0.7.0 `410c095e`, hf-libero 0.1.5 |
| Hardware | 1 × Tesla V100-DGXS-32GB (`CUDA_VISIBLE_DEVICES=1`; rendering on physical GPU 2, see K3), driver 570.133.07 |
| Software | Python 3.12.16, torch 2.14.1+cu126 (CUDA 12.6, cuDNN 9.10.2), transformers 5.22.1, mujoco 3.8.1, robosuite 1.4.0 |
| Method | base: no RTC, no guidance, checkpoint defaults |
| Sampling / execution | 10 Euler steps; chunk 50, execute all 50, then re-plan (synchronous) |
| Env | LeRobot `LiberoEnvConfig` defaults (360×360, 20 Hz, relative EEF, hard reset, fixed init states) |
| Episodes | 10 per task, `batch_size=1`; episode *k* uses init state *k* and seed 42+*k* |
| Seed | 42 |

### Task selection

Task 0 of `libero_spatial`, `libero_goal` and `libero_10` (LIBERO-Long). They were chosen before any result was
seen, to avoid cherry-picking. Three of the four suites in the checkpoint's training data are covered: spatial
reasoning, goal-conditioned manipulation and long-horizon two-object manipulation. `libero_object` was left out
because it is the easiest suite in the SmolVLA paper (96%) and the least informative for later method comparisons.
`libero_90` is not in the training data. LeRobot applies `task_ids` to every listed suite, so the subset is a single
official `lerobot-eval` invocation.

## Checkpoint

`lerobot/smolvla_libero` @ `a24f1f380461b665158d52acd140152c79e8b36d`: LIBERO-finetuned from
`lerobot/smolvla_base` on `lerobot/libero`, full fine-tune, 25k steps, batch 32. It is the revision LeRobot v0.7.0
pins for its LIBERO CI (D3). It has 450.0 M parameters (446.8 M bf16, 3.3 M fp32); `test_02_model` verifies that
all 500 checkpoint tensors are loaded unchanged.

## Evaluation method

`python -m qguided_rtc.evaluation.libero_eval --config <cfg>` calls LeRobot's `eval_main` with
`lerobot-eval --policy.path=lerobot/smolvla_libero --policy.pretrained_revision=a24f1f38… --env.type=libero
--env.task=<suites> --env.task_ids=[0] --eval.n_episodes=10 --eval.batch_size=1 --eval.use_async_envs=false
--seed=42 --rename_map={image→camera1, image2→camera2} …` (the full command is in each run's
`config_resolved.yaml`). Success is LIBERO's `check_success()`; latency is CUDA-synchronised
(`docs/experiment_protocol.md`).

## Results

Runs, all under `$QRTC_OUTPUT_ROOT/EXP000/libero/base/seed_42/`:

| Run | Purpose | Commit | Status |
|---|---|---|---|
| `run_20261126-172724_smoke_5396a1` | smoke test (Test 4) | none | failed before evaluation (runner bug, fixed) |
| `run_20261126-172804_smoke_1cc9ff` | smoke test (Test 4) | none (pre-commit) | completed, superseded |
| `run_20261126-173044_smoke_b6ae83` | smoke test (Test 4) | `93cd8d0` | completed |
| `run_20261126-173148_baseline3x10_ad2263` | **small-scale baseline** | `93cd8d0` | completed |
| `run_20261126-181954_demo_check_7532bd` | check that the runner writes demo videos (1 episode) | `3808c0e` + uncommitted demo-video code (`dirty: true`) | completed, not for reporting |

### Smoke test (Test 4): libero_spatial task 0, 5 episodes

4/5 successes in both completed runs. Episodes 0–3 succeed in 82/79/78/83 steps; episode 4 times out at 280 steps.
Steady-state chunk latency: mean 473.0 ms, p95 514.1 ms (`b6ae83`). One action chunk has shape (1, 50, 7);
no NaN/Inf; videos saved for all 5 episodes.

### Small-scale baseline: 3 tasks × 10 episodes (`run_20261126-173148_baseline3x10_ad2263`)

| Task | Instruction | Episodes | Successes | Success rate (95% Wilson CI) | Mean latency | Median | P95 latency | Mean steps | Mean episode wall time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| libero_spatial / 0 | pick up the black bowl between the plate and the ramekin and place it on the plate | 10 | 8 | 80% (49–94%) | 471.9 ms | 469.5 ms | 497.2 ms | 119.9 | 8.6 s |
| libero_goal / 0 | open the middle drawer of the cabinet | 10 | 10 | 100% (72–100%) | 472.6 ms | 463.6 ms | 501.3 ms | 126.8 | 7.2 s |
| libero_10 / 0 | put both the alphabet soup and the tomato sauce in the basket | 10 | 1 | 10% (2–40%) | 472.3 ms | 466.5 ms | 510.6 ms | 494.8 | 25.1 s |
| **All** | | **30** | **19** | **63.3% (45.5–78.1%)** | **472.3 ms** | **466.4 ms** | **504.0 ms** | 247.2 | 13.6 s |

Other required metrics (whole run):

| Metric | Value |
|---|---|
| Inference latency (`_get_action_chunk`, 162 steady-state chunks) | mean 472.3 ms, median 466.4 ms, p95 504.0 ms, std 15.2 ms, min 456.6 ms, max 538.7 ms |
| Policy forward time (`sample_actions`: VLM prefix + 10 Euler steps) | mean 471.8 ms, p95 503.4 ms |
| Warm-up (first chunk of the run, excluded above) | 776.6 ms |
| Per-step `select_action` on queue-pop steps (7,252 calls) | mean 2.0 ms, p95 2.4 ms |
| Model loading (`make_policy`) | 5.6 s (HF cache warm) |
| Action chunk size / executed per chunk / sampling steps | 50 / 50 / 10; observed chunk shape (1, 50, 7) |
| GPU peak memory (PyTorch) | 1.08 GB allocated, 1.11 GB reserved (0.93 GB after load); EGL rendering ≈0.7 GB on another GPU, not included |
| Wall time | 414 s for 30 episodes (incl. hard resets, rendering, video) |
| NaN / Inf | none (0 non-finite chunks, 0 non-finite actions) |
| Videos | all EXP000 demo videos collected in `$QRTC_OUTPUT_ROOT/EXP000/demo_videos/<baseline3x10\|smoke\|smoke_2\|demo_check>/base/<suite>/` (+ `index.csv`); per run: 30 raw mp4 in `videos/<suite>_0/eval_episode_<k>.mp4`; 30 annotated demo videos in `demo_videos/<suite>_0/demo_episode_<k>.mp4` (generated 2026-11-26 after the run, from the run's own files) |

## Observations

- **The pipeline works end to end and is wired correctly.** 18/20 on the spatial and goal tasks would not happen
  with a wrong camera mapping, wrong image orientation or broken normalisation. LeRobot's success flags and our
  independent recomputation from the rollout tensors agree for all 30 episodes.
- **libero_10 task 0 is weak (1/10).** All 9 failures run to the 520-step cap. The videos show policy failures,
  not rendering or control problems. In episode 0 the arm hovers around the middle cartons for ~400 steps without
  grasping. In episode 5 it lifts the soup can, loses it, and wanders near the basket. The one success places both
  objects in 268 steps. One task with 10 episodes cannot be compared with the paper's Long-suite average.
- **Latency is flat across tasks** (≈472 ms mean, ≈500 ms p95) and dominated by `sample_actions`. Image prep adds
  < 1 ms. A diagnostic profile (`scratch/profile_chunk_latency.py`, not part of the baseline) shows why. ≈76% of
  GPU kernel time is bf16 GEMMs running in a MAGMA fallback kernel (`magma_sgemmEx_kernel<float, bf16>`, no
  tensor cores on V100). The ≈14k kernel launches per chunk leave the GPU idle for roughly a third of the wall
  time (summed kernel time ≈287 ms vs ≈450 ms wall). A float32 cast is not faster (≈477 ms).
- At 20 Hz control, a 0.47 s chunk inference equals ≈9.4 control steps. That is the inference delay *d* an RTC
  experiment on this hardware would face (Phase 1).
- Repeated smoke runs with the same seed produced identical per-episode outcomes and step counts.

## Comparison with official numbers

| Source | Spatial | Object | Goal | Long | Avg | Comparable? |
|---|---:|---:|---:|---:|---:|---|
| SmolVLA paper, SmolVLA 0.45B (arXiv 2506.01844, Table 2; 10 tasks × 10 trials per suite) | 90 | 96 | 92 | 71 | 87.3 | **No**: different checkpoint and training recipe (action expert only, `physical-intelligence/libero`), full suites |
| This run, task 0 only (10 trials) | 80 | – | 100 | 10 | – | single tasks; CIs ±25–30 pts |

The spatial and goal tasks fall within or near the paper's suite level. The long task is far below the paper's
suite average, but a single task says little about a suite average and LIBERO-Long tasks differ widely in
difficulty. LeRobot publishes no success rate for `lerobot/smolvla_libero` (its CI checks only that the pipeline
runs). Whether this checkpoint reaches the paper's level can only be answered by the full protocol: 4 suites ×
10 tasks × 10 episodes, ideally 3 seeds.

### Estimated cost of the full LIBERO evaluation (not run)

From the measured per-step cost (≈48 ms per env step including sim, two 360² renders, video frame and
preprocessing; ≈1.2 s per hard reset; 0.47 s per chunk), per seed on one V100 with `batch_size=1`:

| Suite | Tasks × episodes | Estimate (mostly successful) | Upper bound (all time out) |
|---|---|---:|---:|
| libero_spatial | 10 × 10 | ≈15 min | ≈29 min |
| libero_object | 10 × 10 | ≈15 min (not measured; assumed like spatial, same 280-step cap) | ≈29 min |
| libero_goal | 10 × 10 | ≈12 min | ≈31 min |
| libero_10 | 10 × 10 | ≈25–42 min | ≈45 min |
| **Total per seed** | 400 | **≈1.1–1.5 h** | **≈2.2 h** |

3 seeds run in parallel on 3 of the 4 GPUs take ≈1.5–2.5 h of wall time. Simulation is CPU-bound, and 40 threads
are enough. Storage is ≈100 MB of video per seed.

## Limitations

- 3 tasks × 10 episodes, 1 seed: the confidence intervals are wide and the subset is not a suite average.
- Checkpoint ≠ the paper's LIBERO checkpoint; no published per-task reference exists for it.
- Latencies are V100-specific (bf16 without tensor cores, slow CPU launch path); do not compare across GPUs.
- Synchronous execution: the simulator waits during inference, so latency does not affect success here.
- GPU inference is not guaranteed bitwise deterministic (K14), although the repeated smoke runs matched.

## Conclusion

The E0 pipeline (official LeRobot evaluation of `lerobot/smolvla_libero` on LIBERO) is installed, pinned, verified
and instrumented. It produces sensible behaviour on spatial and goal tasks and a clear failure mode on one
long-horizon task. Each run records its provenance, success, latency and videos automatically. It is ready to be
the reference for E1–E5. A claim that the published SmolVLA performance is reproduced needs the full four-suite
evaluation, which has not been run.

## Next steps

1. (Needs approval) Full four-suite E0: 400 episodes × 3 seeds (`--set "eval.suites=[libero_spatial,libero_object,libero_goal,libero_10]" eval.task_ids=null seed=<s>`).
2. Decide whether rendering should be co-located with compute (`MUJOCO_EGL_DEVICE_ID`, K3) before the full run, and
   keep the choice fixed for all methods.
