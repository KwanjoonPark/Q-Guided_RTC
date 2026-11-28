# EXP002 — Full LIBERO baseline and execution-horizon sweep (Phase 0.5)

**Status: completed (2026-11-27).** 1,200 / 1,200 episodes, integrity checks passed. Base policy only: no RTC,
QGF, AGF, critic or adaptive sampling. (EXP001 is taken by the planned `main_comparison`, hence EXP002.)

## Objective

1. The full 40-task LIBERO success rate of the public SmolVLA checkpoint.
2. The effect of the execution horizon s (50 / 25 / 10) at a fixed prediction horizon H = 50.
3. The inference-frequency / latency cost of smaller s.
4. A fair, paired baseline for RTC / QGF / AGF, and the tasks where they could matter.

## Literature verification (local PDFs in `references/papers/`)

| Source | What it says | Relation to this experiment |
|---|---|---|
| SmolVLA (arXiv 2506.01844) §4.3 | Chunks of n = 50; "in simulation, we perform inference by sampling new observations and predicting a new action after each executed action"; 10 flow steps | The paper's main LIBERO numbers (Table 2: 90 / 96 / 92 / 71, avg 87.3) use **s = 1**, not the checkpoint default s = 50 |
| SmolVLA §4.7 + Table 13 "Action execution steps" | S / O / G / 10 / Avg: 1 → 89 / 94 / 85 / 53 / 80.3; 10 → 89 / 94 / 91 / 57 / 82.8; 30 → 76 / 91 / 74 / 42 / 70.8; 50 → 54 / 70 / 58 / 25 / 51.8 | Same knob as `n_action_steps`, but on **ablation models** ("trained from scratch without any pretraining on robotics data. The VLM backbone is frozen, and only the action expert is trained") — not `lerobot/smolvla_libero` |
| SmolVLA Table 12 "Action chunk size" | 1 / 10 / 30 / 50 / 100 → avg 50.0 / 84.0 / 78.5 / 80.3 / 74.5 | Varies H, which is fixed here |
| RTC (arXiv 2506.07339) §2 | H = prediction horizon; "only the first s ≤ H actions from each chunk are executed. We call s the execution horizon"; asynchronous constraint d ≤ s ≤ H − d | s here = `n_action_steps` (synchronous) |
| RTC §3 + Algorithm 1 | User sets a **minimum** execution horizon s_min; actual per-chunk horizon = max(d, s_min) | s_min only exists for asynchronous execution; it is not `n_action_steps` |
| RTC Appendix A.5, Table 4 | Real world: n = 5 steps, H = 50, **s_min = 25**, β = 5, b = 10; simulation: H = 8, s_min not used | Motivates the s = 25 arm |
| RTC §5 baselines | "Synchronous … executes s = 25 actions and then pauses while the new chunk is generated"; TE sparse s = 25; TE dense s = d | s = 25 synchronous is a standard control |
| LeRobot v0.7.0 source | `n_action_steps`: actions executed from each chunk before re-planning (`modeling_smolvla.py:256-288`); `RTCConfig.execution_horizon`: end of RTC's guided prefix (`rtc/modeling_rtc.py:255-274`, weights 1 → linear → 0), docs: "prefix capacity, not the amount of playback" | `RTCConfig.execution_horizon` corresponds to the paper's H − s, **not** s |

## Experimental configuration

| Item | Value |
|---|---|
| Checkpoint | `lerobot/smolvla_libero` @ `a24f1f380461b665158d52acd140152c79e8b36d` (LIBERO-finetuned) |
| Code | main repo `3ebda81` (clean) for all 12 jobs; LeRobot v0.7.0 `410c095e`; hf-libero 0.1.5; torch 2.14.1+cu126 |
| Prediction horizon H | 50 (`chunk_size`, asserted per run) |
| Execution horizons s | 50 / 25 / 10 (`configs/method/base_s{50,25,10}.yaml` → `--policy.n_action_steps`) |
| Sampling | 10 Euler flow steps (asserted), t = 1 (noise) → 0 |
| Benchmark | libero_spatial, libero_object, libero_goal, libero_10: 4 × 10 tasks × 10 episodes = 400 per arm, 1,200 total |
| Episode k of every task | fixed initial state k, env seed 42 + k, sampling seed `crc32(42:suite:task:k)` — identical in all arms |
| Execution | synchronous (`batch_size=1`, the simulator waits during inference), LeRobot step caps (280 / 280 / 300 / 520) |
| Seed | 42 (single seed) |
| GPUs | 4 × V100-32GB; one job (arm × suite) per GPU; CUDA and EGL rendering on the same physical GPU; 8 CPU threads per job |
| Videos | episode 0 of every task (pre-specified): 120 raw + 120 annotated demo videos. **Watch:** `$QRTC_OUTPUT_ROOT/EXP002/demo_videos/sweep/base_s{50,25,10}/<suite>/task<t>_ep0_<SUCCESS\|FAILURE>.mp4` (pilot / pre-flight runs under `pilot/`, `preflight-A*/`; index: `EXP002/demo_videos/index.csv`); inside a sweep run the annotated files are in `demo_videos/` and the raw LeRobot renders in `videos/` |
| Config | `configs/experiment/exp002_baseline_horizon_sweep.yaml` |

## Correctness validation

| Test | Status | Evidence |
|---|---|---|
| A — S50 equals Phase 0 | ✅ | S50 with LeRobot's global RNG on libero_spatial/0 (`run_20261126-235733_preflight-A_66ab9b`): 10 / 10 episodes bitwise identical to EXP000 (success, steps, action min/max to 9 digits); latency 473.8 / 514.6 ms vs 471.9 / 497.2 ms (mean / p95). Rendering on the compute GPU and 1 video per task do not change rollouts |
| A2 — per-episode RNG is order-independent | ✅ | spatial/0 episodes 0–1 bitwise identical after LIBERO-Goal, alone, and inside a pilot (`preflight-A2a`, `preflight-A2b`, `pilot`) |
| B — horizon semantics | ✅ | `tests/smoke/test_04_execution_horizon.py`: for s = 50/25/10 the chunk is (1, 50, 7), the first s calls return exactly `chunk[:, :s]`, re-plans at calls 0 and s, queue empty after reset, `n_action_steps > chunk_size` rejected. Runtime: `replan_steps_ok` (chunks generated exactly at steps 0, s, 2s, …) holds for all 1,200 episodes |
| B' — prediction horizon unchanged | ✅ | every chunk of every arm observed as (1, 50, 7); `chunk_size = 50`, `num_steps = 10` asserted per run |
| C — suite coverage | ✅ | 10 tasks in each of the 4 suites; ids and instructions in `reports/tables/EXP002_libero_tasks.{csv,md}` |
| D — pilot per horizon | ✅ | spatial/0 + libero_10/0 × 2 episodes per arm: no NaN/Inf, chunk shape (1, 50, 7), calls 2·11 / 4·21 / 8·52, peak 1.08 GB, logs and videos written |
| Same initial states | ✅ | per episode, identical across arms: env seed 400/400, sampling seed 400/400, init-state index 400/400, initial proprioceptive state 400/400; initial camera images bitwise identical 394/400, the other 6 within ≤ 0.024 of a [0,1]-scaled pixel sum (≈ 6 uint8 levels in a 360×360×3 image; see K24) |
| GPU / EGL mapping | ✅ | `python -m qguided_rtc.utils.egl`: EGL k = CUDA 3 − k; every used run has `metadata.json: system.devices.colocated = true` |
| 1,200 unique episodes | ✅ | 400 unique episode ids per arm, 0 duplicates, 0 missing, 0 failed runs (`reports/tables/EXP002_integrity.json`) |

## Results

All tables and figures are generated by `python -m qguided_rtc.analysis.horizon_sweep --config <cfg>` from the run
files (`reports/tables/EXP002_*`, `reports/figures/EXP002_*`).

### Table 1 — LIBERO success rate (%), 95% Wilson CI

| Method | Spatial | Object | Goal | Long | Average |
|---|---:|---:|---:|---:|---:|
| Base-S50 | 62.0 (52–71) | 60.0 (50–69) | 70.0 (60–78) | 53.0 (43–62) | **61.3** (56–66) |
| Base-S25 | 73.0 (64–81) | 80.0 (71–87) | 81.0 (72–87) | 69.0 (59–77) | **75.8** (71–80) |
| Base-S10 | 76.0 (67–83) | 91.0 (84–95) | 86.0 (78–91) | 71.0 (61–79) | **81.0** (77–85) |

Average = mean over all 400 episodes of an arm; it equals the unweighted mean of the 40 task success rates
because every task has 10 episodes (checked). Every failure was a timeout at the step cap (S50 155, S25 97,
S10 76); no episode ended without success before the cap.

### Table 2 — computational cost (V100, synchronous, 4 concurrent jobs)

| Method | Mean Latency | P95 Latency | Policy Calls/Episode | Inference Time/Episode | Episode Duration |
|---|---:|---:|---:|---:|---:|
| Base-S50 | 467.5 ms | 509.0 ms | 5.0 | 2.33 s | 12.4 s |
| Base-S25 | 476.2 ms | 517.3 ms | 8.5 | 4.04 s | 13.2 s |
| Base-S10 | 482.0 ms | 522.8 ms | 19.7 | 9.50 s | 18.5 s |

| Method | Action utilization | Calls / 100 env steps | Inference / env step | Inference / successful episode | Inference / success | Median latency | Warm-up | GPU peak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base-S50 | 91.4% | 2.19 | 10.2 ms | 1.58 s | 3.80 s | 463.7 ms | 732 ms | 1.08 GB |
| Base-S25 | 47.3% | 4.23 | 20.1 ms | 3.07 s | 5.34 s | 470.7 ms | 724 ms | 1.08 GB |
| Base-S10 | 19.6% | 10.18 | 49.1 ms | 7.46 s | 11.72 s | 478.6 ms | 739 ms | 1.08 GB |

Action utilization = executed / generated actions (theory 100 / 50 / 20%; S50 is lower than 100% because episodes
end inside a chunk). *Inference / successful episode* = mean inference time over successful episodes only;
*inference / success* = total inference time of all 400 episodes / number of successes. Latency = steady-state
`_get_action_chunk` (CUDA-synchronised; the first chunk of each job is the warm-up). Episode duration is the
synchronous wall time of a rollout (reset + simulation + inference; episode 0 of a task also renders video:
+0.7–2.3 s) — not a physical robot execution time.

### Table 4 — paired comparison (400 episode pairs; same initial state, env seed and sampling seed)

| Comparison | Improved Episodes | Regressed Episodes | Unchanged Episodes | SR Change (task-bootstrap 95% CI) | McNemar p (Holm) | Tasks +/−/= |
|---|---:|---:|---:|---:|---:|---:|
| S50 → S25 | 88 | 30 | 282 | +14.5 pts (+8.8, +20.0) | 8.6e-08 (1.7e-07) | 25 / 7 / 8 |
| S50 → S10 | 100 | 21 | 279 | +19.8 pts (+14.0, +25.8) | 1.6e-13 (4.8e-13) | 31 / 4 / 5 |
| S25 → S10 | 51 | 30 | 319 | +5.3 pts (+1.0, +10.0) | 0.026 (0.026) | 16 / 8 / 16 |

Improved = fails with the larger s, succeeds with the smaller s. Bootstrap: 10,000 resamples of the 40 tasks
(within-task correlation kept). Per-suite paired results: `reports/tables/EXP002_suite_paired.md`. Sensitivity:
restricted to the 394 pairs with bitwise-identical initial images, the changes are +15.0 / +20.6 / +5.6 pts
(McNemar p < 1e-6 / < 1e-6 / 0.018) — the conclusions do not depend on the 6 pixel-noise pairs.

Figures: `reports/figures/EXP002_fig1_overall_success`, `fig2_suite_success`, `fig3_horizon_vs_success`,
`fig4_policy_calls`, `fig5_success_vs_inference_time`, `fig6_task_heatmap` (`.png` / `.pdf`, each with `_data.csv`).

## Task-level analysis (Table 3: `reports/tables/EXP002_task_level.md`, Fig. 6)

- **Largest gains (S50 → S10):** Long 1 "cream cheese box and butter in the basket" 40 → 100 (S25 already 100);
  Goal 3 "open the top drawer and put the bowl inside" 40 → 100; Object 0 alphabet soup 40 → 90; Object 9 orange
  juice 50 → 100; Spatial 8 "bowl next to the plate" 20 → 70; Goal 8 "bowl on the plate" 60 → 100.
- **Regressions (S50 → S10):** at most −10 pts on single tasks (Spatial 9, Spatial 6, Long 8, Goal 9) — within
  10-episode noise. Largest S25 → S10 drops: Long 6 50 → 30 and Object 8 100 → 80.
- **Hard at every horizon (max ≤ 50%):** Spatial 5 "bowl on the ramekin" 0 / 10 / 0; Long 0 20 / 40 / 40; Long 6
  20 / 50 / 30; Long 4 40 / 30 / 50; Goal 6 "cream cheese in the bowl" 40 / 30 / 40.
- **Near ceiling at every horizon (≥ 90%):** Goal 0, 2, 4, 7 and Long 9.
- **LIBERO-10 task 0** (Phase 0: 1/10 at S50 with LeRobot's global RNG): 2 / 4 / 4 out of 10 at S50 / S25 / S10.
  Paired, S50 → S10 improves 3 episodes and regresses 1 (McNemar p = 0.63); mean steps 469 → 424. A smaller s
  helps a little but does not fix the task; it stays among the five hardest.
- **Failure types** (only from the pre-specified episode-0 videos, so not representative of all failures): all
  failures are timeouts. Spatial 5 (S10): the bowl is lifted from the ramekin but never carried to the plate.
  Goal 6 (S10): the policy grasps the bowl instead of the cream cheese (instruction grounding in a shared scene).
  Phase 0 libero_10/0 videos: hovering without a grasp, and dropping the can.

## Additional metrics (2026-11-27; same 1,200 episodes, no new rollouts)

Generated by `python -m qguided_rtc.analysis.horizon_sweep --config <cfg>` through the shared module
`qguided_rtc.analysis.metrics` (definitions: `docs/experiment_protocol.md` §7). Control frequency 20 Hz and 10 flow
steps were read from every run's `config_resolved.yaml`. Full tables: `reports/tables/EXP002_{master,suite,task}_metrics.csv`
(+ `.md` for master / suite) and `EXP002_paired_success_steps.csv`.

### Overall master table

| Method | SR % | Timeout % | Success step mean / median / p95 | Ep. steps | Latency mean / median / p95 | Calls / ep | NFE / ep | Inference / ep | Inference / success | GPU peak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Base-S50 | 61.3 | 38.8 | 145.4 / 124 / 266 | 227.2 | 467.5 / 463.7 / 509.0 ms | 5.0 | 50 | 2.33 s | 3.80 s | 1.08 GB |
| Base-S25 | 75.8 | 24.2 | 149.6 / 127 / 277 | 200.8 | 476.2 / 470.7 / 517.3 ms | 8.5 | 85 | 4.04 s | 5.34 s | 1.08 GB |
| Base-S10 | 81.0 | 19.0 | 150.8 / 128 / 282 | 193.4 | 482.0 / 478.6 / 522.8 ms | 19.7 | 197 | 9.50 s | 11.72 s | 1.08 GB |

| Method | Action util. | Generated / executed / unused per ep | Inference / 100 steps | Success wall clock (no video) | Sim. success time | Sim. success time incl. sync. inference pauses |
|---|---:|---:|---:|---:|---:|---:|
| Base-S50 | 91.4% | 249 / 227.2 / 21.4 | 1.02 s | 8.7 s (8.4 s) | 7.27 s (median 6.20, p95 13.32) | 8.85 s |
| Base-S25 | 47.3% | 424 / 200.8 / 223.5 | 2.01 s | 10.3 s (10.1 s) | 7.48 s (6.35, 13.84) | 10.55 s |
| Base-S10 | 19.6% | 985 / 193.4 / 791.3 | 4.91 s | 14.8 s (14.4 s) | 7.54 s (6.40, 14.09) | 15.00 s |

NFE = action-expert velocity evaluations (calls × 10); each call also runs one VLM prefix pass. Sim. success time =
success step / 20 Hz (robot time without pauses); the last column adds the episode's inference time (a robot that
stops during every inference; hypothetical).

### Suite level

| Suite | Method | SR % | Timeout % | Success step mean (median) | Calls / ep | NFE / ep | Inference / ep | Inference / success | Action util. | Sim. success time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Spatial | S50 / S25 / S10 | 62.0 / 73.0 / 76.0 | 38 / 27 / 24 | 105.7 (107) / 106.0 (107) / 104.3 (104) | 3.9 / 6.7 / 15.0 | 39 / 67 / 150 | 1.80 / 3.24 / 7.34 s | 2.90 / 4.43 / 9.66 s | 87.7 / 45.5 / 19.5% | 5.28 / 5.30 / 5.22 s |
| Object | S50 / S25 / S10 | 60.0 / 80.0 / 91.0 | 40 / 20 / 9 | 130.8 (128) / 139.8 (134) / 138.8 (133) | 4.2 / 7.2 / 15.5 | 42 / 72 / 155 | 2.01 / 3.45 / 7.35 s | 3.35 / 4.31 / 8.08 s | 90.5 / 46.6 / 19.5% | 6.54 / 6.99 / 6.94 s |
| Goal | S50 / S25 / S10 | 70.0 / 81.0 / 86.0 | 30 / 19 / 14 | 105.7 (92) / 108.9 (91) / 114.1 (92) | 3.5 / 6.2 / 14.4 | 35 / 62 / 144 | 1.71 / 2.95 / 6.75 s | 2.44 / 3.64 / 7.85 s | 92.9 / 47.0 / 19.5% | 5.28 / 5.44 / 5.71 s |
| Long | S50 / S25 / S10 | 53.0 / 69.0 / 71.0 | 47 / 31 / 29 | 260.8 (247) / 254.8 (244) / 260.3 (247) | 8.2 / 13.8 / 33.9 | 82 / 138 / 339 | 3.79 / 6.54 / 16.53 s | 7.16 / 9.47 / 23.28 s | 93.0 / 48.7 / 19.8% | 13.04 / 12.74 / 13.01 s |

Task level (120 rows): `reports/tables/EXP002_task_metrics.csv`. Success step is `N/A` for Spatial 5 under S50 and
S10 (no successful episode).

### Success step and paired success step

- Unpaired success step rises slightly with smaller s (145.4 → 149.6 → 150.8 steps overall), but each method's
  success set differs: smaller s converts hard episodes (long, previously timing out) into successes.
- On **common successes** the difference vanishes: S50 → S25 −0.7 steps (95% CI −2.8, +1.7; n = 215), S50 → S10
  +1.3 (−1.6, +4.3; n = 224), S25 → S10 −0.2 (−2.0, +1.6; n = 273), i.e. ≤ 0.07 s of robot time at 20 Hz. The only
  suite-level CI excluding 0 is Spatial S50 → S25 (−2.9 steps, −4.6 to −1.1). The Wilcoxon test for S50 → S25 overall
  (p = 0.001, median −1 step) detects a consistent one-step shift that is practically irrelevant.
- **Conclusion:** a shorter execution horizon does not make successful executions faster; its whole benefit is fewer
  timeouts (timeout rate 38.8 → 24.2 → 19.0%).

### Latency and computational efficiency

- Per-call latency does not depend on s (same forward pass); the pooled distribution is slightly faster for S50
  (Fig. 9: 467 vs 482 ms) because of GPU / CPU contention while the long S10 jobs ran — not a property of s.
- Cost scales with calls: NFE per episode 50 → 85 → 197; inference per 100 env steps (5 s of robot time at 20 Hz)
  1.02 → 2.01 → 4.91 s. A synchronous robot running S10 on this V100 would spend about as long thinking as moving:
  simulated success completion 7.5 s of motion becomes 15.0 s with inference pauses (S50: 7.3 → 8.9 s).
- Action utilization follows s / H (91.4 / 47.3 / 19.6%; S50 < 100% because episodes end inside a chunk); S10 discards
  791 predicted actions per episode. GPU peak memory is 1.08 GB for every arm (forward pass identical).

### New tables and figures

Tables: `EXP002_master_metrics.{csv,md}`, `EXP002_suite_metrics.{csv,md}`, `EXP002_task_metrics.csv`,
`EXP002_paired_success_steps.csv`. Figures (`reports/figures/`, `.png` / `.pdf` / `_data.csv`): `fig7_success_steps_by_suite`,
`fig8_success_step_distribution`, `fig9_latency_distribution`, `fig10_inference_time_per_episode`,
`fig11_action_utilization`, `fig12_paired_success_step_difference`. Reused: suite success rate = `fig2`, policy calls
per episode = `fig4`, success rate vs inference cost = `fig5`.

### Not extractable from the EXP002 raw data (N/A)

Per-episode GPU memory (only per-task peaks); executed action trajectories and every predicted chunk (only per-episode
action min / max) — so no smoothness / jerk, chunk-boundary discontinuity or inter-chunk consistency; sub-goal progress
in multi-object tasks; timing splits (pre-processing, VLM prefix vs. denoising steps, simulator vs. rendering);
CPU / GPU utilisation and energy; real-robot execution time; success step of tasks without successes.

### To record from Phase 1 on

Executed action per step and every predicted chunk with its step index (smoothness, boundary jumps, overlap
consistency between consecutive chunks — the quantities RTC targets); realised inference delay d, stalls and queue
length per chunk in the simulated asynchronous loop; per-chunk timing split (pre-processing, prefix pass, each
denoising step, guidance / VJP / critic gradient, post-processing); NFE including guidance forward / backward passes
and peak memory with autograd; critic values and guidance magnitudes per chunk (QGF / AGF); BDDL sub-goal events per
step; simulator vs. rendering time; a hash of fixed-object placements to verify pairing directly.

## Statistical notes and limitations

- One seed, 10 episodes per task. Per-task differences of ±10–20 pts are within noise (a 10-episode Wilson interval
  is ±25–30 pts); the conclusions rest on the 400-pair paired tests and the task bootstrap, not on single tasks.
- Episodes within a task share a scene and are correlated; the task-level bootstrap accounts for this, the
  McNemar test does not (it treats pairs as independent). Both agree for S50 vs S25/S10; S25 vs S10 is weaker
  (+5.3 pts, CI lower bound +1.0, p = 0.026), which is suggestive, not conclusive.
- Within an episode the noise *sequence* differs across arms after the first re-plan (S10 draws 4× more chunks);
  only the first chunk is shared. Horizon effects therefore include the effect of drawing new noise more often.
- Fixed-object placement in LIBERO depends on the reset index within an env (K23); pairing holds because every arm
  evaluates each task in a fresh env in the same episode order. This must be kept for future comparisons.
- Latency was measured with 4 jobs running at once. The small increase with smaller s (467 → 482 ms) is not a
  per-call effect of s (the forward pass is identical) and should not be interpreted; on an idle GPU a chunk takes
  ≈ 474 ms (Test A).
- `lerobot/smolvla_libero` is not the paper's LIBERO model and the paper evaluated at s = 1; neither the paper's
  Table 2 nor its Table 13 is reproduced or refuted here.

## Research questions

1. **Full-LIBERO performance of the public checkpoint:** 61.3% (95% CI 56–66) at its default s = 50
   (Spatial 62, Object 60, Goal 70, Long 53); 81.0% (77–85) at s = 10.
2. **Does a smaller s help?** Yes: +14.5 pts at s = 25 and +19.8 pts at s = 10 vs s = 50 (paired, p < 1e-7,
   bootstrap CIs exclude 0). From 25 to 10 the gain is smaller (+5.3 pts) and only marginally significant.
3. **Where is the effect largest?** LIBERO-Object (+31 pts S50 → S10, all 10 tasks improved), then Long (+18),
   Goal (+16), Spatial (+14).
4. **LIBERO-10 task 0:** modest, non-significant improvement (2 → 4 / 10); it remains hard.
5. **Cost of a smaller s:** 4.0× more policy calls per episode (5.0 → 19.7), 4.1× inference time per episode
   (2.33 → 9.50 s), 4.8× inference per env step (10.2 → 49.1 ms), 3.1× inference per success (3.80 → 11.72 s).
   At 20 Hz control a 10-step execution window lasts 0.5 s, about the V100 inference time (0.47 s), so synchronous
   S10 on a robot would pause for roughly as long as it moves.
6. **Same trend as SmolVLA Table 13?** Same direction and similar level at s = 10 (81.0 vs 82.8); at s = 50 this
   checkpoint degrades less (61.3 vs 51.8). Different models (pretrained + full fine-tune vs from-scratch ablation),
   so only the qualitative trend is comparable.
7. **Baseline execution horizon for RTC:** see the recommendation below.
8. **Useful tasks for QGF / AGF:** mid-range tasks with headroom at every s — Long 0, Long 4, Long 6, Goal 6,
   Spatial 4 (40–60%) — and the near-zero Spatial 5 as a stress case. They are candidates for development analysis
   only: the final benchmark stays all 40 tasks. Critic training data must not reuse the evaluation initial states
   (episodes use init states 0–9 of the 50 per task; LIBERO demonstrations / rollouts for critics should come from
   other states, e.g. 10–49, and the overlap between demo initial states and `init_files` still has to be checked).

## Recommended RTC configuration (Phase 1)

- **Prediction horizon:** H = 50 (the checkpoint's `chunk_size`; unchanged).
- **Inference delay** (controller steps at 20 Hz, d = ⌈latency / 50 ms⌉): measured V100 chunk latency
  0.47–0.52 s → **d ≈ 10** (p95 ≈ 11). Conditions: d ∈ {0 (ideal reference), 5, 10 (measured V100), 15–20
  (slower hardware / remote inference)}; constraint d ≤ s ≤ H − d.
- **Execution horizon (RTC paper s / s_min, = `n_action_steps` for synchronous controls):** primary **s = 25**
  (RTC's real-world s_min; allows d up to 25), secondary s = 10 (only valid for d ≤ 10). RTC's guided prefix in
  LeRobot is `RTCConfig.execution_horizon` = H − s (25 for s = 25), not s.
- **Required control baselines (same tasks, init states, seeds):** synchronous S50 (checkpoint default),
  synchronous S25 and S10 (zero-delay references = EXP002 rows), synchronous with pauses under the same d (same
  success as EXP002 in simulation, but longer episodes), naive asynchronous execution with delay d without
  inpainting (switch to the new chunk after d steps), and RTC (guided inpainting) at the same d and s.
- Because S50 is far below S25 / S10, method gains for QGF / AGF should be reported against S25 (and S10), not only
  against the checkpoint default, to avoid attributing the horizon effect to guidance.

## Resource usage

| Item | Value |
|---|---|
| Main sweep wall time | 88 min (2026-11-27 00:05:44 → 01:33:58) |
| GPU time per GPU | GPU 0 71.5 min, GPU 1 88.2 min, GPU 2 73.1 min, GPU 3 79.6 min |
| Total GPU hours | 5.21 (estimate before the run: 4.7 typical, ≤ 8.0 upper bound) |
| Job durations | S50: 34.0 / 16.9 / 20.8 / 18.0 min (Long / Goal / Spatial / Object); S25: 35.8 / 17.5 / 21.4 / 19.1; S10: 52.4 / 23.7 / 28.0 / 24.8 |
| Pre-flight + pilot | 6 runs, 9.8 GPU-min (reported separately, not part of the 1,200 episodes) |
| Disk | 187 MB in `outputs/EXP002` (240 videos, logs, CSVs); 1.6 MB of tables / figures in `reports/` |

## Runs

- Sweep: `$QRTC_OUTPUT_ROOT/EXP002/sweeps/sweep_20261127-000544/manifest.json` (12 jobs, all exit 0, one attempt);
  run directories `EXP002/libero/base_s{50,25,10}/seed_42/run_20261127-*_sweep_*`.
- Pre-flight / pilot (separate, not aggregated): `run_20261126-235733_preflight-A_66ab9b`,
  `run_20261127-000119_preflight-A2a_852922`, `run_20261127-000119_preflight-A2b_a6c514`,
  `run_20261127-000119_pilot_861b25` (S50), `run_20261127-000119_pilot_26770e` (S25), `run_20261127-000200_pilot_6ec28a` (S10).

## Reproduction

```bash
source scripts/setup/env.sh
python -m pytest tests/unit -q && python -m pytest tests/smoke -s -q            # incl. execution-horizon test
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp002_baseline_horizon_sweep.yaml --list-tasks
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp002_baseline_horizon_sweep.yaml --dry-run
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp002_baseline_horizon_sweep.yaml   # resumable
python -m qguided_rtc.analysis.horizon_sweep --config configs/experiment/exp002_baseline_horizon_sweep.yaml
# one arm / one suite by hand (physical GPU 1, rendering co-located):
eval "$(python -m qguided_rtc.utils.egl --env-for-gpu 1)"
python -m qguided_rtc.evaluation.libero_eval --config configs/experiment/exp002_baseline_horizon_sweep.yaml \
    --method base_s25 --set "eval.suites=[libero_goal]"
```

## Stop-and-go comparison videos (added 2026-11-29, no new rollouts)

The rollout and demo videos show one frame per env step at 20 fps, so the synchronous inference wait is invisible.
`python -m qguided_rtc.evaluation.stop_and_go_video --config configs/experiment/exp002_baseline_horizon_sweep.yaml`
inserts each chunk's recorded latency as frozen frames and shows S50 / S25 / S10 side by side
(`$QRTC_OUTPUT_ROOT/EXP002/stop_and_go/<suite>_task<t>_ep0_S50-S25-S10.mp4`, timeline JSON, `index.csv`). A
visualisation of the recorded synchronous rollouts, not a hold-action rollout.

| Episode | S50 | S25 | S10 (completion on the 20 Hz clock incl. inference wait) |
|---|---:|---:|---:|
| libero_spatial/1/0 | 6.85 s | 7.85 s | 10.70 s |
| libero_object/1/0 | 7.50 s | 8.45 s | 11.75 s |
| libero_goal/2/0 | 5.35 s | 6.05 s | 8.50 s |
| libero_10/1/0 | 14.30 s | 16.15 s | 31.20 s |

