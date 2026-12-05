# Experiment protocol

Applies to every LIBERO evaluation run by `qguided_rtc.evaluation.libero_eval` (Phase 0: method `base`; Phase 0.5:
execution-horizon arms `base_s50/25/10`, §6).

## 1. Evaluation conditions (E0)

| Setting | Value | Source |
|---|---|---|
| Policy | `lerobot/smolvla_libero` @ `a24f1f38`, `device=cuda`, no overrides | `configs/policy/smolvla.yaml` |
| Sampling | 10 Euler steps, noise `N(0, I)`, `NOISE_AT_ONE` convention | checkpoint config |
| Execution | chunk 50, execute 50, then re-plan (synchronous: the simulator waits during inference) | checkpoint config |
| Env | LeRobot `LiberoEnvConfig` defaults: `pixels_agent_pos`, 360×360 images, 20 Hz, relative EEF control, hard reset, fixed init states | `configs/benchmark/libero.yaml` |
| Step caps | spatial 280, object 280, goal 300, libero_10 520, libero_90 400 (+10 settle steps after reset, not counted) | `lerobot/sim/integrations/libero.py` |
| Episodes | 10 per task (LeRobot / published protocol); `batch_size=1`, sync envs | experiment config |
| Expected-config check | the runner asserts the loaded checkpoint config equals `configs/policy/smolvla.yaml: expected` (+ method overrides) and aborts otherwise | `check_policy_expectations` |

A result is "comparable to official numbers" only if all of the above hold and the full four-suite protocol
(400 episodes) is used. Subsets (like EXP000) are sanity checks, not reproductions of a suite average.

## 2. Seeds and determinism

- `seed` in the experiment config is passed as `--seed` to LeRobot: `set_seed(seed)` seeds Python, NumPy and torch
  once at start; then, for every task, rollout *k* (batch size 1) resets the env with seed `seed + k`.
- With `init_states=true`, episode *k* of a task starts from the suite's fixed initial state *k* (`init_state_index`
  in `episodes.csv`), independent of the seed. The seed affects the flow-matching noise (global torch RNG) and the
  simulator RNG.
- Tasks are evaluated sequentially in the order of `eval.suites` × `eval.task_ids`, so the torch RNG stream depends
  on the task list. Two methods are compared on identical episodes only with the same config apart from the method.
- GPU inference is not guaranteed bitwise deterministic (`cudnn.benchmark=True` is set by `eval_main`). Treat
  repeated runs as different samples; for method comparisons use paired episodes and report several seeds
  (the LeRobot docs recommend averaging 3 seeds).

## 3. Latency measurement

- Implemented in `src/qguided_rtc/evaluation/instrumentation.py` with runtime hooks; no LeRobot code is modified.
- Each region is timed as `torch.cuda.synchronize(); t0 = perf_counter(); ...; torch.cuda.synchronize(); t1`.
  Without the syncs the timer would only measure asynchronous kernel *launch* time.
- Reported regions (per `select_action` call, in `latency.csv`):
  - `chunk_ms` — **inference latency**: `_get_action_chunk` (image resize/pad, state pad, `sample_actions`).
  - `sample_actions_ms` — **policy forward time**: VLM prefix pass with KV cache + 10 denoising steps.
  - `select_action_ms` — the whole `select_action` call; on queue-pop steps this is the per-step overhead.
- **Warm-up:** the first `latency.warmup_chunks` (=1) chunk inferences of a run are flagged `is_warmup` and excluded
  from the steady-state statistics in `summary.json` (listed separately as `warmup_chunk_ms`).
- **Model loading:** `make_policy` is timed separately (`summary.json: model_load.load_s`).
- Statistics: mean, median, p95 (numpy linear interpolation), std, min, max over steady-state chunk calls.
- GPU memory: `torch.cuda.max_memory_allocated/reserved` per task (peak stats reset at each task start; PyTorch
  allocations only, EGL rendering memory is not included).
- `episode_wall_s` is the wall time of one `rollout()` call, including env reset (hard reset rebuilds the MuJoCo
  model), simulation, video frame rendering and inference. It is *not* a latency metric.
- Latencies are hardware-specific (V100 has no bf16 tensor cores); always report the GPU with them.

## 4. Success criterion

- Exactly LeRobot's: an episode is successful if LIBERO's `env.check_success()` (all BDDL goal predicates true)
  returns true at any step before the step cap. The episode terminates at the first success.
- `episodes.csv: success` is LeRobot's per-episode value from `eval_info.json`; `success_check` is recomputed from
  the rollout tensors by our hook and must agree (`summary.json: consistency.success_matches_rollout_check`).
- Confidence intervals: LeRobot's 95% Wilson interval (`success_rate_ci95_pct`).

## 5. Result storage rules

- One directory per run, created with `exist_ok=False` (a run directory is never reused or overwritten):

```text
$QRTC_OUTPUT_ROOT/<experiment_id>/<benchmark>/<method>/seed_<seed>/run_<YYYYmmdd-HHMMSS>[_<tag>]_<6 hex>/
├── config_resolved.yaml   project config + exact lerobot-eval command + parsed LeRobot config
├── metadata.json          status, start/end time, git commit + dirty flag (main repo, LeRobot), hf-libero
│                          version + commit, checkpoint id + revision, python/torch/CUDA/cuDNN, GPU, driver, seed, tasks
├── summary.json           success, CI, latency, memory, chunk shape, sampling steps (overall + per task)
├── episodes.csv           one row per episode
├── latency.csv            one row per select_action call
├── eval_info.json         LeRobot's own result file (unchanged)
├── task_descriptions.json LeRobot's task instructions
├── stdout.log, stderr.log fd-level copies of the process output
├── videos/<suite>_<task>/eval_episode_<k>.mp4      annotated demo videos (see below) -- open these
└── videos_raw/<suite>_<task>/eval_episode_<k>.mp4  LeRobot's raw renders, moved here unchanged after the run

$QRTC_OUTPUT_ROOT/<EXP>/demo_videos/<run label>/<method>/<suite>/task<t>_ep<k>_<SUCCESS|FAILURE>.mp4  + index.csv
        every demo video of the experiment, readable names (run label = run tag such as sweep / pilot / smoke;
        unique run ids only in index.csv); hard links, no extra disk
```

- **Demo videos** (`qguided_rtc.evaluation.demo_video`, run automatically when `output.demo_videos: true`; for an
  existing run: `python -m qguided_rtc.evaluation.demo_video <run_dir>`): 720×720 view (2× upscaled agent-view
  render) under a header with the language instruction at the very top, VLA information at the top left (policy,
  checkpoint@revision, method / RTC / guidance, chunk / execute / flow steps, measured mean chunk latency + GPU) and
  task information at the top right (suite and task, episode / seed / init state, experiment and run ID, live step
  counter). The last frame is held for 2 s with a green **SUCCESS** ("goal reached at step N") or red **FAILURE**
  ("time limit reached (N/N steps)") banner. Frame *k* shows the scene after *k* env steps. Built only from files
  already in the run directory; existing demo videos are skipped unless `--overwrite`.
- **Every episode is rendered** (project rule since 2026-11-27): `output.videos_per_task` defaults to `all`;
  LeRobot alone would render at most 10 per task. EXP002 (as run) rendered only episode 0 per task. Rendering adds
  ≈ 0.7–2.3 s of wall time per episode (outside the latency timers).
- **Video locations.** Since 2026-11-27 (`run_20261127-020514_video-layout-check_4170c8` onwards) the annotated video is
  written to LeRobot's default path `videos/…` and the raw render is moved to `videos_raw/…` (`episodes.csv`:
  `video_path` = annotated, `raw_video_path` = raw; `eval_info.json` keeps LeRobot's paths, which now resolve to the
  annotated files). Earlier runs keep raw renders in `videos/` and the annotated copy in `demo_videos/…/demo_episode_<k>.mp4`;
  both kinds are linked into `<EXP>/demo_videos/` (`python -m qguided_rtc.evaluation.demo_video --collect <EXP dir>`).
  Reason: the project lead opened the raw `videos/` files first, which have no annotations.
- Runs intended for reporting must start from a committed tree (`metadata.json: main_repo.dirty == false`).
- Failed runs keep their directory; `metadata.json: status` is `failed` with the error.
- Every reported number must point to a run directory. Summaries for docs/papers are copied into `reports/` with
  the run path.

## 6. Execution-horizon sweeps (EXP002 and later)

- **Arms** differ only in `policy.n_action_steps` (`configs/method/base_s*.yaml`); the runner asserts
  `chunk_size=50`, `num_steps=10` and the rest of the checkpoint config for every arm.
- **Pairing.** Every arm evaluates the same 40 tasks × episodes 0–9: same fixed initial state (`init_state_index =
  episode_index`), same env seed (`42 + k`), same per-episode sampling seed (`eval.rng: per_episode`, D12). The
  analysis verifies, per episode, identical env seed, sampling seed, init state and initial-observation fingerprint
  across arms, and reports how many first chunks are identical (they should all be: same observation, same noise).
- **Jobs.** One process per (arm, suite) on one GPU, rendering on the same GPU, 8 CPU threads; launched by
  `python -m qguided_rtc.evaluation.sweep --config <cfg>`; sweep record in
  `$QRTC_OUTPUT_ROOT/<EXP>/sweeps/sweep_<ts>/manifest.json` (+ one log per job). Re-running the same command resumes:
  only tasks without a complete record in some run's `tasks_completed.jsonl` are launched again.
- **Integrity gate** (`python -m qguided_rtc.analysis.horizon_sweep --config <cfg>`, refuses to write results
  otherwise): per arm exactly 40 × 10 unique episode ids, no duplicates, one horizon value, chunk size 50, re-plan
  steps exactly `0, s, 2s, …` in every episode, LeRobot success == recomputed success, no non-finite action;
  pairing fields identical across arms; duplicated task records (if any) agree; system-error runs listed separately
  from policy failures (a failed run's finished tasks count, its unfinished task is re-run).
- **Episode fields** (`episodes.csv` / `tasks_completed.jsonl`): `execution_horizon`, `n_policy_calls`,
  `generated_actions` (= calls × 50), `executed_actions` (= env steps), `unused_actions`, `action_utilization`
  (executed / generated), `inference_time_s` (sum of chunk latencies incl. a job's warm-up chunk, flagged by
  `includes_warmup_chunk`), `termination_reason` (`success` | `timeout` = step cap | `terminated_without_success`),
  `replan_steps_ok`, `rendered`, fingerprints.
- **Aggregation.** Suite / overall success = mean over episodes; with 10 episodes in every task this equals the
  unweighted mean of task success rates (checked). CIs: Wilson 95% (LeRobot's `wilson_interval`).
- **Paired statistics.** Per episode: both succeed / both fail / only the smaller horizon succeeds (improved) /
  only the larger succeeds (regressed). Exact two-sided McNemar on the discordant pairs (Holm-adjusted over the
  three arm pairs); 95% CI of the success-rate change by bootstrap over tasks (10,000 resamples; tasks are the
  clusters, so within-task correlation is kept). Single seed, 10 episodes per task: small differences are not
  claimed as effects.
- **Cost metrics.** Policy calls / episode, calls per 100 env steps, inference time per env step, mean inference
  time over successful episodes, and total inference time / number of successes ("cost per success"). Latency
  is measured with 4 jobs running concurrently (one per GPU) and is therefore comparable across arms, not to an
  idle machine; synchronous wall time is not a robot execution time.
- **Order is part of the initial state.** LIBERO re-samples fixed objects on every hard reset (D17); the scene of
  episode k depends on it being the (k+1)-th reset of a fresh env. Keep fresh-env-per-task, episodes 0..9 in order,
  `batch_size=1`, and resume by whole tasks; otherwise episodes are not paired with earlier runs.
- **Pairing tolerance.** Proprioceptive state must be identical; rendered initial images may differ by < 1.0 in their
  [0, 1]-scaled pixel sum (rare EGL pixel noise, D16). Report bitwise-identical counts and a sensitivity analysis on
  the exactly identical pairs.

## 7. Metric definitions and aggregation (`qguided_rtc.analysis.metrics`, reused by every experiment)

Computed only from what the runs recorded (`tasks_completed.jsonl` / `episodes.csv` / per-task chunk latencies);
anything not recorded is `N/A`, never imputed. Levels: **overall** (all episodes of a method), **suite**, **task**
(10 episodes). Unless stated, values are episode-weighted means within the group.

| Metric | Definition |
|---|---|
| Success rate | successes / episodes (LIBERO `check_success()`), 95% Wilson CI |
| Timeout rate | episodes that reached the suite's step cap without success / episodes |
| Success step (mean / median / p95) | env steps until the first success, **successful episodes only**; `N/A` if a group has none (never 0). The 10 settle no-op steps after reset are not counted. CI: task-cluster bootstrap (5,000) |
| Average episode steps | mean env steps over all episodes (timeouts count at the cap) |
| Paired success step | for a method pair (a → b), episodes with the same suite / task / episode index (same init state, env and sampling seed) that succeed under **both**; Δ = steps_b − steps_a; mean, median, task-bootstrap CI, counts faster / slower / equal, Wilcoxon signed-rank p (zero differences dropped). Removes the selection effect of comparing different success sets |
| Inference latency (mean / median / p95) | steady-state `_get_action_chunk` wall time (CUDA-synchronised), pooled over all chunks of the group, first chunk of each job excluded (warm-up reported separately) |
| Policy calls per episode | chunk generations per episode |
| NFE per episode | action-expert velocity evaluations = policy calls × `num_steps` (10 Euler steps per chunk, read from `config_resolved.yaml`); VLM prefix passes per episode = policy calls (reported separately). Valid because base sampling has no extra evaluations; guided methods must log NFE directly |
| Total inference time per episode | sum of the episode's chunk latencies (the first episode of a job includes the warm-up chunk) |
| Inference cost per success | total inference time of all episodes in the group / successes (`N/A` if 0); also the mean over successful episodes only |
| GPU peak memory | max over the group's tasks of `torch.cuda.max_memory_allocated` (reset at every task start; PyTorch allocations only, EGL rendering excluded); no per-episode value exists |
| Action utilization | Σ executed actions / Σ generated actions (ratio of sums; theory s / H) |
| Generated / executed / unused actions per episode | calls × `chunk_size` / env steps / generated − executed |
| Inference time per 100 env steps | 100 × Σ inference time / Σ env steps |
| Successful-episode wall-clock duration | mean `episode_wall_s` of successful episodes (synchronous simulation: reset + physics + inference + rendering); also without rendered episodes |
| Simulated success completion time | success step / control frequency. Control frequency = `env.fps` in `config_resolved.yaml` (20 Hz; robosuite `control_timestep` 0.05 s = 25 × 2 ms MuJoCo substeps, verified 2026-11-27): robot time if actions run at 20 Hz without pauses. **Synchronous variant** (hypothetical): + the episode's inference time, i.e. a robot that stops during every chunk inference |
| Success time = action time + inference wait | means over successful episodes (`metrics.success_time`, 2026-12-05). Action time = executed (non-hold) env steps until success / control frequency. Inference wait: under ideal sync (no chunk scheduler, or its `sync` mode; the simulator is paused during inference) the episode's inference time, so the success time equals the synchronous variant above; under the real-time modes (delayed sync, naive async, RTC; inference runs while the simulated clock advances) the hold steps (delayed-sync holds + buffer underflow) / control frequency |

## 8. Real-time chunking evaluation (EXP003, Phase 1) — fixed before Experiments B–E were launched

- **Execution loop.** `qguided_rtc.execution.chunk_scheduler.ChunkScheduler` replaces SmolVLA's action queue inside
  the unchanged LeRobot rollout (same env, initial states, reset order, per-episode seeds, preprocessing,
  normalisation, step cap and success detection as EXP002). Delays are counted in 20 Hz controller steps and are
  simulated by *when* a computed chunk is released, never by sleeping. Mode definitions: module docstring (D19).
- **Arms.** `sync` (= EXP002 `base_s25`), `delayed_sync` (holds d steps per re-plan), `naive_async`, `rtc`
  (paper / official guidance, full VJP) and `rtc_identity` (LeRobot v0.7.0 `RTCProcessor` as shipped). s = 25 unless
  stated; arms and overrides are listed in `configs/experiment/exp003_*.yaml`.
- **Fixed vs measured delay.** Experiments A–D use a fixed d: deadline misses and buffer underflow are impossible by
  construction, so these runs say nothing about real-time feasibility; they isolate the effect of a known delay.
  Experiment E uses the measured chunk latency (d = ceil(latency × 20 Hz), RTC guided with max of the last 10 delays)
  and is never pooled with fixed-delay results. Latency itself is reported from the controlled benchmark
  (`qguided_rtc.evaluation.latency_benchmark`), not from rollouts run concurrently (K22).
- **Initial-state identity (pairing) criterion**, applied to every EXP003 arm and to EXP002 `base_s25` as reference:
  identical episode id, env seed, per-episode sampling seed, init-state index and proprioceptive state; rendered
  initial images within `IMAGE_SUM_TOL` (D16). Bitwise image / first-chunk identity is reported, not required.
- **Equivalence criterion (Experiment A).** Two configurations are "equivalent" if every chunk and every executed
  action is bitwise identical, *except* that a trajectory may diverge after a step whose rendered observation differs
  by pixel noise (K24): identical executed actions up to the divergent chunk, the divergent chunk's inputs differing
  only through the image. Replay probes quantify that noise floor (D21).
- **Real-time metrics** (per episode in `episodes.csv`, aggregated by `metrics.realtime_metrics`; action norms are L2
  in the policy's normalised action space, 7-D; `_arm` = the 6 end-effector dims):

| Metric | Definition |
|---|---|
| Chunk boundary discontinuity | ‖a_first(new chunk) − a_last executed(previous chunk)‖ at every switch, mean / max per episode; holds are skipped (for delayed sync: last action before the hold vs first after) |
| Within-chunk step change | mean ‖a_t+1 − a_t‖ over consecutive steps from the same chunk (reference scale for the boundary jump; `boundary_to_within_ratio`) |
| Frozen-prefix error | mean over i < d of ‖A_new[i] − A_cur[s + i]‖: how far the new chunk is from the actions that were executed while it was computed (RTC's hard-masked region); N/A when d = 0 |
| Overlap error | mean over d ≤ i < H − s of ‖A_new[i] − A_cur[s + i]‖ (the soft-masked overlap) |
| Obs-to-action latency | release step − request step of every re-planned chunk (steps; ÷ 20 Hz in seconds) |
| Deadline miss rate | guided chunks with d_actual > d_estimate / guided chunks (measured delay only; 0 by construction for fixed d) |
| Buffer underflow | steps the controller had no planned action (current chunk exhausted before release) and held |
| Waiting time ratio | hold steps (delayed-sync holds + underflow) / env steps |
| NFE / VJP | NFE = chunks × 10 velocity evaluations (also counted by the guided processor); VJP = backward passes through the action expert (10 per guided chunk for `rtc`, 0 for `rtc_identity`) |
| Executed actions | chunk actions executed (holds excluded); action utilization = executed / generated |

- **Per-step records.** Every episode stores `trajectories/<suite>_<task>/episode_<k>.npz`: executed actions
  (normalised and env space), the source chunk and index of every step, every generated chunk, request / release
  steps, d estimate / actual and latency per chunk.

## 9. Critic and QGF evaluation (EXP004, Phase 2) — fixed before critic training and any QGF rollout

- **Tasks.** Task 0 of libero_spatial / libero_object / libero_goal / libero_10; frozen `lerobot/smolvla_libero`
  @ `a24f1f38`, H = 50, s = 25 synchronous (`configs/method/sync.yaml`), 10 flow steps, 20 Hz.
- **Initial states.** LIBERO has 50 per task. **0–9 = test** (the EXP002 / EXP003 evaluation episodes, default reset
  order, seed 42); **10–41 = critic training**, **42–49 = validation** (critic validation, guidance-weight selection,
  candidate-action test). Splits are by init state, so no init state is in two splits; the data builder refuses
  test states (`critics/data.py`). Collection and validation rollouts select their init states explicitly
  (`eval.init_state_ids`, cycled) and use their own seeds (collection 1000, weight sweep 2000, candidates 3000), so
  their noise never coincides with a test episode's. LIBERO's reset-order dependence of fixed objects (D17) makes
  collection episodes of the same init state differ slightly; that is variation, not leakage.
- **Data.** 100 synchronous rollouts per task (init states 10–49 cycled: 84 train, 16 validation episodes), every chunk's
  policy input (both 360×360 views, normalised state), every chunk, executed actions, request steps, outcome, step cap.
- **Transitions** (`critics/data.py`). One per chunk: s = policy input at the request step, a = chunk[:25] in the
  policy's normalised action space (the executed prefix; for the last chunk the planned actions after the episode end
  are kept, matching what the critic sees at inference), r = 1 on the last chunk of a successful episode else 0,
  done on every episode's last chunk (success or step-cap timeout: no bootstrap past a timeout), discount γ^{n} with
  n the env steps executed from the chunk (γ = 0.99 per env step), (s', a') = the next chunk of the same episode.
  Episodes with non-finite actions or another termination are system errors and are excluded and counted.
- **Critic** (`critics/model.py`, `configs/training/critic_exp004.yaml`; stated vs ours in D24): per task, 10 members,
  4-layer CNN on the two views at 64×64 + state + 25×7 chunk, MLP 128×3, Q̄ = mean − 0.5·std; SARSA TD with the
  pessimistic target ensemble, Adam 3e-4, clip 1.0, Polyak 0.005, 10k updates, batch 256, random-shift augmentation.
  The EMA (target) weights are the deployed critic. A V(s) control model (same pipeline, no action input) is trained
  on the same data.
- **Critic validation** (validation init states; `critics/validate.py`): TD residual; Q̄ vs MC return (Pearson,
  Spearman, MAE, 10-bin quantile calibration); AUROC for episode success (first chunk / all chunks) vs the V(s) control;
  Q̄ by outcome; ensemble std; ∇ₐQ̄ norms, non-finite counts, float64 finite-difference check; action sensitivity
  (Q̄ with the true chunk vs chunks of other states / Gaussian-perturbed chunks); candidate-action test: from each
  validation init state, 8 different first chunks (first-chunk noise seeds 0–7, the rest of the episode identical
  noise), executed to the end; Q̄(s₀, a_i) vs success.
- **QGF** (`guidance/qgf.py`): x̂₀ = x_t − time·v, g = ∇_{x̂₀} Q̄ on x̂₀[:25, :7] (identity Jacobian), ĝ = g·‖v‖/(‖g‖+ε)
  (norms over the real action dims of the whole chunk), v' = v − w·ĝ at every flow step, constant w.
- **Weight selection** (validation only): w ∈ {0.25, 0.5, 1, 2, 4} vs base on init states 42–49 × 2 (16 episodes per
  task and arm). The selected w maximises the success rate pooled over the 4 tasks (64 episodes); ties → smaller w.
  Per-task optima are reported but not used. The test runs are made once with the selected w; no weight is changed
  after seeing test results.
- **Experiment A (test).** Base s = 25 vs QGF(w*) vs QGF(w = 0) on init states 0–9 of the 4 tasks (seed 42, paired
  with EXP002 `base_s25`). QGF(w = 0) must reproduce the base arm bitwise (same chunks and actions; render noise
  aside, D21).
- **Experiment B (diagnostic).** Naive async (s = 25, d = 10) vs naive async + QGF(w*) with the *synchronous* critic,
  same test episodes. The critic scores x̂₀[:25] while the controller executes the new chunk from index 10; logged:
  Q̄ of both windows and the share of ‖∇Q̄‖² on the 10 indices that are never executed.
- **Metrics.** `analysis/metrics.py` plus per episode: Q̄ of the first chunk and all chunks, critic calls and time,
  ‖ĝ‖, ‖v‖, ‖∇Q̄‖, Q̄ gain of the Tweedie estimate along the flow (first → last step), non-finite guidance steps;
  paired first-chunk Q̄ difference (same state and noise across arms). Latency from the controlled benchmark.
