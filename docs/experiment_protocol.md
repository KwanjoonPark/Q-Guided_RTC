# Experiment protocol

Applies to every LIBERO evaluation run by `qguided_rtc.evaluation.libero_eval` (Phase 0: method `base` only).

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
├── videos/<suite>_<task>/eval_episode_<k>.mp4      raw LeRobot renders (up to 10 episodes per task), untouched
└── demo_videos/<suite>_<task>/demo_episode_<k>.mp4 annotated demo videos (derived, see below)
```

- **Demo videos** (`qguided_rtc.evaluation.demo_video`, run automatically when `output.demo_videos: true`; for an
  existing run: `python -m qguided_rtc.evaluation.demo_video <run_dir>`): 720×720 view (2× upscaled agent-view
  render) under a header with the language instruction at the very top, VLA information at the top left (policy,
  checkpoint@revision, method / RTC / guidance, chunk / execute / flow steps, measured mean chunk latency + GPU) and
  task information at the top right (suite and task, episode / seed / init state, experiment and run ID, live step
  counter). The last frame is held for 2 s with a green **SUCCESS** ("goal reached at step N") or red **FAILURE**
  ("time limit reached (N/N steps)") banner. Frame *k* shows the scene after *k* env steps. Built only from files
  already in the run directory; existing demo videos are skipped unless `--overwrite`.
- Runs intended for reporting must start from a committed tree (`metadata.json: main_repo.dirty == false`).
- Failed runs keep their directory; `metadata.json: status` is `failed` with the error.
- Every reported number must point to a run directory. Summaries for docs/papers are copied into `reports/` with
  the run path.
