# Known issues

Status legend: **open** (unresolved / limitation), **mitigated** (workaround in place), **resolved**.

## Environment / hardware

| # | Issue | Status | Details / workaround |
|---|---|---|---|
| K1 | LeRobot's locked torch 2.15.0 cannot run here | mitigated | PyPI torch 2.15 is a CUDA 13 build: needs driver ≥ 580 and has no sm_70 (V100) kernels. We use 2.14.1+cu126 (D4). Re-evaluate when the driver is upgraded or the GPUs change. |
| K2 | Chunk inference ≈0.47 s on V100 | open (limitation) | SmolVLA runs in bf16 (official). Profiling (`scratch/profile_chunk_latency.py`) shows ≈76% of GPU kernel time in a MAGMA bf16 GEMM fallback (`magma_sgemmEx_kernel<float, bf16>`; V100 has no bf16 tensor cores) and ≈14k kernel launches per chunk (GPU busy ≈287 ms of ≈450 ms wall; launch-bound on the 2.2 GHz Xeon). A float32 cast is not faster (≈477 ms). Absolute latencies are hardware-specific; derive any RTC delay *d* from the GPU actually used. Changing dtype / compiling would change the baseline and is not done. |
| K3 | EGL rendering lands on a different GPU than CUDA compute | resolved (EXP002) | robosuite uses `MUJOCO_EGL_DEVICE_ID`, else `CUDA_VISIBLE_DEVICES`, as an *EGL* index, and EGL device k is CUDA device 3−k here (`python -m qguided_rtc.utils.egl`). EXP000 (`CUDA_VISIBLE_DEVICES=1`) rendered on physical GPU 2. Since EXP002 every job renders on its compute GPU via `eval "$(python -m qguided_rtc.utils.egl --env-for-gpu <i>)"` (see K19); recorded in `metadata.json: system.devices`. Rendering location did not change rollouts (EXP002 Test A). |
| K4 | hf-libero prompts on first import | mitigated | `libero/libero/__init__.py` calls `input()` when `$LIBERO_CONFIG_PATH/config.yaml` is missing (blocks headless jobs). `setup_environment.sh` writes the file; `env.sh` points `LIBERO_CONFIG_PATH` into the workspace. |
| K5 | LIBERO asset path is fixed | open (cosmetic) | hf-libero downloads `lerobot/libero-assets` to `~/.cache/libero/assets` regardless of config (`download_utils.py`). It prints "Local assets not found. Downloading..." on every env creation, then reuses the cache. |
| K6 | SmolVLM2 backbone loaded from the `main` ref | open (low risk) | `SmolVLMWithExpertModel` calls `from_pretrained(model_id)` without a revision; the weights are overwritten by the policy checkpoint, but tokenizer/processor files come from the backbone repo. Cached revision `4cde9d20` is recorded; set `HF_HUB_OFFLINE=1` for strict reproducibility once caches are warm. |
| K7 | No git identity configured on the server | open | The first commits were made with a placeholder author (`reallab <reallab@localhost>`). Set `git config user.name/user.email` in the repository and amend if needed. |
| K8 | git 2.25 | mitigated | No `git init -b`; use `git symbolic-ref HEAD refs/heads/main`. |

## Evaluation pipeline

| # | Issue | Status | Details / workaround |
|---|---|---|---|
| K9 | No published success rate for `lerobot/smolvla_libero` | open | LeRobot's CI only checks that the pipeline runs (30 steps, 1 episode). The SmolVLA paper's LIBERO table (90/96/92/71, avg 87.3) belongs to a different training recipe (action expert only, `physical-intelligence/libero`). EXP000 is a sanity check, not a reproduction of a published number. |
| K10 | `from_pretrained(strict=False)` | resolved | Could silently leave backbone weights in place. `tests/smoke/test_02_model.py` checks all 500 checkpoint tensors are loaded unchanged and none is missing or unexpected. |
| K11 | Actions slightly outside `[-1, 1]` | open (official behaviour) | Unnormalised actions reach ≈ ±1.03–1.07 (mostly the gripper dimension). robosuite clips arm deltas to [−1, 1] (`controllers/base_controller.py:120`) and the Panda gripper only uses `sign(a)`. Not changed. |
| K12 | `LocalVectorEnv.action_space` is `Box(-inf, inf)` | open (cosmetic) | The bounds `Box(-1, 1, (7,))` are on the underlying `LiberoEnv`; the vector env's descriptor drops them. |
| K13 | v0.7.0 `eval_info.json` has no per-episode seeds | mitigated | Fixed on LeRobot `main` (#5424). Our `episodes.csv` records the seed of every episode from the rollout call. |
| K14 | GPU inference not bitwise deterministic | open | `eval_main` sets `cudnn.benchmark=True`; bf16 kernels may differ run to run. Compare methods on paired episodes and several seeds. |
| K15 | `lerobot-eval` cannot simulate inference delay | open (Phase 1) | `select_action` asserts RTC is off; the eval loop is synchronous (the sim waits for inference). E1/E3/E5 need a dedicated execution loop (see `docs/architecture.md` §3). |
| K16 | `episode_wall_s` includes rendering and hard resets | open (by design) | It is the wall time of one rollout (reset + sim + video frames + inference), not a latency metric. |
| K17 | Logs are large | open (cosmetic) | `stderr.log` contains tqdm progress bars (~100 KB per 5 episodes). |
| K18 | Python-level imports print warnings | open (cosmetic) | robosuite "No private macro file found", transformers "`torch_dtype` is deprecated". Harmless. |
| K19 | robosuite requires `MUJOCO_EGL_DEVICE_ID ∈ CUDA_VISIBLE_DEVICES` | mitigated | Import-time assertion in `robosuite/utils/binding_utils.py:31-35` assumes EGL and CUDA share numbering, which is false here. Co-location uses `CUDA_VISIBLE_DEVICES=i,e MUJOCO_EGL_DEVICE_ID=e` (`qguided_rtc.utils.egl`); GPU e is visible to the process but unused. |
| K20 | `EGL_CUDA_DEVICE_NV` is a logical ordinal | resolved | Under `CUDA_VISIBLE_DEVICES` the EGL attribute reports the index within the visible list and nothing for hidden GPUs. `utils.egl` now queries the mapping in a child process without `CUDA_VISIBLE_DEVICES`. The EXP002 pre-flight Test A run (`run_20261126-235733_preflight-A_66ab9b`) recorded `render_physical_gpu: 0` because of this bug; rendering was actually on GPU 1 (same environment as the sampled smoke test). |
| K21 | SmolVLA paper's LIBERO numbers use s = 1 | open (comparability) | Sec. 4.3: in simulation the paper re-plans after every executed action; Table 13's horizon ablation uses from-scratch ablation models. Neither is the setting of `lerobot/smolvla_libero` (default s = 50). |
| K22 | Latency measured under 4 concurrent jobs | open (by design) | Chunk inference is partly CPU-launch-bound (K2); EXP002 latencies include contention from 4 simultaneous jobs (8 threads each). Comparable across arms, slightly higher than an idle-machine measurement (pre-flight Test A alone: 474 ms mean). |
| K23 | Fixed-object placement depends on the reset index | open (LIBERO behaviour) | Saved init states hold `qpos` only; joint-less objects (e.g. the libero_10 task 8 stove, up to 6.7 mm) are re-sampled on every hard reset from an env-internal sequence, independent of `env.seed`. Episodes are paired only if each task runs in a fresh env with episodes in the same order and batch size 1 (D17). |
| K24 | Rare pixel-level rendering nondeterminism | open (minor) | 6 / 400 EXP002 episodes: identical simulator state, one initial camera image differing by ≈ 3–6 uint8 levels in total, enough to change the first chunk slightly. Pairing tolerates it (D16); conclusions unchanged on the 394 exact pairs. Mid-episode as well (EXP003 A replay probe): 3.3 % of frames differ by 1 level in 3–18 agent-view pixel channels with identical `qpos`, independent of the GPU; a re-plan on such a frame splits otherwise identical trajectories (≈ 1 / 10 paired episodes, D21). |
| K25 | LeRobot `RTCProcessor` drops the network Jacobian | open (by design, both evaluated) | v0.7.0 `modeling_rtc.py:denoise_step` evaluates the velocity before `x_t.requires_grad_()`, so `autograd.grad(x̂₁, x_t)` only sees x̂₁ = x_t − time·v: correction = weighted error, unlike the paper (Eq. 2) and the official code. EXP003 evaluates `rtc` (full VJP, ours) and `rtc_identity` (as shipped), D18. |
| K26 | Full-VJP RTC is slower than the delay it is meant to hide (V100) | open (finding) | Controlled benchmark: 1149 ms mean / 1261 ms p95 per guided chunk vs 481 ms plain (2.39×; 10 backward passes through the expert), i.e. d = 23 / 26 steps at 20 Hz against H − s = 25. Measured-delay rollouts: d = 26 on average, 86 % deadline misses, 18.7 underflow steps per episode. Fixed-delay runs (A–D) do not reflect this. |
| K27 | Rollout latencies of B–D measured with 6 concurrent jobs | open (by design) | Two jobs per GPU (D22): chunk latencies in the B–D tables are 10–20 % above the controlled benchmark (e.g. naive 538 vs 481 ms, full RTC 1267 vs 1149 ms). Fixed-delay outcomes do not depend on them; latency claims use the benchmark (`EXP003_latency.md`). |
| K28 | Critic data has few failures | open (Phase 2 limitation) | 100 synchronous rollouts per task on init states 10–49: 95 / 94 / 92 / 53 % success; validation splits hold 2 / 0 / 3 / 7 failures, so outcome metrics (AUROC, candidate ranking) are near-uninformative for three tasks. More failures need more rollouts (≈ 10× for ~50 failures at a 5 % failure rate) or perturbed / weaker data-collection policies. |
| K29 | Gradient guidance exploits the critic | open (finding) | QGF at w ≥ 0.25 (norm-matched) raises Q̄ of executed chunks while success falls; Q̄ > 1 (outside the return range) in 10–31 % of chunks and ensemble std rises — guidance leaves the region the critic was trained on (0.4–1.6 k training transitions per task). |
| K30 | Rollout videos hide the synchronous inference wait | open (by design; visualisation available) | One frame per env step at 20 fps: a synchronous rollout's video plays as if inference were free (S10 waits ~0.5 s every 10 steps). `evaluation/stop_and_go_video.py` re-times EXP002 episodes with the recorded latency (`outputs/EXP002/stop_and_go/`). |
| K31 | A delayed-sync hold does not freeze the arm | open (by design, D28) | The hold sends a zero end-effector delta to LIBERO's relative OSC controller, which only damps the current velocity: 0.21 mm drift over 40 hold steps at rest, but ≈ 16 mm of coast over 10–20 steps after a fast motion (`scratch/probe_hold_action.py`). The chunk that follows was planned from the observation before the hold. A real robot holding position would behave differently (EXP005). |
| K32 | Holds consume LIBERO's step limit | open (by design, D28) | The suite step limits were set for unpaused execution. With 52 % of steps spent holding (EXP005 S10), Object's 280 steps leave ≈ 135 motion steps against a 139-step mean Sync success step: 34 / 60 lost Object episodes are budget-consistent (`EXP005_all_step_budget.csv`). Success rates under delayed sync mix policy behaviour and budget; no larger-budget run was made. |

## Process issues (resolved)

- First smoke run `run_20261126-172724_smoke_5396a1` failed before evaluation started: the runner compared
  `resize_imgs_with_padding` as list vs tuple. Fixed (JSON-normalised comparison + unit test); the run directory is
  kept with `status: failed`.
- Smoke run `run_20261126-172804_smoke_1cc9ff` succeeded but was made before the first commit
  (`main_repo.commit: null`) and has empty task descriptions (runner bug, fixed). It is superseded by
  `run_20261126-173044_smoke_b6ae83` (committed tree) and kept for the record.
- EXP002 analysis first failed its pairing gate (6 / 400 image fingerprints differ). Root cause analysed (K23, K24,
  D16, D17); the gate now checks state exactly and images within pixel noise, with a sensitivity analysis.
- `qguided_rtc.utils.egl` first recorded logical instead of physical render GPUs (K20); fixed before the sweep, the
  pre-flight Test A metadata keeps the wrong value.
- Annotated demo videos were stored in `demo_videos/` while `videos/` held LeRobot's raw renders, and the Phase 0.5
  report did not say where to look. New runs put the annotated file in `videos/` (raw in `videos_raw/`); all demos are
  collected per experiment in `outputs/<EXP>/demo_videos/` with `index.csv`.
