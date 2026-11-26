# Known issues

Status legend: **open** (unresolved / limitation), **mitigated** (workaround in place), **resolved**.

## Environment / hardware

| # | Issue | Status | Details / workaround |
|---|---|---|---|
| K1 | LeRobot's locked torch 2.15.0 cannot run here | mitigated | PyPI torch 2.15 is a CUDA 13 build: needs driver ≥ 580 and has no sm_70 (V100) kernels. We use 2.14.1+cu126 (D4). Re-evaluate when the driver is upgraded or the GPUs change. |
| K2 | Chunk inference ≈0.47 s on V100 | open (limitation) | SmolVLA runs in bf16 (official). Profiling (`scratch/profile_chunk_latency.py`) shows ≈76% of GPU kernel time in a MAGMA bf16 GEMM fallback (`magma_sgemmEx_kernel<float, bf16>`; V100 has no bf16 tensor cores) and ≈14k kernel launches per chunk (GPU busy ≈287 ms of ≈450 ms wall; launch-bound on the 2.2 GHz Xeon). A float32 cast is not faster (≈477 ms). Absolute latencies are hardware-specific; derive any RTC delay *d* from the GPU actually used. Changing dtype / compiling would change the baseline and is not done. |
| K3 | EGL rendering lands on a different GPU than CUDA compute | open (decision pending) | robosuite uses `MUJOCO_EGL_DEVICE_ID`, else `CUDA_VISIBLE_DEVICES`, as an *EGL* index, but on this machine EGL device *k* is CUDA device 3−*k* (`python scripts/setup/egl_devices.py`). EXP000 (`CUDA_VISIBLE_DEVICES=1`) rendered on physical GPU 2 (≈0.7 GB). Results are unaffected; on a shared server it can occupy another user's GPU. Co-locate with `export MUJOCO_EGL_DEVICE_ID=$(python scripts/setup/egl_devices.py --egl-index-for-cuda <i>)`; keep one choice fixed across all compared methods (recorded in `metadata.json: system.mujoco_egl_device_id`). |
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

## Process issues (resolved)

- First smoke run `run_20261126-172724_smoke_5396a1` failed before evaluation started: the runner compared
  `resize_imgs_with_padding` as list vs tuple. Fixed (JSON-normalised comparison + unit test); the run directory is
  kept with `status: failed`.
- Smoke run `run_20261126-172804_smoke_1cc9ff` succeeded but was made before the first commit
  (`main_repo.commit: null`) and has empty task descriptions (runner bug, fixed). It is superseded by
  `run_20261126-173044_smoke_b6ae83` (committed tree) and kept for the record.
