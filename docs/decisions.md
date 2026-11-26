# Decisions

Each entry: decision, alternatives considered, evidence. Newest last.

## D1 — Use LeRobot's official SmolVLA + LIBERO pipeline as the baseline (2026-11-26)

- **Decision:** E0 is `lerobot-eval --env.type=libero` with `lerobot/smolvla_libero`, called in-process by
  `qguided_rtc.evaluation.libero_eval` with unchanged arguments. Our code adds only provenance, latency timers and
  result files.
- **Why:** SmolVLA's reference implementation, its LIBERO integration and the evaluation protocol (10 episodes per
  task, fixed initial states, `check_success()`) all live in LeRobot (`docs/source/libero.mdx`). Re-implementing
  any part would create a second, unverified baseline. Every run stores the equivalent `lerobot-eval` command.
- **Alternative rejected:** our own rollout loop. It would be needed only for features the official loop lacks
  (simulated inference delay for RTC, Phase 1), and must then be validated against E0 from this pipeline.

## D2 — LeRobot release v0.7.0 (`410c095e`), not `main` (2026-11-26)

- v0.7.0 (2026-11-05) is the newest release tag; `main` (`b07adcc5`, 2026-11-24) is 48 commits ahead and versioned
  0.7.1-dev. Both pin the same checkpoint revision in `benchmarks/benchmarks.yaml`.
- Relevant fixes on `main` after v0.7.0 are bookkeeping only (e.g. per-episode seeds and simulator metrics in
  `eval_info.json`, #5424/#5279). Our runner records per-episode seeds itself, so nothing on `main` is required.

## D3 — Checkpoint `lerobot/smolvla_libero` @ `a24f1f38` (2026-11-26)

- Candidates found on the Hub (official orgs only): `lerobot/smolvla_libero`, `HuggingFaceVLA/smolvla_libero`
  (also `lerobot/smolvla_libero_plus` for LIBERO-Plus later). `lerobot/smolvla_base` is the *generic* pretrained
  model (no LIBERO fine-tuning) and is not evaluated.
- Chosen: `lerobot/smolvla_libero` because (a) LeRobot v0.7.0 pins exactly this revision for its LIBERO benchmark
  CI (`benchmarks/benchmarks.yaml`, with the `image→camera1, image2→camera2` rename map); (b) its model card and
  `train_config.json` state base model `lerobot/smolvla_base` and dataset `lerobot/libero` (the four standard
  suites); (c) its architecture equals `smolvla_base` (SmolVLM2-500M-Video, 16 VLM layers, expert width 0.75).
- `HuggingFaceVLA/smolvla_libero` (2025-09) is a different model: SmolVLM2-500M-Instruct backbone, expert width 0.5,
  `n_action_steps=1`, dataset "unknown" on its card, older processor format. Not used.
- Training details of the chosen checkpoint (from `train_config.json`): full fine-tune (`train_expert_only=false`,
  `freeze_vision_encoder=false`), 25,000 steps, batch 32, seed 1000, lr 1e-4 cosine to 2.5e-6.
- **Caveat:** this is not the checkpoint behind the SmolVLA paper's LIBERO table (the paper trains the action expert
  only, on `physical-intelligence/libero`). No official success rate is published for this checkpoint; LeRobot's CI
  only checks that the pipeline runs (`max_episode_steps=30`, 1 episode).

## D4 — torch 2.14.1+cu126 instead of LeRobot's locked torch 2.15.0 (2026-11-26)

- LeRobot's `uv.lock` resolves torch 2.15.0 from PyPI, which is a CUDA 13.2 build (`cuda-toolkit==13.2.2`,
  `nvidia-*-cu13`). CUDA 13 requires driver ≥ 580 (we have 570) and dropped Volta (sm_70).
- The PyTorch cu126 index provides up to 2.14.1 for cp312; `torch.cuda.get_arch_list()` of 2.14.1+cu126 includes
  `sm_70`. LeRobot's constraint `torch>=2.7,<2.16` is satisfied.
- torchvision 0.29.1+cu126 (requires torch ≥ 2.14). torchcodec 0.16.0 (documented for torch ≥ 2.11; torchcodec
  does not declare its torch dependency). torchcodec is only used for dataset video decoding, not for evaluation.

## D5 — Mirror LeRobot v0.7.0's lock for every other package (2026-11-26)

- `pyproject.toml` `[tool.uv] constraint-dependencies` pins 120 packages to the versions in LeRobot's `uv.lock`
  (all packages of our closure that LeRobot pins to a single version, except the torch stack). Unconstrained
  resolution would have moved 30 packages, including huggingface-hub 1.33→2.4, opencv-python 4.14→5.1 and
  protobuf 6→7.

## D6 — hf-libero 0.1.5 instead of the locked 0.1.4 (2026-11-26)

- Both satisfy LeRobot v0.7.0 (`hf-libero>=0.1.4,<0.2.0`). The 0.1.4→0.1.5 diff (huggingface/LIBERO `8561c60..6422ca9`)
  touches only `setup.py`, `pyproject.toml`, `requirements.txt` and `README.md` and makes `robomimic` optional, which
  avoids building `egl_probe` from source. No environment code changed.
- LeRobot's official path installs LIBERO from PyPI, so no separate LIBERO clone was made (`third_party/README.md`).

## D7 — Project venv inside the repo, uv-managed (2026-11-26)

- `q-guided_rtc/.venv` (git-ignored) created by `uv sync --frozen` from the committed `uv.lock`; conda base and other
  users' envs are untouched. The large artifacts (HF cache, outputs) stay outside the repository.

## D8 — Evaluation settings for EXP000 (2026-11-26)

- Kept at LeRobot defaults: `chunk_size=50`, `n_action_steps=50`, `num_steps=10`, `obs 360×360`, `fps=20`,
  `init_states=true`, `hard_reset=true`, `control_mode=relative`, per-suite step caps; `eval.batch_size=1` and
  `use_async_envs=false` (the LIBERO docs' local-evaluation command), 10 episodes per task.
- Seed 42 (project convention for `outputs/.../seed_42/`; LeRobot's default is 1000). With fixed initial states the
  seed drives the flow-matching noise and the simulator RNG; episode *k* of every task uses seed `42+k` and initial
  state *k*.
- Tasks: task 0 of `libero_spatial`, `libero_goal` and `libero_10`, fixed before seeing any result
  (rationale in `experiments/EXP000_baseline_reproduction/README.md`).

## D9 — Latency definition (2026-11-26)

- *Inference latency* = wall-clock time of `SmolVLAPolicy._get_action_chunk` (image/state prep + `sample_actions`),
  *policy forward time* = `VLAFlowMatching.sample_actions` (prefix KV pass + 10 Euler steps), both bracketed by
  `torch.cuda.synchronize()`. The first chunk of a run is reported separately as warm-up; model loading is timed
  separately. Pre/post-processors are outside the timed regions. This matches what matters for RTC: the delay
  between observation and the availability of the next chunk on the device.
