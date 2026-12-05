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

## D10 — Phase 0.5 experiment ID is EXP002 (2026-11-27)

- `EXP001` was already registered (`main_comparison`, planned). Per AGENTS.md rule 5 it is not reused; the
  baseline horizon sweep is `EXP002` in configs, outputs, reports and `experiments/registry.yaml`.

## D11 — Execution horizon = `policy.n_action_steps`; prediction horizon untouched (2026-11-27)

- Verified in LeRobot v0.7.0: `chunk_size` (50) is the prediction horizon H; `sample_actions` always integrates a
  (B, 50, 32) noise tensor (`modeling_smolvla.py:789-793`) for `num_steps` (10) Euler steps; `select_action`
  queues `chunk[:n_action_steps]` in a `deque(maxlen=n_action_steps)` and re-plans when it is empty
  (`:256-288`); the rest of the chunk is discarded; `reset()` empties the queue every episode;
  `SmolVLAConfig.__post_init__` rejects `n_action_steps > chunk_size`.
- So `n_action_steps` is exactly the synchronous execution horizon *s* of the RTC paper (Sec. 2: "only the first
  s ≤ H actions from each chunk are executed"). Arms: `configs/method/base_s{50,25,10}.yaml`, applied through the
  official CLI override `--policy.n_action_steps=<s>`. No model code was copied or changed.
- **Not** the same quantities: the RTC paper's *minimum* execution horizon `s_min` (real-world 25; the actual
  per-chunk horizon is `max(d, s_min)` under asynchronous inference, Algorithm 1) and LeRobot's
  `RTCConfig.execution_horizon` (default 10), which is the end of RTC's guided prefix
  (`get_prefix_weights(inference_delay, execution_horizon, chunk_size)`: weight 1 on [0, d), linear decay up to
  `execution_horizon`, 0 after) — i.e. the paper's soft-mask boundary H − s, not s. LeRobot's docs say the same
  ("prefix capacity, not the amount of playback between requests").
- The SmolVLA paper's Table 13 ("Action execution steps" 1/10/30/50) is the closest prior result, but it uses
  ablation models (trained from scratch on LIBERO, VLM frozen, action expert only), and its main LIBERO numbers
  (Table 2) were obtained "sampling new observations and predicting a new action after each executed action"
  (Sec. 4.3), i.e. s = 1. Neither matches `lerobot/smolvla_libero` with s = 50.

## D12 — Per-episode sampling RNG for EXP002 (2026-11-27)

- LeRobot seeds torch once per process (`set_seed`), so an episode's flow-matching noise depends on every
  chunk drawn before it in the same process: splitting the 400 episodes into jobs or reordering suites changes
  results. EXP002 therefore reseeds torch (CPU + all CUDA generators) at the start of every rollout with
  `crc32(f"{seed}:{suite}:{task}:{episode}")` (`instrumentation.episode_sampling_seed`, option `eval.rng: per_episode`).
- Verified (Test A2): spatial task 0 episodes 0–1 are bitwise identical when run after LIBERO-Goal, alone, or as
  part of a pilot run. Verified (Test D / integrity): every arm sees the same initial observation and the same
  first chunk per episode (fingerprints in `episodes.csv`).
- Consequences: (1) EXP002 S50 is a different noise sample from EXP000 (LeRobot global RNG); Test A reproduces
  EXP000 bitwise only with `eval.rng=global`. (2) Within an episode the noise *sequence* necessarily differs
  between horizons after the first re-plan, because S10 draws 5× more chunks than S50 from the same stream.

## D13 — Render on the compute GPU (2026-11-27)

- EGL device k is CUDA device 3−k on this DGX Station, and robosuite asserts at import that
  `MUJOCO_EGL_DEVICE_ID` occurs in `CUDA_VISIBLE_DEVICES` (`robosuite/utils/binding_utils.py:31-35`).
  Each job therefore runs with `CUDA_VISIBLE_DEVICES=i,e MUJOCO_EGL_DEVICE_ID=e` (e = EGL index of physical GPU i;
  `qguided_rtc.utils.egl.colocated_env`). torch uses cuda:0 = GPU i; GPU e is visible but unused (nvidia-smi:
  +4 MiB). Recorded per run in `metadata.json: system.devices`.
- Rendering location does not change the rollout: Test A (rendering on the compute GPU, 1 video per task)
  reproduced EXP000 (rendering on another GPU, all 10 videos) bitwise.

## D14 — Videos: episode 0 of every task, fixed in advance (2026-11-27)

- `output.videos_per_task: 1` makes the runner pass `max_episodes_rendered=1` to `eval_policy_all` (LeRobot
  hard-codes 10). 40 raw + 40 annotated demo videos per arm. Rendered episodes are flagged (`rendered`), because
  rendering adds wall time (not inference latency); `mean_episode_wall_s_unrendered` excludes them.

## D15 — Scheduling and resume (2026-11-27)

- 12 jobs = 3 arms × 4 suites, one process per GPU on all 4 V100s, longest job first (LPT on an upper-bound
  estimate), `OMP_NUM_THREADS=MKL_NUM_THREADS=8` per job (40 hardware threads). GPUs with other users' compute
  processes are skipped until free (none were seen).
- Every finished task is appended (fsync) to the run's `tasks_completed.jsonl`; the scheduler re-plans from those
  records and relaunches only missing tasks, and the analysis uses exactly one record per (arm, suite, task),
  so an interrupted sweep cannot double-count episodes.

## D16 — Integrity gate: proprioceptive state exact, rendered images within pixel noise (2026-11-27)

- The first analysis run failed the pairing check because 6 / 400 episodes had initial-observation fingerprints
  that differed between arms. Investigation: proprioceptive state, env seed, sampling seed and init-state index are
  identical for all 400; in each of the 6 cases one camera image differs by 0.01–0.024 in its [0, 1]-scaled pixel sum
  (≈ 3–6 uint8 levels in a 360×360×3 image), and which arm deviates is not tied to a GPU. A real scene difference
  (see D17: a fixed object moved by ~1 mm) changes ~10⁴ pixel values, three orders of magnitude more.
- The gate therefore requires exact equality of env seed, sampling seed, init-state index and proprioceptive state,
  and allows rendered images to differ by < 1.0 in pixel sum (`IMAGE_SUM_TOL`); bitwise image identity (394 / 400) and
  first-chunk identity (394 / 400) are still reported. A paired sensitivity analysis on the 394 exactly identical
  pairs gives the same conclusions (EXP002 README). The criterion was changed after seeing the failure, which is why
  the original failure, the evidence and the sensitivity analysis are all recorded.

## D17 — Evaluation order is part of the initial state in LIBERO (2026-11-27)

- Probe (`scratch/probe_render_state.py`): repeated hard resets of one env to the same init state give identical
  `qpos` / `qvel` but fixed (joint-less) objects at different positions (libero_10 task 8: the stove moves by up to
  6.7 mm), because LIBERO re-samples fixed objects on every hard reset and the saved init states only contain `qpos`.
  The draw depends on how many resets that env instance has done, not on `env.seed`.
- LeRobot builds a fresh env per task and runs episodes 0..9 in order with `batch_size=1`, so episode k always gets
  the k-th draw: identical across arms, processes and job splits (394 / 400 bitwise identical first images, the rest
  pixel noise). Any future evaluation that must be paired with EXP002 has to keep this order (fresh env per task,
  episodes in order, batch size 1, whole tasks re-run on resume).

## D18 — Phase 1 is EXP003; RTC evaluated in two variants (2026-11-27)

- EXP001 stays reserved for the planned E0–E5 comparison, EXP002 is the horizon sweep, so RTC integration is EXP003
  (Experiments A–E = run tags A–E, one config each: `configs/experiment/exp003_*.yaml`).
- LeRobot v0.7.0's `RTCProcessor.denoise_step` computes the velocity before `x_t.requires_grad_()`, so its "VJP" drops
  the network Jacobian: correction = weighted error (K25). The paper (Eq. 2) and the official Kinetix code
  (`jax.vjp(denoiser, x_t)`) pull the error back through the denoiser. `qguided_rtc.guidance.rtc.GuidedRTCProcessor`
  subclasses LeRobot's processor and only swaps how the correction is computed (`jacobian: full | identity`); mask,
  schedule, weight clip and padding are LeRobot's. Unit tests: mask = official `get_prefix_weights`, full correction =
  analytic VJP of a linear denoiser, identity = LeRobot bitwise; fp32 finite differences on SmolVLA agree with autograd
  (rel. error ≤ 0.34 %, `scratch/probe_rtc_jacobian_fd.py`).
- `rtc` (full) is the primary RTC arm (faithful to the paper); `rtc_identity` is evaluated alongside in B–E because
  it is what LeRobot users get and it behaves very differently (smoke test on SmolVLA, s = 25, d = 10: frozen-prefix
  error 4.2 → 0.39 identity vs 2.1 full; chunk time ≈ 0.55 s vs ≈ 1.1–1.3 s). This adds one arm (~1/3 more episodes
  than the 2–3 arms per experiment in the Phase 1 brief).

## D19 — Simulated asynchronous execution (2026-11-27)

- Requests happen when s actions of the current chunk have been executed; the first chunk of an episode is ready at
  t = 0 in every mode (paper's A_init). Async (naive / RTC): the controller keeps executing A_cur[s .. s+d−1] while
  the new chunk is computed, the new chunk is released at t_request + d and executed from index d (paper Algorithm 1
  with s_min = s). Requires d ≤ s and s + d ≤ H (validated).
- Delayed sync: after s actions the robot holds for d steps, then executes the new chunk from index 0 (its plan starts
  at the observation it was computed from, and the robot did not move). Hold action = zero end-effector delta + the
  last executed gripper command (−1 = open before the first command), in env space. Holds are env steps under the same
  step cap (time budget = LIBERO's per-suite cap, unchanged), so waiting costs task time like on a robot.
- Async with d = 0 reproduces sync exactly, and RTC with `rtc.enabled: false` reproduces naive async exactly (unit tests
  with a fake policy whose actions encode their planned time step; rollouts in Experiment A).
- Measured delay (Experiment E only): d_actual = ceil(CUDA-synchronised chunk latency × 20 Hz); RTC is told
  d_est = max of the last 10 actual delays (initially 10); deadline miss = d_actual > d_est; if A_cur runs out first,
  the controller holds (underflow).

## D20 — RTC hyperparameters and horizons (2026-11-27)

- β (`max_guidance_weight`) = 5 and the exponential soft mask, as in the paper (Table 4) and the official code (LeRobot
  defaults: 10, linear). Prefix = A_cur[s:] (length H − s = 25 for s = 25), `inference_delay` = d, and LeRobot's
  `RTCConfig.execution_horizon` = H − s, which is the *end of the guided region*, not the paper's execution horizon s.
  Flow time: LeRobot integrates time 1 → 0 (noise at 1), the paper's τ = 1 − time; the guidance weight formula is
  LeRobot's, written in τ (checked against the paper in unit tests).
- Guided sampling runs outside `inference_mode` (`no_grad` + local `enable_grad`), like LeRobot's own RTC path; the
  base arms keep LeRobot's `inference_mode`.

## D21 — Experiment A equivalence verdict and the rendering noise floor (2026-11-27)

- Experiment A (libero_spatial task 0, 10 episodes per arm, commit `ccb6cbd`): `sync_s25` reproduces EXP002 `base_s25`
  (success, steps, init-observation and first-chunk fingerprints 10 / 10; action max 9 / 10). `naive_s25_d0` vs
  `sync_s25` and `rtcoff_s25_d5` vs `naive_s25_d5`: 9 / 10 episodes bitwise identical in every chunk and action; the
  tenth diverges at one re-plan (chunk 2 at step 50, resp. chunk 1 at step 25) with identical executed actions before.
- Replay probe (`scratch/probe_replay_render_divergence.py`, the recorded actions of `sync_s25` episode 0 replayed in
  fresh envs, 3× on GPU 1 and 3× on GPU 3): `qpos` identical at every step, yet 3.3 % of (replay pair, frame)
  comparisons differ in the agent-view image by 1 uint8 level in 3–18 pixel channels, at random steps (one replay
  differs exactly at step 50), not tied to a GPU. With ~4 re-plans per episode this predicts that roughly one in ten
  paired episodes diverges somewhere, as observed. The divergences are therefore rendering noise (K24), not a
  scheduler difference; the equivalence criterion of protocol §8 is met.
- Consequence for all paired comparisons (also EXP002): "paired" episodes share initial state and seeds, but a
  trajectory can still split from pixel noise; the McNemar / paired-step statistics are conservative in the usual
  sense, and the A pairs give the noise floor of discordant outcomes (0 / 10 success flips, 1 / 10 step-count changes).

## D22 — Scheduling of Experiments B–E (2026-11-27)

- GPUs 1–3 only (GPU 0 belongs to another user). B, C and D are fixed-delay runs whose outcome does not depend on
  wall-clock latency, so they run two jobs per GPU (`--gpus 1,1,2,2,3,3`, 8 CPU threads each); their rollout latencies
  are recorded but not used as latency results.
- The latency benchmark runs alone on one GPU, and Experiment E (measured delay) runs with one job per GPU and
  nothing else of ours on the machine, before B–D start.

## D23 — Phase 2 is EXP004; four tasks first (2026-11-28)

- Critic + QGF on task 0 of each suite before any expansion to 40 tasks or AGF training (Phase 2 brief). Rollout data,
  critic checkpoints and raw results live outside the repository (`$QRTC_OUTPUT_ROOT/EXP004/…`,
  `$QRTC_CHECKPOINT_ROOT/EXP004/critics/…`).
- Initial-state split (protocol §9): 0–9 test, 10–41 train, 42–49 validation; the data builder rejects test states.

## D24 — Critic recipe: what is stated and what is ours (2026-11-28)

| Setting | Value | Source |
|---|---|---|
| Ensemble, aggregation | 10 members, Q̄ = mean − 0.5·std (population std: ours) | AGF B.2.1, QPILOTS Eq. 12 |
| Encoder / MLP | 4-layer CNN + MLP (128, 128, 128) | AGF B.2.1, QPILOTS C.1 |
| Encoder layout | 32 ch, 3×3, stride 2 then 1, linear → 50, LayerNorm, tanh (DrQ-style); LayerNorm + ReLU in the MLP | ours (QPILOTS uses LayerNorm in its value MLPs) |
| Pixel input | agent view + wrist, 64×64, views stacked on channels | QPILOTS C.1 (stacking: ours) |
| Robot state input | the policy's normalised 8-D state | AGF Fig. 2a (normalisation: ours) |
| Action input | executed prefix chunk[:25], policy-normalised space | AGF B.2.1 (prefix); space: ours |
| TD target | SARSA, y = r + γ (1 − done) Q̄_target(s', a') with the pessimistic target ensemble | AGF Eq. 3, QPILOTS Alg. 2 l. 17 |
| Target update | Polyak 0.005 (= EMA 0.995) | AGF B.2.1, QPILOTS C.2 |
| Optimiser | Adam 3e-4, grad clip 1.0, 10k updates | AGF B.2.1 (lr, updates), QPILOTS C.2 (clip); constant lr: ours (QPILOTS LIBERO uses warm-up + cosine) |
| γ | 0.99 per env step, chunk discount γ^{n executed} | AGF B.2.1 value; time unit inferred (QGF / Q-chunking use γ^h per chunk; AGF Fig. 3 values rise over the episode) |
| Reward | 1 on a successful episode's last chunk, else 0; timeout terminal, no bootstrap | AGF §2.2 (terminal only); values and timeout rule: Phase 2 brief (QPILOTS LIBERO follows DSRL's negative per-step rewards) |
| Last, incomplete chunk | keep the planned actions (no padding) + store the executed length | ours (AGF real robot pads by repeating the last action; we have the planned continuation) |
| Batch, augmentation | 256, random shift ±4 px | ours |
| Deployed weights | target (EMA) network | QGF code / QPILOTS C.3 use the target critic for guidance |

## D25 — QGF guidance rule (2026-11-28)

- Identity Jacobian at the Tweedie estimate (QGF Eq. 9; AGF Alg. 2), constant weight over flow steps (QGF Alg. 1,
  AGF Alg. 2), norm matching ĝ = g·‖v‖/(‖g‖ + ε) (QPILOTS Eq. 17; AGF C.5 "normalized by the magnitude of the flow
  velocity", sweep [0.25, 4.0]). Not stated and chosen by us: norms per sample over the real 7 action dims of the
  whole 50-step chunk (padding dims excluded), ε = 1e-6, guidance also at the first (noise-end) step like QGF / AGF
  (QPILOTS skips it; `skip_first_step` available). The original QGF code clips â to [−1, 1] (OGBench actions); SmolVLA's
  mean/std-normalised actions are unbounded, so no clip.
- Without RTC the guidance still runs through LeRobot's Euler-loop hook (`rtc_config.enabled`); no RTC prefix is ever
  passed outside execution mode `rtc`, and w = 0 reproduces the base sampler bitwise (GPU smoke test 06).

## D26 — Guidance-weight selection on validation init states only (2026-11-28)

- Rule in protocol §9 (pooled validation success over the four tasks, ties → smaller w), fixed before the sweep.
  The test episodes (init states 0–9) are run once with the chosen weight.

## D27 — Weight-sweep extension to w ∈ {0.05, 0.1}, and the selected weight (2026-11-28)

- Every pre-registered weight (AGF's range 0.25–4) lowered pooled validation success (base 82.8 % → 54.7 % at 0.25,
  0 % at w ≥ 2) while the critic's Q̄ of the executed chunks rose (0.47 → 0.96): guidance exploited the critic. Before
  any test run, the sweep was extended on the *same validation episodes* to w ∈ {0.05, 0.1}
  (`exp004_val_qgf_low.yaml`), the range QPILOTS uses for the same norm-matched steering on LIBERO (α ∈ {0.1, 0.2, 0.3}).
  This deviates from protocol §9's grid after seeing validation results; the test episodes were never used.
- Selection with the unchanged rule over all seven weights: **w* = 0.05** (54 / 64 vs base 53 / 64 — a one-episode
  difference, not evidence of a gain). Experiments A and B use w* = 0.05 and are run once.

## D28 — Delayed sync with measured latency: what a hold is (2026-11-29, EXP005)

- The robot waits for every chunk, the episode's first included (`execution.first_chunk_delay: true`, delayed sync
  only; EXP003 started the first chunk without a hold). d = ceil(latency × 20 Hz) per chunk from that chunk's
  CUDA-synchronised `predict_action_chunk` time (`delay_source: measured`).
- A hold is a real `env.step()` with env action [0, 0, 0, 0, 0, 0, g_last]: zero end-effector delta (relative OSC) and
  the last executed gripper command, normalised so the policy's unnormaliser returns exactly that action. The
  simulator advances, the video records the frame and the step counts toward LIBERO's step limit (unchanged:
  Spatial / Object 280, Goal 300, Long 520). Zero delta stops commanding motion; it does not freeze the arm (K31).
- Alternatives not taken: pausing the simulator (= EXP002), repeating the last action (keeps moving), enlarging the
  step limit (changes the benchmark; the budget effect is reported instead, K32).

## D29 — Warm-up before the first timed chunk (2026-11-29, EXP005)

- `execution.warmup_calls: 2`: each process runs two untimed predictions on the first real batch with fixed noise
  from a private generator (seed 0) before the first timed chunk, so no episode carries CUDA / cuDNN start-up cost and
  the per-episode RNG stream is unchanged (unit test; d = 0 + warm-up reproduces EXP002 sync, verify check 1).
  `latency.warmup_chunks: 0`: every chunk is timed and enters the statistics. Episodes' first chunks are still
  ≈ 25 ms slower than later ones (511–523 vs 487–496 ms mean) and are held for their own measured time.

## D30 — One rollout job per GPU for measured-latency runs (2026-11-29, EXP005)

- Two jobs per GPU inflated chunk latency by 10–20 % in EXP003 (K27). Measured delays become holds, so EXP005 runs
  one job per GPU on GPUs 1–3 (GPU 0 belongs to another user). Rendering stays on the job's GPU (K3).

## D31 — EXP005 scope: all 40 tasks (2026-11-29)

- Planned as task 0 of each suite (120 episodes); after that finished, the project lead asked for the full EXP002
  scope (40 tasks, 1,200 episodes) so that every EXP002 horizon has a paired delayed-sync counterpart.
  `eval.task_ids: null` in the same config; the resumable sweep skipped the finished task-0 jobs. Task 0 is also
  reported on its own (`EXP005_task0_*`).

## D32 — Action-budget timeout protocol (2026-11-30, EXP006)

- `execution.timeout_protocol`: `env_steps` (default; EXP002–EXP005 unchanged: the suite step limit L counts every
  env step, holds included) or `action_steps` (EXP006: L counts only non-hold actions; holds are still real env steps
  and simulated time but do not consume L). Hold vs action is the scheduler's state at that step, not the size of the
  command: a policy action that happens to be zero is an action step.
- The episode ends on success (checked on every step, holds included), on the step that executes the L-th action
  (after that step's success check), or at an env-step safety cap of ceil(4 L) (`env_step_cap_factor: 4`, recorded as
  `safety_cap`, separate from the timeout). 4 L leaves room for a mean delay of 3 × s steps per chunk; EXP005's
  measured delays were 9–15 steps per chunk.
- Three limits would end a long held episode early; none is edited in its source (rule 6):
  LeRobot's rollout loop (`step < env.call("_max_episode_steps")`, forced done at the last step), `LocalVectorEnv`
  truncation at `_max_steps`, and robosuite's `horizon` (K33). `instrumentation.extend_episode_limit` sets the vector
  env's `_max_steps` and robosuite's `horizon` as runtime attributes for that rollout only and wraps the vector env's
  `step` to return `truncated` at the budget; everything is restored after the rollout. Success detection, dynamics
  and task conditions are untouched (robosuite reads `horizon` only for its `done` flag).
- `max_steps` in `episodes.csv` is the env-step limit in force (the safety cap under `action_steps`);
  `action_budget` / `env_step_cap` / `timeout_protocol` are separate columns.

## D33 — EXP006 verification design and the render-noise rule (2026-11-30)

- Two verify configs (sweep suites are per config): `exp006_verify_time_and_sync.yaml` (libero_spatial task 0:
  d = 0 under `action_steps` vs EXP002 sync; `env_steps` with fixed d = 10 vs EXP005's verify run, bitwise) and
  `exp006_verify_budget.yaml` (task 0 of libero_object and libero_10: fixed d = 10, s = 10 under both protocols, and
  the main-run settings). libero_10 at s = 10 runs past robosuite's horizon, so the K33 fix is exercised.
- Rule applied to mismatches: as in EXP002 / EXP005 (D16, D21), a split counts as rendering nondeterminism (K24) when
  the initial observation and first chunk match and the trajectories are identical up to a later re-plan whose chunk
  differs slightly; such splits are reported, not treated as failures of the check.

## D34 — Four GPUs for EXP006 (2026-11-30)

- The project lead cleared GPU 0 (the other user's process had exited; idle at launch). EXP006 runs one job per GPU on
  GPUs 0–3 (EXP005: GPUs 1–3). Four simultaneous simulators add CPU load; chunk latency is CPU-launch-bound on this
  machine (K2), so EXP006's measured delays are compared with EXP005's before attributing any outcome difference to
  the protocol.
- Result: EXP006 chunk latency 487–491 ms mean / 541–542 ms p95 vs EXP005's 489–497 / 556–565 ms; d = 10.3 vs 10.4–10.5
  steps mean. No inflation from the fourth job.

## D35 — Asynchronous execution under measured latency (2026-12-01, EXP007)

- First chunk: with `first_chunk_delay` (now allowed for naive_async / rtc), the robot holds while it is computed and
  then executes it from index 0 (the paper's A_init is computed before the robot moves). Later chunks keep EXP003's
  rules: requested when the current chunk reaches index s, switched in at release, started at index d (time alignment).
- No clipping of measured delays. A late chunk (d > s) starts at index d >= s, so the next request is made at once and
  the effective re-planning interval becomes d. On buffer underflow (current chunk exhausted before release; always at
  s = H) the controller holds and the new chunk still starts at index d (EXP003 semantics, K34). Starting at index 0
  instead would make naive S50 identical to delayed sync S50.
- RTC-Identity unchanged from EXP003 (LeRobot `RTCProcessor`, β = 5, exp mask). The prefix is the unexecuted rest of the
  current chunk and its length is the guided region. d_est = max(last 10 measured delays), initial 10 (as EXP003 E); the
  held first chunk's delay is not fed to the estimator, as before. A deadline miss is d > d_est for a guided chunk. Late
  chunks, re-plan interval and observation-to-action age are recorded per episode.

## D36 — One action-budget rollout; the time-constrained outcome is its cut at L (2026-12-01, EXP007)

- EXP007 runs only the action-budget rollout. The time-constrained result (EXP005's rule) is the same rollout cut at L
  env steps, and SR(T) comes from the recorded success times. This is valid because execution before the end does not
  depend on the timeout rule: verified identical action for action for delayed sync (EXP006 check 3) and for naive async
  / RTC-Identity (EXP007, 40 / 40 episodes, fixed d = 10, s = 10, Object / Long task 0).

## D37 — EXP008: the official AGF code runs unmodified, in its own environment, on its own base policy (2026-12-01)

- The official repository (`third_party/reference_impl/agf` @ `09ed9a9`) is executed read-only in a separate
  environment (`envs/agf_lerobot`: python 3.12.9, torch 2.8.0+cu126, lerobot 0.5.2, the repository's pip freeze) with
  its own base policy `HuggingFaceVLA/smolvla_libero` @ `6721902` and the released checkpoints
  (`checkpoints/agf_official`, md5 = `MANIFEST.tsv`). Nothing of our LeRobot v0.7.0 pipeline enters the rollouts; our
  repository only queues the jobs and records provenance (`scripts/evaluation/run_agf_official.sh`). Reason: a
  reproduction must not depend on our pipeline or on our checkpoint, which is a different model (K36).
- Scope: task 0 of each suite × {Vanilla, QGF, AGF M=1, AGF M=4} × 50 episodes, i.e. the defaults of
  `evaluate.py --vla smolvla --env libero` (300 env steps for every suite, 10 executed actions per chunk, seed 0) with
  the paper's Table 10 suite-level weights. No weight sweep, no 40-task run and no RTC + AGF run: full-benchmark
  evaluations need the project lead's approval, and the paper's own numbers are 10-task suite means.
- One method per GPU (the paper runs all methods of a task on one GPU). Checked afterwards: the first-chunk guidance
  log of episode 0 of every guided rollout (GPUs 1–3) equals a reference recorded on one GPU to the last digit (12 / 12).

## D38 — EXP008 pairing: by episode index and by shared init state (2026-12-01)

- The official `LiberoEnv` advances its init-state index on every reset, including the reset it performs itself after a
  success, so episode k starts from init state (k + successes before k) mod 50 (K37). Runs of two methods share the
  init state only while their success counts agree.
- Every paired statistic is therefore reported twice: by episode index (all 50 pairs: same seed, same initial noise,
  same fixture placement; what the paper's protocol yields with this code) and on the pairs that also share the init
  state ("strictly paired"). Comparison videos use strictly paired episodes only.
- The rule is derived from the code and checked against the first frame of all 800 raw videos; it is not logged by the
  official evaluation. We do not re-run with fixed init states: that would change the official protocol.
- Multiplicity: Holm within two families, the pooled tests of the four comparisons (Vanilla vs QGF / AGF M=1 / AGF M=4,
  QGF vs AGF M=4) and the 16 task-level tests. Interval for ΔSR: paired bootstrap over episodes within task (20,000).

## D39 — EXP008 latency protocol: three quantities, one GPU, same batch and noise (2026-12-01)

- The official rollouts are ideal sync and record no latency, so latency is a separate benchmark
  (`scripts/evaluation/benchmark_agf_official_latency.py`): one otherwise idle V100, batch size 1, the recorded policy
  batch of the first observation of task 0 of each suite, the same initial noise for every call and mode
  (`set_seed` before each call, outside the timed region), CUDA synchronisation, 2 rounds × (5 warm-up + 50 timed).
- Three quantities are kept apart: (1) end-to-end chunk latency (prefix + 10 flow steps, uninstrumented), (2) the
  latency of one guidance step (the official `qgf_velocity` / `guidance_net_velocity` call, timed in a separate
  instrumented pass), (3) guidance overhead = chunk latency − Vanilla chunk latency. The paper's "3.6× faster" is (2),
  against a vectorised QGF on the authors' hardware (Fig. 4b; the paper's other timings use an RTX 4090); it is never
  compared with (1).
- `qgf_vmap`: the released code evaluates the 10-member critic in a Python loop, the paper times a vmap version. The
  benchmark adds a `torch.func.vmap` wrapper around the official critic as a latency-only reference (same parameters;
  equality with the loop is checked on the benchmark inputs). It is used in no rollout and carries no success rate.
- No rollout and no video encoding ran on the machine during the benchmark. Short single-process jobs did (analysis
  test runs, the adapter comparison and the env-seed probe on other GPUs); the two rounds per batch and mode are reported
  separately so that drift would be visible.

## D40 — EXP008 verification scripts are versioned; existing outputs are never overwritten (2026-12-01)

- The first asset check, reference recording and adapter comparison were run from `scratch/` (unversioned). The same
  checks now live in `scripts/evaluation/` (`verify_agf_official_assets.py`, `record_agf_official_reference.py`,
  `compare_agf_adapter_with_official.py`, plus `compare_smolvla_checkpoints.py` and
  `benchmark_agf_official_latency.py`), committed before they were run again.
- New runs write new files next to the old ones (`official_reference_4suites.pt`,
  `adapter_vs_official_4suites.json`); the first outputs (`official_reference.pt`, `adapter_vs_official.json`, Goal and
  Long only) are kept. The new reference reproduces the first one bit for bit on the two shared suites.
- `asset_check/official_checkpoints.json` is still the file written by the scratch version (same checks); it was read
  and audited, not regenerated.

## D41 — EXP009: the official guidance runs inside our pipeline as the scheduler's extra-guidance hook (2026-12-01)

- EXP009 measures guidance alone, so everything else is ours and equal for the three methods: LeRobot v0.7.0,
  `libero_eval`, the synchronous `ChunkScheduler`, EXP002's episode protocol. The official parts are loaded, not
  re-implemented: base policy `HuggingFaceVLA/smolvla_libero` @ `6721902` (`configs/policy/smolvla_hf_libero.yaml`), the
  official critic and AGF M=4 network of each task with the official loaders, and the official guidance rule through
  `qguided_rtc.guidance.agf_official` (verified step by step against the official sampler in EXP008).
- Guidance types `official_qgf` / `official_agf` (`configs/method/official_{qgf,agf}.yaml`) install the adapter on the
  hook that `GuidedRTCProcessor` already offers (`extra_guidance(x_t, v_t, time)`), with RTC off. The checkpoints are
  loaded per task when the task starts; path, md5 and weight go into `summary.json`.
- Vanilla is `method: sync` on the pipeline's plain sampling path, as every earlier baseline. The guided path differs
  only in its autograd context and the hook; at weight 0 it returns bit-identical chunks, which the pre-flight and the
  verify run check. A consequence for latency is K45.
- The official repository and checkpoints are never written: the adapter imports with `sys.dont_write_bytecode`.

## D42 — EXP009 protocol: EXP002's episodes, the official render size, Table 10 weights, released bounds (2026-12-01)

- Episodes: fresh env per task, episode k = LIBERO init state k (k = 0–9), reset seed 42 + k, one sampling seed per
  episode, batch size 1; identical for the three methods. LeRobot v0.7.0's `LiberoEnv` does not reset after a success,
  so the init state cannot depend on earlier outcomes (the problem of K37 does not exist in this pipeline).
- Step limits 280 / 280 / 300 / 520 as in EXP002–EXP007, not the official evaluation's 300 for every suite (K39).
  Success within 300 steps is derived from the same rollouts.
- Observations are rendered at 256 × 256 (`benchmark.env.observation_height/width`), the official evaluation's size,
  instead of v0.7.0's default 360: with it the policy batch at reset is bit-identical to the official pipeline's.
- Weights: the paper's Table 10 suite-level values (QGF 2 / 1 / 4 / 1, AGF M=4 4 / 2 / 4 / 4). The released QGF clip
  (region norm ≤ 1.0, absolute) and AGF clamp (min(1, ‖v‖ / ‖g‖)) stay. No vmap critic, no norm matching, no weight
  sweep, no AGF M=1, no RTC, no asynchronous execution, no run on `lerobot/smolvla_libero`.
- Vanilla is evaluated anew: EXP002's baseline is a different model (K36).

## D43 — EXP009 verification: pre-flight on recorded official inputs, weight-0 arms, repeated arms (2026-12-01)

- Pre-flight (`scripts/evaluation/verify_exp009_integration.py`): task definitions of both LIBERO installs, checkpoint
  md5, the policy batch at reset against the batch recorded from the official pipeline (EXP008), action statistics,
  Q / gradient / AGF output on the official sampler's recorded step inputs, flow times, sign, weight 0, determinism.
- Verify run (`exp009_verify.yaml`, task 0 of each suite × 2 episodes): the three methods, both guided paths at
  weight 0, and a second run of Vanilla and of both weight-0 arms.
- Gate rule for weight 0: two runs of one configuration can split in mid-episode when a rendered frame differs by a
  pixel level (K24), so an exact-equality gate on single runs fails at random (it did: one episode, step 90). An episode
  passes when some weight-0 run equals some Vanilla run for its whole length; every run-to-run split is listed in
  `EXP009_verify_integrity.json`. The repeated arms measure how often identical runs split (2 of 24).
- The main run has no repeated arm: its scope was fixed at 1,200 episodes. The noise floor of its paired counts is
  therefore not measured in the main run itself (K44).

## D44 — EXP009 statistics (2026-12-01)

- Three paired comparisons (Vanilla → QGF, Vanilla → AGF M=4, QGF → AGF M=4) on episodes that share task, init state,
  reset seed and sampling seed. Exact McNemar test; Holm within two families (the 3 pooled tests; the 12 suite-level
  tests). Interval for ΔSR: bootstrap over the 40 tasks (10,000 resamples), because episodes of a task are not
  independent. No task-level tests: 10 episodes per task.
- Success steps on episodes that succeed under both methods (mean difference with task-bootstrap interval, Wilcoxon).
- Success within an action budget T: the recorded rollouts cut at T (exact under ideal sync). For LIBERO-Long the
  paired outcome is also reported at T = 300 and 400 (`EXP009_long_paired_within_budget.csv`).
- No method's improvement is assumed: every difference is reported with its interval, and "not significant" is stated
  where it applies.

## D45 — EXP009 latency: rollout record and a separate benchmark, guidance separated from integration (2026-12-01)

- Two sources, never mixed. (1) The rollouts: every chunk's latency and the adapter's own timer around each guidance
  call, with four jobs on the machine. (2) `evaluation.latency_benchmark`: one idle V100, the first observation of
  task 0 of each suite, the same noise for every variant, 5 warm-up + 50 timed chunks per input and variant, variant
  order rotated per input, CUDA-synchronised.
- Three quantities as in D39: chunk latency, the latency of one guidance step, overhead per chunk.
- Benchmark variants `base_inference_mode` (Vanilla as in the rollouts), `base_no_grad` and `hook_no_guidance` (the
  guided arms' sampling path with no guidance), `official_qgf`, `official_agf`. Overhead is reported against Vanilla
  (what the rollouts paid) and against `hook_no_guidance` (what the guidance itself costs); the difference is our
  integration (K45).
- Ideal sync: latency never reaches the simulator. Success rates and latency are reported side by side, and the report
  says so wherever both appear.

## D46 — EXP010 design: real-time execution on the official base policy, measured delay, action budget (2026-12-01)

- Same base policy, critics and M=4 guidance networks as EXP009, all frozen; 50-action chunk, s = 10 and 25, critic
  horizon 10, 10 flow steps, 20 Hz, 40 tasks × 10 episodes, seed 42, one job per GPU.
- Delay = the latency each chunk measured, d = ceil(latency × 20 Hz); no artificial delay, no clipping.
- Action-budget matched as EXP006: 280 / 280 / 300 / 520 executed actions; hold steps do not count. The
  time-constrained outcome is the same rollout cut at the budget in env steps.
- 23 planned conditions: Phase A (7: ideal sync s = 25, delayed sync, naive async, RTC-Identity at both horizons),
  Phase B (12: the three real-time modes + QGF and + AGF M=4), Phase C (4, D53). Ideal sync at s = 10 without and with
  guidance is EXP009's main run, read under EXP010 names; it is not run again.
- Phase A first, then B; a low Phase A result is no reason to skip Phase B (project lead).
- Conditions differ by config only (`configs/experiment/exp010_*.yaml`, methods `official_qgf` / `official_agf`).

## D47 — RTC + value guidance is a sum on the base velocity (2026-12-01)

- `v = v_base + c_RTC + c_value` at every flow step. `c_RTC` is LeRobot's identity-variant correction; `c_value` is
  the official guidance term. Both are computed from the same noisy action and the same base velocity.
- The QGF clean-action estimate and the AGF velocity norm use `v_base`, not the RTC-corrected velocity.
- First chunk of an episode (no prefix): no RTC, value guidance as in EXP009. The value window stays on indices 0–9.
- Implementation: the denoiser handed to LeRobot's `RTCProcessor.denoise_step` is wrapped so that the base velocity
  is kept; LeRobot's result is unchanged bit for bit and the guidance receives `v_base`. No file of the official AGF
  repository is changed.
- Phases A and B contain no delay-aligned guidance, mask, longer critic horizon or re-training.

## D48 — RTC's initial delay estimate comes from the verify run (2026-12-02)

- RTC needs a delay estimate before any delay is measured. EXP007's value (10) belongs to another policy and GPU load.
- The measured-delay verify run gave medians of 20 (RTC), 25 (RTC + QGF) and 21 (RTC + AGF M=4) control steps; these
  are the initial estimates of the main runs. Values one step lower, used in that verify run, missed the first guided
  chunk's deadline in 62–100 % of episodes.

## D49 — EXP010 verification: pre-flight, three verify runs, equalities judged with evidence (2026-12-02)

- Pre-flight on the real model (single chunks): the statistics path leaves LeRobot's RTC bit-identical, weight 0 =
  RTC, RTC off + value = value only, the sum rule, value term zero outside the window, first chunk guided.
- LeRobot rejects a maximum guidance weight of 0, so "RTC off" is β = 1e-30.
- Verify runs on 4 representative tasks (task 0 of each suite, 2 episodes): (1) EXP007's scheduler reproduced on its
  own checkpoint; (2) fixed delays in the regimes the main runs are in (s = 10 with d = 18: every later chunk late;
  s = 25 with d = 27: underflow), with arm pairs that must coincide; (3) measured delay: the whole pipeline, EXP009's
  ideal sync reproduced, initial estimates, and the shadow probe.
- Two runs of one configuration can split when a rendered frame differs by a pixel level (K24). Every arm of an
  equality is therefore run twice, the second time with the policy's inputs recorded. An episode passes when some run
  of one arm equals some run of the other for its whole length, or when its split is a verified render-noise split:
  everything before the first differing chunk identical, its state identical, its input images different.
- Shadow probe (verify runs only, it doubles inference): each guided chunk is generated again at weight 0 with the
  same noise; the difference per chunk index is what the guidance changed.

## D50 — EXP010 metrics (2026-12-02)

- Correction norms per flow step and their ratio to the base velocity; cosine between the RTC and the value correction
  on the value window; displacement of an index = norm of the mean correction over the flow steps.
- Real time: delay, late chunks (d > s), deadline misses (d_actual > d_est), estimate capped by the prefix, underflow
  steps, hold ratio, boundary jump, frozen-prefix error.
- Statistics as EXP009: exact McNemar on episode pairs, bootstrap over tasks, Holm within a family (execution,
  guidance, combined, hard mask, horizon). SR(T) from the recorded success times.
- RTC × value interaction = (RTC + g − RTC) − (naive + g − naive); defined, but not computable after D55.

## D51 — EXP010 latency microbenchmark (2026-12-01)

- As D45, with variants that add one component each: `base_inference_mode`, `base_no_grad`, `hook_no_guidance`,
  `rtc_identity`, `official_qgf`, `official_agf`, `rtc_official_qgf`, `rtc_official_agf`.
- Phase C has its own run (`rtc_official_qgf_da`, `rtc_official_agf_da` next to the simple sum). Latencies of the two
  runs are not compared with each other.

## D52 — Run order: the RTC conditions first, a gate after every stage (project lead, 2026-12-02)

- Order changed before the main runs: RTC-Identity of Phase A, RTC + guidance of Phase B, then the rest.
- A gate follows every stage and the chain stops at the first failure. Gate reports of the chain are written outside
  the repository, so the tree stays clean while jobs record their commit.

## D53 — EXP010 Phase C: hard mask on the frozen indices, delay-aligned value window (project lead, 2026-12-02)

- Reason: with the simple sum the value window 0–9 lies inside the indices the robot already executes from the
  previous chunk (K49). The 19 conditions of Phases A and B and their results are kept; Phase C is added.
- `v = v_base + c_RTC + m · c_value`, m = 0 on the frozen indices (the first min(d_est, RTC horizon, prefix length)
  indices), m = 1 elsewhere. RTC, its exponential weights and the guidance weights are unchanged. No soft mask.
- C0, mask only (diagnostic, 4 tasks): window 0–9 kept. C1, delay-aligned (main, 4 conditions, 1,600 episodes):
  window `[d_est, d_est + 10)`.
- Implementation of C1: the adapter rotates the chunk so that the official critic and guidance network, which read
  indices 0–9, receive the window, applies the unchanged official rule and rotates the result back. Only the d_est
  available at request time is used. A window that does not fit in the chunk is omitted and counted. The first chunk
  keeps window 0–9.
- Stated with every result: C1 feeds the critic and the network a later part of the chunk than they were trained on
  (K58), and it changes window and mask together, so a difference to the simple sum is not the effect of the mask.
- Phase C ran after the RTC conditions; the main chain was paused for it.

## D54 — EXP010 Phase C verification (2026-12-02)

- Pre-flight, 8 checks: nothing on frozen indices; partial mask untouched elsewhere; window at d_est; every flow step
  = RTC + the window term; d_est = 0 equals the simple sum bitwise; weight 0 equals RTC bitwise; a window that does
  not fit is omitted.
- Fixed-delay verify run: delay-aligned at d = 0 equals the simple sum and at weight 0 equals RTC for whole episodes;
  mask only and delay-aligned at d = 18 differ from RTC. Measured-delay verify run: mask only and delay-aligned at
  both horizons, with the shadow probe.
- The gate checks every Phase C episode: value term zero on the frozen indices, frozen indices = d_est, window on
  later chunks and on the first chunk, omitted windows counted.

## D55 — EXP010 plan reduced: Phase C and the rest of Phase A only (project lead, 2026-12-02)

- 11:30: the project lead asked to pause because the core idea of the research had changed. Job dispatch was frozen;
  the four jobs that were running finished. Nothing was stopped or repeated.
- 12:22: "after Phase C, run only Phase A". Phase C was resumed, then naive async, delayed sync and ideal sync s = 25
  of Phase A. The launcher that would have continued into Phase B was replaced.
- Not run: delayed sync and naive async + QGF / + AGF M=4 at both horizons (8 conditions, 3,200 episodes).
- Recorded in the config: `sweep.not_run` of `exp010_phase_b.yaml`. The gate does not expect these arms and stops if
  one of them has runs. To run them later, delete the list and resume the sweep.
- Consequences: value guidance under real delay is measured with RTC-Identity only; the RTC × value interaction is
  not computable; EXP010 is registered as completed with a reduced plan.

## D56 — EXP010 guidance-utilization analysis (project lead, 2026-12-02)

- Added for Phase C, from existing records, s = 10 and 25 apart, no rollout repeated: guidance utilization rate;
  first chunk vs later chunks; d_est vs actual delay and its relation to utilization; share of the correction on
  executed vs skipped indices; RTC / simple sum / mask only / delay-aligned; Q kept apart from success; RTC + QGF's
  drop as guidance vs latency / underflow, stated as a hypothesis unless causal.
- Definitions: a guided action is a chunk index whose value term is not zero; GUR = guided actions executed /
  generated; "started chunks" leaves out chunks the robot never began (the last chunk of most episodes); correction
  share = displacement on executed indices / all guided indices; delay error = d_actual − d_est.
- Mask only exists only as the 8-episode diagnostic and is reported as such.
- Q: recorded only where a critic is called; the single-chunk pre-flight probe is the only measurement with an
  unguided reference. What cannot be computed is listed in the README.

## D57 — EXP010: the eight dropped conditions are run after all (project lead, 2026-12-03)

- The project lead asked to run all of EXP010. Delayed sync and naive async + QGF / + AGF M=4 at s = 10 and 25
  (3,200 episodes) are restored; `sweep.not_run` is removed from `exp010_phase_b.yaml`.
- Nothing that was run is repeated. The reports of 2026-12-02 (15 conditions) stay in the history (`3866cee`) and are
  regenerated with all 23 conditions when the runs end.
- These arms run at a later commit than the RTC arms (`837faef`) and Phase C (`2aa07d2`). Since `2aa07d2` only the
  analysis, the comparison-video layout, configs, tests and docs changed; no rollout code did.
- Cross-commit check, added to the report: the first chunk of an episode has no prefix, so it must be identical in
  every execution mode that uses the same guidance (same observation, seeds and weights).

## D58 — EXP010 final analysis with all 23 conditions (2026-12-03)

- The eight restored conditions finished (3,200 episodes, 32 jobs, none failed, gate passed). EXP010 is reported with
  all 23 conditions; the plan reduction of D55 no longer applies to the results. The 15-condition reports stay in the
  history (`3866cee`).
- Holm families: 6 execution tests; 18 guidance tests (three real-time modes × two horizons × Vanilla → QGF,
  Vanilla → AGF M=4, QGF → AGF M=4); 4 tests naive async + g → RTC + g; 10 hard-mask tests; 12 horizon tests; EXP009's
  3 ideal-sync tests stay their own family. The guidance family had 6 tests in the 15-condition report, so the Holm
  values of the RTC pairs changed (RTC → RTC + QGF at s = 25: 0.006 → 0.018; RTC + QGF → RTC + AGF M=4 at s = 25:
  0.046 → 0.138). Unadjusted p values and intervals are unchanged.
- The RTC × value interaction of D46 is computed now (naive async + guidance exists): bootstrap over tasks on the
  episodes all four conditions share.
- Cross-commit check of D57 is a table of the analysis (`first_chunk_table`, results section 18): per guidance, every
  condition against the first one. Episodes whose rendered initial observation differs between two runs (K23, K24)
  are counted separately from a first chunk that differs on an identical observation. Result: 0 of the latter in
  23 condition pairs.
- p values below 0.001 are printed as `< 0.001`.

## D59 — EXP011 RTC guidance strength ablation: design (project lead's specification, 2026-12-03)

- Question. From s = 25 to s = 10 ideal sync and naive async gain and RTC does not (EXP002 / EXP006 / EXP007 on the 450 M
  policy: 75.8 → 81.0, 71.5 → 78.5, 58.0 → 63.2, RTC-Identity 59.0 → 58.0; EXP010 on the 605 M policy: RTC 42.5 = 42.5).
  Hypothesis under test (continuity–adaptability trade-off): RTC's continuity constraint limits how far a new chunk
  can follow the new observation. Ablation: max guidance weight β = 1, 3, 10 at s = 10 / 25; β = 5 is EXP010's
  rtc_s10 / rtc_s25 and is not run again. No β is expected to be better; every β is reported by the same rules.
- What β is. `RTCConfig.max_guidance_weight` is the upper bound of a flow-time dependent weight:
  weight = min(β, ((1 − τ)² + τ²) / (τ (1 − τ))), τ = 1 − time, in LeRobot's `RTCProcessor.denoise_step` and in the
  official `realtime_action` alike. With the policy's 10 Euler steps the unbounded weight is ∞, 9.11, 4.25, 2.76, 2.17,
  2.00, 2.17, 2.76, 4.25, 9.11, so β = 1 is the weight in all 10 steps (a constant), β = 3 in 5, β = 5 in 3 and
  β = 10 in 1 (τ = 0 only). The ablation therefore changes the profile of the weight over flow time together with its
  size; β = 10 differs from β = 5 in three steps only. β is not turned into a factor on the correction.
- Unchanged: exponential prefix mask, identity Jacobian (LeRobot as shipped), frozen / intermediate / new regions,
  delay estimate (max of the last 10 measured delays, initial estimate 20), scheduler and chunk replacement, model
  revision, pre-processing, episodes and seeds, action budget. QGF / AGF are not used.
- Naive async (EXP010) is shown as the reference without an RTC correction. It is not a β = 0 condition: it samples
  in inference mode without the guided path and has a lower latency (872–881 ms against 985 ms).
- β = 0. LeRobot's config rejects a non-positive weight at construction. The verify rollouts use β = 1e-30 (the
  correction is below float resolution); the probe and the pre-flight also set 0.0 on the config object. Both are
  checked to give the base velocity exactly. There is no 400-episode β = 0 condition.
- Recording. With statistics on, the processor keeps the weight LeRobot applied in every flow step (LeRobot reports
  it through its own tracking call) and returns per-step norms of the RTC correction and the base velocity; all
  conversions happen after the chunk is sampled. Nothing is added to the timed sampling, because the reuse of β = 5
  needs the latency of the new conditions to be that of EXP010's.
- Same-input probe (`execution.shadow_rtc_betas`). In fixed-delay rollouts at β = 5 every chunk with a prefix is
  sampled again at β = 0, 1, 3, 5, 10 from the same observation, noise, prefix and delay estimate (untimed). It
  gives, per region and on the executed indices, the distance to the chunk without RTC, the distance to the replaced
  plan and the pull = share of the way from the one to the other. These are proxies of how much the guidance holds a
  new chunk to the old plan; they do not measure adaptation to a changed scene.
- Regions of a chunk, by the estimate RTC was given: frozen = the first min(d_est, prefix length) indices (prefix
  weight 1), intermediate = up to the end of the prefix, new = the rest. The scheduler's per-episode columns
  (`frozen_prefix_error_mean`, `overlap_error_mean`) split at the actual delay instead; the analysis recomputes the
  distances by region from the recorded chunks.
- Verification before the main run: pre-flight on the real model (12 checks), a fixed-delay verify run (β = 5 at this
  commit against EXP010's fixed-delay runs, β = 1e-30 against naive async, β only at d = 20, the probe) and a
  measured-latency verify run of every main condition and of β = 5.
- Analysis. Paired tests on the 400 episode pairs (exact McNemar; Holm within the families β against 5: 6 tests, the
  other β pairs: 6, naive async against every β: 8, s = 25 against s = 10: 5); ΔSR(β) = SR(s = 10, β) − SR(s = 25, β)
  and interaction(β) = ΔSR(β) − ΔSR(5) with a bootstrap over the 40 tasks (the four conditions of a row resampled
  together); deadline miss = d_actual > d_est over all later chunks, kept apart from the delay-estimate error and
  from d > s.
- Figures keep EXP010's style. Colours: β is ordinal (one hue, light to dark), the two horizons take the first two
  categorical slots, naive async is a dashed reference level in the horizon's colour (EXP010's amber for naive async
  next to orange fails the palette validator's normal-vision floor).

## D60 — EXP011 verification before the main run: outcome (2026-12-03)

- Pre-flight on the real model, task 0 of each suite, three geometries (`outputs/EXP011/verification/rtc_strength_checks.json`,
  commit `59ec6d2`): all 12 checks passed. β = 5 with the new recording is LeRobot's processor bit for bit (every
  flow-step velocity and the chunk) and reproduces the numbers of EXP010's pre-flight exactly; β = 0 and β = 1e-30
  give the base velocity exactly and the chunk of plain sampling bit for bit; the recorded weights are
  min(β, flow-time weight), with β the weight in 10 / 5 / 3 / 1 of 10 steps; on one and the same x_t the correction
  at β′ relative to β = 5 is min(β′, free) / min(5, free), not β′ / 5; the prefix mask is the official formula with
  its three regions; the RTC term is exactly zero on the new indices.
- Fixed-delay verify run (`exp011_verify_fixed`, 136 episodes): gate passed. β = 5 at this commit executes the same
  actions as EXP010's fixed-delay runs in 8 / 8 episodes (s = 10, d = 18) and 8 / 8 (s = 25, d = 27). β = 1e-30
  equals naive async in 8 / 8 and 7 / 8 episodes; the one split is a verified render-noise split (5 input-image
  values differ at the first differing chunk, everything before identical). β = 1, 3, 10 differ from β = 5 in every
  episode. The request schedule is the analytic one for every β: the scheduler does not depend on β. Identical
  configurations split in 1 of 24 repeated episodes.
- Measured-latency verify run (`exp011_verify_measured`, 64 episodes): gate passed. The resolved settings of every
  run differ from EXP010's RTC run of the same horizon and suite in the max guidance weight only (next to the arm
  name and the verify run's task / episode subset); the first chunk of every episode equals EXP010's; every recorded
  weight follows the bound. The gate first reported a failure that was its own: it compared a run with EXP010's run
  of another suite (a job runs one suite). The comparison now matches runs by suite; no run was affected.
- Latency at this commit under the main run's load (four jobs): 981–1,005 ms per condition, against 974 / 985 ms
  for EXP010's β = 5 on the same eight episodes of its main run and 969 / 995 ms in its verify run. The spread
  between jobs is about ±2 %, and the mean sits on the boundary between a delay of 20 and of 21 steps (1,000 ms),
  so the delay of a chunk depends on the job's GPU and load as much as on anything else. The analysis reports
  latency and delay per condition; the initial delay estimate stays at 20 (EXP010).
- No problem was found in EXP010's scheduler. The verification makes one of its properties explicit: with a delay of
  about 20 steps every chunk at s = 10 is late (d > s), the next request is made when the chunk is released, and a
  chunk executes about d actions. The nominal horizon of 10 is never what is executed (K59).

## D61 — Preparing the move to another server: handoff document, reproduction scripts in the repository (2026-12-03)

- The project lead plans to continue on a server with RTX A6000 GPUs. A fresh clone must be enough to understand
  what was done and to repeat it; `docs/handoff.md` is the entry point (snapshot, what is not in git and what to
  copy, weights, results of every experiment, what depends on the hardware, how to finish EXP011).
- `scripts/experiments/`: the launchers, the recorded-run correctness checks of EXP005–EXP007 and the
  comparison-video sets as they were run, moved from the workspace `scratch/` directory with the V100 server's
  absolute paths replaced by the `QRTC_*` variables of `env.sh`. `scripts/setup/setup_agf_environment.sh`: the
  environment of the official AGF code (EXP008). The READMEs that pointed to `scratch/` point there now.
- Rule 9 of `AGENTS.md` stays: throw-away debugging code belongs in `scratch/`. A script belongs in the repository
  once a README names it as a step towards a reported result. The probes cited as evidence in earlier decisions
  (`scratch/probe_*.py`, `scratch/profile_chunk_latency.py`) stay where they are; what they showed is written in the
  decisions that cite them.
- `setup_environment.sh` also clones the official AGF code at `09ed9a9`, downloads `HuggingFaceVLA/smolvla_libero` @
  `6721902` and reports a missing `checkpoints/agf_official`; `verify_environment.sh` checks the AGF commit;
  `dependencies.lock.yaml` records the Phase 2 additions.
- Not re-executed after the move (the GPUs are running EXP011): the shell scripts (syntax-checked only) and the new
  steps of `setup_environment.sh` as part of a full setup (their commands were run on their own).
  `check_exp007_correctness.py --arms verify` was run from its new location on the recorded runs.
- The official checkpoint files were checked against the release manifest (240 of 240 md5 match).
- These changes were committed while EXP011's main sweep was running. Jobs that start afterwards record a newer
  commit than the first four (`e20f49a`); no file under `src/qguided_rtc/{execution,guidance,evaluation}` or
  `configs/` changed between them.

## D62 — What is to be reproduced on the new server, and how it stays apart from the V100's record (2026-12-03)

- The project lead's list for the A6000 server: EXP000, EXP002, EXP006, EXP007, EXP011.
- The list pulls in two things it does not name: EXP005 (its three conditions are loaded by the analyses of EXP006
  and EXP007) and four conditions of EXP010 (naive async and RTC at β = 5, s = 10 / 25: EXP011's reused baselines
  cannot come from another machine). About 9,600 main episodes in all. None of it needs a critic or a guidance network.
- The V100's runs and reports are a record and are not overwritten: the new server writes its runs to its own
  `outputs/` (the V100's, if copied, live in `outputs_v100/`) and its tables and figures to `reports/a6000/`
  (`--reports-dir`; added to `horizon_sweep` for this). Paired comparisons stay within one machine.
- Whether the measured-latency experiments are repeated with the new machine's own delay or with the V100's delay
  fixed is not decided; it is decided with the project lead once the latency on the A6000 is measured. Config values
  that encode the V100's latency (`initial_delay`, the fixed-delay verify arms) are derived again there, in new
  configs.
- `verify_exp011_rtc_strength.py --skip-exp010-reference`: the comparison with EXP010's recorded pre-flight is a
  check between two runs on one machine and can be left out elsewhere.
- Details and the order of the runs: `docs/handoff.md` §14.

## D63 — The baseline designs are also to be run with the official checkpoint on the new server (project lead, 2026-12-03)

- EXP000–EXP007 ran with `lerobot/smolvla_libero`; the official QGF / AGF release and EXP008–EXP011 use
  `HuggingFaceVLA/smolvla_libero`, a different model (K36). The project lead asked for the designs of EXP000, EXP002,
  EXP006 and EXP007 with the official checkpoint as well, on the A6000 server.
- For that checkpoint the V100 record holds ideal sync, action-budget delayed sync, naive async and RTC-Identity at
  s = 10 / 25 (EXP009, EXP010) and nothing at s = 50.
- They are new experiments: new experiment IDs, new configs, their own READMEs; the analysis modules of EXP006 /
  EXP007 are to be parametrized by config, not copied. Not specified further and not started; details in
  `docs/handoff.md` §14.6. The first prompt for the new server (`docs/first_prompt_new_server.md`) asks for the
  ideal-sync horizon sweep with this checkpoint at once and for a plan for the measured-latency designs.

## D64 — Setting up the A6000 server: the V100's uv, the unchanged lock, CPU placement recorded (2026-12-03)

- **uv 0.13.7 from the workspace, not the shared uv 0.11.32.** The server's uv (miniconda base, shared by every user of
  the account) offers CPython 3.12 only up to 3.12.13; the V100's environment and `verify_environment.sh` require
  3.12.16 (`dependencies.lock.yaml`). The uv 0.13.7 release binary was put in `$QRTC_WORKSPACE/tools/uv-0.13.7/`
  (sha256 checked) and used for `setup_environment.sh`. Alternatives: the shared uv (another interpreter patch
  release; the verify script fails), upgrading the shared uv (changes other people's tool). `uv.lock` and every
  package version are unchanged; torch 2.14.1+cu126 runs on sm_86 (verify script: `sm_86` in the arch list).
- **CPU placement is recorded.** The chunk latency here is host-bound and changes by up to ≈ 30 % with the CPU
  placement (K65). `system.cpu_affinity` and `system.cpu_count` were added to every run's `metadata.json`
  (`535b714`). The latency benchmark is reported twice: unpinned, as the handoff's command runs it (and as the
  V100's benchmark ran), and pinned with `taskset -c 4` to one core of the GPUs' NUMA node with an idle SMT sibling
  (the best case). Rollout jobs are not pinned; whether measured-latency runs on this machine should pin each job is
  left to the project lead (it changes d).
- Nothing else in the code changed for the new machine; the EGL mapping is derived per machine by the existing tool.

## D65 — Measured-latency series on the A6000 server, and its CPU placement decided first (EXP012) (project lead, 2026-12-04)

- **Measured latency (option A).** The project lead decided on 2026-12-04 that the measured-latency designs are run on
  the A6000 server with this machine's measured latency, as a new series (`docs/handoff.md` §14.2 item 1, §16.4). Its
  results are not paired with the V100's measured-latency runs. The alternative, fixed delays at the V100's values,
  was not chosen.
- **Placement first.** The latency here is host-bound and changes by up to about 30 % with the CPU placement (K65), so
  arms run in different jobs could get different delays for reasons unrelated to the method. Before the series,
  EXP012 compares, at the load of a main run (eight jobs, one per GPU), the setting of every earlier run (OS
  placement, 8 OpenMP threads per job) with one physical core per job on the GPUs' NUMA node and 2 OpenMP threads
  (`sweep.cpu_pinning: physical_core_per_gpu`, added for this), for both policies. The two settings differ in two
  factors; EXP012 chooses between settings and does not separate them.
- **Decision rule, fixed before the runs.** Per policy, pinning is better when (1) the mean over the two arms of the
  spread of the four job means (max − min) is smaller, (2) the median over the eight jobs of (p95 − median) is
  smaller, and (3) the mean latency is at most 5 % higher. Pinning is adopted when it is better for both policies.
  Implemented in `qguided_rtc.analysis.placement_check` before any EXP012 run.
- **`initial_delay`.** EXP012's arms use d of the one-core latency benchmark (450 M: 6 / 7, 605 M: 12 / 13 for plain
  sampling / RTC-Identity). The series' own values come from each experiment's verify run under the chosen placement
  (§14.2 item 2); EXP012 reports d under load as a candidate.
- **Order agreed with the project lead:** EXP012 → the ideal-sync runs (EXP000, EXP002 and the official-checkpoint
  horizon sweep, which takes the next ID, EXP013) → the measured-latency series.
- **Outcome (2026-12-04, EXP012).** Pinning was better for the 450 M policy (all three criteria) and not for the 605 M
  policy (spread of job means 18 → 38 ms; tail 134 → 20 ms, mean −2.8 %), so by the rule it is **not adopted**: the
  measured-latency series runs unpinned with 8 OpenMP threads per job, as every earlier run. A post-hoc check on the
  window in which all eight jobs ran (EXP012 README) does not change the outcome (605 M spread 13.4 vs 16.6 ms). Delay
  under the load of eight unpinned jobs (median d): 450 M 7 (naive) / 8 (RTC-Identity), 605 M 13 / 14. The ideal-sync
  runs (EXP000, EXP002 reproductions, EXP013) run unpinned; started on 2026-12-05 after the project lead's go-ahead.

## D66 — EXP011 completed: what was and was not done when the latency of the jobs turned out to differ (2026-12-06)

- **No job was run again.** The first finished job of the main sweep (β = 1, s = 25, LIBERO-Long) had a median chunk
  latency of 1,036 ms against 977 ms for EXP010's β = 5 job of the same suite. Results are never overwritten
  (`AGENTS.md` rule 5), and repeating a job until its latency fits would be a selection of results. The sweep ran on
  as launched; the difference is reported (K62; EXP011 README sections 6, 9 and 11).
- **Per-job reporting added to the analysis** (`1617234`, while the sweep ran; rollout code and configs untouched):
  latency, delay-step shares and successes of every rollout job, and the difference from the β = 5 job of the same
  horizon and suite (tables section 14, figure 14).
- **Two analyses were added after the results were seen** and are labelled exploratory in the tables and the report:
  the rank correlation between a job's difference in delay and in successes from its β = 5 job (`56b160c`), and the
  variation of the arm action at the end of failed episodes (`1a54383`), which answers the specification's question
  whether a high β keeps a wrong motion going. Its threshold (0.2) was set by hand.
- **No causal statement about β and success.** The specification says not to conclude causally if guidance strength
  and latency are not separated; they are not (measured latency was required for the main run). The report states the
  effect of β on the actions, which was measured at a fixed delay, and no effect of β on success.
- **Not done, for the project lead to decide:** the six conditions and β = 5 at a fixed delay on the full benchmark
  (2,800 episodes), the control that would separate β from the latency of a job. It is a new experiment, outside
  EXP011's specification.
- Figure 3 has two panels (all conditions; the RTC conditions alone with β as the marker shape) because the eight RTC
  points lie within 0.26 units and 5 points of each other; figures 13 and 14 are supplementary to the twelve required.

## D67 — EXP014: temporal misalignment-aware critic (specification of the project lead, 2026-12-06); ID and data design

- **Research direction, stated with this specification.** The core problem is observation–action temporal misalignment:
  an asynchronous chunk is executed d steps after its observation, so a critic is asked for Q(o_t, A[t+d:t+d+10]). The
  method the project proposes keeps the existing critic and predicts the future observation or feature. A critic
  trained for the misaligned input, Q_delay(o_t, A[t+d:t+d+10], d), is the training-based baseline and is what EXP014
  builds (pilot: task 0 of the four suites; Phase A audit and dataset, B pilot training, C critic evaluation, then
  small QGF rollouts; all 40 tasks decided afterwards).
- **ID.** The specification says EXP013. EXP013 is registered and running on the A6000 server (official-checkpoint
  horizon sweep), and run directories carry the ID, so it cannot be reused. Registered as EXP014; reported to the
  project lead.
- **Training code.** No separately delivered copy is in the workspace; the official repository @ `09ed9a9` has the
  training code and is used read-only. Audit: `experiments/EXP014_*/README.md` §2, including the finding that the
  released code trains the critic on env-unit actions and queries it with normalised ones.
- **Data: fixed-delay rollouts, not relabelled synchronous ones.** The value a critic learns by SARSA is that of the
  policy that produced the data. A delay-d sample therefore comes from a rollout executed with delay d (RTC-Identity,
  β 5, s 25, the executor of the later QGF check), and the critic's delay input always equals the execution delay of
  the rollout. Mixing lags inside one rollout (a synchronous trajectory read with a 20-step lag) would tie the delay
  input to returns of another policy. Fixed rather than measured delay: the schedule is the same in every episode and
  on every GPU, and the six delays of the specification are covered evenly.
- **Windows.** A sample is (o at step u − d, the 10 actions executed from step u, d); rewards, discount and the
  bootstrap are counted from u; the next sample is the window at u + 10 with the same lag. Every step u of an episode
  gives a sample; the ones whose observation is a real chunk request (u = first executed step of that chunk) are
  marked `request`, the others `relabelled`, as the specification asks. The terminal window keeps the official
  convention (planned actions after the last executed one; flagged).
- **Split by init state**, fixed before any data existed: training 10–39, validation 40–49, test 0–9 (the init states
  of EXP009–EXP011). Whether the released critics saw the test init states cannot be checked (K46).
- **Per-step images** are stored at the critic's resolution as integers (`step_images`, x × 1020): the official resize
  of a 256 × 256 uint8 render is a mean of 2 × 2 pixels, so nothing is lost and a rollout costs 4–9 MB.
