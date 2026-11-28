# Architecture

Status: Phase 1 (2026-11-27; §1–3 written in Phase 0, §4 added in Phase 1). Line numbers refer to LeRobot **v0.7.0** (`410c095e`) under
`$QRTC_WORKSPACE/third_party/dependencies/lerobot/src/lerobot/` unless a path says otherwise. They were read
from that checkout; re-check them after any LeRobot upgrade.

## 1. Project structure and the relation to LeRobot

```text
configs/{policy,benchmark,method,experiment}/*.yaml ──► qguided_rtc.utils.config.load_experiment_config
                                                              │ (compose + ${VAR} expansion + --set overrides)
                                                              ▼
qguided_rtc.evaluation.libero_eval.main ── build_lerobot_eval_args ──► exact `lerobot-eval` CLI arguments
        │                                                              │
        │   run dir, metadata.json, config_resolved.yaml, stdout/stderr tee
        ▼                                                              ▼
qguided_rtc.evaluation.instrumentation.EvalRecorder   ──hooks──►  lerobot.scripts.lerobot_eval.eval_main
  (CUDA-synced timers, episode/task bookkeeping;                    ├─ make_env (LIBERO, hf-libero)
   wraps functions at runtime, restores them after)                 ├─ make_policy (SmolVLAPolicy.from_pretrained)
        │                                                           ├─ make_pre_post_processors (checkpoint stats)
        ▼                                                           └─ eval_policy_all → eval_policy → rollout
episodes.csv, latency.csv, summary.json   ◄── eval_info.json, videos/ (written by LeRobot)
```

- **Our code** (`src/qguided_rtc/`) only composes configs, records provenance and measures. It contains no copy of
  any LeRobot policy, environment or evaluation logic.
- **LeRobot** (editable clone, unmodified) provides SmolVLA, the LIBERO integration and the evaluation loop.
  The baseline numbers are produced by `eval_main` itself; any run can be repeated with plain `lerobot-eval`
  using the `lerobot_eval_command` stored in `config_resolved.yaml`.
- **hf-libero 0.1.5** (PyPI) provides the LIBERO suites, BDDL files, fixed initial states and robosuite envs.
- Hooks used for measurement (`instrumentation.py`): `lerobot_eval.make_policy`, `lerobot_eval.run_one`,
  `lerobot_eval.rollout`, `SmolVLAPolicy.select_action`, `SmolVLAPolicy._get_action_chunk`,
  `VLAFlowMatching.sample_actions`. Each wrapper calls the original with unchanged arguments.

Added in Phase 0.5: `evaluation/sweep.py` (multi-arm jobs on a GPU pool, resume from `tasks_completed.jsonl`),
`analysis/horizon_sweep.py` (integrity gate, paired statistics, tables, figures), `utils/egl.py` (physical
EGL ↔ CUDA mapping, co-located rendering). `EvalRecorder` options: per-episode sampling RNG, pre-specified video
episodes, per-task callback, initial-observation / first-chunk fingerprints.

Empty packages reserved for later phases (only `.gitkeep`): `policies/`, `guidance/`, `sampling/`,
`execution/`, `critics/`, `benchmarks/`.

## 2. SmolVLA inference path (what one control step does)

`lerobot_eval.rollout` (`scripts/lerobot_eval.py:173-461`) per env step:
1. `prepare_canonical_observation` → `env_preprocessor` → policy `preprocessor` (`:306-323`).
2. `policy.select_action(observation)` under `torch.inference_mode()` (`:324-328`).
3. `postprocessor` (unnormalise, to CPU) → `env_postprocessor` → `env.step` (`:330-341`).

| Item | Location | Notes |
|---|---|---|
| Policy class | `policies/smolvla/modeling_smolvla.py:144` `SmolVLAPolicy` | wrapper: queue, image/state prep, from_pretrained |
| Action queue / buffer | `modeling_smolvla.py:172-176` `reset()` creates `deque(maxlen=n_action_steps)`; `:256-285` `select_action` | new chunk only when queue empty (`_check_get_actions_condition`, `:287`); executes `chunk[:n_action_steps]` |
| Chunk generation | `modeling_smolvla.py:197-231` `_get_action_chunk` → `model.sample_actions` | unpads to 7-D (`:226`) |
| Chunk API (no queue) | `modeling_smolvla.py:240-254` `predict_action_chunk` | accepts RTC kwargs (`inference_delay`, `prev_chunk_left_over`, `execution_horizon`) |
| Image preprocessing | `modeling_smolvla.py:385-434` `prepare_images` | `resize_with_pad` to 512×512 (left/top padding, `policies/common/vla_utils.py:218`), then `[0,1]→[-1,1]` (`:413`) |
| State preprocessing | `modeling_smolvla.py:462-466` `prepare_state` | zero-pad 8 → `max_state_dim`=32 |
| Flow-matching model | `modeling_smolvla.py:519` `VLAFlowMatching` (init `:545-589`) | `state_proj`, `action_in_proj`, `action_out_proj`, `action_time_mlp_{in,out}` |
| Observation encoder | `modeling_smolvla.py:604-696` `embed_prefix` → `policies/smolvla/smolvlm_with_expert.py:202` `embed_image` (SigLIP vision + connector), `:217` `embed_language_tokens`, `state_proj` | prefix = [image tokens ×2 cams, language, state] |
| VLM backbone + action expert | `smolvlm_with_expert.py:74` `SmolVLMWithExpertModel` (`:414` `forward`, `:220` self-attn layer, `:294` cross-attn layer) | 16 VLM layers (SmolVLM2-500M truncated); expert width 0.75×; cross-attn to VLM KV, self-attn every 2nd layer |
| Action expert input | `modeling_smolvla.py:698-739` `embed_suffix` | `action_in_proj(x_t)` ⊕ sinusoidal time embedding → MLP |
| Velocity prediction | `modeling_smolvla.py:827-863` `denoise_step` | expert pass over cached prefix KV → `action_out_proj` → `v_t` (float32) |
| Denoising / sampling loop | `modeling_smolvla.py:776-825` `sample_actions` → `policies/common/flow_matching.py:256-421` `euler_integrate` | prefix KV cache computed once (`:802-808`), then `num_steps`=10 Euler steps (`:809-825` → `flow_matching.py:356-419`) |
| Noise | `modeling_smolvla.py:598` → `flow_matching.py:137` `sample_noise` | `torch.normal` on the global torch RNG, shape (B, 50, 32) float32 |
| Normalisation | `policies/smolvla/processor_smolvla.py:35-82` (pipeline), `processor/normalize_processor.py:429` `NormalizerProcessorStep`, `:503` `UnnormalizerProcessorStep`, formula `:352-365` | MEAN_STD for state and action, IDENTITY for images; stats from the checkpoint's `policy_{pre,post}processor_step_*_normalizer_processor.safetensors` |
| Action space after unnormalise | `sim/integrations/libero.py:131-133,290-292` | `Box(-1,1,(7,))`; robosuite clips arm deltas (`controllers/base_controller.py:120`), gripper uses `sign(a)` |
| Success | `sim/integrations/libero.py:402-427` `LiberoEnv.step` (`:412-413`) | `is_success = env.check_success()`; `terminated = done or is_success`; rollout stops at first termination or the suite step cap `TASK_SUITE_MAX_STEPS` (`:134-140`); reset + fixed init state + 10 no-op settle steps in `reset` (`:375-400`) |

### Flow-time convention

`FlowConvention.NOISE_AT_ONE` (`policies/common/flow_matching.py:49-70`), the openpi convention:
`x_1` is Gaussian noise and `x_0` is the clean action chunk. Training interpolates `x_t = t·ε + (1−t)·a` with
target velocity `u = ε − a` (`make_flow_matching_inputs`, `:188-253`; used in `VLAFlowMatching.forward`,
`modeling_smolvla.py:741-774`). Sampling integrates from `t = 1` down to `t = 0` with `dt = −1/10`
(`time = 1 + step·dt`), updating `x ← x + dt·v` (`flow_matching.py:413`). The one-step clean-action estimate
at time `t` is `x̂_0 = x_t − t·v_t`, which is exactly what LeRobot's RTC computes (`rtc/modeling_rtc.py:220`).
**Note:** QGF/RTC papers often write time in the opposite direction (noise at `t=0`). Map `τ_paper = 1 − t` and
flip the velocity sign when porting formulas.

### Dtypes and gradients

`SmolVLMWithExpertModel` loads the VLM with `torch_dtype="bfloat16"` (`smolvlm_with_expert.py:92-96`).
Measured on our load: 446.8 M bf16 parameters and 3.3 M fp32 parameters (the projections listed above plus the
re-created cross-attention K/V projections of the expert). `denoise_step` upcasts the expert output to float32
before `action_out_proj`; noise and `x_t` are float32. Evaluation runs under `torch.inference_mode()`
(`lerobot_eval.py:325`) and `select_action` / `predict_action_chunk` carry `@torch.no_grad()`.

### Horizons (verified for EXP002)

- Prediction horizon H = `chunk_size` (50): `sample_actions` always integrates a (B, 50, 32) noise tensor.
- Execution horizon s = `n_action_steps`: `select_action` queues `chunk[:s]` and re-plans when the queue is empty;
  the remaining 50 − s actions are discarded (`modeling_smolvla.py:256-288`). Changed with `--policy.n_action_steps`.
- `RTCConfig.execution_horizon` (default 10) is the end of RTC's guided prefix (`rtc/modeling_rtc.py:255-274`),
  i.e. the RTC paper's H − s, not s; the paper's s_min is the minimum s of its asynchronous loop.

## 3. Candidate integration points for Phase 1+ (analysis only, nothing changed)

| Need | Candidate location | Why |
|---|---|---|
| **Gradient through the velocity** (QGF: ∇_a Q(s, x̂_0(x_t)); RTC: VJP of x̂_0 w.r.t. x_t) | inside the `euler_integrate` guidance hook (`flow_matching.py:394-408`) | LeRobot's RTC already does `torch.enable_grad()` + `torch.autograd.grad` here (`rtc/modeling_rtc.py:216-223`), wrapping `denoise_step`. `inference_mode` (`lerobot_eval.py:325`) must be replaced by `no_grad` + local `enable_grad`, since tensors created under inference mode cannot enter autograd. Gradients only need to flow through the expert (`denoise_step`); the cached prefix KV can stay detached. |
| **RTC (E1)** | `RTCProcessor.denoise_step` (`rtc/modeling_rtc.py:122-253`), enabled by `SmolVLAConfig.rtc_config` (`rtc/configuration_rtc.py:58`; defaults: `mode="guided"`, `execution_horizon=10`, `max_guidance_weight=10`, LINEAR prefix schedule); driven by `predict_action_chunk(..., inference_delay, prev_chunk_left_over, execution_horizon)` | Official implementation exists. It is used by `lerobot-rollout --inference.type=rtc` (real robots, threaded `ActionQueue`, `rtc/action_queue.py:53`). **`lerobot-eval` has no simulated inference delay** and `select_action` asserts RTC is off (`modeling_smolvla.py:270`), so LIBERO RTC evaluation needs a new execution loop in `src/qguided_rtc/execution/` that freezes the first `d` actions of each new chunk (simulated delay) and calls `predict_action_chunk` with the RTC kwargs. |
| **QGF / AGF guidance (E2, E4)** | a velocity transform `v_t ← v_t + λ(t)·g(x_t, t)` at the same hook as RTC, i.e. a guidance object passed in place of / composed with `rtc_processor` in `euler_integrate` | Keeps one Euler loop for all methods; composition order with RTC (E3, E5) becomes explicit. AGF's learned guidance network would be called here as well. |
| **Critic input** | normalised action chunk `x̂_0` (B, 50, 32 → first 7 dims) plus the prefix observation embedding (from `embed_prefix`, `modeling_smolvla.py:604`) or raw obs | Decide in Phase 1 whether the critic acts in normalised or env action space; unnormalisation stats live in the postprocessor. |
| **Execution horizon / delay sweep** | `n_action_steps` override (`configs/method/*.yaml: policy_overrides`) and the new execution loop | Baseline executes all 50 actions; RTC needs `n_action_steps < chunk_size`. |
| **Latency measurement** | existing hooks in `src/qguided_rtc/evaluation/instrumentation.py` | Same timers apply to guided sampling; guidance adds backward passes inside `sample_actions`. |

Phase 0 / 0.5 observations that matter for RTC: one 10-step chunk takes about 0.47 s on the V100 (p95 ≈ 0.52 s),
i.e. d ≈ 10 steps at LIBERO's 20 Hz control; and the synchronous base policy is ~20 pts better at s = 10 than at
s = 50 (EXP002), so RTC should be compared against s = 25 / 10 synchronous baselines, not only s = 50.

## 4. Phase 1 implementation (EXP003) and where QGF / AGF plug in

| Component | Code | Role |
|---|---|---|
| Chunk scheduler | `execution/chunk_scheduler.py: ChunkScheduler` | replaces `SmolVLAPolicy.select_action` inside the unchanged LeRobot rollout (patched by `evaluation/instrumentation.py`); modes sync / delayed_sync / naive_async / rtc, fixed or measured delay, per-step records and real-time metrics |
| Guided sampling | `guidance/rtc.py: GuidedRTCProcessor`, `install_rtc` | subclass of LeRobot's `RTCProcessor`, installed as `policy.model.rtc_processor`; called by `euler_integrate` at every flow step |
| Latency | `evaluation/latency_benchmark.py` | same-input timing of base / RTC variants |
| Analysis | `analysis/rtc_evaluation.py`, `analysis/metrics.py: realtime_metrics` | gates, tables, figures |

QGF is implemented (Phase 2, EXP004): `guidance/qgf.py: QGFGuidance` is the `extra_guidance` hook, the processor
applies it with and without an RTC prefix, `critics/` holds the critic, and the scheduler logs critic scores and
guidance statistics per chunk. Integration points that remain (AGF, RTC + QGF):
- **Velocity guidance term:** `GuidedRTCProcessor.extra_guidance(x_t=…, v_t=…, time=…)` is added to the RTC-corrected
  velocity in `denoise_step`, inside the same Euler step, after RTC. A critic gradient ∇ₐQ(s, x̂₁(x_t)) needs the same
  `enable_grad` + `autograd.grad` pattern as the full-VJP branch (backward through the action expert, KV cache
  detached). Done for QGF. Open for RTC + QGF: the identity-RTC branch with a prefix raises NotImplementedError when
  extra guidance is set (LeRobot's processor does not expose the base velocity); the full-VJP branch already passes it.
- **Observation for the critic:** the scheduler calls `predict_action_chunk(batch, …)` with the preprocessed batch;
  pass critic inputs from there (same point where RTC receives the prefix).
- **Counting cost:** the processor's `denoiser_calls` / `vjp_calls` counters are logged per episode
  (`denoiser_calls_rtc`, `vjp_calls`); a critic would add its own counter the same way.
- **Execution:** E3 / E5 (RTC + guidance) reuse `mode: rtc`; E2 / E4 (guidance without RTC) can use `sync` or
  `naive_async` with the processor installed. Fixed vs measured delay as in protocol §8.

