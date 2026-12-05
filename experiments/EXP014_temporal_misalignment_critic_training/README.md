# EXP014 — Temporal misalignment-aware critic training

**Status: running (2026-12-06). Phase A.** The audit of the official training code is done (section 2); the data
collection for the pilot (1,200 fixed-delay rollouts on four tasks) was started on 2026-12-06. Dataset verification,
pilot training, critic evaluation and the small QGF rollouts follow. Results: TBD. This file holds the audit and the
plan; the final report (14 items) replaces it.

**Experiment ID.** The specification of 2026-12-06 names this experiment EXP013. That ID is taken: EXP013 is the
ideal-sync horizon sweep of the official checkpoint, registered and running on the A6000 server. This experiment is
registered as **EXP014** (`temporal_misalignment_critic_training`); nothing else of the specification is changed
(D67).

## 1. Objective

Under asynchronous execution a chunk requested with observation o_t starts being executed d control steps later.
The official critic was trained as Q(o_t, A[t:t+10]); used on the executed actions of an asynchronous chunk it is
asked for Q(o_t, A[t+d:t+d+10]) with an observation that is d steps old (EXP010: after the first chunk none of the
actions the official guidance window covers is executed; moving the window to [d_est, d_est + 10) raises the
executed share to 79–89 % without raising success).

EXP014 trains a critic for that situation directly,

    Q_delay(o_t, A[t+d:t+d+10], d)  ≈  expected return from step t + d,

starting from the official critic. It is the **training-based baseline** of the project. The method the project
proposes keeps the existing critic and predicts the future observation or feature; EXP014 is not that method.

Scope of this pilot: task 0 of LIBERO-Spatial, -Object, -Goal and -Long; base policy
`HuggingFaceVLA/smolvla_libero` @ `6721902` (frozen), prediction horizon 50, execution horizon 25, critic horizon 10,
20 Hz, RTC β = 5, preprocessing and normalisation as EXP009–EXP011. No further RTC ablation. Training on all 40
tasks is decided after the pilot, with its cost (final report, item 14). No AGF network is trained before the
critic's action evaluation is verified. No improvement is presupposed.

## 2. Audit of the official training code

Source: `third_party/reference_impl/agf` @ `09ed9a9` (read-only, unmodified). **No separately delivered training
code is in the workspace**; the official repository itself contains the training entry points
(`collect_rollouts.py`, `train_q.py`, `train_agf.py`, `evaluate_q.py`). If the code received from the professor is
another copy, it has to be put into the workspace and compared with this commit.

| Item | What the official code does | Where |
|---|---|---|
| Rollout collection | per task 100 episodes (option default), at most 300 env steps, base policy only (no exploration noise), Euler sampling, the chunk's first 10 actions executed, then a new chunk (`n_action_steps` 10); `env.reset()` without a seed, so the episodes cycle through LIBERO's 50 init states (K37, K46); an episode ends at the success step | `collect_rollouts.py: run_episode_collect_smolvla`, `options.py: collect_smolvla_libero` |
| Record | one per chunk request: `batch` (the preprocessed policy input), `a0_raw` (chunk in the policy's normalised action space), `a0_env` = postprocessor(`a0_raw`) (env units), `step`, `chunk_id`, `executed_steps` = steps to the next request, `success`, `success_step`, `episode_steps`, `terminal_reason`, `target` = γ^(success_step − step) or 0 | same |
| Dataset | sample i = record i, next = the following record of the same episode; `done` = `next.done` or `next.truncated` or no following record; on `done` the next observation and action are the sample's own and `valid` = 0 | `tasks/datasets.py: LiberoCriticDataTaskDataset` |
| Observation preprocessing | the two camera images of the batch (`observation.images.image`, `.image2`), float, /255 if above 2, bilinear resize to 64 × 64 without antialiasing; no proprioceptive state, no language | same, `_image` |
| Action representation | `record["a0_env"][:10]`: the first 10 actions of the chunk in **env units** (default `action_key`), 7 dimensions, flattened | same, `_action` |
| Reward | sparse: 1 if `success_step` lies in [`step`, `step + executed_steps`), else 0 | same, `__getitem__` |
| Discount | γ = 0.99 per env step: the bootstrap term is multiplied by γ^`executed_steps` | `critics/libero.py: QPILOTSLiberoCritic.loss` |
| Terminal / timeout | the last record of an episode is terminal whether the episode ended by success or by the step limit: target = reward (1 or 0), no bootstrap. Its action is still the first 10 planned actions of that chunk, also when fewer were executed | dataset `done`, loss `valid` |
| Critic architecture | ensemble of 10 independent networks; each: CNN on the two images stacked to 6 channels (3 × 3, stride 2, 32-64-128-256 channels, SiLU, average pool, linear to 256, LayerNorm, SiLU), then an MLP on [256 image features, 70 action values] with three hidden layers of 128 (LayerNorm, SiLU) to one value | `critics/libero.py: ImageEncoder, SingleQ, QEnsemble` |
| Training objective (SARSA) | every member regresses, with a mean squared error, the same target r + γ^`executed_steps` · `valid` · Q⁻(o′, a′), where (o′, a′) is the next record and Q⁻ the pessimistic value of the target network | `QPILOTSLiberoCritic.loss` |
| Ensemble aggregation | pessimistic value = ensemble mean − 0.5 × population standard deviation (ρ = 0.5); used in the target and at guidance time (target network) | `QEnsemble.pessimistic`, `reward` |
| Target network | Polyak average with τ = 0.005 after every optimiser step | `update_target` |
| Optimisation | Adam, learning rate 3e-4 with 500 warm-up steps and a cosine decay to 0.1 × at 300k steps, gradient clipping at norm 1.0, batch 256; the released critics are the checkpoints of step 10,000 | `critics/libero.py: Config, set_lr`, `train_q.py` |
| Checkpoint format | `{"step", "cfg", "q", "q_target", "optimizer"}`; the released files carry no optimiser state (they load for evaluation, training cannot be resumed from them); one critic per task | `train_q.py`, `checkpoints/agf_official/metadata/README.md` |
| Offline evaluation | per-task oracle from the recorded transitions (the SARSA recursion on the realised episode) against the critic's value: correlation, values at terminal successes and failures | `evaluate_q.py` |
| AGF training and the critic | the VLA and the critic are frozen; the guidance network regresses targets obtained by propagating ∂Q/∂a at the clean sample back through the flow (adjoint); the critic enters through a scoring function that is a parameter (`score_action_fn`); the data are the same critic records with `a0_raw`. The network has no delay input and acts on the first 10 actions of the chunk | `train_agf.py`, `training/smolvla.py`, `guidance/targets_smolvla.py` |

**Finding: the action units of training and of guidance differ in the released code.** The critic is trained on
`a0_env` (env units). At guidance time (`guidance/sampling_smolvla.py: qgf_velocity`) and in the AGF targets
(`guidance/targets_smolvla.py`) it is evaluated on the flow sample itself, which is in the policy's normalised
action space; no postprocessor is applied. The checkpoint normalises actions by mean and standard deviation with
std = (0.336, 0.378, 0.445, 0.039, 0.063, 0.078, 0.999), so the two differ by a factor of 2.2 to 26 per dimension
(the rotation dimensions most). Which unit the *released* critic checkpoints were trained with cannot be read from
the code (the default is env units; another `action_key` could have been passed). A first look at recorded chunks of
EXP011's verification runs (136 episodes, not the critic's training distribution) does not decide it: the two inputs
give values that correlate 0.19–0.84 per task and separate successful from failed episodes about equally (AUROC
0.62–0.71 normalised, 0.66–0.73 env units). It is decided in Phase A on the new synchronous rollouts (item 4 of the
plan), and it fixes the unit the new critic is trained and queried in. Our QGF adapter (EXP009–EXP011) reproduces the
official guidance rule, i.e. normalised actions.

## 3. What has to change for a delay-conditioned critic

| Part | Official | EXP014 |
|---|---|---|
| Rollouts | synchronous, s = 10, init states not controlled | RTC-Identity (β 5, s = 25) at a fixed delay d ∈ {0, 5, 10, 15, 20, 25}; init states by split |
| Observation of a sample | the request observation, executed at once | o at step u − d for an action window that starts at step u |
| Action of a sample | the chunk's first 10 planned actions | the 10 actions actually executed from step u (the window of chunk indices [d, d + 10) for a request) |
| Reward, discount, bootstrap | counted from the request step | counted from the window start u; the next sample is the window that starts at u + 10 with the observation of u + 10 − d |
| Network input | images, actions | images, actions, delay d |
| Initialisation | random | the official critic of the task; the new delay pathway starts at zero, so the network equals the official critic for every d before training |
| Images kept | of every chunk request (inside the saved batch) | of every env step, at the critic's resolution |

Nothing of the official repository is edited. The official modules (`SingleQ`, the loss formula, the learning-rate
rule) are imported or mirrored in `src/qguided_rtc/critics/`; where a formula is mirrored a unit test compares it
with the official one.

## 4. Plan

1. **Collection** (`configs/experiment/exp014_collect.yaml`, started 2026-12-06): 6 delays × 4 tasks × 50 episodes =
   1,200 rollouts. Episode k starts from init state `[10..49, 0..9][k]`: training 10–39 (30 episodes per delay and
   task), validation 40–49 (10), test 0–9 (10; the init states of EXP009–EXP011). Seed 1000. Recorded per env step:
   the critic's two input images (official 64 × 64 resize, stored as lossless integers), the executed action in
   normalised and env units, the chunk it came from; per request: the policy's input images, the chunk, the request
   and release steps.
2. **Dataset** with exact time indices: observation at request and at execution, committed actions, candidate
   actions, delay, reward, terminal and timeout flags, task, episode, return-to-go; samples of a real request marked
   apart from windows relabelled inside the same trajectory. Windows never cross an episode boundary; the terminal
   window follows the official convention (planned actions beyond the last executed one, flagged). Statistics per
   task, delay and split: episodes, successes and failures, valid transitions.
3. **Temporal alignment verification** against Monte Carlo returns before any training.
4. **Action units** of the released critics: TD error and return prediction with env-unit and with normalised
   actions on the d = 0 rollouts.
5. **Pilot training** on the four tasks (official hyper-parameters; deviations listed): the delay-conditioned critic,
   and an aligned critic Q(o_u, A[u:u+10]) fine-tuned on the same data as the control for "more training".
6. **Critic evaluation**: official critic with the aligned observation, official critic with the stale observation,
   trained delay-conditioned critic; the metrics of the specification, per delay; same-state candidate ranking by
   branching rollouts.
7. **Small QGF rollouts** on the four tasks at a fixed delay: RTC, RTC + official QGF (shifted window), RTC + trained
   delay-conditioned QGF; critic and gradient latency.
8. Final report, with the cost of training on 40 tasks.

Known before the data are in: on the test init states task 0 of LIBERO-Long succeeds in 2 of 10 synchronous episodes
and in 0 of 10 under every asynchronous condition of EXP010 / EXP011, so its large-delay data will hold few or no
successful trajectories. Goal, Object and Spatial task 0 succeed in 2–7 of 10 asynchronous episodes.

## 5. Reproduction (so far)

```bash
source scripts/setup/env.sh
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp014_collect.yaml   # 24 jobs x 50 episodes, 1 job / GPU
```

Runs: `$QRTC_OUTPUT_ROOT/EXP014/libero/rtc_d<delay>/seed_1000/`.
