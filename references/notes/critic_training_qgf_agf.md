# Critic training in QGF and AGF — reading notes for Phase 2

Written 2026-11-28, before the Phase 2 (critic / QGF / AGF) prompt. Purpose: settle how both papers train and use
their critic, so that Phase 2 reuses a recipe that is in the papers and marks clearly what we design ourselves.

Labels used below: **stated** = written in the paper or the official code (section / equation / table given);
**inferred** = our reading, not written there; **not stated** = the paper does not say.

## Sources and coverage

| Paper | Version read | Local copy | Code |
|---|---|---|---|
| AGF — Kim et al., *Adjoint Guidance Flow: Amortized Critic Guidance for VLA Policies*, arXiv 2609.34944 | preprint, 25 pp. (md5 `e86b2e30…`, identical to `../paper/ADJOINT GUIDANCE FLOW AMORTIZED CRITIC GUIDANCE FOR VLA POLICIES.pdf`) | `papers/core/kim2026_agf.pdf` | not released ("upon publication") |
| QGF — Zhou et al., *Test-Time Gradient Guidance of Flow Policies in Reinforcement Learning*, arXiv 2606.11087 | **v2** (27 Oct 2026, 32 pp.). `../paper/` holds **v1** (9 Jun 2026, 28 pp.); critic setup and hyperparameters (Table 1) are identical, v2 adds e.g. a critic sensitivity analysis | `papers/core/zhou2026_qgf.pdf` | `../qgf/` (zhouzypaul/qgf @ 60ca92e7): `agents/qgf.py`, `utils/datasets.py` |

Read: AGF in full except the proofs (App. A) and the qualitative rollouts (C.7). QGF §3, §5, §6.1–6.2, §6.5,
App. F, G, I, J (Table 1) and the critic / dataset code. The critic architecture AGF adopts comes from QPILOTS
(Ruan et al., 2026), read in Phase 2 (section below).

## Summary

| Question | QGF | AGF |
|---|---|---|
| 1. Critic input | low-dimensional **state** (OGBench) + flattened action chunk; MLP [1024]×4 | **image** (4-layer CNN encoder, trained with the critic) + **robot state** + action chunk; no VLM features |
| 2. Single action or chunk | **chunk**, Q(s_t, a_{t:t+h}), h = 5 | **chunk**, but only the **executed prefix** (SmolVLA / LIBERO: 10 of 50) |
| 3. Training data | fixed **offline dataset** (OGBench 100M / 1B transitions, mixed quality); not rollouts of the BC policy | **rollouts of the frozen pretrained VLA**, per task |
| 4. Reward | dataset reward per step; sparse variant: −1 per step until solved, 0 after | sparse, **terminal only** (r_k = 0 for k < H, r_H = r(s_H)); value not stated |
| 5. Same critic for QGF and AGF | QGF is critic-agnostic (stated) | one task-specific critic is shared by QGF, QDPS, Q-BoN and AGF (stated) |
| 6. Valid when RTC has already executed part of the chunk | not addressed | not addressed; the real robot uses naive async execution (queue replacement), with executed actions padded |

## 1. Critic input: image, state or VLM feature?

**AGF.**
- *Stated* (Fig. 2a, App. B.2.1): the critic predicts Q^π(s, a₀) from the observation, the robot state and the clean action chunk.
- *Stated:* the architecture is QPILOTS': an ensemble of 10 Q-functions, each a four-layer CNN encoder followed by an MLP, aggregated pessimistically as Q̄ = mean(Q_j) − 0.5·std(Q_j).
- *Stated:* the critic is trained per task.
- *Not stated:* which cameras and what resolution the critic sees; whether the CNN is pretrained; whether language is an input. Language is probably not needed, since the critic is per task (*inferred*).
- *Stated* (§3.2): the AGF guidance network g_φ(s, a_t, t) reuses the **frozen** visual encoder of one ensemble member. It predicts the costate with a FiLM-modulated MLP conditioned on the visual feature, the flow timestep and the robot state.
- No VLM / VLA features are used by the critic or by g_φ.

**QGF.**
- *Stated* (App. F, Table 1): state-based OGBench tasks; critic and value networks are MLPs [1024, 1024, 1024, 1024]. In `agents/qgf.py` the critic receives `(observations, flattened action chunk)`.
- The paper reports no image experiment. The code has an IMPALA encoder for visual envs, but online fine-tuning is unsupported there.

**For us.** A critic on SmolVLA's VLM prefix features appears in neither paper; it would be our own design. It is cheap, because the prefix is computed anyway, but nothing guarantees those features are value-relevant. Reproduce AGF's CNN + state critic first and treat VLM features as an ablation.

## 2. Does Q evaluate a single action or an action chunk?

Both use chunks.

**QGF.**
- *Stated* (App. F, Eq. 11–12): Q(s_t, a_{t:t+h}) with h = 5, the policy's chunk.
- The IQL target is the chunk-length n-step return Σ_{t'=t}^{t+h−1} γ^{t'−t} r_{t'} + γ^h V(s_{t+h}).
- For goal-conditioned tasks they follow DQC: a long-horizon critic Q_c (h_c) is distilled into a short-horizon critic Q_a (h_a) with an upper expectile, and only Q_a is used for guidance.

**AGF.**
- *Stated* (App. B.2.1): "the critic's action input is this executed prefix rather than the full predicted chunk".
- *Stated* (Table 4): the critic and the guidance network share the same horizon:

  | Setting | Chunk length | Executed steps | Critic horizon |
  |---|---:|---:|---:|
  | SmolVLA + LIBERO | 50 | 10 | 10 |
  | π0.5 + RoboCasa | 50 | 50 | 50 |
  | MolmoAct2 + LIBERO-Pro | 10 | 10 | 10 |
  | MolmoAct2 + real robot | 30 | ~15 (async) | 29 |

- *Stated* (§2.2, Eq. 3): TD steps go between consecutive decisions of one rollout: (s^(k), a^(k)) → (s^(k+1), a^(k+1)).

*Inferred:* when the critic sees only the first 10 of 50 actions, the identity-Jacobian QGF gradient does not touch the other 40 actions of the Tweedie estimate directly. AGF's adjoint is propagated through the flow Jacobian, so it reaches the whole chunk.

## 3. Training data: demonstrations or policy rollouts?

**AGF.**
- *Stated* (§2.2, Eq. 3): rollouts of the frozen pretrained VLA. The critic is a SARSA-style on-policy evaluation of that policy: y_k = r_k + γ Q_ω̄(s^(k+1), a^(k+1)), with a^(k+1) taken from the same rollout.
- *Stated* (App. B.2.1): γ = 0.99, EMA target (decay 0.995), 10K iterations, Adam 3e-4.
- *Stated* (§4, App. B.2.2): the guidance network is trained on the same rollout dataset, with no extra data collection. The whole pipeline after data collection is offline.
- *Stated:* demonstrations are used only to fine-tune the VLA itself. The real robot used about 100 teleoperated demos per task (Table 5); critics there are trained "on rollouts of the fine-tuned policy".
- *Not stated:* how many rollouts per task the critic was trained on.
- *Stated* (§4.1, Fig. 3): critic quality was checked on 40 tasks / 1,200 episodes of policy rollouts, and values rise over time for successful rollouts. This is an evaluation of the critic, not its training set.

**QGF.**
- *Stated* (§3, §6.1, App. F): a fixed offline dataset collected by a behaviour policy (OGBench 100M transitions; 1B for puzzle-4x6 and cube-octuple).
- *Stated:* the critic is IQL (in-sample, expectile τ = 0.9, γ = 0.999, ensemble of 2 aggregated by min). The reference policy is BC flow matching on the same data.
- *Stated* (§6.5, App. G): a TD critic with policy-sampled actions (QAM; ensemble of 10, mean) works better than IQL.

**For us.** AGF's recipe applies to SmolVLA / LIBERO: collect rollouts of the frozen policy and train an on-policy SARSA critic. Such a critic values the **base** policy's behaviour, not the optimal policy's.

## 4. Reward for successful and failed episodes

**AGF.**
- *Stated* (§2.2): "the reward is sparse and assigned only at the terminal state", i.e. r_k = 0 for k < H and r_H = r(s^(H)).
- *Not stated:* the numeric value. Fig. 3's critic values lie in [0, 1] and rise towards 1 for successes, which suggests success = 1, failure = 0 (*inferred*).
- *Not stated:* how timeouts are treated (terminal vs truncation).
- Real robot, *stated* (App. B.3): incomplete chunks are padded rather than discarded, because discarding them "would remove nearly all records, including the terminal ones where success and failure signals concentrate".

**QGF.**
- *Stated:* per-step rewards stored in the offline dataset (App. I assumes rewards are available there).
- Sparse variant (puzzle-4x5 / 4x6), *stated* in `utils/datasets.py: sparsify_dataset`: −1 where the dense reward is non-zero (not yet solved), else 0.
- There is no episode-level success / failure label.

**For us, to decide explicitly.**
- Reward values.
- Whether a LIBERO timeout is a terminal failure (target 0, no bootstrap) or a truncation (bootstrap).
- Note that EXP003's extra failures under delay were mostly timeouts (40 % vs 24–29 %).

## 5. Can QGF and AGF use the same critic?

**Yes.**
- *Stated* (§4, App. B.2.3): "All inference-time guidance methods freeze the pretrained VLA and share the same task-specific critic." The QGF baseline uses g = ∇_{â₀|t} Q̄(s, â₀|t) with â₀|t = a_t − t·v_θ and the Jacobian replaced by I (Algorithm 2).
- *Stated* (§5): QGF's algorithm "is agnostic to the training of the reference policy and the critic".
- Sharing one critic is also what makes E2–E5 a fair comparison.

**Conditions.**
- The critic's action space (normalised or not) and its horizon must match what the VLA emits and executes.
- Flow-time conventions differ:
  - QGF: noise at t = 0, â₁ = a_t + (1 − t)·v.
  - AGF and LeRobot: noise at t = 1, â₀ = a_t − t·v.
  - `qguided_rtc.guidance.rtc.GuidedRTCProcessor` already uses the LeRobot convention.
- AGF additionally trains a task-specific guidance network on top of the critic. *Stated* (§4): 5k rollout updates, ~40 min per 1k on an RTX 4090. That is ≈ 3.3 h per task, ≈ 130 GPU-h for 40 tasks (*inferred*), and more on a V100.

## 6. Is the critic still valid when RTC has already executed part of the chunk?

Neither paper addresses this.
- AGF's real robot (App. B.3) requests a new chunk every 0.5 s and replaces the remaining action queue once it arrives; that is naive asynchronous execution without RTC.
- There the critic sees the actually executed per-chunk sequence (15–20 steps), padded to 29 by repeating the last predicted action.

Everything below is **inferred**, using the chunk-scheduler semantics of EXP003 (request at index s of the current chunk at step t; the new chunk is released at t + d and executed from its index d; protocol §8).

- **Mismatch.** The critic is trained as Q(s_t, executed prefix starting at index 0). Under RTC, the chunk sampled from s_t starts executing at index d, and the d actions executed during inference are the previous chunk's, already committed.
- **Delay-aware critic input.**
  - Define the action input as what is actually executed from the observation time: the committed A_old[s : s+d] followed by A_new[d : …]. Horizon s or s + d is a design choice.
  - Substitute the real committed actions for the Tweedie estimate's first d entries: RTC's frozen region is not exact (EXP003 C frozen-prefix error 0.65 full VJP, 0.15 LeRobot, normalised units).
  - Mask the critic gradient on those d indices, since they cannot change.
- **Training data from the same execution mode.** A critic trained on synchronous rollouts has never seen states that are d steps stale relative to execution. Train it on asynchronous / RTC rollouts, with transitions at request steps.
- **AGF under RTC.** AGF's adjoint targets are propagated through the base flow's Jacobian. With RTC, the sampling dynamics include RTC's correction term, so g_φ should be trained on controlled trajectories that include that term; otherwise it is queried off its training distribution.
- **Composition.** Add the QGF / AGF term after RTC's correction in the same Euler step. That is the `GuidedRTCProcessor.extra_guidance` hook; the no-prefix branch must also apply it for guidance without RTC (`docs/architecture.md` §4). Keep the critic gradient off the RTC prefix.
- **Link to EXP003.** The success loss under delay looked driven by acting on stale plans rather than by chunk-switch jerks. A delay-aware critic trained on asynchronous data is the kind of signal that could target that, which is a Phase 2 hypothesis, not a result.

## Other details that matter for implementation

- **Guidance scale** (App. C.5, *stated*):
  - Each method's guidance term is normalised by the magnitude of the pretrained VLA's flow velocity.
  - Weights are swept in [0.25, 4.0], with one weight per suite (Table 10).
  - AGF trains with β_t = 1 and deploys u_t = −w·g_φ.
  - The real robot reused the simulation weights: QGF w = 1, AGF w = 4.
- **AGF training loop** (Algorithm 1, *stated*):
  - Sample s from the rollout data.
  - Integrate the controlled flow da_t = [v_θ − β_t g_φ] dt.
  - Seed λ₀ = ∇_{a₀} Q_ω(s, a₀).
  - Propagate λ_t = (I + Δt·Ĵ_t)ᵀ λ_{t+Δt} with Ĵ_t the Jacobian averaged over M = 4 Gaussian particles (σ = 0.02), one VJP through v_θ per step.
  - Regress g_φ(s, a_t, t) onto sg[λ_t].
  - The realized control is held fixed in the recursion (Pontryagin); trajectories are regenerated as g_φ changes.
- **Paired evaluation** (App. C.4, *stated*):
  - The episode seed fixes both the initial action noise and the environment initialisation.
  - All methods of a task run on the same GPU.
  - They report exact McNemar tests and paired bootstrap CIs. Same design as ours (per-episode RNG, D12).
- **Effect sizes on LIBERO / SmolVLA** (Table 2, Table 9):

  | Suite | Base | AGF (M = 4, one weight per suite) |
  |---|---:|---:|
  | Goal | 76.6 | 81.0 |
  | Object | 89.6 | 93.4 |
  | Spatial | 71.6 | 74.6 |
  | LIBERO-10 | 33.6 | 36.8 |

  - Pooled AGF vs base: +3.6 pts (p = 3.4e-4).
  - QGF vs AGF: statistically indistinguishable on every suite (pooled +0.7 pts, p = 0.54).
  - AGF's advantage is inference cost: 3.6× faster per guidance step than vectorised QGF, 7.0× fewer parameters, no critic ensemble at deployment (Fig. 4b).
- **Checkpoint difference.** AGF uses `HuggingFaceVLA/smolvla_libero` with 10 executed steps (base LIBERO-10 33.6 %, 50 episodes per task). We use `lerobot/smolvla_libero` @ `a24f1f38`, where EXP002 `base_s10` gives Long 71.0 %. AGF's numbers are not directly comparable with ours.

## Phase 2 verification (2026-11-28): QPILOTS and the open items

QPILOTS (Ruan et al., *Efficient Test-Time Q-Steering for Flow Policies*, arXiv 2606.14801 v1, 24 pp.,
`papers/related_work/ruan2026_qpilots.pdf`) is the source of AGF's critic and has its own frozen-VLA LIBERO
experiment (π0.5-LIBERO on 6 LIBERO-90 tasks, online RL).

**Critic architecture and ensemble.**
- *Stated* (App. C.1): "the critic Q(s, a) uses double-view (64, 64) images from the global camera and the wrist camera as the pixel inputs. Its network consists of a 4-layer CNN encoder and MLPs with hidden dimensions (128, 128, 128). We use the same 10-network Q-value ensemble as the critic in OGBench experiments."
- In OGBench the value networks have LayerNorm enabled.
- Q̄ = mean_j Q_j − ρ std_j Q_j with ρ = 0.5 for LIBERO (Eq. 12, App. C.4).
- Robot state is not mentioned for QPILOTS; AGF adds it (Fig. 2a).

**SARSA critic training.**
- *Stated* (§5.2, App. D.2): SARSA targets with the buffer's stored a′, chosen because sampling a′ from a 3B VLA inside every update is prohibitive. SARSA beat MC returns, IQL and FQL in their LIBERO ablation.
- *Stated* (Alg. 2, l. 17–18): TD target y = r + γ (mean_j Q′_j(s′, a′) − ρ std_j Q′_j(s′, a′)) from the target ensemble; L = mean_j (Q_j − sg y)².
- *Stated* (App. C.2): LIBERO critic optimiser is Adam 3e-4 with a 500-step warm-up and cosine decay over 3e5 steps to 0.1×, global gradient-norm clip 1.0, Polyak τ = 0.005. OGBench uses batch 256.

**Target network.**
- Polyak τ = 0.005 (QPILOTS), identical to AGF's EMA decay 0.995.
- QPILOTS-U computes the steering gradient with the **target** critic (App. C.3), as does the QGF code (`agents/qgf.py: sample_actions`).

**Discount.**
- *Stated:* γ = 0.99 (QPILOTS LIBERO, H = 10 chunks; AGF).
- The time unit is not written in either paper. *Inferred:* per env step, following Q-chunking (QGF App. F: Σγ^{t'−t} r + γ^h V) and AGF Fig. 3, where values rise over the episode instead of sitting near 1.

**Rewards.**
- QPILOTS LIBERO "follow[s] DSRL's simulation setup", and its MC returns "are dominated by large negative rewards" (D.2), i.e. negative per-step rewards.
- AGF instead uses a terminal-only reward. Neither states timeout handling.

**Guidance normalisation and schedule.**
- *Stated* (QPILOTS Eq. 17, Alg. 1): v_steered = v + α·g with g = ‖v‖ / (‖∇V̂‖ + ε) · ∇V̂, i.e. the gradient is rescaled to the base-drift magnitude. Steering is skipped at the noise end (t = 0 in their convention), α is constant, and α is tuned over {0.1, 0.2, 0.3} on LIBERO.
- AGF App. C.5 normalises "by the magnitude of the flow velocity predicted by the pretrained VLA", with a constant weight swept over [0.25, 4.0] and applied at every step (Alg. 2).
- QGF (paper and code) uses the raw gradient with a constant weight (`v + guidance_weight · qgrad`) and clips â to [−1, 1].

**Critic sharing.**
- AGF shares one task-specific critic across all guidance baselines.
- QPILOTS shares one SARSA critic across BoN, EXPO, CGQL and both QPILOTS variants "for fairness".

**Observation / action normalisation.** Not stated in AGF or QPILOTS. QPILOTS clips final actions to [−1, 1] (Alg. 1).

## Not stated / open

- AGF: rollout count per task for critic training; numeric reward values and timeout handling; critic camera views / resolution; whether the critic CNN is pretrained.
- Neither paper: critics under RTC or under a simulated inference delay; critics on VLA / VLM features; critics shared across tasks (AGF lists this as future work, App. D).
