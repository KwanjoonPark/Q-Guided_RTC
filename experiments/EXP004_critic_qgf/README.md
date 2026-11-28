# EXP004 — Chunk critic training and QGF validation (Phase 2)

**Status: running (2026-11-28).** Results are filled in from run directories only; anything not yet run is TBD.

## Objective

Train a reliable task-specific chunk-level critic for the frozen SmolVLA (`lerobot/smolvla_libero` @ `a24f1f38`)
following AGF's (QPILOTS') recipe, and test whether QGF improves synchronous s = 25 execution on its own. A small
diagnostic checks how the synchronous critic transfers to naive asynchronous execution. No AGF network, no adaptive
sampling, no delay-aware critic, no RTC+QGF (next phase).

## Design (protocol §9, decisions D23–D26, reading notes `references/notes/critic_training_qgf_agf.md`)

| Item | Value |
|---|---|
| Tasks | task 0 of libero_spatial / object / goal / libero_10 |
| Policy / execution | frozen SmolVLA, H = 50, s = 25 synchronous, 10 flow steps, 20 Hz |
| Init-state split | 0–9 test (EXP002/EXP003 episodes, seed 42), 10–41 train, 42–49 validation |
| Critic data | 100 synchronous rollouts per task (seed 1000, init states 10–49 cycled), every chunk's policy input recorded |
| Critic | 10 × (4-layer CNN on 2 views at 64² + state + 25×7 chunk → MLP 128³), Q̄ = mean − 0.5 std, SARSA TD, 10k updates |
| QGF | identity Jacobian at the Tweedie estimate, norm-matched gradient, constant w; w from validation only |

| Run | Config | Arms | Episodes |
|---|---|---|---|
| Collection pilot | `exp004_collect_pilot.yaml` | sync s = 25 | 4 × 5 |
| Collection | `exp004_collect.yaml` | sync s = 25 | 4 × 100 |
| Critic training | `configs/training/critic_exp004.yaml` | Q(s, a) and V(s) control per task | – |
| Weight sweep (validation) | `exp004_val_qgf.yaml` | base, QGF w ∈ {0.25, 0.5, 1, 2, 4} | 6 × 4 × 16 |
| Candidate test (validation) | `exp004_val_candidates.yaml` | 8 first-chunk candidates | 8 × 4 × 8 |
| A (test) | `exp004_a_sync_qgf.yaml` | base, QGF w*, QGF w = 0 | 3 × 4 × 10 |
| B (test, diagnostic) | `exp004_b_async_qgf.yaml` | naive async d = 10, + QGF w* | 2 × 4 × 10 |

## Results

TBD.

## Outputs

- Rollout runs (incl. recorded observations): `$QRTC_OUTPUT_ROOT/EXP004/libero/<arm>/seed_<s>/run_<id>/`.
- Critics: `$QRTC_CHECKPOINT_ROOT/EXP004/critics/run_<id>/<suite>_<task>/{critic.pt, metrics.json, curves.csv}`.
- Demo videos (every episode): `$QRTC_OUTPUT_ROOT/EXP004/demo_videos/<run label>/<arm>/<suite>/` + `index.csv`.
