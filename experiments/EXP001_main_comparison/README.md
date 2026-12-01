# EXP001 — Main comparison (E0–E5)

**Status: planned** (nothing implemented or run; no results exist).

## Objective

Compare, on LIBERO and LIBERO-Plus (LIBERO+), with SmolVLA as the base policy:

| ID | Method | Needs |
|---|---|---|
| E0 | SmolVLA (base) | EXP000 pipeline (ready) |
| E1 | SmolVLA + RTC | LeRobot `RTCProcessor` + a LIBERO execution loop with simulated inference delay |
| E2 | SmolVLA + QGF | chunk-level critic Q(s, a_chunk) + gradient guidance in the Euler loop |
| E3 | SmolVLA + RTC + QGF | E1 + E2 in one guidance hook |
| E4 | SmolVLA + AGF | AGF guidance network: official code and checkpoints are released and were audited in EXP008, but for a different base policy (`HuggingFaceVLA/smolvla_libero`); for ours, a critic and a guidance network must be trained |
| E5 | SmolVLA + RTC + AGF | E1 + E4 |

## Input from EXP002 (Phase 0.5)

- The checkpoint default s = 50 scores 61.3% on full LIBERO, s = 25 75.8%, s = 10 81.0% (paired, same episodes).
  E0 must therefore be reported at s = 25 (and 10), not only at the default, or the horizon effect would be
  credited to RTC / guidance. Recommended RTC setting and controls: `experiments/EXP002_baseline_horizon_sweep/README.md`.
- Keep EXP002's evaluation order (fresh env per task, episodes 0..9, batch size 1) so new arms pair with its episodes.

## Open questions to settle before configs are written

- Critic: training data (LIBERO demos and/or policy rollouts), action space (normalised vs env), architecture.
- RTC simulation: delay *d* model (fixed steps vs measured latency), execution horizon, how the env is paused.
- LIBERO+: LeRobot's `libero_plus` env and `lerobot/smolvla_libero_plus` (revision `bb424c8a`) vs evaluating
  `lerobot/smolvla_libero` on LIBERO-Plus perturbations — decide which question each answers.
- Metrics beyond success: chunk-boundary smoothness, latency overhead of guidance.

Integration points are listed in `docs/architecture.md` §3.
