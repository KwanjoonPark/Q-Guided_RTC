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
| E4 | SmolVLA + AGF | AGF guidance network (paper code not released yet) |
| E5 | SmolVLA + RTC + AGF | E1 + E4 |

## Open questions to settle before configs are written

- Critic: training data (LIBERO demos and/or policy rollouts), action space (normalised vs env), architecture.
- RTC simulation: delay *d* model (fixed steps vs measured latency), execution horizon, how the env is paused.
- LIBERO+: LeRobot's `libero_plus` env and `lerobot/smolvla_libero_plus` (revision `bb424c8a`) vs evaluating
  `lerobot/smolvla_libero` on LIBERO-Plus perturbations — decide which question each answers.
- Metrics beyond success: chunk-boundary smoothness, latency overhead of guidance.

Integration points are listed in `docs/architecture.md` §3.
