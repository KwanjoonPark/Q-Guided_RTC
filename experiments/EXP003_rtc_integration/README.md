# EXP003 — RTC integration and evaluation (Phase 1)

**Status: running (2026-11-27).** Results are filled in from the run directories only; anything not yet run is TBD.

## Objective

Apply Real-Time Chunking (Black et al. 2025) to SmolVLA (`lerobot/smolvla_libero`) and test, under a simulated
inference delay on LIBERO, (1) robustness to the delay, (2) continuity of the executed actions across chunk
boundaries, and (3) the real-time cost of guidance. No critic / QGF / AGF.

## Design (definitions: `docs/experiment_protocol.md` §8, decisions D18–D22)

| Item | Value |
|---|---|
| Policy | `lerobot/smolvla_libero` @ `a24f1f38`, H = 50, 10 flow steps, bf16 weights as loaded by LeRobot |
| Control | LIBERO 20 Hz; same initial states, reset order, env / sampling seeds, preprocessing, step caps as EXP002 |
| Execution | `qguided_rtc.execution.chunk_scheduler`: sync / delayed_sync / naive_async / rtc; delay in controller steps, no sleep |
| RTC | `qguided_rtc.guidance.rtc`: `rtc` = full VJP (paper / official), `rtc_identity` = LeRobot `RTCProcessor` as shipped; β = 5, exp mask, guided region H − s |
| Seeds / episodes | seed 42, 10 episodes per task, `eval.rng: per_episode` |

| Experiment | Config | Arms | Scope | Episodes |
|---|---|---|---|---|
| A correctness | `exp003_a_correctness.yaml` | sync, naive d0 / d5, rtc-off d5, delayed sync / naive / rtc / rtc-identity d10 (s = 25) | libero_spatial task 0 | 80 |
| B delay sweep | `exp003_b_delay_sweep.yaml` | naive / rtc / rtc-identity × d ∈ {0, 5, 10, 15, 20}, s = 25 | task 0 of each suite | 600 |
| C main | `exp003_c_main.yaml` | delayed sync / naive / rtc / rtc-identity, s = 25, d = 10 | all 40 tasks | 1,600 |
| D short horizon | `exp003_d_short_horizon.yaml` | naive / rtc / rtc-identity × d ∈ {5, 10}, s = 10 | task 0 of each suite | 240 |
| E measured | `exp003_e_measured.yaml` | naive / rtc / rtc-identity with measured delay, s = 25 + controlled latency benchmark | task 0 of each suite | 120 |

Synchronous s = 25 reference for C: EXP002 `base_s25` (reproduced bitwise by `sync_s25` in A, D21).

## Results

TBD.

## Outputs

- Runs: `$QRTC_OUTPUT_ROOT/EXP003/libero/<arm>/seed_42/run_<id>/` (`episodes.csv`, `trajectories/`, `videos/`).
- Demo videos (annotated, every episode): `$QRTC_OUTPUT_ROOT/EXP003/demo_videos/<run label>/<arm>/<suite>/` + `index.csv`.
- Sweep records: `$QRTC_OUTPUT_ROOT/EXP003/sweeps/sweep_<ts>/manifest.json`.
