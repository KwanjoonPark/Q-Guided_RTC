# EXP013 — Execution-horizon sweep with the official checkpoint (EXP002's design), ideal sync

**Status: planned (2026-12-04, A6000 server).** Config and launcher committed; not started (waits for the project
lead's go-ahead). Results: TBD.

## Objective

EXP002 measured LIBERO success at execution horizon s = 50 / 25 / 10 under ideal sync with `lerobot/smolvla_libero`.
The official QGF / AGF release and EXP008–EXP011 use another model, `HuggingFaceVLA/smolvla_libero` (K36). The project
lead asked for EXP002's design with that checkpoint (D63, `docs/handoff.md` §14.6). Ideal sync: the simulator waits for
every chunk, so the outcome does not depend on the chunk latency or on the machine's speed. This is a new experiment,
not a reproduction.

## Design

Identical to `configs/experiment/exp002_baseline_horizon_sweep.yaml` except:

| Item | EXP002 | EXP013 |
|---|---|---|
| Policy | `lerobot/smolvla_libero` @ `a24f1f38` (450 M) | `HuggingFaceVLA/smolvla_libero` @ `6721902b` (605 M) |
| Render / input size | LeRobot v0.7.0 default | 256 × 256 (the checkpoint's input size and the official render size, as EXP009) |
| Demo videos | episode 0 of every task (as run) | every episode (project default since 2026-11-27) |
| GPUs | 4 × V100 | 4 × RTX A6000 (GPUs 4–7 of the A6000 server), jobs not pinned (EXP012) |

Shared: 4 suites × 10 tasks × 10 episodes per arm (1,200 episodes), episode k = init state k, env seed 42 + k,
per-episode sampling seed, step limits 280 / 280 / 300 / 520, batch size 1, arms `base_s50` / `base_s25` / `base_s10`
(LeRobot's own action queue; the arms differ only in `n_action_steps`).

Execution path: as EXP002. The V100 values of this checkpoint come from the chunk scheduler's `sync` mode with two
warm-up calls (EXP009 `vanilla_s10`: 68.2 %; EXP010 `sync_s25`: 64.2 %); `sync` reproduced `base_s25` episode for
episode on the first checkpoint (D21). Those are the statistical references for s = 10 and s = 25 (a comparison
between machines and execution paths of aggregate numbers, not a paired comparison). Nothing exists for s = 50.

## Commands

```bash
bash scripts/experiments/run_exp000_exp002_exp013_ideal_sync.sh     # with the EXP000 / EXP002 reproductions
python -m qguided_rtc.analysis.horizon_sweep --config configs/experiment/exp013_official_horizon_sweep.yaml --reports-dir reports/a6000
```

Outputs: `$QRTC_OUTPUT_ROOT/EXP013/libero/base_s{50,25,10}/seed_42/run_*_sweep_*`, sweeps `$QRTC_OUTPUT_ROOT/EXP013/sweeps/`,
demo videos `$QRTC_OUTPUT_ROOT/EXP013/demo_videos/<run label>/<arm>/<suite>/`, tables and figures
`reports/a6000/{tables,figures}/EXP013_*`.
