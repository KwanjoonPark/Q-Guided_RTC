# EXP012 — CPU placement of measured-latency jobs on the A6000 server

**Status: running (2026-12-04).** Results: TBD (`reports/a6000/tables/EXP012_results.md` once the runs end).

## Objective

The project lead decided on 2026-12-04 to run the measured-latency designs on the A6000 server with this machine's
measured latency (D65). On this machine the batch-1 chunk latency is host-bound and changes by up to about 30 % with
the CPU placement of the process (K65), so two arms run in different jobs could get different delays for reasons that
have nothing to do with the method. EXP012 decides, before that series starts, how its jobs are placed on the CPUs.
It is a setup experiment of this machine, not a result about any method.

## Design

| Item | Value |
|---|---|
| Policies | `lerobot/smolvla_libero` (450 M; EXP005–EXP007's), `HuggingFaceVLA/smolvla_libero` (605 M; EXP010–EXP011's, 256 × 256 rendering) |
| Arms | naive async (`naive_s10_<policy>`) and RTC-Identity (`rtc_s10_<policy>`), s = 10, measured delay d = ceil(chunk latency × 20 Hz), action budget, first chunk held, 2 warm-up calls; `initial_delay` = d of the one-core latency benchmark (450 M: 6 / 7, 605 M: 12 / 13) |
| Episodes | task 0 of each suite × 10 episodes per arm: 2 arms × 4 suites = 8 jobs per sweep, 80 episodes per sweep |
| Load | eight jobs at once, one per GPU (GPUs 0–7), nothing else on the machine: the load of a main run |
| Settings | `unpinned`: OS placement, 8 OpenMP threads per job (every run before EXP012). `pinned`: `sweep.cpu_pinning: physical_core_per_gpu` (each job under `taskset` on one physical core of the GPUs' NUMA node, both hardware threads; GPU g → CPUs g + 1 and g + 21 on this machine), 2 OpenMP threads per job |
| Sweeps | 4 = 2 policies × 2 settings, one config each: `configs/experiment/exp012_placement_{450m,605m}_{unpinned,pinned}.yaml`; 320 episodes |
| Measured | per chunk after the held first chunk: the latency the scheduler measured and the d it applied (trajectory files) |

The two settings differ in two factors (placement and OpenMP threads). EXP012 chooses between the two settings; it does
not separate the factors.

## Decision rule (fixed before the runs; D65, `qguided_rtc.analysis.placement_check`)

Per policy, pinning is better when all three hold:

1. spread: the mean over the two arms of (max − min of the four job means of the arm) is smaller with pinning;
2. tail: the median over the eight jobs of (p95 − median) is smaller with pinning;
3. level: the mean latency over all chunks is at most 5 % higher with pinning.

Pinning is adopted for the measured-latency series when it is better for both policies; otherwise its jobs stay
unpinned. Reported with it: d per arm under this load, the candidate for the series' `initial_delay` (each experiment
still derives its own from its verify run, `docs/handoff.md` §14.2).

Integrity gate: every sweep has 8 completed runs on a clean tree with 40 episodes per arm, the placement each setting
asked for (`metadata.json: system.cpu_affinity`), and all eight jobs running at the same time.

## Limitations

- One seed; 50–130 chunks per job. The success counts (40 episodes per arm) are listed and compare nothing.
- Jobs end at different times (LIBERO-Long runs up to 520 steps, the other suites 280–300), so the load falls towards
  the end of each sweep; the same holds for both settings.
- Two factors changed at once (above).

## Reproduction

```bash
source scripts/setup/env.sh
bash scripts/experiments/run_exp012_placement.sh          # 4 sweeps on GPUs 0-7, then the analysis (report outside the repo)
python -m qguided_rtc.analysis.placement_check            # tables into reports/a6000/tables/EXP012_*
```

Outputs: run directories `$QRTC_OUTPUT_ROOT/EXP012/libero/<arm>/seed_42/run_*_placement_{unpinned,pinned}_*`, sweeps
`$QRTC_OUTPUT_ROOT/EXP012/sweeps/`, demo videos `$QRTC_OUTPUT_ROOT/EXP012/demo_videos/<run label>/<arm>/<suite>/`.
