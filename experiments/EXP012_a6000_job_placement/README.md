# EXP012 — CPU placement of measured-latency jobs on the A6000 server

**Status: completed (2026-12-04).** Four sweeps, 320 episodes, integrity passed. By the rule fixed before the runs,
pinning is **not** adopted: the measured-latency series on this machine runs unpinned (OS placement, 8 OpenMP threads
per job). Tables: `reports/a6000/tables/EXP012_results.md` (+ `EXP012_{jobs,arms}.csv`, `EXP012_analysis.json`).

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

## Results

All four sweeps ran on GPUs 0–7 with nothing else on the machine (2026-12-04 11:53–12:39, commit `3bab3bc`, clean tree;
sweeps `sweep_20261204-115355` (605 M unpinned), `-120552` (605 M pinned), `-121856` (450 M unpinned), `-122812`
(450 M pinned)). Integrity passed: 8 completed runs per sweep, 40 episodes per arm, the configured placement in every
run's `metadata.json`, all jobs of a sweep running at the same time.

| Policy | Spread of job means, ms (unpinned → pinned) | Median job p95 − median, ms | Mean latency, ms | Pinning better |
|---|---|---|---|---|
| 450 M | 26 → 17 | 87 → 18 | 358 → 347 (−3.1 %) | yes (all three criteria) |
| 605 M | 18 → 38 | 134 → 20 | 661 → 643 (−2.8 %) | no (criterion 1 fails) |

Decision: pinning is better for one policy only, so it is not adopted (D65).

Delay under the load of eight jobs, unpinned (the adopted setting), chunks after the held first chunk:

| Policy | Arm | Mean / median / p95 ms | d median | Share of chunks per d | One-core benchmark (idle machine) |
|---|---|---|---:|---|---|
| 450 M | naive async (plain sampling) | 332 / 317 / 410 | 7 | 6: 9 %, 7: 67 %, 8: 16 %, 9: 5 %, 10: 2 % | 277 ms, d 6 |
| 450 M | RTC-Identity | 384 / 373 / 467 | 8 | 7: 17 %, 8: 55 %, 9: 19 %, 10: 7 %, 11: 1 % | 313 ms, d 7 |
| 605 M | naive async (plain sampling) | 624 / 607 / 763 | 13 | 11: 6 %, 12: 30 %, 13: 42 %, 14: 12 %, 15: 4 %, 16: 5 % | 556 ms, d 12 |
| 605 M | RTC-Identity | 706 / 695 / 834 | 14 | 13: 14 %, 14: 46 %, 15: 25 %, 16: 8 %, 17: 2 %, 18: 3 %, 19: 1 % | 629 ms, d 13 |

- Under the load of a main run the latency is 12 % (605 M) to 20–23 % (450 M) above the one-core benchmark. Candidates
  for `initial_delay` of the series: 7 / 8 (450 M naive / RTC) and 13 / 14 (605 M); each experiment still takes its
  own from its verify run.
- At s = 10 the 450 M policy's chunks mostly arrive within the horizon (d = 7–8; 2–8 % of chunks reach d ≥ 10); the
  605 M policy's chunks are all late (d ≥ 11).
- Successes (40 episodes per arm; compare nothing): 450 M naive 29 / 29, RTC 28 / 25; 605 M naive 16 / 16, RTC 19 / 20
  (unpinned / pinned).

Observations after the decision (post hoc; they do not change it; `scratch/exp012_posthoc_full_load_window.{py,txt}`):

- With pinning the LIBERO-Long job of every arm has the lowest mean, because its later episodes ran after the other
  jobs had ended (605 M naive: 608–614 ms per episode while all eight jobs ran, like the other suites, then 548–589 ms).
  This is the limitation stated below.
- Restricted to episodes that ended at least one minute before the first job of the sweep ended, 605 M still has the
  larger spread with pinning (16.6 vs 13.4 ms; the RTC jobs sit at ≈ 696 ms on two cores and ≈ 718 ms on two others),
  while the tail is 19 vs 97 ms. A reading (not tested): pinning trades the within-job jitter for small fixed offsets
  between cores, which unpinned jobs average out by moving between cores.
- Unpinned jobs show latency peaks when other jobs finish and write their videos (605 M RTC on LIBERO-Long: 770–801 ms
  per episode around minute 4–5 instead of ≈ 715 ms); pinned jobs do not.

## Limitations

- One seed; 93–432 chunks per job. The success counts (40 episodes per arm) are listed and compare nothing.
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
