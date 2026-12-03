# EXP011 — RTC guidance strength ablation

**Status: running (2026-12-03).** Pre-flight and both verify runs passed; the main sweep (6 conditions, 2,400 episodes)
has been running on the V100 server since 2026-12-03 20:54 and is expected to end on 2026-12-04 between 03:30 and
04:00. Results of the main run: TBD. This file states the plan and what is verified; the report replaces it when the
runs end. How to continue from here: `docs/handoff.md` §8.

## Objective

From s = 25 to s = 10 ideal sync and naive async gain and RTC does not (EXP007: RTC-Identity 59.0 → 58.0 %; EXP010:
42.5 = 42.5 %). EXP011 tests whether this is related to the strength of RTC's guidance (continuity–adaptability
trade-off hypothesis) by changing RTC's max guidance weight β. No β is expected to be better; every β is reported by
the same rules.

Not in scope: QGF / AGF, soft masking, RTC with the full Jacobian, re-training, a new delay estimator, another base
policy, a 400-episode β = 0 condition, further values of β.

## Conditions

| Guidance scale | s = 10 | s = 25 |
|---|---|---|
| no RTC (reference, not β = 0) | EXP010 `naive_s10` | EXP010 `naive_s25` |
| β = 1 | `rtc_b1_s10` | `rtc_b1_s25` |
| β = 3 | `rtc_b3_s10` | `rtc_b3_s25` |
| β = 5 | EXP010 `rtc_s10` (reused) | EXP010 `rtc_s25` (reused) |
| β = 10 | `rtc_b10_s10` | `rtc_b10_s25` |

40 LIBERO tasks × 10 episodes per condition. Everything but β is EXP010's RTC-Identity setting: base policy
`HuggingFaceVLA/smolvla_libero` @ `6721902`, H = 50, 10 flow steps, 20 Hz, LeRobot's `RTCProcessor` (identity
Jacobian), exponential prefix mask, d = ceil(measured chunk latency × 20 Hz), delay estimate = max of the last 10
measured delays (initial estimate 20), action budget 280 / 280 / 300 / 520, seed 42, one rollout job per GPU. Design
decisions: `docs/decisions.md` D59.

β is the upper bound of a flow-time dependent weight, min(β, ((1 − τ)² + τ²) / (τ(1 − τ))), in LeRobot and in the
official RTC code alike. With 10 flow steps the weight equals β in 10 / 5 / 3 / 1 steps for β = 1 / 3 / 5 / 10
(`docs/known_issues.md` K60).

## Verification before the main run (all passed; `docs/decisions.md` D60)

| Check | Result |
|---|---|
| Pre-flight on the real model, 12 checks (`outputs/EXP011/verification/rtc_strength_checks.json`) | β = 5 with the new per-step recording = LeRobot's processor bit for bit, and = the numbers of EXP010's pre-flight; β = 0 and 1e-30 give the base velocity exactly and the chunk of plain sampling; recorded weights = min(β, flow-time weight); β is a bound, not a factor; mask regions as in the official formula; the RTC term is zero on the new indices |
| Fixed delay (`exp011_verify_fixed`, 136 episodes) | β = 5 at this commit executes EXP010's actions in 8 / 8 (s = 10, d = 18) and 8 / 8 (s = 25, d = 27) episodes; β = 1e-30 executes naive async's in 8 / 8 and 7 / 8 (the one split is a verified render-noise split); β = 1, 3, 10 differ from β = 5 in every episode; the request schedule is the same for every β |
| Measured latency (`exp011_verify_measured`, 64 episodes) | the settings of every run differ from EXP010's RTC run of the same horizon and suite in β only; first chunk identical to EXP010's in every episode; every recorded weight follows the bound; latency 981–1,005 ms per condition (EXP010's β = 5 on the same episodes: 974 / 985 ms) |

The success counts of the verify runs (8 episodes per condition) are not results of the experiment.

## Reproduction

```bash
source scripts/setup/env.sh
bash scripts/experiments/run_exp011_verify.sh        # pre-flight (GPU 0), fixed-delay verify run (GPUs 1-3), measured verify run, gates
bash scripts/experiments/run_exp011_main.sh          # main sweep (resumable) + gate
python -m qguided_rtc.analysis.rtc_guidance_strength                   # gate, tables, figures
python -m qguided_rtc.analysis.rtc_guidance_strength --source verify
bash scripts/experiments/run_exp011_comparison_videos.sh               # CPU only
```

Configs: `configs/experiment/exp011_{verify_fixed,verify_measured,rtc_guidance_strength}.yaml`. Runs:
`$QRTC_OUTPUT_ROOT/EXP011/libero/<condition>/seed_42/`. Commits: recording, probe, configs, pre-flight `59ec6d2`;
gate fix `4290d9c`; main sweep started at `e20f49a`.
