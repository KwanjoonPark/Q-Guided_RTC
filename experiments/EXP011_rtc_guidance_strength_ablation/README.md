# EXP011 — RTC guidance strength ablation

**Status: running (2026-12-03).** Pre-flight and both verify runs passed; the main sweep (6 conditions, 2,400 episodes)
is running. This file states the plan; the report replaces it when the runs end.

## Objective

From s = 25 to s = 10 ideal sync and naive async gain and RTC does not (EXP007: RTC-Identity 59.0 → 58.0 %; EXP010:
42.5 = 42.5 %). EXP011 tests whether this is related to the strength of RTC's guidance (continuity–adaptability
trade-off hypothesis) by changing RTC's max guidance weight β. No β is expected to be better.

## Conditions

| Guidance scale | s = 10 | s = 25 |
|---|---|---|
| no RTC (reference, not β = 0) | EXP010 `naive_s10` | EXP010 `naive_s25` |
| β = 1 | `rtc_b1_s10` | `rtc_b1_s25` |
| β = 3 | `rtc_b3_s10` | `rtc_b3_s25` |
| β = 5 | EXP010 `rtc_s10` (reused) | EXP010 `rtc_s25` (reused) |
| β = 10 | `rtc_b10_s10` | `rtc_b10_s25` |

Everything but β is EXP010's RTC-Identity setting (decision D59). Configs: `configs/experiment/exp011_*.yaml`.
Runs: `$QRTC_OUTPUT_ROOT/EXP011/libero/<condition>/seed_42/`.
