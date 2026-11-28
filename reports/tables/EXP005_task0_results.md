## Six conditions (4 tasks, 40 paired episodes each) + EXP003 references

| Condition | SR % (95% CI) | Timeout % | Success step mean / med | Completion s (mean) | Sync estimate s | Latency mean / med / p95 ms | Calls / ep | Inference / ep s | Inference / success s | Action util. % | Hold steps / ep | Hold s / ep | Hold ratio % | Exec steps / ep | Replans / s | Delay steps mean / p95 | Delay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Sync-S50 | 60.0 [45, 74] | 40.0 | 123.5 / 124 | 6.17 | 7.59 | 467 / 462 / 508 | 5.2 | 2.43 | 4.05 | 91.1 | 0.0 | 0.00 | 0.0 | 234.6 | 0.44 | 9.8 / 11 | implied (not simulated) |
| Sync-S25 | 75.0 [60, 86] | 25.0 | 136.9 / 124 | 6.84 | 9.69 | 474 / 467 / 518 | 8.8 | 4.20 | 5.60 | 47.4 | 0.0 | 0.00 | 0.0 | 208.7 | 0.84 | 10.1 / 11 | implied (not simulated) |
| Sync-S10 | 82.5 [68, 91] | 17.5 | 131.9 / 124 | 6.59 | 13.16 | 481 / 477 / 522 | 19.8 | 9.54 | 11.56 | 19.6 | 0.0 | 0.00 | 0.0 | 193.8 | 2.04 | 10.1 / 11 | implied (not simulated) |
| DelayedSync-S50 | 57.5 [42, 71] | 42.5 | 143.0 / 160 | 7.15 | N/A | 494 / 478 / 596 | 4.7 | 2.30 | 4.00 | 91.7 | 48.6 | 2.43 | 18.6 | 213.1 | 0.36 | 10.5 / 12 | measured, held |
| DelayedSync-S25 | 75.0 [60, 86] | 25.0 | 205.4 / 174 | 10.27 | N/A | 496 / 483 / 565 | 7.3 | 3.64 | 4.86 | 47.0 | 76.3 | 3.82 | 30.6 | 172.7 | 0.59 | 10.5 / 12 | measured, held |
| DelayedSync-S10 | 65.0 [50, 78] | 35.0 | 227.2 / 239 | 11.36 | N/A | 500 / 492 / 568 | 15.0 | 7.50 | 11.54 | 19.1 | 156.2 | 7.81 | 52.1 | 143.4 | 1.00 | 10.5 / 12 | measured, held |
| DelayedSync-S25 fixed d=10 (EXP003) | 72.5 [57, 84] | 27.5 | 184.8 / 162 | 9.24 | N/A | 552 / 550 / 638 | 7.8 | 4.33 | 5.97 | 46.5 | 67.2 | 3.36 | 27.1 | 181.2 | 0.63 | 8.7 / 10 | fixed 10, held |
| RTC-Identity-S25 measured (EXP003) | 60.0 [45, 74] | 40.0 | 117.5 / 122 | 5.88 | N/A | 552 / 539 / 627 | 10.0 | 5.54 | 9.24 | 47.3 | 0.0 | 0.00 | 0.0 | 236.5 | 0.85 | 10.4 / 13 | measured, held |

Sync rows: inference was not simulated (EXP002); their delay steps are the delay a held robot would have seen. Completion = success step / 20 Hz; for delayed sync the holds are env steps, so no latency is added.

## Success by suite

| Condition | Spatial | Object | Goal | Long | All (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sync-S50 | 9/10 | 4/10 | 9/10 | 2/10 | 60.0 [45, 74] |
| Sync-S25 | 8/10 | 8/10 | 10/10 | 4/10 | 75.0 [60, 86] |
| Sync-S10 | 10/10 | 9/10 | 10/10 | 4/10 | 82.5 [68, 91] |
| DelayedSync-S50 | 8/10 | 6/10 | 9/10 | 0/10 | 57.5 [42, 71] |
| DelayedSync-S25 | 10/10 | 6/10 | 8/10 | 6/10 | 75.0 [60, 86] |
| DelayedSync-S10 | 10/10 | 5/10 | 10/10 | 1/10 | 65.0 [50, 78] |
| DelayedSync-S25 fixed d=10 (EXP003) | 9/10 | 9/10 | 7/10 | 4/10 | 72.5 [57, 84] |
| RTC-Identity-S25 measured (EXP003) | 8/10 | 5/10 | 10/10 | 1/10 | 60.0 [45, 74] |

## Paired outcomes (same init state, env seed, sampling seed)

| Comparison | Pairs | SR % (from → to) | Δ pts | 95% CI (task bootstrap) | Only-to / only-from succeeds | McNemar p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sync-S50 → DelayedSync-S50 | 40 | 60.0 → 57.5 | -2.5 | [-15.0, +12.5] | 3 / 4 | 1.000 | 1.000 |
| Sync-S25 → DelayedSync-S25 | 40 | 75.0 → 75.0 | +0.0 | [-20.0, +20.0] | 5 / 5 | 1.000 | 1.000 |
| Sync-S10 → DelayedSync-S10 | 40 | 82.5 → 65.0 | -17.5 | [-35.0, +0.0] | 1 / 8 | 0.039 | 0.234 |
| DelayedSync-S50 → DelayedSync-S25 | 40 | 57.5 → 75.0 | +17.5 | [-5.0, +45.0] | 10 / 3 | 0.092 | 0.461 |
| DelayedSync-S25 → DelayedSync-S10 | 40 | 75.0 → 65.0 | -10.0 | [-37.5, +12.5] | 4 / 8 | 0.388 | 1.000 |
| DelayedSync-S50 → DelayedSync-S10 | 40 | 57.5 → 65.0 | +7.5 | [-5.0, +17.5] | 5 / 2 | 0.453 | 1.000 |
| Sync-S50 → Sync-S10 | 40 | 60.0 → 82.5 | +22.5 | [+10.0, +40.0] | 11 / 2 | 0.022 | 0.157 |

## Paired success step decomposition (episodes successful under both)

| Comparison | Common successes | Steps (from → to) | Δ steps | of which Δ hold | Δ execution steps mean / median | Exec. steps identical | Completion s (from → to) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sync-S50 → DelayedSync-S50 | 20 | 109.9 → 138.3 | +28.4 | +26.4 | +2.0 / +0 | 35% | 5.50 → 6.92 |
| Sync-S25 → DelayedSync-S25 | 25 | 137.5 → 197.3 | +59.8 | +61.3 | -1.6 / -1 | 8% | 6.88 → 9.86 |
| Sync-S10 → DelayedSync-S10 | 25 | 111.9 → 225.5 | +113.6 | +117.2 | -3.6 / -2 | 12% | 5.59 → 11.28 |
| DelayedSync-S50 → DelayedSync-S25 | 20 | 139.0 → 159.1 | +20.1 | +23.7 | -3.6 / -4 | 10% | 6.95 → 7.96 |
| DelayedSync-S25 → DelayedSync-S10 | 22 | 154.1 → 210.1 | +56.0 | +60.8 | -4.8 / -2 | 9% | 7.71 → 10.51 |
| DelayedSync-S50 → DelayedSync-S10 | 21 | 141.0 → 217.0 | +76.1 | +85.7 | -9.6 / -8 | 5% | 7.05 → 10.85 |
| Sync-S50 → Sync-S10 | 22 | 116.1 → 114.2 | -2.0 | +0.0 | -2.0 / -4 | 9% | 5.81 → 5.71 |

## EXP002 completion-time estimate vs EXP005 measurement (paired common successes)

| Horizon | Common successes | EXP002 estimate: steps/20 + inference (s) | EXP005 measured (s) | Measured − estimate mean / median (s) | Mean |error| (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| S50 | 20 | 6.76 | 6.92 | +0.16 / +0.12 | 0.21 |
| S25 | 25 | 9.74 | 9.86 | +0.12 / +0.08 | 0.52 |
| S10 | 25 | 11.19 | 11.28 | +0.08 / +0.09 | 0.41 |

## Step budget: Sync successes lost under delayed sync (LIBERO's step limit counts holds)

| Horizon | Suite | Step limit | Sync success step mean | DS hold ratio % | Lost / gained | Lost: budget-consistent / enough motion | Lost: DS motion at timeout vs Sync success step |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S50 | Spatial | 280 | 83 | 20 | 1 / 0 | 0 / 1 | 229 vs 106 |
| S50 | Object | 280 | 136 | 18 | 0 / 2 | 0 / 0 | N/A vs N/A |
| S50 | Goal | 300 | 126 | 19 | 1 / 1 | 0 / 1 | 247 vs 130 |
| S50 | Long | 520 | 265 | 19 | 2 / 0 | 0 / 2 | 424 vs 265 |
| S50 | All | per suite | 124 | 19 | 4 / 3 | 0 / 4 | 331 vs 192 |
| S25 | Spatial | 280 | 78 | 33 | 0 / 2 | 0 / 0 | N/A vs N/A |
| S25 | Object | 280 | 143 | 30 | 3 / 1 | 0 / 3 | 199 vs 140 |
| S25 | Goal | 300 | 124 | 31 | 2 / 0 | 0 / 2 | 206 vs 124 |
| S25 | Long | 520 | 276 | 30 | 0 / 2 | 0 / 0 | N/A vs N/A |
| S25 | All | per suite | 137 | 31 | 5 / 5 | 0 / 5 | 202 vs 134 |
| S10 | Spatial | 280 | 78 | 52 | 0 / 0 | 0 / 0 | N/A vs N/A |
| S10 | Object | 280 | 138 | 52 | 5 / 1 | 3 / 2 | 134 vs 138 |
| S10 | Goal | 300 | 122 | 52 | 0 / 0 | 0 / 0 | N/A vs N/A |
| S10 | Long | 520 | 279 | 52 | 3 / 0 | 2 / 1 | 250 vs 288 |
| S10 | All | per suite | 132 | 52 | 8 / 1 | 5 / 3 | 177 vs 194 |

Budget-consistent = at the timeout the delayed-sync episode had executed fewer motion (non-hold) steps than the paired Sync rollout needed to succeed. A classification of recorded episodes, not a larger-budget rerun.

## Measured chunk latency in EXP005 (ms; first chunk of each episode vs later chunks)

| Condition | First chunk? | n | mean | median | p95 | max |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DelayedSync-S10 | no | 560 | 501 | 494 | 562 | 622 |
| DelayedSync-S10 | yes | 40 | 530 | 515 | 627 | 696 |
| DelayedSync-S25 | no | 254 | 494 | 485 | 555 | 643 |
| DelayedSync-S25 | yes | 40 | 527 | 503 | 636 | 668 |
| DelayedSync-S50 | no | 146 | 491 | 480 | 554 | 600 |
| DelayedSync-S50 | yes | 40 | 518 | 485 | 630 | 658 |
