## Six conditions (40 tasks, 400 paired episodes each) + EXP003 references

| Condition | SR % (95% CI) | Timeout % | Success step mean / med | Completion s (mean) | Sync estimate s | Latency mean / med / p95 ms | Calls / ep | Inference / ep s | Inference / success s | Action util. % | Hold steps / ep | Hold s / ep | Hold ratio % | Exec steps / ep | Replans / s | Delay steps mean / p95 | Delay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Sync-S50 | 61.3 [56, 66] | 38.8 | 145.4 / 124 | 7.27 | 8.85 | 467 / 464 / 509 | 5.0 | 2.33 | 3.80 | 91.4 | 0.0 | 0.00 | 0.0 | 227.2 | 0.44 | 9.9 / 11 | implied (not simulated) |
| Sync-S25 | 75.8 [71, 80] | 24.2 | 149.6 / 127 | 7.48 | 10.55 | 476 / 471 / 517 | 8.5 | 4.04 | 5.34 | 47.3 | 0.0 | 0.00 | 0.0 | 200.8 | 0.85 | 10.1 / 11 | implied (not simulated) |
| Sync-S10 | 81.0 [77, 85] | 19.0 | 150.8 / 128 | 7.54 | 15.00 | 482 / 479 / 523 | 19.7 | 9.50 | 11.72 | 19.6 | 0.0 | 0.00 | 0.0 | 193.4 | 2.04 | 10.2 / 11 | implied (not simulated) |
| DelayedSync-S50 | 60.2 [55, 65] | 39.8 | 175.8 / 156 | 8.79 | N/A | 489 / 476 / 558 | 4.5 | 2.18 | 3.61 | 91.0 | 46.1 | 2.31 | 18.5 | 202.5 | 0.36 | 10.4 / 12 | measured, held |
| DelayedSync-S25 | 69.0 [64, 73] | 31.0 | 207.1 / 177 | 10.35 | N/A | 497 / 484 / 565 | 7.5 | 3.73 | 5.40 | 46.9 | 78.2 | 3.91 | 30.7 | 176.1 | 0.59 | 10.5 / 12 | measured, held |
| DelayedSync-S10 | 56.0 [51, 61] | 44.0 | 256.1 / 236 | 12.80 | N/A | 490 / 479 / 556 | 15.0 | 7.38 | 13.17 | 19.2 | 155.1 | 7.76 | 51.7 | 144.8 | 1.00 | 10.4 / 12 | measured, held |
| DelayedSync-S25 fixed d=10 (EXP003) | 71.2 [67, 75] | 28.7 | 198.3 / 165 | 9.91 | N/A | 553 / 550 / 641 | 7.7 | 4.25 | 5.97 | 46.2 | 65.9 | 3.29 | 27.1 | 177.6 | 0.63 | 8.7 / 10 | fixed 10, held |
| RTC-Identity-S25 measured (EXP003) | 60.0 [45, 74] | 40.0 | 117.5 / 122 | 5.88 | N/A | 552 / 539 / 627 | 10.0 | 5.54 | 9.24 | 47.3 | 0.0 | 0.00 | 0.0 | 236.5 | 0.85 | 10.4 / 13 | measured, held |

Sync rows: inference was not simulated (EXP002); their delay steps are the delay a held robot would have seen. Completion = success step / 20 Hz; for delayed sync the holds are env steps, so no latency is added.

## Success by suite

| Condition | Spatial | Object | Goal | Long | All (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sync-S50 | 62/100 | 60/100 | 70/100 | 53/100 | 61.2 [56, 66] |
| Sync-S25 | 73/100 | 80/100 | 81/100 | 69/100 | 75.8 [71, 80] |
| Sync-S10 | 76/100 | 91/100 | 86/100 | 71/100 | 81.0 [77, 85] |
| DelayedSync-S50 | 57/100 | 63/100 | 71/100 | 50/100 | 60.2 [55, 65] |
| DelayedSync-S25 | 71/100 | 68/100 | 76/100 | 61/100 | 69.0 [64, 73] |
| DelayedSync-S10 | 74/100 | 33/100 | 70/100 | 47/100 | 56.0 [51, 61] |
| DelayedSync-S25 fixed d=10 (EXP003) | 71/100 | 75/100 | 73/100 | 66/100 | 71.2 [67, 75] |
| RTC-Identity-S25 measured (EXP003) | 8/10 | 5/10 | 10/10 | 1/10 | 60.0 [45, 74] |

## Paired outcomes (same init state, env seed, sampling seed)

| Comparison | Pairs | SR % (from → to) | Δ pts | 95% CI (task bootstrap) | Only-to / only-from succeeds | McNemar p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sync-S50 → DelayedSync-S50 | 400 | 61.3 → 60.2 | -1.0 | [-3.5, +1.5] | 21 / 25 | 0.659 | 0.659 |
| Sync-S25 → DelayedSync-S25 | 400 | 75.8 → 69.0 | -6.8 | [-11.8, -2.3] | 26 / 53 | 0.003 | 0.010 |
| Sync-S10 → DelayedSync-S10 | 400 | 81.0 → 56.0 | -25.0 | [-35.8, -15.0] | 21 / 121 | 0.000 | 0.000 |
| DelayedSync-S50 → DelayedSync-S25 | 400 | 60.2 → 69.0 | +8.7 | [+1.5, +15.8] | 81 / 46 | 0.002 | 0.010 |
| DelayedSync-S25 → DelayedSync-S10 | 400 | 69.0 → 56.0 | -13.0 | [-22.5, -4.2] | 34 / 86 | 0.000 | 0.000 |
| DelayedSync-S50 → DelayedSync-S10 | 400 | 60.2 → 56.0 | -4.2 | [-13.5, +4.2] | 58 / 75 | 0.165 | 0.330 |
| Sync-S50 → Sync-S10 | 400 | 61.3 → 81.0 | +19.8 | [+14.0, +25.8] | 100 / 21 | 0.000 | 0.000 |

## Paired success step decomposition (episodes successful under both)

| Comparison | Common successes | Steps (from → to) | Δ steps | of which Δ hold | Δ execution steps mean / median | Exec. steps identical | Completion s (from → to) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sync-S50 → DelayedSync-S50 | 220 | 138.4 → 170.2 | +31.8 | +32.6 | -0.8 / +0 | 29% | 6.92 → 8.51 |
| Sync-S25 → DelayedSync-S25 | 250 | 140.4 → 201.8 | +61.4 | +62.8 | -1.4 / -1 | 14% | 7.02 → 10.09 |
| Sync-S10 → DelayedSync-S10 | 203 | 129.0 → 250.1 | +121.1 | +129.0 | -8.0 / -3 | 9% | 6.45 → 12.50 |
| DelayedSync-S50 → DelayedSync-S25 | 195 | 166.3 → 192.6 | +26.3 | +28.2 | -1.9 / -3 | 8% | 8.32 → 9.63 |
| DelayedSync-S25 → DelayedSync-S10 | 190 | 183.8 → 246.9 | +63.1 | +69.8 | -6.7 / -4 | 8% | 9.19 → 12.34 |
| DelayedSync-S50 → DelayedSync-S10 | 166 | 162.0 → 252.4 | +90.5 | +98.9 | -8.5 / -5 | 8% | 8.10 → 12.62 |
| Sync-S50 → Sync-S10 | 224 | 141.9 → 143.1 | +1.3 | +0.0 | +1.3 / -1 | 8% | 7.09 → 7.16 |

## EXP002 completion-time estimate vs EXP005 measurement (paired common successes)

| Horizon | Common successes | EXP002 estimate: steps/20 + inference (s) | EXP005 measured (s) | Measured − estimate mean / median (s) | Mean |error| (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| S50 | 220 | 8.43 | 8.51 | +0.07 / +0.13 | 0.30 |
| S25 | 250 | 9.91 | 10.09 | +0.18 / +0.17 | 0.61 |
| S10 | 203 | 12.89 | 12.50 | -0.39 / +0.04 | 0.92 |

## Step budget: Sync successes lost under delayed sync (LIBERO's step limit counts holds)

| Horizon | Suite | Step limit | Sync success step mean | DS hold ratio % | Lost / gained | Lost: budget-consistent / enough motion | Lost: DS motion at timeout vs Sync success step |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| S50 | Spatial | 280 | 106 | 19 | 9 / 4 | 0 / 9 | 228 vs 110 |
| S50 | Object | 280 | 131 | 19 | 0 / 3 | 0 / 0 | N/A vs N/A |
| S50 | Goal | 300 | 106 | 18 | 4 / 5 | 0 / 4 | 246 vs 128 |
| S50 | Long | 520 | 261 | 18 | 12 / 9 | 2 / 10 | 426 vs 305 |
| S50 | All | per suite | 145 | 19 | 25 / 21 | 2 / 23 | 326 vs 207 |
| S25 | Spatial | 280 | 106 | 32 | 8 / 6 | 0 / 8 | 194 vs 107 |
| S25 | Object | 280 | 140 | 30 | 18 / 6 | 2 / 16 | 197 vs 144 |
| S25 | Goal | 300 | 109 | 31 | 8 / 3 | 1 / 7 | 206 vs 135 |
| S25 | Long | 520 | 255 | 30 | 19 / 11 | 6 / 13 | 363 vs 300 |
| S25 | All | per suite | 150 | 31 | 53 / 26 | 9 / 44 | 257 vs 193 |
| S10 | Spatial | 280 | 104 | 51 | 8 / 6 | 2 / 6 | 137 vs 115 |
| S10 | Object | 280 | 139 | 52 | 60 / 2 | 34 / 26 | 135 vs 144 |
| S10 | Goal | 300 | 114 | 52 | 19 / 3 | 14 / 5 | 144 vs 174 |
| S10 | Long | 520 | 260 | 52 | 34 / 10 | 19 / 15 | 250 vs 288 |
| S10 | All | per suite | 151 | 52 | 121 / 21 | 69 / 52 | 169 vs 187 |

Budget-consistent = at the timeout the delayed-sync episode had executed fewer motion (non-hold) steps than the paired Sync rollout needed to succeed. A classification of recorded episodes, not a larger-budget rerun.

## Measured chunk latency in EXP005 (ms; first chunk of each episode vs later chunks)

| Condition | First chunk? | n | mean | median | p95 | max |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| DelayedSync-S10 | no | 5619 | 491 | 481 | 554 | 653 |
| DelayedSync-S10 | yes | 400 | 517 | 503 | 614 | 696 |
| DelayedSync-S25 | no | 2601 | 496 | 485 | 556 | 688 |
| DelayedSync-S25 | yes | 400 | 523 | 511 | 614 | 707 |
| DelayedSync-S50 | no | 1380 | 487 | 476 | 547 | 633 |
| DelayedSync-S50 | yes | 400 | 511 | 499 | 600 | 670 |
