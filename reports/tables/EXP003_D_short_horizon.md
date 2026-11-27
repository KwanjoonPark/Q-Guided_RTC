## s = 10 (task 0 of each suite, 40 episodes per arm; reference: EXP002 sync s = 10, same episodes)

| Method | SR % | Success step | Sim. success time (s) | Boundary jump (7-D / arm) | Within-chunk step | Jump ratio | Frozen-prefix err. | Overlap err. | Obs→action (steps / s) | Hold steps / ep | Waiting ratio % | NFE / VJP per ep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sync (EXP002) s=10 | 82.5 | 131.9 | 6.59 | N/A / N/A | N/A | N/A | N/A | N/A | N/A / N/A | N/A | N/A | 198 / N/A |
| Naive async s=10 d=5 | 77.5 | 125.7 | 6.29 | 0.660 / 0.590 | 0.299 | 2.21 | 0.604 | 0.669 | 5.0 / 0.25 | 0.0 | 0.0 | 212 / 0 |
| RTC (full) s=10 d=5 | 80.0 | 133.7 | 6.68 | 0.459 / 0.395 | 0.290 | 1.58 | 0.315 | 0.529 | 5.0 / 0.25 | 0.0 | 0.0 | 203 / 193 |
| RTC (LeRobot) s=10 d=5 | 70.0 | 131.9 | 6.60 | 0.309 / 0.276 | 0.283 | 1.09 | 0.117 | 0.511 | 5.0 / 0.25 | 0.0 | 0.0 | 227 / 0 |
| Naive async s=10 d=10 | 77.5 | 132.6 | 6.63 | 0.746 / 0.665 | 0.290 | 2.57 | 0.675 | 0.687 | 10.0 / 0.50 | 0.0 | 0.0 | 211 / 0 |
| RTC (full) s=10 d=10 | 72.5 | 136.3 | 6.81 | 0.603 / 0.488 | 0.287 | 2.10 | 0.399 | 0.671 | 10.0 / 0.50 | 0.0 | 0.0 | 221 / 211 |
| RTC (LeRobot) s=10 d=10 | 62.5 | 118.3 | 5.92 | 0.371 / 0.318 | 0.281 | 1.32 | 0.131 | 0.594 | 10.0 / 0.50 | 0.0 | 0.0 | 236 / 0 |

## Paired outcomes

| d | Comparison | Pairs | SR % (from → to) | Δ pts | 95% CI (task bootstrap) | Only-to / only-from succeeds | McNemar p | Holm p |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | Naive async s=10 d=5 → RTC (full) s=10 d=5 | 40 | 77.5 → 80.0 | +2.5 | [-7.5, +15.0] | 2 / 1 | 1.000 | 1.000 |
| 5 | Naive async s=10 d=5 → RTC (LeRobot) s=10 d=5 | 40 | 77.5 → 70.0 | -7.5 | [-22.5, +0.0] | 1 / 4 | 0.375 | 1.000 |
| 10 | Naive async s=10 d=10 → RTC (full) s=10 d=10 | 40 | 77.5 → 72.5 | -5.0 | [-15.0, +0.0] | 2 / 4 | 0.688 | 1.000 |
| 10 | Naive async s=10 d=10 → RTC (LeRobot) s=10 d=10 | 40 | 77.5 → 62.5 | -15.0 | [-30.0, +0.0] | 1 / 7 | 0.070 | 0.281 |
