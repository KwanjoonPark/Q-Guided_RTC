## Critic data: synchronous s = 25 rollouts of the frozen policy (100 per task)

| Task | Split | Episodes | Success / failure (timeout) | SR % | Transitions | Init states | Mean steps |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spatial | train | 84 | 81 / 3 (3) | 96 | 352 | 32 | 87 |
| Spatial | val | 16 | 14 / 2 (2) | 88 | 77 | 8 | 103 |
| Spatial | all | 100 | 95 / 5 (5) | 95 | 429 | 40 | 89 |
| Object | train | 84 | 78 / 6 (6) | 93 | 554 | 32 | 154 |
| Object | val | 16 | 16 / 0 (0) | 100 | 96 | 8 | 138 |
| Object | all | 100 | 94 / 6 (6) | 94 | 650 | 40 | 152 |
| Goal | train | 84 | 79 / 5 (5) | 94 | 507 | 32 | 139 |
| Goal | val | 16 | 13 / 3 (3) | 81 | 105 | 8 | 156 |
| Goal | all | 100 | 92 / 8 (8) | 92 | 612 | 40 | 142 |
| Long | train | 84 | 44 / 40 (40) | 52 | 1381 | 32 | 402 |
| Long | val | 16 | 9 / 7 (7) | 56 | 264 | 8 | 403 |
| Long | all | 100 | 53 / 47 (47) | 53 | 1645 | 40 | 403 |
