## Equivalence checks (libero_spatial task 0, 10 episodes)

| Comparison | Episodes | Same success | Same steps | Same init obs | Same first chunk | All chunks + actions bitwise | Divergences |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Sync (EXP002) s=25 → Sync s=25 | 10 | 10 | 10 | 10 | 10 | N/A (EXP002 stored no chunks) | – |
| Sync s=25 → Naive async s=25 d=0 | 10 | 10 | 9 | 10 | 10 | 9 | libero_spatial/0/0: chunk 2 at step 50 (max abs. diff 0.033, executed actions identical before: True) |
| Naive async s=25 d=5 → RTC disabled s=25 d=5 | 10 | 10 | 9 | 10 | 10 | 9 | libero_spatial/0/4: chunk 1 at step 25 (max abs. diff 0.016, executed actions identical before: True) |

## All Experiment A arms

| Method | SR % | Success step | Sim. success time (s) | Boundary jump (7-D / arm) | Within-chunk step | Jump ratio | Frozen-prefix err. | Overlap err. | Obs→action (steps / s) | Hold steps / ep | Waiting ratio % | NFE / VJP per ep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sync (EXP002) s=25 | 80.0 | 78.0 | 3.90 | N/A / N/A | N/A | N/A | N/A | N/A | N/A / N/A | N/A | N/A | 55 / N/A |
| Sync s=25 | 80.0 | 78.0 | 3.90 | 1.055 / 1.046 | 0.464 | 2.27 | N/A | 0.928 | 0.0 / 0.00 | 0.0 | 0.0 | 55 / 0 |
| Naive async s=25 d=0 | 80.0 | 78.1 | 3.91 | 1.054 / 1.046 | 0.464 | 2.27 | N/A | 0.928 | 0.0 / 0.00 | 0.0 | 0.0 | 55 / 0 |
| Naive async s=25 d=5 | 90.0 | 77.3 | 3.87 | 0.954 / 0.938 | 0.472 | 2.02 | 0.946 | 1.009 | 5.0 / 0.25 | 0.0 | 0.0 | 47 / 0 |
| RTC disabled s=25 d=5 | 90.0 | 77.2 | 3.86 | 0.953 / 0.936 | 0.472 | 2.02 | 0.902 | 1.016 | 5.0 / 0.25 | 0.0 | 0.0 | 46 / 0 |
| Delayed sync s=25 d=10 | 90.0 | 108.3 | 5.42 | 0.923 / 0.923 | 0.473 | 1.95 | N/A | 0.838 | 10.0 / 0.50 | 34.0 | 27.1 | 44 / 0 |
| Naive async s=25 d=10 | 70.0 | 82.9 | 4.14 | 1.605 / 1.522 | 0.462 | 3.47 | 1.383 | 1.461 | 10.0 / 0.50 | 0.0 | 0.0 | 64 / 0 |
| RTC (full) s=25 d=10 | 80.0 | 79.6 | 3.98 | 0.910 / 0.805 | 0.466 | 1.96 | 0.668 | 1.020 | 10.0 / 0.50 | 0.0 | 0.0 | 56 / 46 |
| RTC (LeRobot) s=25 d=10 | 90.0 | 81.3 | 4.07 | 0.448 / 0.427 | 0.468 | 0.96 | 0.142 | 0.642 | 10.0 / 0.50 | 0.0 | 0.0 | 48 / 0 |
