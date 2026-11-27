## Real-time metrics, s = 25, d = 10 (fixed delay: no deadline misses / underflow by construction)

| Method | SR % | Success step | Sim. success time (s) | Boundary jump (7-D / arm) | Within-chunk step | Jump ratio | Frozen-prefix err. | Overlap err. | Obs→action (steps / s) | Hold steps / ep | Waiting ratio % | NFE / VJP per ep |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sync (EXP002) s=25 | 75.8 | 149.6 | 7.48 | N/A / N/A | N/A | N/A | N/A | N/A | N/A / N/A | N/A | N/A | 85 / N/A |
| Delayed sync s=25 d=10 | 71.2 | 198.3 | 9.91 | 0.804 / 0.733 | 0.287 | 2.80 | N/A | 0.801 | 10.0 / 0.50 | 65.9 | 27.1 | 77 / 0 |
| Naive async s=25 d=10 | 59.8 | 135.3 | 6.77 | 1.168 / 1.019 | 0.278 | 4.21 | 1.054 | 1.117 | 10.0 / 0.50 | 0.0 | 0.0 | 97 / 0 |
| RTC (full) s=25 d=10 | 60.5 | 139.6 | 6.98 | 0.871 / 0.675 | 0.276 | 3.15 | 0.653 | 1.032 | 10.0 / 0.50 | 0.0 | 0.0 | 97 / 87 |
| RTC (LeRobot) s=25 d=10 | 59.2 | 137.0 | 6.85 | 0.350 / 0.299 | 0.280 | 1.25 | 0.148 | 0.767 | 10.0 / 0.50 | 0.0 | 0.0 | 97 / 0 |
