## Measured-delay rollouts (s = 25, task 0 of each suite, 40 episodes per arm; 3 jobs ran concurrently, one per GPU). Not comparable with fixed-delay results.

| Method | SR % | Success step | Sim. success time (s) | Boundary jump (7-D / arm) | Within-chunk step | Jump ratio | Frozen-prefix err. | Overlap err. | Obs→action (steps / s) | Hold steps / ep | Waiting ratio % | NFE / VJP per ep | d actual mean / max | Deadline miss % | Underflow steps / ep | Rollout latency mean / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sync (EXP002) s=25 | 75.0 | 136.9 | 6.84 | N/A / N/A | N/A | N/A | N/A | N/A | N/A / N/A | N/A | N/A | 88 / N/A | N/A / N/A | N/A | N/A | 474 / 518 |
| Naive async s=25 measured d | 57.5 | 112.4 | 5.62 | 1.475 / 1.289 | 0.307 | 4.80 | 1.314 | 1.505 | 10.4 / 0.52 | 0.0 | 0.0 | 102 / 0 | 10.4 / 13 | N/A | 0.0 | 494 / 557 |
| RTC (full) s=25 measured d | 50.0 | 128.3 | 6.42 | 1.642 / 1.399 | 0.295 | 5.57 | 0.985 | 0.963 | 26.1 / 1.31 | 18.7 | 7.0 | 107 / 97 | 26.1 / 31 | 86.0 | 18.7 | 1218 / 1394 |
| RTC (LeRobot) s=25 measured d | 60.0 | 117.5 | 5.88 | 0.388 / 0.317 | 0.306 | 1.27 | 0.168 | 0.909 | 11.7 / 0.58 | 0.0 | 0.0 | 100 / 0 | 11.7 / 14 | 21.4 | 0.0 | 552 / 627 |
