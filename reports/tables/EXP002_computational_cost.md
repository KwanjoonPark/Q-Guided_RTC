| Method | Mean Latency | P95 Latency | Policy Calls/Episode | Inference Time/Episode | Episode Duration |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base-S50 | 467.5 ms | 509.0 ms | 5.0 | 2.33 s | 12.4 s |
| Base-S25 | 476.2 ms | 517.3 ms | 8.5 | 4.04 s | 13.2 s |
| Base-S10 | 482.0 ms | 522.8 ms | 19.7 | 9.50 s | 18.5 s |

Latency = steady-state chunk inference (`_get_action_chunk`, CUDA-synchronised, first chunk of each job excluded). Episode duration = synchronous wall clock of one rollout (reset + simulation + inference; episode 0 of each task also renders video) -- not a physical-robot execution time.
