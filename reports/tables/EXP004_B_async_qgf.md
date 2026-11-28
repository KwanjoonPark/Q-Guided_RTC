## Success rate (%, 95% Wilson CI; 10 test episodes per task, init states 0–9, seed 42)

| Arm | Spatial | Object | Goal | Long | All |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive async d=10 | 70.0 [40, 89] | 60.0 [31, 83] | 100.0 [72, 100] | 10.0 [2, 40] | 60.0 [45, 74] |
| Naive async d=10 + QGF w=0.05 | 80.0 [49, 94] | 50.0 [24, 76] | 100.0 [72, 100] | 20.0 [6, 51] | 62.5 [47, 76] |

## Paired episode outcomes

| Comparison | Pairs | SR % (from → to) | Δ pts | 95% CI (task bootstrap) | Only-to / only-from succeeds | McNemar p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive async d=10 → Naive async d=10 + QGF w=0.05 | 40 | 60.0 → 62.5 | +2.5 | [-5.0, +10.0] | 2 / 1 | 1.000 | 1.000 |

## Critic diagnostics (same first state and noise across arms)

| Comparison | Pairs | First-chunk Q̄ gain mean / median | Frac. Q̄ higher | First-chunk action deviation ‖Δa‖ | Mean ensemble std (from → to) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive async d=10 → Naive async d=10 + QGF w=0.05 | 40 | +0.046 / +0.036 | 1.00 | 0.075 | 0.0338 → 0.0296 |

## Cost and guidance statistics (rollouts; 2 jobs per GPU, latency from the benchmark is authoritative)

| Arm | Success step | Chunk latency mean / p95 (ms) | Calls / ep | Inference / ep (s) | GPU peak (GB) | Critic calls / ep | Critic ms / chunk | ‖ĝ‖ | ‖v‖ | Q̄ chunk mean | ∇Q̄² on never-executed indices | Non-finite steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive async d=10 | 119.7 | 532 / 621 | 10.0 | 5.35 | 1.13 | N/A | N/A | N/A | N/A | 0.395 | N/A | 0 |
| Naive async d=10 + QGF w=0.05 | 124.4 | 639 / 748 | 9.7 | 6.43 | 1.14 | 97 | 48.7 | 1.3 | 25.7 | 0.453 | 0.44 | 0 |

## Paired success step

| Comparison | Common successes | Steps (from → to) | Δ mean [95% CI] | Wilcoxon p |
| --- | ---: | ---: | ---: | ---: |
| Naive async d=10 → Naive async d=10 + QGF w=0.05 | 23 | 119.5 → 118.9 | -0.7 [-0.9, +0.3] | 0.24 |
