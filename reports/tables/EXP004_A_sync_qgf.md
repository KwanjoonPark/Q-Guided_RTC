## Success rate (%, 95% Wilson CI; 10 test episodes per task, init states 0–9, seed 42)

| Arm | Spatial | Object | Goal | Long | All |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base s=25 | 80.0 [49, 94] | 80.0 [49, 94] | 100.0 [72, 100] | 40.0 [17, 69] | 75.0 [60, 86] |
| QGF w=0 | 80.0 [49, 94] | 80.0 [49, 94] | 100.0 [72, 100] | 40.0 [17, 69] | 75.0 [60, 86] |
| QGF w=0.05 | 90.0 [60, 98] | 80.0 [49, 94] | 90.0 [60, 98] | 50.0 [24, 76] | 77.5 [62, 88] |

## Paired episode outcomes

| Comparison | Pairs | SR % (from → to) | Δ pts | 95% CI (task bootstrap) | Only-to / only-from succeeds | McNemar p | Holm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base s=25 → QGF w=0.05 | 40 | 75.0 → 77.5 | +2.5 | [-5.0, +10.0] | 2 / 1 | 1.000 | 1.000 |
| Base s=25 → QGF w=0 | 40 | 75.0 → 75.0 | +0.0 | [+0.0, +0.0] | 0 / 0 | 1.000 | 1.000 |

## Critic diagnostics (same first state and noise across arms)

| Comparison | Pairs | First-chunk Q̄ gain mean / median | Frac. Q̄ higher | First-chunk action deviation ‖Δa‖ | Mean ensemble std (from → to) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base s=25 → QGF w=0.05 | 40 | +0.046 / +0.036 | 1.00 | 0.075 | 0.0316 → 0.0287 |
| Base s=25 → QGF w=0 | 40 | +0.000 / +0.000 | 0.00 | 0.000 | 0.0316 → 0.0316 |

## Cost and guidance statistics (rollouts; 2 jobs per GPU, latency from the benchmark is authoritative)

| Arm | Success step | Chunk latency mean / p95 (ms) | Calls / ep | Inference / ep (s) | GPU peak (GB) | Critic calls / ep | Critic ms / chunk | ‖ĝ‖ | ‖v‖ | Q̄ chunk mean | ∇Q̄² on never-executed indices | Non-finite steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base s=25 | 136.9 | 536 / 622 | 8.8 | 4.75 | 1.13 | N/A | N/A | N/A | N/A | 0.425 | N/A | 0 |
| QGF w=0 | 136.8 | 642 / 731 | 8.8 | 5.87 | 1.14 | 88 | 48.9 | 0.0 | 25.7 | 0.425 | 0.00 | 0 |
| QGF w=0.05 | 148.4 | 633 / 727 | 8.8 | 5.78 | 1.14 | 88 | 47.5 | 1.3 | 25.7 | 0.458 | 0.00 | 0 |

## Paired success step

| Comparison | Common successes | Steps (from → to) | Δ mean [95% CI] | Wilcoxon p |
| --- | ---: | ---: | ---: | ---: |
| Base s=25 → QGF w=0 | 30 | 136.9 → 136.8 | -0.2 [-0.3, +0.0] | 0.5 |
| Base s=25 → QGF w=0.05 | 29 | 137.1 → 136.4 | -0.8 [-1.4, -0.1] | 0.0382 |

## Equivalence checks (w = 0 must be the base policy)

| Comparison | Episodes | Same success | Same steps | Same first chunk | All chunks + actions bitwise | Divergences |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Base s=25 (EXP002) → Base s=25 | 40 | 40 | 38 | 40 | N/A (EXP002 stored no chunks) | – |
| Base s=25 → QGF w=0 | 40 | 40 | 38 | 40 | 35 | libero_goal/0/5 chunk 2 (step 50, actions identical before: True); libero_goal/0/7 chunk 3 (step 75, actions identical before: True); libero_goal/0/9 chunk 2 (step 50, actions identical before: True); libero_spatial/0/0 chunk 2 (step 50, actions identical before: True); libero_spatial/0/8 chunk 3 (step 75, actions identical before: True) |

## Controlled latency benchmark (`/home/reallab/parkkwanjoon/Q-guided_RTC/outputs/EXP004/libero/latency_benchmark/seed_42/run_20261128-164829_A_577d0f`)

| Variant | Chunk latency mean / median / p95 (ms) | Overhead vs base | NFE / chunk | VJP / chunk | GPU peak (GB) | d at 20 Hz mean / p95 | p95 d ≤ min(s, H−s) | Frozen / overlap err. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base (inference_mode) | 482 / 473 / 526 | +0 (1.00×) | 10 | 0 | 1.189 | 10 / 11 | yes | 2.922 / 2.956 |
| Base (no_grad) | 519 / 514 / 563 | +38 (1.08×) | 10 | 0 | 1.189 | 11 / 12 | yes | 2.922 / 2.956 |
| QGF (critic gradient) | 579 / 572 / 634 | +97 (1.20×) | 10 | 0 | 1.144 | 12 / 13 | yes | 2.922 / 2.948 |
