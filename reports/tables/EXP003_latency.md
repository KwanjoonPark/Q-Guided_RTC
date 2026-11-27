## Controlled latency benchmark (`/home/reallab/parkkwanjoon/Q-guided_RTC/outputs/EXP003/libero/latency_benchmark/seed_42/run_20261127-182606_E_452221`)

Same process, GPU, checkpoint, precision (torch.bfloat16), inputs, noise and previous chunk for every variant; 5 warm-up calls; s = 25, d = 10.

| Variant | Chunk latency mean / median / p95 (ms) | Overhead vs base | NFE / chunk | VJP / chunk | GPU peak (GB) | d at 20 Hz mean / p95 | p95 d ≤ min(s, H−s) | Frozen / overlap err. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base (inference_mode) | 481 / 470 / 537 | +0 (1.00×) | 10 | 0 | 1.100 | 10 / 11 | yes | 2.922 / 2.956 |
| Base (no_grad) | 521 / 516 / 562 | +40 (1.08×) | 10 | 0 | 1.100 | 11 / 12 | yes | 2.922 / 2.956 |
| RTC (LeRobot, no Jacobian) | 534 / 523 / 600 | +53 (1.11×) | 10 | 0 | 1.100 | 11 / 13 | yes | 0.332 / 1.868 |
| RTC (full VJP) | 1149 / 1143 / 1261 | +668 (2.39×) | 10 | 10 | 1.100 | 23 / 26 | no | 1.326 / 2.622 |
