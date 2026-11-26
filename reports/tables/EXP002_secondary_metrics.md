| Method | Successes | Failures | Timeouts | Steps/Ep | Calls/Ep | Generated/Ep | Executed/Ep | Unused/Ep | Action Util. | Calls/100 Steps | Inference/Step | Inference/Successful Ep | Inference/Success |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base-S50 | 245 | 155 | 155 | 227.2 | 5.0 | 249 | 227.2 | 21.4 | 91.4% | 2.19 | 10.2 ms | 1.58 s | 3.80 s |
| Base-S25 | 303 | 97 | 97 | 200.8 | 8.5 | 424 | 200.8 | 223.5 | 47.3% | 4.23 | 20.1 ms | 3.07 s | 5.34 s |
| Base-S10 | 324 | 76 | 76 | 193.4 | 19.7 | 985 | 193.4 | 791.3 | 19.6% | 10.18 | 49.1 ms | 7.46 s | 11.72 s |

Inference/Successful Ep = mean total chunk-inference time over successful episodes only. Inference/Success = total inference time of all 400 episodes / number of successes (cost per success).
