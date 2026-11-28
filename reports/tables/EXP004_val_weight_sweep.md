## Guidance-weight sweep (validation init states 42–49 × 2 = 16 episodes per task)

| Arm | Spatial | Object | Goal | Long | Pooled (95% CI) | Q̄ chunk mean | Chunks with Q̄ > 1 | Ensemble std | First-chunk ‖Δa‖ vs base | ‖ĝ‖ / ‖v‖ | Tweedie Q̄ gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base s=25 | 87.5 | 100.0 | 93.8 | 50.0 | 82.8 [72, 90] | 0.474 | 1.7% | 0.032 | 0.00 | N/A / N/A | N/A |
| QGF w=0.05 | 81.2 | 100.0 | 100.0 | 56.2 | 84.4 [74, 91] | 0.507 | 6.0% | 0.027 | 0.08 | 1.3 / 25.7 | 0.030 |
| QGF w=0.1 | 81.2 | 100.0 | 93.8 | 56.2 | 82.8 [72, 90] | 0.530 | 9.2% | 0.024 | 0.15 | 2.6 / 25.7 | 0.049 |
| QGF w=0.25 | 62.5 | 62.5 | 50.0 | 43.8 | 54.7 [43, 66] | 0.539 | 11.7% | 0.033 | 0.37 | 6.5 / 25.9 | 0.115 |
| QGF w=0.5 | 68.8 | 6.2 | 0.0 | 18.8 | 23.4 [15, 35] | 0.639 | 10.6% | 0.049 | 0.77 | 13.6 / 27.2 | 0.248 |
| QGF w=1 | 50.0 | 0.0 | 6.2 | 0.0 | 14.1 [8, 25] | 0.827 | 10.7% | 0.061 | 1.79 | 32.5 / 32.5 | 0.494 |
| QGF w=2 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 [0, 6] | 0.919 | 13.2% | 0.062 | 4.41 | 85.0 / 42.5 | 0.673 |
| QGF w=4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 [0, 6] | 0.964 | 30.9% | 0.060 | 11.13 | 218.1 / 54.5 | 0.742 |

Selection: {"rule": "max pooled validation successes over the 4 tasks; ties -> smaller w (protocol \u00a79)", "selected_weight": 0.05, "selected_arm": "qgf_s25_w005", "pooled_successes": 54, "pooled_episodes": 64, "base_pooled_successes": 53, "per_task_best_weight_not_used": {"libero_spatial": 0.05, "libero_object": 0.05, "libero_goal": 0.05, "libero_10": 0.05}}
