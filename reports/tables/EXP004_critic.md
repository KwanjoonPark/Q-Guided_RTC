## Critic validation (held-out init states 42–49; Q: `/home/reallab/parkkwanjoon/Q-guided_RTC/checkpoints/EXP004/critics/run_20261128-135658_critic_fa1dec`, V control: `/home/reallab/parkkwanjoon/Q-guided_RTC/checkpoints/EXP004/critics/run_20261128-135658_critic-v_8f8e4b`)

| Task | Model | Val eps (succ.) | TD train / val | Spearman Q–MC | MAE | Calib. err. | AUROC first / all (train all) | Ens. std | ‖∇ₐQ̄‖ mean / p90 | FD rel. err | Shuffled-action Q̄: within/across, frac. lower |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Spatial | Q(s,a) | 16 (14) | 0.0000 / 0.0437 | 0.75 | 0.155 | 0.085 | 0.68 / 0.79 (1.00) | 0.0434 | 0.148 / 0.271 | 7.8e-02 | 0.88, 0.51 |
| Spatial | V(s) control | 16 (14) | 0.0000 / 0.0271 | 0.81 | 0.122 | 0.086 | 0.61 / 0.84 (1.00) | 0.0330 | 0.000 / 0.000 | N/A | N/A, N/A |
| Object | Q(s,a) | 16 (16) | 0.0000 / 0.0029 | 0.96 | 0.031 | 0.028 | N/A / N/A (1.00) | 0.0195 | 0.125 / 0.277 | 8.5e-04 | 0.87, 0.53 |
| Object | V(s) control | 16 (16) | 0.0002 / 0.0076 | 0.96 | 0.024 | 0.022 | N/A / N/A (1.00) | 0.0107 | 0.000 / 0.000 | N/A | N/A, N/A |
| Goal | Q(s,a) | 16 (13) | 0.0000 / 0.0199 | 0.78 | 0.130 | 0.074 | 0.26 / 0.82 (1.00) | 0.0375 | 0.109 / 0.182 | 3.9e-03 | 0.58, 0.56 |
| Goal | V(s) control | 16 (13) | 0.0000 / 0.0301 | 0.80 | 0.116 | 0.047 | 0.90 / 0.86 (1.00) | 0.0389 | 0.000 / 0.000 | N/A | N/A, N/A |
| Long | Q(s,a) | 16 (9) | 0.0000 / 0.0114 | 0.69 | 0.073 | 0.015 | 0.54 / 0.84 (1.00) | 0.0315 | 0.134 / 0.281 | 5.7e-04 | 0.53, 0.52 |
| Long | V(s) control | 16 (9) | 0.0001 / 0.0091 | 0.73 | 0.065 | 0.023 | 0.83 / 0.88 (0.99) | 0.0281 | 0.000 / 0.000 | N/A | N/A, N/A |
