## Candidate-action test (validation init states; first chunk varied, base policy afterwards)

| Task | States × candidates | SR (all candidates) | SR (argmax-Q̄ candidate per state) | States with mixed outcomes | Within-state Spearman(Q̄, success) | Within-state AUROC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Spatial | 8 × 8 | 93.8 | 87.5 | 2 | 0.25 | 0.61 |
| Object | 8 × 8 | 98.4 | 100.0 | 1 | 0.58 | 0.75 |
| Goal | 8 × 8 | 92.2 | 100.0 | 2 | -0.07 | 0.48 |
| Long | 8 × 8 | 48.4 | 50.0 | 3 | -0.10 | 0.46 |
