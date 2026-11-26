| Comparison | Improved Episodes | Regressed Episodes | Unchanged Episodes | SR Change (task-bootstrap 95% CI) | McNemar p | Holm p | Tasks +/−/= |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base-S50 → Base-S25 | 88 | 30 | 282 | +14.5 pts (+8.8, +20.0) | 8.55e-08 | 1.71e-07 | 25/7/8 |
| Base-S50 → Base-S10 | 100 | 21 | 279 | +19.8 pts (+14.0, +25.8) | 1.61e-13 | 4.82e-13 | 31/4/5 |
| Base-S25 → Base-S10 | 51 | 30 | 319 | +5.3 pts (+1.0, +10.0) | 0.0257 | 0.0257 | 16/8/16 |

Paired by episode (same task, initial state, env seed and sampling seed). Improved = fails with the larger horizon, succeeds with the smaller one. CI: 10,000 bootstrap resamples of the 40 tasks (keeps within-task correlation). McNemar: exact two-sided test on discordant pairs; Holm: adjusted over the three comparisons.
