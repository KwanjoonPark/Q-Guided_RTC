# References

Verified 2026-11-26 against arxiv.org (abs page + `arxiv.org/bibtex/<id>`) and, where they exist, the official
code repositories / project pages. BibTeX: `bibliography.bib` (verbatim from arXiv).

PDFs under `papers/` are local copies downloaded from arxiv.org for reading. They are git-ignored
(`*.pdf`) because arXiv licences do not all permit redistribution; re-download with `curl -L https://arxiv.org/pdf/<id>`.

| Role | Paper | Authors | arXiv | Venue | Code | Local PDF |
|---|---|---|---|---|---|---|
| Policy | SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics | Shukor, Aubakirova, Capuano, Kooijmans, Palma, Zouitine, Aractingi, Pascal, Russi, Marafioti, Alibert, Cord, Wolf, Cadene | [2506.01844](https://arxiv.org/abs/2506.01844) | – (arXiv) | [huggingface/lerobot](https://github.com/huggingface/lerobot) | `papers/policies/shukor2025_smolvla.pdf` |
| Benchmark | LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning | Liu, Zhu, Gao, Feng, Liu, Zhu, Stone | [2306.03310](https://arxiv.org/abs/2306.03310) | NeurIPS 2023 Datasets & Benchmarks | [Lifelong-Robot-Learning/LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | `papers/benchmarks/liu2023_libero.pdf` |
| Benchmark | LIBERO-Plus: In-depth Robustness Analysis of Vision-Language-Action Models | Fei, Wang, Shi, Dai, Cai, Qian, Ji, He, Zhang, Fei, Fu, Gong, Qiu | [2510.13626](https://arxiv.org/abs/2510.13626) | – (arXiv) | [sylvestf/LIBERO-plus](https://github.com/sylvestf/LIBERO-plus) | `papers/benchmarks/fei2025_liberoplus.pdf` |
| Core (RTC) | Real-Time Execution of Action Chunking Flow Policies | Black, Galliker, Levine | [2506.07339](https://arxiv.org/abs/2506.07339) | NeurIPS 2025 | [Physical-Intelligence/real-time-chunking-kinetix](https://github.com/Physical-Intelligence/real-time-chunking-kinetix) (Kinetix sim) | `papers/core/black2025_rtc.pdf` |
| Core (QGF) | Test-Time Gradient Guidance of Flow Policies in Reinforcement Learning | Zhou, Peng, Xu, Li, Springenberg, Frans, Levine | [2606.11087](https://arxiv.org/abs/2606.11087) | – (arXiv) | [zhouzypaul/qgf](https://github.com/zhouzypaul/qgf) | `papers/core/zhou2026_qgf.pdf` |
| Core (AGF) | Adjoint Guidance Flow: Amortized Critic Guidance for VLA Policies | Kim, Jun, Choi, Kim, Jin, Park, Park, Kim, Ye | [2609.34944](https://arxiv.org/abs/2609.34944) | – (arXiv preprint) | [jeongsol-kim/agf](https://github.com/jeongsol-kim/agf), released after this table was first written; used at `09ed9a9` in EXP008–EXP011 ([project page](https://jeongsol-kim.github.io/agf/project_page/)) | `papers/core/kim2026_agf.pdf` |
| Related (critic) | QPILOTS: Efficient Test-Time Q-Steering for Flow Policies | Ruan, Cao, Burger, Pesaranghader, Kamali, Kim, Vijaykumar, Aspuru-Guzik, Gilitschenski, Rhinehart | [2606.14801](https://arxiv.org/abs/2606.14801) | – (arXiv) | – | `papers/related_work/ruan2026_qpilots.pdf` |

## Notes relevant to the study

- **LIBERO+ vs LIBERO-PRO.** "LIBERO+" in this project means LIBERO-Plus (2510.13626). The AGF paper evaluates on
  *LIBERO-Pro* (LIBERO-PRO, arXiv 2510.03827), a different benchmark. AGF numbers on LIBERO-Pro are therefore not
  directly comparable with our LIBERO-Plus results.
- **LeRobot already integrates both.** LeRobot v0.7.0 ships a LIBERO-Plus env (`--env.type=libero_plus`,
  `docs/source/libero_plus.mdx`) and an official checkpoint `lerobot/smolvla_libero_plus`
  (revision `bb424c8a430f483a7e9aafb24a1a47f5c951eae5` pinned in `benchmarks/benchmarks.yaml`). Not set up in Phase 0.
- **RTC in LeRobot.** LeRobot v0.7.0 contains an RTC implementation for SmolVLA (`lerobot/policies/rtc/`), see
  `docs/architecture.md`. The `rtc_config` of `lerobot/smolvla_libero` is `null` (RTC off).
- **AGF has a workshop version** ("Adjoint Guidance Flow for Efficient Critic-Guided Vision-Language-Action Models",
  Kim, Kim, Ye; NeurIPS 2026 workshop poster, neurips.cc/virtual/2026/164356) with different speed-up figures.
- Related work seen while verifying (not yet read or verified in depth): Q-learning with Adjoint Matching
  (arXiv 2601.14234); Guided Action Flow: Value-Guided Sampling for Frozen VLA Policies (arXiv 2607.02092) --
  reportedly guides a frozen SmolVLA with a critic, so it may be close prior work for E2/E3.
- **Critic training in QGF and AGF** (input, chunk-level Q, data, reward, shared critic, validity under RTC):
  `notes/critic_training_qgf_agf.md` (2026-11-28, written before Phase 2).
- Already in the workspace (outside this repo): `../paper/` holds the RTC, QGF (v1) and AGF PDFs; `../qgf/` and
  `../real-time-chunking-kinetix-main/` hold the reference implementations of QGF and RTC, and
  `../third_party/reference_impl/agf` the official AGF code (see `dependencies.lock.yaml`).
- Which part of which paper this project relies on, where the released code differs from the paper, and what is
  flagged as unread: `docs/handoff.md` §15 (written 2026-12-03). `bibliography.bib` has no entry for QPILOTS yet.
