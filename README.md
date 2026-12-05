# Q-guided RTC

Research code for testing whether **Real-Time Chunking (RTC)** and **critic guidance (QGF, AGF)** can be combined
in a flow-matching Vision-Language-Action policy. The base policy is **SmolVLA**. Evaluation is on **LIBERO** and
later **LIBERO-Plus**, followed by real-robot validation on an SO-101 arm.

| ID | Method | Status |
|---|---|---|
| E0 | SmolVLA (base policy) | full LIBERO baseline at s = 50 / 25 / 10 done (EXP002), with measured-latency waiting (EXP005, EXP006) |
| E1 | SmolVLA + RTC | simulated-delay LIBERO evaluation done (EXP003); measured-latency horizon sweep vs naive async (EXP007) |
| E2 | SmolVLA + QGF | 4-task critic + QGF validation done (EXP004); official QGF on the official base policy, 40 tasks in our pipeline (EXP009); under real delay without RTC (EXP010): not significantly different with delayed sync, significantly worse with naive async at s = 10 |
| E3 | SmolVLA + RTC + QGF | official QGF + RTC-Identity on the official base policy, measured latency, simple sum and delay-aligned hard mask (EXP010): not better than RTC alone, significantly worse at s = 25 with the plain sum; significantly better than naive async + QGF |
| E4 | SmolVLA + AGF | official code and checkpoints audited and reproduced on 4 tasks with their own base policy (EXP008); official AGF M=4 on that policy, 40 tasks in our pipeline (EXP009); not yet on our checkpoint |
| E5 | SmolVLA + RTC + AGF | official AGF M=4 + RTC-Identity on the official base policy, measured latency, simple sum and delay-aligned hard mask (EXP010): no significant difference to RTC alone; significantly better than naive async + AGF M=4 |

**Continuing on another machine or in a new session: read `docs/handoff.md` first** (what is not in this
repository, weights, the state of every experiment, which results depend on the hardware, what is running).

References and BibTeX: `references/README.md`.

## Workspace layout

```text
Q-guided_RTC/                       workspace ($QRTC_WORKSPACE)
├── q-guided_rtc/                   this git repository: code, configs, docs ($QRTC_REPO)
│   ├── configs/{policy,benchmark,method,training,experiment}/
│   ├── src/qguided_rtc/            our package (evaluation/, utils/; other subpackages reserved)
│   ├── scripts/{setup,training,evaluation,analysis,experiments}/
│   ├── experiments/                registry.yaml + one README per experiment ID
│   ├── docs/                       architecture, protocol, environment, decisions, known issues, log
│   ├── references/                 bibliography + local paper PDFs (PDFs git-ignored)
│   ├── tests/{unit,smoke,integration}/
│   └── reports/{tables,figures,weekly}/
├── third_party/dependencies/lerobot/   huggingface/lerobot @ v0.7.0, unmodified
├── third_party/reference_impl/agf/     official AGF code @ 09ed9a9, unmodified (imported by the official QGF / AGF guidance)
├── data/  checkpoints/  outputs/  scratch/   (checkpoints/agf_official: the official critics and AGF networks)
├── qgf/  real-time-chunking-kinetix-main/  paper/   pre-existing reference code and papers
```

Rules for changing this repository: `AGENTS.md` (also loaded by `CLAUDE.md`).

## Installation

Requirements: Linux x86_64, an NVIDIA GPU + driver with EGL (`libEGL_nvidia`), `git`, and
[uv](https://docs.astral.sh/uv/). No `sudo` and no system CUDA toolkit are needed.

```bash
cd Q-guided_RTC/q-guided_rtc
bash scripts/setup/setup_environment.sh     # re-runnable; pins in dependencies.lock.yaml
bash scripts/setup/verify_environment.sh    # add --smoke for the GPU smoke tests
```

The setup clones LeRobot v0.7.0 into `../third_party/dependencies/lerobot` and the official AGF code into
`../third_party/reference_impl/agf` (or verifies existing clones), creates `.venv` from `uv.lock` (torch 2.14.1+cu126
for the V100; see `docs/decisions.md`), writes the hf-libero config and caches both SmolVLA checkpoints and the LIBERO
assets. The official AGF critics and guidance networks (`../checkpoints/agf_official`) are not downloaded by it and
have to be copied (`docs/handoff.md` §2). Details: `docs/environment.md`.

## Activating the environment

```bash
source scripts/setup/env.sh                 # every new shell
export CUDA_VISIBLE_DEVICES=1               # pick a free GPU (check nvidia-smi)
```

`env.sh` sets the `QRTC_*` paths, `LIBERO_CONFIG_PATH`, `MUJOCO_GL=egl` and activates `.venv`.

## Running the SmolVLA LIBERO baseline

```bash
python -m pytest tests/unit -q                       # CPU checks (seconds)
python -m pytest tests/smoke -s -q                   # GPU smoke tests 1-3 (~30 s)
python -m qguided_rtc.evaluation.libero_eval --config configs/experiment/smoke_test.yaml
python -m qguided_rtc.evaluation.libero_eval --config configs/experiment/exp000_baseline_reproduction.yaml
```

One-off changes use overrides, which are saved with the run, e.g.
`--set eval.n_episodes=3 "eval.task_ids=[1,2]"`. The runner calls LeRobot's official `lerobot-eval`
(`eval_main`) with the arguments listed in `config_resolved.yaml: lerobot_eval_command`, so every run can be
repeated with plain `lerobot-eval` too.

## Where results go

`$QRTC_OUTPUT_ROOT/<EXP>/<benchmark>/<method>/seed_<seed>/run_<timestamp>[_tag]_<id>/` (default
`Q-guided_RTC/outputs/...`), containing `config_resolved.yaml`, `metadata.json`, `summary.json`, `episodes.csv`,
`latency.csv`, `stdout.log`, `stderr.log`, LeRobot's `eval_info.json`, annotated demo videos in `videos/` (instruction on
top, VLA info top-left, task info top-right, SUCCESS/FAILURE at the end) and the raw renders in `videos_raw/`.
**All demo videos of an experiment:** `$QRTC_OUTPUT_ROOT/<EXP>/demo_videos/<run label>/<method>/<suite>/` with
`index.csv`, e.g. `outputs/EXP002/demo_videos/sweep/base_s10/libero_spatial/task0_ep0_SUCCESS.mp4`. Every episode is
rendered by default. Runs before 2026-11-27 02:05 keep raw `videos/` + annotated `demo_videos/`. Run directories are never
reused. Field definitions: `docs/experiment_protocol.md`.

## Current status (Phase 2)

- Pinned environment (LeRobot v0.7.0, hf-libero 0.1.5, torch 2.14.1+cu126) installed and verified; checkpoint
  `lerobot/smolvla_libero` @ `a24f1f38` (LIBERO-finetuned, the revision LeRobot's own LIBERO CI uses).
- EXP000 (Phase 0): smoke tests and a 3-task pilot — `experiments/EXP000_baseline_reproduction/README.md`.
- **EXP002 (Phase 0.5): full LIBERO (40 tasks × 10 episodes) at execution horizon s = 50 / 25 / 10**, paired by
  episode, 1,200 episodes, integrity-checked — `experiments/EXP002_baseline_horizon_sweep/README.md`:

  | Method | Spatial | Object | Goal | Long | Average (95% CI) | Policy calls / episode |
  |---|---:|---:|---:|---:|---:|---:|
  | Base-S50 (checkpoint default) | 62.0 | 60.0 | 70.0 | 53.0 | 61.3 (56–66) | 5.0 |
  | Base-S25 | 73.0 | 80.0 | 81.0 | 69.0 | 75.8 (71–80) | 8.5 |
  | Base-S10 | 76.0 | 91.0 | 86.0 | 71.0 | 81.0 (77–85) | 19.7 |

- **EXP003 (Phase 1): RTC in a simulated asynchronous LIBERO loop** (chunk scheduler, fixed / measured delay,
  paper-faithful RTC with full VJP and LeRobot's `RTCProcessor` as shipped), 2,640 episodes —
  `experiments/EXP003_rtc_integration/README.md`. Main benchmark (s = 25, d = 10, 40 tasks × 10 episodes):

  | Method | Spatial | Object | Goal | Long | Average (95% CI) | Boundary jump |
  |---|---:|---:|---:|---:|---:|---:|
  | Sync s = 25, no delay (EXP002) | 73.0 | 80.0 | 81.0 | 69.0 | 75.8 (71–80) | – |
  | Delayed sync (holds d steps) | 71.0 | 75.0 | 73.0 | 66.0 | 71.2 (67–75) | 0.80 |
  | Naive async | 61.0 | 66.0 | 73.0 | 39.0 | 59.8 (55–64) | 1.17 |
  | RTC (full VJP) | 61.0 | 64.0 | 73.0 | 44.0 | 60.5 (56–65) | 0.87 |
  | RTC (LeRobot `RTCProcessor`) | 61.0 | 60.0 | 73.0 | 43.0 | 59.2 (54–64) | 0.35 |

  RTC makes chunk switches smoother but does not change success at d = 10 (paired Δ vs naive +0.7 pts, 95% CI
  −1.7 to +3.3); full-VJP RTC takes 1.15 s per chunk on the V100 (2.4× base), too slow for its own delay budget.
- **EXP004 (Phase 2): task-specific chunk critic (AGF / QPILOTS recipe) + QGF on task 0 of each suite** —
  `experiments/EXP004_critic_qgf/README.md`. The critics learn time-to-success but do not rank actions (first-chunk
  AUROC 0.26–0.68, below the observation-only control on two tasks; 100 rollouts give 5–8 failures on three tasks).
  QGF at AGF's weights (0.25–4) lowers validation success (82.8 % → 0–55 %) while the critic's Q̄ rises; at the
  selected w = 0.05 the test result is 77.5 % vs 75.0 % base (2 / 1 discordant), i.e. no measurable effect; +60 ms per
  chunk. No AGF network yet. Integration points: `docs/architecture.md` §4.
- **EXP005 (Phase 0.5 supplement): EXP002's horizons with the measured inference time held in the simulator**
  (delayed sync: the robot holds with a zero end-effector delta for d = ceil(latency × 20 Hz) env steps per chunk,
  first chunk included), 40 tasks × 10 episodes × 3 horizons, paired with EXP002 —
  `experiments/EXP005_delayed_sync_measured/README.md`:

  | Method | Spatial | Object | Goal | Long | Average (95% CI) | Completion s | Hold ratio |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | Sync-S50 / S25 / S10 (EXP002) | 62 / 73 / 76 | 60 / 80 / 91 | 70 / 81 / 86 | 53 / 69 / 71 | 61.3 / 75.8 / 81.0 | 7.3 / 7.5 / 7.5 | – |
  | DelayedSync-S50 | 57.0 | 63.0 | 71.0 | 50.0 | 60.2 (55–65) | 8.8 | 18.5 % |
  | DelayedSync-S25 | 71.0 | 68.0 | 76.0 | 61.0 | 69.0 (64–73) | 10.4 | 30.7 % |
  | DelayedSync-S10 | 74.0 | 33.0 | 70.0 | 47.0 | 56.0 (51–61) | 12.8 | 51.7 % |

  With real waiting S25 is best; S10 falls from best to worst (paired −25.0 pts vs sync; about half of its lost
  episodes ran out of LIBERO's step limit, which counts holds, K32). The longer success steps are the holds:
  motion steps on common successes are unchanged (−1 to −8 on average).
- **EXP006 (Phase 0.5 supplement): EXP005 with the step limit counted in non-hold actions** (holds on top; same
  episodes, 1,200) — `experiments/EXP006_action_budget_matched/README.md`. Success S50 / S25 / S10: ideal sync
  61.3 / 75.8 / 81.0, time-constrained DS 60.2 / 69.0 / 56.0, action-budget DS 60.5 / 71.5 / 78.5 % (S10: +22.5 pts vs
  EXP005, Object 33 → 81 %; −2.5 pts vs sync, n.s.). Most of EXP005's S10 drop was the step budget; with real waiting
  the price of S10 is time: 15.5 s mean completion of successes vs 11.0 s (S25) and 8.8 s (S50).
- **EXP007 (Phase 1 supplement): naive async (s = 50 / 25 / 10) and RTC-Identity (s = 25 / 10) with the measured
  latency and EXP006's action budget**, 2,000 episodes — `experiments/EXP007_async_horizon_sweep/README.md`.
  Success: naive 13.0 / 58.0 / 63.2 %, RTC-Id – / 59.0 / 58.0 % (vs action-budget delayed sync 60.5 / 71.5 / 78.5 %).
  Async removes the waiting (completion 7.3–7.6 s, like ideal sync) but loses 12–21 pts, mostly in LIBERO-Long. RTC
  makes chunk switches as smooth as within-chunk steps without raising success. Naive S50 collapses because time
  alignment skips the first d actions after every underflow.
- **EXP008 (Phase 2 supplement): official AGF code and checkpoints — 4-task reproduction, audit, latency**, 800
  episodes — `experiments/EXP008_agf_official/README.md`. Task 0 of each suite × 50 episodes under the official
  evaluation (300 steps, s = 10, ideal sync) on the official base policy `HuggingFaceVLA/smolvla_libero`: Vanilla
  63.0 %, QGF 65.5 %, AGF M=1 62.5 %, AGF M=4 63.5 %; no paired difference is significant (about ±5.5 pts).
  That base policy is a different model from ours, so the released critics and guidance networks cannot be reused as
  they are. One AGF guidance step is 8.4× faster than the released QGF (2.6× against a vectorised critic), a whole
  chunk only 1.20× (1.03 s vs 1.24 s on a V100). Not comparable with EXP002–EXP007 (checkpoint, 300-step limit).
- **EXP009 (Phase 2): controlled benchmark of the official QGF and AGF M=4 in our pipeline**, 1,200 episodes —
  `experiments/EXP009_official_guidance_benchmark/README.md`. Official base policy, critics and M=4 guidance networks
  (frozen) × 40 tasks × 10 episodes, the same init state and seeds for every method, limits 280 / 280 / 300 / 520,
  ideal sync, Table 10 weights. Success: Vanilla 68.2 %, QGF 70.5 %, AGF M=4 70.8 %; paired +2.2 [−1.2, +6.0] and
  +2.5 [−1.5, +6.5] pts, not significant (McNemar p 0.31 / 0.29) and compatible with the paper's +3.6 pts as well as
  with zero. LIBERO-Long: 48 / 51 / 49 % at 520 steps but 40 / 35 / 40 % when cut at the official 300. Guidance is
  about 1 % of the flow velocity. Chunk latency 850 / 1,167 / 964 ms (Vanilla / QGF / AGF M=4, V100); ideal-sync
  success contains no effect of that latency.
- **EXP010 (Phase 2): real-time execution with value guidance, measured latency**, 9,200 episodes in 23 conditions —
  `experiments/EXP010_guided_realtime_execution/README.md`. Same policy, critics and guidance networks as EXP009;
  action budget; s = 10 / 25. Without guidance: ideal sync 68.2 / 64.2 %, action-budget delayed sync 63.7 / 62.0 %
  (13 s / 5 s later), naive async 38.5 / 34.8 %, RTC-Identity 42.5 / 42.5 %. With guidance no real-time mode improves
  significantly: delayed sync + QGF 65.8 / 64.2 % and + AGF M=4 64.5 / 64.8 % (not significant; QGF 4.4 s / 2.0 s
  slower), naive async + QGF 28.7 / 29.8 % (−9.8 pts at s = 10, significant) and + AGF M=4 36.2 / 32.5 %, RTC + QGF
  39.2 / 35.2 % (−7.3 pts at s = 25, significant) and + AGF M=4 42.5 / 40.8 %. RTC is 5.5–10.5 pts above naive async
  with the same guidance (significant); the RTC × value interaction is not distinguishable from zero. Delayed sync
  executes 98 % of the guided actions; naive async and RTC with the plain sum execute none after the first chunk (the
  window 0–9 lies before the chunk's start index 20–26). A hard mask with the window moved to the executed indices
  raises that to 79–89 % under RTC but not success (QGF 39.0 / 38.0 %, AGF 43.2 / 40.8 %). QGF's extra 250–350 ms
  per chunk causes underflow in naive async and RTC; whether that causes its drop is a hypothesis.
- **EXP011 (Phase 2): RTC guidance strength ablation — completed 2026-12-06** —
  `experiments/EXP011_rtc_guidance_strength_ablation/README.md`. RTC-Identity with max guidance weight β = 1, 3, 10
  at s = 10 / 25 (2,400 episodes); β = 5 is EXP010's RTC condition, EXP010's naive async the reference. β is the upper
  bound of a flow-time dependent weight (the weight in 10 / 5 / 3 / 1 of the 10 flow steps for β = 1 / 3 / 5 / 10).
  Success at β = 1 / 3 / 5 / 10: 39.0 / 41.8 / 42.5 / 42.5 % (s = 10) and 38.5 / 43.5 / 42.5 / 40.5 % (s = 25). No β
  differs significantly from β = 5, and lowering β does not raise success. The horizon effect SR(s = 10) − SR(s = 25)
  is +0.5 / −1.8 / 0.0 / +2.0 points: never different from 0 and not ordered by β. The jump at a chunk switch falls
  from β = 1 to 3 (0.65 → 0.42) and not above, although the frozen prefix is matched ever more closely: only 3–5 % of
  the executed actions lie in the frozen region. The latency level differs between rollout jobs (median
  943–1,036 ms, around the boundary between 20 and 21 delay steps), so β and latency are not separated for success.

### Multi-arm evaluation (EXP002)

```bash
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp002_baseline_horizon_sweep.yaml       # 4 GPUs, resumable
python -m qguided_rtc.analysis.horizon_sweep --config configs/experiment/exp002_baseline_horizon_sweep.yaml  # tables + figures
```

Tables: `reports/tables/EXP002_*.{md,csv}`; figures: `reports/figures/EXP002_*.{png,pdf}`.

### RTC evaluation (EXP003)

```bash
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp003_c_main.yaml --gpus 1,2,3   # also exp003_{a,b,d,e}
python -m qguided_rtc.evaluation.latency_benchmark --config configs/experiment/exp003_e_measured.yaml  # one idle GPU
python -m qguided_rtc.analysis.rtc_evaluation                                                          # A–E tables + figures
```

Tables: `reports/tables/EXP003_*`; figures: `reports/figures/EXP003_fig1–7`; demo videos:
`outputs/EXP003/demo_videos/<A–E>/<arm>/<suite>/`.

### Critic + QGF (EXP004)

```bash
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp004_collect.yaml --gpus 1,2,3        # rollouts for the critic
python -m qguided_rtc.critics.train --config configs/training/critic_exp004.yaml --tasks libero_spatial/0 ...
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp004_val_qgf.yaml --gpus 1,2,3        # weight sweep (validation)
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp004_a_sync_qgf.yaml --gpus 1,2,3     # test
python -m qguided_rtc.analysis.qgf_evaluation                                                              # tables + figures
```

### Measured-latency delayed sync (EXP005)

```bash
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp005_verify.yaml --gpus 1,2,3                 # correctness
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp005_delayed_sync_measured.yaml --gpus 1,2,3  # 1 job / GPU
python -m qguided_rtc.analysis.delayed_sync_evaluation                                                             # tables + figures
```

Tables: `reports/tables/EXP005_*`; figures: `reports/figures/EXP005_fig1–6`; demo videos:
`outputs/EXP005/demo_videos/main/<arm>/<suite>/`; comparison videos: `outputs/EXP005/comparison_videos/<name>/`.

### Action-budget-matched delayed sync (EXP006)

```bash
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp006_verify_budget.yaml --gpus 1,2,3          # correctness
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp006_verify_time_and_sync.yaml --gpus 1,2,3
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp006_action_budget_matched.yaml --gpus 0,1,2,3 # 1 job / GPU
python -m qguided_rtc.analysis.budget_matched_evaluation                                                            # tables + figures
```

Tables: `reports/tables/EXP006_*`; figures: `reports/figures/EXP006_fig1–8`; demo videos:
`outputs/EXP006/demo_videos/main/<arm>/<suite>/`; comparison videos: `outputs/EXP006/comparison_videos/<name>/`.

### Naive async / RTC-Identity with measured latency (EXP007)

```bash
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp007_verify_budget.yaml --gpus 0,1,2,3        # correctness
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp007_verify_exp003.yaml --gpus 0,1,2,3
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp007_async_horizon_sweep.yaml --gpus 0,1,2,3 # 1 job / GPU
python -m qguided_rtc.analysis.async_horizon_evaluation                                                           # tables + figures
```

Tables: `reports/tables/EXP007_*`; figures: `reports/figures/EXP007_fig1–8`; demo videos:
`outputs/EXP007/demo_videos/main/<arm>/<suite>/`; comparison videos: `outputs/EXP007/comparison_videos/<name>/`.

### Official AGF reproduction (EXP008)

```bash
python scripts/evaluation/run_exp008_official.py --config configs/external/exp008_agf_official.yaml   # official code, AGF environment, 1 method / GPU
python -m qguided_rtc.analysis.agf_official_evaluation                                               # tables + figures
```

Verification, latency and video commands: `experiments/EXP008_agf_official/README.md` ("Reproduction").
Tables: `reports/tables/EXP008_*`; figures: `reports/figures/EXP008_fig1–6`; demo videos:
`outputs/EXP008/demo_videos/official/<method>/<suite>/`; comparison videos: `outputs/EXP008/comparison_videos/official/`.

### Official QGF / AGF in our pipeline (EXP009)

```bash
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp009_verify.yaml --gpus 0,1,2,3              # 64-episode verify run
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp009_official_guidance.yaml --gpus 0,1,2,3   # 1,200 episodes, 1 job / GPU
python -m qguided_rtc.analysis.official_guidance_evaluation                                                       # gate, tables, figures
```

Pre-flight, latency benchmark and video commands: `experiments/EXP009_official_guidance_benchmark/README.md`
("Reproduction"). Tables: `reports/tables/EXP009_*`; figures: `reports/figures/EXP009_fig1–7`; demo videos:
`outputs/EXP009/demo_videos/main/<method>/<suite>/`; comparison videos: `outputs/EXP009/comparison_videos/<name>/`.

### Real-time execution with value guidance (EXP010)

```bash
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp010_phase_a.yaml --gpus 0,1,2,3   # 2,800 episodes
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp010_phase_b.yaml --gpus 0,1,2,3   # 4,800 episodes
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp010_phase_c.yaml --gpus 0,1,2,3   # 1,600 episodes
python -m qguided_rtc.analysis.guided_realtime_evaluation                                               # gates, tables, figures
```

Pre-flight, verify runs, latency benchmarks: `experiments/EXP010_guided_realtime_execution/README.md`
("Reproduction"). Tables: `reports/tables/EXP010_*`; figures: `reports/figures/EXP010_fig1–14`; demo videos:
`outputs/EXP010/demo_videos/<phase>/<condition>/<suite>/`; comparison videos: `outputs/EXP010/comparison_videos/<set>/`.

### RTC guidance strength ablation (EXP011)

```bash
bash scripts/experiments/run_exp011_verify.sh                           # pre-flight + fixed-delay and measured-latency verify runs + gates
bash scripts/experiments/run_exp011_main.sh                             # 2,400 episodes, 1 job / GPU, then the gate
python -m qguided_rtc.analysis.rtc_guidance_strength                    # gate, tables, figures (reads EXP010's naive async and RTC runs)
python -m qguided_rtc.analysis.rtc_guidance_strength --source verify
```

Tables: `reports/tables/EXP011_*`; figures: `reports/figures/EXP011_fig1–14`; demo videos:
`outputs/EXP011/demo_videos/<run>/<condition>/<suite>/`; comparison videos: `outputs/EXP011/comparison_videos/<set>/`
(`scripts/experiments/run_exp011_comparison_videos.sh`).

## Next phases

1. Chunk-level critic and QGF guidance (E2/E3), then AGF (E4/E5; official code audited in EXP008, its checkpoints
   belong to a different base policy; EXP009 is the ideal-sync reference on that policy for RTC + guidance); report
   gains against s = 25 / 10, not only the checkpoint default.
2. Additional seeds for E0 if per-suite differences of a few points matter; LIBERO-Plus
   (`lerobot/smolvla_libero_plus`); then SO-101 real-robot validation.
