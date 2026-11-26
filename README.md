# Q-guided RTC

Research code for testing whether **Real-Time Chunking (RTC)** and **critic guidance (QGF, AGF)** can be combined
in a flow-matching Vision-Language-Action policy. The base policy is **SmolVLA**. Evaluation is on **LIBERO** and
later **LIBERO-Plus**, followed by real-robot validation on an SO-101 arm.

| ID | Method | Status |
|---|---|---|
| E0 | SmolVLA (base policy) | full LIBERO baseline at s = 50 / 25 / 10 done (EXP002) |
| E1 | SmolVLA + RTC | planned |
| E2 | SmolVLA + QGF | planned |
| E3 | SmolVLA + RTC + QGF | planned |
| E4 | SmolVLA + AGF | planned |
| E5 | SmolVLA + RTC + AGF | planned |

References and BibTeX: `references/README.md`.

## Workspace layout

```text
Q-guided_RTC/                       workspace ($QRTC_WORKSPACE)
├── q-guided_rtc/                   this git repository: code, configs, docs ($QRTC_REPO)
│   ├── configs/{policy,benchmark,method,training,experiment}/
│   ├── src/qguided_rtc/            our package (evaluation/, utils/; other subpackages reserved)
│   ├── scripts/{setup,training,evaluation,analysis}/
│   ├── experiments/                registry.yaml + one README per experiment ID
│   ├── docs/                       architecture, protocol, environment, decisions, known issues, log
│   ├── references/                 bibliography + local paper PDFs (PDFs git-ignored)
│   ├── tests/{unit,smoke,integration}/
│   └── reports/{tables,figures,weekly}/
├── third_party/dependencies/lerobot/   huggingface/lerobot @ v0.7.0, unmodified
├── data/  checkpoints/  outputs/  scratch/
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

The setup clones LeRobot v0.7.0 into `../third_party/dependencies/lerobot` (or verifies an existing clone), creates
`.venv` from `uv.lock` (torch 2.14.1+cu126 for the V100; see `docs/decisions.md`), writes the hf-libero config and
caches the checkpoint and LIBERO assets. Details: `docs/environment.md`.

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

## Current status (Phase 0.5)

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

- No RTC/QGF/AGF code yet. Integration points in LeRobot's SmolVLA: `docs/architecture.md`.

### Multi-arm evaluation (EXP002)

```bash
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp002_baseline_horizon_sweep.yaml       # 4 GPUs, resumable
python -m qguided_rtc.analysis.horizon_sweep --config configs/experiment/exp002_baseline_horizon_sweep.yaml  # tables + figures
```

Tables: `reports/tables/EXP002_*.{md,csv}`; figures: `reports/figures/EXP002_*.{png,pdf}`.

## Next phases

1. E1: LIBERO execution loop with simulated inference delay (d ≈ 10 on the V100), LeRobot's `RTCProcessor`,
   H = 50, s = 25 (and 10); controls: synchronous S50 / S25 / S10, naive asynchronous (see EXP002 README).
2. Chunk-level critic and QGF guidance (E2/E3), then AGF (E4/E5; paper code not yet released); report gains
   against s = 25 / 10, not only the checkpoint default.
3. Additional seeds for E0 if per-suite differences of a few points matter; LIBERO-Plus
   (`lerobot/smolvla_libero_plus`); then SO-101 real-robot validation.
