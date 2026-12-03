# AGENTS.md — rules for anyone (human or AI agent) changing this repository

This repository (`q-guided_rtc/`) is the only git repository we own inside the research workspace
`Q-guided_RTC/`. It holds our research code, configs, docs and small reports. Everything large or external
lives next to it in the workspace (see "Layout").

## Repository management rules

1. All of our own research code lives in `src/qguided_rtc/`.
2. Never copy a policy or algorithm implementation per experiment. Experiments differ by config, not by code forks.
3. Every experiment hyperparameter is set in a YAML file under `configs/`. CLI `--set` overrides are allowed for
   one-off runs only and are recorded in the run's `config_resolved.yaml`.
4. Every experiment has an Experiment ID (`EXP###`, registered in `experiments/registry.yaml`) and every run a unique
   Run ID (`run_<YYYYmmdd-HHMMSS>[_tag]_<6 hex>`), created by the runner.
5. Never overwrite or delete existing experiment results. Run directories are created with `exist_ok=False`.
6. Never edit the source of external repositories (`third_party/`, `qgf/`, `real-time-chunking-kinetix-main/`).
7. If an external change is unavoidable, record the reason in `docs/decisions.md` and keep the patch file in
   `third_party/patches/` (apply it in `scripts/setup/setup_environment.sh`, never by hand).
8. Every run records git commit + dirty flag, dependency versions, checkpoint id + revision, seed and the resolved
   config (`metadata.json`, `config_resolved.yaml`). Commit before running anything you intend to report.
9. Temporary debugging code goes to the workspace `scratch/` directory, not into this repository.
10. No vague file names (`final.py`, `final_v2.py`, `new_test.py`, `tmp2.py`). Name files after what they do.
11. No unnecessary wrappers, abstraction layers or duplicate scripts. Prefer calling LeRobot directly.
12. Do not widen the research scope on your own (new methods, benchmarks, robots) without the project lead.
13. Never guess, extrapolate or fabricate results of experiments that were not run. Unknown values are `TBD`.
14. Record major changes and findings in `docs/` (`research_log.md`, `decisions.md`, `known_issues.md`).
15. Do not add code that nothing uses yet. Empty package directories carry a `.gitkeep`, not stub modules.

Git: do not change remotes or existing branches and do not push without the project lead's approval.

## Layout

```text
Q-guided_RTC/                    workspace ($QRTC_WORKSPACE), not a git repository
├── q-guided_rtc/                this repository ($QRTC_REPO)
├── third_party/dependencies/    pinned external clones used at runtime (lerobot @ v0.7.0)
├── third_party/reference_impl/  read-only reference implementations for later phases
├── data/  checkpoints/          datasets / our own checkpoints (HF Hub cache stays in ~/.cache/huggingface)
├── outputs/                     all run directories: <EXP>/<benchmark>/<method>/seed_<s>/run_<id>/
└── scratch/                     throw-away debugging code
```

Inside this repository: `configs/` (policy, benchmark, method, training, experiment), `src/qguided_rtc/`
(code), `scripts/` (setup / training / evaluation / analysis entry points; `experiments/`: launchers, checks and
comparison-video sets as they were run), `experiments/` (one README per
EXP id + `registry.yaml`), `docs/`, `references/`, `tests/` (unit = CPU, smoke = GPU, integration), `reports/`.

## Working in this repository

- Environment: `bash scripts/setup/setup_environment.sh` once, then `source scripts/setup/env.sh` in every shell.
  All paths come from the `QRTC_*` variables defined there; never hard-code absolute paths in code or configs.
- Select a GPU with `CUDA_VISIBLE_DEVICES`; check `nvidia-smi` first and never stop other users' processes.
- Tests: `python -m pytest tests/unit` (CPU, fast) and `python -m pytest tests/smoke -s` (GPU, ~1 min).
- Evaluation: `python -m qguided_rtc.evaluation.libero_eval --config configs/experiment/<name>.yaml [--method <m>]`.
  Multi-arm / multi-GPU: `python -m qguided_rtc.evaluation.sweep --config <cfg>` (resumable), then
  `python -m qguided_rtc.analysis.horizon_sweep --config <cfg>` (integrity gate, tables, figures).
- Metrics for any experiment: reuse `qguided_rtc.analysis.metrics` (definitions in `docs/experiment_protocol.md` §7);
  do not re-implement success-step / cost metrics per experiment.
- Paired comparisons rely on LIBERO's evaluation order (fresh env per task, episodes 0..9, batch size 1): keep it.
- Demo videos (every reported rollout, any benchmark): the instruction at the very top, VLA information top-left
  (policy, checkpoint@revision, method incl. RTC/guidance, chunk/execute/flow steps, chunk latency), task information
  top-right (suite/task, episode, seed, init state, run, live step counter), and a SUCCESS/FAILURE banner held on the
  final frame. `qguided_rtc.evaluation.demo_video` does this for LIBERO runs (automatic in `libero_eval`). The annotated
  file must be the one people open first: `videos/` in each run (raw renders in `videos_raw/`) and the per-experiment
  collection `$QRTC_OUTPUT_ROOT/<EXP>/demo_videos/<run label>/<method>/<suite>/` (+ `index.csv`). Always name that
  collection in reports. Every episode of every experiment gets a demo video (`output.videos_per_task: all`, default).
- Human-facing names use readable labels (suite / method / run tag such as `libero_spatial`, `base_s10`, `sweep`),
  never raw run ids; unique run ids stay in run directories and `index.csv` for provenance.
- The baseline (E0) is the official LeRobot pipeline. Do not change image preprocessing, normalisation, action
  chunking, sampling schedule or success detection for E0; new methods go in `configs/method/` + `src/`.
- Full-benchmark evaluations, training runs, system-wide installs and anything needing `sudo` require the
  project lead's approval first.
