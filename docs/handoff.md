# Handoff — state of the project and how to continue on another server

Written on 2026-12-03 on the V100 server, before a planned move to a server with RTX A6000 GPUs. It is addressed to
whoever continues the work from a fresh clone of this repository (a person or an AI agent that has not seen the earlier
sessions). Everything here is either a pointer to the authoritative file or a fact that is recorded nowhere else in the
repository. Where a value is not known it says so.

The first message for an agent session on the new server is prepared in `docs/first_prompt_new_server.md`.
The new server (8 × RTX A6000) was set up on 2026-12-03: its state, latencies and open decisions are section 16.

Read in this order on a new machine: this file → `AGENTS.md` (rules; loaded automatically through `CLAUDE.md`) →
`README.md` (results of every experiment) → `docs/known_issues.md` and `docs/decisions.md` (why things are the way they
are) → the README of the experiment you are going to touch.

## 1. Snapshot

| Item | State on 2026-12-03, 21:30 KST |
|---|---|
| Repository | `q-guided_rtc/`, branch `main`; remote `origin` = `https://github.com/KwanjoonPark/Q-Guided_RTC.git`, created by the project lead on 2026-12-03 for the move (`git log origin/main..main` lists what is not pushed) |
| Experiments | EXP000, EXP002–EXP011 completed and reported on the V100 server (EXP011 on 2026-12-06, section 8); EXP001 only planned |
| Episodes recorded | about 24,400 LIBERO rollouts under the V100 server's `outputs/` (29 GB on disk, most of it video) |
| Hardware so far | NVIDIA DGX Station, 4 × Tesla V100 32 GB (`docs/environment.md` §1) |
| A6000 server | 8 × RTX A6000 48 GB (`docs/environment.md` §5): environment set up and verified, latency measured, acceptance checks without `checkpoints/agf_official` done on 2026-12-03; EXP012 (CPU placement) done on 2026-12-04; EXP000 / EXP002 / EXP013 (ideal sync) running since 2026-12-05 (section 16) |
| Unit tests | `python -m pytest tests/unit -q` passes (CPU, about 10 s) |
| Not in this repository | run outputs, checkpoints, model caches, the two extra environments, scratch code, the Kinetix work (section 2) |

The project lead said on 2026-12-02 that the core idea of the research had changed and has not yet stated the new idea.
EXP010 and EXP011 were then run on explicit request. Ask before proposing a new line of experiments.

## 2. What lives where, and what to copy

The repository is one directory of a workspace. Paths below are relative to the workspace root
(`$QRTC_WORKSPACE`, on the V100 server `/home/reallab/parkkwanjoon/Q-guided_RTC`).

| Path | In git | Size | Content | On a new server |
|---|---|---:|---|---|
| `q-guided_rtc/` | yes | about 100 MB without `.venv` | code, configs, docs, reports (tables + figures), tests | clone (see below) |
| `q-guided_rtc/.venv/` | no | 8.3 GB | project environment | recreate: `scripts/setup/setup_environment.sh` (not portable) |
| `outputs/` | no | 26 GB (5.6 GB without `*.mp4`) | every run directory, demo and comparison videos, gate reports, pre-flight JSONs | optional; copy it as `outputs_v100/`, never into the new server's `outputs/` (section 2.2) |
| `checkpoints/agf_official/` | no | 1.9 GB | official AGF release for SmolVLA / LIBERO: 40 critics, 40 AGF M=1 and 40 AGF M=4 networks | **copy** (the download location of the release is not recorded in this repository; per-file md5 in `metadata/MANIFEST.tsv`) |
| `checkpoints/EXP004/` | no | 662 MB | our own critics of EXP004 (8 models) | copy if EXP004 is to be re-analysed; they cannot be downloaded |
| `third_party/dependencies/lerobot/` | no (own clone) | 300 MB | huggingface/lerobot @ `v0.7.0` (`410c095e`), unmodified | cloned by the setup script |
| `third_party/reference_impl/agf/` | no (own clone) | 65 MB | github.com/jeongsol-kim/agf @ `09ed9a9`, unmodified, read-only | cloned by the setup script; **imported at runtime** by EXP009–EXP011 |
| `~/.cache/huggingface/hub/` | no | about 4 GB of it is ours | the two SmolVLA checkpoints and the VLM backbone files (section 4) | downloaded by the setup script (pinned revisions) |
| `~/.cache/libero/assets/` | no | 409 MB | LIBERO meshes and textures | downloaded by hf-libero on first use |
| `envs/agf_lerobot/` | no | 11 GB | environment of the official AGF code (EXP008 only) | recreate only for EXP008: `scripts/setup/setup_agf_environment.sh` |
| `envs/agf_libero_config/` | no | 8 KB | LIBERO path config of that environment (absolute paths) | regenerate |
| `data/libero/config/` | no | 4 KB | hf-libero path config (absolute paths) | written by the setup script |
| `scratch/` | no | 1 MB | probes and working notes; the scripts needed to reproduce results were moved to `scripts/experiments/` (D61) | optional |
| `paper/`, `q-guided_rtc/references/papers/` | no (PDFs are git-ignored) | 20 MB, 74 MB | the papers as PDF | optional: copy, or download again by arXiv id (section 15) |
| `qgf/`, `real-time-chunking-kinetix-main/` | no | 2 MB, 39 GB | earlier Kinetix work (section 12) | not needed for the LIBERO study |

### 2.1 Moving the repository

The project lead created a GitHub repository for the move (`origin`, section 1). On the new server:

```bash
mkdir -p Q-guided_RTC && cd Q-guided_RTC          # the workspace: outputs/, checkpoints/, third_party/ are created next to the clone
git clone https://github.com/KwanjoonPark/Q-Guided_RTC.git q-guided_rtc
```

The documents assume the clone is called `q-guided_rtc`; `env.sh` derives every path from where the repository is.
The V100 server holds no GitHub credentials that an agent session can use (no credential helper, no SSH key, no
`gh`), so pushes from there are made by the project lead: `git -C q-guided_rtc push -u origin main`. When this
section was written the remote was still empty; check `git ls-remote origin` before relying on it.

Two ways that do not need the remote:

```bash
# on the old server, from the workspace root
git -C q-guided_rtc bundle create "$PWD/q-guided_rtc.bundle" --all      # one file with the whole history
git -C q-guided_rtc bundle verify "$PWD/q-guided_rtc.bundle"
# on the new server
mkdir -p Q-guided_RTC && cd Q-guided_RTC
git clone /path/to/q-guided_rtc.bundle q-guided_rtc && git -C q-guided_rtc remote remove origin
```

or `rsync -a --exclude .venv q-guided_rtc/ new:/path/Q-guided_RTC/q-guided_rtc/` (keeps `.git`). Every push is the
project lead's decision (`AGENTS.md`).

### 2.2 Moving data

```bash
rsync -aH checkpoints/ new:/path/Q-guided_RTC/checkpoints/      # 2.5 GB; needed for every guided condition
# on the new server, after the copy: the 240 files of the SmolVLA / LIBERO setting against the release manifest
( cd checkpoints/agf_official && awk -F'\t' 'NR>1 && $1 ~ /smolvla_libero\// {print $3"  "$1}' metadata/MANIFEST.tsv | md5sum -c --quiet )
rsync -aH outputs/ new:/path/Q-guided_RTC/outputs_v100/              # 26 GB
rsync -aH --exclude '*.mp4' outputs/ new:/path/Q-guided_RTC/outputs_v100/   # records only, 5.6 GB
```

- **Copy the V100's runs to `outputs_v100/`, not to `outputs/`.** A sweep is resumable by looking for finished tasks
  under `$QRTC_OUTPUT_ROOT`; with the V100's runs there it would find everything done and run nothing, and an
  analysis would mix runs of two machines. To look at the V100's records on the new server, set
  `QRTC_OUTPUT_ROOT=$QRTC_WORKSPACE/outputs_v100` in that shell (before `source scripts/setup/env.sh`).

- `checkpoints/agf_official/metadata/MD5SUMS` lists the release's tar files (`smolvla_libero.tar` =
  `9c38d27769b4d9f931b724cc7e8acc22`), which were not kept; the per-file md5 are in `MANIFEST.tsv`. All 240 files
  matched it on the V100 server on 2026-12-03. `scripts/evaluation/verify_agf_official_assets.py` additionally loads
  every checkpoint with the official loaders (needs the AGF environment of section 3.3).
- `-H` matters for `outputs/`: the per-experiment video collections (`outputs/<EXP>/demo_videos/`) are hard links to
  the videos inside the run directories. Without it the copy is 43.5 GB.
- Without the videos the tables and figures can still be regenerated, but the gates fail their `frames` check (raw
  video frames = env steps), and no comparison video can be rendered.
- Run directories are found by their location (`$QRTC_OUTPUT_ROOT/<EXP>/libero/<arm>/seed_42/run_*`), so they work
  from any workspace path. `metadata.json` of a run keeps the old absolute repository path as a record.
- Analyses that compare with earlier experiments need those earlier records: EXP010's analysis reads EXP009's main
  run, EXP011's reads EXP010's `phase_a` runs and its fixed-delay verify run, EXP011's pre-flight reads
  `outputs/EXP010/verification/integration_checks.json`.

## 3. Environment

### 3.1 What was used (V100 server)

Ubuntu 20.04, driver 570.133.07, no system CUDA toolkit, `uv` 0.13.7, CPython 3.12.16. Main packages: LeRobot v0.7.0
(editable clone), torch 2.14.1+cu126, torchvision 0.29.1+cu126, transformers 5.22.1, hf-libero 0.1.5, robosuite 1.4.0,
mujoco 3.8.1, numpy 2.2.6. Full record: `docs/environment.md`, `dependencies.lock.yaml`, `uv.lock`.

torch is pinned to 2.14.1+cu126 because the V100 (sm_70) and its driver cannot run the CUDA 13 build LeRobot locks
(K1, D4). The cu126 wheels also contain kernels for Ampere GPUs, so **the same lock is expected to install on an A6000
server**; this was not tried. Keep the lock for the first runs on the new machine, so that a difference in results is
a difference of hardware and not of library versions. Changing torch later is a decision to record in
`docs/decisions.md`.

### 3.2 Setting up a new server

```bash
cd Q-guided_RTC/q-guided_rtc
bash scripts/setup/setup_environment.sh          # LeRobot clone, official AGF clone, venv from uv.lock, LIBERO config,
                                                 # both SmolVLA checkpoints (needs network; no sudo)
source scripts/setup/env.sh                      # every shell: QRTC_* paths, LIBERO_CONFIG_PATH, MUJOCO_GL=egl, .venv
bash scripts/setup/verify_environment.sh --smoke # versions against dependencies.lock.yaml, CUDA, EGL render, GPU smoke tests
python -m pytest tests/unit -q
python -m qguided_rtc.utils.egl                  # prints the CUDA-device to EGL-device mapping of this machine
```

Requirements: Linux x86_64, NVIDIA driver with `libEGL_nvidia`, `git`, `uv`. The steps that clone the AGF repository
and download `HuggingFaceVLA/smolvla_libero` were added to the setup script on 2026-12-03 (on the V100 server both were
fetched by hand); on the A6000 server they ran from scratch without an error (section 16). The `uv` must be able to
install CPython 3.12.16 (`dependencies.lock.yaml`; uv 0.13.7 does): an older shared `uv` installs another patch release
and `verify_environment.sh` fails on it; on the A6000 server uv 0.13.7 lives in `$QRTC_WORKSPACE/tools/` (D64).

Machine-specific facts that must be re-derived, not copied:

- **EGL device order.** On the DGX, EGL device k is CUDA device 3 − k. `python -m qguided_rtc.utils.egl --env-for-gpu <i>`
  computes the right pair for any machine, and the sweep scheduler applies it per job (`sweep.colocate_rendering`).
  robosuite asserts that `MUJOCO_EGL_DEVICE_ID` appears in `CUDA_VISIBLE_DEVICES`; the tool handles that too.
- **GPU count.** Experiment configs say `sweep.gpus: [0, 1, 2, 3]`; override with `--gpus` on the command line. The
  rule so far was one rollout job per GPU for every measured-latency run, because a second job on the same GPU
  changes the latency that the experiment measures.
- **Other users.** On the V100 server GPU 0 also drove the display and was at times used by another person; check
  `nvidia-smi` before scheduling and never stop a process that is not yours.
- **Absolute paths** exist only in `data/libero/config/config.yaml` and `envs/agf_libero_config/config.yaml`; both
  are regenerated by the setup scripts.

### 3.3 The second environment (EXP008 only)

The official AGF code was run unmodified in its own environment (`envs/agf_lerobot`: python 3.12.9, torch 2.8.0+cu126,
lerobot 0.5.2, the repository's pip freeze): `bash scripts/setup/setup_agf_environment.sh`. EXP009–EXP011 do not use
it: they import the official modules into the project environment through `qguided_rtc.guidance.agf_official`.

## 4. Models and weights

| Name | Revision | Used by | Where on the V100 server | How to get it |
|---|---|---|---|---|
| `lerobot/smolvla_libero` (450 M parameters, 16 VLM layers) | `a24f1f380461b665158d52acd140152c79e8b36d` | EXP000–EXP007 (`configs/policy/smolvla.yaml`) | HF cache, `model.safetensors` 907 MB | setup script (`hf download`) |
| `HuggingFaceVLA/smolvla_libero` (605 M parameters, 32 VLM layers) | `6721902bc4d61e50a3bfdb11dfb4cb626f05d102` | EXP008–EXP011 (`configs/policy/smolvla_hf_libero.yaml`); the base policy of the official AGF critics and guidance networks | HF cache, `model.safetensors` 1.22 GB | setup script |
| `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`, `HuggingFaceTB/SmolVLM2-500M-Instruct` | `4cde9d208e19519c36917aa170fffc7e381aa0ad` (both; what was cached) | backbone config, tokenizer, processor of the two policies (weights are overwritten by the policy checkpoint) | HF cache | downloaded when a policy is first loaded; LeRobot asks for `main`, not for a revision |
| Official AGF release, setting `smolvla_libero` | md5 per file in `checkpoints/agf_official/metadata/MANIFEST.tsv` | EXP008–EXP011: `critics/smolvla_libero/<suite>_<task>/qpilots_libero_q_step010000.pt` (QGF, and the image encoder of AGF), `agf/smolvla_libero/<suite>_<task>/m4/ckpt_step_5000.pt` (AGF M=4), `.../m1/` (EXP008 only) | `checkpoints/agf_official/` (243 files, 1.9 GB) | copy from the V100 server; the URL it was downloaded from is not recorded |
| EXP004 critics (ours) | run `run_20261128-135658_critic_fa1dec` (Q) and `run_20261128-135658_critic-v_8f8e4b` (V control) | EXP004 only, task 0 of each suite, for `lerobot/smolvla_libero` | `checkpoints/EXP004/critics/` | copy; or retrain with `configs/training/critic_exp004.yaml` from the EXP004 collection runs |
| `lerobot/libero-assets` (dataset) | `0b3ea86be5fe169d0fd036ae63d1070ec09e90f6` | LIBERO scenes | `~/.cache/libero/assets` | hf-libero downloads it on first use |

The two SmolVLA checkpoints are different models (K36): critics and guidance networks of one cannot be used with the
other. No model was trained or fine-tuned in this project except the EXP004 critics.

## 5. Code map

| Path | What it is |
|---|---|
| `src/qguided_rtc/evaluation/libero_eval.py` | runner: one arm of an experiment config through LeRobot's official `lerobot-eval`, with provenance (`metadata.json`, `config_resolved.yaml`) |
| `src/qguided_rtc/evaluation/sweep.py` | multi-arm, multi-GPU scheduler; resumable (a finished task is never run again); one job = one arm × one suite |
| `src/qguided_rtc/evaluation/instrumentation.py` | hooks into LeRobot's rollout: latency, per-episode records, the chunk scheduler, installation of RTC and guidance |
| `src/qguided_rtc/execution/chunk_scheduler.py` | execution modes `sync`, `delayed_sync`, `naive_async`, `rtc`; fixed or measured delay in control steps (no sleeping); time-limit or action-budget protocol; probes. Its module docstring defines every term |
| `src/qguided_rtc/guidance/rtc.py` | `GuidedRTCProcessor` on top of LeRobot's `RTCProcessor`: identity (as shipped) or full-VJP correction, value guidance added to the base velocity, hard mask / delay-aligned window, per-chunk and per-flow-step statistics |
| `src/qguided_rtc/guidance/agf_official.py` | adapter that imports the official QGF / AGF modules and checkpoints (guidance types `official_qgf`, `official_agf`) |
| `src/qguided_rtc/guidance/qgf.py`, `src/qguided_rtc/critics/` | our own QGF and chunk critic (EXP004) |
| `src/qguided_rtc/evaluation/{demo_video,comparison_video,stop_and_go_video,official_demo_videos}.py` | annotated videos of every episode; side-by-side videos chosen by rule |
| `src/qguided_rtc/evaluation/latency_benchmark.py` | controlled latency benchmark of sampling variants on one idle GPU |
| `src/qguided_rtc/analysis/` | one module per experiment (below), shared `metrics.py` and `plotting.py` |
| `configs/{policy,benchmark,method,experiment,training,external}/` | every hyperparameter; an experiment = a YAML with arms; arms differ by dotted overrides |
| `scripts/setup/` | environment setup and verification |
| `scripts/evaluation/` | pre-flight checks on the real model, official-code runner |
| `scripts/experiments/` | the launchers, correctness checks and comparison-video sets as they were run |
| `scripts/analysis/experiment_status.py` | progress and results of any experiment, also while it runs: `python scripts/analysis/experiment_status.py [EXP### \| config stem] [--per-suite] [--paired] [--v100]` (success rate, success time = action + inference wait, latency, delay) |
| `tests/unit` (CPU), `tests/smoke` (GPU) | |
| `reports/tables`, `reports/figures` | generated by the analysis modules; never edited by hand |

| Experiment | Analysis module (`python -m qguided_rtc.analysis.<name>`) |
|---|---|
| EXP002 | `horizon_sweep --config configs/experiment/exp002_baseline_horizon_sweep.yaml` |
| EXP003 | `rtc_evaluation` |
| EXP004 | `qgf_evaluation` |
| EXP005 | `delayed_sync_evaluation` |
| EXP006 | `budget_matched_evaluation` |
| EXP007 | `async_horizon_evaluation` |
| EXP008 | `agf_official_evaluation` |
| EXP009 | `official_guidance_evaluation` |
| EXP010 | `guided_realtime_evaluation` (`--config <stem> --gate-only` for one gate, `--source verify` for the verify runs) |
| EXP011 | `rtc_guidance_strength` (same options) |

## 6. Protocol shared by the experiments

Full definitions: `docs/experiment_protocol.md`. The constants that every comparison depends on:

- LIBERO, 4 suites × 10 tasks, 10 episodes per task; episode k starts from the suite's fixed init state k; a fresh
  environment per task; batch size 1; reset seed 42 + k; one sampling seed per episode (`eval.rng: per_episode`). The
  same task, init state and seeds in every condition, so conditions are compared episode by episode (exact McNemar
  test, Holm within a family of tests, bootstrap over the 40 tasks for intervals).
- Control at 20 Hz. A chunk has H = 50 actions; s of them are executed (execution horizon); 10 flow steps.
- Step limits 280 / 280 / 300 / 520 (Spatial / Object / Goal / Long). Time-constrained protocol: the limit counts env
  steps. Action-budget protocol (EXP006 on): the limit counts executed actions, hold steps come on top; the
  time-constrained outcome and SR(T) are read from the same rollout.
- Delay: the simulator never sleeps. A chunk requested at step t is released at t + d. `delay_source: fixed` uses a
  constant d; `measured` uses d = ceil(chunk latency × 20 Hz) of that very chunk.
- Rendering 256 × 256 for the official policy (EXP009 on); annotated demo video of every episode.
- A result is reported only from a run directory under `outputs/`; unknown values are written `TBD`.

## 7. Experiments and results

Details, tables and figures of each experiment: `experiments/EXP0NN_*/README.md` and `reports/tables/EXP0NN_results.md`
(or the files named there). Success rates are percentages of 400 episodes unless noted; S50 / S25 / S10 = execution
horizon. All of it was measured on the V100 server.

| ID | Question | Conditions | Episodes | Rollout commits | Status |
|---|---|---|---:|---|---|
| EXP000 | does the official pipeline run here | `lerobot/smolvla_libero`, 3 tasks × 10 | 30 + smoke | `93cd8d0` | completed |
| EXP001 | E0–E5 main comparison | – | – | – | planned only |
| EXP002 | execution horizon, ideal sync | s = 50 / 25 / 10, 40 tasks | 1,200 | `3ebda81` | completed |
| EXP003 | RTC under a simulated delay | A–E: sync, delayed sync, naive async, RTC (full VJP), RTC-Identity; fixed d ∈ {0…20} and measured | 2,640 | `b618012` (+ 3) | completed |
| EXP004 | own critic + QGF on 4 tasks | collection, critic training, weight sweep, test | 1,389 | several | completed |
| EXP005 | delayed sync with the measured latency, time limit | s = 50 / 25 / 10 | 1,200 | `f13b752`, `84ee57e` | completed |
| EXP006 | the same with an action budget | s = 50 / 25 / 10 | 1,200 | `693b8fb` | completed |
| EXP007 | naive async and RTC-Identity, measured latency, action budget | naive s = 50 / 25 / 10, RTC-Identity s = 25 / 10 | 2,000 | `8b0ea52` | completed |
| EXP008 | audit and reproduction of the official AGF release | official code, 4 tasks × 50 × {Vanilla, QGF, AGF M=1, AGF M=4} | 800 | official code `09ed9a9` | completed |
| EXP009 | official QGF / AGF M=4 in our pipeline, ideal sync | 40 tasks × {Vanilla, QGF, AGF M=4}, s = 10 | 1,200 | `b34c08a`, `fd50891` | completed |
| EXP010 | value guidance under real delay | 23 conditions: ideal sync, delayed sync, naive async, RTC-Identity × {–, QGF, AGF M=4} × s = 10 / 25, + delay-aligned hard mask | 9,200 | `837faef`, `2aa07d2`, `1f6bcc9` | completed |
| EXP011 | does RTC's guidance strength explain the missing gain at s = 10 | RTC-Identity, max guidance weight β = 1 / 3 / 10 × s = 10 / 25 (β = 5 = EXP010) | 2,400 | `e20f49a`, `bdccbdd`, `1617234` | completed |

### 7.1 Policy `lerobot/smolvla_libero` (450 M), chunk latency about 0.47 s on a V100 (d ≈ 10 steps)

| Execution | S50 | S25 | S10 | Source |
|---|---:|---:|---:|---|
| Ideal sync (simulator paused during inference) | 61.3 | 75.8 | 81.0 | EXP002 |
| Delayed sync, measured latency, time limit counts holds | 60.2 | 69.0 | 56.0 | EXP005 |
| Delayed sync, measured latency, action budget | 60.5 | 71.5 | 78.5 | EXP006 |
| Naive async, measured latency, action budget | 13.0 | 58.0 | 63.2 | EXP007 |
| RTC-Identity, measured latency, action budget | – | 59.0 | 58.0 | EXP007 |

EXP003 main benchmark (s = 25, fixed d = 10, time limit): sync 75.8, delayed sync 71.2, naive async 59.8, RTC full
VJP 60.5, RTC-Identity 59.2; boundary jump 1.17 (naive) → 0.87 (full VJP) / 0.35 (identity). RTC smooths chunk
switches and does not change success; the full-VJP variant needs 1.15 s per chunk on a V100.

EXP004: critics trained on 100 rollouts per task learn time-to-success, not action ranking (too few failures); QGF at
AGF's weights lowers success while Q̄ rises; at the selected w = 0.05 no measurable effect (77.5 % vs 75.0 %).

### 7.2 Policy `HuggingFaceVLA/smolvla_libero` (605 M), chunk latency 0.87–1.25 s on a V100 (d = 18–26 steps)

EXP008 (official code, 4 tasks × 50 episodes, 300-step limit): Vanilla 63.0, QGF 65.5, AGF M=1 62.5, AGF M=4 63.5; no
difference significant.

EXP009 and EXP010 (our pipeline, 40 tasks × 10 episodes, action budget; ideal sync + guidance exists at s = 10 only):

| Execution | s | Vanilla | + QGF | + AGF M=4 |
|---|---:|---:|---:|---:|
| Ideal sync | 10 | 68.2 | 70.5 | 70.8 |
| Ideal sync | 25 | 64.2 | – | – |
| Action-budget delayed sync | 10 | 63.7 | 65.8 | 64.5 |
| Action-budget delayed sync | 25 | 62.0 | 64.2 | 64.8 |
| Naive async | 10 | 38.5 | 28.7 | 36.2 |
| Naive async | 25 | 34.8 | 29.8 | 32.5 |
| RTC-Identity (β = 5), simple sum with the guidance | 10 | 42.5 | 39.2 | 42.5 |
| RTC-Identity (β = 5), simple sum | 25 | 42.5 | 35.2 | 40.8 |
| RTC-Identity, delay-aligned hard mask | 10 | – | 39.0 | 43.2 |
| RTC-Identity, delay-aligned hard mask | 25 | – | 38.0 | 40.8 |

What EXP010 established (`experiments/EXP010_guided_realtime_execution/README.md`):

- Value guidance improves no real-time mode significantly. Significant after Holm are two drops: naive async + QGF
  at s = 10 (−9.8 points) and RTC + QGF at s = 25 (−7.3).
- RTC is 5.5–10.5 points above naive async with the same guidance (significant); the RTC × value interaction is not
  distinguishable from zero.
- The official guidance acts on chunk indices 0–9. Delayed sync executes 98 % of those actions; naive async and RTC
  execute none after the first chunk, because an asynchronous chunk starts at its index d ≈ 20–26. Moving the window
  to the executed indices (delay-aligned) raises that to 79–89 % under RTC and does not raise success.
- QGF costs 250–350 ms per chunk. Where the robot waits this costs time; where it keeps moving, success falls. That
  the latency and not the guidance direction causes the fall is a hypothesis (no delay-matched control was run).

EXP011 (RTC-Identity alone, max guidance weight β; β = 5 and naive async are EXP010's runs):

| s | Naive async | β = 1 | β = 3 | β = 5 | β = 10 | SR(s = 10) − SR(s = 25) for β = 1 / 3 / 5 / 10 |
|---:|---:|---:|---:|---:|---:|---|
| 10 | 38.5 | 39.0 | 41.8 | 42.5 | 42.5 | +0.5 / −1.8 / 0.0 / +2.0 points, every interval includes 0 |
| 25 | 34.8 | 38.5 | 43.5 | 42.5 | 40.5 | |

What EXP011 established (`experiments/EXP011_rtc_guidance_strength_ablation/README.md`; section 8 below):

- No β differs significantly from β = 5; lowering β does not raise success; the horizon effect does not depend on β.
- β is a bound on a flow-time weight. Raising it tightens the frozen prefix (distance to the old plan 0.60 → 0.03 from
  β = 1 to 10) but 3–5 % of the executed actions lie there, and the jump at a chunk switch does not fall above β = 3.
- The latency level differs between rollout jobs (median 943–1,036 ms; 1,000 ms separates 20 from 21 delay steps).
  The one significant comparison between two β (1 → 3 at s = 25) coincides with the slowest job. β and latency are
  not separated for success.

Reference latencies on a V100 with four jobs on the machine, mean per chunk: plain sampling 872–897 ms, RTC-Identity
985 ms, + AGF M=4 989–1,032 ms, + QGF 1,199–1,255 ms.

## 8. EXP011 — completed (2026-12-06)

Specification: `docs/decisions.md` D59; verification outcome: D60; completion: D66; report:
`experiments/EXP011_rtc_guidance_strength_ablation/README.md` (12 items, the four research questions answered in its
section 14); tables `reports/tables/EXP011_results.md` (15 sections); figures `reports/figures/EXP011_fig1`–`fig14`.

- Question: from s = 25 to s = 10 ideal sync and naive async gain and RTC does not. Is that related to the strength
  of RTC's guidance? RTC's max guidance weight β was set to 1, 3, 10; β = 5 is EXP010's `rtc_s10` / `rtc_s25` and
  was not run again; EXP010's naive async is the reference without RTC.
- Runs: pre-flight (12 checks), fixed-delay verify run (136 episodes), measured-latency verify run (64), main sweep
  (2,400 episodes, 24 jobs, 2026-12-03 20:54 – 2026-12-04 03:14, none failed). All gates passed. The jobs record
  `e20f49a` (4), `bdccbdd` (4) and `1617234` (16); between them only documents and the analysis package changed.
- Answer: no. Success at β = 1 / 3 / 5 / 10 is 39.0 / 41.8 / 42.5 / 42.5 % (s = 10) and 38.5 / 43.5 / 42.5 / 40.5 %
  (s = 25); nothing differs significantly from β = 5; ΔSR(β) = SR(s = 10) − SR(s = 25) is +0.5 / −1.8 / 0.0 / +2.0
  points with every interval including 0. Lowering β lowers success, not significantly.
- β is the upper bound of a flow-time dependent weight, min(β, ((1 − τ)² + τ²) / (τ(1 − τ))). With 10 flow steps
  β = 1 is the weight in all 10 steps, β = 3 in 5, β = 5 in 3, β = 10 in 1 (K60).

What a follow-up has to take into account (K59, K62, K66):

- With a delay of about 20 steps every chunk at s = 10 is late; the robot re-plans every 21.1–21.7 steps at s = 10
  and every 28.0–28.1 steps at s = 25, and a chunk executes 20.2–20.5 and 25.0 actions. The comparison of the two
  horizons is a comparison of 21 against 28 steps, for every β and for naive async.
- 3–5 % of the executed actions lie in the frozen region, the part of the chunk β tightens most. Above β = 3 the
  jump at a chunk switch does not fall (0.42 / 0.43 / 0.46 at β = 3 / 5 / 10).
- The latency level differs between rollout jobs (one condition on one suite): median 943–1,036 ms, steady inside a
  job, and 1,000 ms is the boundary between d = 20 and d = 21. The cause is not known; on the A6000 server the chunk
  latency was found to depend on the CPU placement of the process (K65), which was not recorded on the V100. The
  analysis reports the latency of every job next to its successes (section 14 of the tables, figure 14). Differences
  of a few points between two conditions on a suite cannot be separated from it.
- The effect of β on the actions was measured with the latency fixed (fixed-delay rollouts, same-input probe). For
  success no fixed-delay control exists.

To regenerate the report (the runs of EXP011 and EXP010's `naive_s*` / `rtc_s*` have to be under `outputs/`):

```bash
source scripts/setup/env.sh
python -m qguided_rtc.analysis.rtc_guidance_strength                   # gate of the main run, tables, figures 1-14
python -m qguided_rtc.analysis.rtc_guidance_strength --source verify   # the measured-latency verify run
bash scripts/experiments/run_exp011_comparison_videos.sh               # CPU only, 168 videos
```

EXP011 was run and finished on the V100 server. Its six new conditions are compared with EXP010's β = 5 runs, which
were measured with the V100's latency; a run of the same conditions on another GPU has another delay and is another
experiment (section 14).

## 9. What changes on other hardware

The V100 has no native bf16 path for the policy's matmuls (K2), so its latencies are far above what an Ampere GPU is
expected to need. The latency on an A6000 is not known; measure it before planning anything:

```bash
eval "$(python -m qguided_rtc.utils.egl --env-for-gpu 0)"
python -m qguided_rtc.evaluation.latency_benchmark --config configs/experiment/exp010_phase_b.yaml \
  --set eval.task_ids=[0] method.execution.horizon=10          # plain, RTC-Identity, QGF, AGF and their combinations
```

| Kind of result | Depends on the GPU? | On a new server |
|---|---|---|
| Ideal sync (EXP002, EXP009, the `sync_*` arms) | no latency enters the outcome | should reproduce statistically; not action for action (floating point differs between GPUs) |
| Fixed-delay arms (EXP003 A–D, every `*_d<d>` verify arm) | the delay schedule is given | should reproduce statistically |
| Measured-latency arms (EXP005–EXP007, EXP010, EXP011) | **yes**: d = ceil(latency × 20 Hz), and it also depends on how many jobs run on the machine | a different experiment: with a much smaller d the regime changes (d ≤ s instead of d > s at s = 10; fewer or no late chunks, another share of executed actions in RTC's regions) |
| Bitwise checks against V100 records (first-chunk fingerprints, whole-episode equalities, the pre-flight's "reproduces EXP010's numbers") | yes | expected to fail across machines by construction; they are valid only between runs of one machine |

Consequences:

1. Do not mix conditions measured on different servers in one paired comparison of a measured-latency experiment.
   Either re-run every condition of the comparison on the new server (including the baselines that EXP010 and
   EXP011 reused), or use fixed delays.
2. To study the V100's regime on a faster GPU, set the delay instead of measuring it:
   `method.execution.delay_source: fixed` with `method.execution.delay: 20` (RTC's delay on the V100; 18 for plain
   sampling, 25 for QGF). The simulator does not sleep, so the wall-clock time of such a run falls with the faster
   GPU while the delay schedule stays the V100's. The verify configs `exp010_verify_fixed.yaml` and
   `exp011_verify_fixed.yaml` show how arms are written.
3. To study real-time execution of the faster machine, measure (`delay_source: measured`) and treat the results as
   a new series; state the measured latency and d with every table.
4. Acceptance sequence on the new server, before any experiment (the reproduction plan is section 14): unit and smoke tests → `smoke_test.yaml`
   → the latency benchmark above → `exp009_verify.yaml` (64 ideal-sync episodes; compare success counts with
   `reports/tables/EXP009_*`) → the pre-flights `scripts/evaluation/verify_exp009_integration.py`,
   `verify_exp010_integration.py` (both need `checkpoints/agf_official`) and
   `verify_exp011_rtc_strength.py --skip-exp010-reference` (no guidance checkpoints needed; the flag leaves out the
   comparison with the V100's recorded numbers). `verify_exp009_integration.py` needs two more inputs made in the AGF
   environment (section 3.3): `--ref` = EXP008's `outputs/EXP008/integration/official_reference_4suites.pt`
   (`scripts/evaluation/record_agf_official_reference.py`) and `--official-tasks` =
   `outputs/EXP009/verification/agf_env_tasks.json` (`scripts/evaluation/dump_agf_env_tasks.py`); copy both from the
   V100's outputs or build `envs/agf_lerobot` and record them again (commands: `experiments/EXP008_*/README.md`,
   `experiments/EXP009_*/README.md`). Done on the A6000 server so far: section 16.3.

Full-benchmark runs, training runs and system-wide installs need the project lead's approval first (`AGENTS.md`).

## 10. How the work is done here (rules and lessons that cost time to learn)

Rules are in `AGENTS.md`. The points below are the ones that were violated or nearly violated at least once.

- **Commit before running; never edit tracked files while a sweep runs.** Every job records the commit and a dirty
  flag when it starts. Develop in `scratch/` (or a copy) during a run, or commit in one step between job starts.
- **Outputs are never overwritten or deleted.** A sweep is resumable: run the same command again; finished tasks are
  skipped. A failed job is fixed and resumed, not re-labelled.
- **Never edit `third_party/`** (LeRobot, the official AGF code). Importing the AGF code must not write
  `__pycache__` into its clone (the adapter disables bytecode).
- **Long jobs:** start with `setsid nohup bash <launcher> > <log> 2>&1 < /dev/null &`; they then survive the end of
  a terminal or agent session. The process id printed first can be a short-lived parent; read the launcher's id from
  `ps`. To pause your own sweep, `kill -STOP` the sweep parent (running jobs finish; nothing new starts) and
  `kill -CONT` to resume. Never edit a running bash launcher; write a new one.
- **`pgrep -f` / `pkill -f` match the shell that runs them** when the pattern occurs in the command line. Wait on a
  process id or a log line instead.
- **One rollout job per GPU** for measured-latency runs; two concurrent sweeps on the same GPUs serialize or disturb
  each other's latency.
- **LIBERO details:** init states hold joint positions only, so objects without joints are re-sampled at every hard
  reset: keep a fresh environment per task and episodes 0–9 in order, or episodes stop being paired (K23). Rare
  pixel-level render noise splits otherwise identical episodes (K24, K48: 11.5 % of repeated episodes in EXP010's
  verify runs); equalities between runs are judged with recorded input images. robosuite's horizon of 1,000 steps
  must be raised for budgets beyond 990 policy steps (K33). hf-libero prompts on stdin when its config file is
  missing (the setup script writes it).
- **LeRobot details:** `RTCConfig.execution_horizon` is the end of the guided region (H − s), not the paper's
  execution horizon s. `RTCConfig` rejects a max guidance weight of 0 (use 1e-30 for "off"). LeRobot's
  `RTCProcessor` drops the network Jacobian (identity variant); `guidance/rtc.py` has both variants.
- **Statistics:** one seed, 10 episodes per task. Adding conditions to a Holm family changes earlier Holm values;
  say so when a report is regenerated (D58). Do not write that a method improves something unless the paired test
  says so; label hypotheses as hypotheses.
- **Git:** no identity is configured on the V100 server; commits were made with
  `git -c user.name=reallab -c user.email=reallab@localhost commit`. Split commits by kind (code / reports / docs).
  No push, no change of remotes or branches without the project lead's approval.

## 11. Working agreements with the project lead

- Conversation is in Korean; everything in the repository is in English.
- Experiments arrive as written specifications; a specification that says to run the full benchmark is the approval
  for that run. Completed conditions are not run again.
- Every reported rollout has an annotated demo video: the instruction on top, policy information top-left
  (checkpoint @ revision, method incl. RTC / guidance, chunk / execute / flow steps, latency), task information
  top-right (suite / task, episode, seed, init state, live step counter), SUCCESS / FAILURE on the last frame.
  Human-facing names are readable labels, never run ids. Reports name the video folders.
- Comparison videos show recorded rollouts only, with episodes chosen by a stated rule, never by hand, and never
  only the cases that favour a hypothesis.
- Findings go to `docs/` (`research_log.md`, `decisions.md`, `known_issues.md`) and the experiment README; unknown
  values are `TBD`; nothing is guessed.

## 12. Other work in the workspace (not part of this repository)

Before the LIBERO study, a value-guided RTC ("VG-RTC") was built in the Kinetix benchmark:
`real-time-chunking-kinetix-main/` (the official RTC code from a zip, with its own `.venv`, results and logs) and
`qgf/` (clone of zhouzypaul/qgf @ `60ca92e7`). Its own handoff document is
`real-time-chunking-kinetix-main/results/vgrtc/VG-RTC_handoff.md`. It is not needed for anything in this repository.

## 13. Open items

- EXP011 is completed. Not run: its conditions at a fixed delay on the full benchmark, which would separate β from
  the latency level of a job (EXP011 README, sections 9 and 14). Whether to run it is the project lead's decision; a
  fixed delay does not depend on the GPU (section 9), so it can run on either server.
- Reproduction of EXP000, EXP002, EXP006, EXP007 and EXP011 on the new server (section 14): not started.
- The baseline designs (EXP000, EXP002, EXP006, EXP007) with the official checkpoint on the new server (section
  14.6): requested by the project lead on 2026-12-03, not specified in detail, not started.
- A6000 server (section 16): `checkpoints/agf_official` to be copied, then the remaining acceptance checks (16.3);
  ideal-sync runs (EXP000, EXP002, EXP013) running since 2026-12-05; then the measured-latency series (16.4).
- EXP001 (the E0–E5 main comparison) was never specified in detail and never run.
- Not done anywhere: a second seed; AGF M=1 in our pipeline; guidance on `lerobot/smolvla_libero` (needs critics
  trained for that model); a delay-matched control for QGF (QGF's delay without its guidance); soft masking;
  re-training a critic or guidance network for the executed window; LIBERO-Plus; the real robot (SO-101).
- The new core idea of the research (section 1) has not been stated.

## 14. Reproduction on the new server (the project lead's list, 2026-12-03)

To be reproduced on the A6000 server: **EXP000, EXP002, EXP006, EXP007, EXP011**. None of them uses a critic or a
guidance network, so `checkpoints/` is not needed for this list; the two policies are downloaded by the setup script.

### 14.1 What the list implies

| Step | Experiment | Configs (`configs/experiment/`) | Episodes | Policy | Why it is here |
|---:|---|---|---:|---|---|
| 1 | EXP000 | `smoke_test.yaml`, `exp000_baseline_reproduction.yaml` | 30 | 450 M | on the list; the first check of the pipeline (V100: 8 / 10, 10 / 10, 1 / 10 on task 0 of Spatial / Goal / Long) |
| 2 | EXP002 | `exp002_baseline_horizon_sweep.yaml` | 1,200 | 450 M | on the list; ideal sync, so it should match the V100 statistically (61.3 / 75.8 / 81.0 % at s = 50 / 25 / 10) |
| 3 | EXP005 | `exp005_verify.yaml`, `exp005_delayed_sync_measured.yaml` | 1,200 + verify | 450 M | **not on the list, but needed**: the analyses of EXP006 and EXP007 load EXP005's three conditions (`budget_matched_evaluation.load_all`, `async_horizon_evaluation`) |
| 4 | EXP006 | `exp006_verify_budget.yaml`, `exp006_verify_time_and_sync.yaml`, `exp006_action_budget_matched.yaml` | 1,200 + 100 | 450 M | on the list |
| 5 | EXP007 | `exp007_verify_budget.yaml`, `exp007_verify_exp003.yaml`, `exp007_async_horizon_sweep.yaml` | 2,000 + 140 | 450 M | on the list |
| 6 | EXP010, four conditions | `exp010_phase_a.yaml --arms naive_s10,naive_s25,rtc_s10,rtc_s25` | 1,600 | 605 M | **not on the list, but needed**: EXP011 reuses RTC at β = 5 and naive async from EXP010; runs of the V100 cannot be paired with runs of another machine |
| 7 | EXP011 | `exp011_verify_fixed.yaml`, `exp011_verify_measured.yaml`, `exp011_rtc_guidance_strength.yaml` | 2,400 + 200 | 605 M | on the list |

About 9,600 main episodes. Launchers as used on the V100: `scripts/experiments/run_exp0NN_*.sh`; commands per
experiment: `README.md` and the experiment READMEs.

### 14.2 Decisions to take with the project lead before the measured-latency runs (steps 3–7)

1. **Delay.** These experiments set d = ceil(measured chunk latency × 20 Hz). On the A6000 that is another d than on
   the V100 (about 10 steps for the 450 M policy, 18–20 for the 605 M policy without guidance), so the same configs
   give another experiment (section 9). Either run them as they are and report them as the A6000 series, or fix the
   delay to the V100's values (`delay_source: fixed`) to study the V100's regime. Measure the latency first and put
   both options to the project lead with the measured numbers.
2. **Values in the configs that encode the V100's latency.** `method.execution.initial_delay` (the first delay
   estimate of RTC and the nominal delay of naive async) is 10 in EXP007 and 18 / 20 in EXP010 / EXP011: the median
   delay measured in a verify run on the V100 under the main run's load. With a measured delay on another machine it
   has to be derived again from that machine's verify run and set in a new config or arm (never by editing the
   V100's config in place: it is the record of what was run). The fixed-delay verify arms (`*_d18`, `*_d20`, `*_d27`)
   and the pre-flight geometries are the V100's regime as well.
3. **Load.** Latency depends on how many jobs share the machine. The V100 runs used one rollout job per GPU on four
   GPUs; state the number of GPUs and jobs with every latency.

EXP000 and EXP002 (ideal sync) need none of these decisions.

### 14.3 Keeping the two machines apart

- **Outputs:** the new server's `outputs/` holds only its own runs (section 2.2).
- **Reports:** `reports/` in this repository is the V100's record. Write the new server's tables and figures to
  their own directory with `--reports-dir reports/a6000` (every analysis module of the steps above takes it;
  `horizon_sweep` since 2026-12-03). Do not regenerate `reports/tables` or `reports/figures` in place.
- **Documents:** add a section "Reproduction on the A6000 server" to the README of each reproduced experiment and a
  `reproductions` entry to `experiments/registry.yaml` (server, dates, sweep ids, commits, measured latency and d);
  do not rewrite the V100 results. New decisions and issues go to `docs/decisions.md` / `docs/known_issues.md`.
- **Comparisons:** paired tests only between conditions of one machine. Between machines compare aggregate numbers
  of ideal-sync and fixed-delay conditions, and say that it is a comparison between machines.

### 14.4 Checks that refer to other experiments

The verify runs and check scripts compare with earlier experiments; on a new machine those references must be runs
of the same machine:

- `scripts/experiments/check_exp005_correctness.py` and `check_exp007_correctness.py` compare fixed-delay arms with
  EXP003's experiment A, action for action. Run `exp003_a_correctness.yaml` (80 episodes, LIBERO-Spatial task 0)
  first, or leave these two checks out and say so; the scheduler invariants they also check need no reference.
- `check_exp006_correctness.py` and the gates of EXP006 / EXP007 compare with EXP002 and EXP005 (steps 2–3).
- EXP005 is needed as input of those analyses only. Its own report (`delayed_sync_evaluation`) also shows two
  conditions of EXP003 as references (`exp003_c_main`, `exp003_e_measured`); whether it runs without them was not
  tried, and it is not part of the list.
- EXP011's fixed-delay gate compares β = 5 and naive async with EXP010's fixed-delay verify arms
  (`exp010_verify_fixed.yaml --arms rtc_s10_d18,rtc_s10_d18_rerun,naive_s10_d18,naive_s10_d18_rerun,rtc_s25_d27,naive_s25_d27`,
  48 episodes): run those arms on the new machine before `exp011_verify_fixed.yaml`. Its measured-latency gate and
  the main gate compare settings and first chunks with the `rtc_s10` / `rtc_s25` runs of step 6.
- EXP011's pre-flight: `scripts/evaluation/verify_exp011_rtc_strength.py --skip-exp010-reference` (the comparison
  with EXP010's pre-flight needs that pre-flight on the same machine, which needs the official guidance checkpoints).
- Episodes are not bitwise reproducible between machines; whole-episode equalities are judged within one machine,
  with recorded input images for the splits (K24, K48).

### 14.5 Expected values to compare with (V100)

Ideal sync only, because nothing else is independent of the latency: EXP000 as in the table above; EXP002 61.3 /
75.8 / 81.0 % (s = 50 / 25 / 10; Wilson 95 % intervals about ±4.5 points at 400 episodes). The measured-latency
results of the V100 (sections 7.1 and 7.2) are the reference for what changed, not targets to hit.

### 14.6 Requested addition: the baseline designs with the official checkpoint (project lead, 2026-12-03)

EXP000–EXP007 used `lerobot/smolvla_libero` (450 M parameters). The official QGF / AGF release, and with it
EXP008–EXP011, uses another model, `HuggingFaceVLA/smolvla_libero` (605 M; K36). The project lead wants the baseline
designs that were run with the first checkpoint (EXP000, EXP002, EXP006, EXP007) run with the official checkpoint as
well on the new server.

What exists for the official checkpoint so far (V100, action budget, success %; nothing at s = 50):

| Execution | s = 50 | s = 25 | s = 10 | Source |
|---|---:|---:|---:|---|
| Ideal sync | not run | 64.2 | 68.2 | EXP010 `sync_s25`, EXP009 `vanilla_s10` |
| Action-budget delayed sync | not run | 62.0 | 63.7 | EXP010 `ds_s25`, `ds_s10` |
| Naive async | not run | 34.8 | 38.5 | EXP010 `naive_s25`, `naive_s10` |
| RTC-Identity (β = 5) | not run | 42.5 | 42.5 | EXP010 `rtc_s25`, `rtc_s10` |

The time-limit protocol of EXP005 was not run for this checkpoint as its own experiment; the time-constrained outcome
read from the action-budget rollouts of delayed sync is 55.8 % (s = 25) and 17.5 % (s = 10).

How to set it up:

- These are new experiments, not reproductions: new experiment IDs (from EXP012) in `experiments/registry.yaml`, new
  config files, their own READMEs. Existing configs are the record of what was run and are not edited.
- Config: `defaults.policy: smolvla_hf_libero` and `benchmark.env: {observation_height: 256, observation_width: 256}`
  as in `exp009_official_guidance.yaml` (the checkpoint's input size and the official render size); episodes, seeds
  and limits as in EXP002. The arms of `exp010_phase_a.yaml` are the delayed-sync, naive-async and RTC-Identity
  conditions of this policy at s = 10 / 25 and serve as the template; s = 50 arms have to be added (at s = H naive
  async underflows on every chunk, K34).
- Analysis: `budget_matched_evaluation` (EXP006) and `async_horizon_evaluation` (EXP007) name the configs and arms of
  the first checkpoint inside the module. For a second policy they have to take the configs as arguments; do not copy
  the modules (rule 2 of `AGENTS.md`). `guided_realtime_evaluation` covers the four execution modes of this policy at
  s = 10 / 25 but is tied to EXP009 / EXP010. `horizon_sweep` (EXP002) is generic: it takes any config.
- Latency: on the V100 this policy needs 0.87–0.99 s per chunk without guidance (d = 18–20 steps) against 0.47 s
  (d ≈ 10) for the first checkpoint, which is why every asynchronous chunk at s = 10 was late (K59). Whether that
  holds on the A6000 is what the latency benchmark answers; the decisions of section 14.2 apply here too.
  Measured on 2026-12-03 (section 16.2): 0.56–0.71 s without guidance (d = 12–15) against 0.28–0.32 s (d = 6–7)
  for the first checkpoint, so at s = 10 an asynchronous chunk of this policy is still late (d > s) and one of the
  first checkpoint is not (d < s).
- Execution path of an ideal-sync sweep: EXP002's arms use LeRobot's own action queue (`method: base_s{50,25,10}`);
  the V100 values of this checkpoint (68.2 / 64.2 %) come from the chunk scheduler's `sync` mode with
  `warmup_calls: 2` (EXP009 `vanilla_s10`, EXP010 `sync_s25`). `sync` reproduced `base_s25` episode for episode on
  the first checkpoint (D21). Which of the two the new sweep uses belongs to its specification.
- Ideal sync does not depend on the latency: 68.2 % (s = 10) and 64.2 % (s = 25) on the V100 are the statistical
  reference for a first horizon sweep with this checkpoint on the new server.

## 15. Papers, official code and notes to read before designing an experiment

The list of papers with arXiv ids, venues and code links is `references/README.md` (BibTeX: `references/bibliography.bib`).
The PDFs are not in git (arXiv licences); they are in `references/papers/` and `../paper/` on the V100 server and can be
downloaded again with `curl -L https://arxiv.org/pdf/<id>`.

| Topic | Paper | Official code and where it is here | What this project takes from it | Where it is discussed in this repository |
|---|---|---|---|---|
| Policy | SmolVLA, arXiv 2506.01844 | LeRobot v0.7.0, `third_party/dependencies/lerobot/src/lerobot/policies/smolvla/` | the two LIBERO checkpoints (section 4); H = 50, 10 flow steps | `docs/architecture.md` §2. K21: the paper's LIBERO numbers re-plan after every action (s = 1) and are not comparable with ours; K9: no published success rate for the checkpoint; K36: the two checkpoints are different models |
| Benchmark | LIBERO, arXiv 2306.03310 | hf-libero 0.1.5 (in the venv) | four suites, fixed init states, success check | `docs/experiment_protocol.md` §1–2. K23, K24 (resets and render noise), K33 (robosuite horizon) |
| RTC | Real-Time Execution of Action Chunking Flow Policies, arXiv 2506.07339 | the authors' Kinetix code (`real-time-chunking-kinetix-main/src/model.py`: `realtime_action`, `get_prefix_weights`; V100 workspace, upstream github.com/Physical-Intelligence/real-time-chunking-kinetix) and LeRobot's port `policies/rtc/modeling_rtc.py` | Algorithm 1 (asynchronous loop, delay estimate = max of the last b delays), guidance weight bounded by β (Table 4: β = 5), exponential soft mask | docstring of `src/qguided_rtc/guidance/rtc.py`; D18–D20, D35, D47, D59. K25: LeRobot's port drops the network Jacobian (both variants exist here); K59, K60 |
| QGF | Test-Time Gradient Guidance of Flow Policies in RL, arXiv 2606.11087 (v2 read; `../paper/` holds v1) | `qgf/` in the V100 workspace (github.com/zhouzypaul/qgf @ `60ca92e7`) | the guidance rule; our own implementation `guidance/qgf.py` (EXP004); the official AGF release's QGF baseline (EXP008–EXP010) | `references/notes/critic_training_qgf_agf.md`; D25 |
| AGF | Adjoint Guidance Flow, arXiv 2609.34944 | `third_party/reference_impl/agf` (github.com/jeongsol-kim/agf @ `09ed9a9`) | released critics and AGF M=1 / M=4 networks, sampling rules, suite-level weights of Table 10 | READMEs of EXP008 and EXP009; D37–D45. Where the release differs from the paper or from our protocol: K37 (init states advance), K38 (the episode seed moves fixtures), K39 (300 steps for every suite), K40 (no normalisation by the flow velocity), K41 (QGF not vectorised) |
| Critic recipe | QPILOTS, arXiv 2606.14801 | – | the critic architecture and training recipe that AGF adopts | `references/notes/critic_training_qgf_agf.md` (stated / inferred / not stated, per question); D24 |
| Not used yet | LIBERO-Plus, arXiv 2510.13626; LIBERO-PRO, arXiv 2510.03827 (the benchmark of the AGF paper; another benchmark than LIBERO-Plus) | LeRobot v0.7.0 has a `libero_plus` environment and the checkpoint `lerobot/smolvla_libero_plus` | – | notes in `references/README.md` |

Flagged in `references/README.md` as seen but **not read or verified**: *Q-learning with Adjoint Matching* (arXiv
2601.14234) and *Guided Action Flow: Value-Guided Sampling for Frozen VLA Policies* (arXiv 2607.02092; reportedly
guides a frozen SmolVLA with a critic, so it may be close prior work for value guidance on this policy). Also the
workshop version of AGF with different speed-up figures. Read them before proposing a guidance method as new.

Where to look for what an experiment left open: the "Limitations" (or "Not done") section at the end of each
experiment README, the hypothesis section of EXP010's README (the delay-matched control that was never run), D59 for
the questions EXP011 asks, and section 13 above.

## 16. State on the A6000 server (2026-12-03)

Set up on 2026-12-03 by an agent session on the project lead's request (environment, acceptance checks, latency;
no new experiment and no full benchmark). Machine record: `docs/environment.md` §5; decisions D64; issue K65.

### 16.1 Where things are

| Item | On the A6000 server |
|---|---|
| Workspace (`$QRTC_WORKSPACE`) | `/home/reallab/parkkwanjoon/realtime-execution`; the clone is called `Q-Guided_RTC/` (nothing depends on the name) |
| uv | `$QRTC_WORKSPACE/tools/uv-0.13.7/uv` (D64); the shared `uv` on `PATH` is 0.11.32 and cannot install CPython 3.12.16 |
| Environment | `.venv` from the unchanged `uv.lock`; `verify_environment.sh --smoke` 32 / 32 checks and 12 / 12 smoke tests; 162 / 162 unit tests |
| EGL | EGL k = CUDA k (identity); `python -m qguided_rtc.utils.egl --env-for-gpu <i>` as before |
| Copied from the V100 | nothing yet (2026-12-03). To copy: `checkpoints/` (section 2.2, md5 check there); optional: the V100's records to `outputs_v100/` (not `outputs/`), which also hold the two inputs of the EXP009 pre-flight (section 9, item 4) |
| `outputs/` | only this machine's runs (section 16.3) |
| Git | the account is shared and `~/.gitconfig` names another person: commit with `git -c user.name=reallab -c user.email=reallab@localhost commit` |

### 16.2 Chunk latency (latency benchmark, one idle A6000)

`reports/tables/EXP*` are the V100's; this machine's table is `reports/a6000/tables/latency_benchmark_machines.md`
(`python -m qguided_rtc.analysis.latency_comparison`). Mean ms, d = ceil(mean × 20 Hz):

| Policy | Variant | V100 | A6000, one core (`taskset -c 4`) | A6000, unpinned |
|---|---|---:|---:|---:|
| 605 M, s = 10 | plain sampling | 839 (d 17) | 556 (d 12) | 659 (d 14) |
| | RTC-Identity | 944 (d 19) | 629 (d 13) | 707 (d 15) |
| | official QGF / AGF M=4, ± RTC | 958–1,210 (d 20–25) | TBD | TBD |
| 450 M, s = 25 | plain sampling | 481 (d 10) | 277 (d 6) | 282 (d 6) |
| | RTC-Identity | 534 (d 11) | 313 (d 7) | 320 (d 7) |
| | RTC full VJP | 1,149 (d 23) | 681 (d 14) | 740 (d 15) |

- Rollouts of the 605 M policy (`exp009_verify` Vanilla, two jobs on the machine): 570 ms mean, d = 12 (V100: 885 ms
  with four jobs, d = 18). With eight jobs: TBD.
- The latency is host-bound and depends on the CPU placement by up to ≈ 30 % (K65; `docs/environment.md` §5.3): the
  unpinned numbers mix regimes, the one-core numbers are the best case. All GPUs are on NUMA node 0.
- What it means: 605 M policy d ≈ 12–15 (V100 17–20): still d > s at s = 10 (every asynchronous chunk late, the regime
  of K59 with a shorter re-plan interval) and d < s at s = 25. 450 M policy d ≈ 6–7 (V100 10–13): d < s at s = 10, so
  from these numbers the s = 10 regime of EXP005–EXP007 (RTC chunks late, K35) is not expected with the measured
  latency here; the rollout latency of that policy under a sweep's load is TBD.

### 16.3 Acceptance sequence (section 9, item 4)

| Check | Result | Run (under `$QRTC_OUTPUT_ROOT`) |
|---|---|---|
| unit tests | 162 / 162 (165 / 165 with `test_latency_comparison.py`) | – |
| `verify_environment.sh --smoke` | 32 / 32 checks, 12 / 12 GPU smoke tests | – |
| `smoke_test.yaml` (450 M, 5 episodes) | 5 / 5 (V100: 4 / 5); not action for action the V100's episodes, as expected between GPUs | `EXP000/libero/base/seed_42/run_20261203-224226_smoke_b17bb7` |
| latency benchmark, both policies, unpinned and one core | section 16.2; QGF / AGF variants not measured | `EXP010/.../latency_benchmark/...`, `EXP003/.../latency_benchmark/...` |
| `exp009_verify.yaml` | Vanilla arms only: 4 / 8 and 4 / 8 (V100 Vanilla 3 / 8), the two runs identical in 8 / 8 episodes; six guided arms and the gate pending (`checkpoints/agf_official`) | sweep `EXP009/sweeps/sweep_20261203-224225` |
| `verify_exp011_rtc_strength.py --skip-exp010-reference` | 11 / 11 checks passed (the EXP010 comparison left out by the flag) | `EXP011/verification/rtc_strength_checks.json` |
| `verify_exp009_integration.py`, `verify_exp010_integration.py` | not run: need `checkpoints/agf_official`; the first also the two AGF-environment inputs of section 9, item 4 | – |

To finish the sequence after the checkpoints are copied (resumable; the Vanilla arms are not run again):

```bash
source scripts/setup/env.sh
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp009_verify.yaml --gpus 0,1,2,3,4,5
python -m qguided_rtc.analysis.official_guidance_evaluation --config exp009_verify --gate-only --reports-dir reports/a6000
(eval "$(python -m qguided_rtc.utils.egl --env-for-gpu 0)"; python scripts/evaluation/verify_exp010_integration.py \
   --config configs/experiment/exp010_phase_b.yaml --out $QRTC_OUTPUT_ROOT/EXP010/verification/integration_checks.json)
(eval "$(python -m qguided_rtc.utils.egl --env-for-gpu 0)"; taskset -c 4 python -m qguided_rtc.evaluation.latency_benchmark \
   --config configs/experiment/exp010_phase_b.yaml --set eval.task_ids=[0] method.execution.horizon=10)
```

With `--gate-only` the analysis writes one file, `<reports-dir>/tables/EXP009_verify_integrity.json`, so the V100's
`reports/tables/EXP009_verify_integrity.json` stays as it is.

### 16.4 Decided on 2026-12-04, and what is still open

- **Delay: measured (option A), a new A6000 series** (project lead, D65); not paired with the V100's measured runs.
- **CPU placement: unpinned**, 8 OpenMP threads per job, one job per GPU on eight GPUs: EXP012 compared it with one
  physical core per job, and by the rule fixed beforehand pinning was not adopted (D65, K65,
  `experiments/EXP012_a6000_job_placement/README.md`). Median d under that load: 450 M 7 (naive) / 8 (RTC-Identity),
  605 M 13 / 14.
- **Order:** EXP012 (done) → ideal-sync runs (running since 2026-12-05 23:20 on the project lead's go-ahead: EXP000
  and EXP002 reproductions on GPUs 0–3, EXP013 = EXP002's design with the official checkpoint on GPUs 4–7;
  `scripts/experiments/run_exp000_exp002_exp013_ideal_sync.sh`, log to `outputs/A6000_ideal_sync_<time>.log`) →
  the measured-latency series.
- Open: `initial_delay` of every measured-latency experiment, from its own verify run under the main run's load (14.2,
  item 2; EXP012's d are candidates); new A6000 configs for EXP005–EXP007, the four EXP010 conditions and EXP011
  (the V100's configs stay as they are); the analysis modules of EXP006 / EXP007 to be parametrized for the
  official-checkpoint designs (14.6).

## 17. The A6000 server's commits on the V100 server (2026-12-06)

The project lead pulled the A6000 server's commits into the V100 clone on 2026-12-06 (merge `ffdb450`). What was
checked and changed so that they run on the V100 server (4 × Tesla V100, one NUMA node, 20 cores × 2 threads):

| Item | State on the V100 server |
|---|---|
| Environment | nothing to install: the pull changed no dependency, lock file or setup script. `bash scripts/setup/verify_environment.sh`: 0 failures; unit tests 183 passed; `python -m pytest tests/smoke`: 12 passed |
| Earlier results | the EXP011 tables regenerated on the merged tree are identical to the committed ones |
| `scripts/analysis/experiment_status.py` | `python scripts/analysis/experiment_status.py` (one row per arm of every config with runs, about 5 s), `... EXP011`, `... exp010_phase_a --per-suite --paired`. Read-only. Shown by default are full-benchmark arms (400 episodes per arm); verification, pilot and validation runs and small experiments are counted in a footer and shown with `--all`; the two base policies are listed in separate blocks, and `--lerobot` / `--huggingface` show one of them (project lead, 2026-12-06). It failed in a shell with another environment active (the Kinetix `.venv`): it now runs itself again with this repository's `.venv/bin/python`, so any `python` starts it and `env.sh` need not be sourced |
| Sweeps of configs that list GPUs 0–7 (`exp012_*`, `exp013_*`) | `sweep.py` crashed with `KeyError: 4`. Now GPUs of `sweep.gpus` that the machine does not have are left out with a notice (4 jobs at a time instead of 8); GPUs named with `--gpus` must exist. The manifest records the GPUs used |
| `sweep.cpu_pinning: physical_core_per_gpu` | resolves on this machine (dry run: GPUs 0–3 → cores 1–4 with their sibling threads 21–24); `taskset` is installed. No V100 run has used it |
| `metadata.json: system.cpu_affinity` | recorded by every run from now on (all 40 CPUs when a job is not pinned). The runs up to EXP011 do not have it |
| EXP013 config (`exp013_official_horizon_sweep.yaml`) | runs: one episode of `base_s10` with the official checkpoint in a scratch output directory (success, 881 ms per chunk, video written). The experiment itself was **not** started here |
| The two A6000 launchers (`run_exp012_placement.sh`, `run_exp000_exp002_exp013_ideal_sync.sh`) | stop at once on a machine with fewer than eight GPUs. They are the A6000's plan: here the second one would run EXP000 a second time and find EXP002 complete |
| `latency_comparison`, `placement_check`, `reports/a6000/` | the A6000's analyses and record; nothing to run here. The V100's analyses keep writing to `reports/` |

To run EXP013 (ideal sync, official checkpoint, s = 50 / 25 / 10, 1,200 episodes) on the V100 server:

```bash
source scripts/setup/env.sh
python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp013_official_horizon_sweep.yaml   # GPUs 0-3 here; resumable
python -m qguided_rtc.analysis.horizon_sweep --config configs/experiment/exp013_official_horizon_sweep.yaml
```

This is a full-benchmark run and needs the project lead's go-ahead. It would be a second run of an experiment that is
registered for the A6000 server: its tables go to `reports/` (the V100's record) next to the A6000's in
`reports/a6000/`, and ideal sync does not depend on the latency, so the two are replicates that agree statistically,
not bit for bit. On the V100 the official checkpoint has ideal sync at s = 10 (68.2 %, EXP009) and s = 25 (64.2 %,
EXP010) from the chunk scheduler's sync mode; s = 50 has not been run in any mode.

EXP012 is specific to the A6000: its arms carry that machine's delays (`initial_delay` 12 / 13 for the 605 M policy,
6 / 7 for the 450 M one; on a V100 the delays are about 18 / 20 and 10). A placement check of the V100, which would
bear on the job-to-job latency differences of K62, needs its own arms and is a new experiment; it is not prepared.
