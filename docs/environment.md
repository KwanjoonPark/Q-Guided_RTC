# Environment

## 1. Server inspection (Phase 0-A, 2026-11-26, before any installation)

| Item | Value |
|---|---|
| Host | NVIDIA DGX Station (`reallab-DGX-Station`) |
| OS / kernel | Ubuntu 20.04.6 LTS, Linux 5.15.0-139-generic x86_64 |
| CPU | Intel Xeon E5-2698 v4 @ 2.20 GHz, 1 socket, 20 cores / 40 threads |
| RAM | 251 GiB (≈246 GiB available), swap 2 GiB |
| Disk | `/` (also `/home`): 1.8 TB, 1.2 TB free |
| GPUs | 4 × Tesla V100-DGXS-32GB (compute capability 7.0, sm_70); idle except Xorg/gnome-shell on GPU 0 (~150 MiB) |
| NVIDIA driver / CUDA (driver API) | 570.133.07 / 12.8. No system CUDA toolkit (`nvcc` absent; not needed, torch wheels ship the runtime) |
| Python | system `python3` = miniconda base 3.13.13; `~/.local/bin/python3.12` (uv-managed) |
| Env managers | conda (miniconda3, base + other users' envs), uv 0.13.7 (`~/.local/bin/uv`), venv |
| Git | 2.25.1 (no `git init -b`; use `git symbolic-ref HEAD refs/heads/main`) |
| Existing PyTorch | none in conda base; other researchers' envs: `acg` torch 2.5.1+cu124, `n2s_yub` 2.4.0+cu121 (not touched) |
| Existing MuJoCo / robosuite | only in env `acg` (mujoco 3.2.6, robosuite 1.5.1; not touched) |
| OpenGL / EGL | `libEGL_nvidia.so.570.133.07`, mesa `libEGL_mesa`, `libGL.so.1`; no OSMesa. Headless rendering works with `MUJOCO_GL=egl`; no system package was needed |
| Hugging Face cache | `~/.cache/huggingface` (112 GB of unrelated models); no SmolVLA, SmolVLM or LIBERO files before Phase 0 |
| LIBERO datasets / checkpoints | none on the machine (filesystem search for `*libero*`, `lerobot*`, `*smolvla*` was empty) |
| LeRobot | not installed anywhere |
| Workspace before Phase 0 | `paper/` (RTC + QGF PDFs), `qgf/` (git clone 60ca92e7), `real-time-chunking-kinetix-main/` (zip, own `.venv`), empty `q-guided_rtc/` |

Constraints that drove decisions (details in `docs/decisions.md`):
- **Volta GPU + driver 570.** PyPI torch ≥ 2.9 defaults to CUDA 12.8+/13 wheels; CUDA 13 dropped sm_70 and needs driver ≥ 580.
  The newest wheel with sm_70 kernels that runs on this driver is torch **2.14.1+cu126**.
- **No native bf16 on V100.** SmolVLA runs in bf16 (official); bf16 matmuls work but do not use tensor cores,
  so absolute latencies here are not representative of Ampere/Hopper GPUs.
- Nothing was installed system-wide; no `sudo` was used; no other user's process was touched.

## 2. Installed project environment

- Virtualenv: `q-guided_rtc/.venv` (uv, CPython 3.12.16), created from the committed `uv.lock`.
- Main dependencies: LeRobot v0.7.0 (editable from `third_party/dependencies/lerobot`, extras `libero,smolvla,evaluation`),
  torch 2.14.1+cu126, torchvision 0.29.1+cu126, transformers 5.22.1, hf-libero 0.1.5, robosuite 1.4.0, mujoco 3.8.1,
  numpy 2.2.6, gymnasium 1.4.0, av 15.1.0. Full list: `dependencies.lock.yaml` (curated) and `uv.lock` (complete).
- All packages that also appear in LeRobot v0.7.0's own `uv.lock` are constrained to LeRobot's versions
  (`[tool.uv] constraint-dependencies` in `pyproject.toml`); without that, uv would pick e.g. huggingface-hub 2.4.0
  (LeRobot tested 1.33.0), opencv-python 5.1 (tested 4.14) and protobuf 7 (tested 6).

## 3. Checkpoints and assets

| Artifact | Revision | Location | Size |
|---|---|---|---|
| `lerobot/smolvla_libero` (policy, LIBERO-finetuned) | `a24f1f380461b665158d52acd140152c79e8b36d` | `~/.cache/huggingface/hub/models--lerobot--smolvla_libero` | 865 MB |
| `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` (backbone config/tokenizer) | `4cde9d208e19519c36917aa170fffc7e381aa0ad` | `~/.cache/huggingface/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct` | 6.7 GB (full repo; the setup script now skips `onnx/*`) |
| `lerobot/libero-assets` (meshes/textures, dataset repo) | `0b3ea86be5fe169d0fd036ae63d1070ec09e90f6` | `~/.cache/libero/assets` (path fixed by hf-libero) | 409 MB |
| LIBERO BDDL files + fixed initial states | shipped in hf-libero 0.1.5 | `.venv/lib/python3.12/site-packages/libero/libero/{bddl_files,init_files}` | 14 MB |

| `HuggingFaceVLA/smolvla_libero` (policy of the official AGF code; EXP008–EXP011) | `6721902bc4d61e50a3bfdb11dfb4cb626f05d102` | `~/.cache/huggingface/hub/models--HuggingFaceVLA--smolvla_libero` | 1.22 GB |
| `HuggingFaceTB/SmolVLM2-500M-Instruct` (backbone config/tokenizer of that policy) | `4cde9d208e19519c36917aa170fffc7e381aa0ad` (as cached) | `~/.cache/huggingface/hub/models--HuggingFaceTB--SmolVLM2-500M-Instruct` | 1.9 GB |
| Official AGF release, setting `smolvla_libero` (40 critics, 40 AGF M=1, 40 AGF M=4) | md5 in `metadata/MANIFEST.tsv` | `$QRTC_CHECKPOINT_ROOT/agf_official` | 1.9 GB |
| EXP004 critics (trained here) | runs `run_20261128-135658_critic_fa1dec`, `…_critic-v_8f8e4b` | `$QRTC_CHECKPOINT_ROOT/EXP004/critics` | 662 MB |
| Official AGF code | `09ed9a9e72ad9d3b13b063029794856ee1317d09` | `third_party/reference_impl/agf` (read-only clone) | 65 MB |

No LIBERO demonstration dataset is needed for evaluation; none was downloaded. The last three rows were added in
Phase 2; what must be copied to another machine and what is downloaded again: `docs/handoff.md` §2 and §4.

## 4. Reproducing the environment

On another machine read `docs/handoff.md` §3 first (what is machine-specific, what the V100 forced).

```bash
cd $QRTC_WORKSPACE/q-guided_rtc                   # workspace root = parent of this repo
bash scripts/setup/setup_environment.sh          # clones LeRobot v0.7.0 if missing, uv sync --frozen,
                                                 # writes $LIBERO_CONFIG_PATH/config.yaml, caches checkpoints/assets
source scripts/setup/env.sh                      # every new shell: QRTC_* paths, MUJOCO_GL=egl, activates .venv
bash scripts/setup/verify_environment.sh         # versions vs dependencies.lock.yaml, CUDA, LIBERO EGL render
bash scripts/setup/verify_environment.sh --smoke # + GPU smoke tests 1-3
```

Environment variables (all overridable, defined in `scripts/setup/env.sh`):

| Variable | Default | Purpose |
|---|---|---|
| `QRTC_REPO` | this repository | |
| `QRTC_WORKSPACE` | parent of `QRTC_REPO` | |
| `QRTC_THIRD_PARTY` | `$QRTC_WORKSPACE/third_party` | external clones |
| `QRTC_DATA_ROOT` | `$QRTC_WORKSPACE/data` | datasets, LIBERO config |
| `QRTC_CHECKPOINT_ROOT` | `$QRTC_WORKSPACE/checkpoints` | the official AGF release (`agf_official/`) and our own critics (`EXP004/`) |
| `QRTC_OUTPUT_ROOT` | `$QRTC_WORKSPACE/outputs` | run directories |
| `QRTC_SCRATCH` | `$QRTC_WORKSPACE/scratch` | debugging code |
| `LIBERO_CONFIG_PATH` | `$QRTC_DATA_ROOT/libero/config` | hf-libero `config.yaml` (otherwise `~/.libero`, created via an interactive prompt) |
| `MUJOCO_GL` | `egl` | headless rendering |

Pick a GPU with `CUDA_VISIBLE_DEVICES=<i>` (check `nvidia-smi` first; GPU 0 also drives the X display).

### Headless rendering device (EGL)

MuJoCo/robosuite render through EGL. robosuite takes the EGL device index from `MUJOCO_EGL_DEVICE_ID`, or else
from `CUDA_VISIBLE_DEVICES`, but EGL and CUDA enumerate the GPUs in opposite orders on this machine:

| CUDA device (PCI bus) | 0 (05:00) | 1 (06:00) | 2 (09:00) | 3 (0A:00) |
|---|---|---|---|---|
| EGL device index | 3 | 2 | 1 | 0 |

(`python -m qguided_rtc.utils.egl`; EGL indices 4–8 are DRM/software devices.) With only
`CUDA_VISIBLE_DEVICES=1`, rendering therefore runs on physical GPU 2. To render on the compute GPU:

```bash
eval "$(python -m qguided_rtc.utils.egl --env-for-gpu 1)"   # -> CUDA_VISIBLE_DEVICES=1,2 MUJOCO_EGL_DEVICE_ID=2
```

robosuite asserts that `MUJOCO_EGL_DEVICE_ID` occurs in `CUDA_VISIBLE_DEVICES` (it assumes both use the same
numbering), so the EGL index must also be listed there; torch uses only the first entry (cuda:0 = physical GPU 1).
`EGL_CUDA_DEVICE_NV` reports logical ordinals under `CUDA_VISIBLE_DEVICES`, so the tool queries the mapping in a
child process without it. The sweep scheduler applies this per job (`sweep.colocate_rendering: true`).

## 5. RTX A6000 server (2026-12-03)

The second machine, set up on 2026-12-03 to continue the work (`docs/handoff.md`). Inspection before any installation,
with the items of §1:

| Item | Value |
|---|---|
| Host | `A6000node-1` |
| OS / kernel | Ubuntu 20.04.6 LTS, Linux 5.15.0-139-generic x86_64 |
| CPU | 2 × Intel Xeon Silver 4210R @ 2.40 GHz (turbo 3.2 GHz), 2 sockets × 10 cores × 2 threads = 40 threads; 2 NUMA nodes (node 0: CPUs 0–9, 20–29; node 1: 10–19, 30–39); governor `ondemand` (intel_cpufreq, passive) |
| RAM | 502 GiB, swap 2 GiB |
| Disk | `/` (also `/home`): 3.5 TB, 164 GB free before the setup (96 % used; shared with other users), 151 GB after it; `/mnt/disk1`: 916 GB, 62 GB free |
| GPUs | 8 × NVIDIA RTX A6000 48 GB (compute capability 8.6, sm_86), PCI 1B/1C/1D/1E/3D/3F/40/41; idle except Xorg (4 MiB on each); **all eight attached to NUMA node 0** (`nvidia-smi topo -m`: CPU affinity 0–9, 20–29) |
| NVIDIA driver / CUDA (driver API) | 570.133.20 / 12.8. System CUDA toolkits 12.4 and 12.9 under `/usr/local` and on `LD_LIBRARY_PATH` of the login shell; torch still loads every CUDA library from its own wheels (checked in `/proc/<pid>/maps`: cuBLAS, cuDNN 9.10.2, CUDA runtime 12.6 from `.venv`) |
| Python | system `python3` = Ubuntu 3.8.10; miniconda base 3.13.12 first on `PATH` (with `VIRTUAL_ENV` set to the conda base) |
| Env managers | conda (miniconda3), uv **0.11.32** in the conda base (shared; it offers CPython 3.12 only up to 3.12.13) |
| Git | 2.25.1; `~/.gitconfig` holds another person's identity (the account is shared): commit with `git -c user.name=reallab -c user.email=reallab@localhost commit` as on the V100 |
| Accounts / other users | one Unix account `reallab` shared by several people (their directories under `/home/reallab/`); no GPU process of anyone at inspection time; VS Code / Cursor servers running |
| OpenGL / EGL | `libEGL_nvidia.so.0`, mesa `libEGL_mesa`, `libGL.so.1`; headless rendering works with `MUJOCO_GL=egl` |
| Hugging Face cache | `~/.cache/huggingface` (179 GB of other people's models); no SmolVLA / SmolVLM / LIBERO files before the setup |
| Network | GitHub, PyPI, download.pytorch.org, huggingface.co reachable |
| Workspace | `/home/reallab/parkkwanjoon/realtime-execution` (`$QRTC_WORKSPACE`), repository cloned as `Q-Guided_RTC/` (not `q-guided_rtc/`; `env.sh` derives every path from the clone's location, nothing depends on the name) |

### 5.1 Installed environment

- `uv` 0.13.7 (the V100's version) in `$QRTC_WORKSPACE/tools/uv-0.13.7/` (release tarball from GitHub, sha256
  checked); the shared uv 0.11.32 was not touched (D64). Put it first on `PATH` for the setup:
  `PATH=$QRTC_WORKSPACE/tools/uv-0.13.7:$PATH bash scripts/setup/setup_environment.sh`.
- `scripts/setup/setup_environment.sh` ran from scratch in 3 min 14 s without an error: LeRobot v0.7.0 (`410c095e`)
  and the official AGF code (`09ed9a9`) cloned, `.venv` from the unchanged `uv.lock` (CPython 3.12.16, 153 packages,
  torch 2.14.1+cu126), LIBERO config written, `lerobot/smolvla_libero` @ `a24f1f38`, SmolVLM2-500M-Video-Instruct @
  `4cde9d20` and `HuggingFaceVLA/smolvla_libero` @ `6721902b` downloaded, LIBERO assets (409 MB) downloaded.
  `HuggingFaceTB/SmolVLM2-500M-Instruct` @ `4cde9d20` was fetched when the 605 M policy was first loaded.
- `verify_environment.sh --smoke`: 32 checks OK (every pinned version, both clones, `sm_86` kernels present, LIBERO
  reset and EGL render), GPU smoke tests 12 / 12 passed; unit tests 162 / 162 passed.
- Sizes: `.venv` 8.2 GB, `third_party/` 361 MB, HF models about 4 GB, LIBERO assets 409 MB.

### 5.2 EGL device order

EGL device k is CUDA device k on this machine (the reverse of the DGX): `python -m qguided_rtc.utils.egl` lists EGL 0–7
= CUDA 0–7 and two DRM devices (EGL 8, 9); `--env-for-gpu <i>` gives `CUDA_VISIBLE_DEVICES=<i> MUJOCO_EGL_DEVICE_ID=<i>`.
CUDA's order equals `nvidia-smi`'s (PCI bus order).

### 5.3 Chunk latency on this machine (K65)

Latency benchmark (`qguided_rtc.evaluation.latency_benchmark`, one idle A6000, GPU 0; table generated by
`qguided_rtc.analysis.latency_comparison`: `reports/a6000/tables/latency_benchmark_machines.md`). Mean chunk latency
in ms and d = ceil(mean × 20 Hz):

| Policy | Variant | V100 (one idle GPU) | A6000, pinned to one core (`taskset -c 4`) | A6000, unpinned |
|---|---|---:|---:|---:|
| `HuggingFaceVLA/smolvla_libero` (605 M), s = 10 | plain sampling (inference mode) | 839, d 17 | 556, d 12 | 659, d 14 |
| | plain sampling under `no_grad` | 922, d 19 | 619, d 13 | 682, d 14 |
| | guided sampling path, no guidance | 928, d 19 | 620, d 13 | 689, d 14 |
| | RTC-Identity | 944, d 19 | 629, d 13 | 707, d 15 |
| | official QGF / AGF M=4 (with and without RTC) | 958–1,210, d 20–25 | TBD | TBD |
| `lerobot/smolvla_libero` (450 M), s = 25 | plain sampling (inference mode) | 481, d 10 | 277, d 6 | 282, d 6 |
| | plain sampling under `no_grad` | 521, d 11 | 305, d 7 | 332, d 7 |
| | RTC-Identity | 534, d 11 | 313, d 7 | 320, d 7 |
| | RTC, full VJP | 1,149, d 23 | 681, d 14 | 740, d 15 |

- The QGF / AGF variants need `checkpoints/agf_official`, which is not on this server yet.
- In rollouts (`exp009_verify.yaml`, arms `vanilla_s10` and `vanilla_rerun_s10`, two sweep jobs on GPUs 0 and 1 while a
  smoke run and a pre-flight used GPUs 2 and 3): 436 chunks, mean 570 ms, median 560, p95 639, d = 12. The V100's
  rollouts of the same policy and arm: 885 ms with four jobs (d = 18). Under the load of an eight-job sweep: TBD.
- **The latency is host-bound on this machine (K65).** One chunk of the 605 M policy launches 27,244 CUDA kernels whose
  device time is 85 ms of ≈ 540 ms wall. It therefore depends on the CPU: a busy thread on the same physical core
  (SMT sibling) adds ≈ 29 %, load on many other cores (lower turbo) ≈ 8.5 %, the other NUMA node ≈ 1.3 %. The unpinned
  605 M benchmark switched between ≈ 549 and ≈ 695 ms for plain sampling inside one run; the pinned run is the clean
  number, the unpinned one shows the spread. Runs record `system.cpu_affinity` from commit `535b714` on.
- All eight GPUs are attached to NUMA node 0 (20 of the 40 logical CPUs). The sweep's default `cpu_threads_per_job: 8`
  with eight jobs asks for 64 threads on 40 logical CPUs.
