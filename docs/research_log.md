# Research log

Chronological, factual. Every result line points to a run directory under `$QRTC_OUTPUT_ROOT`.

## 2026-11-26 — Phase 0: project initialisation and SmolVLA LIBERO baseline

**Inspection.** DGX Station, 4× V100-32GB (sm_70), driver 570 (CUDA 12.8), Ubuntu 20.04, 40 threads, 251 GiB RAM,
1.2 TB free. No LeRobot, LIBERO data or SmolVLA files on the machine. Full record: `docs/environment.md`.

**Sources verified.**
- LeRobot (github.com/huggingface/lerobot): SmolVLA in `src/lerobot/policies/smolvla/`, LIBERO integration in
  `src/lerobot/sim/integrations/libero.py`, evaluation `lerobot-eval` (`scripts/lerobot_eval.py`), RTC in
  `src/lerobot/policies/rtc/`. Pinned release v0.7.0.
- LIBERO for LeRobot = PyPI `hf-libero` (github.com/huggingface/LIBERO), installed by `lerobot[libero]`.
- Checkpoints: `lerobot/smolvla_base` (generic, not LIBERO-finetuned), `lerobot/smolvla_libero` (LIBERO-finetuned,
  revision pinned by LeRobot's LIBERO CI), `HuggingFaceVLA/smolvla_libero` (older, different architecture),
  `lerobot/smolvla_libero_plus` (for LIBERO-Plus later). Chosen: `lerobot/smolvla_libero` @ `a24f1f38` (D3).
- Official config of the chosen checkpoint: chunk 50, execute 50, 10 Euler steps, 2 cameras 256² in training
  (env renders 360², policy resizes/pads to 512²), 8-D state, 7-D action, MEAN_STD normalisation.
- SmolVLA paper (arXiv 2506.01844, Table 2), SmolVLA 0.45B on LIBERO: Spatial 90, Object 96, Goal 92, Long 71,
  avg 87.3 (10 trials per task). Different training recipe from the chosen checkpoint (K9).

**Environment.** torch 2.14.1+cu126 (PyPI 2.15 is CUDA 13: no sm_70, needs driver ≥ 580), other packages pinned to
LeRobot v0.7.0's lock, hf-libero 0.1.5. `verify_environment.sh`: 0 failures.

**Smoke tests.**
- Tests 1–3 (`tests/smoke`, 6 tests): pass. Checkpoint: 500 tensors loaded exactly, 450.0 M params
  (446.8 M bf16, 3.3 M fp32), 0.93 GB after load, 1.08 GB peak. Chunk (1, 50, 7), finite; env-space actions
  within ≈[−1.03, 1.03]. Re-planning happens at steps 0 and 50, as the queue semantics require.
- Test 4 (`configs/experiment/smoke_test.yaml`, libero_spatial task 0, 5 episodes, seed 42), two runs:
  - `EXP000/libero/base/seed_42/run_20261126-172804_smoke_1cc9ff` (before the first commit): 4/5, chunk latency
    mean 468.9 ms, p95 487.6 ms, warm-up chunk 765 ms.
  - `EXP000/libero/base/seed_42/run_20261126-173044_smoke_b6ae83` (commit `93cd8d0`, clean): 4/5, mean 473.0 ms,
    p95 514.1 ms, warm-up 742 ms.
  - Both runs: episodes 0–3 succeed in 82/79/78/83 steps, episode 4 times out at 280 steps; identical per-episode
    outcomes and step counts across the two runs (same seed), latency differs by a few ms.

**EXP000 small-scale baseline** (`EXP000/libero/base/seed_42/run_20261126-173148_baseline3x10_ad2263`, commit
`93cd8d0`, task 0 of libero_spatial / libero_goal / libero_10, 10 episodes each, seed 42):
- Success: spatial 8/10, goal 10/10, libero_10 1/10, overall 19/30 = 63.3% (Wilson 95% CI 45.5–78.1%).
- Inference latency (162 steady-state chunks): mean 472.3 ms, median 466.4 ms, p95 504.0 ms; policy forward
  471.8 ms; warm-up chunk 776.6 ms; model load 5.6 s; GPU peak 1.08 GB; 414 s wall for 30 episodes.
- libero_10 failures all reach the 520-step cap. Videos show policy failures (hovering without grasping, dropping the
  can, wandering), not pipeline faults. One task is not comparable with the paper's Long-suite average (71%).
- Full four-suite cost estimate: ≈1.1–1.5 h per seed per V100 (upper bound ≈2.2 h). Not run (needs approval).

**Diagnostics** (scratch, not part of the baseline):
- EGL device *k* = CUDA device 3−*k* on this machine, so rendering ran on physical GPU 2 while CUDA used GPU 1 (K3);
  added `scripts/setup/egl_devices.py` and `mujoco_egl_device_id` in `metadata.json`.
- Latency profile: bf16 GEMMs use a MAGMA fallback kernel (≈76% of GPU time), ≈14k kernel launches per chunk, GPU
  busy ≈287 ms of ≈450 ms; a float32 cast gives ≈477 ms (K2).

## 2026-11-26 — Demo video convention

Project lead's format for demo videos: instruction at the very top, VLA information top-left, task information
top-right, success/failure shown at the end. Implemented as `qguided_rtc.evaluation.demo_video` (post-processes
LeRobot's raw renders using the run's own records; raw videos untouched) and called automatically by
`libero_eval` (`output.demo_videos: true`). Generated for all completed EXP000 runs (40 videos; 30 for the
baseline run). Runner integration checked with `run_20261126-181954_demo_check_7532bd` (1 episode, dirty tree,
not for reporting).

## 2026-11-26/27 — Phase 0.5: full LIBERO baseline and execution-horizon sweep (EXP002)

**Literature.** SmolVLA (2506.01844) §4.3: simulation results re-plan after every action (s = 1); Table 13 (ablation
models trained from scratch, frozen VLM): s = 1/10/30/50 → 80.3/82.8/70.8/51.8. RTC (2506.07339): s = actions
executed per chunk (§2), s_min = minimum horizon of asynchronous Algorithm 1, real-world H = 50, s_min = 25
(Table 4), synchronous baseline s = 25. LeRobot: `n_action_steps` = s (synchronous); `RTCConfig.execution_horizon`
= RTC guided-prefix end (= paper's H − s). Details: `experiments/EXP002_baseline_horizon_sweep/README.md`.

**Implementation.** Arms `base_s{50,25,10}` change only `--policy.n_action_steps`; per-episode sampling RNG
(D12); rendering on the compute GPU (D13, needs `CUDA_VISIBLE_DEVICES=i,e` because of a robosuite assertion, K19);
task-level resume (`tasks_completed.jsonl`); sweep scheduler and analysis module.

**Pre-flight.** Test A: S50 with LeRobot's global RNG reproduces EXP000 spatial/0 bitwise (10/10 episodes).
Test A2: per-episode RNG is order-independent (bitwise). Test B: s = 50/25/10 execute exactly `chunk[:, :s]` of a
(1, 50, 7) chunk and re-plan at 0, s, 2s. Test C: 4 × 10 tasks. Test D: pilots per arm fine; runtime fit
2.5 s + 36 ms/step + 0.48 s/call → ≤ 8 GPU-h upper bound. Bug found and fixed: EGL logical vs physical ids (K20).

**Sweep.** 12 jobs (3 arms × 4 suites) on 4 V100s, 00:05–01:34 on 2026-11-27, 5.21 GPU-h, all exit 0, commit
`3ebda81`, `$QRTC_OUTPUT_ROOT/EXP002/sweeps/sweep_20261127-000544`.

**Integrity.** 400 unique episodes per arm, no duplicates / failures; env seed, sampling seed, init state and
proprioceptive state identical across arms for 400/400. The pairing gate first failed: 6/400 initial images differed.
Root cause (scratch probes): (a) LIBERO re-samples joint-less objects on every hard reset and init states only hold
`qpos`, so the scene of episode k depends on the reset index (K23, D17) — harmless here because every arm runs each task
in a fresh env in the same order; (b) the 6 cases are pixel noise (≤ 6 uint8 levels in total, K24). Gate changed to
"state exact, images within pixel noise" (D16) with a sensitivity analysis on the 394 exact pairs.

**Results** (Wilson 95% CI): S50 61.3% (56–66), S25 75.8% (71–80), S10 81.0% (77–85). Suites S50/S25/S10:
Spatial 62/73/76, Object 60/80/91, Goal 70/81/86, Long 53/69/71. Paired: S50→S25 +14.5 pts (+8.8, +20.0),
S50→S10 +19.8 pts (+14.0, +25.8), S25→S10 +5.3 pts (+1.0, +10.0), McNemar p 8.6e-8 / 1.6e-13 / 0.026. Cost S50→S10:
policy calls/episode 5.0→19.7, inference/episode 2.33→9.50 s, inference/success 3.80→11.72 s; chunk latency
unchanged (≈ 470–480 ms). Hard at every s: Spatial 5, Long 0, Long 4, Long 6, Goal 6. libero_10/0: 2/4/4 of 10.
All failures were timeouts.

**Takeaways.** The checkpoint's default s = 50 underestimates the policy by ~20 pts on LIBERO; s = 25 or 10 must be
the reference for later methods. On a V100 (d ≈ 10 at 20 Hz) synchronous s = 10 would idle the robot about half of
the time — the case RTC is meant for. Recommendation for Phase 1 in the EXP002 README.

## 2026-11-27 — Demo video location

The project lead opened the run's `videos/` files, which were LeRobot's raw renders; the annotated demos were in a
separate `demo_videos/` folder that the Phase 0.5 report did not point to. All 171 annotated demos were checked
(header present, outcome banner matches `episodes.csv`, frame count = raw + 2 s hold): 0 problems — the issue was
location and reporting. Fix: new runs write the annotated video to `videos/` and move raw renders to `videos_raw/`;
every experiment has `outputs/<EXP>/demo_videos/<method>/<run_id>/…_<SUCCESS|FAILURE>.mp4` + `index.csv`
(hard links; EXP000 41, EXP002 130 + 1 check run). Verified with `run_20261127-020514_video-layout-check_4170c8`.

## 2026-11-27 — Demo videos: every episode, readable names

Project lead's rules: (1) save demo videos of all episodes in every experiment from now on — `output.videos_per_task`
now defaults to `all` (EXP002 as run kept 1 per task; not re-run); (2) no run ids like
`run_20261127-002926_sweep_22ee5d` in human-facing names. The per-experiment collection is now
`outputs/<EXP>/demo_videos/<run label>/<method>/<suite>/task<t>_ep<k>_<RESULT>.mp4` (run label = run tag, `_2`, `_3`
for repeated tags), the overlay shows `EXP002 · sweep` instead of the run id, and run ids appear only in `index.csv`
and in the run directories themselves (kept unique so results are never overwritten).


## 2026-11-27 — EXP002 additional metrics (no new rollouts)

Shared metric module `qguided_rtc.analysis.metrics` (overall / suite / task, paired success steps; reusable for
RTC / QGF / AGF), called from the EXP002 analysis; existing outputs verified byte-identical, 6 tables + 6 figures added.
Control frequency 20 Hz confirmed in configs and robosuite (`control_timestep` 0.05 s). Key results: success step on
common successes unchanged across s (Δ −0.7 / +1.3 / −0.2 steps, CIs include 0) — the benefit of small s is fewer
timeouts, not faster success; NFE / episode 50 → 85 → 197; inference per 100 steps 1.02 → 4.91 s; simulated success
time 7.3–7.5 s of motion, 8.9 → 15.0 s with synchronous inference pauses. Metric definitions: protocol §7.

## 2026-11-27 — Phase 1: RTC integration (EXP003), Experiment A

- Chunk scheduler (simulated async execution), guided RTC processor (full VJP vs LeRobot identity), method / experiment
  configs, unit + smoke tests (commit `ccb6cbd`). Found that LeRobot's `RTCProcessor` drops the network Jacobian (K25);
  both variants are evaluated (D18).
- Experiment A passed: `sync_s25` = EXP002 `base_s25`; d = 0 async = sync and RTC-off = naive, bitwise except one
  episode each, traced by a replay probe to mid-episode pixel-level rendering noise (D21, K24). Two A runs
  (`naive_s25_d0`, `naive_s25_d5`) started while `analysis/metrics.py` had an uncommitted edit (analysis only, not
  imported by the rollout), hence `dirty: true` in their metadata.
- Definitions, metrics and the pairing / equivalence criteria were written down before Experiments B–E (protocol §8).

## 2026-11-27 — Phase 1: EXP003 Experiments B–E and analysis

- Latency benchmark alone on GPU 1, then E (1 job / GPU), then B, C, D (2 jobs / GPU) on GPUs 1–3 (D22); 2,640
  episodes in total, no failed job, every integrity gate passed (pairing with EXP002 included).
- Demo overlay bug: EXP003 videos showed `execute 50` (policy `n_action_steps`, unused by the scheduler) and no delay /
  RTC variant. Fixed in `b618012` before B started; the annotated videos of the 11 runs started earlier (A, first
  three E jobs) were regenerated in place from their raw renders with the committed code (`demo_video --overwrite`;
  raw videos and all numbers untouched). E jobs started after the fix recorded `b618012`; rollout code is identical.
- Results (README): RTC smooths chunk switches (boundary jump −25 % full VJP, −70 % LeRobot) but leaves success at
  d = 10 unchanged (60.5 / 59.2 vs 59.8 % naive); delayed sync 71.2 %, undelayed sync 75.8 %. Full-VJP RTC needs
  1.15 s per chunk (2.4× base) and under measured delay misses 86 % of its deadlines.
- Analysis module `qguided_rtc.analysis.rtc_evaluation` (reuses the EXP002 integrity gate and `metrics`).


## 2026-11-28 — Phase 2: EXP004 critic + QGF (4 tasks)

- Reference check: QPILOTS (2606.14801) read; it is the source of AGF's critic (two 64² views, 4-layer CNN, MLP 128³,
  10 members, ρ = 0.5, SARSA with the pessimistic target, Polyak 0.005, clip 1.0) and of the norm-matched steering
  rule. Stated vs our choices: D24–D25, reading notes.
- Collection: 400 synchronous s = 25 rollouts (init states 10–49, seed 1000), every chunk's policy input recorded.
  Outcomes are lopsided: Spatial 95 / Object 94 / Goal 92 / Long 53 % success, i.e. 5–8 failures for three tasks
  and 0–3 in their validation split (K28).
- Critics (10k updates, ≈ 19 min per task on a V100 after switching the grouped convs to channels-last, 8× faster):
  near-perfect fit on training states, TD error ≈ 100× higher on validation states; Spearman(Q̄, MC) 0.69–0.96
  (mostly time-to-success), first-chunk AUROC 0.68 / – / 0.26 / 0.54, worse than the V(s) control on Goal and Long
  (0.90, 0.83); Q̄ is action-sensitive but does not prefer the policy's own chunk (shuffled-chunk test ≈ 50 %), and the
  candidate test shows no ranking ability (within-state AUROC 0.46–0.75, few informative states). The V(s) control
  run first crashed in validation (no action gradient) and was fixed / re-validated from its checkpoints.
- QGF weight sweep (validation): every weight in AGF's [0.25, 4] lowered success (82.8 % base → 54.7 % at 0.25 → 0 %
  at ≥ 2) while Q̄ rose (0.47 → 0.96) — critic exploitation (K29). Extension to {0.05, 0.1} (D27); selected w* = 0.05.
- Test (A): base 75.0 %, QGF w = 0 75.0 % (35 / 40 bitwise, 5 render-noise divergences), QGF w* 77.5 % (2 / 1
  discordant). (B) naive async 60.0 % vs + QGF 62.5 %; 44 % of the sync critic's squared gradient falls on chunk
  indices that are never executed. No QGF effect is distinguishable from noise.
- Process: the first EXP004 latency-benchmark run failed before timing (missing import, run kept as `failed`); one
  QGF preflight episode (`qgf_preflight`, tag `smoke`) and a 5-rollout pilot preceded the runs.

## 2026-11-29 — Stop-and-go videos for the synchronous EXP002 rollouts

- Verified that every rollout / demo video omits the synchronous inference wait: LeRobot renders after reset and after
  every step and keeps frames[: done + 1], so a video holds exactly n_steps frames at 20 fps (e.g. libero_10/3/0 S10:
  299 frames = 15.0 s of video vs 14.6 s of recorded chunk inference that never appears).
- `qguided_rtc.evaluation.stop_and_go_video` re-times the existing raw videos with the recorded per-chunk latency
  (`latency.csv`) as frozen frames (INFERENCING) between 20 Hz execution frames (EXECUTING), three panels S50 / S25 /
  S10, SUCCESS held for conditions that finish first. No new rollout; existing files only read. It is a visualisation,
  not a hold-action rollout. Episodes (rule: lowest task id per suite whose episode 0 succeeded under all three
  horizons with identical init state, complete latency record and no warm-up chunk): libero_spatial/1, libero_object/1,
  libero_goal/2, libero_10/1. Stop-and-go completion S50 / S25 / S10: 6.85 / 7.85 / 10.70 s, 7.50 / 8.45 / 11.75 s,
  5.35 / 6.05 / 8.50 s, 14.30 / 16.15 / 31.20 s. Output: `outputs/EXP002/stop_and_go/` (+ timeline JSON per video).
- Data limits: EXP002 rendered episode 0 of each task only (D14), so only those episodes can be visualised; task 0's
  episode 0 contains each job's warm-up chunk (not a steady-state latency) and is excluded; latencies were measured
  with 4 concurrent jobs (K22); `latency.csv` stores durations per chunk, not wall-clock timestamps, so simulator
  overhead between steps is not reconstructed (the clock is the 20 Hz control clock); the observation after the final
  step is not in LeRobot's video, so the SUCCESS frame is the last recorded observation.

## 2026-11-29 — Phase 0.5 supplement: EXP005 measured-latency delayed sync

- Scheduler: delayed sync now holds for the first chunk too (`first_chunk_delay`) and runs 2 untimed warm-up
  predictions per process (`warmup_calls`, private generator); holds are real env steps with a zero end-effector
  delta and the last gripper command, counted in the step limit (D28–D30). One job per GPU on GPUs 1–3.
- Correctness (`exp005_verify.yaml`, libero_spatial task 0; `scratch/check_exp005_correctness.py`): d = 0 + warm-up
  reproduces EXP002 sync at s = 50 / 25 / 10 (success, steps, fingerprints 10 / 10; one render-noise split, K24);
  fixed d = 10 at s = 25 reproduces EXP003 delayed sync bitwise (10 / 10). On all 1,200 main episodes: d = ceil(latency
  × 20) for every chunk, hold steps = recorded, replan period s + d, first chunk held, video frames = env steps,
  episodes end at success or exactly at the step limit — 0 violations. Hold probe: 0.21 mm drift at rest, ≈ 16 mm coast
  after a fast motion (K31).
- Scope: task 0 of each suite first, then all 40 tasks at the project lead's request (D31); the sweep resumed.
- Results (400 paired episodes per condition): Sync 61.3 / 75.8 / 81.0 % vs delayed sync 60.2 / 69.0 / 56.0 %
  (S50 / S25 / S10); paired Δ −1.0 (n.s.), −6.8 (Holm p = 0.010), −25.0 pts (p < 0.001). Under delayed sync S25 > S50
  (+8.7, p = 0.010) and S25 > S10 (+13.0, p < 0.001). Latency 489–497 ms mean (p95 ≈ 560), d 10.4–10.5 steps mean;
  hold ratio 18.5 / 30.7 / 51.7 %, completion 8.8 / 10.4 / 12.8 s vs 7.3 / 7.5 / 7.5 s synchronous.
- On common successes the extra steps are the holds (Δ steps +32 / +61 / +121, Δ hold +33 / +63 / +129). Lost
  episodes at S10: 69 / 121 budget-consistent (Object 33 / 100: 280-step limit, K32), 52 had Sync's amount of motion
  and still failed. EXP002's completion estimate (steps / 20 + inference) matches the measurement on common
  successes within 0.4 s on average.
- Videos: 1,200 annotated demo videos (+ 50 verify) in `outputs/EXP005/demo_videos/`; comparison videos
  (DS S50 / S25 / S10, Sync vs DS 2 × 3, DS S25 vs measured RTC-Identity S25) in `outputs/EXP005/comparison_videos/`.
- Process: the first Sync-vs-DS comparison render went to `outputs/EXP002/comparison_videos/` (output defaults to
  the first panel's experiment); re-rendered with `--out-dir outputs/EXP005/comparison_videos` and the misplaced
  copy removed.

## 2026-11-30 — Phase 0.5 supplement: EXP006 action-budget-matched delayed sync

- Question from EXP005: how much of the short-horizon drop under measured-latency delayed sync is the step budget the
  holds consume? EXP006 reruns EXP005's three arms (1,200 episodes) with the suite limit L counted in non-hold
  actions (`timeout_protocol: action_steps`, holds on top, env-step safety cap 4 L; D32). EXP002 / EXP005 unchanged.
- Found while checking internal timeouts: robosuite's horizon (1000 incl. 10 settle steps) would raise after 990
  policy steps (K33); LeRobot's rollout loop and `LocalVectorEnv` truncate at the vector env's `_max_steps`. All three
  are raised per rollout at runtime; nothing external is edited.
- Correctness (`exp006_verify_*.yaml`, 100 episodes; `scratch/check_exp006_correctness.py`): d = 0 reproduces EXP002
  sync (render-noise splits at later re-plans: 0 / 1 / 4 of 10 at S50 / S25 / S10, D33); the time-constrained mode with
  the new code is bitwise EXP005; fixed d = 10 under both protocols is identical action for action up to the
  time-constrained end (20 / 20); counters, budget, frames, delays: 0 violations on all 1,200 main episodes; 26 main
  episodes ran past 990 env steps; no safety-cap endings.
- GPUs 0–3 (GPU 0 cleared by the project lead, D34); latency 487–491 ms mean (EXP005 489–497), d 10.3 steps mean.
- Results (400 paired episodes per condition): Sync 61.3 / 75.8 / 81.0, TC-DS (EXP005) 60.2 / 69.0 / 56.0, AB-DS
  (EXP006) 60.5 / 71.5 / 78.5 % (S50 / S25 / S10). TC → AB: +0.2, +2.5 (n.s.), +22.5 pts (100 / 10, Holm p < 0.001);
  Object S10 33 → 81 %, Long S10 47 → 76 %. Sync → AB: −0.8, −4.2, −2.5 pts (none significant after Holm). Under the
  action budget S10 > S25 > S50 again (+7.0 / +11.0 pts).
- 57 % of EXP005's S10 failures recover, 82 of 100 only after the old limit; EXP006 rollouts cut at L reproduce
  EXP005's SR within 1 point (within-rollout view), so the change comes from the extra time, not from a different
  latency run. Completion of successes 8.8 / 11.0 / 15.5 s (sync 7.3–7.5 s); on common successes the extra env steps
  are holds (Δ actions ≈ 0). By available time T: S50 leads up to ≈ 10.5 s, S25 ≈ 16.5–24 s, S10 from ≈ 24 s.
- Videos: 1,200 annotated demo videos (+ 100 verify) with env step / action budget / hold counters in
  `outputs/EXP006/demo_videos/`; comparison videos (AB-DS S50 / S25 / S10, EXP005 vs EXP006 2 × 3, EXP002 / EXP005 /
  EXP006 3 × 3, EXP005-failure → EXP006-success recoveries) in `outputs/EXP006/comparison_videos/`.

## 2026-12-01 — EXP007 naive async and RTC-Identity with measured latency

- 2,000 episodes: naive async at s = 50 / 25 / 10 and RTC-Identity at s = 25 / 10. Settings: measured latency only,
  first chunk held then index 0, EXP006's action budget (actions run while a chunk is computed count). EXP003's
  scheduler and RTC unchanged otherwise (D35). The time-constrained outcome and SR(T) are derived from the same rollout (D36).
- Correctness (`exp007_verify_*.yaml`, 140 episodes; `scratch/check_exp007_correctness.py`):
  - EXP003 Experiment A reproduced: RTC-Identity bitwise 10 / 10; naive 9 / 10, the tenth a render-noise split (K24).
  - Both timeout rules execute identically up to the time-constrained end (40 / 40).
  - Invariants on all 2,000 main episodes: 0 violations (counters, termination, first chunk, index-d alignment,
    request rule, d = ceil(latency × 20), RTC d_est recomputed, underflow, frames).
- Results, S50 / S25 / S10 (400 paired episodes each):
  - naive 13.0 / 58.0 / 63.2 %, RTC-Id – / 59.0 / 58.0 %, vs AB-DS 60.5 / 71.5 / 78.5 % and sync 61.3 / 75.8 / 81.0 %.
  - AB-DS → async: −12.5 to −20.5 pts at s = 25 / 10 (Holm < 0.001), concentrated in Long (42–46 vs 72–76 %).
  - Naive → RTC: +1.0 (S25) and −5.2 pts (S10, Holm 0.074). Naive S25 → S10: +5.2 (Holm 0.125).
  - Under the time-constrained rule naive S10 beats EXP005's delayed sync S10 (63.2 vs 56.0 %, Holm 0.025).
- Real time:
  - Hold ratio 4–5 % (first chunk only) vs 30–51 % for AB-DS; completion of successes 7.3–7.6 s, the same as ideal sync.
  - Observation-to-action age is unchanged (15.5 / 17.1 vs 14.8 steps at S10): async removes the waiting, not the
    staleness.
  - RTC-Identity: +45–52 ms per chunk, so every chunk is late at s = 10 and 10–19 % of guided chunks miss (K35).
    Chunk-switch jump falls to the within-chunk level (0.25–0.31 vs 0.70–1.07 naive).
  - Naive S50: underflow every chunk; time alignment skips the first d actions (K34).
  - SR(T): async is ahead up to ≈ 15–22 s; AB-DS after that.
- Videos: 2,000 + 140 annotated demo videos in `outputs/EXP007/demo_videos/`. Asynchronous runs show execution and
  inference badges side by side, plus deadline miss and buffer state. 43 comparison videos are in
  `outputs/EXP007/comparison_videos/`.
- Session note: the Claude Code session restarted while the main sweep ran. The sweep (`setsid`) was unaffected:
  20 / 20 jobs, exit 0, finished 05:22.

## 2026-12-01 — EXP008 official AGF code and checkpoints: 4-task reproduction, audit, latency

- Official AGF repository (`09ed9a9`) run unmodified in its own environment (lerobot 0.5.2, torch 2.8) on its own base
  policy `HuggingFaceVLA/smolvla_libero`: Vanilla / QGF / AGF M=1 / AGF M=4 × task 0 of each suite × 50 episodes = 800
  rollouts with the official defaults (300 steps for every suite, 10 executed actions, ideal sync) and the paper's
  Table 10 weights (D37). Integrity gate 17 / 17 (`reports/tables/EXP008_integrity.json`).
- Checkpoint audit: the official base policy and ours are different models (K36): 605 M vs 450 M parameters, 32 vs 16
  VLM layers, action expert × 0.5 vs × 0.75; normalisation statistics equal. All 120 released SmolVLA-LIBERO critic /
  guidance checkpoints load strictly and match the manifest; they belong to the official policy, not to ours.
- Results (4 tasks, 200 episodes per method): Vanilla 63.0 %, QGF 65.5 %, AGF M=1 62.5 %, AGF M=4 63.5 %.
  - Paired against Vanilla: +2.5 [−3.0, +8.0], −0.5 [−5.5, +5.0], +0.5 [−5.5, +6.5] points; McNemar p 0.49 / 1.00 /
    1.00, Holm 1.00; 29–37 discordant pairs per comparison. Nothing is significant, pooled or per task.
  - The sample (about ±5.5 points) cannot detect the paper's +3.6 points (2,000 pairs over 40 tasks): the results
    neither confirm nor contradict it. Task 0 of a suite is not the suite mean the paper reports.
  - Episodes that succeed under both methods finish a median 2 steps earlier with guidance (Wilcoxon p ≤ 0.006).
- Pairing (D38): the official env advances the init state after every success, so equal seeds share the init state in
  only 44–68 % of pairs (all four methods: 1–24 of 50 episodes); the seed also moves the fixtures of the Spatial / Goal
  scenes by up to 15 mm (K37, K38). Every paired statistic is reported by seed and on strictly paired episodes.
- Paper vs released code: guidance is not normalised by the flow velocity (‖g‖ ≈ 1 % of ‖v‖; clip and clamp never
  active in the reference chunks, K40); the released QGF loops over the critic ensemble while the paper times a vmap
  version (K41); LIBERO-10 is evaluated with 300 steps, and all 26 Long successes arrive after step 250 (K39).
- Latency (V100, batch 1, same batch and noise for every mode, D39):
  - Chunk: Vanilla 1004 ms, AGF 1028–1032 (+2.4–2.8 %), QGF with a vmap critic 1082 (+7.8 %), released QGF 1242
    (+23.7 %). Peak GPU memory 1.34 GB → 1.38–1.40 GB.
  - One guidance step: AGF 2.47 ms, released QGF 20.78 ms (8.4×), vmap QGF 6.39 ms (2.6×). Paper Fig. 4b: 0.65 vs
    2.31 ms (3.6×). This is a per-step figure; per chunk released QGF is 1.20× AGF.
  - d = 21 control steps per chunk with this policy on this GPU.
- Integration: our adapter reproduces the official guidance on identical step inputs (|ΔQ| ≤ 4.5e-8, |Δg| ≤ 1.2e-7).
  End to end, our LeRobot v0.7.0 pipeline differs from the official one by 0.009–0.041 in the chunk already without
  guidance (K42).
- Videos: 800 annotated demo videos in `outputs/EXP008/demo_videos/official/` and 12 four-panel comparison videos of
  strictly paired episodes in `outputs/EXP008/comparison_videos/official/`, all made from the recorded rollouts.
- Not done: 40 tasks, weight sweeps, RTC + AGF, any run beyond 300 steps, any AGF run on `lerobot/smolvla_libero`.
- Session note: the Claude Code session was restarted (connection errors) after the rollouts had finished at 13:37;
  all 16 jobs were complete and none was re-run. Process finding: K43.

## 2026-12-01 — EXP009 official QGF and AGF M=4 in our pipeline: 40 tasks, controlled comparison

- 1,200 episodes: Vanilla / QGF / AGF M=4 × 40 LIBERO tasks × 10 episodes on the official base policy
  `HuggingFaceVLA/smolvla_libero` with the official critics and M=4 guidance networks (frozen), inside our LeRobot
  v0.7.0 pipeline (D41). EXP002's protocol: episode k = init state k, the same reset and sampling seed for every
  method, limits 280 / 280 / 300 / 520, ideal sync, 10 of 50 actions executed, Table 10 weights, released bounds (D42).
- Verification (D43):
  - Pre-flight, 10 checks passed: 40 / 40 task definitions equal in both LIBERO installs, 80 checkpoints = manifest,
    policy batch at reset bit-identical to the official pipeline's, Q / gradient / AGF output within 2.4e-7 of the
    official sampler, flow times and sign, weight 0 bit-identical to plain sampling.
  - Verify run (64 episodes): weight-0 arms equal Vanilla for whole episodes (8 / 8 each); identical configurations
    split in 2 of 24 repeated episodes (render noise, K24 / K44).
  - Gate of the main run passed: pairing 400 / 400, all 12 jobs on `b34c08a` clean, exit 0, 18:52–22:20.
- Results (400 paired episodes per comparison):
  - Success: Vanilla 68.2 %, QGF 70.5 %, AGF M=4 70.8 %. By suite (Spatial / Object / Goal / Long): 64 / 86 / 75 / 48,
    68 / 87 / 76 / 51, 68 / 90 / 76 / 49.
  - Paired vs Vanilla: QGF +2.2 [−1.2, +6.0] pts (35 : 26 discordant, McNemar p 0.31), AGF M=4 +2.5 [−1.5, +6.5]
    (41 : 31, p 0.29); QGF → AGF +0.3 [−3.0, +3.5] (27 : 26). Nothing is significant, pooled or per suite (Holm ≥ 0.87).
  - The intervals contain zero and the paper's +3.6 pts (2,000 pairs): about 40 % power here; neither confirmed nor
    contradicted. The three methods agree in 307 of 400 episodes.
  - Episodes that succeed under both: AGF finishes a mean 4.2 steps earlier than Vanilla (CI [−8.4, −0.2]), QGF +0.8.
- LIBERO-Long and the step budget: successes after step 300 are 8 of 48 (Vanilla), 16 of 51 (QGF), 9 of 49 (AGF).
  Cut at the official 300 steps the suite reads 40 / 35 / 40 instead of 48 / 51 / 49: the sign of QGF's difference
  depends on the limit (neither significant).
- Guidance magnitude over 17,475 guided chunks: ‖g‖ / ‖v‖ per chunk 0.90 % (QGF) and 0.69 % (AGF M=4) on average,
  1.6 % and 2.4 % after the weight; the QGF clip acted in 9 of 88,290 flow steps, the AGF clamp never (K40 confirmed).
- Latency in the rollouts (V100, four jobs): Vanilla 885 ms per chunk, AGF M=4 994 (+108, +12 %), QGF 1,199 (+313,
  +35 %); one guidance step 2.78 ms (AGF) vs 20.50 ms (QGF), 7.4×; d = 18 / 20 / 24 control steps.
- Separate benchmark (one idle V100, same inputs and noise): Vanilla 850 ms, AGF M=4 964 (+114), QGF 1,167 (+316); one
  guidance step 2.64 vs 19.72 ms (7.5×), a whole chunk only 1.21×. 82 ms of each overhead is our guided sampling path
  (`no_grad` instead of inference mode), not guidance (K45): guidance alone costs +31 ms (AGF) and +234 ms (QGF).
  Peak GPU memory 1.41 → 1.45 GB.
- Ideal sync: none of the success rates contains inference time. A chunk takes longer than the 10 executed actions and
  than the guided indices 0–9, so the result says nothing yet about guidance under real delay (K41).
- Not checkable: whether the critics' training rollouts started from the evaluation init states (K46).
- Videos: 1,200 annotated demo videos in `outputs/EXP009/demo_videos/main/` and three-panel comparison videos
  (Vanilla / QGF / AGF M=4, same task and init state) in `outputs/EXP009/comparison_videos/`.
- Not done: AGF M=1, RTC, async, `lerobot/smolvla_libero`, vmap critic, norm matching, weight sweep, second seed, a
  repeated Vanilla arm.
- Session note: the session restarted during verification; a surviving process of the old session made one commit and
  one verify job recorded a dirty tree (K47). The main sweep ran detached and was not affected.

## 2026-12-02 — EXP010 real-time execution with value guidance: Phase A, RTC + guidance, delay-aligned hard mask

- Scope as run: 15 of 23 planned conditions, 6,000 main and 636 verify episodes, on EXP009's base policy, critics and
  M=4 guidance networks (frozen); delay = measured chunk latency, action budget 280 / 280 / 300 / 520 (D46). Phase A
  complete (7 conditions), Phase B for RTC-Identity only (4), Phase C complete (4). The other 8 Phase B conditions
  (delayed sync and naive async + QGF / + AGF M=4) were dropped by the project lead when the plan changed (D55).
- Verification (D49, D54): pre-flight 9 / 9 and Phase C pre-flight 8 / 8 on the real model (sum rule exact, weight 0
  and RTC off bitwise, nothing on frozen indices); EXP007's scheduler and EXP009's ideal sync reproduced; fixed-delay
  equalities in the late-chunk and underflow regimes; all gates passed. Identical configurations split in 12 of 104
  repeated episodes (K48).
- Phase A (Spatial / Object / Goal / Long, all), s = 10 and s = 25:
  - Ideal sync 64 / 86 / 75 / 48 = 68.2 % (EXP009) and 55 / 89 / 72 / 41 = 64.2 %.
  - Action-budget delayed sync 63.7 % and 62.0 %: not significantly below ideal sync (−4.5 pts p 0.073, −2.2 pts
    p 0.38), but 13.0 s and 5.3 s later on episodes both complete; cut at the budget in env steps 17.5 % and 55.8 %.
  - Naive async 38.5 % and 34.8 %: −25.2 [−31.5, −19.2] and −27.3 [−33.8, −21.0] pts against delayed sync.
  - RTC-Identity 42.5 % and 42.5 %: +4.0 [−2.5, +10.2] pts over naive async at s = 10 (p 0.195) and +7.8
    [+3.5, +12.0] at s = 25 (Holm 0.007); boundary jump 1.7–1.8 → 0.42–0.43.
  - Delay 18–20 control steps in every condition, above s = 10 and close to s = 25.
- RTC + value guidance, simple sum `v = v_base + c_RTC + c_value` (D47): AGF M=4 170 and 163 of 400 against RTC's 170
  and 170 (+0.0, −1.8 pts, not significant); QGF 157 and 141 (−3.2 pts p 0.19; −7.3 [−11.0, −3.5] pts, Holm 0.006).
- Structure of the simple sum (K49, K50): the guidance acts on indices 0–9, an asynchronous chunk starts at index
  20–26. Of 179,280 guided actions of later chunks none was executed. On those indices the RTC correction is about
  40–57 times the value correction.
- Phase C, hard mask on the frozen indices with the value window moved to `[d_est, d_est + 10)` (D53): QGF 156 and
  152, AGF M=4 173 and 163. Against RTC −3.5, −4.5, +0.8, −1.8 pts; against the simple sum −0.3, +2.8 (p 0.080), +0.8,
  +0.0 pts. Nothing is significant after Holm.
- Guidance utilization (D56): later chunks 0 % with the simple sum; 78.7 % / 81.0 % (QGF) and 89.0 % / 88.7 %
  (AGF M=4) delay-aligned, 86–89 % and 96–97 % of chunks that were started. 71–74 % (QGF) and 85–86 % (AGF) of the
  correction lies on executed indices. The executed actions change by 0.019–0.044 instead of 0.004–0.006 (shadow
  probe, verify runs). Success does not follow.
- Delay estimate (K55): with QGF the delay (25.5 steps) exceeds half the chunk, the prefix caps d_est, and the chunk
  arrives later than RTC assumed in 48–59 % of chunks; utilization of started chunks falls from 98–99 % at no error
  to 44 % at ≥ +5 steps. With AGF M=4 the estimate is late in 10–12 %.
- Mask only (4 tasks, 8 episodes per condition): the whole value term of later chunks is removed; the actions are
  RTC's, the guidance cost stays (K57).
- Q (K56): the main runs have no unguided reference. Single-chunk probe: delay-aligned guidance raises Q of the
  executed window by +0.0002 to +0.025; the critic's Q is 0.39–0.42 in successful and 0.18–0.19 in failed episodes.
- Latency: RTC 985 ms per chunk, + AGF M=4 1,003–1,032, + QGF 1,233–1,255 (one guidance step 2.8 vs 21 ms). The mask
  and the moved window cost nothing measurable (benchmark 1,235 vs 1,239 ms, 1,011 vs 1,009 ms).
- Hypothesis, not confirmed (K51): RTC + QGF is below RTC because of its extra delay (underflow 8–13 steps per
  episode, deadline misses 48–68 %), not because of the direction of the guidance. For: AGF adds 16–47 ms and loses
  nothing; the simple sum changes executed actions least and loses most; executing 80 % of the guided actions does
  not make QGF worse. Missing: a condition with QGF's delay and no guidance.
- Limits: the delay-aligned window is a distribution shift for critic and guidance network (K58); guidance and its
  latency are not separated; one seed; three commits across the runs (K54).
- Videos: 6,000 annotated demo videos in `outputs/EXP010/demo_videos/<phase>/<condition>/<suite>/`; 264 comparison videos
  (execution modes; RTC / + QGF / + AGF; RTC / simple sum / delay-aligned; s = 10 vs 25) in
  `outputs/EXP010/comparison_videos/`.
- Not done: the 8 dropped conditions, RTC × value interaction, mask only at full scale, a delay-matched control,
  soft masking, re-training for the executed window, a second seed.
- Session notes: job dispatch was paused 11:31–12:22 at the project lead's request and the session restarted once
  during Phase A; no rollout was interrupted. The analysis for Phase C was written after the runs (`d4db26d`).

## 2026-12-03 — EXP010 completed: value guidance under delayed sync and naive async, all 23 conditions

- The project lead restored the eight conditions dropped on 2026-12-02 (D57): action-budget delayed sync and naive
  async, each + QGF and + AGF M=4, s = 10 and 25. 3,200 episodes, 04:14–15:45, 32 jobs, none failed; gate passed.
  EXP010 now has all 23 conditions: 9,200 main and 636 verify episodes (10,400 in the tables with EXP009's three).
- Cross-commit check (K54, D58): the first chunk of an episode is identical across the conditions of one guidance in
  every episode with an identical initial observation (23 condition pairs × 400 episodes; 0–3 episodes per pair
  differ in the rendered observation and are the only differing first chunks).
- Delayed sync + guidance (Spatial / Object / Goal / Long, all), against delayed sync 63.7 % (s = 10) and 62.0 %
  (s = 25):
  - + QGF 69 / 84 / 63 / 47 = 65.8 % and 60 / 83 / 68 / 46 = 64.2 %: +2.0 [−2.2, +6.0] pts (p 0.350) and +2.2
    [−0.5, +5.0] (p 0.281).
  - + AGF M=4 66 / 82 / 67 / 43 = 64.5 % and 63 / 85 / 70 / 41 = 64.8 %: +0.8 [−3.5, +4.8] (p 0.813) and +2.7
    [−1.0, +6.5] (p 0.228).
  - The guidance costs waiting time: QGF finishes 4.38 s and 1.97 s later than Vanilla on episodes both complete,
    AGF M=4 1.59 s and 0.87 s. Cut at the budget in env steps: QGF 7.5 % and 46.5 % against 17.5 % and 55.8 %
    (−10.0 and −9.2 pts, Holm < 0.001); AGF M=4 15.5 % and 54.8 % (not significant).
- Naive async + guidance, against naive async 38.5 % and 34.8 %:
  - + QGF 25 / 39 / 42 / 9 = 28.7 % and 26 / 34 / 50 / 9 = 29.8 %: −9.8 [−15.8, −3.5] pts (Holm 0.010) and −5.0
    [−9.7, −0.5] (p 0.024, Holm 0.342).
  - + AGF M=4 31 / 48 / 52 / 14 = 36.2 % and 28 / 39 / 50 / 13 = 32.5 %: −2.3 [−7.0, +2.8] (p 0.391) and −2.2
    [−5.3, +1.0] (p 0.243).
  - QGF runs with a delay of 25 steps instead of 18 and 3.6–6.1 underflow steps per episode; Vanilla and AGF M=4 have
    no underflow.
- Naive async → RTC with the same guidance: QGF +10.5 [+4.8, +16.5] (s = 10) and +5.5 [+0.7, +10.5] (s = 25);
  AGF M=4 +6.2 [+1.2, +11.5] and +8.2 [+4.5, +12.3]; all four significant after Holm (largest 0.031).
- RTC × value interaction (bootstrap over tasks): QGF +6.5 [−0.5, +13.8] and −2.3 [−8.2, +3.7]; AGF M=4 +2.2
  [−4.5, +9.0] and +0.5 [−3.2, +4.2]. Every interval includes 0. RTC + QGF is at the level of naive async without
  guidance (+0.7 and +0.5 pts).
- Guidance utilization of later chunks: delayed sync 97.5–98.3 % (every chunk runs from index 0); naive async 0 % (0
  of 190,170), like RTC with the simple sum (0 of 179,280).
- Holm values of the RTC pairs changed with the larger family (D58): RTC → RTC + QGF at s = 25 is 0.018 (was 0.006)
  and stays significant; RTC + QGF → RTC + AGF M=4 at s = 25 is 0.138 (was 0.046).
- Latency per chunk: + QGF 1,199–1,255 ms in every mode (Vanilla 872–987), + AGF M=4 989–1,032.
- Hypothesis, still not confirmed (K51): QGF's drop under naive async and RTC comes from its extra delay, not from the
  direction of the guidance. Added evidence: with the same guidance and latency, delayed sync (the robot waits) loses
  no success and executes 98 % of the guided actions; naive async loses 5–10 pts although none of its later guided
  actions is executed. Missing as before: a condition with QGF's delay and no guidance.
- Videos: 9,200 annotated demo videos in `outputs/EXP010/demo_videos/<phase>/<condition>/<suite>/`; 272 comparison
  videos for the new conditions (each mode Vanilla / + QGF / + AGF, naive async vs RTC with the same guidance, one
  guidance in every mode, s = 10 vs 25), 536 in 36 sets in total, in `outputs/EXP010/comparison_videos/`.
- Not done: mask only at full scale, a delay-matched control, soft masking, re-training for the executed window, a
  second seed, ideal sync + guidance at s = 25.

## 2026-12-03 — EXP011 started (RTC guidance strength); preparation for a move to another server

- EXP011 (specification by the project lead, D59): RTC-Identity with max guidance weight β = 1, 3, 10 at s = 10 / 25
  on the official base policy; β = 5 is EXP010's RTC condition, EXP010's naive async the reference without RTC.
- β is the upper bound of a flow-time dependent weight in LeRobot and in the official RTC code alike. With 10 flow
  steps it is the weight in 10 / 5 / 3 / 1 steps for β = 1 / 3 / 5 / 10 (K60).
- Verification before the main run (D60): pre-flight on the real model 12 / 12; fixed-delay verify run: β = 5 at the
  new commit executes EXP010's actions (8 / 8 and 8 / 8 episodes), β = 1e-30 executes naive async's (8 / 8, 7 / 8 + one
  render-noise split); measured-latency verify run passed. No problem found in EXP010's scheduler.
- Same-input probe on the verify run (8 episodes per horizon, not a result of the benchmark): the pull of the
  executed overlap towards the replaced plan is 0.43 / 0.71 / 0.76 / 0.81 for β = 1 / 3 / 5 / 10 at s = 10.
- Main sweep started 2026-12-03 20:54 (24 jobs, 2,400 episodes); results, figures and the report follow.
- Structural facts recorded for the interpretation: under the measured delay of about 20 steps a chunk at s = 10
  executes about 20 actions, not 10 (K59); the latency sits on the boundary between d = 20 and 21 (K62).
- The project lead plans to move to a server with RTX A6000 GPUs. `docs/handoff.md` and D61 prepare it: what to
  copy, what is downloaded again, which results depend on the V100's latency (K63).

## 2026-12-03 — A6000 server: environment, acceptance checks, chunk latency

Requested by the project lead: make the new server ready to reproduce earlier experiments and run new ones, and
measure the latency on the A6000; no new experiment and no full benchmark. Machine record: `docs/environment.md` §5;
D64, K65; state and next steps: `docs/handoff.md` §16. Requests recorded the same day on the V100 side and pulled
here: the reproduction list (D62, handoff §14) and the baseline designs with the official checkpoint (D63, §14.6).

**Server.** `A6000node-1`: 8 × RTX A6000 48 GB (sm_86), driver 570.133.20, 2 × Xeon Silver 4210R (40 threads, two NUMA
nodes; all GPUs on node 0), 502 GiB RAM, `/` 151 GB free after the setup (96 % used, shared). One Unix account shared by
several people; no GPU process of anyone else during the session.

**Environment.** uv 0.13.7 in `$QRTC_WORKSPACE/tools/` (the shared uv 0.11.32 cannot install CPython 3.12.16; D64).
`setup_environment.sh` ran from scratch without an error, including the AGF clone (`09ed9a9`) and the
`HuggingFaceVLA/smolvla_libero` download that had never run from scratch. `uv.lock` unchanged (torch 2.14.1+cu126 runs
on sm_86). `verify_environment.sh --smoke`: 32 / 32 checks, 12 / 12 GPU smoke tests; unit tests 162 / 162 (165 with the
new module). EGL device k = CUDA device k on this machine.

**Chunk latency (latency benchmark; `reports/a6000/tables/latency_benchmark_machines.md`).** One idle A6000, the
handoff's commands. Mean ms (d = ceil(mean × 20 Hz)), pinned to one idle core / unpinned / V100:
- 605 M (`HuggingFaceVLA/smolvla_libero`, s = 10): plain sampling 556 (d 12) / 659 (d 14) / 839 (d 17); RTC-Identity
  629 (d 13) / 707 (d 15) / 944 (d 19). Runs `EXP010/libero/latency_benchmark/seed_42/run_20261203-222739_phase_b_d10f1f`
  (pinned) and `run_20261203-220559_phase_b_2446fd` (unpinned).
- 450 M (`lerobot/smolvla_libero`, s = 25): plain sampling 277 (d 6) / 282 (d 6) / 481 (d 10); RTC-Identity 313 (d 7) /
  320 (d 7) / 534 (d 11); RTC full VJP 681 (d 14) / 740 (d 15) / 1,149 (d 23). Runs
  `EXP003/libero/latency_benchmark/seed_42/run_20261203-223720_E_9a2d53` (pinned) and `run_20261203-221654_E_304894`.
- The latency is host-bound here (K65): 27,244 kernel launches per chunk of the 605 M policy, 85 ms of GPU time in
  ≈ 540 ms. A busy SMT sibling adds 29 %, load on 16 other cores 8.5 % (turbo), the other NUMA node 1.3 % (probe
  `scratch/probe_a6000_chunk_gpu_time.py`, not a result). The unpinned benchmark of the 605 M policy switched between
  ≈ 549 and ≈ 695 ms for plain sampling inside one run, so the pinned run is the clean number and the unpinned one
  shows the spread. `metadata.json` records the CPU affinity from `535b714` on.
- QGF / AGF variants: TBD (`checkpoints/agf_official` not on the server yet). Latency in rollouts under the load of
  a full sweep: TBD.

**Acceptance checks.**
- `smoke_test.yaml` (EXP000, 450 M, LIBERO-Spatial task 0, 5 episodes; `EXP000/libero/base/seed_42/run_20261203-224226_smoke_b17bb7`,
  commit `d0d8eeb`, clean): 5 / 5 in 81 / 79 / 77 / 84 / 79 steps, chunk latency 288 ms mean. The V100's runs: 4 / 5
  (82 / 79 / 78 / 83 steps, episode 4 timed out). Different GPUs do not reproduce episodes action for action
  (handoff §9); 5 episodes are no statistical comparison.
- `exp009_verify.yaml`, the two Vanilla arms only (`vanilla_s10`, `vanilla_rerun_s10`; 16 episodes, GPUs 0 and 1,
  sweep `EXP009/sweeps/sweep_20261203-224225`): 4 / 8 and 4 / 8 (the V100's verify run: Vanilla
  3 / 8). The two runs are identical in all 8 episodes (success, steps, initial-observation and first-chunk
  fingerprints). Chunk latency in the rollouts 570 ms mean, p95 639, d = 12. The six QGF / AGF arms and the gate need
  `checkpoints/agf_official`: not run.
- EXP011 pre-flight (`verify_exp011_rtc_strength.py --skip-exp010-reference`,
  `EXP011/verification/rtc_strength_checks.json`): 11 / 11 checks passed; the comparison with EXP010's recorded
  pre-flight was left out by the flag (another machine). Its geometries are the V100's regime (d = 18 / 20).
- Not run: `verify_exp009_integration.py` and `verify_exp010_integration.py` (need `checkpoints/agf_official`; the
  first also EXP008's official reference and the AGF environment's task dump, handoff §9 item 4).
- No check compared numbers bitwise with the V100's records.

**What this means for the measured-latency designs.** 605 M policy: d ≈ 12–15 instead of 17–20, still above s = 10
(every asynchronous chunk late at s = 10; by the scheduler's rule an asynchronous chunk starts at its index d ≥ 10, so
the official guidance's indices 0–9 would still not be executed after the first chunk) and below s = 25.
450 M policy: d ≈ 6–7 instead of 10–13, i.e. below s = 10: the regime of EXP005–EXP007 at s = 10 changes. The choice
between a measured A6000 series and fixed V100 delays is the project lead's (handoff §14.2, §16.4).

**Commits.** `535b714` (CPU affinity in `metadata.json`), `d0d8eeb` (`analysis.latency_comparison` + tests), `2d0d304`
(`reports/a6000/tables/latency_benchmark_machines.{md,csv}`), docs in the commit that follows. Nothing was pushed.

## 2026-12-04 — A6000 server: measured-latency series chosen; EXP012 (CPU placement); ideal-sync runs prepared

- The project lead chose option A: the measured-latency designs run on the A6000 with this machine's latency, as a new
  series (D65). Because the latency here is host-bound (K65), the CPU placement of the jobs was decided first.
- Code (`aa1f342`): `sweep.cpu_pinning: physical_core_per_gpu` starts each GPU's job under `taskset` on one physical core
  of the GPU's NUMA node; absent or `none` keeps the old behaviour. `2fa956b`: EXP012 configs, launcher and
  `qguided_rtc.analysis.placement_check`, whose decision rule was written down before the runs (D65).
- **EXP012** (`experiments/EXP012_a6000_job_placement/README.md`, `reports/a6000/tables/EXP012_results.md`): naive async
  and RTC-Identity at s = 10, measured delay, task 0 of each suite × 10 episodes, eight jobs at once, for both
  policies, unpinned (8 OpenMP threads) vs pinned (one core, 2 threads); 4 sweeps, 320 episodes, 11:53–12:39, commit
  `3bab3bc`, integrity passed.
  - 450 M: spread of job means 26 → 17 ms, median job p95 − median 87 → 18 ms, mean 358 → 347 ms: pinning better.
  - 605 M: spread 18 → 38 ms, tail 134 → 20 ms, mean 661 → 643 ms: spread criterion fails, pinning not better.
  - By the rule pinning is not adopted; the series runs unpinned. Post hoc (labelled in the README): the LIBERO-Long
    jobs ran partly after the others had ended, which lowers their mean under pinning; restricted to the window with
    all eight jobs running, 605 M still has the larger spread with pinning (16.6 vs 13.4 ms).
  - Delay under eight unpinned jobs, median d: 450 M 7 (naive, 332 ms mean) / 8 (RTC-Identity, 384 ms); 605 M 13
    (624 ms) / 14 (706 ms), 12–23 % above the one-core benchmark. At s = 10 the 450 M chunks mostly arrive in time
    (2–8 % reach d ≥ 10), the 605 M chunks are all late.
- **Ideal-sync runs prepared, not started** (step 2 of the agreed order): EXP013 (new, D63: EXP002's design with
  `HuggingFaceVLA/smolvla_libero`, 256 × 256, `experiments/EXP013_official_horizon_sweep/README.md`) on GPUs 4–7; the
  reproductions of EXP000 (30 episodes) and EXP002 (1,200 episodes) with the V100's configs on GPUs 0–3; unpinned.
  The launch was refused by the session's permission check (a full benchmark needs an explicit go-ahead); waiting for
  the project lead.

## 2026-12-05 — A6000 server: ideal-sync runs started

- On the project lead's go-ahead, `scripts/experiments/run_exp000_exp002_exp013_ideal_sync.sh` started at 23:18:57: EXP013
  (official checkpoint, 1,200 episodes) on GPUs 4–7; the reproductions of EXP000 (30 episodes) and EXP002 (1,200
  episodes) with the V100's configs on GPUs 0–3; unpinned (EXP012). Log `outputs/A6000_ideal_sync_<time>.log`.
  Results: TBD.
- `scripts/analysis/experiment_status.py` (`05ae163`, on the project lead's request): progress and results of any
  experiment from its run directories, also while it runs; success time = action time + inference wait
  (`metrics.success_time`, protocol §7). Jobs started before it record `ade0629`, later ones `05ae163` or this docs
  commit; between them only analysis code and docs changed.

## 2026-12-06 — EXP011 completed on the V100 server: RTC guidance strength

- Main sweep 2026-12-03 20:54 – 2026-12-04 03:14: 24 jobs, 2,400 episodes, none failed; gate passed (settings differ
  from EXP010's RTC runs in β only; first chunk = EXP010's in all 2,390 episodes with an identical initial
  observation). Analysis, 168 comparison videos and the report on 2026-12-06 (the session that was to do it ended
  before the sweep did). Report: `experiments/EXP011_rtc_guidance_strength_ablation/README.md`.
- Success at β = 1 / 3 / 5 / 10: 39.0 / 41.8 / 42.5 / 42.5 % (s = 10), 38.5 / 43.5 / 42.5 / 40.5 % (s = 25); naive
  async 38.5 / 34.8 %. No comparison with β = 5 is significant after Holm. Of 12 comparisons between two β one is
  (β = 1 → 3 at s = 25, +5.0 points, Holm p 0.017).
- Horizon effect SR(s = 10) − SR(s = 25): +0.5 / −1.8 / 0.0 / +2.0 points for β = 1 / 3 / 5 / 10, every interval and
  every interaction with β = 5 includes 0. The hypothesis that weaker guidance brings back the gain at s = 10 is not
  supported.
- Actions: correction / base velocity 0.25 → 0.95 and frozen-prefix distance 0.60 → 0.03 from β = 1 to 10; boundary
  jump 0.65 / 0.42 / 0.43 / 0.46. 3–5 % of the executed actions are in the frozen region (K66). Same-input probe:
  pull of the executed actions towards the old plan 0.43 / 0.71 / 0.76 / 0.81.
- Latency: steady inside a job, different between jobs (median 943–1,036 ms; K62 updated). The β = 1, s = 25 job of
  LIBERO-Long was the slowest (1,036 ms, d ≥ 21 in 98 % of the chunks) and has 17 successes against 26–28 for
  β = 3 / 5; 11 of the 20 successes behind the one significant comparison are from that suite. Exploratory: over the
  24 new jobs, difference in delay against difference in successes from the β = 5 job, Spearman ρ = −0.38 (p = 0.07).
  β and latency are not separated for success; no job was run again (D66).
- Exploratory: failed episodes that end with a nearly constant arm action are far more frequent with RTC than with
  naive async (13–31 % against 4–5 %; Object 29–69 %) and not more frequent at β = 10 than at β = 3 or 5.
- Analysis changes on the way: per-job latency table and figure 14 (`1617234`), figure layout on the main data
  (`cdbac16`), per-job success difference (`56b160c`), end of failed episodes (`1a54383`). The project lead pulled
  the A6000 server's commits into this clone on 2026-12-06 (merge `ffdb450`); the unit tests pass on the merged tree
  (182) and the regenerated EXP011 tables are identical.
- Open, for the project lead: the β conditions at a fixed delay on the full benchmark.

## 2026-12-06 — V100 server: the A6000 server's commits checked and made runnable here

- After the project lead's pull (merge `ffdb450`): environment check 0 failures, unit tests and GPU smoke test pass,
  EXP011's tables regenerate identically, `experiment_status.py` works on the V100's runs.
- One defect on a 4-GPU machine: a sweep of a config that lists GPUs 0–7 crashed (`KeyError: 4`). `sweep.py` now leaves
  out GPUs of `sweep.gpus` that the machine does not have, with a notice; `--gpus` must name existing GPUs.
- The two A6000 launchers stop on a machine with fewer than eight GPUs (they would run EXP000 again here).
- EXP013's config ran for one episode with the official checkpoint (scratch output, not a result). EXP013 was not
  started on the V100: a full-benchmark run for the project lead to decide (`docs/handoff.md` §17).

## 2026-12-06 — EXP014 started: temporal misalignment-aware critic (pilot)

- Specification from the project lead (called EXP013 there; registered as EXP014, D67). Direction of the project:
  observation–action temporal misalignment; the delay-conditioned critic is the training-based baseline.
- Audit of the official training code (`experiments/EXP014_*/README.md` §2). Critic: 10-member ensemble on two 64 × 64
  images and the first 10 actions, SARSA with a pessimistic target, γ 0.99 per step, released at step 10,000. The
  released code trains on env-unit actions and queries with normalised ones; which the released checkpoints used is
  open (to be decided on the new d = 0 rollouts).
- Recording added: the critic's input images of every env step (`output.record_step_observations`, lossless
  integers). Pre-flight at d = 20: holds for 20 steps, requests every 25 steps, later chunks start at index 20;
  4.0 and 8.9 MB for episodes of 142 and 320 steps.
- Collection started: `exp014_collect.yaml`, 6 delays × 4 tasks × 50 episodes (init states 10–49 and 0–9).
