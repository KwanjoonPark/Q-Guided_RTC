"""EXP005 correctness checks (recorded runs only; nothing is re-run).

1. delay 0 (+2 untimed warm-up calls) == EXP002 sync, s = 50 / 25 / 10 (libero_spatial task 0, verify runs)
2. fixed d = 10, s = 25 == EXP003 delayed sync (Experiment A): success, steps, holds, chunks + executed actions bitwise
3. measured-latency scheduler invariants on every episode of the given arms:
   d = ceil(latency x 20 Hz) per chunk; hold steps = sum of the delays (truncated at the episode end) = recorded holds;
   release = request + d; next request = release + s (replan period); the first chunk is held too; raw video frames
   = env steps; the episode ends at success or at the suite's step limit (holds included).
Usage: python scripts/experiments/check_exp005_correctness.py [--arms verify|main]   (env.sh sourced)
"""

import argparse
import os
import glob
import math

import av
import numpy as np
import pandas as pd

OUT = os.environ.get("QRTC_OUTPUT_ROOT", "outputs")  # source scripts/setup/env.sh first


def load(pattern, task0=True):
    fs = sorted(glob.glob(f"{OUT}/{pattern}"))
    e = pd.concat([pd.read_csv(f).assign(run=f.rsplit("/", 1)[0]) for f in fs])
    if task0:
        e = e[(e.suite == "libero_spatial") & (e.task_id == 0)]
    return e.sort_values(["suite", "task_id", "episode_index"]).reset_index(drop=True)


def check_scheduler(b, s):
    bad, lat_all, first, delays = 0, [], [], set()
    for _, r in b.iterrows():
        with np.load(f"{r.run}/{r.trajectory_path}") as z:
            lat, d = z["chunk_latency_ms"], z["chunk_d_actual"].astype(int)
            req, rel, src = z["chunk_request_step"].astype(int), z["chunk_release_step"].astype(int), z["executed_source_chunk"]
        n = int(r.n_steps)
        ok_d = all(di == math.ceil(li * 20 / 1e3 - 1e-9) for li, di in zip(lat, d))
        exp_holds = sum(min(di, n - q) for q, di in zip(req, d) if q < n)
        ok_h = int((src < 0).sum()) == exp_holds == int(r.hold_steps)
        ok_rel = bool(np.all(rel == req + d))
        ok_req = all(req[i + 1] == rel[i] + s for i in range(len(req) - 1))
        ok_first = bool((src[: d[0]] < 0).all() and src[d[0]] == 0) if n > d[0] else True
        with av.open(f"{r.run}/{r.raw_video_path}") as c:
            frames = sum(1 for _ in c.decode(video=0))
        ok_f = frames == n
        ok_budget = n <= int(r.max_steps) and (bool(r.success) or n == int(r.max_steps))
        checks = [ok_d, ok_h, ok_rel, ok_req, ok_first, ok_f, ok_budget]
        if not all(checks):
            bad += 1
            print("   FAIL", r.episode_id, checks)
        first.append(lat[0])
        lat_all += list(lat)
        delays |= set(d.tolist())
    return bad, np.array(first), np.array(lat_all), sorted(delays)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--arms", choices=["verify", "main"], default="verify")
    a = cli.parse_args()
    if a.arms == "verify":
        print("== 1. delay 0 (+2 warm-up calls) vs EXP002 sync")
        for s in (50, 25, 10):
            x = load(f"EXP002/libero/base_s{s}/seed_42/run_*_sweep_*/episodes.csv")
            y = load(f"EXP005/libero/ds_s{s}_d0/seed_42/run_*_verify_*/episodes.csv")
            cols = ("success", "n_steps", "init_obs_fingerprint", "first_chunk_fingerprint", "action_min", "action_max")
            same = {c: int((x[c].astype(str) == y[c].astype(str)).sum()) for c in cols}
            print(f"  S{s}: {same} | hold steps {int(y.hold_steps.sum())}")
        print("== 2. fixed d=10 s=25 vs EXP003 delayedsync_s25_d10 (Experiment A)")
        x = load("EXP003/libero/delayedsync_s25_d10/seed_42/run_*_A_*/episodes.csv")
        y = load("EXP005/libero/ds_s25_d10_fixed/seed_42/run_*_verify_*/episodes.csv")
        bit = 0
        for ra, pa, rb, pb in zip(x.run, x.trajectory_path, y.run, y.trajectory_path):
            with np.load(f"{ra}/{pa}") as za, np.load(f"{rb}/{pb}") as zb:
                bit += np.array_equal(za["chunks_norm"], zb["chunks_norm"]) and np.array_equal(za["executed_actions_norm"], zb["executed_actions_norm"])
        print(f"  success {int((x.success == y.success).sum())}/10, steps {int((x.n_steps == y.n_steps).sum())}/10, "
              f"hold steps {int((x.hold_steps == y.hold_steps).sum())}/10, chunks+actions bitwise {bit}/10")
        arms = {10: load("EXP005/libero/ds_s10_measured/seed_42/run_*_verify_*/episodes.csv")}
    else:
        arms = {s: load(f"EXP005/libero/ds_s{s}_measured/seed_42/run_*_main_*/episodes.csv", task0=False) for s in (50, 25, 10)}
    print(f"== 3. measured-latency scheduler invariants ({a.arms})")
    for s, b in arms.items():
        bad, first, lat, delays = check_scheduler(b, s)
        print(f"  S{s}: episodes {len(b)}, failures {bad}; first-chunk latency mean {first.mean():.0f} ms vs all chunks median "
              f"{np.median(lat):.0f} (p95 {np.percentile(lat, 95):.0f}, max {lat.max():.0f}); delay steps {delays}; "
              f"SR {b.success.mean():.3f}; hold ratio {b.hold_steps.sum() / b.n_steps.sum():.3f}")


if __name__ == "__main__":
    main()
