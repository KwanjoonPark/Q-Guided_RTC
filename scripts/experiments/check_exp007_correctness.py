"""EXP007 correctness checks on recorded runs (nothing is re-run). Run from the workspace root with env.sh sourced.

verify:
  1. EXP003 reproduction: naive_s25_d10 / rtcid_s25_d10 with the EXP007 code == EXP003 Experiment A (bitwise)
  2. fixed d = 10, s = 10, first chunk held: action_steps run == env_steps run action for action up to the env_steps
     run's end (naive and RTC-Identity, libero_object / libero_10 task 0)
invariants (verify budget arms, or all 2,000 main episodes with --arms main), per episode:
  counters      holds = first-chunk holds + underflow holds; env steps = actions + holds; actions = recorded
  termination   success, or exactly the action budget (ending on an action); below the safety cap; success flag
  first chunk   held for its own measured d, then executed from index 0
  alignment     every later chunk starts at index d_actual at its release step; indices advance by one per step
  requests      next request when the current chunk reached index s (late chunks: at once, d > s); release = request + d
  delays        d = ceil(latency x 20) (measured)
  RTC           every later chunk guided; d_est = min(max(last 10 delays or [10]), H - request index); deadline
                misses = chunks with d > d_est
  underflow     a hold after the first chunk only when the current chunk is used up (index H - 1 just before)
  frames        raw video frames = env steps
Usage: python scripts/experiments/check_exp007_correctness.py [--arms verify|main]
"""

import argparse
import os
import glob
import math

import av
import numpy as np
import pandas as pd

OUT = os.environ.get("QRTC_OUTPUT_ROOT", "outputs")  # source scripts/setup/env.sh first
H = 50


def load(pattern, suite=None, task0=True):
    fs = sorted(glob.glob(f"{OUT}/{pattern}"))
    if not fs:
        raise FileNotFoundError(pattern)
    e = pd.concat([pd.read_csv(f).assign(run=f.rsplit("/", 1)[0]) for f in fs])
    if suite is not None:
        e = e[e.suite == suite]
    if task0:
        e = e[e.task_id == 0]
    return e.sort_values(["suite", "task_id", "episode_index"]).reset_index(drop=True)


def traj(r):
    return np.load(f"{r.run}/{r.trajectory_path}", allow_pickle=True)


def frames(r):
    with av.open(f"{r.run}/{r.raw_video_path}") as c:
        return sum(1 for _ in c.decode(video=0))


def check_episode(r, s, measured, rtc, init_est=10):
    with traj(r) as z:
        src, idx = z["executed_source_chunk"], z["executed_chunk_index"]
        req, rel = z["chunk_request_step"].astype(int), z["chunk_release_step"].astype(int)
        start, d = z["chunk_start_index"].astype(int), z["chunk_d_actual"].astype(int)
        lat, dest, rqi, guided = z["chunk_latency_ms"], z["chunk_d_est"], z["chunk_request_index"], z["chunk_guided"].astype(bool)
        budget, cap = int(z["action_budget"]), int(z["env_step_cap"])
    n, acts, holds = int(r.n_steps), int((src >= 0).sum()), int((src < 0).sum())
    ok = {}
    ok["counters"] = (holds == int(r.hold_steps) == int(r.first_chunk_hold_steps) + int(r.underflow_steps)
                      and n == acts + holds == len(src) and acts == int(r.executed_actions))
    if budget > 0:
        ok["termination"] = ((bool(r.success) and acts <= budget) or (acts == budget and src[-1] >= 0)) and n < cap \
            and r.termination_reason in ("success", "timeout")
    ok["success_flag"] = bool(r.success) == bool(r.success_check)
    ok["first_chunk"] = start[0] == 0 and bool((src[: min(d[0], n)] < 0).all()) and (n <= d[0] or (src[d[0]] == 0 and idx[d[0]] == 0))
    al = True
    for c in range(len(req)):
        steps = np.flatnonzero(src == c)
        if steps.size:
            al &= steps[0] == rel[c] and idx[steps[0]] == (0 if c == 0 else d[c]) and start[c] == (0 if c == 0 else d[c])
            al &= bool(np.all(np.diff(idx[steps]) == 1)) and bool(np.all(np.diff(steps) == 1))
    ok["alignment"] = bool(al)
    ok["requests"] = bool(np.all(rel == req + d)) and all(req[c + 1] == rel[c] + max(0, s - start[c]) for c in range(len(req) - 1))
    if measured:
        ok["delays"] = all(di == math.ceil(li * 20 / 1e3 - 1e-9) for li, di in zip(lat, d))
    if rtc:
        est_ok = True
        for c in range(1, len(req)):
            exp = min(max(list(d[1:c])[-10:] or [init_est]), H - int(rqi[c]))
            est_ok &= bool(guided[c]) and int(dest[c]) == exp
        ok["rtc_estimate"] = bool(est_ok) and int(r.deadline_misses) == int(sum(d[c] > dest[c] for c in range(1, len(req)) if guided[c]))
    under = np.flatnonzero((src < 0) & (np.arange(n) >= rel[0]))
    ok["underflow"] = all(idx[k - 1] == H - 1 or src[k - 1] < 0 for k in under)
    ok["frames"] = frames(r) == n
    late = int(sum(d[c] > s for c in range(1, len(req))))
    return ok, {"late": late, "chunks": len(req) - 1, "underflow": int(r.underflow_steps), "miss": int(r.deadline_misses) if rtc else 0,
                "over_990": n > 990, "lat": list(lat)}


def check_arm(b, s, measured, rtc):
    bad, tot = 0, {"late": 0, "chunks": 0, "underflow": 0, "miss": 0, "over_990": 0, "lat": []}
    for _, r in b.iterrows():
        ok, st = check_episode(r, s, measured, rtc)
        for k in ("late", "chunks", "underflow", "miss", "over_990"):
            tot[k] += st[k]
        tot["lat"] += st["lat"]
        if not all(ok.values()):
            bad += 1
            print("   FAIL", r.episode_id, [k for k, v in ok.items() if not v])
    lat = np.array(tot["lat"])
    return (f"episodes {len(b)}, failures {bad}; terminations {b.termination_reason.value_counts().to_dict()}; SR {b.success.mean():.3f}; "
            f"late chunks (d > s) {tot['late']}/{tot['chunks']}; deadline misses {tot['miss']}; underflow steps {tot['underflow']}; "
            f"> 990 env steps {tot['over_990']}; latency median {np.median(lat):.0f} p95 {np.percentile(lat, 95):.0f} ms")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--arms", choices=["verify", "main"], default="verify")
    a = cli.parse_args()
    if a.arms == "verify":
        print("== 1. EXP003 Experiment A reproduction (fixed d = 10, s = 25)")
        for arm in ("naive_s25_d10", "rtcid_s25_d10"):
            x = load(f"EXP003/libero/{arm}/seed_42/run_*_A_*/episodes.csv", "libero_spatial")
            y = load(f"EXP007/libero/{arm}/seed_42/run_*_verify_*/episodes.csv", "libero_spatial")
            bit = 0
            for (_, ra), (_, rb) in zip(x.iterrows(), y.iterrows()):
                with traj(ra) as za, traj(rb) as zb:
                    bit += np.array_equal(za["chunks_norm"], zb["chunks_norm"]) and np.array_equal(za["executed_actions_norm"], zb["executed_actions_norm"])
            print(f"  {arm}: success {int((x.success == y.success).sum())}/10, steps {int((x.n_steps == y.n_steps).sum())}/10, "
                  f"chunks+actions bitwise {bit}/10")
        print("== 2. fixed d = 10, s = 10, first chunk held: action_steps vs env_steps")
        for m in ("naive", "rtcid"):
            for suite in ("libero_object", "libero_10"):
                x = load(f"EXP007/libero/{m}_s10_d10_fixed_time/seed_42/run_*_verify_*/episodes.csv", suite)
                y = load(f"EXP007/libero/{m}_s10_d10_fixed_budget/seed_42/run_*_verify_*/episodes.csv", suite)
                prefix, same_s, ext, div = 0, 0, 0, []
                for (_, ra), (_, rb) in zip(x.iterrows(), y.iterrows()):
                    with traj(ra) as za, traj(rb) as zb:
                        n = int(ra.n_steps)
                        ea, eb = za["executed_actions_norm"], zb["executed_actions_norm"][:n]
                        same = len(eb) == n and np.array_equal(ea, eb) and np.array_equal(za["executed_source_chunk"], zb["executed_source_chunk"][:n])
                    prefix += same
                    if not same:
                        div.append((ra.episode_id, next((i for i in range(min(len(ea), len(eb))) if not np.array_equal(ea[i], eb[i])), None)))
                    if ra.success:
                        same_s += bool(rb.success) and int(rb.n_steps) == n
                    else:
                        ext += int(rb.n_steps) > n
                print(f"  {m} {suite}: prefix identical {prefix}/10 {div}; time successes {int(x.success.sum())} identical {same_s}; "
                      f"time timeouts {int((~x.success.astype(bool)).sum())} continued {ext}; SR {x.success.mean():.1f} -> {y.success.mean():.1f}")
        arms = [("naive_s10_d10_fixed_budget", 10, False, False), ("rtcid_s10_d10_fixed_budget", 10, False, True),
                ("naive_s10_d10_fixed_time", 10, False, False), ("rtcid_s10_d10_fixed_time", 10, False, True),
                ("naive_s50_measured_budget", 50, True, False), ("rtcid_s10_measured_budget", 10, True, True)]
        tag = "verify"
    else:
        arms = [(f"naive_s{s}_action_budget", s, True, False) for s in (50, 25, 10)] + [(f"rtcid_s{s}_action_budget", s, True, True) for s in (25, 10)]
        tag = "main"
    print(f"== invariants ({a.arms})")
    for arm, s, measured, rtc in arms:
        b = load(f"EXP007/libero/{arm}/seed_42/run_*_{tag}_*/episodes.csv", task0=(tag == "verify"))
        print(f"  {arm}: {check_arm(b, s, measured, rtc)}")


if __name__ == "__main__":
    main()
