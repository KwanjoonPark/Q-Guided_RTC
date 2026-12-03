"""EXP006 correctness checks on recorded runs (nothing is re-run). Run from the workspace root with env.sh sourced.

verify:
  1. delay 0 (+ warm-up), action_steps protocol == EXP002 sync, s = 50 / 25 / 10 (libero_spatial task 0)
  2. env_steps protocol with the new code, fixed d = 10, s = 25 == EXP005 verify ds_s25_d10_fixed (bitwise)
  3. fixed d = 10, s = 10: action_steps run == env_steps run action for action up to the env_steps run's end
     (libero_object / libero_10 task 0); identical episodes when the env_steps run succeeded
  4-10 on every episode of the action-budget arms (verify: fixed + measured; main: all 1,200):
     4 holds never increment the action counter, 5 actions are counted exactly (= budget at a timeout),
     6 env steps = action steps + hold steps, 7 no internal timeout before the budget (termination timeout /
     success only; libero_10 runs past robosuite's 1000-step horizon), 8 success ends the episode at once (success
     flag = rollout success, no later steps), 9 the last chunk never exceeds the budget (a timeout ends on the
     budgeted action, not on a hold), 10 raw video frames = env steps; plus d = ceil(latency x 20), release =
     request + d, next request = release + s, first chunk held (measured arms).
Usage: python scripts/experiments/check_exp006_correctness.py [--arms verify|main]
"""

import argparse
import os
import glob
import math

import av
import numpy as np
import pandas as pd

OUT = os.environ.get("QRTC_OUTPUT_ROOT", "outputs")  # source scripts/setup/env.sh first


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


def check_budget_arm(b, s, measured):
    """Checks 4-10 (+ measured-delay invariants) on every episode of one action-budget arm."""
    bad, over_990, reasons, lat_all, delays = 0, 0, {}, [], set()
    for _, r in b.iterrows():
        with traj(r) as z:
            src, req, rel = z["executed_source_chunk"], z["chunk_request_step"].astype(int), z["chunk_release_step"].astype(int)
            lat, d = z["chunk_latency_ms"], z["chunk_d_actual"].astype(int)
            budget, cap = int(z["action_budget"]), int(z["env_step_cap"])
        n, acts, holds = int(r.n_steps), int((src >= 0).sum()), int((src < 0).sum())
        ok = {
            "4_holds": holds == int(r.hold_steps),
            "5_actions": acts == int(r.executed_actions) and (bool(r.success) or acts == budget),
            "6_sum": n == acts + holds == len(src),
            "7_no_internal_timeout": r.termination_reason in ("success", "timeout") and budget == int(r.action_budget)
                                     and cap == int(r.env_step_cap) == int(r.max_steps) and n < cap,
            "8_success": bool(r.success) == bool(r.success_check) and (not r.success or acts <= budget),
            "9_last_chunk": acts <= budget and (bool(r.success) or src[-1] >= 0),
            "10_frames": frames(r) == n,
            "replan": all(req[i + 1] == rel[i] + s for i in range(len(req) - 1)) and bool(np.all(rel == req + d)),
        }
        if measured:
            ok["delay"] = all(di == math.ceil(li * 20 / 1e3 - 1e-9) for li, di in zip(lat, d))
            ok["first_held"] = bool((src[: d[0]] < 0).all() and (n <= d[0] or src[d[0]] == 0))
            lat_all += list(lat)
        delays |= set(d.tolist())
        over_990 += n > 990
        reasons[r.termination_reason] = reasons.get(r.termination_reason, 0) + 1
        if not all(ok.values()):
            bad += 1
            print("   FAIL", r.episode_id, {k: v for k, v in ok.items() if not v})
    extra = f"; latency median {np.median(lat_all):.0f} ms, p95 {np.percentile(lat_all, 95):.0f}" if lat_all else ""
    return (f"episodes {len(b)}, failures {bad}; terminations {reasons}; episodes > 990 env steps {over_990}; "
            f"delays {sorted(delays)}{extra}; SR {b.success.mean():.3f}; hold ratio {b.hold_steps.sum() / b.n_steps.sum():.3f}")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--arms", choices=["verify", "main"], default="verify")
    a = cli.parse_args()
    if a.arms == "verify":
        print("== 1. delay 0 (+2 warm-up calls), action_steps protocol vs EXP002 sync")
        cols = ("success", "n_steps", "init_obs_fingerprint", "first_chunk_fingerprint", "action_min", "action_max", "termination_reason")
        for s in (50, 25, 10):
            x = load(f"EXP002/libero/base_s{s}/seed_42/run_*_sweep_*/episodes.csv", "libero_spatial")
            y = load(f"EXP006/libero/ds_s{s}_d0_budget/seed_42/run_*_verify_*/episodes.csv", "libero_spatial")
            same = {c: int((x[c].astype(str) == y[c].astype(str)).sum()) for c in cols}
            print(f"  S{s}: {same} | hold steps {int(y.hold_steps.sum())} | budget {sorted(y.action_budget.unique())}")
        print("== 2. env_steps protocol (new code), fixed d=10 s=25 vs EXP005 verify ds_s25_d10_fixed")
        x = load("EXP005/libero/ds_s25_d10_fixed/seed_42/run_*_verify_*/episodes.csv", "libero_spatial")
        y = load("EXP006/libero/ds_s25_d10_fixed_time/seed_42/run_*_verify_*/episodes.csv", "libero_spatial")
        bit = 0
        for (_, ra), (_, rb) in zip(x.iterrows(), y.iterrows()):
            with traj(ra) as za, traj(rb) as zb:
                bit += np.array_equal(za["chunks_norm"], zb["chunks_norm"]) and np.array_equal(za["executed_actions_norm"], zb["executed_actions_norm"])
        print(f"  success {int((x.success == y.success).sum())}/10, steps {int((x.n_steps == y.n_steps).sum())}/10, "
              f"hold steps {int((x.hold_steps == y.hold_steps).sum())}/10, chunks+actions bitwise {bit}/10, "
              f"max_steps {sorted(y.max_steps.unique())}, protocol {sorted(y.timeout_protocol.unique())}")
        print("== 3. fixed d=10 s=10: action_steps vs env_steps, same actions up to the env_steps run's end")
        for suite in ("libero_object", "libero_10"):
            x = load("EXP006/libero/ds_s10_d10_fixed_time/seed_42/run_*_verify_*/episodes.csv", suite)
            y = load("EXP006/libero/ds_s10_d10_fixed_budget/seed_42/run_*_verify_*/episodes.csv", suite)
            prefix, same_success, extended, diverged = 0, 0, 0, []
            for (_, ra), (_, rb) in zip(x.iterrows(), y.iterrows()):
                with traj(ra) as za, traj(rb) as zb:
                    n = int(ra.n_steps)
                    ea, eb = za["executed_actions_norm"], zb["executed_actions_norm"][:n]
                    same = len(eb) == n and np.array_equal(ea, eb) and np.array_equal(za["executed_source_chunk"], zb["executed_source_chunk"][:n])
                prefix += same
                if not same:
                    first = next((i for i in range(min(len(ea), len(eb))) if not np.array_equal(ea[i], eb[i])), None)
                    diverged.append((ra.episode_id, first))
                if ra.success:
                    same_success += bool(rb.success) and int(rb.n_steps) == n
                else:
                    extended += int(rb.n_steps) > n
            n_succ, n_fail = int(x.success.sum()), int((~x.success.astype(bool)).sum())
            print(f"  {suite}: prefix identical {prefix}/10 (diverged at step: {diverged}); env_steps successes {n_succ}: "
                  f"identical in budget run {same_success}/{n_succ}; env_steps timeouts {n_fail}: continued past the limit "
                  f"{extended}/{n_fail}; SR time {x.success.mean():.1f} vs budget {y.success.mean():.1f}; "
                  f"max env steps {int(y.n_steps.max())}")
        arms = {("ds_s10_d10_fixed_budget", 10, False): "verify", ("ds_s10_measured_budget", 10, True): "verify",
                **{(f"ds_s{s}_d0_budget", s, False): "verify" for s in (50, 25, 10)}}
    else:
        arms = {(f"ds_s{s}_action_budget", s, True): "main" for s in (50, 25, 10)}
    print(f"== 4-10. action-budget invariants ({a.arms})")
    for (arm, s, measured), tag in arms.items():
        b = load(f"EXP006/libero/{arm}/seed_42/run_*_{tag}_*/episodes.csv", task0=(tag == "verify"))
        print(f"  {arm}: {check_budget_arm(b, s, measured)}")


if __name__ == "__main__":
    main()
