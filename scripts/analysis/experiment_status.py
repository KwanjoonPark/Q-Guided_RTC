#!/usr/bin/env python3
"""Progress and results of the LIBERO experiments in $QRTC_OUTPUT_ROOT: one read-only command, safe while sweeps run.

  python scripts/analysis/experiment_status.py                         # overview: one row per full-benchmark arm
  python scripts/analysis/experiment_status.py EXP013                  # progress + results of the configs of EXP013
  python scripts/analysis/experiment_status.py exp002_baseline_horizon_sweep [--per-suite] [--paired] [--v100]
  python scripts/analysis/experiment_status.py [EXP011] --all          # also the runs of another size
  python scripts/analysis/experiment_status.py --lerobot               # only lerobot/smolvla_libero (450 M; EXP000-EXP007)
  python scripts/analysis/experiment_status.py --huggingface           # only HuggingFaceVLA/smolvla_libero (605 M; EXP008 on)
The two base policies are different models (docs/known_issues.md K36) and their numbers are not comparable. The
overview lists them in separate blocks, one per checkpoint; `--lerobot` / `--huggingface` show one of them (also with
an experiment id).
Shown by default: full-benchmark arms, i.e. 400 episodes per arm (the 40 tasks of the four LIBERO suites x 10 episodes).
Configs of another size (verification and pilot runs of a few episodes, validation sweeps, small experiments) are left
out of the overview and of an experiment's listing and counted in a footer; `--all` shows them, and so does naming the
config itself. An experiment without any full-benchmark config is listed in full.
Any python starts it: when the interpreter is not the project's (another environment is active in the shell, or the
system python), the script runs itself again with this repository's `.venv/bin/python`. Paths come from
`scripts/setup/env.sh`: when `QRTC_OUTPUT_ROOT` is not set, the script reads them from env.sh itself, so sourcing it
first is optional.

Progress (per arm and suite): episodes of completed tasks / expected, from `tasks_completed.jsonl` (what every analysis
module reads), and every running job: its task, the episodes done in that task with their running success rate (the
tqdm line of the run's stderr.log), the GPU, and how long ago its log was written (`stale?` after 15 min).

Results, from completed tasks only (an arm with fewer episodes than expected is marked `partial`):
  SR %        success rate with its 95 % Wilson interval, overall and per suite
  succ step   mean env steps to success (successful episodes)
  succ time   mean success time of successful episodes = action time + inference wait time
              (qguided_rtc.analysis.metrics.success_time; docs/experiment_protocol.md §7): under ideal sync the wait is
              the episode's inference time (the simulator is paused), under the real-time modes it is the hold steps
  latency     mean steady-state chunk latency; d = mean measured delay in steps where the scheduler measures it
--per-suite   success time per suite as well
--paired      every pair of arms on the episodes both have completed: successes, discordant pairs, exact McNemar p (raw,
              no multiplicity correction; the experiment's analysis module reports the final tests)
--v100        the success rate of the same arm in reports/tables/<EXP>_master_metrics.csv, the V100's record (two
              machines side by side, never paired)
Final tables, figures and statistics come from the experiment's analysis module (docs/handoff.md §5).
"""

import argparse
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if "QRTC_OUTPUT_ROOT" not in os.environ:  # the paths of scripts/setup/env.sh (their only definition), read from env.sh itself
    _env = subprocess.run(["bash", "-c", f'source "{REPO}/scripts/setup/env.sh" >/dev/null 2>&1; env -0'],
                          capture_output=True, text=True, check=False).stdout  # fmt: skip
    for _item in _env.split("\0"):
        _key, _, _value = _item.partition("=")
        if _key.startswith("QRTC_") or _key in ("LIBERO_CONFIG_PATH", "MUJOCO_GL"):
            os.environ.setdefault(_key, _value)
try:
    import pandas as pd
    import yaml

    from qguided_rtc.analysis import metrics
    from qguided_rtc.analysis.horizon_sweep import load_sweep, paired_comparisons, run_settings
    from qguided_rtc.evaluation.sweep import completed_task_records, list_suite_tasks, method_runs, sweep_arms
    from qguided_rtc.utils.config import load_experiment_config
except ImportError as exc:
    # Started with another interpreter (system python, or another project's environment is active in this shell): run
    # again with this repository's own interpreter, so `python scripts/analysis/experiment_status.py` works from any shell.
    _python = REPO / ".venv" / "bin" / "python"
    if __name__ == "__main__" and _python.exists() and os.environ.get("QRTC_STATUS_REEXEC") != "1":
        os.environ["QRTC_STATUS_REEXEC"] = "1"
        os.execv(str(_python), [str(_python), str(Path(__file__).resolve()), *sys.argv[1:]])
    sys.exit(f"[status] the project environment is missing or incomplete (bash scripts/setup/setup_environment.sh): {exc}")

SHORT = {"libero_spatial": "spatial", "libero_object": "object", "libero_goal": "goal", "libero_10": "long", "libero_90": "90"}
SUITE_ORDER = ["libero_10", "libero_goal", "libero_object", "libero_spatial", "libero_90"]  # columns: long, goal, object, spatial
STALE_S = 15 * 60
MAIN_EPISODES = 400  # a full-benchmark arm: the 40 tasks of the four LIBERO suites x 10 episodes
CHECKPOINT_ORGS = {"lerobot": "lerobot/", "huggingface": "HuggingFaceVLA/"}  # option -> owner prefix of policy.checkpoint.repo_id
TQDM = re.compile(r"Stepping through eval batches:\s*\d+%\|[^|]*\|\s*(\d+)/(\d+)[^\r\n]*?running_success_rate=([\d.]+)%")
_SUITE_TASKS: dict[str, list[int]] = {}


# ---------------------------------------------------------------------------------------------- configs
def registry() -> dict:
    return yaml.safe_load((REPO / "experiments" / "registry.yaml").read_text())["experiments"]


def target_configs(target: str) -> list[Path]:
    """An experiment id -> its experiment configs (registry); a config stem or path -> that config."""
    if re.fullmatch(r"(?i)exp\d{3}", target):
        entry = registry().get(target.upper())
        if entry is None:
            sys.exit(f"[status] {target.upper()} is not in experiments/registry.yaml")
        paths = [REPO / c for c in entry.get("configs", []) if c.startswith("configs/experiment/")]
        if not paths:
            sys.exit(f"[status] {target.upper()} lists no experiment config in the registry")
        return paths
    path = Path(target) if target.endswith(".yaml") else REPO / "configs" / "experiment" / f"{target}.yaml"
    if not path.exists():
        sys.exit(f"[status] no config {path}")
    return [path]


def load_cfg(path: Path) -> dict:
    cfg = load_experiment_config(path)
    if "sweep" not in cfg:  # a single libero_eval run (e.g. EXP000): one arm, named after the method
        cfg = {**cfg, "sweep": {"arms": [{"name": cfg["method"]["name"], "method": cfg["method"]["name"]}]}}
    return cfg


def expected_tasks(cfg: dict) -> dict[str, list[int]]:
    """Task ids per suite that the config asks for (LeRobot applies `task_ids` to every listed suite)."""
    suites, ids = cfg["eval"]["suites"], cfg["eval"]["task_ids"]
    if ids is not None:
        return {s: list(ids) for s in suites}
    missing = [s for s in suites if s not in _SUITE_TASKS]
    if missing:
        with contextlib.redirect_stdout(io.StringIO()):  # the LIBERO benchmark prints its task order
            found = list_suite_tasks(missing)
        for t in found:
            _SUITE_TASKS.setdefault(t["suite"], []).append(t["task_id"])
    return {s: _SUITE_TASKS[s] for s in suites}


# ---------------------------------------------------------------------------------------------- progress
def _ago(seconds: float) -> str:
    m = int(seconds // 60)
    return f"{m // 60}h{m % 60:02d}m" if m >= 60 else f"{m}m"


def running_jobs(cfg: dict, arms: list[str], tasks: dict[str, list[int]]) -> tuple[list[dict], list[dict]]:
    """Runs of this config whose metadata says running (with their live progress), and runs that failed."""
    running, failed = [], []
    now = time.time()
    for arm in arms:
        for run_dir in method_runs(cfg, arm):
            meta_path = run_dir / "metadata.json"
            if not meta_path.exists():
                continue
            meta = json.loads(meta_path.read_text())
            if meta.get("status") == "failed":
                failed.append({"arm": arm, "run": run_dir.name, "error": str(meta.get("error"))[:120]})
                continue
            if meta.get("status") != "running":
                continue
            order = [(s, t) for s in meta["suites"] for t in (meta["task_ids"] if meta["task_ids"] is not None else tasks.get(s, []))]
            done_file = run_dir / "tasks_completed.jsonl"
            n_done = sum(1 for line in done_file.read_text().splitlines() if line.strip()) if done_file.exists() else 0
            current = order[n_done] if n_done < len(order) else None
            log = run_dir / "stderr.log"
            match = None
            if log.exists():
                with open(log, "rb") as handle:
                    handle.seek(max(0, log.stat().st_size - 200_000))
                    found = TQDM.findall(handle.read().decode(errors="replace"))
                    match = found[-1] if found else None
            logs = [p.stat().st_mtime for p in (run_dir / "stderr.log", run_dir / "stdout.log") if p.exists()]
            age = now - max(logs) if logs else float("nan")
            running.append({
                "arm": arm, "run": run_dir.name, "gpu": (meta.get("system", {}).get("devices") or {}).get("compute_physical_gpu"),
                "tasks_done": n_done, "tasks": len(order), "current": current,
                "episodes_done": int(match[0]) if match else 0, "episodes": int(match[1]) if match else cfg["eval"]["n_episodes"],
                "running_sr": float(match[2]) if match else None, "age_s": age,
                "elapsed_s": now - datetime.fromisoformat(meta["start_time"]).timestamp(),
            })  # fmt: skip
    return running, failed


def episodes_per_arm(cfg: dict) -> int:
    """Episodes one arm of the config asks for (every arm of a config has the same tasks and episodes)."""
    return sum(len(ids) for ids in expected_tasks(cfg).values()) * cfg["eval"]["n_episodes"]


def is_main(cfg: dict) -> bool:
    """A full-benchmark config; the others are verification, pilot and validation runs and small experiments."""
    return episodes_per_arm(cfg) == MAIN_EPISODES


def checkpoint(cfg: dict) -> str:
    """The base policy of a config as `repo_id @ revision` (seven characters of the revision)."""
    c = cfg["policy"]["checkpoint"]
    return f"{c['repo_id']} @ {str(c.get('revision') or '?')[:7]}"


def selected(cfg: dict, orgs: list[str]) -> bool:
    """Whether the config's checkpoint belongs to one of the chosen owners (`orgs`: keys of CHECKPOINT_ORGS; none = all)."""
    return not orgs or any(cfg["policy"]["checkpoint"]["repo_id"].startswith(CHECKPOINT_ORGS[o]) for o in orgs)


def progress(cfg: dict) -> dict:
    arms = [a["name"] for a in sweep_arms(cfg)]
    tasks = expected_tasks(cfg)
    n_eps = cfg["eval"]["n_episodes"]
    cells, succ = {}, {}
    for arm in arms:
        done = completed_task_records(cfg, arm)
        for suite, ids in tasks.items():
            cells[(arm, suite)] = (sum(1 for t in ids if (suite, t) in done) * n_eps, len(ids) * n_eps)
            # successes of the completed tasks, from the record every analysis uses (the first complete one)
            succ[(arm, suite)] = sum(bool(e["success"]) for t in ids if (suite, t) in done for e in done[(suite, t)][0][1]["episodes"])
    running, failed = running_jobs(cfg, arms, tasks)
    started = [a for a in arms if method_runs(cfg, a)]  # arms with at least one run directory; the others are not shown
    has_runs = bool(started)
    suites = sorted(tasks, key=lambda x: SUITE_ORDER.index(x) if x in SUITE_ORDER else len(SUITE_ORDER))
    return {"arms": arms, "started": started, "suites": suites, "cells": cells, "succ": succ, "running": running,
            "failed": failed, "has_runs": has_runs}  # fmt: skip


def print_progress(cfg: dict, p: dict) -> None:
    done = sum(c[0] for c in p["cells"].values())
    total = sum(c[1] for c in p["cells"].values())
    live = {(r["arm"], r["current"][0]) for r in p["running"] if r["current"]}
    width = max(10, *(len(a) for a in p["arms"]))
    print(f"progress: {done:,} / {total:,} episodes in completed tasks ({100 * done / total:.0f} %), "
          f"{len(p['running'])} job(s) running, {len(p['failed'])} failed run(s)")  # fmt: skip
    print(f"  {'arm':{width}s} " + " ".join(f"{SHORT.get(s, s):>12s}" for s in p["suites"]) + f" {'total':>12s}")
    for arm in p["started"]:
        row = []
        for s in p["suites"]:
            n, exp = p["cells"][(arm, s)]
            mark = " run" if (arm, s) in live else ("  ok" if n == exp else ("   -" if n == 0 else "    "))
            row.append(f"{n:>4d}/{exp:<4d}{mark}")
        n_arm = sum(p["cells"][(arm, s)][0] for s in p["suites"])
        exp_arm = sum(p["cells"][(arm, s)][1] for s in p["suites"])
        print(f"  {arm:{width}s} " + " ".join(f"{c:>12s}" for c in row) + f" {f'{n_arm}/{exp_arm}':>12s}")
    for r in p["running"]:
        stale = "  stale?" if r["age_s"] > STALE_S else ""
        if r["current"]:
            sr = f", running SR {r['running_sr']:.0f} %" if r["running_sr"] is not None else ""
            what = (f"{r['current'][0]} task {r['current'][1]} (task {r['tasks_done'] + 1}/{r['tasks']}), "
                    f"episode {r['episodes_done']}/{r['episodes']} done{sr}")  # fmt: skip
        else:
            what = f"all {r['tasks']} task(s) done, writing videos / records"
        print(f"  running: {r['arm']} on GPU {r['gpu']}: {what}; log {_ago(r['age_s'])} ago, up {_ago(r['elapsed_s'])}{stale}")
    for f in p["failed"]:
        print(f"  failed run: {f['arm']} {f['run']}: {f['error']}")
    unstarted = [a for a in p["arms"] if a not in p["started"]]
    if unstarted:
        print(f"  arms without any run (not shown; counted in the total above): {', '.join(unstarted)}")
    print("  (ok = complete, run = a job is on it, - = no episode yet; episodes of a running task count once the task ends)")


# ---------------------------------------------------------------------------------------------- results
def v100_success(cfg: dict, expected: dict[str, int]) -> dict[str, float]:
    """V100 success rate of each arm, only where the V100 row has as many episodes as this config expects for the arm
    (an experiment's master table is its main run: a verify config with the same arm names is a different design)."""
    path = REPO / "reports" / "tables" / f"{cfg['experiment_id']}_master_metrics.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    df = df[df["level"] == "overall"] if "level" in df else df
    return {m: r for m, r, n in zip(df["method"], df["success_rate"], df["episodes"], strict=True) if expected.get(m) == int(n)}


def _f(x: float, fmt: str = ".1f") -> str:
    return "-" if x is None or pd.isna(x) else format(x, fmt)


def print_results(cfg: dict, p: dict, args: argparse.Namespace) -> None:
    ep, tk, sources = load_sweep(cfg)
    if ep.empty:
        print("results: no completed task yet")
        return
    settings = run_settings(sorted({u["run_dir"] for u in sources["used"]}))
    hz, flow = settings["control_hz"], settings["num_steps"]
    arms = [a for a in p["arms"] if a in set(ep["method"])]
    ov = metrics.summarize(ep, tk, "overall", control_hz=hz, num_steps=flow).set_index("method")
    su = metrics.summarize(ep, tk, "suite", control_hz=hz, num_steps=flow).set_index(["method", "suite"])
    width = max(10, *(len(a) for a in arms))
    expected = {a: sum(p["cells"][(a, s)][1] for s in p["suites"]) for a in arms}
    ref = v100_success(cfg, expected) if args.v100 else {}
    print(f"\nresults (completed tasks; control {hz:g} Hz):")
    head = f"  {'arm':{width}s} {'n':>5s} {'SR %':>6s} {'95% CI':>13s} " + " ".join(f"{SHORT.get(s, s):>11s}" for s in p["suites"])
    head += f" {'succ step':>9s} {'succ time s = action + wait':>28s} {'latency ms':>10s} {'d':>5s}" + (f" {'V100 SR %':>9s}" if args.v100 else "")
    print(head)
    bases = set()
    for arm in arms:
        o, e = ov.loc[arm], ep[ep["method"] == arm]
        t = metrics.success_time(e, hz)
        bases.add(t["success_time_basis"])
        per = []
        for s in p["suites"]:
            per.append(f"{100 * su.loc[(arm, s), 'success_rate']:5.1f}/{int(su.loc[(arm, s), 'episodes']):<4d}" if (arm, s) in su.index else f"{'-':>10s}")
        d = o.get("delay_actual_mean", float("nan"))
        stime = f"{_f(t['success_time_s_mean'])} = {_f(t['success_action_time_s_mean'])} + {_f(t['success_wait_time_s_mean'])}"
        line = (f"  {arm:{width}s} {int(o['episodes']):5d} {100 * o['success_rate']:6.1f} "
                f"[{100 * o['success_rate_ci95_low']:4.1f}, {100 * o['success_rate_ci95_high']:4.1f}] " + " ".join(f"{c:>11s}" for c in per)
                + f" {_f(o['success_step_mean'], '.0f'):>9s} {stime:>28s} {_f(o['latency_mean_ms'], '.0f'):>10s} {_f(d):>5s}")  # fmt: skip
        if args.v100:
            line += f" {_f(100 * ref[arm]) if arm in ref else '-':>9s}"
        if int(o["episodes"]) < expected[arm]:
            line += "  partial"
        print(line)
    print(f"  (suite cells: SR % / episodes; succ time: mean over successful episodes, {'; '.join(sorted(bases))})")
    if args.per_suite:
        print(f"\n  success time per suite, s = action + wait (successful episodes):")
        print(f"  {'arm':{width}s} " + " ".join(f"{SHORT.get(s, s):>22s}" for s in p["suites"]))
        for arm in arms:
            cells = []
            for s in p["suites"]:
                t = metrics.success_time(ep[(ep["method"] == arm) & (ep["suite"] == s)], hz)
                cells.append(f"{_f(t['success_time_s_mean'])} = {_f(t['success_action_time_s_mean'])} + {_f(t['success_wait_time_s_mean'])}")
            print(f"  {arm:{width}s} " + " ".join(f"{c:>22s}" for c in cells))
    if args.paired and len(arms) < 2:
        print("\n  paired: needs two arms with completed tasks")
    elif args.paired:
        print("\n  paired (episodes both arms completed; raw exact McNemar p, no multiplicity correction):")
        print(f"  {'pair':{2 * width + 4}s} {'pairs':>6s} {'SR a %':>7s} {'SR b %':>7s} {'Δ pp':>6s} {'b won':>6s} {'a won':>6s} {'p':>7s}")
        keys = ["suite", "task_id", "episode_index"]
        for i, a in enumerate(arms):
            for b in arms[i + 1:]:
                common = ep[ep["method"] == a][keys].merge(ep[ep["method"] == b][keys])
                if common.empty:
                    continue
                sub = ep[ep["method"].isin([a, b])].merge(common)
                r = paired_comparisons(sub, [a, b]).iloc[0]
                print(f"  {a + ' -> ' + b:{2 * width + 4}s} {int(r['pairs']):6d} {100 * r['sr_from']:7.1f} {100 * r['sr_to']:7.1f} "
                      f"{100 * r['sr_change']:+6.1f} {int(r['improved']):6d} {int(r['regressed']):6d} {r['mcnemar_p']:7.3f}")  # fmt: skip
    if args.v100 and not ref:
        print(f"  (--v100: no V100 row with this arm and episode count in reports/tables/{cfg['experiment_id']}_master_metrics.csv)")


# ---------------------------------------------------------------------------------------------- main
def header(path: Path, cfg: dict, p: dict) -> str:
    n_tasks = sum(len(v) for v in expected_tasks(cfg).values())
    return (f"== {cfg['experiment_id']}  {path.relative_to(REPO)}  run_tag {cfg['run_tag']}  "
            f"{cfg['policy']['checkpoint']['repo_id']}  {len(p['arms'])} arm(s) x {n_tasks} task(s) x {cfg['eval']['n_episodes']} episodes")


def arm_state(done: int, total: int, running: list[dict], failed: list[dict]) -> str:
    gpus = ", ".join(str(r["gpu"]) for r in running)
    if done == total:
        state = "complete" + (f", writing videos on GPU {gpus}" if running else "")
    elif running:
        state = f"running on GPU {gpus}"
    else:
        state = "no completed task, no job running" if done == 0 else "partial, no job running"
    return state + (f", {len(failed)} failed run(s)" if failed else "")


def overview(show_all: bool = False, orgs: list[str] | None = None) -> None:
    """One row per arm of every full-benchmark config that has runs (arms of one config share its episodes and seeds);
    with `show_all` the configs of another size as well. One block per checkpoint; `orgs` restricts the checkpoints."""
    orgs = orgs or []
    print(f"[status] {datetime.now():%Y-%m-%d %H:%M}  output root {os.environ.get('QRTC_OUTPUT_ROOT', '(QRTC_OUTPUT_ROOT not set)')}")
    rows = []  # (exp id, config stem, arm, {suite: (done, expected)}, state)
    hidden_arms, hidden_configs = 0, 0
    for exp_id, entry in registry().items():
        for c in (c for c in entry.get("configs", []) if c.startswith("configs/experiment/")):
            path = REPO / c
            if not path.exists():
                continue
            cfg = load_cfg(path)
            if not selected(cfg, orgs) or not any(method_runs(cfg, a["name"]) for a in sweep_arms(cfg)):
                continue
            if not show_all and not is_main(cfg):
                hidden_arms += sum(bool(method_runs(cfg, a["name"])) for a in sweep_arms(cfg))
                hidden_configs += 1
                continue
            p = progress(cfg)
            for arm in p["started"]:  # arms without any run directory are left out
                per_suite = {suite: (*p["cells"][(arm, suite)], p["succ"][(arm, suite)]) for suite in p["suites"]}  # done, expected, successes
                done, total = sum(v[0] for v in per_suite.values()), sum(v[1] for v in per_suite.values())
                state = arm_state(done, total, [r for r in p["running"] if r["arm"] == arm], [f for f in p["failed"] if f["arm"] == arm])
                rows.append((exp_id, path.stem, arm, per_suite, state, checkpoint(cfg)))
    left_out = (f"  ({hidden_arms} arm(s) of {hidden_configs} config(s) with another size than {MAIN_EPISODES} episodes per arm are not shown: "
                "verification, pilot and validation runs, small experiments; --all shows them)") if hidden_configs else ""  # fmt: skip
    if not rows:
        print("  no full-benchmark run under the output root yet" if hidden_configs else "  no run under the output root yet")
        if left_out:
            print(left_out)
        return
    suites = [s_ for s_ in SUITE_ORDER if any(s_ in r[3] for r in rows)]
    w_cfg, w_arm = max(len(r[1]) for r in rows), max(3, *(len(r[2]) for r in rows))
    def cell(done: int, expected: int, successes: int) -> str:  # * = in progress: some, not all, tasks of the suite done
        sr = f"{'*' if done < expected else ''}{100 * successes / done:.0f}%" if done else "-"
        return f"{done}/{expected} {sr:>5s}"

    print(f"  {'exp':6s}  {'config':{w_cfg}s}  {'arm':{w_arm}s} " + " ".join(f"{SHORT.get(s_, s_):>15s}" for s_ in suites)
          + f" {'total':>11s} {'done':>5s} {'SR %':>7s}  state")  # fmt: skip
    blocks = list(dict.fromkeys(r[5] for r in rows))  # checkpoints in the order of their first experiment
    rows.sort(key=lambda r: blocks.index(r[5]))  # stable: the registry order inside a block
    previous, block = None, None
    for exp_id, stem, arm, per_suite, state, ckpt in rows:
        if ckpt != block:  # the two base policies are different models: never one list
            print(f"  -- {ckpt}  ({sum(r[5] == ckpt for r in rows)} arm(s))")
            block, previous = ckpt, None
        done, total, wins = (sum(v[i] for v in per_suite.values()) for i in range(3))
        cells = [cell(*per_suite[s_]) if s_ in per_suite else "-" for s_ in suites]
        same = (exp_id, stem) == previous
        sr = f"{'*' if done < total else ''}{100 * wins / done:.1f}" if done else "-"
        print(f"  {'' if same else exp_id:6s}  {'' if same else stem:{w_cfg}s}  {arm:{w_arm}s} " + " ".join(f"{c:>15s}" for c in cells)
              + f" {f'{done:,}/{total:,}':>11s} {f'{100 * done / total:.0f}%':>5s} {sr:>7s}  {state}")  # fmt: skip
        previous = (exp_id, stem)
    print("  (per suite: episodes of completed tasks / expected and their success rate; SR % over all completed episodes;")
    print("   * = in progress: the value covers only the tasks completed so far;")
    print("   long = libero_10; a partial arm's SR covers only its completed tasks. Details: python scripts/analysis/experiment_status.py <EXP id | config stem>)")
    if left_out:
        print(left_out)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    cli.add_argument("target", nargs="?", help="EXP### (every experiment config of it in the registry) or a config stem / path")
    cli.add_argument("--per-suite", action="store_true", help="success time per suite")
    cli.add_argument("--paired", action="store_true", help="paired comparison of every arm pair on common episodes")
    cli.add_argument("--v100", action="store_true", help="the V100's success rate of the same arm (reports/tables)")
    cli.add_argument("--progress-only", action="store_true", help="skip the results")
    cli.add_argument("--all", action="store_true", help=f"also the configs with another size than {MAIN_EPISODES} episodes per arm (verification, pilot, validation, small experiments)")
    for option, prefix in CHECKPOINT_ORGS.items():
        cli.add_argument(f"--{option}", action="store_true", help=f"only the configs whose base policy is {prefix}* (both options: both)")
    args = cli.parse_args()
    orgs = [o for o in CHECKPOINT_ORGS if getattr(args, o)]
    if not args.target:
        return overview(args.all, orgs)
    configs = [(path, load_cfg(path)) for path in target_configs(args.target)]
    if orgs and not any(selected(cfg, orgs) for _, cfg in configs):
        sys.exit(f"[status] {args.target}: no config with a checkpoint of " + " / ".join(CHECKPOINT_ORGS[o] + "*" for o in orgs)
                 + f" (it uses {', '.join(sorted({checkpoint(cfg) for _, cfg in configs}))})")  # fmt: skip
    configs = [c for c in configs if selected(c[1], orgs)]
    main_configs = [c for c in configs if is_main(c[1])]
    if not args.all and main_configs and len(main_configs) < len(configs):  # an experiment id: its full-benchmark configs
        print(f"[status] not shown ({MAIN_EPISODES} episodes per arm only; --all or the config's name shows them): "
              + ", ".join(path.stem for path, cfg in configs if not is_main(cfg)) + chr(10))  # fmt: skip
        configs = main_configs
    for path, cfg in configs:
        p = progress(cfg)
        print(header(path, cfg, p))
        if not p["has_runs"]:
            print("  no run yet\n")
            continue
        print_progress(cfg, p)
        if not args.progress_only:
            print_results(cfg, p, args)
        print()


if __name__ == "__main__":
    main()
