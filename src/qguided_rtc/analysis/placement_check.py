"""EXP012: CPU placement of measured-latency rollout jobs on the A6000 server (K65, D65), compared on real rollouts.

Four sweeps of one design (configs/experiment/exp012_placement_{450m,605m}_{unpinned,pinned}.yaml): eight jobs at once,
one per GPU (naive async and RTC-Identity at s = 10 x four suites, task 0, 10 episodes), measured delay, action budget.
"unpinned" is the setting of every earlier run (OS placement, 8 OpenMP threads per job); "pinned" gives every job one
physical core of the GPUs' NUMA node (`sweep.cpu_pinning: physical_core_per_gpu`, 2 OpenMP threads per job).

Per chunk (from each episode's trajectory file; the held first chunk of an episode is left out): the latency the
scheduler measured and the delay d = ceil(latency x 20 Hz) it applied. Per job (arm x suite): mean, median, p95.

Decision rule, fixed before the runs (D65). Per policy, pinning is better when all three hold:
  1. spread: the mean over the two arms of (max - min of the four job means of the arm) is smaller with pinning;
  2. tail:   the median over the eight jobs of (p95 - median) is smaller with pinning;
  3. level:  the mean latency over all chunks is at most 5 % higher with pinning.
Pinning is adopted for the measured-latency series when it is better for both policies; otherwise jobs stay unpinned.
Reported with it: d per arm under that load (median, share of chunks per d), the candidates for `initial_delay`.
Success counts are listed for completeness; 40 episodes per arm compare nothing.

Outputs (regenerated from the run files): <reports-dir>/tables/EXP012_{jobs,arms}.csv, EXP012_results.md,
EXP012_analysis.json. Usage: python -m qguided_rtc.analysis.placement_check [--reports-dir reports/a6000]
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qguided_rtc.analysis.delayed_sync_evaluation import chunk_table
from qguided_rtc.analysis.horizon_sweep import load_sweep
from qguided_rtc.utils.config import load_experiment_config

REPO_ROOT = Path(__file__).resolve().parents[3]
POLICIES = {"450m": "lerobot/smolvla_libero (450 M)", "605m": "HuggingFaceVLA/smolvla_libero (605 M)"}
SETTINGS = ("unpinned", "pinned")
LEVEL_TOLERANCE = 0.05  # rule 3
CONTROL_HZ = 20.0


def config_path(policy: str, setting: str) -> Path:
    return REPO_ROOT / "configs" / "experiment" / f"exp012_placement_{policy}_{setting}.yaml"


def load_setting(policy: str, setting: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Episodes and chunks of one sweep, with each run's recorded placement and provenance."""
    cfg = load_experiment_config(config_path(policy, setting))
    ep, _, sources = load_sweep(cfg)
    if ep.empty:
        raise FileNotFoundError(f"no completed task of {config_path(policy, setting).name} under {cfg['output']['root']}")
    runs = {}
    for run_dir in ep["run_dir"].unique():
        meta = json.loads((Path(run_dir) / "metadata.json").read_text())
        system = meta["system"]
        runs[run_dir] = {"status": meta["status"], "commit": meta["main_repo"]["commit"], "dirty": meta["main_repo"]["dirty"],
                         "start": meta["start_time"], "end": meta["end_time"], "cpu_affinity": system.get("cpu_affinity"),
                         "cpu_count": system.get("cpu_count"), "gpu": system["devices"]["compute_physical_gpu"]}  # fmt: skip
    chunks = chunk_table(ep)
    chunks = chunks[~chunks["first"]].copy()
    run_of = ep[["method", "episode_id", "run_dir"]].drop_duplicates(["method", "episode_id"])
    chunks = chunks.merge(run_of, on=["method", "episode_id"], how="left")
    for frame in (ep, chunks):
        frame["policy"], frame["setting"] = policy, setting
    return ep, chunks, {"config": str(config_path(policy, setting).relative_to(REPO_ROOT)), "runs": runs,
                        "duplicates": sources["duplicates"]}  # fmt: skip


def job_table(ep: pd.DataFrame, chunks: pd.DataFrame, runs: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for (policy, setting, method, suite), c in chunks.groupby(["policy", "setting", "method", "suite"]):
        lat = c["latency_ms"].to_numpy(float)
        e = ep[(ep["policy"] == policy) & (ep["setting"] == setting) & (ep["method"] == method) & (ep["suite"] == suite)]
        run = runs[c["run_dir"].iloc[0]]
        rows.append({"policy": policy, "setting": setting, "arm": method, "suite": suite, "gpu": run["gpu"],
                     "cpu_affinity": ",".join(map(str, run["cpu_affinity"])) if run["cpu_affinity"] is not None else None,
                     "episodes": len(e), "successes": int(e["success"].astype(bool).sum()), "chunks": len(lat),
                     "mean_ms": lat.mean(), "median_ms": float(np.median(lat)), "p95_ms": float(np.percentile(lat, 95)),
                     "std_ms": lat.std(ddof=1), "tail_ms": float(np.percentile(lat, 95) - np.median(lat)),
                     "d_median": float(np.median(c["delay_steps"])), "d_min": int(c["delay_steps"].min()),
                     "d_max": int(c["delay_steps"].max())})  # fmt: skip
    return pd.DataFrame(rows)


def arm_table(jobs: pd.DataFrame, chunks: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (policy, setting, arm), j in jobs.groupby(["policy", "setting", "arm"]):
        c = chunks[(chunks["policy"] == policy) & (chunks["setting"] == setting) & (chunks["method"] == arm)]
        lat, d = c["latency_ms"].to_numpy(float), c["delay_steps"].to_numpy(int)
        shares = {int(k): float(v) for k, v in pd.Series(d).value_counts(normalize=True).sort_index().items()}
        rows.append({"policy": policy, "setting": setting, "arm": arm, "episodes": int(j["episodes"].sum()),
                     "successes": int(j["successes"].sum()), "chunks": len(lat), "mean_ms": lat.mean(),
                     "median_ms": float(np.median(lat)), "p95_ms": float(np.percentile(lat, 95)),
                     "job_mean_spread_ms": j["mean_ms"].max() - j["mean_ms"].min(), "job_tail_median_ms": j["tail_ms"].median(),
                     "d_median": float(np.median(d)), "d_mean_latency": int(np.ceil(lat.mean() * CONTROL_HZ / 1e3 - 1e-9)),
                     "d_shares": json.dumps(shares)})  # fmt: skip
    return pd.DataFrame(rows)


def decide(jobs: pd.DataFrame, chunks: pd.DataFrame) -> dict[str, Any]:
    """The rule of the module docstring, per policy and overall."""
    out: dict[str, Any] = {"per_policy": {}}
    for policy in POLICIES:
        m = {}
        for setting in SETTINGS:
            j = jobs[(jobs["policy"] == policy) & (jobs["setting"] == setting)]
            c = chunks[(chunks["policy"] == policy) & (chunks["setting"] == setting)]
            spread = j.groupby("arm")["mean_ms"].agg(lambda x: x.max() - x.min()).mean()
            m[setting] = {"spread_ms": float(spread), "tail_ms": float(j["tail_ms"].median()), "mean_ms": float(c["latency_ms"].mean())}
        u, p = m["unpinned"], m["pinned"]
        checks = {"spread_smaller": p["spread_ms"] < u["spread_ms"], "tail_smaller": p["tail_ms"] < u["tail_ms"],
                  "level_within_5pct": p["mean_ms"] <= (1 + LEVEL_TOLERANCE) * u["mean_ms"]}  # fmt: skip
        out["per_policy"][policy] = {**m, "checks": checks, "pinning_better": all(checks.values())}
    out["adopt_pinning"] = all(v["pinning_better"] for v in out["per_policy"].values())
    return out


def integrity(ep_all: pd.DataFrame, sources: dict[str, dict]) -> dict[str, Any]:
    """Every arm complete, every run completed on a clean tree, the placement each setting asked for, jobs concurrent."""
    out: dict[str, Any] = {"per_sweep": {}}
    for key, src in sources.items():
        policy, setting = key.split("/")
        runs = src["runs"]
        e = ep_all[(ep_all["policy"] == policy) & (ep_all["setting"] == setting)]
        affinities = [tuple(r["cpu_affinity"] or ()) for r in runs.values()]
        if setting == "pinned":
            placement_ok = all(len(a) == 2 for a in affinities) and len(set(affinities)) == len(affinities)
        else:
            placement_ok = all(r["cpu_affinity"] is not None and len(r["cpu_affinity"]) == r["cpu_count"] for r in runs.values())
        starts, ends = [r["start"] for r in runs.values()], [r["end"] for r in runs.values()]
        s = {"episodes_per_arm": e.groupby("method").size().to_dict(), "runs": len(runs),
             "all_completed": all(r["status"] == "completed" for r in runs.values()),
             "clean_tree": all(r["dirty"] is False for r in runs.values()), "commits": sorted({r["commit"][:7] for r in runs.values()}),
             "placement_as_configured": placement_ok, "all_jobs_overlap": max(starts) < min(ends),
             "duplicates": len(src["duplicates"])}  # fmt: skip
        s["passed"] = (s["all_completed"] and s["clean_tree"] and placement_ok and s["all_jobs_overlap"] and s["runs"] == 8
                       and all(n == 40 for n in s["episodes_per_arm"].values()) and len(s["episodes_per_arm"]) == 2)  # fmt: skip
        out["per_sweep"][key] = s
    out["passed"] = all(s["passed"] for s in out["per_sweep"].values())
    return out


def _md(headers: list[str], rows: list[list[Any]]) -> str:
    return "\n".join(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers), *("| " + " | ".join(map(str, r)) + " |" for r in rows)])


def write_report(out: Path, jobs: pd.DataFrame, arms: pd.DataFrame, decision: dict, check: dict, sources: dict) -> None:
    lines = ["# EXP012 — CPU placement of measured-latency jobs on the A6000 server", "",
             "Generated by `python -m qguided_rtc.analysis.placement_check` from the runs of the four sweeps below. Eight jobs at",
             "once (one per GPU), naive async and RTC-Identity at s = 10, measured delay, task 0 of each suite × 10 episodes. Latency",
             "of every chunk after an episode's held first chunk; d is the delay the scheduler applied.", "",
             f"Integrity: **{'passed' if check['passed'] else 'FAILED'}**.", ""]  # fmt: skip
    lines.append(_md(["Sweep", "Config", "Runs", "Episodes per arm", "Completed", "Clean tree", "Commits", "Placement as configured", "Jobs overlap", "Passed"],
                     [[k, f"`{sources[k]['config']}`", s["runs"], s["episodes_per_arm"], s["all_completed"], s["clean_tree"],
                       ", ".join(s["commits"]), s["placement_as_configured"], s["all_jobs_overlap"], s["passed"]]
                      for k, s in check["per_sweep"].items()]))  # fmt: skip
    lines += ["", "## Decision (rule fixed before the runs: D65, module docstring)", ""]
    rows = []
    for policy, v in decision["per_policy"].items():
        u, p = v["unpinned"], v["pinned"]
        rows.append([POLICIES[policy], f"{u['spread_ms']:.0f} → {p['spread_ms']:.0f}", f"{u['tail_ms']:.0f} → {p['tail_ms']:.0f}",
                     f"{u['mean_ms']:.0f} → {p['mean_ms']:.0f} ({100 * (p['mean_ms'] / u['mean_ms'] - 1):+.1f} %)",
                     ", ".join(k for k, ok in v["checks"].items() if ok) or "none", "yes" if v["pinning_better"] else "no"])  # fmt: skip
    lines.append(_md(["Policy", "Spread of job means, ms (unpinned → pinned)", "Median job p95 − median, ms", "Mean latency, ms",
                      "Criteria met", "Pinning better"], rows))  # fmt: skip
    lines += ["", f"**Pinning adopted for the measured-latency series: {'yes' if decision['adopt_pinning'] else 'no'}.**", "",
              "## Per arm", ""]  # fmt: skip
    lines.append(_md(["Policy", "Setting", "Arm", "Successes", "Chunks", "Mean / median / p95 ms", "Spread of job means ms",
                      "Median job tail ms", "d: median / at mean latency", "Share of chunks per d"],
                     [[POLICIES[r.policy], r.setting, f"`{r.arm}`", f"{r.successes}/{r.episodes}", r.chunks,
                       f"{r.mean_ms:.0f} / {r.median_ms:.0f} / {r.p95_ms:.0f}", f"{r.job_mean_spread_ms:.0f}", f"{r.job_tail_median_ms:.0f}",
                       f"{r.d_median:g} / {r.d_mean_latency}",
                       ", ".join(f"{k}: {100 * s:.0f} %" for k, s in json.loads(r.d_shares).items() if s >= 0.01)]
                      for r in arms.itertuples()]))  # fmt: skip
    lines += ["", "## Per job", ""]
    lines.append(_md(["Policy", "Setting", "Arm", "Suite", "GPU", "CPUs", "Chunks", "Mean / median / p95 ms", "d min–max"],
                     [[r.policy, r.setting, f"`{r.arm}`", r.suite, r.gpu, r.cpu_affinity if r.setting == "pinned" else "all",
                       r.chunks, f"{r.mean_ms:.0f} / {r.median_ms:.0f} / {r.p95_ms:.0f}", f"{r.d_min}–{r.d_max}"]
                      for r in jobs.itertuples()]))  # fmt: skip
    (out / "EXP012_results.md").write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--reports-dir", type=Path, default=REPO_ROOT / "reports" / "a6000")
    args = cli.parse_args(argv)
    eps, chunk_frames, sources, runs = [], [], {}, {}
    for policy in POLICIES:
        for setting in SETTINGS:
            ep, chunks, src = load_setting(policy, setting)
            eps.append(ep)
            chunk_frames.append(chunks)
            sources[f"{policy}/{setting}"] = src
            runs.update(src["runs"])
    ep_all, chunks_all = pd.concat(eps, ignore_index=True), pd.concat(chunk_frames, ignore_index=True)
    check = integrity(ep_all, sources)
    jobs = job_table(ep_all, chunks_all, runs)
    arms = arm_table(jobs, chunks_all)
    decision = decide(jobs, chunks_all)
    out = args.reports_dir / "tables"
    out.mkdir(parents=True, exist_ok=True)
    jobs.to_csv(out / "EXP012_jobs.csv", index=False)
    arms.to_csv(out / "EXP012_arms.csv", index=False)
    (out / "EXP012_analysis.json").write_text(json.dumps({"integrity": check, "decision": decision, "sources": sources}, indent=2, default=str))
    write_report(out, jobs, arms, decision, check, sources)
    print(f"[EXP012] integrity {'passed' if check['passed'] else 'FAILED'}; pinning better per policy: "
          f"{ {p: v['pinning_better'] for p, v in decision['per_policy'].items()} }; adopt pinning: {decision['adopt_pinning']} -> {out}")
    if not check["passed"]:
        raise SystemExit("[EXP012] integrity failed")


if __name__ == "__main__":
    main()
