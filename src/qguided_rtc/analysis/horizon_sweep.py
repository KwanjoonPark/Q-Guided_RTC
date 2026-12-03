"""Aggregate, verify and analyse an execution-horizon sweep (EXP002): integrity checks, statistics, tables, figures.

Input: the sweep runs' ``tasks_completed.jsonl`` (one record per finished task; written by ``libero_eval``) and
``metadata.json``. Exactly one record per (method, suite, task) is used: the earliest complete one; any later
duplicate is reported and must agree. Pilot / pre-flight runs (other run tags) are never read.

Outputs (all regenerated from the raw run files; nothing is typed in by hand):
  reports/tables/<EXP>_{main_results,computational_cost,task_level,paired,secondary_metrics,suite_paired}.{md,csv}
  reports/tables/<EXP>_integrity.json, <EXP>_analysis.json, <EXP>_episodes_all.csv
  reports/figures/<EXP>_fig{1..6}_*.{png,pdf} + <EXP>_fig{n}_data.csv (the numbers each figure shows)

Usage:  python -m qguided_rtc.analysis.horizon_sweep --config configs/experiment/exp002_baseline_horizon_sweep.yaml
"""

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qguided_rtc.analysis import metrics
from qguided_rtc.analysis.plotting import GRID, INK, INK_2, METHOD_COLORS, SEQ_BLUE
from qguided_rtc.analysis.plotting import errbar as _errbar
from qguided_rtc.analysis.plotting import save as _save
from qguided_rtc.analysis.plotting import style as _style
from qguided_rtc.evaluation.sweep import arm_names, completed_task_records, list_suite_tasks, method_runs
from qguided_rtc.utils.config import load_experiment_config

REPO_ROOT = Path(__file__).resolve().parents[3]
SUITE_LABELS = {"libero_spatial": "Spatial", "libero_object": "Object", "libero_goal": "Goal", "libero_10": "Long"}
IMAGE_SUM_TOL = 1.0  # max |delta| of a [0, 1]-scaled image's pixel sum still counted as the same rendered scene


# ---------------------------------------------------------------------------------------------- loading
def load_sweep(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Episode table, per-task table (incl. chunk latencies) and source bookkeeping for every method."""
    episodes, tasks, sources = [], [], {"used": [], "duplicates": [], "runs": {}}
    for method in arm_names(cfg):
        for run_dir in method_runs(cfg, method):
            meta_path = run_dir / "metadata.json"
            meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
            sources["runs"][str(run_dir)] = {
                "method": method, "status": meta.get("status"), "error": meta.get("error"),
                "commit": (meta.get("main_repo") or {}).get("commit"), "dirty": (meta.get("main_repo") or {}).get("dirty"),
                "devices": (meta.get("system") or {}).get("devices"), "start": meta.get("start_time"), "end": meta.get("end_time"),
            }  # fmt: skip
        for (suite, task_id), records in sorted(completed_task_records(cfg, method).items()):
            run_dir, record = records[0]
            sources["used"].append({"method": method, "suite": suite, "task_id": task_id, "run_dir": str(run_dir)})
            for dup_dir, dup in records[1:]:
                sources["duplicates"].append({"method": method, "suite": suite, "task_id": task_id, "run_dir": str(dup_dir),
                                              "same_successes": dup["official"]["successes"] == record["official"]["successes"]})  # fmt: skip
            for row in record["episodes"]:
                episodes.append({**row, "run_dir": str(run_dir)})
            tasks.append({
                "method": method, "suite": suite, "task_id": task_id, "run_dir": str(run_dir),
                "task_description": record["task"].get("task_description"),
                "task_wall_s": record["task"]["task_wall_s"],
                "gpu_peak_mem_allocated_gb": record["task"]["gpu_peak_mem_allocated_gb"],
                "chunk_ms_steady": record["chunk_ms_steady"], "sample_actions_ms_steady": record["sample_actions_ms_steady"],
                "chunk_ms_warmup": record["chunk_ms_warmup"], "official_successes": record["official"]["successes"],
            })  # fmt: skip
    return pd.DataFrame(episodes), pd.DataFrame(tasks), sources


def run_settings(run_dirs: list[str]) -> dict[str, float]:
    """Control frequency and flow steps as recorded in every used run's config_resolved.yaml (must agree)."""
    import yaml

    seen = set()
    for run_dir in run_dirs:
        cfg = yaml.safe_load((Path(run_dir) / "config_resolved.yaml").read_text())
        seen.add((cfg["lerobot_eval_config"]["env"]["fps"], cfg["checked_policy_fields"]["num_steps"]))
    if len(seen) != 1:
        raise ValueError(f"runs disagree on (control_hz, num_steps): {seen}")
    control_hz, num_steps = seen.pop()
    return {"control_hz": float(control_hz), "num_steps": int(num_steps)}


# ---------------------------------------------------------------------------------------------- statistics
def wilson(k: int, n: int) -> tuple[float, float]:
    from lerobot.utils.eval_stats import wilson_interval  # same interval LeRobot reports

    low, high = wilson_interval(int(k), int(n))
    return float(low), float(high)


def mcnemar_exact(improved: int, regressed: int) -> float:
    """Two-sided exact McNemar test (binomial test on the discordant pairs)."""
    from scipy.stats import binomtest

    n = improved + regressed
    return 1.0 if n == 0 else float(binomtest(improved, n, 0.5).pvalue)


def holm(pvalues: list[float]) -> list[float]:
    order = np.argsort(pvalues)
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(pvalues) - rank) * pvalues[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def cluster_bootstrap_diff(task_sr_a: np.ndarray, task_sr_b: np.ndarray, reps: int = 10_000, seed: int = 0):
    """95% percentile CI of mean(SR_b - SR_a), resampling tasks (clusters of paired episodes) with replacement."""
    rng = np.random.default_rng(seed)
    diff = task_sr_b - task_sr_a
    idx = rng.integers(0, len(diff), size=(reps, len(diff)))
    boot = diff[idx].mean(axis=1)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def _pct(x: float | None, digits: int = 1) -> str:
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:.{digits}f}"


# ---------------------------------------------------------------------------------------------- integrity
def check_integrity(cfg, ep: pd.DataFrame, sources: dict, expected_tasks: list[dict]) -> dict[str, Any]:
    methods, n_eps = arm_names(cfg), cfg["eval"]["n_episodes"]
    expected_ids = {f"{t['suite']}/{t['task_id']}/{k}" for t in expected_tasks for k in range(n_eps)}
    checks: dict[str, Any] = {"expected_episodes_per_method": len(expected_ids), "per_method": {}}
    ok = True
    for method in methods:
        rows = ep[ep["method"] == method]
        ids = set(rows["episode_id"])
        horizons = sorted(rows["execution_horizon"].unique().tolist()) if len(rows) else []
        m = {
            "episodes": int(len(rows)),
            "unique_episode_ids": len(ids),
            "missing": sorted(expected_ids - ids)[:20],
            "n_missing": len(expected_ids - ids),
            "unexpected": sorted(ids - expected_ids)[:20],
            "duplicate_rows": int(len(rows) - len(ids)),
            "execution_horizons": horizons,
            "chunk_sizes": sorted(rows["chunk_size"].unique().tolist()) if len(rows) else [],
            "init_state_is_episode_index": bool((rows["init_state_index"] == rows["episode_index"]).all()),
            "replan_steps_ok": bool(rows["replan_steps_ok"].all()),
            "success_matches_rollout": bool((rows["success"] == rows["success_check"]).all()),
            "nonfinite_actions": int(rows["action_nonfinite"].sum()),
            "termination_reasons": rows["termination_reason"].value_counts().to_dict(),
        }
        m["passed"] = (m["n_missing"] == 0 and not m["unexpected"] and m["duplicate_rows"] == 0 and len(horizons) == 1
                       and m["chunk_sizes"] == [50] and m["init_state_is_episode_index"] and m["replan_steps_ok"]
                       and m["success_matches_rollout"] and m["nonfinite_actions"] == 0)  # fmt: skip
        ok &= m["passed"]
        checks["per_method"][method] = m
    # Pairing across methods: same episode ids, same env seed / init state, same sampling seed, same first obs.
    wide = ep.pivot_table(index="episode_id", columns="method",
                          values=["seed", "sampling_seed", "init_state_index", "init_obs_fingerprint", "first_chunk_fingerprint"],
                          aggfunc="first")  # fmt: skip
    pairing = {}
    for field in ("seed", "sampling_seed", "init_state_index", "init_obs_fingerprint", "first_chunk_fingerprint"):
        if field in wide:
            same = wide[field].nunique(axis=1, dropna=False) == 1
            pairing[field] = {"identical_across_methods": int(same.sum()), "of": int(len(same))}
    # The init-observation fingerprint is "state|...|.../image1/image2". Proprioceptive state must match exactly.
    # Rendered images are allowed to differ by a few intensity levels: EGL rendering is not bitwise deterministic
    # in rare cases (EXP002: 6/400 episodes, |delta sum| ~ 0.01 in [0, 1] units, i.e. ~3 uint8 levels in a whole
    # 360x360x3 image), whereas any real scene difference (e.g. a fixed object moved by 1 mm) changes thousands of
    # pixels. Tolerance on the per-image pixel sum: IMAGE_SUM_TOL (0.5 of one uint8 level per 255 pixels).
    fps = ep.pivot_table(index="episode_id", columns="method", values="init_obs_fingerprint", aggfunc="first")
    state_same, image_near, image_max_delta = [], [], []
    for _, row in fps.iterrows():
        parts = [str(v).split("/") for v in row.tolist()]
        state_same.append(len({p[0] for p in parts}) == 1)
        sums = np.array([[float(img.split("|")[0]) for img in p[1:]] for p in parts])  # methods x images
        delta = float((sums.max(axis=0) - sums.min(axis=0)).max()) if sums.size else 0.0
        image_max_delta.append(delta)
        image_near.append(delta < IMAGE_SUM_TOL)
    pairing["init_state_vector"] = {"identical_across_methods": int(sum(state_same)), "of": len(state_same)}
    pairing["init_images_within_tolerance"] = {"identical_across_methods": int(sum(image_near)), "of": len(image_near),
                                               "tolerance_sum_0_1_units": IMAGE_SUM_TOL,
                                               "max_abs_delta_sum": max(image_max_delta) if image_max_delta else 0.0}  # fmt: skip
    checks["image_mismatch_episodes"] = sorted(fps.index[[not b for b in (fps.nunique(axis=1) == 1)]].tolist())
    checks["pairing"] = pairing
    hard = ("seed", "sampling_seed", "init_state_index", "init_state_vector", "init_images_within_tolerance")
    pairing_ok = all(pairing[f]["identical_across_methods"] == pairing[f]["of"] for f in hard if f in pairing)
    checks["pairing_passed"] = pairing_ok
    ok &= pairing_ok
    checks["duplicates"] = sources["duplicates"]
    checks["duplicates_conflicting"] = [d for d in sources["duplicates"] if not d["same_successes"]]
    ok &= not checks["duplicates_conflicting"]
    failed = {r: s for r, s in sources["runs"].items() if s["status"] != "completed"}
    used_runs = {u["run_dir"] for u in sources["used"]}
    checks["system_errors"] = [{"run_dir": r, **s, "tasks_used_from_it": sum(u["run_dir"] == r for u in sources["used"])}
                               for r, s in failed.items()]  # fmt: skip
    checks["runs_used"] = sorted(used_runs)
    checks["dirty_runs_used"] = sorted(r for r in used_runs if sources["runs"].get(r, {}).get("dirty"))
    checks["commits_used"] = sorted({sources["runs"][r]["commit"] for r in used_runs if r in sources["runs"]})
    checks["colocated_rendering_all"] = all((sources["runs"].get(r, {}).get("devices") or {}).get("colocated") for r in used_runs)
    checks["passed"] = bool(ok)
    return checks


# ---------------------------------------------------------------------------------------------- metrics
def method_metrics(ep: pd.DataFrame, tk: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    out = []
    for method in methods:
        e, t = ep[ep["method"] == method], tk[tk["method"] == method]
        chunk = np.concatenate([np.asarray(x, float) for x in t["chunk_ms_steady"]]) if len(t) else np.array([])
        fwd = np.concatenate([np.asarray(x, float) for x in t["sample_actions_ms_steady"]]) if len(t) else np.array([])
        warm = np.concatenate([np.asarray(x, float) for x in t["chunk_ms_warmup"]]) if len(t) else np.array([])
        k, n = int(e["success"].sum()), int(len(e))
        task_sr = e.groupby(["suite", "task_id"])["success"].mean()
        lo, hi = wilson(k, n) if n else (np.nan, np.nan)
        succ = e[e["success"]]
        out.append({
            "method": method, "execution_horizon": int(e["execution_horizon"].iloc[0]) if n else None,
            "episodes": n, "successes": k, "failures": n - k,
            "timeouts": int((e["termination_reason"] == "timeout").sum()),
            "success_rate": k / n if n else np.nan, "success_rate_task_mean": float(task_sr.mean()) if n else np.nan,
            "ci95_low": lo, "ci95_high": hi,
            "mean_episode_steps": float(e["n_steps"].mean()), "mean_episode_wall_s": float(e["episode_wall_s"].mean()),
            "mean_episode_wall_s_unrendered": float(e.loc[~e["rendered"], "episode_wall_s"].mean()),
            "policy_calls_per_episode": float(e["n_policy_calls"].mean()),
            "generated_actions_per_episode": float(e["generated_actions"].mean()),
            "executed_actions_per_episode": float(e["executed_actions"].mean()),
            "unused_actions_per_episode": float(e["unused_actions"].mean()),
            "action_utilization": float(e["executed_actions"].sum() / e["generated_actions"].sum()),
            "policy_calls_per_100_env_steps": float(100 * e["n_policy_calls"].sum() / e["n_steps"].sum()),
            "inference_time_per_episode_s": float(e["inference_time_s"].mean()),
            "inference_time_per_env_step_ms": float(1000 * e["inference_time_s"].sum() / e["n_steps"].sum()),
            "inference_time_per_successful_episode_s": float(succ["inference_time_s"].mean()) if len(succ) else np.nan,
            "inference_time_per_success_s": float(e["inference_time_s"].sum() / k) if k else np.nan,
            "latency_mean_ms": float(chunk.mean()) if chunk.size else np.nan,
            "latency_median_ms": float(np.median(chunk)) if chunk.size else np.nan,
            "latency_p95_ms": float(np.percentile(chunk, 95)) if chunk.size else np.nan,
            "latency_n_chunks": int(chunk.size),
            "policy_forward_mean_ms": float(fwd.mean()) if fwd.size else np.nan,
            "warmup_latency_mean_ms": float(warm.mean()) if warm.size else np.nan,
            "warmup_latency_max_ms": float(warm.max()) if warm.size else np.nan,
            "gpu_peak_mem_allocated_gb": float(t["gpu_peak_mem_allocated_gb"].max()) if len(t) else np.nan,
            "task_wall_s_total": float(t["task_wall_s"].sum()),
        })  # fmt: skip
    return pd.DataFrame(out)


def grouped_sr(ep: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = ep.groupby(["method", *by])["success"].agg(["sum", "count"]).reset_index()
    g["success_rate"] = g["sum"] / g["count"]
    ci = [wilson(k, n) for k, n in zip(g["sum"], g["count"], strict=True)]
    g["ci95_low"], g["ci95_high"] = [c[0] for c in ci], [c[1] for c in ci]
    return g.rename(columns={"sum": "successes", "count": "episodes"})


def paired_comparisons(ep: pd.DataFrame, methods: list[str], scope: str | None = None) -> pd.DataFrame:
    """For every ordered pair (larger s -> smaller s) of methods, episode-level paired outcomes."""
    rows = []
    data = ep if scope is None else ep[ep["suite"] == scope]
    wide = data.pivot_table(index=["suite", "task_id", "episode_index"], columns="method", values="success", aggfunc="first")
    for a, b in combinations(methods, 2):  # methods are listed from the largest to the smallest horizon
        sa, sb = wide[a].astype(bool), wide[b].astype(bool)
        improved, regressed = int((~sa & sb).sum()), int((sa & ~sb).sum())
        task_a = data[data["method"] == a].groupby(["suite", "task_id"])["success"].mean()
        task_b = data[data["method"] == b].groupby(["suite", "task_id"])["success"].mean().reindex(task_a.index)
        lo, hi = cluster_bootstrap_diff(task_a.to_numpy(float), task_b.to_numpy(float))
        rows.append({
            "scope": scope or "all", "comparison": f"{a} -> {b}", "from": a, "to": b, "pairs": int(len(wide)),
            "both_success": int((sa & sb).sum()), "both_failure": int((~sa & ~sb).sum()),
            "improved": improved, "regressed": regressed, "unchanged": int((sa == sb).sum()),
            "sr_from": float(sa.mean()), "sr_to": float(sb.mean()), "sr_change": float(sb.mean() - sa.mean()),
            "bootstrap_ci95_low": lo, "bootstrap_ci95_high": hi, "mcnemar_p": mcnemar_exact(improved, regressed),
            "tasks_improved": int((task_b > task_a).sum()), "tasks_regressed": int((task_b < task_a).sum()),
            "tasks_tied": int((task_b == task_a).sum()),
        })  # fmt: skip
    out = pd.DataFrame(rows)
    out["mcnemar_p_holm"] = holm(out["mcnemar_p"].tolist())
    return out


# ---------------------------------------------------------------------------------------------- tables
def _write(df: pd.DataFrame, md: str, path: Path) -> None:
    df.to_csv(path.with_suffix(".csv"), index=False)
    path.with_suffix(".md").write_text(md)


def _md_table(headers: list[str], rows: list[list[str]], align: list[str]) -> str:
    sep = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def write_tables(prefix: Path, label: dict, mm, suite_sr, task_sr, paired, suite_paired, task_info) -> None:
    suites = list(SUITE_LABELS)
    # Table 1: suite and average success rates (episode-weighted; equal to the task mean, see integrity).
    t1_rows, t1 = [], []
    for _, m in mm.iterrows():
        cells = [label[m["method"]]]
        rec = {"method": m["method"], "execution_horizon": m["execution_horizon"]}
        for s in suites:
            r = suite_sr[(suite_sr["method"] == m["method"]) & (suite_sr["suite"] == s)].iloc[0]
            cells.append(f"{_pct(r['success_rate'])} ({_pct(r['ci95_low'], 0)}–{_pct(r['ci95_high'], 0)})")
            rec.update({f"{s}_sr": r["success_rate"], f"{s}_ci95_low": r["ci95_low"], f"{s}_ci95_high": r["ci95_high"]})
        cells.append(f"**{_pct(m['success_rate'])}** ({_pct(m['ci95_low'], 0)}–{_pct(m['ci95_high'], 0)})")
        rec.update({"average_sr": m["success_rate"], "average_ci95_low": m["ci95_low"], "average_ci95_high": m["ci95_high"]})
        t1_rows.append(cells)
        t1.append(rec)
    md = _md_table(["Method", "Spatial", "Object", "Goal", "Long", "Average"], t1_rows, ["l", "r", "r", "r", "r", "r"])
    md += "\nSuccess rate in % (95% Wilson CI); 100 episodes per suite, 400 per method; Average = all 400 episodes.\n"
    _write(pd.DataFrame(t1), md, prefix.with_name(prefix.name + "_main_results"))

    # Table 2: computational cost.
    rows = [[label[m["method"]], f"{m['latency_mean_ms']:.1f} ms", f"{m['latency_p95_ms']:.1f} ms",
             f"{m['policy_calls_per_episode']:.1f}", f"{m['inference_time_per_episode_s']:.2f} s",
             f"{m['mean_episode_wall_s']:.1f} s"] for _, m in mm.iterrows()]  # fmt: skip
    md = _md_table(["Method", "Mean Latency", "P95 Latency", "Policy Calls/Episode", "Inference Time/Episode",
                    "Episode Duration"], rows, ["l", "r", "r", "r", "r", "r"])  # fmt: skip
    md += ("\nLatency = steady-state chunk inference (`_get_action_chunk`, CUDA-synchronised, first chunk of each job "
           "excluded). Episode duration = synchronous wall clock of one rollout (reset + simulation + inference; "
           "episode 0 of each task also renders video) -- not a physical-robot execution time.\n")
    cols = ["method", "execution_horizon", "latency_mean_ms", "latency_median_ms", "latency_p95_ms", "latency_n_chunks",
            "policy_forward_mean_ms", "warmup_latency_mean_ms", "policy_calls_per_episode", "inference_time_per_episode_s",
            "mean_episode_wall_s", "mean_episode_wall_s_unrendered", "gpu_peak_mem_allocated_gb"]  # fmt: skip
    _write(mm[cols], md, prefix.with_name(prefix.name + "_computational_cost"))

    # Secondary metrics.
    sec_cols = ["method", "execution_horizon", "episodes", "successes", "failures", "timeouts", "success_rate",
                "success_rate_task_mean", "mean_episode_steps", "policy_calls_per_episode", "generated_actions_per_episode",
                "executed_actions_per_episode", "unused_actions_per_episode", "action_utilization",
                "policy_calls_per_100_env_steps", "inference_time_per_env_step_ms", "inference_time_per_episode_s",
                "inference_time_per_successful_episode_s", "inference_time_per_success_s", "task_wall_s_total"]  # fmt: skip
    rows = [[label[m["method"]], str(m["successes"]), str(m["failures"]), str(m["timeouts"]), f"{m['mean_episode_steps']:.1f}",
             f"{m['policy_calls_per_episode']:.1f}", f"{m['generated_actions_per_episode']:.0f}",
             f"{m['executed_actions_per_episode']:.1f}", f"{m['unused_actions_per_episode']:.1f}",
             f"{100 * m['action_utilization']:.1f}%", f"{m['policy_calls_per_100_env_steps']:.2f}",
             f"{m['inference_time_per_env_step_ms']:.1f} ms", f"{m['inference_time_per_successful_episode_s']:.2f} s",
             f"{m['inference_time_per_success_s']:.2f} s"] for _, m in mm.iterrows()]  # fmt: skip
    md = _md_table(["Method", "Successes", "Failures", "Timeouts", "Steps/Ep", "Calls/Ep", "Generated/Ep", "Executed/Ep",
                    "Unused/Ep", "Action Util.", "Calls/100 Steps", "Inference/Step", "Inference/Successful Ep",
                    "Inference/Success"], rows, ["l"] + ["r"] * 13)  # fmt: skip
    md += ("\nInference/Successful Ep = mean total chunk-inference time over successful episodes only. "
           "Inference/Success = total inference time of all 400 episodes / number of successes (cost per success).\n")
    _write(mm[sec_cols], md, prefix.with_name(prefix.name + "_secondary_metrics"))

    # Table 3: task level.
    wide = task_sr.pivot_table(index=["suite", "task_id"], columns="method", values="success_rate").reset_index()
    methods = list(mm["method"])
    rows = []
    for _, r in wide.iterrows():
        rows.append([SUITE_LABELS[r["suite"]], str(int(r["task_id"])), task_info[(r["suite"], int(r["task_id"]))],
                     *[_pct(r[m], 0) for m in methods]])  # fmt: skip
    order = {s: i for i, s in enumerate(suites)}
    rows.sort(key=lambda x: (order[[k for k, v in SUITE_LABELS.items() if v == x[0]][0]], int(x[1])))
    md = _md_table(["Suite", "Task ID", "Instruction", *[f"{label[m]} SR" for m in methods]], rows,
                   ["l", "r", "l"] + ["r"] * len(methods))  # fmt: skip
    md += "\nSuccess rate in % over 10 episodes per task (same 10 initial states and seeds in every column).\n"
    wide["instruction"] = [task_info[(s, int(t))] for s, t in zip(wide["suite"], wide["task_id"], strict=True)]
    _write(wide, md, prefix.with_name(prefix.name + "_task_level"))

    # Table 4: paired comparisons (all suites) and per suite.
    def paired_md(df: pd.DataFrame, with_scope: bool) -> str:
        rows = []
        for _, p in df.iterrows():
            name = f"{label[p['from']]} → {label[p['to']]}"
            rows.append(([SUITE_LABELS.get(p["scope"], "All")] if with_scope else []) + [
                name, str(p["improved"]), str(p["regressed"]), str(p["unchanged"]),
                f"{100 * p['sr_change']:+.1f} pts ({100 * p['bootstrap_ci95_low']:+.1f}, {100 * p['bootstrap_ci95_high']:+.1f})",
                f"{p['mcnemar_p']:.3g}", f"{p['mcnemar_p_holm']:.3g}",
                f"{p['tasks_improved']}/{p['tasks_regressed']}/{p['tasks_tied']}"])  # fmt: skip
        headers = (["Scope"] if with_scope else []) + ["Comparison", "Improved Episodes", "Regressed Episodes",
                   "Unchanged Episodes", "SR Change (task-bootstrap 95% CI)", "McNemar p", "Holm p", "Tasks +/−/="]  # fmt: skip
        return _md_table(headers, rows, (["l"] if with_scope else []) + ["l", "r", "r", "r", "r", "r", "r", "r"])

    md = paired_md(paired, False) + (
        "\nPaired by episode (same task, initial state, env seed and sampling seed). Improved = fails with the larger "
        "horizon, succeeds with the smaller one. CI: 10,000 bootstrap resamples of the 40 tasks (keeps within-task "
        "correlation). McNemar: exact two-sided test on discordant pairs; Holm: adjusted over the three comparisons.\n")
    _write(paired, md, prefix.with_name(prefix.name + "_paired"))
    md = paired_md(suite_paired, True) + "\nPer suite: 100 paired episodes, bootstrap over the suite's 10 tasks; Holm within suite.\n"
    _write(suite_paired, md, prefix.with_name(prefix.name + "_suite_paired"))


# ---------------------------------------------------------------------------------------------- figures
def write_figures(prefix: Path, label: dict, mm: pd.DataFrame, suite_sr: pd.DataFrame, task_sr: pd.DataFrame, task_info) -> None:
    plt = _style()
    methods = list(mm["method"])
    color = {m: METHOD_COLORS[i] for i, m in enumerate(methods)}
    suites = list(SUITE_LABELS)

    # Fig 1: overall success rate per horizon.
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    x = np.arange(len(methods))
    ax.bar(x, 100 * mm["success_rate"], width=0.62, color=[color[m] for m in methods], edgecolor="white", linewidth=2, zorder=2)
    _errbar(ax, x, 100 * mm["success_rate"], 100 * mm["ci95_low"], 100 * mm["ci95_high"])
    for xi, (_, m) in zip(x, mm.iterrows(), strict=True):
        ax.text(xi, 100 * m["ci95_high"] + 1.5, f"{100 * m['success_rate']:.1f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [label[m] for m in methods])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("LIBERO overall success (400 episodes each)")
    _save(fig, prefix, "fig1_overall_success", mm[["method", "execution_horizon", "success_rate", "ci95_low", "ci95_high"]])
    plt.close(fig)

    # Fig 2: suite success, grouped bars.
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    width = 0.26
    for i, m in enumerate(methods):
        d = suite_sr[suite_sr["method"] == m].set_index("suite").loc[suites]
        xs = np.arange(len(suites)) + (i - 1) * width
        ax.bar(xs, 100 * d["success_rate"], width=width, color=color[m], edgecolor="white", linewidth=2, label=label[m], zorder=2)
        _errbar(ax, xs, 100 * d["success_rate"], 100 * d["ci95_low"], 100 * d["ci95_high"])
        for xv, v in zip(xs, d["success_rate"], strict=True):
            ax.text(xv, 2, f"{100 * v:.0f}", ha="center", va="bottom", fontsize=7, color="white", zorder=4)
    ax.set_xticks(np.arange(len(suites)), [SUITE_LABELS[s] for s in suites])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Success rate by LIBERO suite (100 episodes per bar, 95% Wilson CI)")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    _save(fig, prefix, "fig2_suite_success", suite_sr)
    plt.close(fig)

    # Fig 3: execution horizon vs success, small multiples (overall + suites), x = horizon on its own scale.
    panels = [("All suites", None), *[(SUITE_LABELS[s], s) for s in suites]]
    fig, axes = plt.subplots(1, len(panels), figsize=(10.0, 2.6), sharey=True)
    rows = []
    for ax, (title, s) in zip(axes, panels, strict=True):
        d = mm.set_index("method") if s is None else suite_sr[suite_sr["suite"] == s].set_index("method")
        d = d.loc[methods]
        hs = mm.set_index("method").loc[methods, "execution_horizon"].to_numpy()
        ax.fill_between(hs, 100 * d["ci95_low"], 100 * d["ci95_high"], color=INK_2, alpha=0.12, linewidth=0)
        ax.plot(hs, 100 * d["success_rate"], color=INK, linewidth=2, zorder=3)
        ax.scatter(hs, 100 * d["success_rate"], s=36, c=[color[m] for m in methods], edgecolors="white", linewidths=1.5, zorder=4)
        for h, v in zip(hs, d["success_rate"], strict=True):
            ax.text(h, 100 * v + 4, f"{100 * v:.0f}", ha="center", fontsize=8)
        ax.set_xticks(sorted(hs))
        ax.set_xlim(0, 55)
        ax.set_ylim(0, 105)
        ax.set_title(title)
        ax.set_xlabel("Execution horizon s")
        for m, h, v, lo, hi in zip(methods, hs, d["success_rate"], d["ci95_low"], d["ci95_high"], strict=True):
            rows.append({"panel": title, "method": m, "execution_horizon": int(h), "success_rate": v, "ci95_low": lo, "ci95_high": hi})
    axes[0].set_ylabel("Success rate (%)")
    fig.suptitle("Execution horizon vs. success rate (prediction horizon H = 50 fixed; band = 95% Wilson CI)", y=1.04, fontsize=10)
    _save(fig, prefix, "fig3_horizon_vs_success", pd.DataFrame(rows))
    plt.close(fig)

    # Fig 4: execution horizon vs policy calls per episode.
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    ax.bar(x, mm["policy_calls_per_episode"], width=0.62, color=[color[m] for m in methods], edgecolor="white", linewidth=2, zorder=2)
    for xi, v in zip(x, mm["policy_calls_per_episode"], strict=True):
        ax.text(xi, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [label[m] for m in methods])
    ax.set_ylabel("Policy calls per episode (mean)")
    ax.set_title("Chunk inferences per episode")
    _save(fig, prefix, "fig4_policy_calls", mm[["method", "execution_horizon", "policy_calls_per_episode",
                                                 "policy_calls_per_100_env_steps", "mean_episode_steps"]])  # fmt: skip
    plt.close(fig)

    # Fig 5: success vs total inference time per episode.
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    _errbar(ax, mm["inference_time_per_episode_s"], 100 * mm["success_rate"], 100 * mm["ci95_low"], 100 * mm["ci95_high"])
    for _, m in mm.iterrows():
        ax.scatter(m["inference_time_per_episode_s"], 100 * m["success_rate"], s=64, color=color[m["method"]],
                   edgecolors="white", linewidths=2, zorder=4)  # fmt: skip
        ax.annotate(label[m["method"]], (m["inference_time_per_episode_s"], 100 * m["success_rate"]),
                    xytext=(8, -3), textcoords="offset points", fontsize=9)  # fmt: skip
    ax.set_xlabel("Total chunk-inference time per episode (s, mean)")
    ax.set_ylabel("Success rate (%)")
    ax.set_xlim(0, max(mm["inference_time_per_episode_s"]) * 1.25)
    ax.set_title("Success vs. inference cost (V100, synchronous)")
    _save(fig, prefix, "fig5_success_vs_inference_time", mm[["method", "execution_horizon", "inference_time_per_episode_s",
                                                             "success_rate", "ci95_low", "ci95_high"]])  # fmt: skip
    plt.close(fig)

    # Fig 6: task x horizon heatmap (sequential blue, one hue light -> dark).
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    wide = task_sr.pivot_table(index=["suite", "task_id"], columns="method", values="success_rate")
    wide = wide.reindex([(s, t) for s in suites for t in sorted(task_sr[task_sr["suite"] == s]["task_id"].unique())])[methods]
    fig, ax = plt.subplots(figsize=(5.6, 11.5))
    ax.grid(False)
    ax.imshow(100 * wide.to_numpy(float), cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for (i, j), v in np.ndenumerate(wide.to_numpy(float)):
        ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=7, color="white" if v >= 0.55 else INK)
    ax.set_xticks(range(len(methods)), [label[m] for m in methods])
    ax.xaxis.tick_top()
    names = [f"{SUITE_LABELS[s]} {t}: {task_info[(s, t)][:44]}" for s, t in wide.index]
    ax.set_yticks(range(len(names)), names, fontsize=6.5)
    for b in range(10, len(names), 10):
        ax.axhline(b - 0.5, color="white", linewidth=3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Task success rate (%) per execution horizon (10 episodes per cell)", pad=24)
    data = wide.reset_index()
    data["instruction"] = [task_info[(s, t)] for s, t in zip(data["suite"], data["task_id"], strict=True)]
    _save(fig, prefix, "fig6_task_heatmap", data)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--config", required=True, type=Path)
    cli.add_argument("--allow-incomplete", action="store_true", help="write outputs even if integrity checks fail")
    cli.add_argument("--reports-dir", type=Path, default=REPO_ROOT / "reports",
                     help="tables/ and figures/ are written below it (e.g. reports/<server> for a reproduction on another machine)")
    args = cli.parse_args(argv)
    cfg = load_experiment_config(args.config)
    exp = cfg["experiment_id"]
    methods = arm_names(cfg)
    expected_tasks = list_suite_tasks(cfg["eval"]["suites"])
    task_info = {(t["suite"], t["task_id"]): t["instruction"] for t in expected_tasks}
    ep, tk, sources = load_sweep(cfg)
    if ep.empty:
        raise SystemExit("no completed sweep tasks found")
    integrity = check_integrity(cfg, ep, sources, expected_tasks)
    tables, figures = args.reports_dir / "tables", args.reports_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    (tables / f"{exp}_integrity.json").write_text(json.dumps(integrity, indent=2, default=str))
    print(f"[analysis] integrity passed: {integrity['passed']}")
    for method, m in integrity["per_method"].items():
        print(f"[analysis]   {method}: {m['unique_episode_ids']}/{integrity['expected_episodes_per_method']} episodes, "
              f"horizons={m['execution_horizons']}, passed={m['passed']}")  # fmt: skip
    if not integrity["passed"] and not args.allow_incomplete:
        raise SystemExit("integrity checks failed; see reports/tables/<EXP>_integrity.json (or pass --allow-incomplete)")

    label = {m: f"Base-S{int(ep[ep['method'] == m]['execution_horizon'].iloc[0])}" for m in methods}
    mm = method_metrics(ep, tk, methods)
    suite_sr = grouped_sr(ep, ["suite"])
    task_sr = grouped_sr(ep, ["suite", "task_id"])
    paired = paired_comparisons(ep, methods)
    suite_paired = pd.concat([paired_comparisons(ep, methods, scope=s) for s in SUITE_LABELS], ignore_index=True)
    exact = ep[~ep["episode_id"].isin(integrity["image_mismatch_episodes"])]
    paired_exact = paired_comparisons(exact, methods)
    paired_exact.to_csv(tables / f"{exp}_paired_sensitivity_exact_obs.csv", index=False)
    prefix = tables / exp
    write_tables(prefix, label, mm, suite_sr, task_sr, paired, suite_paired, task_info)
    write_figures(figures / exp, label, mm, suite_sr, task_sr, task_info)
    ep.to_csv(tables / f"{exp}_episodes_all.csv", index=False)
    analysis = {
        "integrity_passed": integrity["passed"],
        "aggregation": "Average/overall SR = mean over all episodes of a method; equals the unweighted task mean "
                       "because every task has the same number of episodes (checked: success_rate == success_rate_task_mean).",
        "methods": mm.to_dict(orient="records"),
        "suite": suite_sr.to_dict(orient="records"),
        "paired": paired.to_dict(orient="records"),
        "suite_paired": suite_paired.to_dict(orient="records"),
        "paired_sensitivity_exact_initial_observation": {
            "excluded_episode_ids": integrity["image_mismatch_episodes"], "pairs": int(paired_exact["pairs"].iloc[0]),
            "rows": paired_exact.to_dict(orient="records")},
    }  # fmt: skip
    (tables / f"{exp}_analysis.json").write_text(json.dumps(analysis, indent=2, default=float))

    # Additional metrics (metrics.py; same definitions for later RTC / QGF / AGF experiments).
    settings = run_settings(integrity["runs_used"])
    metric_tables = metrics.write_metric_tables(prefix, ep, tk, methods, **settings)
    (tables / f"{exp}_master_metrics.md").write_text(metrics.master_markdown(metric_tables["overall"], label))
    (tables / f"{exp}_suite_metrics.md").write_text(metrics.master_markdown(metric_tables["suite"], label, with_suite=True))
    new_figures = metrics.write_metric_figures(figures / exp, metric_tables, ep, tk, methods, label)
    print(f"[analysis] metric tables: master/suite/task/paired_success_steps ({settings}); figures: {new_figures}")
    agg_ok = bool(np.allclose(mm["success_rate"], mm["success_rate_task_mean"]))
    print(f"[analysis] episode mean == task mean for every method: {agg_ok}")
    print(mm[["method", "episodes", "successes", "success_rate", "latency_mean_ms", "policy_calls_per_episode"]].to_string(index=False))


if __name__ == "__main__":
    main()
