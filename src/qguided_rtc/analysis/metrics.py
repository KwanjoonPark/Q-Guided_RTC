"""Method-agnostic evaluation metrics, aggregated overall / per suite / per task (definitions: docs/experiment_protocol.md §7).

Inputs are the tables every `libero_eval` run already produces, so the same code serves E0 (EXP002) and later
RTC / QGF / AGF arms:
  episodes  one row per episode (episodes.csv / tasks_completed.jsonl schema): method, execution_horizon, suite,
            task_id, episode_index, episode_id, success, termination_reason, n_steps, n_policy_calls,
            generated_actions, executed_actions, unused_actions, inference_time_s, episode_wall_s, rendered
  tasks     one row per (method, suite, task): chunk_ms_steady / chunk_ms_warmup (lists of chunk latencies),
            gpu_peak_mem_allocated_gb
Quantities that the raw data do not contain are reported as N/A, never imputed. Success steps are computed over
successful episodes only (N/A when a group has none); paired success steps use episodes that succeeded under both
methods of a pair.

Usage from an experiment script:
  from qguided_rtc.analysis import metrics
  tables = metrics.write_metric_tables(prefix, episodes, tasks, methods, control_hz=20, num_steps=10)
  metrics.write_metric_figures(figure_prefix, tables, episodes, tasks, methods, labels)
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from qguided_rtc.analysis.plotting import GRID, INK, INK_2, METHOD_COLORS, errbar, save, style

LEVEL_KEYS = {"overall": [], "suite": ["suite"], "task": ["suite", "task_id"]}
SUITE_ORDER = ["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"]
SUITE_LABELS = {"libero_spatial": "Spatial", "libero_object": "Object", "libero_goal": "Goal", "libero_10": "Long",
                "libero_90": "LIBERO-90"}  # fmt: skip


# ---------------------------------------------------------------------------------------------- helpers
def wilson(k: int, n: int) -> tuple[float, float]:
    from lerobot.utils.eval_stats import wilson_interval  # same interval LeRobot reports

    return tuple(float(x) for x in wilson_interval(int(k), int(n))) if n else (np.nan, np.nan)


def _q(values: np.ndarray, q: float) -> float:
    return float(np.percentile(values, q)) if values.size else np.nan


def cluster_bootstrap_mean(values: np.ndarray, clusters: np.ndarray, reps: int = 5000, seed: int = 0) -> tuple[float, float]:
    """95% percentile CI of the mean, resampling clusters (tasks) with replacement; episodes if one cluster."""
    values, clusters = np.asarray(values, float), np.asarray(clusters)
    if values.size == 0:
        return np.nan, np.nan
    groups = [values[clusters == c] for c in np.unique(clusters)]
    if len(groups) == 1:  # a single task: resample its episodes
        groups = [np.array([v]) for v in values]
    rng = np.random.default_rng(seed)
    sums = np.array([g.sum() for g in groups])
    counts = np.array([g.size for g in groups])
    idx = rng.integers(0, len(groups), size=(reps, len(groups)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def _concat(series: pd.Series) -> np.ndarray:
    arrays = [np.asarray(x, float) for x in series if x is not None and len(x)]
    return np.concatenate(arrays) if arrays else np.array([])


# ---------------------------------------------------------------------------------------------- metrics
def summarize(episodes: pd.DataFrame, tasks: pd.DataFrame, level: str, *, control_hz: float, num_steps: int) -> pd.DataFrame:
    """All metrics for every (method[, suite[, task]]) group at `level` in {overall, suite, task}."""
    keys = ["method", *LEVEL_KEYS[level]]
    rows = []
    for key, e in episodes.groupby(keys, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        sel = dict(zip(keys, key, strict=True))
        t = tasks
        for k, v in sel.items():
            t = t[t[k] == v]
        succ = e[e["success"].astype(bool)]
        steps_s = succ["n_steps"].to_numpy(float)
        k_succ, n = int(len(succ)), int(len(e))
        lo, hi = wilson(k_succ, n)
        st_lo, st_hi = cluster_bootstrap_mean(steps_s, (succ["suite"] + "/" + succ["task_id"].astype(str)).to_numpy())
        chunk, warm = _concat(t["chunk_ms_steady"]), _concat(t["chunk_ms_warmup"])
        unrendered_succ = succ[~succ["rendered"].astype(bool)]
        rows.append({
            "level": level, **sel, "execution_horizon": int(e["execution_horizon"].iloc[0]),
            "episodes": n, "successes": k_succ, "failures": n - k_succ,
            "timeouts": int((e["termination_reason"] == "timeout").sum()),
            "success_rate": k_succ / n, "success_rate_ci95_low": lo, "success_rate_ci95_high": hi,
            "timeout_rate": float((e["termination_reason"] == "timeout").mean()),
            "success_step_n": k_succ,
            "success_step_mean": float(steps_s.mean()) if k_succ else np.nan,
            "success_step_median": float(np.median(steps_s)) if k_succ else np.nan,
            "success_step_p95": _q(steps_s, 95),
            "success_step_ci95_low": st_lo, "success_step_ci95_high": st_hi,
            "episode_steps_mean": float(e["n_steps"].mean()),
            "latency_mean_ms": float(chunk.mean()) if chunk.size else np.nan,
            "latency_median_ms": float(np.median(chunk)) if chunk.size else np.nan,
            "latency_p95_ms": _q(chunk, 95),
            "latency_n_chunks": int(chunk.size),
            "warmup_latency_mean_ms": float(warm.mean()) if warm.size else np.nan,
            "policy_calls_per_episode": float(e["n_policy_calls"].mean()),
            "nfe_per_episode": float(e["n_policy_calls"].mean() * num_steps),
            "vlm_prefix_passes_per_episode": float(e["n_policy_calls"].mean()),
            "inference_time_per_episode_s": float(e["inference_time_s"].mean()),
            "inference_time_per_successful_episode_s": float(succ["inference_time_s"].mean()) if k_succ else np.nan,
            "inference_cost_per_success_s": float(e["inference_time_s"].sum() / k_succ) if k_succ else np.nan,
            "gpu_peak_mem_allocated_gb": float(t["gpu_peak_mem_allocated_gb"].max()) if len(t) else np.nan,
            "action_utilization": float(e["executed_actions"].sum() / e["generated_actions"].sum()),
            "generated_actions_per_episode": float(e["generated_actions"].mean()),
            "executed_actions_per_episode": float(e["executed_actions"].mean()),
            "unused_actions_per_episode": float(e["unused_actions"].mean()),
            "inference_time_per_100_steps_s": float(100 * e["inference_time_s"].sum() / e["n_steps"].sum()),
            "success_wall_s_mean": float(succ["episode_wall_s"].mean()) if k_succ else np.nan,
            "success_wall_s_unrendered_mean": float(unrendered_succ["episode_wall_s"].mean()) if len(unrendered_succ) else np.nan,
            "sim_success_time_s_mean": float(steps_s.mean() / control_hz) if k_succ else np.nan,
            "sim_success_time_s_median": float(np.median(steps_s) / control_hz) if k_succ else np.nan,
            "sim_success_time_s_p95": _q(steps_s, 95) / control_hz if k_succ else np.nan,
            "sim_success_time_sync_s_mean": float((steps_s / control_hz + succ["inference_time_s"].to_numpy(float)).mean()) if k_succ else np.nan,
            "control_hz": control_hz, "num_flow_steps": num_steps,
            **realtime_metrics(e, control_hz),
        })  # fmt: skip
    return pd.DataFrame(rows)


def _mean(e: pd.DataFrame, col: str) -> float:
    if col not in e:
        return np.nan
    v = pd.to_numeric(e[col], errors="coerce")
    return float(v.mean()) if v.notna().any() else np.nan


def realtime_metrics(e: pd.DataFrame, control_hz: float) -> dict[str, float]:
    """Chunk-scheduler metrics (EXP003+); N/A for runs without a scheduler (e.g. EXP002). See protocol §7."""
    if "execution_mode" not in e:
        return {}
    n_steps = e["n_steps"].sum()
    guided = pd.to_numeric(e["guided_chunks"], errors="coerce").sum()
    jump, within = _mean(e, "boundary_jump_mean"), _mean(e, "within_chunk_jump_mean")
    return {
        "boundary_jump_mean": jump, "boundary_jump_arm_mean": _mean(e, "boundary_jump_arm_mean"),
        "boundary_jump_max_mean": _mean(e, "boundary_jump_max"), "within_chunk_jump_mean": within,
        "boundary_to_within_ratio": jump / within if within and not np.isnan(within) else np.nan,
        "overlap_error_mean": _mean(e, "overlap_error_mean"), "frozen_prefix_error_mean": _mean(e, "frozen_prefix_error_mean"),
        "obs_to_action_latency_steps": _mean(e, "obs_to_action_latency_steps"),
        "obs_to_action_latency_s": _mean(e, "obs_to_action_latency_steps") / control_hz,
        "delay_actual_mean": _mean(e, "delay_actual_mean"),
        "delay_actual_max": float(pd.to_numeric(e["delay_actual_max"], errors="coerce").max()),
        "deadline_miss_rate": float(pd.to_numeric(e["deadline_misses"], errors="coerce").sum() / guided) if guided else np.nan,
        "underflow_steps_per_episode": _mean(e, "underflow_steps"),
        "hold_steps_per_episode": _mean(e, "hold_steps"),
        "waiting_time_ratio": float(pd.to_numeric(e["hold_steps"], errors="coerce").sum() / n_steps) if n_steps else np.nan,
        "vjp_per_episode": _mean(e, "vjp_calls"),
        "request_schedule_ok": bool(e["request_steps_ok"].map(lambda v: v is not False and str(v) != "False").all()),
    }  # fmt: skip


IDEAL_SYNC_MODES = ("", "sync")  # no chunk scheduler (LeRobot's queue, e.g. EXP002) or its sync mode: inference pauses the simulator


def success_time(e: pd.DataFrame, control_hz: float) -> dict[str, float | str]:
    """Success time of the successful episodes = action time + inference wait time, means over successes (protocol §7).

    Action time: executed (non-hold) env steps until success / control_hz. Inference wait: the time the robot stands
    still for inference. Under ideal sync (no scheduler, or its `sync` mode) the simulator is paused during inference,
    so the wait is the episode's inference time (the synchronous variant of §7; the first episode of a job without
    warm-up calls includes the warm-up chunk). Under the real-time modes (delayed sync, naive async, RTC) inference
    runs while the simulated clock advances, so the wait is the episode's hold steps (delayed-sync holds and buffer
    underflow) / control_hz. `success_time_basis` names which applies (`mixed` when a group holds both).
    """
    succ = e[e["success"].astype(bool)]
    if succ.empty:
        return {"success_time_s_mean": np.nan, "success_action_time_s_mean": np.nan,
                "success_wait_time_s_mean": np.nan, "success_time_basis": "N/A"}  # fmt: skip
    mode = succ["execution_mode"].fillna("").astype(str) if "execution_mode" in succ else pd.Series("", index=succ.index)
    ideal = mode.isin(IDEAL_SYNC_MODES)
    steps = succ["n_steps"].to_numpy(float)
    holds = pd.to_numeric(succ["hold_steps"], errors="coerce").fillna(0.0).to_numpy(float) if "hold_steps" in succ else np.zeros(len(succ))
    action = np.where(ideal, steps, steps - holds) / control_hz
    wait = np.where(ideal, succ["inference_time_s"].to_numpy(float), holds / control_hz)
    basis = "ideal sync: wait = inference time" if ideal.all() else "real time: wait = hold steps" if not ideal.any() else "mixed"
    return {"success_time_s_mean": float((action + wait).mean()), "success_action_time_s_mean": float(action.mean()),
            "success_wait_time_s_mean": float(wait.mean()), "success_time_basis": basis}  # fmt: skip


def paired_success_steps(episodes: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Steps of episodes that succeeded under both methods of a pair (overall, per suite, per task)."""
    from scipy.stats import wilcoxon

    wide_s = episodes.pivot_table(index=["suite", "task_id", "episode_index"], columns="method", values="success", aggfunc="first")
    wide_n = episodes.pivot_table(index=["suite", "task_id", "episode_index"], columns="method", values="n_steps", aggfunc="first")
    rows = []
    for a, b in combinations(methods, 2):
        both = wide_s[a].astype(bool) & wide_s[b].astype(bool)
        common = wide_n.loc[both, [a, b]].reset_index()
        common["diff"] = common[b] - common[a]
        scopes = [("overall", None, None, common)]
        scopes += [("suite", s, None, g) for s, g in common.groupby("suite", sort=False)]
        scopes += [("task", s, t, g) for (s, t), g in common.groupby(["suite", "task_id"], sort=False)]
        for level, suite, task, g in scopes:
            diff = g["diff"].to_numpy(float)
            nz = diff[diff != 0]
            lo, hi = cluster_bootstrap_mean(diff, (g["suite"] + "/" + g["task_id"].astype(str)).to_numpy())
            rows.append({
                "level": level, "suite": suite, "task_id": task, "comparison": f"{a} -> {b}", "from": a, "to": b,
                "common_success_n": int(len(g)), "steps_from_mean": float(g[a].mean()) if len(g) else np.nan,
                "steps_to_mean": float(g[b].mean()) if len(g) else np.nan,
                "diff_mean": float(diff.mean()) if diff.size else np.nan,
                "diff_median": float(np.median(diff)) if diff.size else np.nan,
                "diff_ci95_low": lo, "diff_ci95_high": hi,
                "to_faster_n": int((diff < 0).sum()), "to_slower_n": int((diff > 0).sum()), "equal_n": int((diff == 0).sum()),
                "wilcoxon_p": float(wilcoxon(nz).pvalue) if nz.size >= 1 else np.nan,
            })  # fmt: skip
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- outputs
def _order(df: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    df = df.copy()
    df["_m"] = df["method"].map({m: i for i, m in enumerate(methods)})
    sort = ["_m"]
    if "suite" in df:
        df["_s"] = df["suite"].map({s: i for i, s in enumerate(SUITE_ORDER)})
        sort += ["_s"] + (["task_id"] if "task_id" in df else [])
    return df.sort_values(sort).drop(columns=[c for c in ("_m", "_s") if c in df])


def write_metric_tables(prefix: Path, episodes: pd.DataFrame, tasks: pd.DataFrame, methods: list[str], *,
                        control_hz: float, num_steps: int) -> dict[str, pd.DataFrame]:  # fmt: skip
    """<prefix>_{master,suite,task}_metrics.csv, <prefix>_paired_success_steps.csv (+ .md for master / suite)."""
    tables = {level: _order(summarize(episodes, tasks, level, control_hz=control_hz, num_steps=num_steps), methods)
              for level in LEVEL_KEYS}  # fmt: skip
    tables["paired"] = paired_success_steps(episodes, methods)
    names = {"overall": "master_metrics", "suite": "suite_metrics", "task": "task_metrics", "paired": "paired_success_steps"}
    for key, name in names.items():
        tables[key].to_csv(prefix.with_name(f"{prefix.name}_{name}.csv"), index=False, na_rep="N/A")
    return tables


def _fmt(v, spec: str) -> str:
    return "N/A" if v is None or (isinstance(v, float) and np.isnan(v)) else format(v, spec)


def master_markdown(table: pd.DataFrame, labels: dict[str, str], with_suite: bool = False) -> str:
    cols = [("SR %", lambda r: f"{100 * r['success_rate']:.1f}"), ("Timeout %", lambda r: f"{100 * r['timeout_rate']:.1f}"),
            ("Success step mean / med / p95", lambda r: f"{_fmt(r['success_step_mean'], '.1f')} / {_fmt(r['success_step_median'], '.0f')} / {_fmt(r['success_step_p95'], '.0f')}"),
            ("Ep. steps", lambda r: f"{r['episode_steps_mean']:.1f}"),
            ("Latency mean / med / p95 (ms)", lambda r: f"{_fmt(r['latency_mean_ms'], '.1f')} / {_fmt(r['latency_median_ms'], '.1f')} / {_fmt(r['latency_p95_ms'], '.1f')}"),
            ("Calls / ep", lambda r: f"{r['policy_calls_per_episode']:.1f}"), ("NFE / ep", lambda r: f"{r['nfe_per_episode']:.0f}"),
            ("Inference / ep (s)", lambda r: f"{r['inference_time_per_episode_s']:.2f}"),
            ("Inference / success (s)", lambda r: _fmt(r["inference_cost_per_success_s"], ".2f")),
            ("GPU peak (GB)", lambda r: _fmt(r["gpu_peak_mem_allocated_gb"], ".2f")),
            ("Action util. %", lambda r: f"{100 * r['action_utilization']:.1f}"),
            ("Gen / exec / unused per ep", lambda r: f"{r['generated_actions_per_episode']:.0f} / {r['executed_actions_per_episode']:.1f} / {r['unused_actions_per_episode']:.1f}"),
            ("Inference / 100 steps (s)", lambda r: f"{r['inference_time_per_100_steps_s']:.2f}"),
            ("Success wall (s)", lambda r: _fmt(r["success_wall_s_mean"], ".1f")),
            ("Sim. success time (s)", lambda r: _fmt(r["sim_success_time_s_mean"], ".2f"))]  # fmt: skip
    head = (["Suite"] if with_suite else []) + ["Method"] + [c for c, _ in cols]
    lines = ["| " + " | ".join(head) + " |", "| " + " | ".join(["---"] * (2 if with_suite else 1) + ["---:"] * len(cols)) + " |"]
    for _, r in table.iterrows():
        lead = ([SUITE_LABELS.get(r["suite"], r["suite"])] if with_suite else []) + [labels[r["method"]]]
        lines.append("| " + " | ".join(lead + [f(r) for _, f in cols]) + " |")
    return "\n".join(lines) + "\n"


def write_metric_figures(prefix: Path, tables: dict[str, pd.DataFrame], episodes: pd.DataFrame, tasks: pd.DataFrame,
                         methods: list[str], labels: dict[str, str], start: int = 7) -> list[str]:  # fmt: skip
    """New figures only (suite success, policy calls and success-vs-cost already exist as fig2 / fig4 / fig5)."""
    plt = style()
    color = {m: METHOD_COLORS[i % len(METHOD_COLORS)] for i, m in enumerate(methods)}
    suites = [s for s in SUITE_ORDER if s in set(episodes["suite"])]
    groups = [("All", None), *[(SUITE_LABELS[s], s) for s in suites]]
    written, n = [], start

    def grouped_bars(metric: str, lo: str | None, hi: str | None, ylabel: str, title: str, name: str, fmt: str,
                     scale: float = 1.0, ref: dict | None = None):  # fmt: skip
        nonlocal n
        fig, ax = plt.subplots(figsize=(7.0, 3.2))
        width = 0.8 / len(methods)
        rows = []
        for i, m in enumerate(methods):
            vals, los, his = [], [], []
            for _, s in groups:
                r = (tables["overall"] if s is None else tables["suite"][tables["suite"]["suite"] == s])
                r = r[r["method"] == m].iloc[0]
                vals.append(scale * r[metric])
                los.append(scale * r[lo] if lo else np.nan)
                his.append(scale * r[hi] if hi else np.nan)
                rows.append({"group": "All" if s is None else s, "method": m, metric: r[metric],
                             **({lo: r[lo], hi: r[hi]} if lo else {})})  # fmt: skip
            xs = np.arange(len(groups)) + (i - (len(methods) - 1) / 2) * width
            ax.bar(xs, vals, width=width, color=color[m], edgecolor="white", linewidth=2, label=labels[m], zorder=2)
            if lo:
                errbar(ax, xs, vals, los, his)
            for x, v, top in zip(xs, vals, his if lo else vals, strict=True):  # label above the CI cap if any
                ax.annotate(format(v, fmt), (x, top), xytext=(0, 3), textcoords="offset points",
                            ha="center", fontsize=7, color=INK)  # fmt: skip
            if ref and m in ref:
                ax.axhline(ref[m], color=color[m], linestyle=(0, (4, 3)), linewidth=1, zorder=1)
        ax.set_xticks(np.arange(len(groups)), [g for g, _ in groups])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(ncol=len(methods), loc="upper center", bbox_to_anchor=(0.5, -0.1))
        ax.margins(y=0.12)
        save(fig, prefix, f"fig{n}_{name}", pd.DataFrame(rows))
        written.append(f"fig{n}_{name}")
        plt.close(fig)
        n += 1

    grouped_bars("success_step_mean", "success_step_ci95_low", "success_step_ci95_high", "Env steps (successful episodes)",
                 "Success step: mean steps to success (95% CI, task bootstrap)", "success_steps_by_suite", ".0f")  # fmt: skip

    # Success-step distribution: ECDF per suite.
    fig, axes = plt.subplots(1, len(suites), figsize=(10.0, 2.8), sharey=True)
    rows = []
    for ax, s in zip(np.atleast_1d(axes), suites, strict=True):
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        for m in methods:
            v = np.sort(episodes[(episodes["method"] == m) & (episodes["suite"] == s) & episodes["success"].astype(bool)]["n_steps"].to_numpy(float))
            if v.size:
                ax.step(v, np.arange(1, v.size + 1) / v.size, where="post", color=color[m], linewidth=2, label=labels[m])
                rows += [{"suite": s, "method": m, "n_steps": float(x), "ecdf": (i + 1) / v.size} for i, x in enumerate(v)]
        ax.set_title(SUITE_LABELS[s])
        ax.set_xlabel("Steps to success")
    np.atleast_1d(axes)[0].set_ylabel("Fraction of successful episodes")
    np.atleast_1d(axes)[0].legend(loc="lower right")
    fig.suptitle("Success-step distribution (ECDF over successful episodes; each method has its own successes)", y=1.04, fontsize=10)
    save(fig, prefix, f"fig{n}_success_step_distribution", pd.DataFrame(rows))
    written.append(f"fig{n}_success_step_distribution")
    plt.close(fig)
    n += 1

    # Latency distribution: ECDF of steady-state chunk latencies.
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    rows = []
    for m in methods:
        v = np.sort(_concat(tasks[tasks["method"] == m]["chunk_ms_steady"]))
        ax.step(v, np.arange(1, v.size + 1) / v.size, where="post", color=color[m], linewidth=2, label=f"{labels[m]} (n={v.size})")
        rows += [{"method": m, "quantile": q, "latency_ms": float(np.percentile(v, q))} for q in range(0, 101)]
    ax.set_xlabel("Chunk inference latency (ms, steady state)")
    ax.set_ylabel("Fraction of chunks")
    ax.set_title("Inference latency distribution (V100)")
    ax.legend(loc="lower right")
    save(fig, prefix, f"fig{n}_latency_distribution", pd.DataFrame(rows))
    written.append(f"fig{n}_latency_distribution")
    plt.close(fig)
    n += 1

    grouped_bars("inference_time_per_episode_s", None, None, "Seconds per episode (mean)",
                 "Total chunk-inference time per episode", "inference_time_per_episode", ".2f")  # fmt: skip
    horizons = {m: tables["overall"][tables["overall"]["method"] == m]["execution_horizon"].iloc[0] for m in methods}
    chunk = int(episodes["chunk_size"].iloc[0]) if "chunk_size" in episodes else 50
    grouped_bars("action_utilization", None, None, "Executed / generated actions (%)",
                 f"Action utilization (dashed: theoretical s / H, H = {chunk})", "action_utilization", ".1f",
                 scale=100, ref={m: 100 * horizons[m] / chunk for m in methods})  # fmt: skip

    # Paired success-step difference: one panel per comparison, rows = All + suites.
    paired = tables["paired"]
    comps = list(dict.fromkeys(paired["comparison"]))
    fig, axes = plt.subplots(1, len(comps), figsize=(10.0, 2.9), sharey=True)
    rows = []
    for ax, c in zip(np.atleast_1d(axes), comps, strict=True):
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
        d = paired[paired["comparison"] == c]
        sel = [d[d["level"] == "overall"].iloc[0]] + [d[(d["level"] == "suite") & (d["suite"] == s)].iloc[0] for s in suites]
        ys = np.arange(len(sel))[::-1]
        for y, r, (name, _) in zip(ys, sel, groups, strict=True):
            ax.errorbar(r["diff_mean"], y, xerr=[[r["diff_mean"] - r["diff_ci95_low"]], [r["diff_ci95_high"] - r["diff_mean"]]],
                        fmt="o", color=INK, ecolor=INK_2, elinewidth=1, capsize=3, markersize=6)  # fmt: skip
            ax.annotate(f"{r['diff_mean']:+.0f} (n={r['common_success_n']})", (r["diff_mean"], y), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=7)  # fmt: skip
            rows.append({"comparison": c, "group": name, "diff_mean": r["diff_mean"], "diff_ci95_low": r["diff_ci95_low"],
                         "diff_ci95_high": r["diff_ci95_high"], "common_success_n": r["common_success_n"]})  # fmt: skip
        ax.axvline(0, color=INK_2, linewidth=1)
        ax.set_ylim(-0.6, len(sel) - 0.2)
        a, b = c.split(" -> ")
        ax.set_title(f"{labels[b]} − {labels[a]}")
        ax.set_xlabel("Δ steps to success (common successes)")
        ax.set_yticks(ys, [g for g, _ in groups])
    fig.suptitle("Paired success-step difference (episodes that succeed under both; 95% CI, task bootstrap; < 0 = faster)",
                 y=1.04, fontsize=10)  # fmt: skip
    save(fig, prefix, f"fig{n}_paired_success_step_difference", pd.DataFrame(rows))
    written.append(f"fig{n}_paired_success_step_difference")
    plt.close(fig)
    return written
