"""Analyse EXP003 (Phase 1, RTC on SmolVLA / LIBERO): integrity, tables and figures for Experiments A–E.

Inputs (everything regenerated from raw run files): the sweep runs of `configs/experiment/exp003_*.yaml`, the EXP002
synchronous references (`base_s25`, `base_s10`: same episodes, init states and seeds) and the newest latency-benchmark
run. Each experiment is checked with the EXP002 integrity gate (`horizon_sweep.check_integrity`) together with its
EXP002 reference, so pairing across experiments is verified too (protocol §8). Metrics: `qguided_rtc.analysis.metrics`.

Outputs:
  reports/tables/EXP003_integrity.json, EXP003_{A_correctness, C_main_results, C_paired, C_realtime, B_delay_sweep,
    B_paired, D_short_horizon, E_measured, latency}.{md,csv}, EXP003_C_{master,suite,task}_metrics.csv,
    EXP003_C_paired_success_steps.csv, EXP003_episodes_all.csv, EXP003_analysis.json
  reports/figures/EXP003_fig{1..7}_*.{png,pdf} + _data.csv
Usage:  python -m qguided_rtc.analysis.rtc_evaluation [--allow-incomplete]
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import qguided_rtc
from qguided_rtc.analysis import metrics
from qguided_rtc.analysis.horizon_sweep import _md_table, _pct, check_integrity, load_sweep, paired_comparisons, wilson
from qguided_rtc.analysis.plotting import GRID, INK, INK_2, errbar, save, style
from qguided_rtc.evaluation.sweep import arm_names, list_suite_tasks
from qguided_rtc.utils.config import load_experiment_config

REPO_ROOT = Path(qguided_rtc.__file__).resolve().parents[2]
CONFIGS = {"A": "exp003_a_correctness", "B": "exp003_b_delay_sweep", "C": "exp003_c_main", "D": "exp003_d_short_horizon",
           "E": "exp003_e_measured"}  # fmt: skip
REFERENCE_CONFIG = "exp002_baseline_horizon_sweep"
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
SUITE_LABELS = metrics.SUITE_LABELS
FAMILY_LABEL = {"base": "Sync (EXP002)", "sync": "Sync", "delayedsync": "Delayed sync", "naive": "Naive async",
                "rtc": "RTC (full)", "rtcid": "RTC (LeRobot)", "rtcoff": "RTC disabled"}  # fmt: skip
# Fixed colour per method family (dataviz categorical slots 1-5, validated light mode); the reference stays grey.
FAMILY_COLOR = {"naive": "#257de0", "rtc": "#f47230", "rtcid": "#00b894", "delayedsync": "#f2a600", "rtcoff": "#ee7fac",
                "sync": INK_2, "base": INK_2}  # fmt: skip
CONTROL_HZ = 20.0


# ---------------------------------------------------------------------------------------------- arms
def parse_arm(name: str) -> dict[str, Any]:
    m = re.fullmatch(r"(base|sync|delayedsync|naive|rtcid|rtcoff|rtc)_s(\d+)(?:_d(\d+)|_(measured))?", name)
    if not m:
        raise ValueError(f"unexpected arm name {name!r}")
    family, s, d, measured = m.groups()
    return {"family": family, "s": int(s), "d": 0 if family in ("base", "sync") else (None if measured else int(d)),
            "measured": bool(measured)}  # fmt: skip


def label(name: str) -> str:
    a = parse_arm(name)
    tail = " measured d" if a["measured"] else (f" d={a['d']}" if a["family"] not in ("base", "sync") else "")
    return f"{FAMILY_LABEL[a['family']]} s={a['s']}{tail}"


# ---------------------------------------------------------------------------------------------- loading
def expected_tasks(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    ids = cfg["eval"].get("task_ids")
    return [t for t in list_suite_tasks(cfg["eval"]["suites"]) if ids is None or t["task_id"] in ids]


def load_reference(methods: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    cfg = load_experiment_config(REPO_ROOT / "configs/experiment" / f"{REFERENCE_CONFIG}.yaml")
    cfg["sweep"] = {**cfg["sweep"], "methods": methods}
    cfg.pop("arms", None)
    return load_sweep(cfg)


def load_experiment(tag: str, ref: tuple[pd.DataFrame, pd.DataFrame, dict]) -> dict[str, Any]:
    """Episodes / tasks of one experiment plus its EXP002 reference arm, restricted to the experiment's tasks."""
    cfg = load_experiment_config(REPO_ROOT / "configs/experiment" / f"{CONFIGS[tag]}.yaml")
    ep, tk, sources = load_sweep(cfg)
    arms = arm_names(cfg)
    s_values = sorted({parse_arm(a)["s"] for a in arms})
    ref_arms = [f"base_s{s}" for s in s_values]
    tasks = expected_tasks(cfg)
    keys = {(t["suite"], t["task_id"]) for t in tasks}
    rep, rtk, rsrc = ref
    in_scope = lambda df: df[[(s, t) in keys for s, t in zip(df["suite"], df["task_id"], strict=True)]]  # noqa: E731
    rep, rtk = in_scope(rep[rep["method"].isin(ref_arms)]), in_scope(rtk[rtk["method"].isin(ref_arms)])
    ep_all = pd.concat([ep, rep], ignore_index=True) if len(ep) else rep.copy()
    tk_all = pd.concat([tk, rtk], ignore_index=True)
    used = {u["run_dir"] for u in rsrc["used"] if u["method"] in ref_arms and (u["suite"], u["task_id"]) in keys}
    src_all = {"used": sources["used"] + [u for u in rsrc["used"] if u["method"] in ref_arms and (u["suite"], u["task_id"]) in keys],
               "duplicates": sources["duplicates"], "runs": {**sources["runs"], **{r: rsrc["runs"][r] for r in used}}}  # fmt: skip
    gate_cfg = {**cfg, "sweep": {**cfg["sweep"], "arms": [{"name": a, "method": a} for a in [*ref_arms, *arms]]}}
    integrity = check_integrity(gate_cfg, ep_all, src_all, tasks) if len(ep) else {"passed": False, "reason": "no runs"}
    for df in (ep_all, tk_all):
        arm = df["method"].map(parse_arm)
        df["family"], df["s"], df["d"] = arm.map(lambda a: a["family"]), arm.map(lambda a: a["s"]), arm.map(lambda a: a["d"])
        df["experiment"] = tag
    ep_all["source_experiment"] = np.where(ep_all["method"].isin(ref_arms), "EXP002", "EXP003")
    return {"tag": tag, "cfg": cfg, "arms": arms, "ref_arms": ref_arms, "methods": [*ref_arms, *arms], "ep": ep_all,
            "tk": tk_all, "integrity": integrity, "tasks": tasks}  # fmt: skip


def blank_realtime(df: pd.DataFrame, ref_arms: list[str], cols: list[str]) -> None:
    """EXP002 reference rows have no scheduler records: their real-time metrics are N/A, not 0."""
    for c in cols:
        if c in df:
            df[c] = df[c].astype(object)
            df.loc[df["method"].isin(ref_arms), c] = np.nan


def summarize(x: dict[str, Any], level: str = "overall") -> pd.DataFrame:
    df = metrics.summarize(x["ep"], x["tk"], level, control_hz=CONTROL_HZ, num_steps=10)
    rt = [c for c in metrics.realtime_metrics(x["ep"][x["ep"]["method"] == x["arms"][0]], CONTROL_HZ)]
    blank_realtime(df, x["ref_arms"], rt)
    df = metrics._order(df, x["methods"])
    arm = df["method"].map(parse_arm)
    df["family"], df["s"], df["d"] = arm.map(lambda a: a["family"]), arm.map(lambda a: a["s"]), arm.map(lambda a: a["d"])
    return df


# ---------------------------------------------------------------------------------------------- A: correctness
def trajectory(row: pd.Series) -> dict[str, np.ndarray] | None:
    if not isinstance(row.get("trajectory_path"), str):
        return None
    with np.load(Path(row["run_dir"]) / row["trajectory_path"], allow_pickle=True) as z:
        return {k: z[k] for k in ("chunks_norm", "executed_actions_norm", "executed_source_chunk", "executed_chunk_index",
                                  "chunk_request_step", "chunk_release_step", "chunk_d_actual", "chunk_latency_ms")}  # fmt: skip


def equivalence(ep: pd.DataFrame, a: str, b: str) -> dict[str, Any]:
    """Episode-by-episode comparison of two arms that must behave identically (protocol §8, D21)."""
    A = ep[ep["method"] == a].set_index("episode_id")
    B = ep[ep["method"] == b].set_index("episode_id").reindex(A.index)
    out = {"from": a, "to": b, "episodes": len(A)}
    for col in ("success", "n_steps", "init_obs_fingerprint", "first_chunk_fingerprint", "action_min", "action_max"):
        out[f"same_{col}"] = int((A[col].astype(str) == B[col].astype(str)).sum())
    bitwise, first_div = 0, []
    for eid in A.index:
        ta, tb = trajectory(A.loc[eid]), trajectory(B.loc[eid])
        if ta is None or tb is None:
            continue
        same = ta["chunks_norm"].shape == tb["chunks_norm"].shape and np.array_equal(ta["chunks_norm"], tb["chunks_norm"]) \
            and np.array_equal(ta["executed_actions_norm"], tb["executed_actions_norm"])  # fmt: skip
        bitwise += same
        if not same:
            n = min(len(ta["chunks_norm"]), len(tb["chunks_norm"]))
            k = next(i for i in range(n + 1) if i == n or not np.array_equal(ta["chunks_norm"][i], tb["chunks_norm"][i]))
            ea, eb = ta["executed_actions_norm"], tb["executed_actions_norm"]
            m = min(len(ea), len(eb))
            prior_same = k < n and np.array_equal(ea[: int(ta["chunk_request_step"][k])], eb[: int(ta["chunk_request_step"][k])])
            first_div.append({"episode_id": eid, "chunk": k, "request_step": int(ta["chunk_request_step"][k]) if k < n else None,
                              "max_abs_diff": float(np.abs(ta["chunks_norm"][k] - tb["chunks_norm"][k]).max()) if k < n else None,
                              "executed_identical_before": bool(prior_same), "steps": [len(ea), len(eb)], "compared_steps": m})  # fmt: skip
    has = all("trajectory_path" in df and df["trajectory_path"].notna().all() for df in (A, B))
    out["trajectories_bitwise_identical"] = bitwise if has else None
    out["divergences"] = first_div
    return out


# ---------------------------------------------------------------------------------------------- tables
def sr_cell(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f} [{100 * lo:.0f}, {100 * hi:.0f}]"


def suite_sr_table(x: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    ep = x["ep"]
    rows, md = [], []
    for m in x["methods"]:
        e = ep[ep["method"] == m]
        rec = {"method": m, "label": label(m)}
        cells = []
        for s in [*SUITES, None]:
            g = e if s is None else e[e["suite"] == s]
            k, n = int(g["success"].sum()), len(g)
            lo, hi = wilson(k, n) if n else (np.nan, np.nan)
            key = "all" if s is None else s
            rec.update({f"{key}_sr": k / n if n else np.nan, f"{key}_ci_low": lo, f"{key}_ci_high": hi, f"{key}_n": n})
            cells.append(sr_cell(k, n) if n else "N/A")
        rows.append(rec)
        md.append([label(m), *cells])
    table = _md_table(["Method", *[SUITE_LABELS[s] for s in SUITES], "Average"], md, ["l"] + ["r"] * 5)
    return pd.DataFrame(rows), table


def paired_table(ep: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    rows = []
    for a, b in pairs:
        r = paired_comparisons(ep[ep["method"].isin([a, b])], [a, b]).iloc[0].to_dict()
        rows.append(r)
    out = pd.DataFrame(rows)
    from qguided_rtc.analysis.horizon_sweep import holm

    out["mcnemar_p_holm"] = holm(out["mcnemar_p"].tolist())
    return out


def paired_md(df: pd.DataFrame, by_delay: bool = False, label_fn=None) -> str:
    label_fn = label_fn or label
    rows = [[*( [str(r["delay"])] if by_delay else []), f"{label_fn(r['from'])} → {label_fn(r['to'])}", str(r["pairs"]),
             f"{_pct(r['sr_from'])} → {_pct(r['sr_to'])}", f"{100 * r['sr_change']:+.1f}",
             f"[{100 * r['bootstrap_ci95_low']:+.1f}, {100 * r['bootstrap_ci95_high']:+.1f}]",
             f"{r['improved']} / {r['regressed']}", f"{r['mcnemar_p']:.3f}", f"{r['mcnemar_p_holm']:.3f}"] for _, r in df.iterrows()]  # fmt: skip
    head = [*(["d"] if by_delay else []), "Comparison", "Pairs", "SR % (from → to)", "Δ pts", "95% CI (task bootstrap)",
            "Only-to / only-from succeeds", "McNemar p", "Holm p"]  # fmt: skip
    return _md_table(head, rows, (["r"] if by_delay else []) + ["l"] + ["r"] * 7)


def f(v, spec=".2f") -> str:
    return metrics._fmt(v, spec)


def realtime_md(df: pd.DataFrame, with_measured: bool = False) -> str:
    cols = [("SR %", lambda r: f"{100 * r['success_rate']:.1f}"),
            ("Success step", lambda r: f(r["success_step_mean"], ".1f")),
            ("Sim. success time (s)", lambda r: f(r["sim_success_time_s_mean"], ".2f")),
            ("Boundary jump (7-D / arm)", lambda r: f"{f(r['boundary_jump_mean'], '.3f')} / {f(r['boundary_jump_arm_mean'], '.3f')}"),
            ("Within-chunk step", lambda r: f(r["within_chunk_jump_mean"], ".3f")),
            ("Jump ratio", lambda r: f(r["boundary_to_within_ratio"], ".2f")),
            ("Frozen-prefix err.", lambda r: f(r["frozen_prefix_error_mean"], ".3f")),
            ("Overlap err.", lambda r: f(r["overlap_error_mean"], ".3f")),
            ("Obs→action (steps / s)", lambda r: f"{f(r['obs_to_action_latency_steps'], '.1f')} / {f(r['obs_to_action_latency_s'], '.2f')}"),
            ("Hold steps / ep", lambda r: f(r["hold_steps_per_episode"], ".1f")),
            ("Waiting ratio %", lambda r: f(100 * r["waiting_time_ratio"], ".1f") if not pd.isna(r["waiting_time_ratio"]) else "N/A"),
            ("NFE / VJP per ep", lambda r: f"{r['nfe_per_episode']:.0f} / {f(r['vjp_per_episode'], '.0f')}")]  # fmt: skip
    if with_measured:
        cols += [("d actual mean / max", lambda r: f"{f(r['delay_actual_mean'], '.1f')} / {f(r['delay_actual_max'], '.0f')}"),
                 ("Deadline miss %", lambda r: f(100 * r["deadline_miss_rate"], ".1f") if not pd.isna(r["deadline_miss_rate"]) else "N/A"),
                 ("Underflow steps / ep", lambda r: f(r["underflow_steps_per_episode"], ".1f")),
                 ("Rollout latency mean / p95 (ms)", lambda r: f"{f(r['latency_mean_ms'], '.0f')} / {f(r['latency_p95_ms'], '.0f')}")]  # fmt: skip
    rows = [[label(r["method"]), *[fn(r) for _, fn in cols]] for _, r in df.iterrows()]
    return _md_table(["Method", *[c for c, _ in cols]], rows, ["l"] + ["r"] * len(cols))


def latest_latency_benchmark() -> tuple[Path | None, dict | None]:
    cfg = load_experiment_config(REPO_ROOT / "configs/experiment" / f"{CONFIGS['E']}.yaml")
    base = Path(cfg["output"]["root"]) / "EXP003" / "libero" / "latency_benchmark" / f"seed_{cfg['seed']}"
    runs = sorted(p for p in base.glob("run_*") if (p / "summary.json").exists()
                  and json.loads((p / "metadata.json").read_text()).get("status") == "completed") if base.exists() else []  # fmt: skip
    return (runs[-1], json.loads((runs[-1] / "summary.json").read_text())) if runs else (None, None)


def latency_md(summary: dict) -> tuple[pd.DataFrame, str]:
    names = {"base_inference_mode": "Base (inference_mode)", "base_no_grad": "Base (no_grad)",
             "rtc_identity": "RTC (LeRobot, no Jacobian)", "rtc_full": "RTC (full VJP)", "qgf": "QGF (critic gradient)"}  # fmt: skip
    rows, md = [], []
    for v, r in summary["variants"].items():
        lat = r["chunk_latency_ms"]
        rows.append({"variant": v, **{f"latency_{k}_ms": lat[k] for k in ("mean", "median", "p95", "std", "min", "max")},
                     "n": lat["n"], **{k: r[k] for k in ("overhead_vs_base_ms", "overhead_vs_base_ratio", "nfe_per_chunk",
                     "vjp_per_chunk", "peak_mem_allocated_gb", "implied_delay_steps_mean", "implied_delay_steps_p95",
                     "fits_rtc_constraint_p95", "frozen_prefix_error_mean", "overlap_error_mean")}})  # fmt: skip
        md.append([names.get(v, v), f"{lat['mean']:.0f} / {lat['median']:.0f} / {lat['p95']:.0f}",
                   f"{r['overhead_vs_base_ms']:+.0f} ({r['overhead_vs_base_ratio']:.2f}×)", f"{r['nfe_per_chunk']:.0f}",
                   f"{r['vjp_per_chunk']:.0f}", f"{r['peak_mem_allocated_gb']:.3f}",
                   f"{r['implied_delay_steps_mean']} / {r['implied_delay_steps_p95']}",
                   "yes" if r["fits_rtc_constraint_p95"] else "no",
                   f"{r['frozen_prefix_error_mean']:.3f} / {r['overlap_error_mean']:.3f}"])  # fmt: skip
    head = ["Variant", "Chunk latency mean / median / p95 (ms)", "Overhead vs base", "NFE / chunk", "VJP / chunk",
            "GPU peak (GB)", "d at 20 Hz mean / p95", "p95 d ≤ min(s, H−s)", "Frozen / overlap err."]  # fmt: skip
    return pd.DataFrame(rows), _md_table(head, md, ["l"] + ["r"] * 8)


# ---------------------------------------------------------------------------------------------- figures
def _color(m: str) -> str:
    return FAMILY_COLOR[parse_arm(m)["family"]]


def fig_vs_delay(prefix: Path, B: dict[str, Any], s_b: pd.DataFrame) -> list[str]:
    plt = style()
    fams = ["naive", "rtc", "rtcid"]
    ref = B["ep"][B["ep"]["method"] == B["ref_arms"][0]]
    written = []
    # fig1: success rate vs delay
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    rows = []
    offsets = {"naive": -0.35, "rtc": 0.0, "rtcid": 0.35}
    for fam in fams:
        d = s_b[s_b["family"] == fam].sort_values("d")
        xs = d["d"].to_numpy(float) + offsets[fam]
        ax.plot(xs, 100 * d["success_rate"], color=FAMILY_COLOR[fam], linewidth=2, marker="o", markersize=7,
                markeredgecolor="white", markeredgewidth=1.5, label=FAMILY_LABEL[fam], zorder=3)  # fmt: skip
        errbar(ax, xs, 100 * d["success_rate"], 100 * d["success_rate_ci95_low"], 100 * d["success_rate_ci95_high"])
        rows += d[["method", "family", "d", "success_rate", "success_rate_ci95_low", "success_rate_ci95_high", "episodes"]].to_dict("records")
    k, n = int(ref["success"].sum()), len(ref)
    ax.axhline(100 * k / n, color=INK_2, linestyle=(0, (4, 3)), linewidth=1, zorder=1)
    ax.annotate(f"Sync s=25, no delay (EXP002): {100 * k / n:.0f}%", (0, 100 * k / n), xytext=(2, 4), textcoords="offset points",
                fontsize=7, color=INK_2)  # fmt: skip
    rows.append({"method": B["ref_arms"][0], "family": "base", "d": 0, "success_rate": k / n, "episodes": n})
    ax.set_xticks(sorted(s_b["d"].dropna().unique()))
    ax.set_xlabel("Inference delay d (controller steps at 20 Hz)")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"Success vs inference delay (s = 25; task 0 of 4 suites, {int(d['episodes'].iloc[0])} episodes per point, 95% Wilson CI)", fontsize=9)
    ax.legend(loc="lower left")
    save(fig, prefix, "fig1_success_vs_delay", pd.DataFrame(rows))
    written.append("fig1_success_vs_delay")
    plt.close(fig)
    # fig2: discontinuity / prefix adherence vs delay (small multiples, one measure per axis)
    panels = [("boundary_jump_mean", "Chunk-boundary jump ‖Δa‖"), ("frozen_prefix_error_mean", "Frozen-prefix error (i < d)"),
              ("overlap_error_mean", "Overlap error (d ≤ i < H−s)")]  # fmt: skip
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0))
    rows = []
    for ax, (col, title) in zip(axes, panels, strict=True):
        for fam in fams:
            d = s_b[s_b["family"] == fam].sort_values("d")
            ax.plot(d["d"], d[col], color=FAMILY_COLOR[fam], linewidth=2, marker="o", markersize=7, markeredgecolor="white",
                    markeredgewidth=1.5, label=FAMILY_LABEL[fam])  # fmt: skip
            rows += [{"panel": col, "method": r["method"], "family": fam, "d": r["d"], "value": r[col]} for _, r in d.iterrows()]
        ax.set_title(title)
        ax.set_xlabel("Inference delay d (steps)")
        ax.set_xticks(sorted(s_b["d"].dropna().unique()))
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Normalised action units (episode mean)")
    axes[2].legend(loc="lower right")
    within = s_b["within_chunk_jump_mean"].mean()
    axes[0].axhline(within, color=INK_2, linestyle=(0, (4, 3)), linewidth=1)
    axes[0].annotate(f"within-chunk step ≈ {within:.2f}", (0, within), xytext=(2, -10), textcoords="offset points", fontsize=7, color=INK_2)
    fig.suptitle("Action continuity vs inference delay (s = 25)", y=1.03, fontsize=10)
    save(fig, prefix, "fig2_continuity_vs_delay", pd.DataFrame(rows))
    written.append("fig2_continuity_vs_delay")
    plt.close(fig)
    return written


def grouped_bars(prefix: Path, name: str, x: dict, table_suite: pd.DataFrame, table_all: pd.DataFrame, col: str, lo: str | None,
                 hi: str | None, ylabel: str, title: str, fmt: str, scale: float = 1.0) -> str:  # fmt: skip
    plt = style()
    methods = x["methods"]
    groups = [("Average", None), *[(SUITE_LABELS[s], s) for s in SUITES]]
    fig, ax = plt.subplots(figsize=(8.0, 3.4))
    width = 0.8 / len(methods)
    rows = []
    for i, m in enumerate(methods):
        vals, los, his = [], [], []
        for _, s in groups:
            r = (table_all if s is None else table_suite[table_suite["suite"] == s])
            r = r[r["method"] == m].iloc[0]
            vals.append(scale * r[col])
            los.append(scale * r[lo] if lo else np.nan)
            his.append(scale * r[hi] if hi else np.nan)
            rows.append({"group": s or "all", "method": m, col: r[col], **({lo: r[lo], hi: r[hi]} if lo else {})})
        xs = np.arange(len(groups)) + (i - (len(methods) - 1) / 2) * width
        ax.bar(xs, vals, width=width, color=_color(m), edgecolor="white", linewidth=2, label=label(m), zorder=2)
        if lo:
            errbar(ax, xs, vals, los, his)
        for xx, v, top in zip(xs, vals, his if lo else vals, strict=True):
            if not np.isnan(v):
                ax.annotate(format(v, fmt), (xx, top if not np.isnan(top) else v), xytext=(0, 3), textcoords="offset points",
                            ha="center", fontsize=6.5, color=INK)  # fmt: skip
    ax.set_xticks(np.arange(len(groups)), [g for g, _ in groups])
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)
    ax.legend(ncol=min(len(methods), 5), loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=7.5)
    ax.margins(y=0.15)
    save(fig, prefix, name, pd.DataFrame(rows))
    plt.close(fig)
    return name


def fig_boundary_trajectory(prefix: Path, C: dict[str, Any]) -> str | None:
    """Executed actions around chunk switches for one paired episode (succeeded under every C arm)."""
    plt = style()
    arms = [m for m in C["arms"] if parse_arm(m)["family"] in ("naive", "rtc", "rtcid", "delayedsync")]
    ep = C["ep"]
    wide = ep[ep["method"].isin(arms)].pivot_table(index="episode_id", columns="method", values="success", aggfunc="first")
    ok = wide.index[wide.astype(bool).all(axis=1)].tolist()
    if not ok:
        return None
    eid = sorted(ok, key=lambda e: (SUITES.index(e.split("/")[0]), int(e.split("/")[1]), int(e.split("/")[2])))[0]
    dims = [(0, "Δx"), (1, "Δy"), (2, "Δz"), (6, "gripper")]
    fig, axes = plt.subplots(len(arms), len(dims), figsize=(11.0, 2.0 * len(arms)), sharex=True, squeeze=False)
    rows = []
    for i, m in enumerate(arms):
        row = ep[(ep["method"] == m) & (ep["episode_id"] == eid)].iloc[0]
        t = trajectory(row)
        exe, src, idx = t["executed_actions_norm"], t["executed_source_chunk"], t["executed_chunk_index"]
        steps = np.arange(len(exe))
        for j, (dim, name) in enumerate(dims):
            ax = axes[i, j]
            ax.grid(axis="x", color=GRID, linewidth=0.8)
            held = src < 0
            ax.plot(steps, np.where(held, np.nan, exe[:, dim]), color=_color(m), linewidth=2, zorder=3)
            if held.any():
                ax.scatter(steps[held], np.full(held.sum(), exe[~held, dim].min() if (~held).any() else 0.0), s=4, color=INK_2,
                           zorder=2, label="hold" if j == 0 else None)  # fmt: skip
            for k in range(1, len(t["chunks_norm"])):
                rel = int(t["chunk_release_step"][k])
                if rel >= len(exe):
                    continue
                ax.axvline(rel, color=INK_2, linewidth=0.8, linestyle=(0, (2, 2)), zorder=1)
                prev_steps = np.flatnonzero(src == k - 1)  # where the previous chunk stopped being executed
                if prev_steps.size:
                    stop, first = int(prev_steps[-1]) + 1, int(idx[prev_steps[-1]]) + 1
                    span = np.arange(first, min(t["chunks_norm"].shape[1], first + 15))
                    ax.plot(stop + span - first, t["chunks_norm"][k - 1][span, dim], color=_color(m), linewidth=1,
                            linestyle=(0, (3, 2)), alpha=0.8, zorder=2)  # fmt: skip
            rows += [{"method": m, "episode_id": eid, "step": int(s_), "dim": name, "action_norm": float(exe[s_, dim]),
                      "source_chunk": int(src[s_])} for s_ in steps]  # fmt: skip
            if i == 0:
                ax.set_title(name)
            if j == 0:
                ax.set_ylabel(label(m).replace(" s=25", "\ns=25"), fontsize=7.5)
            if i == len(arms) - 1:
                ax.set_xlabel("Env step")
    fig.suptitle(f"Executed actions (normalised) around chunk switches — episode {eid} (first episode, in evaluation order, that "
                 f"succeeded under every arm)\nsolid: executed · dashed: the previous chunk's remaining plan that the new chunk "
                 f"replaced · dotted vertical: new chunk released · grey marks: hold steps", fontsize=9)  # fmt: skip
    fig.tight_layout()
    name = "fig5_chunk_boundary_trajectory"
    save(fig, prefix, name, pd.DataFrame(rows))
    plt.close(fig)
    return name


def fig_latency(prefix: Path, summary: dict) -> str:
    plt = style()
    names = {"base_inference_mode": "Base (inference_mode)", "base_no_grad": "Base (no_grad)",
             "rtc_identity": "RTC (LeRobot)", "rtc_full": "RTC (full VJP)"}  # fmt: skip
    colors = {"base_inference_mode": INK_2, "base_no_grad": INK_2, "rtc_identity": FAMILY_COLOR["rtcid"], "rtc_full": FAMILY_COLOR["rtc"]}
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    rows = []
    variants = list(summary["variants"])
    for i, v in enumerate(variants):
        lat = summary["variants"][v]["chunk_latency_ms"]
        ax.barh(i, lat["mean"], color=colors.get(v, INK_2), height=0.6, edgecolor="white", linewidth=2, zorder=2)
        ax.errorbar(lat["mean"], i, xerr=[[0], [lat["p95"] - lat["mean"]]], fmt="none", ecolor=INK, elinewidth=1, capsize=3, zorder=3)
        ax.annotate(f"{lat['mean']:.0f} ms (p95 {lat['p95']:.0f})", (lat["p95"], i), xytext=(6, -3), textcoords="offset points",
                    fontsize=7.5, color=INK)  # fmt: skip
        rows.append({"variant": v, **lat})
    s, hz = summary["settings"]["execution_horizon_s"], summary["settings"]["control_hz"]
    budget = 1e3 * min(s, summary["settings"]["chunk_size"] - s) / hz
    fixed = 1e3 * summary["settings"]["inference_delay_d"] / hz
    for xv, txt in ((fixed, f"d = {summary['settings']['inference_delay_d']} steps"), (budget, f"min(s, H−s) = {min(s, summary['settings']['chunk_size'] - s)} steps")):
        ax.axvline(xv, color=INK_2, linestyle=(0, (4, 3)), linewidth=1, zorder=1)
        ax.annotate(txt, (xv, -0.55), xytext=(3, 0), textcoords="offset points", fontsize=7, color=INK_2, va="bottom")
    ax.set_yticks(range(len(variants)), [names.get(v, v) for v in variants])
    ax.set_ylim(len(variants) - 0.5, -0.9)  # inverted; room above the first bar for the reference-line labels
    ax.set_xlabel("Chunk latency (ms), bar = mean, whisker = p95")
    ax.set_title(f"Controlled latency benchmark ({summary['settings']['gpu']}, {summary['settings']['n_inputs']} inputs × "
                 f"{summary['settings']['n_timed_per_input']} calls)", fontsize=9)  # fmt: skip
    ax.margins(x=0.25)
    name = "fig6_latency_benchmark"
    save(fig, prefix, name, pd.DataFrame(rows))
    plt.close(fig)
    return name


def fig_measured_delay(prefix: Path, E: dict[str, Any]) -> str:
    plt = style()
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    rows = []
    width = 0.27
    allv = []
    for i, m in enumerate(E["arms"]):
        d_act = []
        for _, row in E["ep"][E["ep"]["method"] == m].iterrows():
            t = trajectory(row)
            d_act += [int(v) for v in t["chunk_d_actual"][1:] if not np.isnan(v)]
        allv += d_act
        vals, counts = np.unique(d_act, return_counts=True)
        ax.bar(vals + (i - 1) * width, counts / max(1, len(d_act)), width=width, color=_color(m), edgecolor="white",
               linewidth=1, label=f"{label(m)} (n={len(d_act)} chunks)", zorder=2)  # fmt: skip
        rows += [{"method": m, "d_actual": int(v), "fraction": c / len(d_act), "count": int(c)} for v, c in zip(vals, counts, strict=True)]
    s = parse_arm(E["arms"][0])["s"]
    ax.axvline(50 - s + 0.5, color=INK_2, linestyle=(0, (4, 3)), linewidth=1)
    ax.annotate(f"H − s = {50 - s}:\nlater → buffer\nunderflow", (50 - s + 0.5, ax.get_ylim()[1] * 0.6), xytext=(4, 0),
                textcoords="offset points", fontsize=7, color=INK_2)  # fmt: skip
    ax.set_xlabel("Measured delay d = ceil(latency × 20 Hz) per re-planned chunk (steps)")
    ax.set_ylabel("Fraction of chunks")
    ax.set_title("Experiment E: measured inference delay (rollouts, 3 concurrent jobs)", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.55, 1.0), fontsize=7)
    name = "fig7_measured_delay_distribution"
    save(fig, prefix, name, pd.DataFrame(rows))
    plt.close(fig)
    return name


# ---------------------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--allow-incomplete", action="store_true", help="write outputs even if an integrity gate fails")
    cli.add_argument("--only", nargs="*", default=list(CONFIGS), help="subset of experiments (A..E)")
    cli.add_argument("--reports-dir", type=Path, default=REPO_ROOT / "reports", help="tables/ and figures/ go here")
    args = cli.parse_args(argv)
    tables, figures = args.reports_dir / "tables", args.reports_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    tp, fp = tables / "EXP003", figures / "EXP003"
    ref = load_reference(["base_s25", "base_s10"])
    X = {tag: load_experiment(tag, ref) for tag in args.only}
    integrity = {tag: x["integrity"] for tag, x in X.items()}
    (tables / "EXP003_integrity.json").write_text(json.dumps(integrity, indent=2, default=str))
    for tag, x in X.items():
        print(f"[analysis] {tag}: integrity passed={x['integrity'].get('passed')} | arms={x['arms']} | ref={x['ref_arms']} | "
              f"dirty runs used={len(x['integrity'].get('dirty_runs_used', []))}")  # fmt: skip
    if not all(i.get("passed") for i in integrity.values()) and not args.allow_incomplete:
        raise SystemExit("integrity gate failed; see reports/tables/EXP003_integrity.json (or pass --allow-incomplete)")
    analysis: dict[str, Any] = {"integrity_passed": {t: i.get("passed") for t, i in integrity.items()}}
    pd.concat([x["ep"] for x in X.values()], ignore_index=True).to_csv(tables / "EXP003_episodes_all.csv", index=False)
    written = []

    if "A" in X:
        A = X["A"]
        checks = [equivalence(A["ep"], "base_s25", "sync_s25"), equivalence(A["ep"], "sync_s25", "naive_s25_d0"),
                  equivalence(A["ep"], "naive_s25_d5", "rtcoff_s25_d5")]  # fmt: skip
        s_a = summarize(A)
        rows = [[f"{label(c['from'])} → {label(c['to'])}", str(c["episodes"]), str(c["same_success"]), str(c["same_n_steps"]),
                 str(c["same_init_obs_fingerprint"]), str(c["same_first_chunk_fingerprint"]),
                 "N/A (EXP002 stored no chunks)" if c["trajectories_bitwise_identical"] is None else str(c["trajectories_bitwise_identical"]),
                 "; ".join(f"{d['episode_id']}: chunk {d['chunk']} at step {d['request_step']} (max abs. diff {d['max_abs_diff']:.3f}, "
                           f"executed actions identical before: {d['executed_identical_before']})" for d in c["divergences"]) or "–"]
                for c in checks]  # fmt: skip
        md = "## Equivalence checks (libero_spatial task 0, 10 episodes)\n\n" + _md_table(
            ["Comparison", "Episodes", "Same success", "Same steps", "Same init obs", "Same first chunk", "All chunks + actions bitwise", "Divergences"],
            rows, ["l"] + ["r"] * 6 + ["l"])  # fmt: skip
        md += "\n## All Experiment A arms\n\n" + realtime_md(s_a)
        (tables / "EXP003_A_correctness.md").write_text(md)
        s_a.to_csv(tables / "EXP003_A_correctness.csv", index=False, na_rep="N/A")
        analysis["A"] = {"equivalence": checks}

    if "C" in X:
        C = X["C"]
        sr, sr_md = suite_sr_table(C)
        sr.to_csv(tables / "EXP003_C_main_results.csv", index=False)
        mt = metrics.write_metric_tables(tables / "EXP003_C", C["ep"], C["tk"], C["methods"], control_hz=CONTROL_HZ, num_steps=10)
        for key in ("overall", "suite", "task"):
            blank_realtime(mt[key], C["ref_arms"], list(metrics.realtime_metrics(C["ep"][C["ep"]["method"] == C["arms"][0]], CONTROL_HZ)))
        labels = {m: label(m) for m in C["methods"]}
        fam = {parse_arm(m)["family"]: m for m in C["methods"]}
        pairs = [(fam["naive"], fam["rtc"]), (fam["naive"], fam["rtcid"]), (fam["rtc"], fam["rtcid"]), (fam["delayedsync"], fam["naive"]),
                 (fam["delayedsync"], fam["rtc"]), (fam["delayedsync"], fam["rtcid"]), (fam["base"], fam["delayedsync"]),
                 (fam["base"], fam["naive"]), (fam["base"], fam["rtc"]), (fam["base"], fam["rtcid"])]  # fmt: skip
        paired = paired_table(C["ep"], pairs)
        paired.to_csv(tables / "EXP003_C_paired.csv", index=False)
        pss = mt["paired"][(mt["paired"]["level"] == "overall")]
        pss_rows = [[f"{labels[r['from']]} → {labels[r['to']]}", str(r["common_success_n"]), f"{r['steps_from_mean']:.1f} → {r['steps_to_mean']:.1f}",
                     f"{r['diff_mean']:+.1f} [{r['diff_ci95_low']:+.1f}, {r['diff_ci95_high']:+.1f}]", f"{r['diff_median']:+.0f}",
                     f"{r['to_faster_n']} / {r['to_slower_n']} / {r['equal_n']}", f(r["wilcoxon_p"], ".3g")]
                    for _, r in pss.iterrows() if (r["from"], r["to"]) in set(pairs)]  # fmt: skip
        md = ("## Success rate by suite (%, 95% Wilson CI; 10 tasks × 10 episodes per suite)\n\n" + sr_md +
              "\n## Paired episode outcomes (same init state, env seed, sampling seed)\n\n" + paired_md(paired) +
              "\n## Paired success step (episodes successful under both)\n\n" +
              _md_table(["Comparison", "Common successes", "Steps (from → to)", "Δ mean [95% CI]", "Δ median", "To faster / slower / equal", "Wilcoxon p"],
                        pss_rows, ["l"] + ["r"] * 6) +
              "\n## All metrics\n\n" + metrics.master_markdown(mt["overall"], labels) +
              "\n## By suite\n\n" + metrics.master_markdown(mt["suite"], labels, with_suite=True))  # fmt: skip
        (tables / "EXP003_C_main_results.md").write_text(md)
        rt = summarize(C)
        rt.to_csv(tables / "EXP003_C_realtime.csv", index=False, na_rep="N/A")
        (tables / "EXP003_C_realtime.md").write_text("## Real-time metrics, s = 25, d = 10 (fixed delay: no deadline misses / underflow by construction)\n\n" + realtime_md(rt))
        written.append(grouped_bars(fp, "fig3_suite_success_rate", C, mt["suite"], mt["overall"], "success_rate", "success_rate_ci95_low",
                                    "success_rate_ci95_high", "Success rate (%)", "Experiment C: success rate by suite, s = 25, d = 10 (95% Wilson CI)", ".0f", 100.0))  # fmt: skip
        written.append(grouped_bars(fp, "fig4_completion_time", C, mt["suite"], mt["overall"], "sim_success_time_s_mean", None, None,
                                    "Seconds at 20 Hz (successful episodes)", "Experiment C: simulated task completion time (success step / 20 Hz; holds included)", ".1f"))  # fmt: skip
        tr = fig_boundary_trajectory(fp, C)
        if tr:
            written.append(tr)
        analysis["C"] = {"suite_sr": sr.to_dict("records"), "paired": paired.to_dict("records"), "realtime": rt.to_dict("records")}

    if "B" in X:
        B = X["B"]
        s_b = summarize(B)
        s_b.to_csv(tables / "EXP003_B_delay_sweep.csv", index=False, na_rep="N/A")
        pairs = []
        for d in sorted(s_b["d"].dropna().unique()):
            arms = {parse_arm(m)["family"]: m for m in B["arms"] if parse_arm(m)["d"] == d}
            pairs += [(arms["naive"], arms["rtc"]), (arms["naive"], arms["rtcid"])]
        bp = paired_table(B["ep"], pairs)
        bp["delay"] = bp["from"].map(lambda m: parse_arm(m)["d"])
        bp.to_csv(tables / "EXP003_B_paired.csv", index=False)
        rows = []
        for d in sorted(s_b[s_b["family"] != "base"]["d"].unique()):
            g = s_b[s_b["d"] == d].set_index("family")
            cell = lambda fam, col, spec: f(g.loc[fam, col], spec) if fam in g.index else "N/A"  # noqa: E731
            rows.append([str(int(d)), *[sr_cell(int(round(g.loc[fm, "success_rate"] * g.loc[fm, "episodes"])), int(g.loc[fm, "episodes"])) for fm in ("naive", "rtc", "rtcid")],
                         *[f"{cell(fm, 'boundary_jump_mean', '.3f')}" for fm in ("naive", "rtc", "rtcid")],
                         *[f"{cell(fm, 'frozen_prefix_error_mean', '.3f')}" for fm in ("naive", "rtc", "rtcid")],
                         *[f"{cell(fm, 'success_step_mean', '.1f')}" for fm in ("naive", "rtc", "rtcid")]])  # fmt: skip
        ref_sr = s_b[s_b["family"] == "base"].iloc[0]
        md = (f"## Success rate and continuity vs delay (s = 25; task 0 of each suite, 40 episodes per cell). Sync s = 25 without delay "
              f"(EXP002, same episodes): {100 * ref_sr['success_rate']:.1f}%\n\n" +
              _md_table(["d", "SR naive", "SR RTC (full)", "SR RTC (LeRobot)", "Jump naive", "Jump RTC", "Jump RTC-LR",
                         "Frozen err. naive", "Frozen err. RTC", "Frozen err. RTC-LR", "Succ. step naive", "Succ. step RTC", "Succ. step RTC-LR"],
                        rows, ["r"] * 13) +
              "\n## Paired outcomes per delay\n\n" + paired_md(bp, by_delay=True) + "\n## All metrics\n\n" + realtime_md(s_b))  # fmt: skip
        (tables / "EXP003_B_delay_sweep.md").write_text(md)
        written += fig_vs_delay(fp, B, s_b[s_b["family"] != "base"])
        analysis["B"] = {"summary": s_b.to_dict("records"), "paired": bp.to_dict("records")}

    if "D" in X:
        D = X["D"]
        s_d = summarize(D)
        s_d.to_csv(tables / "EXP003_D_short_horizon.csv", index=False, na_rep="N/A")
        pairs = []
        for d in sorted(s_d[s_d["family"] != "base"]["d"].unique()):
            arms = {parse_arm(m)["family"]: m for m in D["arms"] if parse_arm(m)["d"] == d}
            pairs += [(arms["naive"], arms["rtc"]), (arms["naive"], arms["rtcid"])]
        dp = paired_table(D["ep"], pairs)
        dp["delay"] = dp["from"].map(lambda m: parse_arm(m)["d"])
        dp.to_csv(tables / "EXP003_D_paired.csv", index=False)
        (tables / "EXP003_D_short_horizon.md").write_text(
            "## s = 10 (task 0 of each suite, 40 episodes per arm; reference: EXP002 sync s = 10, same episodes)\n\n" + realtime_md(s_d) +
            "\n## Paired outcomes\n\n" + paired_md(dp, by_delay=True))  # fmt: skip
        analysis["D"] = {"summary": s_d.to_dict("records"), "paired": dp.to_dict("records")}

    if "E" in X:
        E = X["E"]
        s_e = summarize(E)
        s_e.to_csv(tables / "EXP003_E_measured.csv", index=False, na_rep="N/A")
        bench_dir, bench = latest_latency_benchmark()
        md = ("## Measured-delay rollouts (s = 25, task 0 of each suite, 40 episodes per arm; 3 jobs ran concurrently, one per GPU). "
              "Not comparable with fixed-delay results.\n\n" + realtime_md(s_e, with_measured=True))  # fmt: skip
        (tables / "EXP003_E_measured.md").write_text(md)
        written.append(fig_measured_delay(fp, E))
        analysis["E"] = {"summary": s_e.to_dict("records")}
        if bench:
            lt, lt_md = latency_md(bench)
            lt.to_csv(tables / "EXP003_latency.csv", index=False)
            (tables / "EXP003_latency.md").write_text(
                f"## Controlled latency benchmark (`{bench_dir}`)\n\nSame process, GPU, checkpoint, precision ({bench['settings']['dtype']}), "
                f"inputs, noise and previous chunk for every variant; {bench['settings']['n_warmup']} warm-up calls; s = "
                f"{bench['settings']['execution_horizon_s']}, d = {bench['settings']['inference_delay_d']}.\n\n" + lt_md)  # fmt: skip
            written.append(fig_latency(fp, bench))
            analysis["latency_benchmark"] = {"run_dir": str(bench_dir), **bench}
    (tables / "EXP003_analysis.json").write_text(json.dumps(analysis, indent=2, default=lambda o: None if o is pd.NA else float(o) if isinstance(o, (np.floating, np.integer)) else str(o)))
    print(f"[analysis] tables -> {tables}/EXP003_*; figures -> {figures}/EXP003_{written}")


if __name__ == "__main__":
    main()
