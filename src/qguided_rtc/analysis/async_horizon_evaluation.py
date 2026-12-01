"""Analyse EXP007 (naive async and RTC-Identity with the measured latency under EXP006's action budget) together with
EXP002 (ideal sync), EXP005 (time-constrained delayed sync) and EXP006 (action-budget delayed sync).

Fourteen conditions on all 40 LIBERO tasks, paired by episode (same init state, env seed, sampling seed, reset order):
  Sync-S50 / S25 / S10        EXP002: the simulator paused during inference
  TC-DS-S50 / S25 / S10       EXP005: delayed sync, the suite limit L counts holds
  AB-DS-S50 / S25 / S10       EXP006: delayed sync, L counts non-hold actions only
  Naive-S50 / S25 / S10       EXP007: naive async, L counts non-hold actions (actions run while a chunk is computed)
  RTC-Id-S25 / S10            EXP007: RTC-Identity (LeRobot RTCProcessor as shipped), same rule
For the action-budget conditions the time-constrained outcome is the same rollout cut at L env steps (verified
identical up to L for delayed sync, naive async and RTC-Identity), and SR(T) is computed from the recorded success
times; nothing is extrapolated.

Real-time quantities per chunk-scheduler episode (from the trajectories, identical definitions for EXP005-EXP007):
effective re-planning interval (mean gap between chunk requests), observation-to-action age (env steps between a
chunk's observation and the step that executes one of its actions), late chunks (d > s), deadline misses (guided
chunk with d > d_est), buffer underflow (hold because the current chunk ran out), first-chunk hold, boundary jump.

Outputs: reports/tables/EXP007_*.{md,csv,json}, reports/figures/EXP007_fig1-8 (+ _data.csv)
Usage:  python -m qguided_rtc.analysis.async_horizon_evaluation [--allow-incomplete]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from qguided_rtc.analysis import budget_matched_evaluation as B
from qguided_rtc.analysis import metrics
from qguided_rtc.analysis.delayed_sync_evaluation import chunk_table, paired_decomposition
from qguided_rtc.analysis.horizon_sweep import _md_table, check_integrity, load_sweep
from qguided_rtc.analysis.plotting import GRID, INK, INK_2, errbar, save, style
from qguided_rtc.analysis.rtc_evaluation import paired_md, paired_table
from qguided_rtc.evaluation.sweep import list_suite_tasks

HORIZONS = B.HORIZONS
NAIVE = {s: f"naive_s{s}_action_budget" for s in HORIZONS}
RTC = {s: f"rtcid_s{s}_action_budget" for s in (25, 10)}
PROTOCOLS = (*B.PROTOCOLS, ("naive", "Naive async (EXP007)", NAIVE), ("rtc", "RTC-Identity (EXP007)", RTC))
SHORT = {**B.SHORT, "naive": "Naive", "rtc": "RTC-Id"}
LABEL = {m: f"{SHORT[p]}-S{s}" for p, _, arms in PROTOCOLS for s, m in arms.items()}
PROTO_OF = {m: p for p, _, arms in PROTOCOLS for m in arms.values()}
METHODS = [m for _, _, arms in PROTOCOLS for m in arms.values()]
BUDGETED = ("ab", "naive", "rtc")  # one action-budget rollout; the time-constrained outcome is its cut at L
COLOR = {**B.COLOR, "naive": "#f2a600", "rtc": "#ee7fac"}
CONTROL_HZ = B.CONTROL_HZ
H = 50


def load_all() -> dict:
    parts = [B.cfg("exp007_async_horizon_sweep"), B.cfg("exp006_action_budget_matched"), B.cfg("exp005_delayed_sync_measured"),
             B.cfg("exp002_baseline_horizon_sweep")]  # fmt: skip
    eps, tks, srcs = zip(*(load_sweep(c) for c in parts), strict=True)
    ep, tk = pd.concat(eps, ignore_index=True), pd.concat(tks, ignore_index=True)
    sources = {"used": [u for s in srcs for u in s["used"]], "duplicates": [d for s in srcs for d in s["duplicates"]],
               "runs": {k: v for s in srcs for k, v in s["runs"].items()}}  # fmt: skip
    gate_cfg = {**parts[0], "sweep": {**parts[0]["sweep"], "arms": [{"name": a, "method": a} for a in METHODS]}}
    integrity = check_integrity(gate_cfg, ep[ep["method"].isin(METHODS)], sources, list_suite_tasks(B.SUITES))
    ep = ep[ep["method"].isin(METHODS)].copy()
    ep["protocol"] = ep["method"].map(PROTO_OF)
    ep["limit"] = ep["suite"].map(B.LIMIT)
    ep["holds"] = pd.to_numeric(ep.get("hold_steps"), errors="coerce").fillna(0.0)
    ep["actions"] = ep["n_steps"] - ep["holds"]
    ep["success"] = ep["success"].astype(bool)
    ep["success_within_limit"] = ep["success"] & (ep["n_steps"] <= ep["limit"])  # = the run itself for sync / TC-DS
    return {"ep": ep, "tk": tk, "integrity": integrity}


def trajectory_metrics(ep: pd.DataFrame) -> pd.DataFrame:
    """Per scheduler episode: re-planning interval, observation-to-action age, late / missed / guided chunks."""
    rows = []
    for _, r in ep[ep["trajectory_path"].notna() & (ep["trajectory_path"] != "")].iterrows():
        with np.load(Path(r["run_dir"]) / r["trajectory_path"], allow_pickle=True) as z:
            src, req, rel = z["executed_source_chunk"], z["chunk_request_step"].astype(int), z["chunk_release_step"].astype(int)
            d, dest, guided = z["chunk_d_actual"].astype(int), z["chunk_d_est"], z["chunk_guided"].astype(bool)
            s = int(z["config"][1])
        n = int(r["n_steps"])
        reqs = req[req < n]
        act = np.flatnonzero(src >= 0)
        later = np.arange(1, len(req))
        rows.append({"method": r["method"], "episode_id": r["episode_id"], "suite": r["suite"],
                     "replan_interval": float(np.mean(np.diff(reqs))) if len(reqs) > 1 else np.nan,
                     "action_age": float(np.mean(act - req[src[act]])) if act.size else np.nan,
                     "later_chunks": int(len(later)), "late_chunks": int((d[later] > s).sum()),
                     "guided_chunks": int(guided[later].sum()), "deadline_misses": int((guided[later] & (d[later] > dest[later])).sum()),
                     "first_hold": int((src[: min(int(rel[0]), n)] < 0).sum()),
                     "underflow": float(pd.to_numeric(pd.Series([r.get("underflow_steps")]), errors="coerce").fillna(0).iloc[0])})  # fmt: skip
    return pd.DataFrame(rows)


def realtime_table(ep: pd.DataFrame, tr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in METHODS:
        e, t = ep[ep["method"] == m], tr[tr["method"] == m]
        num = lambda col: pd.to_numeric(e.get(col), errors="coerce") if col in e else pd.Series(dtype=float)  # noqa: E731
        s = int(m.split("_s")[1].split("_")[0])
        sync = PROTO_OF[m] == "sync"
        rows.append({
            "method": m, "label": LABEL[m], "protocol": PROTO_OF[m], "horizon": s,
            "sr_within_limit": float(e["success_within_limit"].mean()),
            "replan_interval_steps": float(s) if sync else float(t["replan_interval"].mean()),
            "action_age_steps": float((s - 1) / 2) if sync else float(t["action_age"].mean()),
            "late_chunk_rate": float(t["late_chunks"].sum() / max(t["later_chunks"].sum(), 1)) if PROTO_OF[m] in ("naive", "rtc") else np.nan,
            "deadline_miss_rate": float(t["deadline_misses"].sum() / t["guided_chunks"].sum()) if (not sync and t["guided_chunks"].sum()) else np.nan,
            "underflow_steps_per_episode": 0.0 if sync else float(t["underflow"].mean()),
            "underflow_episode_share": 0.0 if sync else float((t["underflow"] > 0).mean()),
            "first_hold_steps_per_episode": 0.0 if sync else float(t["first_hold"].mean()),
            "boundary_jump": float(num("boundary_jump_mean").mean()) if not sync else np.nan,
            "boundary_jump_arm": float(num("boundary_jump_arm_mean").mean()) if not sync else np.nan,
            "within_chunk_jump": float(num("within_chunk_jump_mean").mean()) if not sync else np.nan,
            "frozen_prefix_error": float(num("frozen_prefix_error_mean").mean()) if not sync else np.nan,
            "overlap_error": float(num("overlap_error_mean").mean()) if not sync else np.nan,
        })  # fmt: skip
    return pd.DataFrame(rows)


def realtime_md(df: pd.DataFrame) -> str:
    f = metrics._fmt
    return _md_table(["Condition", "SR within L %", "Re-plan interval (steps)", "Obs→action age (steps)", "Late chunks (d > s) %",
                      "Deadline miss %", "Underflow steps / ep (episodes %)", "First-chunk hold / ep", "Boundary jump 7-D / arm",
                      "Within-chunk step", "Frozen-prefix err.", "Overlap err."],
                     [[r["label"], f"{100 * r['sr_within_limit']:.1f}", f(r["replan_interval_steps"], ".1f"), f(r["action_age_steps"], ".1f"),
                       f(100 * r["late_chunk_rate"], ".1f"), f(100 * r["deadline_miss_rate"], ".1f"),
                       f"{r['underflow_steps_per_episode']:.1f} ({100 * r['underflow_episode_share']:.0f})", f"{r['first_hold_steps_per_episode']:.1f}",
                       f"{f(r['boundary_jump'], '.3f')} / {f(r['boundary_jump_arm'], '.3f')}", f(r["within_chunk_jump"], ".3f"),
                       f(r["frozen_prefix_error"], ".3f"), f(r["overlap_error"], ".3f")] for _, r in df.iterrows()],
                     ["l"] + ["r"] * 11)  # fmt: skip


def pairs() -> list[tuple[str, str]]:
    out = [(B.SYNC[50], NAIVE[50]), (B.AB[50], NAIVE[50])]
    for s in (25, 10):
        out += [(B.SYNC[s], NAIVE[s]), (B.SYNC[s], RTC[s]), (B.AB[s], NAIVE[s]), (B.AB[s], RTC[s]), (NAIVE[s], RTC[s])]
    return out + [(NAIVE[50], NAIVE[25]), (NAIVE[25], NAIVE[10]), (NAIVE[50], NAIVE[10]), (RTC[25], RTC[10])]


# ---------------------------------------------------------------------------------------------- figures
def _xs(arms: dict) -> np.ndarray:
    return np.array([HORIZONS.index(s) for s in arms])


def figures(prefix: Path, m: pd.DataFrame, rt: pd.DataFrame, curve: pd.DataFrame) -> list[str]:
    plt = style()
    idx, rti = m.set_index("method"), rt.set_index("method")
    out = []

    def lines(ax, frame, col, scale=1.0, fmt="{:.1f}", ci=None, which=PROTOCOLS):
        for p, name, arms in which:
            xs = _xs(arms)
            y = np.array([frame.loc[arms[s], col] for s in arms]) * scale
            ax.plot(xs, y, color=COLOR[p], linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5,
                    label=name, zorder=3)  # fmt: skip
            if ci:
                errbar(ax, xs, y, np.array([frame.loc[arms[s], ci[0]] for s in arms]) * scale,
                       np.array([frame.loc[arms[s], ci[1]] for s in arms]) * scale)  # fmt: skip
        ax.set_xticks(range(len(HORIZONS)), [f"s = {s}" for s in HORIZONS])
        ax.set_xlim(-0.3, len(HORIZONS) - 0.7)

    def table_below(ax, frame, col, fmt):  # exact values under the axis instead of crowded point labels
        cell = [[fmt.format(frame.loc[arms[s], col]) if s in arms else "–" for s in HORIZONS] for _, _, arms in PROTOCOLS]
        tab = ax.table(cellText=cell, rowLabels=[SHORT[p] for p, _, _ in PROTOCOLS], colLabels=[f"s = {s}" for s in HORIZONS],
                       cellLoc="center", rowLoc="right", bbox=[0.0, -0.62, 1.0, 0.42])  # fmt: skip
        tab.auto_set_font_size(False)
        tab.set_fontsize(7)
        for (r, _), c in tab.get_celld().items():
            c.set_edgecolor(GRID)
            if r > 0:
                c.get_text().set_color(COLOR[PROTOCOLS[r - 1][0]])

    # fig1 SR vs horizon
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    lines(ax, idx, "success_rate", 100, ci=("sr_ci_low", "sr_ci_high"))
    ax.set_ylim(0, 100)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Success rate vs execution horizon (40 tasks, 400 paired episodes, 95% Wilson CI)", fontsize=9)
    ax.legend(loc="lower right", fontsize=7)
    table_below(ax, idx, "success_rate", "{:.1%}")
    save(fig, prefix, "fig1_success_vs_horizon", m[["method", "label", "success_rate", "sr_ci_low", "sr_ci_high"]])
    plt.close(fig)
    out.append("fig1_success_vs_horizon")
    # fig2 SR(T)
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.2), sharey=True)
    for ax, s in zip(axes, HORIZONS, strict=True):
        for p, name, arms in PROTOCOLS:
            if s in arms:
                c = curve[curve["method"] == arms[s]]
                ax.plot(c["t_s"], 100 * c["success_rate"], color=COLOR[p], linewidth=1.7, label=name)
        ax.set_title(f"S{s}", fontsize=9)
        ax.set_xlabel("Available time T (s, 20 Hz env steps)", fontsize=8)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Episodes successful within T (%)")
    handles, labels = axes[1].get_legend_handles_labels()  # S25 has every protocol (RTC is not run at S50)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=5, fontsize=7)
    fig.suptitle("Success rate vs available time SR(T) (recorded success times; EXP005 stops at the suite limits)", fontsize=9, y=1.03)
    save(fig, prefix, "fig2_success_vs_time_budget", curve)
    plt.close(fig)
    out.append("fig2_success_vs_time_budget")
    # fig3 completion time
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    lines(ax, idx, "completion_time_s_mean")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Completion time of successes (s)")
    ax.set_title("Completion time (env steps / 20 Hz, holds included; each condition's successes)", fontsize=9)
    ax.legend(loc="upper left", fontsize=7)
    table_below(ax, idx, "completion_time_s_mean", "{:.2f}")
    save(fig, prefix, "fig3_completion_time_vs_horizon", m[["method", "label", "completion_time_s_mean", "completion_time_s_median"]])
    plt.close(fig)
    out.append("fig3_completion_time_vs_horizon")
    # fig4 action / hold decomposition
    fig, ax = plt.subplots(figsize=(9.0, 3.6))
    pos, labels, x = [], [], 0.0
    groups = []
    for p, name, arms in PROTOCOLS:
        start = x
        for s in arms:
            pos.append(x)
            labels.append(f"S{s}")
            x += 1
        groups.append(((start + x - 1) / 2, SHORT[p]))
        x += 0.6
    act = np.array([idx.loc[k, "execution_time_s_mean"] for k in METHODS])
    hold = np.array([idx.loc[k, "hold_duration_s_mean"] for k in METHODS])
    ax.bar(pos, act, width=0.72, color=B.COLOR["motion"], edgecolor="white", linewidth=1.5, label="action steps", zorder=2)
    ax.bar(pos, hold, width=0.72, bottom=act, color=B.COLOR["hold"], edgecolor="white", linewidth=1.5, label="hold (first chunk, underflow, DS wait)", zorder=2)
    for xx, a_, h in zip(pos, act, hold, strict=True):
        ax.annotate(f"{a_ + h:.1f}", (xx, a_ + h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(pos, labels, fontsize=7)
    for gx, gname in groups:
        ax.annotate(gname, (gx, 0), xytext=(0, -26), textcoords="offset points", ha="center", fontsize=8, color=INK_2, annotation_clip=False)
    ax.set_ylabel("Seconds per successful episode")
    ax.set_title("Action / hold time of successful episodes (mean over each condition's successes)", fontsize=9)
    ax.legend(loc="upper left", fontsize=7)
    save(fig, prefix, "fig4_action_hold_decomposition", pd.DataFrame({"method": METHODS, "action_s": act, "hold_s": hold}))
    plt.close(fig)
    out.append("fig4_action_hold_decomposition")
    # fig5 chunk boundary jump (arm dimensions) vs within-chunk step
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    sched = [(p, name, arms) for p, name, arms in PROTOCOLS if p in ("ab", "naive", "rtc")]
    w = 0.26
    data = []
    for i, (p, name, arms) in enumerate(sched):
        for s in arms:
            x = HORIZONS.index(s) + (i - 1) * w
            v = rti.loc[arms[s], "boundary_jump_arm"]
            ax.bar(x, v, width=w * 0.92, color=COLOR[p], label=name if s == next(iter(arms)) else None, zorder=2)
            ax.annotate(f"{v:.2f}", (x, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=6.5, color=INK)
            data.append({"method": arms[s], "boundary_jump_arm": v, "within_chunk_jump": rti.loc[arms[s], "within_chunk_jump"]})
    within = np.nanmean([d["within_chunk_jump"] for d in data])
    ax.axhline(within, color=INK_2, linewidth=1, linestyle=(0, (3, 3)))
    ax.annotate(f"mean within-chunk step {within:.2f}", (-0.48, within), xytext=(0, 3), textcoords="offset points", ha="left", fontsize=7, color=INK_2)
    ax.set_xticks(range(len(HORIZONS)), [f"s = {s}" for s in HORIZONS])
    ax.set_ylabel("Jump at chunk switch (normalised)")
    ax.set_title("Action jump at chunk switches (6 arm dims; mean per episode)", fontsize=9)
    ax.legend(loc="upper right", fontsize=7)
    save(fig, prefix, "fig5_boundary_jump", pd.DataFrame(data))
    plt.close(fig)
    out.append("fig5_boundary_jump")
    # fig6 inference latency (mean, p95)
    fig, ax = plt.subplots(figsize=(8.2, 3.3))
    pos = np.arange(len(METHODS))
    mean = np.array([idx.loc[k, "latency_mean_ms"] for k in METHODS])
    p95 = np.array([idx.loc[k, "latency_p95_ms"] for k in METHODS])
    ax.bar(pos, mean, width=0.7, color=[COLOR[PROTO_OF[k]] for k in METHODS], zorder=2)
    ax.scatter(pos, p95, marker="_", s=180, color=INK, zorder=3, label="p95")
    for xx, v in zip(pos, mean, strict=True):
        ax.annotate(f"{v:.0f}", (xx, v / 2), ha="center", fontsize=6.5, color="white")
    ax.set_xticks(pos, [LABEL[k] for k in METHODS], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Chunk inference latency (ms)")
    ax.set_title("Measured chunk latency per condition (bar: mean, tick: p95; V100, one job per GPU)", fontsize=9)
    ax.legend(loc="lower right", fontsize=7)
    save(fig, prefix, "fig6_inference_latency", m[["method", "label", "latency_mean_ms", "latency_median_ms", "latency_p95_ms"]])
    plt.close(fig)
    out.append("fig6_inference_latency")
    # fig7 deadline miss, late chunks, underflow
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0))
    asy = [(p, arms) for p, _, arms in PROTOCOLS if p in ("naive", "rtc")]
    data = []
    for ax, (col, title, scale) in zip(axes, (("late_chunk_rate", "Late chunks: d > s (%)", 100), ("deadline_miss_rate", "Deadline misses: d > d_est (%), RTC", 100),
                                             ("underflow_steps_per_episode", "Buffer-underflow hold steps / episode", 1)), strict=True):  # fmt: skip
        for i, (p, arms) in enumerate(asy):
            if col == "deadline_miss_rate" and p != "rtc":
                continue  # naive async does not use a delay estimate
            for s in arms:
                x = HORIZONS.index(s) + (i - 0.5) * 0.36
                v = rti.loc[arms[s], col] * scale
                v = 0.0 if np.isnan(v) else v
                ax.bar(x, v, width=0.33, color=COLOR[p], label=SHORT[p] if (s == next(iter(arms)) and ax is axes[0]) else None, zorder=2)
                ax.annotate(f"{v:.1f}", (x, v), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6.5, color=INK)
                data.append({"method": arms[s], "metric": col, "value": v})
        ax.set_xticks(range(len(HORIZONS)), [f"s = {s}" for s in HORIZONS], fontsize=8)
        ax.set_ylim(bottom=0, top=max(1.0, ax.get_ylim()[1] * 1.12))
        ax.set_title(title, fontsize=8.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=2, fontsize=7)
    fig.suptitle("Timing failures of asynchronous execution (EXP007, measured latency)", fontsize=9, y=1.03)
    save(fig, prefix, "fig7_deadline_underflow", pd.DataFrame(data))
    plt.close(fig)
    out.append("fig7_deadline_underflow")
    # fig8 SR vs completion time
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    pts = []
    for p, name, arms in PROTOCOLS:
        x = [idx.loc[arms[s], "completion_time_s_mean"] for s in arms]
        y = [100 * idx.loc[arms[s], "success_rate"] for s in arms]
        ax.plot(x, y, color=COLOR[p], linewidth=1.4, linestyle=(0, (2, 2)), zorder=2)
        ax.scatter(x, y, s=55, color=COLOR[p], edgecolors="white", linewidths=1.5, zorder=3, label=name)
        for s, xi, yi in zip(arms, x, y, strict=True):  # the async and sync points crowd near 7.5 s: spread their labels
            off, ha = {("sync", 50): ((-6, 2), "right"), ("naive", 25): ((-6, -10), "right"), ("rtc", 25): ((6, 3), "left"),
                       ("rtc", 10): ((6, -10), "left"), ("naive", 10): ((6, 3), "left")}.get((p, s), ((5, 3), "left"))  # fmt: skip
            ax.annotate(f"S{s}", (xi, yi), xytext=off, textcoords="offset points", fontsize=7, color=COLOR[p], ha=ha)
            pts.append({"method": arms[s], "completion_s": xi, "sr": yi / 100})
    ax.set_xlabel("Mean completion time of successful episodes (s)")
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Success rate vs completion time", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=7)
    ax.margins(x=0.12, y=0.12)
    save(fig, prefix, "fig8_success_time_tradeoff", pd.DataFrame(pts))
    plt.close(fig)
    out.append("fig8_success_time_tradeoff")
    return out


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--allow-incomplete", action="store_true")
    cli.add_argument("--reports-dir", type=Path, default=B.REPO_ROOT / "reports")
    args = cli.parse_args(argv)
    tables, figs = args.reports_dir / "tables", args.reports_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    tp, fp = tables / "EXP007", figs / "EXP007"
    X = load_all()
    Path(f"{tp}_integrity.json").write_text(json.dumps(X["integrity"], indent=2, default=str))
    print(f"[analysis] EXP007 + EXP006 + EXP005 + EXP002 pairing: integrity passed={X['integrity']['passed']}")
    if not X["integrity"]["passed"] and not args.allow_incomplete:
        raise SystemExit("integrity failed (see EXP007_integrity.json)")
    ep, tk = X["ep"], X["tk"]
    chunks = chunk_table(ep[ep["protocol"] != "sync"])
    m = B.master(ep, tk, chunks, METHODS, LABEL, PROTO_OF)
    m.to_csv(f"{tp}_master_metrics.csv", index=False)
    tr = trajectory_metrics(ep[ep["protocol"] != "sync"])
    rt = realtime_table(ep, tr)
    rt.to_csv(f"{tp}_realtime.csv", index=False)
    s_df, s_md = B.suite_table(ep, METHODS, LABEL)
    s_df.to_csv(f"{tp}_suite_success.csv", index=False)
    pr = pairs()
    paired = paired_table(ep, pr)
    paired.to_csv(f"{tp}_paired.csv", index=False)
    lab = lambda k: LABEL.get(k, k)  # noqa: E731
    within = paired_table(ep.assign(success=ep["success_within_limit"]), [(B.TC[s], NAIVE[s]) for s in HORIZONS] + [(B.TC[s], RTC[s]) for s in (25, 10)])
    within.to_csv(f"{tp}_paired_time_constrained.csv", index=False)
    dec = pd.DataFrame([paired_decomposition(ep, a, b) for a, b in pr if PROTO_OF[a] != "sync"])
    dec.to_csv(f"{tp}_paired_decomposition.csv", index=False)
    metrics.paired_success_steps(ep, METHODS).to_csv(f"{tp}_paired_success_steps.csv", index=False)
    t_max = float(ep.loc[ep["success"], "n_steps"].max() / CONTROL_HZ)
    curve = B.time_budget_curve(ep, t_max, methods=METHODS, label=LABEL, proto=PROTO_OF)
    by_suite = pd.concat([paired_table(ep[ep["suite"] == sc], [(B.AB[s], NAIVE[s]) for s in HORIZONS] + [(B.AB[s], RTC[s]) for s in (25, 10)]
                                       + [(NAIVE[s], RTC[s]) for s in (25, 10)]).assign(suite=sc) for sc in B.SUITES])  # fmt: skip
    by_suite.to_csv(f"{tp}_paired_by_suite.csv", index=False)
    dec_md = _md_table(["Comparison", "Common successes", "Env steps (from → to)", "Δ env steps", "of which Δ hold", "Δ action steps mean / median",
                        "Completion s (from → to)"],
                       [[f"{lab(r['from'])} → {lab(r['to'])}", str(r["common_success"]), f"{r['steps_from']:.1f} → {r['steps_to']:.1f}",
                         f"{r['delta_steps_mean']:+.1f}", f"{r['delta_hold_steps_mean']:+.1f}",
                         f"{r['delta_exec_steps_mean']:+.1f} / {r['delta_exec_steps_median']:+.0f}",
                         f"{r['completion_from_s']:.2f} → {r['completion_to_s']:.2f}"] for _, r in dec.iterrows()], ["l"] + ["r"] * 6)  # fmt: skip
    md = ("## Fourteen conditions (40 tasks, 400 paired episodes each)\n\n" + B.master_md(m)
          + "\nCompletion = success env steps / 20 Hz (holds included, nothing added); execution = non-hold action steps / 20. "
          "Holds: delayed sync waits for every chunk; naive async / RTC hold only while the first chunk is computed and on buffer "
          "underflow. Sync delays are those a held robot would have seen (not simulated).\n"
          "\n## Real-time execution (chunk-scheduler episodes)\n\n" + realtime_md(rt)
          + "\nSR within L: the action-budget rollout cut at the suite limit L env steps (= the time-constrained outcome); for "
          "Sync and TC-DS it is the run itself. Re-plan interval / age for Sync are implied (s, (s − 1) / 2). Jumps in "
          "normalised action units (7-D, and the 6 arm dimensions).\n"
          "\n## Success by suite\n\n" + s_md
          + "\n## Paired outcomes (Holm over the sixteen comparisons)\n\n" + paired_md(paired, label_fn=lab)
          + "\n## Time-constrained view: TC-DS (EXP005 run) vs the asynchronous rollouts cut at L (Holm within table)\n\n" + paired_md(within, label_fn=lab)
          + "\n## By suite: AB-DS vs Naive / RTC-Id, Naive vs RTC-Id (Holm within suite)\n\n"
          + "\n".join(f"### {B.SL[sc]}\n\n" + paired_md(by_suite[by_suite["suite"] == sc], label_fn=lab) for sc in B.SUITES)
          + "\n## Paired success-step decomposition (episodes successful under both)\n\n" + dec_md)  # fmt: skip
    Path(f"{tp}_results.md").write_text(md)
    written = figures(fp, m, rt, curve)
    Path(f"{tp}_analysis.json").write_text(json.dumps({"master": m.to_dict("records"), "realtime": rt.to_dict("records"),
                                                       "paired": paired.to_dict("records"), "within_limit": within.to_dict("records"),
                                                       "decomposition": dec.to_dict("records")}, indent=2, default=float))  # fmt: skip
    print(f"[analysis] tables -> {tp}_*; figures -> {written}")


if __name__ == "__main__":
    main()
