"""Analyse EXP005 (measured-latency delayed sync, s = 50 / 25 / 10) against EXP002's ideal sync on the same episodes.

Six conditions on all 40 LIBERO tasks (400 paired episodes each): Sync-S50 / S25 / S10 (EXP002: the simulator paused
during inference) and DelayedSync-S50 / S25 / S10 (EXP005: the robot holds with a zero end-effector delta for
d = ceil(measured latency x 20 Hz) real env steps per chunk, the first chunk included). The task-0 subset (4 tasks,
40 episodes) is reported separately, as in the original 4-task plan. References only: EXP003 delayed sync s = 25 with
a fixed d = 10 (40 tasks) and measured-delay RTC (LeRobot identity variant) s = 25 (task 0 only).

Completion time = success step / 20 Hz; for EXP005 the holds are env steps, so no latency is added. EXP002's own
"synchronous completion" estimate (success step / 20 Hz + the episode's inference time) is compared with it.

Also: the step-budget split of the Sync successes lost under delayed sync (LIBERO's step limit counts holds).

Outputs: reports/tables/EXP005_*.{md,csv,json}, reports/figures/EXP005_fig1-6 (+ _data.csv)
Usage:  python -m qguided_rtc.analysis.delayed_sync_evaluation [--allow-incomplete]
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import qguided_rtc
from qguided_rtc.analysis import metrics
from qguided_rtc.analysis.horizon_sweep import _md_table, check_integrity, load_sweep, wilson
from qguided_rtc.analysis.plotting import GRID, INK, INK_2, errbar, save, style
from qguided_rtc.analysis.rtc_evaluation import paired_md, paired_table, sr_cell
from qguided_rtc.evaluation.sweep import list_suite_tasks
from qguided_rtc.utils.config import load_experiment_config

REPO_ROOT = Path(qguided_rtc.__file__).resolve().parents[2]
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
SL = metrics.SUITE_LABELS
HORIZONS = (50, 25, 10)
SYNC = {s: f"base_s{s}" for s in HORIZONS}  # EXP002 arms
DS = {s: f"ds_s{s}_measured" for s in HORIZONS}  # EXP005 arms
REFS = {"delayedsync_s25_d10": ("exp003_c_main", "DelayedSync-S25 fixed d=10 (EXP003)"),
        "rtcid_s25_measured": ("exp003_e_measured", "RTC-Identity-S25 measured (EXP003)")}
LABEL = {**{SYNC[s]: f"Sync-S{s}" for s in HORIZONS}, **{DS[s]: f"DelayedSync-S{s}" for s in HORIZONS},
         **{k: v[1] for k, v in REFS.items()}}  # fmt: skip
COLOR = {"sync": "#257de0", "ds": "#f47230", "hold": "#f2a600", "motion": "#257de0"}
CONTROL_HZ = 20.0


def cfg(stem: str) -> dict:
    return load_experiment_config(REPO_ROOT / "configs/experiment" / f"{stem}.yaml")


def task0(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["task_id"] == 0].copy()


def load_all() -> dict[str, Any]:
    main = cfg("exp005_delayed_sync_measured")
    ep5, tk5, src5 = load_sweep(main)
    c2 = cfg("exp002_baseline_horizon_sweep")
    ep2, tk2, src2 = load_sweep(c2)
    ids = main["eval"].get("task_ids")
    keep = (lambda df: df) if ids is None else (lambda df: df[df["task_id"].isin(ids)].copy())  # noqa: E731
    ep2, tk2 = keep(ep2), keep(tk2)
    refs_ep, refs_tk = [], []
    for arm, (stem, _) in REFS.items():
        c = cfg(stem)
        c["sweep"] = {**c["sweep"], "arms": [a for a in c["sweep"]["arms"] if a["name"] == arm]}
        e, t, _ = load_sweep(c)
        refs_ep.append(keep(e))
        refs_tk.append(keep(t))
    tasks = [t for t in list_suite_tasks(SUITES) if ids is None or t["task_id"] in ids]
    used = {u["run_dir"] for u in src2["used"] if ids is None or u["task_id"] in ids}
    sources = {"used": src5["used"] + [u for u in src2["used"] if ids is None or u["task_id"] in ids], "duplicates": src5["duplicates"],
               "runs": {**src5["runs"], **{r: src2["runs"][r] for r in used}}}  # fmt: skip
    gate_cfg = {**main, "sweep": {**main["sweep"], "arms": [{"name": a, "method": a} for a in [*SYNC.values(), *DS.values()]]}}
    gate = pd.concat([ep5, ep2], ignore_index=True)
    integrity = check_integrity(gate_cfg, gate, sources, tasks)
    ep = pd.concat([ep5, ep2, *refs_ep], ignore_index=True)
    tk = pd.concat([tk5, tk2, *refs_tk], ignore_index=True)
    return {"ep": ep, "tk": tk, "integrity": integrity}


def chunk_table(ep: pd.DataFrame) -> pd.DataFrame:
    """One row per chunk of every scheduler episode (EXP005 / EXP003): request step, latency, delay, hold steps."""
    rows = []
    for _, r in ep[ep["trajectory_path"].notna() & (ep["trajectory_path"] != "")].iterrows():
        with np.load(Path(r["run_dir"]) / r["trajectory_path"], allow_pickle=True) as z:
            req, lat, dly = z["chunk_request_step"].astype(int), z["chunk_latency_ms"], z["chunk_d_actual"].astype(int)
        for i, (q, l, d) in enumerate(zip(req, lat, dly, strict=True)):
            rows.append({"method": r["method"], "episode_id": r["episode_id"], "suite": r["suite"], "chunk": i, "request_step": q,
                         "latency_ms": float(l), "delay_steps": int(d), "first": i == 0})  # fmt: skip
    return pd.DataFrame(rows)


def master(ep: pd.DataFrame, tk: pd.DataFrame, chunks: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    s = metrics.summarize(ep[ep["method"].isin(methods)], tk[tk["method"].isin(methods)], "overall", control_hz=CONTROL_HZ, num_steps=10)
    s = metrics._order(s, methods).set_index("method")
    rows = []
    for m in methods:
        e, r = ep[ep["method"] == m], s.loc[m]
        holds = pd.to_numeric(e.get("hold_steps"), errors="coerce").fillna(0.0) if "hold_steps" in e else pd.Series(0.0, index=e.index)
        exec_steps = e["n_steps"] - holds
        c = chunks[chunks["method"] == m] if len(chunks) else chunks
        lat_all = np.concatenate([np.asarray(x, float) for x in tk[tk["method"] == m]["chunk_ms_steady"]]) if (tk["method"] == m).any() else np.array([])
        implied = np.ceil(lat_all * CONTROL_HZ / 1e3 - 1e-9) if lat_all.size else np.array([])
        succ = e[e["success"].astype(bool)]
        rows.append({
            "method": m, "label": LABEL[m], "episodes": len(e), "successes": int(r["successes"]), "success_rate": r["success_rate"],
            "sr_ci_low": r["success_rate_ci95_low"], "sr_ci_high": r["success_rate_ci95_high"], "timeout_rate": r["timeout_rate"],
            "success_step_mean": r["success_step_mean"], "success_step_median": r["success_step_median"],
            "completion_time_s_mean": r["sim_success_time_s_mean"], "completion_time_s_median": r["sim_success_time_s_median"],
            "sync_estimate_completion_s_mean": r["sim_success_time_sync_s_mean"] if m in SYNC.values() else np.nan,
            "latency_mean_ms": r["latency_mean_ms"], "latency_median_ms": r["latency_median_ms"], "latency_p95_ms": r["latency_p95_ms"],
            "policy_calls_per_episode": r["policy_calls_per_episode"], "inference_time_per_episode_s": r["inference_time_per_episode_s"],
            "inference_cost_per_success_s": r["inference_cost_per_success_s"], "action_utilization": r["action_utilization"],
            "hold_steps_per_episode": float(holds.mean()), "hold_s_per_episode": float(holds.mean() / CONTROL_HZ),
            "hold_time_ratio": float(holds.sum() / e["n_steps"].sum()), "execution_steps_per_episode": float(exec_steps.mean()),
            "hold_s_per_success": float(holds[e["success"].astype(bool)].mean() / CONTROL_HZ) if len(succ) else np.nan,
            "motion_s_per_success": float(exec_steps[e["success"].astype(bool)].mean() / CONTROL_HZ) if len(succ) else np.nan,
            "replans_per_sim_second": float(e["n_policy_calls"].sum() / (e["n_steps"].sum() / CONTROL_HZ)),
            "delay_steps_mean": float(c["delay_steps"].mean()) if len(c) else (float(implied.mean()) if implied.size else np.nan),
            "delay_steps_p95": float(np.percentile(c["delay_steps"], 95)) if len(c) else (float(np.percentile(implied, 95)) if implied.size else np.nan),
            "delay_source": "measured, held" if m in DS.values() or m == "rtcid_s25_measured" else ("fixed 10, held" if m == "delayedsync_s25_d10" else "implied (not simulated)"),
        })  # fmt: skip
    return pd.DataFrame(rows)


def master_md(df: pd.DataFrame) -> str:
    f = metrics._fmt
    hdr = ["Condition", "SR % (95% CI)", "Timeout %", "Success step mean / med", "Completion s (mean)", "Sync estimate s",
           "Latency mean / med / p95 ms", "Calls / ep", "Inference / ep s", "Inference / success s", "Action util. %",
           "Hold steps / ep", "Hold s / ep", "Hold ratio %", "Exec steps / ep", "Replans / s", "Delay steps mean / p95", "Delay"]  # fmt: skip
    body = [[r["label"], f"{100 * r['success_rate']:.1f} [{100 * r['sr_ci_low']:.0f}, {100 * r['sr_ci_high']:.0f}]", f"{100 * r['timeout_rate']:.1f}",
             f"{f(r['success_step_mean'], '.1f')} / {f(r['success_step_median'], '.0f')}", f(r["completion_time_s_mean"], ".2f"),
             f(r["sync_estimate_completion_s_mean"], ".2f"),
             f"{f(r['latency_mean_ms'], '.0f')} / {f(r['latency_median_ms'], '.0f')} / {f(r['latency_p95_ms'], '.0f')}",
             f"{r['policy_calls_per_episode']:.1f}", f"{r['inference_time_per_episode_s']:.2f}", f(r["inference_cost_per_success_s"], ".2f"),
             f"{100 * r['action_utilization']:.1f}", f"{r['hold_steps_per_episode']:.1f}", f"{r['hold_s_per_episode']:.2f}",
             f"{100 * r['hold_time_ratio']:.1f}", f"{r['execution_steps_per_episode']:.1f}", f"{r['replans_per_sim_second']:.2f}",
             f"{f(r['delay_steps_mean'], '.1f')} / {f(r['delay_steps_p95'], '.0f')}", r["delay_source"]] for _, r in df.iterrows()]  # fmt: skip
    return _md_table(hdr, body, ["l"] + ["r"] * 16 + ["l"])


def suite_md(ep: pd.DataFrame, methods: list[str]) -> tuple[pd.DataFrame, str]:
    rows, body = [], []
    for m in methods:
        e = ep[ep["method"] == m]
        cells = []
        for s in SUITES:
            g = e[e["suite"] == s]
            k, n = int(g["success"].sum()), len(g)
            rows.append({"method": m, "suite": s, "successes": k, "episodes": n})
            cells.append(f"{k}/{n}")
        body.append([LABEL[m], *cells, sr_cell(int(e["success"].sum()), len(e))])
    return pd.DataFrame(rows), _md_table(["Condition", *[SL[s] for s in SUITES], "All (95% CI)"], body, ["l"] + ["r"] * 5)


def paired_decomposition(ep: pd.DataFrame, a: str, b: str) -> dict[str, Any]:
    """Episodes successful under both: Δ success step = Δ hold steps + Δ execution (non-hold) steps."""
    A, B = (ep[ep["method"] == m].set_index("episode_id") for m in (a, b))
    common = A.index[A["success"].astype(bool)].intersection(B.index[B["success"].astype(bool)])
    hold = lambda X: pd.to_numeric(X.get("hold_steps"), errors="coerce").fillna(0.0) if "hold_steps" in X else pd.Series(0.0, index=X.index)  # noqa: E731
    ha, hb = hold(A).reindex(common), hold(B).reindex(common)
    na, nb = A.loc[common, "n_steps"].astype(float), B.loc[common, "n_steps"].astype(float)
    d_total, d_hold = nb - na, hb - ha
    d_exec = d_total - d_hold
    est = (A.loc[common, "n_steps"] / CONTROL_HZ + A.loc[common, "inference_time_s"]) if a in SYNC.values() else None
    out = {"from": a, "to": b, "common_success": int(len(common)), "steps_from": float(na.mean()), "steps_to": float(nb.mean()),
           "delta_steps_mean": float(d_total.mean()), "delta_hold_steps_mean": float(d_hold.mean()), "delta_exec_steps_mean": float(d_exec.mean()),
           "delta_exec_steps_median": float(d_exec.median()), "exec_steps_equal_frac": float((d_exec == 0).mean()) if len(common) else np.nan,
           "completion_from_s": float(na.mean() / CONTROL_HZ), "completion_to_s": float(nb.mean() / CONTROL_HZ)}  # fmt: skip
    if est is not None:
        meas = nb / CONTROL_HZ
        out.update(sync_estimate_s=float(est.mean()), measured_s=float(meas.mean()), estimate_error_s_mean=float((meas - est).mean()),
                   estimate_error_s_median=float((meas - est).median()), estimate_abs_error_s_mean=float((meas - est).abs().mean()))
    return out


def budget_table(ep: pd.DataFrame) -> pd.DataFrame:
    """Sync -> delayed sync, per horizon and suite: how many lost episodes (Sync succeeds, delayed sync times out) had
    executed fewer motion (non-hold) steps at the timeout than the paired Sync rollout needed to succeed.

    LIBERO's step limit counts every env step, holds included. "Budget-consistent" losses ran out of steps before
    reaching Sync's amount of motion; the rest had that much motion and still failed. This is a classification of
    the recorded episodes, not a counterfactual run with a larger budget.
    """
    rows = []
    for s in HORIZONS:
        A, B = (ep[ep["method"] == m].set_index("episode_id") for m in (SYNC[s], DS[s]))
        j = A[["suite", "success", "n_steps", "max_steps"]].join(B[["success", "n_steps", "hold_steps"]], rsuffix="_ds", how="inner")
        j["motion_ds"] = j["n_steps_ds"] - pd.to_numeric(j["hold_steps"], errors="coerce").fillna(0.0)
        for suite in [*SUITES, "all"]:
            g = j if suite == "all" else j[j["suite"] == suite]
            ok_a, ok_b = g["success"].astype(bool), g["success_ds"].astype(bool)
            lost = g[ok_a & ~ok_b]
            budget = lost["motion_ds"] < lost["n_steps"]
            rows.append({"horizon": s, "suite": suite, "episodes": len(g), "step_limit": int(g["max_steps"].max()),
                         "sync_success_step_mean": float(g.loc[ok_a, "n_steps"].mean()),
                         "ds_hold_ratio": float(g["hold_steps"].sum() / g["n_steps_ds"].sum()),
                         "lost": len(lost), "gained": int((~ok_a & ok_b).sum()), "lost_budget_consistent": int(budget.sum()),
                         "lost_enough_motion": int((~budget).sum()),
                         "lost_motion_at_timeout_mean": float(lost["motion_ds"].mean()) if len(lost) else np.nan,
                         "lost_sync_success_step_mean": float(lost["n_steps"].mean()) if len(lost) else np.nan})  # fmt: skip
    return pd.DataFrame(rows)


def budget_md(df: pd.DataFrame) -> str:
    f = metrics._fmt
    return _md_table(["Horizon", "Suite", "Step limit", "Sync success step mean", "DS hold ratio %", "Lost / gained",
                      "Lost: budget-consistent / enough motion", "Lost: DS motion at timeout vs Sync success step"],
                     [[f"S{r['horizon']}", SL.get(r["suite"], "All"), str(r["step_limit"]) if r["suite"] != "all" else "per suite", f"{r['sync_success_step_mean']:.0f}",
                       f"{100 * r['ds_hold_ratio']:.0f}", f"{r['lost']} / {r['gained']}", f"{r['lost_budget_consistent']} / {r['lost_enough_motion']}",
                       f"{f(r['lost_motion_at_timeout_mean'], '.0f')} vs {f(r['lost_sync_success_step_mean'], '.0f')}"]
                      for _, r in df.iterrows()], ["l", "l"] + ["r"] * 6)  # fmt: skip


# ---------------------------------------------------------------------------------------------- figures
def fig_vs_horizon(prefix: Path, m: pd.DataFrame, n_tasks: int) -> list[str]:
    plt = style()
    written = []
    xs = np.arange(len(HORIZONS))
    idx = m.set_index("method")

    def line(ax, keys, col, lo=None, hi=None, label="", color="", scale=1.0, ls="-", below=False):
        y = np.array([idx.loc[k, col] for k in keys]) * scale
        ax.plot(xs, y, color=color, linewidth=2, linestyle=ls, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5, label=label, zorder=3)
        if lo:
            errbar(ax, xs, y, np.array([idx.loc[k, lo] for k in keys]) * scale, np.array([idx.loc[k, hi] for k in keys]) * scale)
        for x, v in zip(xs, y, strict=True):
            ax.annotate(f"{v:.1f}" if scale == 1 else f"{v:.0f}", (x, v), xytext=(6, -11 if below else 4), textcoords="offset points",
                        fontsize=7, color=INK)  # fmt: skip
        return y

    rows = []
    # fig1 SR vs horizon
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    line(ax, [SYNC[s] for s in HORIZONS], "success_rate", "sr_ci_low", "sr_ci_high", "Sync (EXP002, inference not simulated)", COLOR["sync"], 100)
    line(ax, [DS[s] for s in HORIZONS], "success_rate", "sr_ci_low", "sr_ci_high", "Delayed sync, measured latency (EXP005)", COLOR["ds"], 100, below=True)
    ax.set_xticks(xs, [f"s = {s}" for s in HORIZONS])
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title(f"Success rate vs execution horizon ({n_tasks} tasks, {10 * n_tasks} paired episodes, 95% Wilson CI)", fontsize=9)
    ax.legend(loc="lower left", fontsize=7)
    save(fig, prefix, "fig1_success_vs_horizon", m[["method", "label", "success_rate", "sr_ci_low", "sr_ci_high"]])
    plt.close(fig)
    written.append("fig1_success_vs_horizon")
    # fig2 completion time vs horizon
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    line(ax, [SYNC[s] for s in HORIZONS], "completion_time_s_mean", label="Sync: success step / 20 Hz", color=COLOR["sync"], below=True)
    line(ax, [SYNC[s] for s in HORIZONS], "sync_estimate_completion_s_mean", label="Sync estimate: + recorded inference time", color=COLOR["sync"], ls=(0, (4, 3)))
    line(ax, [DS[s] for s in HORIZONS], "completion_time_s_mean", label="Delayed sync measured (holds are env steps)", color=COLOR["ds"], below=True)
    ax.set_xticks(xs, [f"s = {s}" for s in HORIZONS])
    ax.set_ylabel("Completion time of successful episodes (s)")
    ax.set_ylim(bottom=0)
    ax.set_title("Task completion time vs execution horizon (each condition's own successes)", fontsize=9)
    ax.legend(loc="upper left", fontsize=7)
    save(fig, prefix, "fig2_completion_time_vs_horizon", m[["method", "label", "completion_time_s_mean", "sync_estimate_completion_s_mean"]])
    plt.close(fig)
    written.append("fig2_completion_time_vs_horizon")
    # fig3 hold time ratio vs horizon
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    y = line(ax, [DS[s] for s in HORIZONS], "hold_time_ratio", label="Delayed sync measured: hold steps / env steps", color=COLOR["ds"], scale=100)
    inf = np.array([idx.loc[SYNC[s], "inference_time_per_episode_s"] for s in HORIZONS])
    motion = np.array([idx.loc[SYNC[s], "execution_steps_per_episode"] for s in HORIZONS]) / CONTROL_HZ
    est = 100 * inf / (inf + motion)
    ax.plot(xs, est, color=COLOR["sync"], linewidth=2, linestyle=(0, (4, 3)), marker="o", markersize=6, label="Sync estimate: inference / (inference + steps / 20 Hz)")
    ax.set_xticks(xs, [f"s = {s}" for s in HORIZONS])
    ax.set_ylabel("Share of the episode spent waiting (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Hold time ratio vs execution horizon", fontsize=9)
    ax.legend(loc="upper left", fontsize=7)
    save(fig, prefix, "fig3_hold_ratio_vs_horizon", pd.DataFrame({"horizon": HORIZONS, "ds_hold_ratio": y / 100, "sync_estimate": est / 100}))
    plt.close(fig)
    written.append("fig3_hold_ratio_vs_horizon")
    # fig4 motion / hold stacked bars (successful episodes)
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    keys = [SYNC[s] for s in HORIZONS] + [DS[s] for s in HORIZONS]
    pos = np.array([0, 1, 2, 3.6, 4.6, 5.6])
    motion = np.array([idx.loc[k, "motion_s_per_success"] for k in keys])
    hold = np.array([idx.loc[k, "hold_s_per_success"] for k in keys])
    ax.bar(pos, motion, width=0.7, color=COLOR["motion"], edgecolor="white", linewidth=2, label="motion (chunk actions)", zorder=2)
    ax.bar(pos, hold, width=0.7, bottom=motion, color=COLOR["hold"], edgecolor="white", linewidth=2, label="hold (waiting for inference)", zorder=2)
    for x, mo, h in zip(pos, motion, hold, strict=True):
        ax.annotate(f"{mo + h:.1f} s", (x, mo + h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7, color=INK)
    ax.set_xticks(pos, [f"S{s}" for s in HORIZONS] * 2)
    ax.annotate("Sync (EXP002)", (1, 0), xytext=(0, -28), textcoords="offset points", ha="center", fontsize=8, color=INK_2, annotation_clip=False)
    ax.annotate("Delayed sync (EXP005)", (4.6, 0), xytext=(0, -28), textcoords="offset points", ha="center", fontsize=8, color=INK_2, annotation_clip=False)
    ax.set_ylabel("Seconds per successful episode (20 Hz)")
    ax.set_title("Where the time goes: motion vs hold (mean over each condition's successes)", fontsize=9)
    ax.legend(loc="upper left", fontsize=7)
    save(fig, prefix, "fig4_motion_hold_stacked", pd.DataFrame({"method": keys, "motion_s": motion, "hold_s": hold}))
    plt.close(fig)
    written.append("fig4_motion_hold_stacked")
    # fig5 SR vs completion time trade-off
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    pts = []
    for fam, keys, color in (("Sync", [SYNC[s] for s in HORIZONS], COLOR["sync"]), ("Delayed sync", [DS[s] for s in HORIZONS], COLOR["ds"])):
        x = [idx.loc[k, "completion_time_s_mean"] for k in keys]
        y = [100 * idx.loc[k, "success_rate"] for k in keys]
        ax.plot(x, y, color=color, linewidth=1.5, linestyle=(0, (2, 2)), zorder=2)
        ax.scatter(x, y, s=60, color=color, edgecolors="white", linewidths=1.5, zorder=3, label=fam)
        for k, xi, yi in zip(keys, x, y, strict=True):
            ax.annotate(LABEL[k].split("-")[-1], (xi, yi), xytext=(6, 4), textcoords="offset points", fontsize=8, color=INK)
            pts.append({"method": k, "completion_s": xi, "sr": yi / 100})
    ax.set_xlabel("Mean completion time of successful episodes (s)")
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Success-rate vs completion-time trade-off", fontsize=9)
    ax.legend(loc="upper right", fontsize=7)
    ax.margins(x=0.15, y=0.15)
    save(fig, prefix, "fig5_success_time_tradeoff", pd.DataFrame(pts))
    plt.close(fig)
    written.append("fig5_success_time_tradeoff")
    return written


def fig_timeline(prefix: Path, ep: pd.DataFrame) -> str | None:
    """Hold / execute timeline of one episode under S50 / S25 / S10 (rule: first episode, in evaluation order,
    that succeeded under all three delayed-sync horizons)."""
    plt = style()
    wide = ep[ep["method"].isin(DS.values())].pivot_table(index="episode_id", columns="method", values="success", aggfunc="first")
    ok = sorted(wide.index[wide.astype(bool).all(axis=1)], key=lambda e: (SUITES.index(e.split("/")[0]), int(e.split("/")[2])))
    if not ok:
        return None
    eid = ok[0]
    fig, ax = plt.subplots(figsize=(9.0, 2.4))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    rows = []
    for i, s in enumerate(HORIZONS):
        r = ep[(ep["method"] == DS[s]) & (ep["episode_id"] == eid)].iloc[0]
        with np.load(Path(r["run_dir"]) / r["trajectory_path"]) as z:
            src = z["executed_source_chunk"]
        hold = src < 0
        edges = np.flatnonzero(np.diff(np.r_[-1, hold.astype(int), -1]) != 0)
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            h = bool(hold[a])
            ax.barh(i, (b - a) / CONTROL_HZ, left=a / CONTROL_HZ, height=0.6, color=COLOR["hold"] if h else COLOR["motion"],
                    edgecolor="white", linewidth=0.5)  # fmt: skip
            rows.append({"horizon": s, "segment": "hold" if h else "execute", "start_s": a / CONTROL_HZ, "end_s": b / CONTROL_HZ})
        ax.annotate(f"{len(src) / CONTROL_HZ:.1f} s", (len(src) / CONTROL_HZ, i), xytext=(4, -3), textcoords="offset points", fontsize=7, color=INK)
    ax.set_yticks(range(len(HORIZONS)), [f"S{s}" for s in HORIZONS])
    ax.invert_yaxis()
    ax.set_xlabel("Simulated time (s, 20 Hz env steps)")
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=COLOR["motion"], label="execute"), Patch(color=COLOR["hold"], label="hold (inference)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=7, ncol=2)  # fmt: skip
    ax.set_title(f"Execution timeline, delayed sync with measured latency — {eid} (first episode successful under all three)", fontsize=9)
    save(fig, prefix, "fig6_execution_timeline", pd.DataFrame(rows))
    plt.close(fig)
    return "fig6_execution_timeline"


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--allow-incomplete", action="store_true")
    cli.add_argument("--reports-dir", type=Path, default=REPO_ROOT / "reports")
    args = cli.parse_args(argv)
    tables, figures = args.reports_dir / "tables", args.reports_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    tp, fp = tables / "EXP005", figures / "EXP005"
    X = load_all()
    Path(f"{tp}_integrity.json").write_text(json.dumps(X["integrity"], indent=2, default=str))
    print(f"[analysis] EXP005 + EXP002 pairing: integrity passed={X['integrity']['passed']}")
    if not X["integrity"]["passed"] and not args.allow_incomplete:
        raise SystemExit("integrity failed (see EXP005_integrity.json)")
    ep_all, tk_all = X["ep"], X["tk"]
    six = [*SYNC.values(), *DS.values()]
    written, analysis = [], {}
    for scope, ep, tk in (("all", ep_all, tk_all), ("task0", task0(ep_all), task0(tk_all))):
        refs = [r for r in REFS if (ep["method"] == r).any()]
        n_tasks = ep[ep["method"] == DS[25]].groupby(["suite", "task_id"]).ngroups
        chunks = chunk_table(ep[ep["method"].isin([*DS.values(), *refs])])
        m = master(ep, tk, chunks, [*six, *refs])
        m.to_csv(f"{tp}_{scope}_master_metrics.csv", index=False)
        s_df, s_md = suite_md(ep, [*six, *refs])
        s_df.to_csv(f"{tp}_{scope}_suite_success.csv", index=False)
        pairs = [(SYNC[s], DS[s]) for s in HORIZONS] + [(DS[50], DS[25]), (DS[25], DS[10]), (DS[50], DS[10]), (SYNC[50], SYNC[10])]
        paired = paired_table(ep, pairs)
        paired.to_csv(f"{tp}_{scope}_paired.csv", index=False)
        dec = pd.DataFrame([paired_decomposition(ep, a, b) for a, b in pairs])
        dec.to_csv(f"{tp}_{scope}_paired_decomposition.csv", index=False)
        metrics.paired_success_steps(ep[ep["method"].isin(six)], six).to_csv(f"{tp}_{scope}_paired_success_steps.csv", index=False)
        budget = budget_table(ep)
        budget.to_csv(f"{tp}_{scope}_step_budget.csv", index=False)
        f = metrics._fmt
        dec_md = _md_table(["Comparison", "Common successes", "Steps (from → to)", "Δ steps", "of which Δ hold", "Δ execution steps mean / median",
                            "Exec. steps identical", "Completion s (from → to)"],
                           [[f"{LABEL[r['from']]} → {LABEL[r['to']]}", str(r["common_success"]), f"{r['steps_from']:.1f} → {r['steps_to']:.1f}",
                             f"{r['delta_steps_mean']:+.1f}", f"{r['delta_hold_steps_mean']:+.1f}",
                             f"{r['delta_exec_steps_mean']:+.1f} / {r['delta_exec_steps_median']:+.0f}", f"{100 * r['exec_steps_equal_frac']:.0f}%",
                             f"{r['completion_from_s']:.2f} → {r['completion_to_s']:.2f}"] for _, r in dec.iterrows()], ["l"] + ["r"] * 7)  # fmt: skip
        est = dec[dec["from"].isin(SYNC.values()) & dec["to"].isin(DS.values())]
        est_md = _md_table(["Horizon", "Common successes", "EXP002 estimate: steps/20 + inference (s)", "EXP005 measured (s)",
                            "Measured − estimate mean / median (s)", "Mean |error| (s)"],
                           [[LABEL[r["from"]].split("-")[1], str(r["common_success"]), f"{r['sync_estimate_s']:.2f}", f"{r['measured_s']:.2f}",
                             f"{r['estimate_error_s_mean']:+.2f} / {r['estimate_error_s_median']:+.2f}", f"{r['estimate_abs_error_s_mean']:.2f}"]
                            for _, r in est.iterrows()], ["l"] + ["r"] * 5)  # fmt: skip
        lat = chunks[chunks["method"].isin(DS.values())].groupby(["method", "first"])["latency_ms"].describe(percentiles=[0.5, 0.95]).reset_index()
        md = (f"## Six conditions ({n_tasks} tasks, {n_tasks * 10} paired episodes each) + EXP003 references\n\n" + master_md(m)
              + "\nSync rows: inference was not simulated (EXP002); their delay steps are the delay a held robot would have seen. "
              "Completion = success step / 20 Hz; for delayed sync the holds are env steps, so no latency is added.\n"
              "\n## Success by suite\n\n" + s_md
              + "\n## Paired outcomes (same init state, env seed, sampling seed)\n\n" + paired_md(paired, label_fn=lambda k: LABEL.get(k, k))
              + "\n## Paired success step decomposition (episodes successful under both)\n\n" + dec_md
              + "\n## EXP002 completion-time estimate vs EXP005 measurement (paired common successes)\n\n" + est_md
              + "\n## Step budget: Sync successes lost under delayed sync (LIBERO's step limit counts holds)\n\n" + budget_md(budget)
              + "\nBudget-consistent = at the timeout the delayed-sync episode had executed fewer motion (non-hold) steps than "
              "the paired Sync rollout needed to succeed. A classification of recorded episodes, not a larger-budget rerun.\n"
              + "\n## Measured chunk latency in EXP005 (ms; first chunk of each episode vs later chunks)\n\n"
              + _md_table(["Condition", "First chunk?", "n", "mean", "median", "p95", "max"],
                          [[LABEL[r["method"]], "yes" if r["first"] else "no", f"{int(r['count'])}", f"{r['mean']:.0f}", f"{r['50%']:.0f}",
                            f"{r['95%']:.0f}", f"{r['max']:.0f}"] for _, r in lat.iterrows()], ["l", "l"] + ["r"] * 5))  # fmt: skip
        Path(f"{tp}_{scope}_results.md").write_text(md)
        analysis[scope] = {"tasks": n_tasks, "master": m.to_dict("records"), "paired": paired.to_dict("records"), "decomposition": dec.to_dict("records"),
                           "step_budget": budget.to_dict("records")}  # fmt: skip
        if scope == "all":
            written += fig_vs_horizon(fp, m, n_tasks)
            tl = fig_timeline(fp, ep)
            if tl:
                written.append(tl)
    Path(f"{tp}_analysis.json").write_text(json.dumps(analysis, indent=2, default=float))
    print(f"[analysis] tables -> {tp}_{{all,task0}}_*; figures -> {written}")


if __name__ == "__main__":
    main()
