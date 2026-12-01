"""Analyse EXP006 (action-budget-matched delayed sync) against EXP002 (ideal sync) and EXP005 (time-constrained DS).

Nine conditions on all 40 LIBERO tasks, paired by episode (same init state, env seed, sampling seed, reset order):
  Sync-S50 / S25 / S10       EXP002: the simulator paused during inference (no holds)
  TC-DS-S50 / S25 / S10      EXP005: measured-latency delayed sync; the suite step limit L counts holds
  AB-DS-S50 / S25 / S10      EXP006: the same scheduler; L counts only non-hold actions, holds come on top
                             (env-step safety cap 4 L, recorded as safety_cap)
Times: completion = env steps / 20 Hz (holds included, nothing added), execution = non-hold action steps / 20,
hold duration = hold steps / 20. Differences between protocols are reported as paired changes, not as causal shares:
EXP005 and EXP006 measured their latencies in different runs, so their rollouts can differ before L as well.

Within-rollout views computed from EXP006's own trajectories (never extrapolated beyond what was recorded):
  * success within the old env-step limit L  = success and env steps <= L (what the same rollout would have scored
    under EXP005's rule), compared with EXP005's actual outcome separately;
  * success rate vs available time T          = share of episodes successful with env steps <= 20 T.

Outputs: reports/tables/EXP006_*.{md,csv,json}, reports/figures/EXP006_fig1-8 (+ _data.csv)
Usage:  python -m qguided_rtc.analysis.budget_matched_evaluation [--allow-incomplete]
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import qguided_rtc
from qguided_rtc.analysis import metrics
from qguided_rtc.analysis.delayed_sync_evaluation import chunk_table, paired_decomposition
from qguided_rtc.analysis.horizon_sweep import _md_table, check_integrity, load_sweep, wilson
from qguided_rtc.analysis.plotting import GRID, INK, INK_2, METHOD_COLORS, errbar, save, style
from qguided_rtc.analysis.rtc_evaluation import paired_md, paired_table, sr_cell
from qguided_rtc.evaluation.sweep import list_suite_tasks
from qguided_rtc.utils.config import load_experiment_config

REPO_ROOT = Path(qguided_rtc.__file__).resolve().parents[2]
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
SL = metrics.SUITE_LABELS
LIMIT = {"libero_spatial": 280, "libero_object": 280, "libero_goal": 300, "libero_10": 520}  # LeRobot v0.7.0
HORIZONS = (50, 25, 10)
SYNC = {s: f"base_s{s}" for s in HORIZONS}  # EXP002
TC = {s: f"ds_s{s}_measured" for s in HORIZONS}  # EXP005
AB = {s: f"ds_s{s}_action_budget" for s in HORIZONS}  # EXP006
PROTOCOLS = (("sync", "Ideal sync (EXP002)", SYNC), ("tc", "Time-constrained DS (EXP005)", TC), ("ab", "Action-budget DS (EXP006)", AB))
SHORT = {"sync": "Sync", "tc": "TC-DS", "ab": "AB-DS"}
LABEL = {m: f"{SHORT[p]}-S{s}" for p, _, arms in PROTOCOLS for s, m in arms.items()}
PROTO_OF = {m: p for p, _, arms in PROTOCOLS for m in arms.values()}
COLOR = {"sync": METHOD_COLORS[0], "tc": METHOD_COLORS[1], "ab": METHOD_COLORS[2], "hold": "#f2a600", "motion": "#257de0"}
CONTROL_HZ = 20.0
NINE = [m for _, _, arms in PROTOCOLS for m in arms.values()]


def cfg(stem: str) -> dict:
    return load_experiment_config(REPO_ROOT / "configs/experiment" / f"{stem}.yaml")


def load_all() -> dict[str, Any]:
    parts = [cfg("exp006_action_budget_matched"), cfg("exp005_delayed_sync_measured"), cfg("exp002_baseline_horizon_sweep")]
    eps, tks, srcs = zip(*(load_sweep(c) for c in parts), strict=True)
    ep, tk = pd.concat(eps, ignore_index=True), pd.concat(tks, ignore_index=True)
    sources = {"used": [u for s in srcs for u in s["used"]], "duplicates": [d for s in srcs for d in s["duplicates"]],
               "runs": {k: v for s in srcs for k, v in s["runs"].items()}}  # fmt: skip
    gate_cfg = {**parts[0], "sweep": {**parts[0]["sweep"], "arms": [{"name": a, "method": a} for a in NINE]}}
    integrity = check_integrity(gate_cfg, ep[ep["method"].isin(NINE)], sources, list_suite_tasks(SUITES))
    ep["protocol"] = ep["method"].map(PROTO_OF)
    ep["limit"] = ep["suite"].map(LIMIT)
    ep["holds"] = pd.to_numeric(ep.get("hold_steps"), errors="coerce").fillna(0.0)
    ep["actions"] = ep["n_steps"] - ep["holds"]
    ep["success"] = ep["success"].astype(bool)
    return {"ep": ep, "tk": tk, "integrity": integrity}


# ---------------------------------------------------------------------------------------------- tables
def master(ep: pd.DataFrame, tk: pd.DataFrame, chunks: pd.DataFrame, methods: list[str] = NINE, label: dict | None = None,
           proto: dict | None = None) -> pd.DataFrame:  # fmt: skip
    label, proto = label or LABEL, proto or PROTO_OF
    e_all = ep[ep["method"].isin(methods)]
    s = metrics._order(metrics.summarize(e_all, tk[tk["method"].isin(methods)], "overall", control_hz=CONTROL_HZ, num_steps=10), methods)
    s = s.set_index("method")
    rows = []
    for m in methods:
        e, r = ep[ep["method"] == m], s.loc[m]
        ok = e[e["success"]]
        c = chunks[chunks["method"] == m] if len(chunks) else chunks
        lat = np.concatenate([np.asarray(x, float) for x in tk[tk["method"] == m]["chunk_ms_steady"]])
        implied = np.ceil(lat * CONTROL_HZ / 1e3 - 1e-9)
        q = lambda v, p: float(np.percentile(v, p)) if len(v) else np.nan  # noqa: E731
        rows.append({
            "method": m, "label": label[m], "protocol": proto[m], "horizon": int(m.split("_s")[1].split("_")[0]),
            "episodes": len(e), "successes": int(r["successes"]), "success_rate": r["success_rate"],
            "sr_ci_low": r["success_rate_ci95_low"], "sr_ci_high": r["success_rate_ci95_high"],
            "timeout_rate": float((e["termination_reason"] == "timeout").mean()),
            "safety_cap_rate": float((e["termination_reason"] == "safety_cap").mean()),
            "success_env_steps_mean": float(ok["n_steps"].mean()), "success_env_steps_median": float(ok["n_steps"].median()),
            "success_env_steps_p95": q(ok["n_steps"], 95),
            "success_action_steps_mean": float(ok["actions"].mean()), "success_action_steps_median": float(ok["actions"].median()),
            "success_action_steps_p95": q(ok["actions"], 95), "success_hold_steps_mean": float(ok["holds"].mean()),
            "completion_time_s_mean": float(ok["n_steps"].mean() / CONTROL_HZ), "completion_time_s_median": float(ok["n_steps"].median() / CONTROL_HZ),
            "execution_time_s_mean": float(ok["actions"].mean() / CONTROL_HZ), "hold_duration_s_mean": float(ok["holds"].mean() / CONTROL_HZ),
            "latency_mean_ms": r["latency_mean_ms"], "latency_median_ms": r["latency_median_ms"], "latency_p95_ms": r["latency_p95_ms"],
            "policy_calls_per_episode": r["policy_calls_per_episode"], "inference_time_per_episode_s": r["inference_time_per_episode_s"],
            "inference_cost_per_success_s": r["inference_cost_per_success_s"], "action_utilization": r["action_utilization"],
            "env_steps_per_episode": float(e["n_steps"].mean()), "action_steps_per_episode": float(e["actions"].mean()),
            "hold_steps_per_episode": float(e["holds"].mean()), "hold_time_ratio": float(e["holds"].sum() / e["n_steps"].sum()),
            "delay_steps_mean": float(c["delay_steps"].mean()) if len(c) else float(implied.mean()),
            "delay_steps_p95": float(np.percentile(c["delay_steps"], 95)) if len(c) else float(np.percentile(implied, 95)),
            "delay": "implied (not simulated)" if proto[m] == "sync" else "measured, held" if proto[m] in ("tc", "ab") else "measured",
        })  # fmt: skip
    return pd.DataFrame(rows)


def master_md(df: pd.DataFrame) -> str:
    f = metrics._fmt
    hdr = ["Condition", "SR % (95% CI)", "Timeout %", "Safety cap %", "Success env steps mean / med / p95",
           "Success action steps mean / med / p95", "Completion s", "Execution s", "Hold s (succ.)", "Latency mean / med / p95 ms",
           "Calls / ep", "Inference / ep s", "Inference / success s", "Action util. %", "Env / action / hold steps per ep",
           "Hold ratio %", "Delay mean / p95"]  # fmt: skip
    body = [[r["label"], f"{100 * r['success_rate']:.1f} [{100 * r['sr_ci_low']:.0f}, {100 * r['sr_ci_high']:.0f}]",
             f"{100 * r['timeout_rate']:.1f}", f"{100 * r['safety_cap_rate']:.1f}",
             f"{r['success_env_steps_mean']:.1f} / {r['success_env_steps_median']:.0f} / {r['success_env_steps_p95']:.0f}",
             f"{r['success_action_steps_mean']:.1f} / {r['success_action_steps_median']:.0f} / {r['success_action_steps_p95']:.0f}",
             f"{r['completion_time_s_mean']:.2f}", f"{r['execution_time_s_mean']:.2f}", f"{r['hold_duration_s_mean']:.2f}",
             f"{f(r['latency_mean_ms'], '.0f')} / {f(r['latency_median_ms'], '.0f')} / {f(r['latency_p95_ms'], '.0f')}",
             f"{r['policy_calls_per_episode']:.1f}", f"{r['inference_time_per_episode_s']:.2f}", f(r["inference_cost_per_success_s"], ".2f"),
             f"{100 * r['action_utilization']:.1f}",
             f"{r['env_steps_per_episode']:.0f} / {r['action_steps_per_episode']:.0f} / {r['hold_steps_per_episode']:.0f}",
             f"{100 * r['hold_time_ratio']:.1f}", f"{r['delay_steps_mean']:.1f} / {r['delay_steps_p95']:.0f}"] for _, r in df.iterrows()]  # fmt: skip
    return _md_table(hdr, body, ["l"] + ["r"] * 16)


def suite_table(ep: pd.DataFrame, methods: list[str] = NINE, label: dict | None = None) -> tuple[pd.DataFrame, str]:
    label = label or LABEL
    rows, body = [], []
    for m in methods:
        e = ep[ep["method"] == m]
        cells = []
        for s in SUITES:
            g = e[e["suite"] == s]
            k, n = int(g["success"].sum()), len(g)
            rows.append({"method": m, "label": label[m], "suite": s, "successes": k, "episodes": n, "success_rate": k / n if n else np.nan})
            cells.append(f"{k}/{n}")
        body.append([label[m], *cells, sr_cell(int(e["success"].sum()), len(e))])
    return pd.DataFrame(rows), _md_table(["Condition", *[SL[s] for s in SUITES], "All (95% CI)"], body, ["l"] + ["r"] * 5)


def wide(ep: pd.DataFrame, col: str) -> pd.DataFrame:
    return ep.pivot_table(index="episode_id", columns="method", values=col, aggfunc="first")


def recovery_table(ep: pd.DataFrame) -> pd.DataFrame:
    """EXP005 -> EXP006 outcome transitions per horizon and suite, with what the recovered episodes needed."""
    S, N, A, H, LIM = (wide(ep, c) for c in ("success", "n_steps", "actions", "holds", "limit"))
    suite = ep.drop_duplicates("episode_id").set_index("episode_id")["suite"]
    rows = []
    for s in HORIZONS:
        a, b = TC[s], AB[s]
        for sc in [*SUITES, "all"]:
            idx = S.index if sc == "all" else suite.index[suite == sc]
            sa, sb = S.loc[idx, a].astype(bool), S.loc[idx, b].astype(bool)
            rec = idx[(~sa & sb).to_numpy()]
            beyond = N.loc[rec, b] > LIM.loc[rec, b]
            within = (S.loc[idx, b].astype(bool) & (N.loc[idx, b] <= LIM.loc[idx, b]))
            rows.append({
                "horizon": s, "suite": sc, "episodes": len(idx),
                "tc_fail_ab_success": int((~sa & sb).sum()), "tc_fail_ab_fail": int((~sa & ~sb).sum()),
                "tc_success_ab_success": int((sa & sb).sum()), "tc_success_ab_fail": int((sa & ~sb).sum()),
                "recovery_rate_of_tc_failures": float((~sa & sb).sum() / (~sa).sum()) if (~sa).sum() else np.nan,
                "recovered_beyond_old_limit": int(beyond.sum()), "recovered_within_old_limit": int((~beyond).sum()),
                "recovered_extra_env_steps_mean": float((N.loc[rec, b] - LIM.loc[rec, b]).clip(lower=0).mean()) if len(rec) else np.nan,
                "recovered_extra_action_steps_mean": float((A.loc[rec, b] - A.loc[rec, a]).mean()) if len(rec) else np.nan,
                "recovered_extra_hold_steps_mean": float((H.loc[rec, b] - H.loc[rec, a]).mean()) if len(rec) else np.nan,
                "ab_success_within_old_limit": int(within.sum()), "ab_sr_within_old_limit": float(within.mean()),
                "tc_sr": float(sa.mean()), "ab_sr": float(sb.mean()),
                "within_limit_agrees_with_tc": int((within.astype(bool) == sa).sum()),
            })  # fmt: skip
    return pd.DataFrame(rows)


def recovery_md(df: pd.DataFrame) -> str:
    f = metrics._fmt
    return _md_table(["Horizon", "Suite", "F→S / F→F / S→S / S→F", "Recovered of EXP005 failures", "Recovered beyond / within old limit",
                      "Recovered: extra env steps past L / Δ actions / Δ holds (mean)", "EXP006 success within L (SR %)", "EXP005 SR %",
                      "Within-L outcome = EXP005 outcome"],
                     [[f"S{r['horizon']}", SL.get(r["suite"], "All"),
                       f"{r['tc_fail_ab_success']} / {r['tc_fail_ab_fail']} / {r['tc_success_ab_success']} / {r['tc_success_ab_fail']}",
                       f"{f(100 * r['recovery_rate_of_tc_failures'], '.0f')} %", f"{r['recovered_beyond_old_limit']} / {r['recovered_within_old_limit']}",
                       f"{f(r['recovered_extra_env_steps_mean'], '.0f')} / {f(r['recovered_extra_action_steps_mean'], '+.0f')} / {f(r['recovered_extra_hold_steps_mean'], '+.0f')}",
                       f"{r['ab_success_within_old_limit']} ({100 * r['ab_sr_within_old_limit']:.1f})", f"{100 * r['tc_sr']:.1f}",
                       f"{r['within_limit_agrees_with_tc']} / {r['episodes']}"] for _, r in df.iterrows()], ["l", "l"] + ["r"] * 7)  # fmt: skip


def time_budget_curve(ep: pd.DataFrame, t_max_s: float, dt: float = 0.05, methods: list[str] = NINE, label: dict | None = None,
                      proto: dict | None = None) -> pd.DataFrame:  # fmt: skip
    """Share of each condition's 400 episodes successful with env steps <= 20 T, for T in [0, t_max_s]."""
    label, proto = label or LABEL, proto or PROTO_OF
    ts = np.arange(0.0, t_max_s + 1e-9, dt)
    rows = []
    for m in methods:
        e = ep[ep["method"] == m]
        done = np.sort((e.loc[e["success"], "n_steps"].to_numpy(float)) / CONTROL_HZ)
        n = len(e)
        for t in ts:
            rows.append({"method": m, "label": label[m], "protocol": proto[m], "t_s": round(float(t), 3),
                         "success_rate": float(np.searchsorted(done, t, side="right") / n)})  # fmt: skip
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- figures
def figures(prefix: Path, m: pd.DataFrame, suite: pd.DataFrame, rec: pd.DataFrame, curve: pd.DataFrame, ep: pd.DataFrame) -> list[str]:
    plt = style()
    xs = np.arange(len(HORIZONS))
    idx = m.set_index("method")
    out = []

    def lines(ax, col, scale=1.0, fmt="{:.1f}", ci=None):
        ys = {}
        for p, name, arms in PROTOCOLS:
            y = np.array([idx.loc[arms[s], col] for s in HORIZONS]) * scale
            ys[p] = y
            ax.plot(xs, y, color=COLOR[p], linewidth=2, marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5,
                    label=name, zorder=3)  # fmt: skip
            if ci:
                errbar(ax, xs, y, np.array([idx.loc[arms[s], ci[0]] for s in HORIZONS]) * scale,
                       np.array([idx.loc[arms[s], ci[1]] for s in HORIZONS]) * scale)  # fmt: skip
        for i, x in enumerate(xs):  # value labels by rank at each horizon: top above, bottom below, middle to the left
            order = sorted(ys, key=lambda p: ys[p][i])
            for rank, p in enumerate(order):
                xy, ha = {0: ((6, -11), "left"), 1: ((-10, -11), "right"), 2: ((6, 4), "left")}[rank]
                ax.annotate(fmt.format(ys[p][i]), (x, ys[p][i]), xytext=xy, textcoords="offset points", fontsize=7,
                            color=COLOR[p], ha=ha)  # fmt: skip
        ax.set_xticks(xs, [f"s = {s}" for s in HORIZONS])
        ax.set_xlim(-0.35, len(HORIZONS) - 0.65)

    # fig1 SR vs horizon
    fig, ax = plt.subplots(figsize=(5.4, 3.5))
    lines(ax, "success_rate", 100, "{:.0f}", ("sr_ci_low", "sr_ci_high"))
    ax.set_ylim(0, 105)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Success rate vs execution horizon (40 tasks, 400 paired episodes, 95% Wilson CI)", fontsize=9)
    ax.legend(loc="lower left", fontsize=7)
    save(fig, prefix, "fig1_success_vs_horizon", m[["method", "label", "success_rate", "sr_ci_low", "sr_ci_high"]])
    plt.close(fig)
    out.append("fig1_success_vs_horizon")
    # fig2 SR recovery after budget matching (EXP005 -> EXP006), per suite
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    width = 0.18
    data = []
    for j, sc in enumerate([*SUITES, "all"]):
        for i, s in enumerate(HORIZONS):
            r = rec[(rec["horizon"] == s) & (rec["suite"] == sc)].iloc[0]
            d = 100 * (r["ab_sr"] - r["tc_sr"])
            data.append({"suite": sc, "horizon": s, "tc_sr": r["tc_sr"], "ab_sr": r["ab_sr"], "delta_pts": d})
            x = j + (i - 1) * width
            ax.bar(x, d, width=width * 0.92, color=["#9dc8f7", "#338ced", "#0e3d7e"][i], label=f"S{s}" if j == 0 else None, zorder=2)
            ax.annotate(f"{d:+.0f}", (x, d), xytext=(0, 3 if d >= 0 else -10), textcoords="offset points", ha="center", fontsize=6.5, color=INK)
    ax.axhline(0, color=INK_2, linewidth=0.8)
    ax.set_xticks(range(5), [SL.get(s, "All") for s in [*SUITES, "all"]])
    ax.set_ylabel("Δ success rate, EXP006 − EXP005 (pts)")
    ax.set_title("Success-rate change after budget matching (same episodes; time-constrained → action-budget DS)", fontsize=9)
    ax.set_ylim(min(-8, ax.get_ylim()[0]), ax.get_ylim()[1] + 4)
    ax.legend(loc="upper right", fontsize=7, ncol=3)
    save(fig, prefix, "fig2_success_recovery", pd.DataFrame(data))
    plt.close(fig)
    out.append("fig2_success_recovery")
    # fig3 completion time vs horizon
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    lines(ax, "completion_time_s_mean")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Completion time of successes (s)")
    ax.set_title("Completion time (env steps / 20 Hz, holds included; each condition's own successes)", fontsize=9)
    ax.legend(loc="upper left", fontsize=7)
    save(fig, prefix, "fig3_completion_time_vs_horizon", m[["method", "label", "completion_time_s_mean", "completion_time_s_median"]])
    plt.close(fig)
    out.append("fig3_completion_time_vs_horizon")
    # fig4 success non-hold action steps vs horizon
    fig, ax = plt.subplots(figsize=(5.4, 3.4))
    lines(ax, "success_action_steps_mean", fmt="{:.0f}")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Non-hold action steps of successes")
    ax.set_title("Action steps needed to succeed (mean over each condition's successes)", fontsize=9)
    ax.legend(loc="lower left", fontsize=7)
    save(fig, prefix, "fig4_success_action_steps", m[["method", "label", "success_action_steps_mean", "success_action_steps_median"]])
    plt.close(fig)
    out.append("fig4_success_action_steps")
    # fig5 action / hold decomposition
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    pos = np.array([0, 1, 2, 3.5, 4.5, 5.5, 7, 8, 9])
    act = np.array([idx.loc[k, "execution_time_s_mean"] for k in NINE])
    hold = np.array([idx.loc[k, "hold_duration_s_mean"] for k in NINE])
    ax.bar(pos, act, width=0.7, color=COLOR["motion"], edgecolor="white", linewidth=2, label="action (chunk steps)", zorder=2)
    ax.bar(pos, hold, width=0.7, bottom=act, color=COLOR["hold"], edgecolor="white", linewidth=2, label="hold (waiting for inference)", zorder=2)
    for x, a_, h in zip(pos, act, hold, strict=True):
        ax.annotate(f"{a_ + h:.1f} s", (x, a_ + h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7, color=INK)
    ax.set_xticks(pos, [f"S{s}" for s in HORIZONS] * 3)
    for x, (_, name, _) in zip((1, 4.5, 8), PROTOCOLS, strict=True):
        ax.annotate(name, (x, 0), xytext=(0, -28), textcoords="offset points", ha="center", fontsize=8, color=INK_2, annotation_clip=False)
    ax.set_ylabel("Seconds per successful episode")
    ax.set_title("Action / hold time of successful episodes (mean over each condition's successes)", fontsize=9)
    ax.legend(loc="upper left", fontsize=7)
    save(fig, prefix, "fig5_action_hold_decomposition", pd.DataFrame({"method": NINE, "action_s": act, "hold_s": hold}))
    plt.close(fig)
    out.append("fig5_action_hold_decomposition")
    # fig6 SR vs completion time trade-off
    fig, ax = plt.subplots(figsize=(5.4, 3.7))
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    pts = []
    for p, name, arms in PROTOCOLS:
        x = [idx.loc[arms[s], "completion_time_s_mean"] for s in HORIZONS]
        y = [100 * idx.loc[arms[s], "success_rate"] for s in HORIZONS]
        ax.plot(x, y, color=COLOR[p], linewidth=1.5, linestyle=(0, (2, 2)), zorder=2)
        ax.scatter(x, y, s=60, color=COLOR[p], edgecolors="white", linewidths=1.5, zorder=3, label=name)
        for s, xi, yi in zip(HORIZONS, x, y, strict=True):
            ax.annotate(f"S{s}", (xi, yi), xytext=(6, -12) if p == "ab" else (6, 4), textcoords="offset points", fontsize=8, color=COLOR[p])
            pts.append({"method": arms[s], "completion_s": xi, "sr": yi / 100})
    ax.set_xlabel("Mean completion time of successful episodes (s)")
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Success rate vs completion time", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7)
    ax.margins(x=0.15, y=0.15)
    save(fig, prefix, "fig6_success_time_tradeoff", pd.DataFrame(pts))
    plt.close(fig)
    out.append("fig6_success_time_tradeoff")
    # fig7 failure -> success recovery matrix (all suites; counts)
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.0), gridspec_kw={"wspace": 0.45})
    mats = []
    for ax, s in zip(axes, HORIZONS, strict=True):
        r = rec[(rec["horizon"] == s) & (rec["suite"] == "all")].iloc[0]
        mat = np.array([[r["tc_success_ab_success"], r["tc_success_ab_fail"]], [r["tc_fail_ab_success"], r["tc_fail_ab_fail"]]])
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=400)
        for (i, j), v in np.ndenumerate(mat):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=10, color="white" if v > 200 else INK)
        ax.set_xticks([0, 1], ["success", "failure"], fontsize=8)
        ax.set_yticks([0, 1], ["success", "failure"], fontsize=8)
        ax.set_xlabel("EXP006 (action budget)", fontsize=8)
        ax.set_title(f"S{s}", fontsize=9)
        ax.grid(False)
        mats.append({"horizon": s, "S->S": mat[0, 0], "S->F": mat[0, 1], "F->S": mat[1, 0], "F->F": mat[1, 1]})
    axes[0].set_ylabel("EXP005 (time-constrained)", fontsize=8)
    fig.suptitle("Paired outcome transitions, EXP005 → EXP006 (400 episodes per horizon)", fontsize=9, y=1.04)
    save(fig, prefix, "fig7_recovery_matrix", pd.DataFrame(mats))
    plt.close(fig)
    out.append("fig7_recovery_matrix")
    # fig8 SR vs available time budget
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.1), sharey=True)
    for ax, s in zip(axes, HORIZONS, strict=True):
        for p, name, arms in PROTOCOLS:
            c = curve[curve["method"] == arms[s]]
            ax.plot(c["t_s"], 100 * c["success_rate"], color=COLOR[p], linewidth=1.8, label=name)
        ax.set_title(f"S{s}", fontsize=9)
        ax.set_xlabel("Available time T (s, 20 Hz env steps)", fontsize=8)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Episodes successful within T (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=7)
    fig.suptitle("Success rate vs available time (recorded success times only; EXP005 stops at the suite limits)", fontsize=9, y=1.03)
    save(fig, prefix, "fig8_success_vs_time_budget", curve)
    plt.close(fig)
    out.append("fig8_success_vs_time_budget")
    return out


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--allow-incomplete", action="store_true")
    cli.add_argument("--reports-dir", type=Path, default=REPO_ROOT / "reports")
    args = cli.parse_args(argv)
    tables, figs = args.reports_dir / "tables", args.reports_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    tp, fp = tables / "EXP006", figs / "EXP006"
    X = load_all()
    Path(f"{tp}_integrity.json").write_text(json.dumps(X["integrity"], indent=2, default=str))
    print(f"[analysis] EXP006 + EXP005 + EXP002 pairing: integrity passed={X['integrity']['passed']}")
    if not X["integrity"]["passed"] and not args.allow_incomplete:
        raise SystemExit("integrity failed (see EXP006_integrity.json)")
    ep, tk = X["ep"], X["tk"]
    ep = ep[ep["method"].isin(NINE)].copy()
    chunks = chunk_table(ep[ep["protocol"] != "sync"])
    m = master(ep, tk, chunks)
    m.to_csv(f"{tp}_master_metrics.csv", index=False)
    s_df, s_md = suite_table(ep)
    s_df.to_csv(f"{tp}_suite_success.csv", index=False)
    pairs = [(a[s], b[s]) for s in HORIZONS for a, b in ((SYNC, TC), (TC, AB), (SYNC, AB))]
    pairs += [(AB[50], AB[25]), (AB[25], AB[10]), (AB[50], AB[10])]
    paired = paired_table(ep, pairs)
    paired.to_csv(f"{tp}_paired.csv", index=False)
    suite_paired = pd.concat([paired_table(ep[ep["suite"] == sc], [(TC[s], AB[s]) for s in HORIZONS]).assign(suite=sc) for sc in SUITES])
    suite_paired.to_csv(f"{tp}_paired_by_suite.csv", index=False)
    dec = pd.DataFrame([paired_decomposition(ep, a, b) for a, b in pairs[:9]])
    dec.to_csv(f"{tp}_paired_decomposition.csv", index=False)
    metrics.paired_success_steps(ep, NINE).to_csv(f"{tp}_paired_success_steps.csv", index=False)
    rec = recovery_table(ep)
    rec.to_csv(f"{tp}_recovery.csv", index=False)
    t_max = float(ep.loc[ep["success"], "n_steps"].max() / CONTROL_HZ)
    curve = time_budget_curve(ep, t_max)
    lab = lambda k: LABEL.get(k, k)  # noqa: E731
    dec_md = _md_table(["Comparison", "Common successes", "Env steps (from → to)", "Δ env steps", "of which Δ hold", "Δ action steps mean / median",
                        "Completion s (from → to)"],
                       [[f"{lab(r['from'])} → {lab(r['to'])}", str(r["common_success"]), f"{r['steps_from']:.1f} → {r['steps_to']:.1f}",
                         f"{r['delta_steps_mean']:+.1f}", f"{r['delta_hold_steps_mean']:+.1f}",
                         f"{r['delta_exec_steps_mean']:+.1f} / {r['delta_exec_steps_median']:+.0f}",
                         f"{r['completion_from_s']:.2f} → {r['completion_to_s']:.2f}"] for _, r in dec.iterrows()], ["l"] + ["r"] * 6)  # fmt: skip
    md = ("## Nine conditions (40 tasks, 400 paired episodes each)\n\n" + master_md(m)
          + "\nCompletion = success env steps / 20 Hz (holds included, nothing added); execution = non-hold action steps / 20; "
          "Sync delays are those a held robot would have seen (not simulated).\n"
          "\n## Success by suite\n\n" + s_md
          + "\n## Paired outcomes (Holm over the twelve comparisons)\n\n" + paired_md(paired, label_fn=lab)
          + "\n## EXP005 → EXP006 by suite (Holm within suite)\n\n"
          + "\n".join(f"### {SL[sc]}\n\n" + paired_md(suite_paired[suite_paired["suite"] == sc], label_fn=lab) for sc in SUITES)
          + "\n## Recovery of EXP005 failures (per horizon and suite)\n\n" + recovery_md(rec)
          + "\nL = the suite's step limit (Spatial / Object 280, Goal 300, Long 520). 'EXP006 success within L' is the same "
          "EXP006 rollout cut at L env steps (within-rollout view); EXP005's actual outcome comes from a separate run with "
          "its own measured latencies.\n"
          "\n## Paired success-step decomposition (episodes successful under both)\n\n" + dec_md)  # fmt: skip
    Path(f"{tp}_results.md").write_text(md)
    written = figures(fp, m, s_df, rec, curve, ep)
    Path(f"{tp}_analysis.json").write_text(json.dumps({"master": m.to_dict("records"), "paired": paired.to_dict("records"),
                                                       "recovery": rec.to_dict("records"), "decomposition": dec.to_dict("records")},
                                                      indent=2, default=float))  # fmt: skip
    print(f"[analysis] tables -> {tp}_*; figures -> {written}")


if __name__ == "__main__":
    main()
