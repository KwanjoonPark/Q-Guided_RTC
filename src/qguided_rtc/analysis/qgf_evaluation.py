"""Analyse EXP004 (Phase 2: critic + QGF on 4 LIBERO tasks): data, critic validation, candidates, weight sweep, A, B.

Inputs (regenerated from raw files): the collection sweep (`exp004_collect`), the critics (`critics/train.py` run dirs
named in the configs), the validation sweeps (`exp004_val_qgf`, `exp004_val_candidates`), the test sweeps
(`exp004_a_sync_qgf`, `exp004_b_async_qgf`), EXP002 `base_s25` (same test episodes) and the newest EXP004 latency
benchmark. Protocol: docs/experiment_protocol.md §9.

Outputs: reports/tables/EXP004_*.{md,csv,json}, reports/figures/EXP004_fig*.{png,pdf} (+ _data.csv)
Usage:  python -m qguided_rtc.analysis.qgf_evaluation [--only data critic cand val A B] [--allow-incomplete]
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
from qguided_rtc.analysis.rtc_evaluation import equivalence, fig_latency, latency_md, paired_md, paired_table, sr_cell, trajectory
from qguided_rtc.evaluation.sweep import arm_names, list_suite_tasks
from qguided_rtc.utils.config import load_config, load_experiment_config

REPO_ROOT = Path(qguided_rtc.__file__).resolve().parents[2]
CONFIGS = {"collect": "exp004_collect", "val": "exp004_val_qgf", "val-low": "exp004_val_qgf_low", "cand": "exp004_val_candidates",
           "A": "exp004_a_sync_qgf", "B": "exp004_b_async_qgf"}  # fmt: skip
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
SL = metrics.SUITE_LABELS
COLORS = {"base": INK_2, "qgf": "#f47230", "qgf0": "#ee7fac", "naive": "#257de0", "naive_qgf": "#00b894"}
TASK_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # one fixed hue per task (dataviz slots 1-4)


def cfg_of(tag: str) -> dict:
    return load_experiment_config(REPO_ROOT / "configs/experiment" / f"{CONFIGS[tag]}.yaml")


def arm_label(name: str, weights: dict[str, float] | None = None) -> str:
    if name == "base_s25":
        return "Base s=25"
    if name == "base_s25_exp002":
        return "Base s=25 (EXP002)"
    if name.startswith("qgf_s25_w"):
        w = (weights or {}).get(name)
        return f"QGF w={w:g}" if w is not None else f"QGF {name.removeprefix('qgf_s25_')}"
    if name == "naive_s25_d10":
        return "Naive async d=10"
    if name == "naive_qgf_s25_d10":
        w = (weights or {}).get(name)
        return f"Naive async d=10 + QGF w={w:g}" if w is not None else "Naive async d=10 + QGF"
    return name.replace("cand_", "candidate ")


def load(tag: str) -> dict[str, Any]:
    """Episodes / tasks / integrity of one EXP004 sweep. Mapped init states are checked against eval.init_state_ids."""
    cfg = cfg_of(tag)
    ep, tk, sources = load_sweep(cfg)
    ids = cfg["eval"].get("init_state_ids")
    tasks = [t for t in list_suite_tasks(cfg["eval"]["suites"]) if t["task_id"] in cfg["eval"]["task_ids"]]
    gate = ep.copy()
    if ids is not None and len(gate):  # the gate expects init_state_index == episode_index; map the configured order
        expected = gate["episode_index"].map(lambda k: ids[int(k) % len(ids)])
        gate["init_state_index"] = np.where(gate["init_state_index"] == expected, gate["episode_index"], -1)
    integrity = check_integrity(cfg, gate, sources, tasks) if len(ep) else {"passed": False, "reason": "no runs"}
    weights = {}
    if len(ep) and "qgf_weight" in ep:
        weights = ep.groupby("method")["qgf_weight"].first().dropna().to_dict()
    return {"tag": tag, "cfg": cfg, "ep": ep, "tk": tk, "arms": arm_names(cfg), "integrity": integrity, "weights": weights}


def critic_dirs(cfg_val: dict, cfg_a: dict) -> tuple[Path, Path | None]:
    q = Path(cfg_val["method"]["critic"]["checkpoint_dir"])
    v = (cfg_a.get("analysis") or {}).get("value_control_dir")
    return q, Path(v) if v else None


# ---------------------------------------------------------------------------------------------- data
def dataset_table(C: dict, train_cfg: dict) -> tuple[pd.DataFrame, str]:
    ep = C["ep"]
    tr, va = set(train_cfg["splits"]["train_init_states"]), set(train_cfg["splits"]["val_init_states"])
    rows = []
    for suite in SUITES:
        e = ep[ep["suite"] == suite]
        for split, ids in (("train", tr), ("val", va), ("all", tr | va)):
            g = e[e["init_state_index"].isin(ids)]
            rows.append({"suite": suite, "split": split, "episodes": len(g), "successes": int(g["success"].sum()),
                         "failures": int((~g["success"].astype(bool)).sum()),
                         "timeouts": int((g["termination_reason"] == "timeout").sum()),
                         "other_terminations": int((~g["termination_reason"].isin(["success", "timeout"])).sum()),
                         "nonfinite_episodes": int((g["action_nonfinite"] > 0).sum()),
                         "transitions": int(g["n_chunks"].sum()), "init_states": len(set(g["init_state_index"])),
                         "mean_steps": float(g["n_steps"].mean())})  # fmt: skip
    df = pd.DataFrame(rows)
    md = _md_table(["Task", "Split", "Episodes", "Success / failure (timeout)", "SR %", "Transitions", "Init states", "Mean steps"],
                   [[SL[r["suite"]], r["split"], str(r["episodes"]), f"{r['successes']} / {r['failures']} ({r['timeouts']})",
                     f"{100 * r['successes'] / max(r['episodes'], 1):.0f}", str(r["transitions"]), str(r["init_states"]),
                     f"{r['mean_steps']:.0f}"] for _, r in df.iterrows()],
                   ["l", "l"] + ["r"] * 6)  # fmt: skip
    return df, md


# ---------------------------------------------------------------------------------------------- critic
def critic_table(qdir: Path, vdir: Path | None) -> tuple[pd.DataFrame, str, dict]:
    rows, raw = [], {}
    for suite in SUITES:
        for kind, d in (("Q(s,a)", qdir), ("V(s) control", vdir)):
            path = None if d is None else d / f"{suite}_0" / "metrics.json"
            if path is None or not path.exists():
                continue
            m = json.loads(path.read_text())
            raw[(suite, kind)] = m
            v, t = m["validation"]["val"], m["validation"]["train"]
            sens = v.get("action_sensitivity", {}).get("shuffled_actions", {})
            rows.append({"suite": suite, "model": kind, "val_transitions": v["transitions"], "val_episodes": v["episodes"],
                         "val_success_episodes": v["success_episodes"], "train_td": t["td_residual_mse"], "val_td": v["td_residual_mse"],
                         "val_pearson_q_mc": v["pearson_q_mc"], "val_spearman_q_mc": v["spearman_q_mc"], "val_mae_q_mc": v["mae_q_mc"],
                         "val_calibration_error": v["calibration_error"], "val_auroc_first_chunk": v["auroc_first_chunk"],
                         "val_auroc_all": v["auroc_all_chunks"], "train_auroc_all": t["auroc_all_chunks"],
                         "val_ensemble_std_mean": v["ensemble_std"]["mean"], "val_grad_norm_mean": v["action_grad_norm"]["mean"],
                         "val_grad_norm_p90": v["action_grad_norm"]["p90"], "nonfinite": v["nonfinite_q"] + v["nonfinite_grad"],
                         "fd_max_rel_err": v.get("finite_difference", {}).get("max_rel_err"),
                         "shuffle_within_to_across": sens.get("within_to_across_ratio"),
                         "shuffle_frac_lower": sens.get("frac_lower_than_true"), "shuffle_mean_delta": sens.get("mean_delta"),
                         "train_wall_s": m["train_wall_s"]})  # fmt: skip
    df = pd.DataFrame(rows)
    f = metrics._fmt
    md = _md_table(["Task", "Model", "Val eps (succ.)", "TD train / val", "Spearman Q–MC", "MAE", "Calib. err.", "AUROC first / all (train all)",
                    "Ens. std", "‖∇ₐQ̄‖ mean / p90", "FD rel. err", "Shuffled-action Q̄: within/across, frac. lower"],
                   [[SL[r["suite"]], r["model"], f"{r['val_episodes']} ({r['val_success_episodes']})",
                     f"{r['train_td']:.4f} / {r['val_td']:.4f}", f(r["val_spearman_q_mc"], ".2f"), f"{r['val_mae_q_mc']:.3f}",
                     f"{r['val_calibration_error']:.3f}", f"{f(r['val_auroc_first_chunk'], '.2f')} / {f(r['val_auroc_all'], '.2f')} ({f(r['train_auroc_all'], '.2f')})",
                     f"{r['val_ensemble_std_mean']:.4f}", f"{r['val_grad_norm_mean']:.3f} / {r['val_grad_norm_p90']:.3f}",
                     f(r["fd_max_rel_err"], ".1e"), f"{f(r['shuffle_within_to_across'], '.2f')}, {f(r['shuffle_frac_lower'], '.2f')}"]
                    for _, r in df.iterrows()], ["l", "l"] + ["r"] * 10)  # fmt: skip
    return df, md, raw


def fig_critic(prefix: Path, qdir: Path, vdir: Path | None) -> list[str]:
    plt = style()
    written = []
    # fig1: training curves
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 2.8), sharey=False)
    rows = []
    for ax, suite in zip(axes, SUITES, strict=True):
        for kind, d, ls in (("Q", qdir, "-"), ("V", vdir, (0, (3, 2)))):
            path = None if d is None else d / f"{suite}_0" / "curves.csv"
            if path is None or not path.exists():
                continue
            c = pd.read_csv(path)
            ax.plot(c["update"], c["train_td"], color=TASK_COLORS[0], linestyle=ls, linewidth=2, label=f"{kind} train")
            ax.plot(c["update"], c["val_td"], color=TASK_COLORS[1], linestyle=ls, linewidth=2, label=f"{kind} val")
            rows += [{"suite": suite, "model": kind, **r} for r in c.to_dict("records")]
        ax.set_yscale("log")
        ax.set_title(SL[suite])
        ax.set_xlabel("Update")
    axes[0].set_ylabel("TD error (MSE)")
    axes[-1].legend(loc="upper right", fontsize=7)
    fig.suptitle("Critic training: TD error on training and validation init states (solid Q(s, a), dashed V(s))", y=1.04, fontsize=10)
    save(fig, prefix, "fig1_critic_training_curves", pd.DataFrame(rows))
    written.append("fig1_critic_training_curves")
    plt.close(fig)
    # fig2: Q̄ over episode progress by outcome (validation), fig3: calibration
    fig, axes = plt.subplots(2, 4, figsize=(11.0, 5.6))
    rows, crow = [], []
    for j, suite in enumerate(SUITES):
        path = qdir / f"{suite}_0" / "validation_arrays.npz"
        if not path.exists():
            continue
        z = np.load(path)
        prog = z["val_chunk_index"] / np.maximum(1, pd.Series(z["val_chunk_index"]).groupby(z["val_episode"]).transform("max").to_numpy())
        ax = axes[0, j]
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        for outcome, color in ((True, TASK_COLORS[2]), (False, TASK_COLORS[1])):
            m = z["val_success"] == outcome
            for e in np.unique(z["val_episode"][m]):
                k = m & (z["val_episode"] == e)
                ax.plot(prog[k], z["val_q"][k], color=color, linewidth=1, alpha=0.6)
            rows += [{"suite": suite, "success": outcome, "episode": int(e_), "progress": float(p), "q": float(q)}
                     for e_, p, q in zip(z["val_episode"][m], prog[m], z["val_q"][m], strict=True)]  # fmt: skip
        ax.set_title(f"{SL[suite]} (val)")
        ax.set_xlabel("Episode progress (chunk / last chunk)")
        ax.set_ylim(-0.05, 1.05)
        ax = axes[1, j]
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        q, mc = z["val_q"], z["val_mc"]
        edges = np.unique(np.quantile(q, np.linspace(0, 1, 11)))
        b = np.clip(np.searchsorted(edges, q, side="right") - 1, 0, len(edges) - 2)
        qm = [q[b == i].mean() for i in range(len(edges) - 1) if (b == i).any()]
        mm = [mc[b == i].mean() for i in range(len(edges) - 1) if (b == i).any()]
        ax.plot([0, 1], [0, 1], color=INK_2, linestyle=(0, (4, 3)), linewidth=1)
        ax.plot(qm, mm, color=TASK_COLORS[0], marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5, linewidth=2)
        crow += [{"suite": suite, "q_mean": a, "mc_mean": c} for a, c in zip(qm, mm, strict=True)]
        ax.set_xlabel("Predicted Q̄ (bin mean)")
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
    axes[0, 0].set_ylabel("Q̄ (green: success, orange: failure)")
    axes[1, 0].set_ylabel("Monte-Carlo return (bin mean)")
    fig.suptitle("Critic on held-out init states: value over the episode by outcome (top) and calibration vs MC return (bottom)", y=1.01, fontsize=10)
    fig.tight_layout()
    save(fig, prefix, "fig2_critic_validation", pd.DataFrame(rows + [{"calibration": True, **r} for r in crow]))
    written.append("fig2_critic_validation")
    plt.close(fig)
    return written


# ---------------------------------------------------------------------------------------------- candidates
def candidate_analysis(K: dict) -> tuple[pd.DataFrame, str]:
    from scipy.stats import spearmanr

    from qguided_rtc.critics.validate import auroc

    ep = K["ep"].copy()
    ep["cand"] = ep["method"].str.removeprefix("cand_").astype(int)
    rows, summary = [], []
    for suite in SUITES:
        e = ep[ep["suite"] == suite]
        rho, center, labels, best, mean_sr = [], [], [], [], []
        for state, g in e.groupby("init_state_index"):
            q, s = g["q_first_chunk"].to_numpy(float), g["success"].astype(bool).to_numpy()
            mean_sr.append(s.mean())
            best.append(bool(s[np.argmax(q)]))
            center += list(q - q.mean())
            labels += list(s)
            if 0 < s.sum() < len(s):
                rho.append(spearmanr(q, s.astype(float))[0])
            rows += [{"suite": suite, "init_state": int(state), "candidate": int(c), "q_first_chunk": float(qq), "success": bool(ss)}
                     for c, qq, ss in zip(g["cand"], q, s, strict=True)]  # fmt: skip
        summary.append({"suite": suite, "states": len(mean_sr), "episodes": len(e), "sr_mean_candidate": float(np.mean(mean_sr)),
                        "sr_argmax_q_candidate": float(np.mean(best)), "states_with_mixed_outcomes": len(rho),
                        "within_state_spearman_mean": float(np.mean(rho)) if rho else None,
                        "within_state_auroc": auroc(np.array(center), np.array(labels))})  # fmt: skip
    s = pd.DataFrame(summary)
    f = metrics._fmt
    md = _md_table(["Task", "States × candidates", "SR (all candidates)", "SR (argmax-Q̄ candidate per state)", "States with mixed outcomes",
                    "Within-state Spearman(Q̄, success)", "Within-state AUROC"],
                   [[SL[r["suite"]], f"{r['states']} × 8", f"{100 * r['sr_mean_candidate']:.1f}", f"{100 * r['sr_argmax_q_candidate']:.1f}",
                     str(r["states_with_mixed_outcomes"]), f(r["within_state_spearman_mean"], ".2f"), f(r["within_state_auroc"], ".2f")]
                    for _, r in s.iterrows()], ["l"] + ["r"] * 6)  # fmt: skip
    return pd.DataFrame(rows), md, s


def fig_candidates(prefix: Path, cand_rows: pd.DataFrame) -> str:
    plt = style()
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 2.8))
    for ax, suite in zip(axes, SUITES, strict=True):
        d = cand_rows[cand_rows["suite"] == suite]
        states = sorted(d["init_state"].unique())
        for i, st in enumerate(states):
            g = d[d["init_state"] == st]
            for ok, color, marker in ((True, TASK_COLORS[2], "o"), (False, TASK_COLORS[1], "x")):
                h = g[g["success"] == ok]
                ax.scatter(np.full(len(h), i), h["q_first_chunk"], color=color, marker=marker, s=28, linewidths=1.5, zorder=3,
                           label=("success" if ok else "failure") if i == 0 else None)  # fmt: skip
        ax.set_xticks(range(len(states)), [str(s) for s in states], fontsize=7)
        ax.set_title(SL[suite])
        ax.set_xlabel("Validation init state")
    axes[0].set_ylabel("Q̄(s₀, candidate first chunk)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8, frameon=False)
    fig.suptitle("Candidate test: 8 first chunks per state, executed to the end with the base policy", y=1.04, fontsize=10)
    save(fig, prefix, "fig3_candidate_actions", cand_rows)
    plt.close(fig)
    return "fig3_candidate_actions"


# ---------------------------------------------------------------------------------------------- weight sweep
def chunk_diagnostics(ep: pd.DataFrame) -> pd.DataFrame:
    """Per episode from its trajectory: share of executed chunks with Q̄ > 1 (outside the return range), mean ensemble
    std, and the first chunk's executed prefix (for the paired deviation from the base arm)."""
    out = []
    for _, row in ep.iterrows():
        with np.load(Path(row["run_dir"]) / row["trajectory_path"]) as z:
            q = z["chunk_q"] if "chunk_q" in z.files else np.array([np.nan])
            sd = z["chunk_q_std"] if "chunk_q_std" in z.files else np.array([np.nan])
            out.append({"episode_id": row["episode_id"], "method": row["method"], "frac_q_above_1": float(np.mean(q > 1.0)),
                        "ensemble_std_mean": float(np.nanmean(sd)), "first_prefix": z["chunks_norm"][0, :25].copy()})  # fmt: skip
    return pd.DataFrame(out)


def weight_sweep(V: dict) -> tuple[pd.DataFrame, str, dict]:
    ep = V["ep"]
    V["arms"] = [a for a in V["arms"] if (ep["method"] == a).any()]  # arms without episodes yet are skipped
    w_of = {a: (0.0 if a == "base_s25" else V["weights"].get(a)) for a in V["arms"]}
    V["arms"] = sorted(V["arms"], key=lambda a: w_of[a])
    diag = chunk_diagnostics(ep)
    base_first = diag[diag["method"] == "base_s25"].set_index("episode_id")["first_prefix"]
    diag["first_chunk_deviation"] = [float(np.linalg.norm(r["first_prefix"] - base_first[r["episode_id"]], axis=-1).mean())
                                     if r["episode_id"] in base_first.index else np.nan for _, r in diag.iterrows()]  # fmt: skip
    diag = diag.drop(columns="first_prefix").set_index(["method", "episode_id"])
    rows = []
    for arm in V["arms"]:
        e = ep[ep["method"] == arm]
        for suite in [*SUITES, None]:
            g = e if suite is None else e[e["suite"] == suite]
            k, n = int(g["success"].sum()), len(g)
            lo, hi = wilson(k, n) if n else (np.nan, np.nan)
            rows.append({"arm": arm, "weight": w_of[arm], "suite": suite or "pooled", "episodes": n, "successes": k,
                         "sr": k / n if n else np.nan, "ci_low": lo, "ci_high": hi,
                         "q_chunk_mean": float(g["q_chunk_mean"].mean()) if "q_chunk_mean" in g else np.nan,
                         "guidance_norm": float(g["guidance_norm_mean"].mean()) if "guidance_norm_mean" in g else np.nan,
                         "velocity_norm": float(g["base_velocity_norm_mean"].mean()) if "base_velocity_norm_mean" in g else np.nan,
                         "q_tweedie_gain": float(g["q_tweedie_gain_mean"].mean()) if "q_tweedie_gain_mean" in g else np.nan,
                         "success_step_mean": float(g.loc[g["success"].astype(bool), "n_steps"].mean()),
                         **{k: float(diag.loc[[(arm, i) for i in g["episode_id"]], k].mean())
                            for k in ("frac_q_above_1", "ensemble_std_mean", "first_chunk_deviation")}})  # fmt: skip
    df = pd.DataFrame(rows)
    pooled = df[(df["suite"] == "pooled") & (df["arm"] != "base_s25")].sort_values(["successes", "weight"], ascending=[False, True])
    sel = pooled.iloc[0]
    base_pooled = df[(df["suite"] == "pooled") & (df["arm"] == "base_s25")].iloc[0]
    per_task_best = {s: df[(df["suite"] == s) & (df["arm"] != "base_s25")].sort_values(["successes", "weight"], ascending=[False, True]).iloc[0]["weight"]
                     for s in SUITES}  # fmt: skip
    selection = {"rule": "max pooled validation successes over the 4 tasks; ties -> smaller w (protocol §9)",
                 "selected_weight": float(sel["weight"]), "selected_arm": sel["arm"], "pooled_successes": int(sel["successes"]),
                 "pooled_episodes": int(sel["episodes"]), "base_pooled_successes": int(base_pooled["successes"]),
                 "per_task_best_weight_not_used": per_task_best}  # fmt: skip
    arms = list(V["arms"])
    hdr = ["Arm", *[SL[s] for s in SUITES], "Pooled (95% CI)", "Q̄ chunk mean", "Chunks with Q̄ > 1", "Ensemble std",
           "First-chunk ‖Δa‖ vs base", "‖ĝ‖ / ‖v‖", "Tweedie Q̄ gain"]
    body = []
    for arm in arms:
        g = df[df["arm"] == arm].set_index("suite")
        body.append([arm_label(arm, V["weights"]) if arm != "base_s25" else "Base s=25",
                     *[f"{100 * g.loc[s, 'sr']:.1f}" for s in SUITES], sr_cell(int(g.loc["pooled", "successes"]), int(g.loc["pooled", "episodes"])),
                     metrics._fmt(g.loc["pooled", "q_chunk_mean"], ".3f"), f"{100 * g.loc['pooled', 'frac_q_above_1']:.1f}%",
                     metrics._fmt(g.loc["pooled", "ensemble_std_mean"], ".3f"), metrics._fmt(g.loc["pooled", "first_chunk_deviation"], ".2f"),
                     f"{metrics._fmt(g.loc['pooled', 'guidance_norm'], '.1f')} / {metrics._fmt(g.loc['pooled', 'velocity_norm'], '.1f')}",
                     metrics._fmt(g.loc["pooled", "q_tweedie_gain"], ".3f")])  # fmt: skip
    return df, _md_table(hdr, body, ["l"] + ["r"] * 11), selection


def fig_weight_sweep(prefix: Path, df: pd.DataFrame, selection: dict) -> str:
    plt = style()
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    rows = []
    xs = {w: i for i, w in enumerate(sorted(df["weight"].unique()))}
    for i, suite in enumerate([*SUITES, "pooled"]):
        d = df[df["suite"] == suite].sort_values("weight")
        x = [xs[w] for w in d["weight"]]
        color, lw = (INK, 2.5) if suite == "pooled" else (TASK_COLORS[i], 1.5)
        ax.plot(x, 100 * d["sr"], color=color, linewidth=lw, marker="o", markersize=7 if suite == "pooled" else 5,
                markeredgecolor="white", markeredgewidth=1.2, label="Pooled (4 tasks)" if suite == "pooled" else SL[suite], zorder=3)  # fmt: skip
        if suite == "pooled":
            errbar(ax, x, 100 * d["sr"], 100 * d["ci_low"], 100 * d["ci_high"])
        rows += d.to_dict("records")
    ax.axvline(xs[selection["selected_weight"]], color=INK_2, linestyle=(0, (4, 3)), linewidth=1)
    ax.annotate(f"selected w = {selection['selected_weight']:g}", (xs[selection["selected_weight"]], 3), xytext=(4, 0),
                textcoords="offset points", fontsize=7, color=INK_2)  # fmt: skip
    ax.set_xticks(list(xs.values()), ["base" if w == 0 else f"{w:g}" for w in xs])
    ax.set_xlabel("QGF guidance weight w (norm-matched)")
    ax.set_ylabel("Validation success rate (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Guidance-weight sweep on validation init states (16 episodes per task, 64 pooled)", fontsize=9)
    ax.legend(loc="lower left", fontsize=7, ncol=2)
    save(fig, prefix, "fig4_weight_sweep", pd.DataFrame(rows))
    plt.close(fig)
    return "fig4_weight_sweep"


# ---------------------------------------------------------------------------------------------- test (A / B)
def sr_table(ep: pd.DataFrame, arms: list[str], labels: dict[str, str]) -> tuple[pd.DataFrame, str]:
    rows, body = [], []
    for arm in arms:
        e = ep[ep["method"] == arm]
        cells = []
        for suite in [*SUITES, None]:
            g = e if suite is None else e[e["suite"] == suite]
            k, n = int(g["success"].sum()), len(g)
            rows.append({"arm": arm, "suite": suite or "all", "successes": k, "episodes": n, "sr": k / n if n else np.nan})
            cells.append(sr_cell(k, n) if n else "N/A")
        body.append([labels[arm], *cells])
    return pd.DataFrame(rows), _md_table(["Arm", *[SL[s] for s in SUITES], "All"], body, ["l"] + ["r"] * 5)


def paired_first_chunk(ep: pd.DataFrame, a: str, b: str) -> dict[str, Any]:
    """Same episode under arms a and b: the first chunk starts from the same state with the same noise."""
    A = ep[ep["method"] == a].set_index("episode_id")
    B = ep[ep["method"] == b].set_index("episode_id").reindex(A.index)
    dq = (B["q_first_chunk"] - A["q_first_chunk"]).astype(float)
    dev, std_a, std_b = [], [], []
    for eid in A.index:
        ta, tb = trajectory(A.loc[eid]), trajectory(B.loc[eid])
        if ta is None or tb is None:
            continue
        dev.append(float(np.linalg.norm(tb["chunks_norm"][0, :25] - ta["chunks_norm"][0, :25], axis=-1).mean()))
        with np.load(Path(A.loc[eid, "run_dir"]) / A.loc[eid, "trajectory_path"]) as za, np.load(Path(B.loc[eid, "run_dir"]) / B.loc[eid, "trajectory_path"]) as zb:
            std_a.append(float(np.nanmean(za["chunk_q_std"]))) if "chunk_q_std" in za.files else None
            std_b.append(float(np.nanmean(zb["chunk_q_std"]))) if "chunk_q_std" in zb.files else None
    return {"from": a, "to": b, "pairs": int(dq.notna().sum()), "first_chunk_q_gain_mean": float(dq.mean()),
            "first_chunk_q_gain_median": float(dq.median()), "first_chunk_q_higher_frac": float((dq > 0).mean()),
            "first_chunk_action_deviation_mean": float(np.mean(dev)) if dev else None,
            "ensemble_std_from": float(np.mean(std_a)) if std_a else None, "ensemble_std_to": float(np.mean(std_b)) if std_b else None}  # fmt: skip


def load_exp002_reference() -> pd.DataFrame:
    cfg = load_experiment_config(REPO_ROOT / "configs/experiment/exp002_baseline_horizon_sweep.yaml")
    cfg["sweep"] = {**cfg["sweep"], "methods": ["base_s25"]}
    ep, _, _ = load_sweep(cfg)
    ep = ep[ep["task_id"] == 0].copy()
    ep["method"] = "base_s25_exp002"
    return ep


def test_section(X: dict, tag: str, pairs: list[tuple[str, str]], ref: pd.DataFrame | None) -> tuple[str, dict]:
    ep = X["ep"]
    labels = {a: arm_label(a, X["weights"]) for a in X["arms"]}
    df, md_sr = sr_table(ep, X["arms"], labels)
    paired = paired_table(ep, pairs)
    md = f"## Success rate (%, 95% Wilson CI; 10 test episodes per task, init states 0–9, seed 42)\n\n{md_sr}\n"
    md += "## Paired episode outcomes\n\n" + paired_md(paired, label_fn=lambda m: labels.get(m, m)) + "\n"
    q_pairs = [paired_first_chunk(ep, a, b) for a, b in pairs]
    md += "## Critic diagnostics (same first state and noise across arms)\n\n" + _md_table(
        ["Comparison", "Pairs", "First-chunk Q̄ gain mean / median", "Frac. Q̄ higher", "First-chunk action deviation ‖Δa‖",
         "Mean ensemble std (from → to)"],
        [[f"{labels[p['from']]} → {labels[p['to']]}", str(p["pairs"]), f"{p['first_chunk_q_gain_mean']:+.3f} / {p['first_chunk_q_gain_median']:+.3f}",
          f"{p['first_chunk_q_higher_frac']:.2f}", metrics._fmt(p["first_chunk_action_deviation_mean"], ".3f"),
          f"{metrics._fmt(p['ensemble_std_from'], '.4f')} → {metrics._fmt(p['ensemble_std_to'], '.4f')}"] for p in q_pairs],
        ["l"] + ["r"] * 5)  # fmt: skip
    s = metrics.summarize(ep, X["tk"], "overall", control_hz=20.0, num_steps=10)
    s = metrics._order(s, X["arms"]).set_index("method")
    cols = [("Success step", "success_step_mean", ".1f"), ("Latency mean / p95 (ms)", None, None), ("Calls / ep", "policy_calls_per_episode", ".1f"),
            ("Inference / ep (s)", "inference_time_per_episode_s", ".2f"), ("GPU peak (GB)", "gpu_peak_mem_allocated_gb", ".2f")]  # fmt: skip
    extra = []
    for arm in X["arms"]:
        e = ep[ep["method"] == arm]
        r = s.loc[arm]
        extra.append([labels[arm], metrics._fmt(r["success_step_mean"], ".1f"),
                      f"{metrics._fmt(r['latency_mean_ms'], '.0f')} / {metrics._fmt(r['latency_p95_ms'], '.0f')}",
                      f"{r['policy_calls_per_episode']:.1f}", f"{r['inference_time_per_episode_s']:.2f}", metrics._fmt(r["gpu_peak_mem_allocated_gb"], ".2f"),
                      metrics._fmt(e["critic_calls"].mean() if "critic_calls" in e else np.nan, ".0f"),
                      metrics._fmt((e["critic_ms_total"] / e["n_policy_calls"]).median() if "critic_ms_total" in e else np.nan, ".1f"),  # median: job warm-up
                      metrics._fmt(e["guidance_norm_mean"].mean() if "guidance_norm_mean" in e else np.nan, ".1f"),
                      metrics._fmt(e["base_velocity_norm_mean"].mean() if "base_velocity_norm_mean" in e else np.nan, ".1f"),
                      metrics._fmt(e["q_chunk_mean"].mean() if "q_chunk_mean" in e else np.nan, ".3f"),
                      metrics._fmt(e["committed_grad_fraction_mean"].mean() if "committed_grad_fraction_mean" in e else np.nan, ".2f"),
                      metrics._fmt(e["qgf_nonfinite_steps"].sum() if "qgf_nonfinite_steps" in e else np.nan, ".0f")])  # fmt: skip
    md += "\n## Cost and guidance statistics (rollouts; 2 jobs per GPU, latency from the benchmark is authoritative)\n\n" + _md_table(
        ["Arm", "Success step", "Chunk latency mean / p95 (ms)", "Calls / ep", "Inference / ep (s)", "GPU peak (GB)", "Critic calls / ep",
         "Critic ms / chunk", "‖ĝ‖", "‖v‖", "Q̄ chunk mean", "∇Q̄² on never-executed indices", "Non-finite steps"], extra, ["l"] + ["r"] * 12)  # fmt: skip
    pss = metrics.paired_success_steps(ep, X["arms"])
    pss = pss[(pss["level"] == "overall") & pss.apply(lambda r: (r["from"], r["to"]) in set(pairs), axis=1)]
    md += "\n## Paired success step\n\n" + _md_table(
        ["Comparison", "Common successes", "Steps (from → to)", "Δ mean [95% CI]", "Wilcoxon p"],
        [[f"{labels[r['from']]} → {labels[r['to']]}", str(r["common_success_n"]), f"{r['steps_from_mean']:.1f} → {r['steps_to_mean']:.1f}",
          f"{r['diff_mean']:+.1f} [{r['diff_ci95_low']:+.1f}, {r['diff_ci95_high']:+.1f}]", metrics._fmt(r["wilcoxon_p"], ".3g")]
         for _, r in pss.iterrows()], ["l"] + ["r"] * 4)  # fmt: skip
    out = {"sr": df.to_dict("records"), "paired": paired.to_dict("records"), "first_chunk": q_pairs}
    if ref is not None and "qgf_s25_w0" in X["arms"]:
        both = pd.concat([ep, ref], ignore_index=True)
        eq = [equivalence(both, "base_s25_exp002", "base_s25"), equivalence(ep, "base_s25", "qgf_s25_w0")]
        md += "\n## Equivalence checks (w = 0 must be the base policy)\n\n" + _md_table(
            ["Comparison", "Episodes", "Same success", "Same steps", "Same first chunk", "All chunks + actions bitwise", "Divergences"],
            [[f"{arm_label(c['from'])} → {arm_label(c['to'], X['weights'])}", str(c["episodes"]), str(c["same_success"]), str(c["same_n_steps"]),
              str(c["same_first_chunk_fingerprint"]), "N/A (EXP002 stored no chunks)" if c["trajectories_bitwise_identical"] is None else str(c["trajectories_bitwise_identical"]),
              "; ".join(f"{d['episode_id']} chunk {d['chunk']} (step {d['request_step']}, actions identical before: {d['executed_identical_before']})" for d in c["divergences"]) or "–"]
             for c in eq], ["l"] + ["r"] * 5 + ["l"])  # fmt: skip
        out["equivalence"] = eq
    return md, out


def fig_test(prefix: Path, A: dict | None, B: dict | None) -> str:
    plt = style()
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 3.2), sharey=True)
    rows = []
    for ax, X, title in ((axes[0], A, "A: synchronous s = 25"), (axes[1], B, "B: naive async s = 25, d = 10 (sync critic)")):
        if X is None:
            continue
        arms = [a for a in X["arms"] if a != "qgf_s25_w0"]
        colors = {"base_s25": COLORS["base"], "qgf_s25_wsel": COLORS["qgf"], "naive_s25_d10": COLORS["naive"], "naive_qgf_s25_d10": COLORS["naive_qgf"]}
        width = 0.8 / len(arms)
        groups = [*SUITES, None]
        for i, arm in enumerate(arms):
            e = X["ep"][X["ep"]["method"] == arm]
            vals, lo, hi = [], [], []
            for s in groups:
                g = e if s is None else e[e["suite"] == s]
                k, n = int(g["success"].sum()), len(g)
                a, b = wilson(k, n) if n else (np.nan, np.nan)
                vals.append(100 * k / n if n else np.nan)
                lo.append(100 * a)
                hi.append(100 * b)
                rows.append({"panel": title, "arm": arm, "suite": s or "all", "sr": k / n if n else np.nan, "ci_low": a, "ci_high": b})
            xs = np.arange(len(groups)) + (i - (len(arms) - 1) / 2) * width
            ax.bar(xs, vals, width=width, color=colors.get(arm, INK_2), edgecolor="white", linewidth=2, label=arm_label(arm, X["weights"]), zorder=2)
            errbar(ax, xs, vals, lo, hi)
        ax.set_xticks(np.arange(len(groups)), [SL[s] for s in SUITES] + ["All"])
        ax.set_title(title, fontsize=9)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(arms), fontsize=7)
    axes[0].set_ylabel("Test success rate (%)")
    axes[0].set_ylim(0, 105)
    fig.suptitle("Test episodes (init states 0–9, 10 per task; 95% Wilson CI)", y=1.03, fontsize=10)
    save(fig, prefix, "fig5_test_success", pd.DataFrame(rows))
    plt.close(fig)
    return "fig5_test_success"


def latest_benchmark(cfg_a: dict) -> tuple[Path | None, dict | None]:
    base = Path(cfg_a["output"]["root"]) / "EXP004" / "libero" / "latency_benchmark" / f"seed_{cfg_a['seed']}"
    runs = sorted(p for p in base.glob("run_*") if (p / "summary.json").exists()
                  and json.loads((p / "metadata.json").read_text()).get("status") == "completed") if base.exists() else []  # fmt: skip
    return (runs[-1], json.loads((runs[-1] / "summary.json").read_text())) if runs else (None, None)


# ---------------------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--only", nargs="*", default=["data", "critic", "cand", "val", "A", "B"])
    cli.add_argument("--allow-incomplete", action="store_true")
    cli.add_argument("--reports-dir", type=Path, default=REPO_ROOT / "reports")
    args = cli.parse_args(argv)
    tables, figures = args.reports_dir / "tables", args.reports_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    tp, fp = tables / "EXP004", figures / "EXP004"
    train_cfg = load_config(REPO_ROOT / "configs/training/critic_exp004.yaml")
    analysis: dict[str, Any] = {}
    integrity: dict[str, Any] = {}
    written: list[str] = []
    cfg_val, cfg_a = cfg_of("val"), cfg_of("A")

    def gate(X):
        integrity[X["tag"]] = X["integrity"]
        print(f"[analysis] {X['tag']}: integrity passed={X['integrity'].get('passed')} | episodes={len(X['ep'])}")
        if not X["integrity"].get("passed") and not args.allow_incomplete:
            raise SystemExit(f"integrity failed for {X['tag']} (see {tp}_integrity.json; --allow-incomplete to continue)")

    try:
        if "data" in args.only:
            C = load("collect")
            gate(C)
            df, md = dataset_table(C, train_cfg)
            df.to_csv(f"{tp}_dataset.csv", index=False)
            Path(f"{tp}_dataset.md").write_text("## Critic data: synchronous s = 25 rollouts of the frozen policy (100 per task)\n\n" + md)
            analysis["data"] = df.to_dict("records")
        if "critic" in args.only:
            qdir, vdir = critic_dirs(cfg_val, cfg_a)
            df, md, raw = critic_table(qdir, vdir)
            df.to_csv(f"{tp}_critic.csv", index=False)
            Path(f"{tp}_critic.md").write_text(f"## Critic validation (held-out init states 42–49; Q: `{qdir}`, V control: `{vdir}`)\n\n" + md)
            written += fig_critic(fp, qdir, vdir)
            analysis["critic"] = df.to_dict("records")
        if "cand" in args.only:
            K = load("cand")
            gate(K)
            rows, md, summ = candidate_analysis(K)
            rows.to_csv(f"{tp}_candidates.csv", index=False)
            Path(f"{tp}_candidates.md").write_text("## Candidate-action test (validation init states; first chunk varied, base policy afterwards)\n\n" + md)
            written.append(fig_candidates(fp, rows))
            analysis["candidates"] = summ.to_dict("records")
        if "val" in args.only:
            V = load("val")
            gate(V)
            if "val-low" in CONFIGS and (REPO_ROOT / "configs/experiment" / f"{CONFIGS['val-low']}.yaml").exists():
                L = load("val-low")  # D27 extension: same validation episodes, smaller weights
                gate(L)
                V = {**V, "ep": pd.concat([V["ep"], L["ep"]], ignore_index=True), "tk": pd.concat([V["tk"], L["tk"]], ignore_index=True),
                     "arms": [*V["arms"], *L["arms"]], "weights": {**V["weights"], **L["weights"]}}  # fmt: skip
            df, md, sel = weight_sweep(V)
            df.to_csv(f"{tp}_val_weight_sweep.csv", index=False)
            Path(f"{tp}_val_weight_sweep.md").write_text("## Guidance-weight sweep (validation init states 42–49 × 2 = 16 episodes per task)\n\n" + md +
                                                         f"\nSelection: {json.dumps(sel)}\n")  # fmt: skip
            Path(f"{tp}_val_selection.json").write_text(json.dumps(sel, indent=2))
            written.append(fig_weight_sweep(fp, df, sel))
            analysis["val"] = {"sweep": df.to_dict("records"), "selection": sel}
        A = B = None
        if "A" in args.only:
            A = load("A")
            gate(A)
            md, out = test_section(A, "A", [("base_s25", "qgf_s25_wsel"), ("base_s25", "qgf_s25_w0")], load_exp002_reference())
            bench_dir, bench = latest_benchmark(cfg_a)
            if bench:
                _, lmd = latency_md(bench)
                md += f"\n## Controlled latency benchmark (`{bench_dir}`)\n\n" + lmd
                written.append(fig_latency(fp, bench).replace("fig6_latency_benchmark", "fig6_latency_benchmark"))
                out["latency_benchmark"] = {"run_dir": str(bench_dir), **bench}
            Path(f"{tp}_A_sync_qgf.md").write_text(md)
            analysis["A"] = out
        if "B" in args.only:
            B = load("B")
            gate(B)
            md, out = test_section(B, "B", [("naive_s25_d10", "naive_qgf_s25_d10")], None)
            Path(f"{tp}_B_async_qgf.md").write_text(md)
            analysis["B"] = out
        if A is not None or B is not None:
            written.append(fig_test(fp, A, B))
    finally:
        Path(f"{tp}_integrity.json").write_text(json.dumps(integrity, indent=2, default=str))
        Path(f"{tp}_analysis.json").write_text(json.dumps(analysis, indent=2, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o)))
    print(f"[analysis] tables -> {tp}_*; figures -> {written}")


if __name__ == "__main__":
    main()
