"""Analyse EXP008: official AGF reproduction, asset check, latency, integration check and guidance-region analysis.

Inputs ($QRTC_OUTPUT_ROOT/EXP008):
  official/<method>/<suite>_0/{results.json, metadata.json}   official evaluate.py runs (4 methods x 4 tasks x 50 episodes)
  asset_check/official_checkpoints.json                        scratch/verify_agf_assets.py (all 120 checkpoints loaded)
  integration/{official_reference.pt, adapter_vs_official.json} scratch/agf_record_reference.py + agf_compare_adapter.py
  latency/official_latency.json                                 scratch/agf_latency_benchmark.py (idle GPU)
  EXP007 trajectories (measured-latency asynchronous runs): start index of every later chunk
Episodes of different methods share the episode seed (env reset + initial noise) but, in the official LiberoEnv, not
necessarily the init state: it advances on every reset including the one after a success, so episode k uses init state
(k + successes before k) mod 50. Paired tests are therefore by episode index ("seed-paired"); the share of episode pairs
that also share the init state is reported.

Outputs: reports/tables/EXP008_*.{md,csv,json}, reports/figures/EXP008_fig1-3 (+ _data.csv)
Usage:  python -m qguided_rtc.analysis.agf_official_evaluation
"""

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import qguided_rtc
from qguided_rtc.analysis import metrics
from qguided_rtc.analysis.horizon_sweep import _md_table, holm, wilson
from qguided_rtc.analysis.plotting import INK, INK_2, METHOD_COLORS, errbar, save, style

REPO_ROOT = Path(qguided_rtc.__file__).resolve().parents[2]
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
METHODS = ["none", "qgf", "agf_m1", "agf_m4"]
LABEL = {"none": "Vanilla", "qgf": "QGF", "agf_m1": "AGF M=1", "agf_m4": "AGF M=4"}
COLOR = {"none": METHOD_COLORS[0], "qgf": METHOD_COLORS[1], "agf_m1": METHOD_COLORS[2], "agf_m4": "#f2a600"}
PAPER_SUITE_LEVEL = {  # AGF paper Table 2, suite-level calibration, SmolVLA LIBERO (means over all 10 tasks of a suite)
    "libero_goal": {"none": 76.6, "qgf": 80.6, "agf_m1": 80.2, "agf_m4": 81.0},
    "libero_object": {"none": 89.6, "qgf": 93.6, "agf_m1": 92.4, "agf_m4": 93.4},
    "libero_spatial": {"none": 71.6, "qgf": 73.0, "agf_m1": 72.2, "agf_m4": 74.6},
    "libero_10": {"none": 33.6, "qgf": 36.0, "agf_m1": 36.2, "agf_m4": 36.8},
}


def root() -> Path:
    return Path(os.environ["QRTC_OUTPUT_ROOT"]) / "EXP008"


def load_episodes() -> pd.DataFrame:
    rows = []
    for m in METHODS:
        for s in SUITES:
            d = root() / "official" / m / f"{s}_0"
            if not (d / "results.json").exists():
                continue
            res, meta = json.loads((d / "results.json").read_text()), json.loads((d / "metadata.json").read_text())
            succ = 0
            for k, ep in enumerate(res["tasks"]["0"]["episodes"]):
                q = [x.get("q_mean") for x in ep.get("q_logs", []) if x.get("q_mean") is not None]
                rows.append({"method": m, "suite": s, "episode": k, "seed": ep["seed"], "success": bool(ep["success"]), "steps": ep["steps"],
                             "init_state": (k + succ) % 50, "q_mean": float(np.mean(q)) if q else np.nan, "weight": meta["guidance_weight"],
                             "max_steps": res["max_steps"], "agf_dirty": meta["agf_repo"]["dirty"], "main_dirty": meta["main_repo"]["dirty"],
                             "agf_commit": meta["agf_repo"]["commit"][:7], "main_commit": meta["main_repo"]["commit"][:7]})  # fmt: skip
                succ += bool(ep["success"])
    return pd.DataFrame(rows)


def sr_table(ep: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in METHODS:
        for s in [*SUITES, "all"]:
            e = ep[ep["method"] == m] if s == "all" else ep[(ep["method"] == m) & (ep["suite"] == s)]
            if not len(e):
                continue
            k, n = int(e["success"].sum()), len(e)
            lo, hi = wilson(k, n)
            ok = e[e["success"]]
            rows.append({"method": m, "label": LABEL[m], "suite": s, "episodes": n, "successes": k, "success_rate": k / n, "ci_low": lo, "ci_high": hi,
                         "success_steps_mean": float(ok["steps"].mean()) if len(ok) else np.nan, "weight": e["weight"].iloc[0] if s != "all" else None,
                         "paper_suite_mean": PAPER_SUITE_LEVEL.get(s, {}).get(m)})  # fmt: skip
    return pd.DataFrame(rows)


def paired(ep: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import binomtest

    rows = []
    for b in ("qgf", "agf_m1", "agf_m4"):
        for s in [*SUITES, "all"]:
            x = ep[(ep["method"] == "none") & ((ep["suite"] == s) | (s == "all"))].set_index(["suite", "episode"])
            y = ep[(ep["method"] == b) & ((ep["suite"] == s) | (s == "all"))].set_index(["suite", "episode"])
            j = x.join(y, lsuffix="_a", rsuffix="_b", how="inner")
            up, down = int((~j["success_a"] & j["success_b"]).sum()), int((j["success_a"] & ~j["success_b"]).sum())
            p = binomtest(up, up + down, 0.5).pvalue if up + down else 1.0
            rows.append({"comparison": f"Vanilla -> {LABEL[b]}", "suite": s, "pairs": len(j), "sr_from": float(j["success_a"].mean()),
                         "sr_to": float(j["success_b"].mean()), "delta_pts": 100 * float(j["success_b"].mean() - j["success_a"].mean()),
                         "only_to": up, "only_from": down, "mcnemar_p": p, "same_init_state_share": float((j["init_state_a"] == j["init_state_b"]).mean())})  # fmt: skip
    out = pd.DataFrame(rows)
    out["mcnemar_p_holm"] = np.nan
    mask = out["suite"] == "all"
    out.loc[mask, "mcnemar_p_holm"] = holm(out.loc[mask, "mcnemar_p"].tolist())
    return out


def guidance_region() -> tuple[pd.DataFrame, pd.DataFrame]:
    import torch

    ref = torch.load(root() / "integration/official_reference.pt", map_location="cpu", weights_only=False)
    van = {c["suite"]: c["raw_action"].float() for c in ref["cases"] if c["mode"] == "none"}
    eff = []
    for c in ref["cases"]:
        if c["mode"] == "none":
            continue
        e = (c["raw_action"].float() - van[c["suite"]]).abs()[0].mean(dim=1).numpy()
        eff += [{"suite": c["suite"], "mode": c["mode"], "weight": c["weight"], "index": i, "abs_effect": float(v)} for i, v in enumerate(e)]
    starts = []
    for arm in ("naive_s50", "naive_s25", "naive_s10", "rtcid_s25", "rtcid_s10"):
        st = []
        for f in glob.glob(str(Path(os.environ["QRTC_OUTPUT_ROOT"]) / f"EXP007/libero/{arm}_action_budget/seed_42/run_*_main_*/trajectories/*/*.npz")):
            with np.load(f) as z:
                st += list(z["chunk_start_index"][1:].astype(int))
        st = np.array(st)
        starts.append({"arm": arm, "chunks": len(st), "start_index_ge_10": float((st >= 10).mean()) if len(st) else np.nan,
                       "guided_actions_executed_per_chunk": float(np.maximum(0, 10 - st).mean()) if len(st) else np.nan,
                       "start_index_min": int(st.min()) if len(st) else None, "start_index_max": int(st.max()) if len(st) else None})  # fmt: skip
    return pd.DataFrame(eff), pd.DataFrame(starts)


def figures(prefix: Path, sr: pd.DataFrame, lat: pd.DataFrame | None, eff: pd.DataFrame) -> list[str]:
    plt = style()
    out = []
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    w = 0.2
    for i, m in enumerate(METHODS):
        sub = sr[(sr["method"] == m) & (sr["suite"] != "all")].set_index("suite").reindex(SUITES)
        x = np.arange(len(SUITES)) + (i - 1.5) * w
        ax.bar(x, 100 * sub["success_rate"], width=w * 0.92, color=COLOR[m], label=LABEL[m], zorder=2)
        errbar(ax, x, 100 * sub["success_rate"], 100 * sub["ci_low"], 100 * sub["ci_high"])
        for xx, v in zip(x, 100 * sub["success_rate"], strict=True):
            ax.annotate(f"{v:.0f}", (xx, 2), ha="center", fontsize=6.5, color="white")
    ax.set_xticks(range(len(SUITES)), [metrics.SUITE_LABELS[s] + " task 0" for s in SUITES])
    ax.set_ylim(0, 105)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Official AGF reproduction: task 0 of each suite, 50 episodes, 95% Wilson CI", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=7)
    save(fig, prefix, "fig1_success", sr)
    plt.close(fig)
    out.append("fig1_success")
    if lat is not None and len(lat):
        fig, ax = plt.subplots(figsize=(6.0, 3.2))
        for j, s in enumerate(lat["suite"].unique()):
            sub = lat[lat["suite"] == s].set_index("mode").reindex(METHODS)
            x = np.arange(len(METHODS)) + (j - 0.5) * 0.36
            ax.bar(x, sub["mean_ms"], width=0.33, color=[COLOR[m] for m in METHODS], alpha=1.0 if j == 0 else 0.6, zorder=2,
                   label=metrics.SUITE_LABELS.get(s, s))  # fmt: skip
            ax.scatter(x, sub["p95_ms"], marker="_", s=120, color=INK, zorder=3)
            for xx, v in zip(x, sub["mean_ms"], strict=True):
                ax.annotate(f"{v:.0f}", (xx, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=6.5, color=INK)
        ax.set_xticks(range(len(METHODS)), [LABEL[m] for m in METHODS])
        ax.set_ylabel("Chunk generation latency (ms)")
        ax.set_title("Official sampler latency (V100, CUDA-synchronised; bar: mean, tick: p95; left Goal, right Long batch)", fontsize=8.5)
        save(fig, prefix, "fig2_latency", lat)
        plt.close(fig)
        out.append("fig2_latency")
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for (s, m), g in eff.groupby(["suite", "mode"]):
        ax.plot(g["index"], g["abs_effect"], linewidth=1.6, color=COLOR[m], linestyle="-" if s == "libero_goal" else (0, (3, 2)),
                label=f"{LABEL[m]} ({metrics.SUITE_LABELS.get(s, s)}, w {g['weight'].iloc[0]:g})")  # fmt: skip
    ax.axvspan(-0.5, 9.5, color="#f2a600", alpha=0.12, zorder=0)
    ax.axvline(10, color=INK_2, linewidth=1, linestyle=(0, (2, 2)))
    ax.annotate("guided region (critic horizon 10)", (0, ax.get_ylim()[1] * 0.92), fontsize=7, color=INK_2)
    ax.annotate("async start index d >= 10 (EXP007, V100)", (10.5, ax.get_ylim()[1] * 0.8), fontsize=7, color=INK_2)
    ax.set_xlabel("Chunk index")
    ax.set_ylabel("|guided - vanilla| (model space, mean of 7 dims)")
    ax.set_title("Where guidance changes the chunk (official sampler, first observation, same noise)", fontsize=9)
    ax.legend(loc="upper right", fontsize=6, ncol=1)
    save(fig, prefix, "fig3_guidance_region", eff)
    plt.close(fig)
    out.append("fig3_guidance_region")
    return out


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--reports-dir", type=Path, default=REPO_ROOT / "reports")
    args = cli.parse_args(argv)
    tables, figs = args.reports_dir / "tables", args.reports_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    tp, fp = tables / "EXP008", figs / "EXP008"
    ep = load_episodes()
    ep.to_csv(f"{tp}_episodes.csv", index=False)
    sr = sr_table(ep)
    sr.to_csv(f"{tp}_success.csv", index=False)
    pr = paired(ep)
    pr.to_csv(f"{tp}_paired.csv", index=False)
    lat_path = root() / "latency/official_latency.json"
    lat = pd.DataFrame(json.loads(lat_path.read_text())["rows"]) if lat_path.exists() else None
    if lat is not None:
        lat.to_csv(f"{tp}_latency.csv", index=False)
    eff, starts = guidance_region()
    eff.to_csv(f"{tp}_guidance_effect_by_index.csv", index=False)
    starts.to_csv(f"{tp}_async_start_index.csv", index=False)
    integ = json.loads((root() / "integration/adapter_vs_official.json").read_text())
    assets = json.loads((root() / "asset_check/official_checkpoints.json").read_text())
    f = metrics._fmt
    sr_md = _md_table(["Method", *[f"{metrics.SUITE_LABELS[s]} task 0 (w)" for s in SUITES], "All 4 tasks (95% CI)"],
                      [[LABEL[m], *[(lambda r: f"{r['successes']}/{r['episodes']} ({f(r['weight'], 'g')})")(sr[(sr.method == m) & (sr.suite == s)].iloc[0])
                                    if len(sr[(sr.method == m) & (sr.suite == s)]) else "–" for s in SUITES],
                        (lambda r: f"{100 * r['success_rate']:.1f} [{100 * r['ci_low']:.0f}, {100 * r['ci_high']:.0f}]")(sr[(sr.method == m) & (sr.suite == 'all')].iloc[0])
                        if len(sr[(sr.method == m) & (sr.suite == 'all')]) else "–"] for m in METHODS], ["l"] + ["r"] * 5)  # fmt: skip
    pr_md = _md_table(["Comparison", "Suite", "Pairs", "SR (from → to)", "Δ pts", "Only-to / only-from", "McNemar p", "Holm p (pooled)", "Same init state"],
                      [[r["comparison"], metrics.SUITE_LABELS.get(r["suite"], "All"), str(r["pairs"]), f"{100 * r['sr_from']:.0f} → {100 * r['sr_to']:.0f}",
                        f"{r['delta_pts']:+.0f}", f"{r['only_to']} / {r['only_from']}", f"{r['mcnemar_p']:.3f}", f(r["mcnemar_p_holm"], ".3f"),
                        f"{100 * r['same_init_state_share']:.0f} %"] for _, r in pr.iterrows()], ["l", "l"] + ["r"] * 7)  # fmt: skip
    int_md = _md_table(["Suite", "Mode", "w", "Component max |Δv|", "Component max |ΔQ|", "Chunk max |Δ|", "Guidance effect max", "Effect max |Δ|", "Effect cosine (indices 0-9)"],
                       [[c["suite"], c["mode"], f"{c['weight']:g}", f(c.get("component_max_abs_dv"), ".1e"), f(c.get("component_max_abs_dq"), ".1e"),
                         f"{c['chunk_max_abs_diff']:.4f}", f(c.get("effect_official_max"), ".4f"), f(c.get("effect_diff_max"), ".4f"),
                         f"{f(c.get('effect_cosine'), '.3f')} ({f(c.get('effect_first10_cosine'), '.3f')})"] for c in integ["cases"]], ["l", "l"] + ["r"] * 7)  # fmt: skip
    lat_md = (_md_table(["Batch", "Mode", "w", "Mean / median / p95 ms", "Overhead vs vanilla ms (per flow step)", "d = ceil(latency x 20)"],
                        [[r["suite"], r["mode"], f"{r['weight']:g}", f"{r['mean_ms']:.0f} / {r['median_ms']:.0f} / {r['p95_ms']:.0f}",
                          f"{r['overhead_ms']:+.1f} ({r['overhead_per_flow_step_ms']:+.2f})", str(r["d_steps_mean_latency"])] for _, r in lat.iterrows()],
                        ["l", "l"] + ["r"] * 4) if lat is not None else "TBD (latency benchmark not run)\n")  # fmt: skip
    st_md = _md_table(["EXP007 arm", "Later chunks", "Start index d >= 10", "Directly guided actions executed per chunk", "d range"],
                      [[r["arm"], str(r["chunks"]), f"{100 * r['start_index_ge_10']:.1f} %", f"{r['guided_actions_executed_per_chunk']:.2f}",
                        f"{r['start_index_min']}–{r['start_index_max']}"] for _, r in starts.iterrows()], ["l"] + ["r"] * 4)  # fmt: skip
    region = eff.assign(region=np.where(eff["index"] < 10, "0-9", np.where(eff["index"] < 20, "10-19", "20-49")))
    reg = region.groupby(["suite", "mode", "region"])["abs_effect"].mean().unstack()
    reg_share = eff[eff["index"] < 10].groupby(["suite", "mode"])["abs_effect"].sum() / eff.groupby(["suite", "mode"])["abs_effect"].sum()
    reg_md = _md_table(["Batch", "Mode", "Mean effect 0-9", "10-19", "20-49", "Share of total effect in 0-9"],
                       [[s, m, f"{reg.loc[(s, m), '0-9']:.4f}", f"{reg.loc[(s, m), '10-19']:.4f}", f"{reg.loc[(s, m), '20-49']:.4f}", f"{reg_share.loc[(s, m)]:.2f}"]
                        for s, m in reg.index], ["l", "l"] + ["r"] * 4)  # fmt: skip
    nrows = assets["rows"]
    asset_md = (f"{len(nrows)} tasks: critic, AGF M=1 and AGF M=4 each loaded strictly with the official loaders; problems: {assets['problems'] or 'none'}; "
                f"critic parameters {nrows[0]['critic_params']:,} (q + q_target), AGF {nrows[0]['m4']['params_total']:,} total / "
                f"{nrows[0]['m4']['params_trainable_excl_encoder']:,} excl. the frozen critic encoder; every AGF encoder equals its critic's "
                f"q_target member 0: {all(r['m1']['encoder_equals_critic_target0'] and r['m4']['encoder_equals_critic_target0'] for r in nrows)}.\n")
    prov = ep.groupby(["agf_commit", "agf_dirty", "main_commit", "main_dirty"]).size().reset_index(name="episodes")
    md = ("## Official reproduction (official evaluate.py --env libero, 50 episodes, 300 steps, s = 10, ideal sync)\n\n" + sr_md
          + "\nPaper (Table 2, suite-level, mean over all 10 tasks of the suite; not task 0): "
          + "; ".join(f"{metrics.SUITE_LABELS[s]} " + " / ".join(f"{PAPER_SUITE_LEVEL[s][m]}" for m in METHODS) for s in SUITES) + " (Vanilla / QGF / AGF M=1 / AGF M=4).\n"
          + "\n## Seed-paired outcomes (episode index; init state shared only while successes agree)\n\n" + pr_md
          + "\n## Latency (official sampler)\n\n" + lat_md
          + "\n## Asset check\n\n" + asset_md
          + "\n## Integration: adapter in our pipeline vs official sampler (identical batch and noise)\n\n" + int_md
          + "\nComponent = the official step inputs through our adapter (float32); chunk = HuggingFaceVLA through LeRobot v0.7.0 (ours) vs LeRobot "
          "0.5.2 (official), bf16 weights on both sides; effect = guided − vanilla chunk.\n"
          + "\n## Guidance region (official sampler, first observation)\n\n" + reg_md
          + "\n## Start index of later chunks in our asynchronous scheduler (EXP007, measured latency)\n\n" + st_md
          + "\n## Provenance\n\n" + _md_table(["AGF commit", "AGF dirty", "Main commit", "Main dirty", "Episodes"],
                                               [[r["agf_commit"], str(r["agf_dirty"]), r["main_commit"], str(r["main_dirty"]), str(r["episodes"])] for _, r in prov.iterrows()],
                                               ["l", "l", "l", "l", "r"]))  # fmt: skip
    Path(f"{tp}_results.md").write_text(md)
    written = figures(fp, sr, lat, eff)
    Path(f"{tp}_analysis.json").write_text(json.dumps({"success": sr.to_dict("records"), "paired": pr.to_dict("records"),
                                                       "latency": None if lat is None else lat.to_dict("records"),
                                                       "async_start_index": starts.to_dict("records"), "integration": integ}, indent=2, default=float))  # fmt: skip
    print(f"[analysis] EXP008 tables -> {tp}_*; figures -> {written}")


if __name__ == "__main__":
    main()
