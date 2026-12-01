"""Analyse EXP008: official AGF reproduction (4 tasks x 4 methods x 50 episodes), verification audit, latency, integration.

Inputs ($QRTC_OUTPUT_ROOT/EXP008, nothing is re-rolled):
  official/<method>/<suite>_0/{results.json, metadata.json, command.txt, videos/}   official evaluate.py runs
  asset_check/official_checkpoints.json            all 120 official checkpoints loaded with the official loaders
  asset_check/smolvla_checkpoint_comparison.json   scripts/evaluation/compare_smolvla_checkpoints.py
  integration/official_reference_4suites.pt        scripts/evaluation/record_agf_official_reference.py (AGF environment)
  integration/adapter_vs_official_4suites.json     scripts/evaluation/compare_agf_adapter_with_official.py
  latency/official_latency.json                    scripts/evaluation/benchmark_agf_official_latency.py (idle GPU)
  $QRTC_CHECKPOINT_ROOT/agf_official/metadata/MANIFEST.tsv, reports/tables/EXP002_episodes_all.csv, EXP007 trajectories

Pairing. Methods share the episode seed (initial noise, env seed) at every episode index, but the official LiberoEnv
advances its init-state index on every reset, including the reset it performs itself after a success: episode k starts
from init state (k + successes before k) mod 50. Two runs therefore share the init state only while their success
counts agree. Every paired statistic is reported twice: by episode index (all 50 pairs, "seed-paired", what the paper's
protocol yields with this code) and on the pairs that also share the init state ("strictly paired"). The init-state rule
is checked against the first frame of every raw video (`init_state_check`).

Outputs: reports/tables/EXP008_*.{md,csv,json}, reports/figures/EXP008_fig1-6 (+ _data.csv)
Usage:  python -m qguided_rtc.analysis.agf_official_evaluation
"""

import argparse
import glob
import itertools
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import qguided_rtc
from qguided_rtc.analysis import metrics
from qguided_rtc.analysis.horizon_sweep import _md_table, holm, mcnemar_exact
from qguided_rtc.analysis.plotting import INK, INK_2, METHOD_COLORS, errbar, save, style

REPO_ROOT = Path(qguided_rtc.__file__).resolve().parents[2]
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
METHODS = ["none", "qgf", "agf_m1", "agf_m4"]
LABEL = {"none": "Vanilla", "qgf": "QGF", "qgf_vmap": "QGF (vmap critic)", "agf_m1": "AGF M=1", "agf_m4": "AGF M=4"}
COLOR = {"none": METHOD_COLORS[0], "qgf": METHOD_COLORS[1], "qgf_vmap": METHOD_COLORS[1], "agf_m1": METHOD_COLORS[2], "agf_m4": "#f2a600"}
MARKER = {"none": "o", "qgf": "s", "agf_m1": "^", "agf_m4": "D"}
COMPARISONS = [("none", "qgf"), ("none", "agf_m1"), ("none", "agf_m4"), ("qgf", "agf_m4")]
PAPER_SUITE_LEVEL = {  # AGF paper Table 2, suite-level calibration, SmolVLA LIBERO (means over all 10 tasks of a suite)
    "libero_goal": {"none": 76.6, "qgf": 80.6, "agf_m1": 80.2, "agf_m4": 81.0},
    "libero_object": {"none": 89.6, "qgf": 93.6, "agf_m1": 92.4, "agf_m4": 93.4},
    "libero_spatial": {"none": 71.6, "qgf": 73.0, "agf_m1": 72.2, "agf_m4": 74.6},
    "libero_10": {"none": 33.6, "qgf": 36.0, "agf_m1": 36.2, "agf_m4": 36.8},
}
PAPER_GUIDANCE_STEP = {"speedup_vs_vectorised_qgf": 3.6, "agf_ms_fig4b": 0.65, "qgf_vmap_ms_fig4b": 2.31, "real_robot_agf_ms_per_flow_step": 1.12,
                       "real_robot_qgf_ms_per_flow_step": 3.12, "parameter_ratio": 7.0}  # fmt: skip
STEP_LIMITS = {  # env-step limits per suite: this run, the official code's other path, our EXP002-EXP007 benchmark config
    "official_libero_default": {s: 300 for s in SUITES},
    "official_libero_pro_table": {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520},
    "exp002_007": {"libero_spatial": 280, "libero_object": 280, "libero_goal": 300, "libero_10": 520},
}
F = metrics._fmt


def root() -> Path:
    return Path(os.environ["QRTC_OUTPUT_ROOT"]) / "EXP008"


def suite_label(s: str) -> str:
    return "All 4 tasks" if s == "all" else f"{metrics.SUITE_LABELS[s]} task 0"


# ---------------------------------------------------------------------------------------------- loading
def load_runs() -> dict:
    runs = {}
    for m in METHODS:
        for s in SUITES:
            d = root() / "official" / m / f"{s}_0"
            if (d / "results.json").exists():
                runs[(m, s)] = {"dir": d, "res": json.loads((d / "results.json").read_text()), "meta": json.loads((d / "metadata.json").read_text())}
    return runs


def load_episodes(runs: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, chunks = [], []
    for (m, s), r in runs.items():
        succ = 0
        for k, ep in enumerate(r["res"]["tasks"]["0"]["episodes"]):
            logs = ep.get("q_logs", [])
            norm = [x.get("qgf_norm_mean", x.get("agf_norm_mean")) for x in logs]
            q = [x["q_mean"] for x in logs if "q_mean" in x]
            rows.append({"method": m, "suite": s, "task_id": 0, "episode_index": k, "seed": ep["seed"], "success": bool(ep["success"]),
                         "n_steps": int(ep["steps"]), "init_state": (k + succ) % 50, "n_chunks_logged": len(logs),
                         "q_mean": float(np.mean(q)) if q else np.nan, "guidance_norm_mean": float(np.mean(norm)) if norm else np.nan,
                         "weight": r["meta"]["guidance_weight"], "max_steps": r["res"]["max_steps"]})  # fmt: skip
            chunks += [{"method": m, "suite": s, "episode_index": k, "env_step": x["env_step"], "guidance_norm": n, "q_mean": x.get("q_mean"),
                        "q_last": x.get("q_last")} for x, n in zip(logs, norm, strict=True)]  # fmt: skip
            succ += bool(ep["success"])
    return pd.DataFrame(rows), pd.DataFrame(chunks)


# ---------------------------------------------------------------------------------------------- integrity
def integrity(runs: dict, ep: pd.DataFrame) -> dict:
    cfg = yaml.safe_load((REPO_ROOT / "configs/external/exp008_agf_official.yaml").read_text())
    ck_root = Path(os.environ.get("QRTC_CHECKPOINT_ROOT", root().parents[1] / "checkpoints")) / "agf_official"
    manifest = pd.read_csv(ck_root / "metadata/MANIFEST.tsv", sep="\t").set_index("dest")["md5"].to_dict()
    checks: dict[str, bool] = {}
    detail: dict = {"runs": len(runs), "episodes": len(ep)}
    checks["all_16_runs_present"] = len(runs) == len(METHODS) * len(SUITES)
    checks["tasks_match_config"] = {(s, 0) for _, s in runs} == {tuple(t) for t in cfg["tasks"]} and cfg["methods"] == METHODS
    ok = {k: True for k in ("episodes_50", "seeds_0_49", "max_steps_300", "execute_10", "weights_match_table10_config", "mode_matches",
                            "checkpoint_md5_matches_manifest", "videos_50_and_match_outcomes", "failures_end_at_limit_successes_within",
                            "command_matches", "official_defaults_unchanged")}  # fmt: skip
    for (m, s), r in runs.items():
        res, meta, eps = r["res"], r["meta"], r["res"]["tasks"]["0"]["episodes"]
        ok["episodes_50"] &= res["n_episodes"] == cfg["n_episodes"] == len(eps) == 50
        ok["seeds_0_49"] &= [e["seed"] for e in eps] == list(range(50)) and res["seed"] == 0
        ok["max_steps_300"] &= res["max_steps"] == 300
        ok["execute_10"] &= res["n_action_steps"] == 10 and res["critic_horizon"] == 10
        w = None if m == "none" else cfg["weights"][m][s]
        used = None if m == "none" else res["qgf_weight"] if m == "qgf" else res["agf_weight"]
        ok["weights_match_table10_config"] &= used == w and meta["guidance_weight"] == w
        ok["mode_matches"] &= res["mode"] == ("agf" if m.startswith("agf") else m) and meta["mode"] == m and meta["suite"] == s
        ok["official_defaults_unchanged"] &= res["qgf_max_norm"] == 1.0 and res["agf_weight_schedule"] == "constant" and res["pretrained_path"] == "HuggingFaceVLA/smolvla_libero"
        crit = f"critics/smolvla_libero/{s}_0/qpilots_libero_q_step010000.pt"
        grad = f"agf/smolvla_libero/{s}_0/{m[-2:]}/ckpt_step_5000.pt"
        if m != "none":
            ok["checkpoint_md5_matches_manifest"] &= meta["critic_md5"] == manifest[crit] and str(meta["critic_ckpt"]).endswith(crit)
        if m.startswith("agf"):
            ok["checkpoint_md5_matches_manifest"] &= meta["gradnet_md5"] == manifest[grad] and str(meta["gradnet_ckpt"]).endswith(grad)
        videos = sorted(p.name for p in (r["dir"] / "videos").glob("*.mp4"))
        ok["videos_50_and_match_outcomes"] &= videos == sorted(f"task00_seed{e['seed']}_{'success' if e['success'] else 'fail'}.mp4" for e in eps)
        ok["failures_end_at_limit_successes_within"] &= all((e["steps"] <= 300) if e["success"] else (e["steps"] == 300) for e in eps)
        cmd = (r["dir"] / "command.txt").read_text()
        need = [f"--suite {s}", "--task_ids 0", "--n_episodes 50", "--save_video", f"--mode {'agf' if m.startswith('agf') else m}"]
        need += [] if m == "none" else [f"--{'agf' if m.startswith('agf') else 'qgf'}_weight {w}"]
        ok["command_matches"] &= all(x in cmd for x in need) and cmd.strip() == meta["command"] and "--max_steps" not in cmd and "--n_action_steps" not in cmd
    checks.update(ok)
    metas = [r["meta"] for r in runs.values()]
    agf_commits = sorted({x["agf_repo"]["commit"] for x in metas})
    main_commits = sorted({x["main_repo"]["commit"] for x in metas})
    checks["agf_repo_single_commit_clean"] = len(agf_commits) == 1 and not any(x["agf_repo"]["dirty"] for x in metas)
    checks["main_repo_clean_in_every_run"] = not any(x["main_repo"]["dirty"] for x in metas)
    checks["single_policy_snapshot_and_environment"] = len({x["pretrained"]["snapshot"] for x in metas}) == 1 and len({json.dumps(x["environment"], sort_keys=True) for x in metas}) == 1
    launcher = ["scripts/evaluation/run_agf_official.sh", "src/qguided_rtc/utils/egl.py"]
    changed, launcher_changed = [], []
    for a, b in itertools.combinations(main_commits, 2):
        changed += subprocess.run(["git", "-C", str(REPO_ROOT), "diff", "--name-only", a, b], capture_output=True, text=True, check=True).stdout.split()
        launcher_changed += subprocess.run(["git", "-C", str(REPO_ROOT), "diff", "--name-only", a, b, "--", *launcher], capture_output=True, text=True, check=True).stdout.split()
    checks["launcher_identical_across_main_commits"] = not launcher_changed
    prov = ep.merge(pd.DataFrame([{"method": m, "suite": s, "main_commit": r["meta"]["main_repo"]["commit"][:7], "agf_commit": r["meta"]["agf_repo"]["commit"][:7],
                                   "physical_gpu": r["meta"]["physical_gpu"], "start": r["meta"]["start_time"], "end": r["meta"]["end_time"]}
                                  for (m, s), r in runs.items()]), on=["method", "suite"])  # fmt: skip
    detail.update(agf_commits=agf_commits, main_commits=main_commits, files_changed_between_main_commits=sorted(set(changed)),
                  launcher_files=launcher, launcher_files_changed=sorted(set(launcher_changed)),
                  runs_by_main_commit=prov.groupby("main_commit")[["method", "suite"]].apply(lambda g: sorted({f"{m}/{s}" for m, s in zip(g["method"], g["suite"], strict=True)})).to_dict(),
                  policy_snapshot=metas[0]["pretrained"]["snapshot"], environment=metas[0]["environment"],
                  gpu_by_method={m: sorted({r["meta"]["physical_gpu"] for (mm, _), r in runs.items() if mm == m}) for m in METHODS},
                  first_start=min(x["start_time"] for x in metas), last_end=max(x["end_time"] for x in metas))  # fmt: skip
    return {"passed": all(checks.values()), "checks": checks, **detail}


def first_frame(path: Path) -> np.ndarray:
    import av

    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            return frame.to_ndarray(format="rgb24").astype(np.float32)
    raise ValueError(f"no frame in {path}")


def init_state_check(runs: dict, ep: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """First raw frame of every episode vs the init-state rule (mean absolute pixel difference, 0-255 scale)."""
    rows, cover = [], []
    for s in SUITES:
        frames = {}
        for m in METHODS:
            e = ep[(ep["method"] == m) & (ep["suite"] == s)]
            for _, x in e.iterrows():
                name = f"task00_seed{x['seed']}_{'success' if x['success'] else 'fail'}.mp4"
                frames[(m, int(x["episode_index"]))] = (first_frame(runs[(m, s)]["dir"] / "videos" / name), int(x["init_state"]))
            st = e["init_state"].to_numpy()
            cover.append({"suite": s, "method": m, "episodes": len(e), "distinct_init_states": int(len(set(st))), "init_states_repeated": int(len(st) - len(set(st))),
                          "init_states_never_visited": int(50 - len(set(st))), "resets": int(len(e) + e["success"].sum())})  # fmt: skip
        same, diff, cross = [], [], []
        for k in range(50):
            for a, b in itertools.combinations(METHODS, 2):
                d = float(np.abs(frames[(a, k)][0] - frames[(b, k)][0]).mean())
                (same if frames[(a, k)][1] == frames[(b, k)][1] else diff).append(d)
        by_state: dict = {}
        for key, (_, st) in frames.items():
            by_state.setdefault(st, []).append(key)
        for keys in by_state.values():
            cross += [float(np.abs(frames[x][0] - frames[y][0]).mean()) for x, y in itertools.combinations(keys, 2) if x[1] != y[1]]
        states = pd.DataFrame({m: ep[(ep["method"] == m) & (ep["suite"] == s)].sort_values("episode_index")["init_state"].to_numpy() for m in METHODS})
        rows.append({"suite": s, "same_episode_pairs_predicted_same": len(same), "same_max_diff": max(same) if same else np.nan,
                     "same_episode_pairs_predicted_different": len(diff), "different_min_diff": min(diff) if diff else np.nan,
                     "rule_separates_all_pairs": bool(same and diff and max(same) < min(diff)),
                     "other_episode_same_predicted_state_pairs": len(cross), "other_episode_same_state_max_diff": max(cross) if cross else np.nan,
                     "other_episode_same_state_min_diff": min(cross) if cross else np.nan,
                     "episodes_all_four_methods_share_init_state": int((states.nunique(axis=1) == 1).sum())})  # fmt: skip
    return pd.DataFrame(rows), pd.DataFrame(cover)


# ---------------------------------------------------------------------------------------------- success and pairs
def sr_table(ep: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in METHODS:
        for s in [*SUITES, "all"]:
            e = ep[ep["method"] == m] if s == "all" else ep[(ep["method"] == m) & (ep["suite"] == s)]
            if not len(e):
                continue
            k, n = int(e["success"].sum()), len(e)
            lo, hi = metrics.wilson(k, n)
            st = e[e["success"]]["n_steps"].to_numpy(float)
            st_lo, st_hi = metrics.cluster_bootstrap_mean(st, e[e["success"]]["suite"].to_numpy())
            rows.append({"method": m, "label": LABEL[m], "suite": s, "episodes": n, "successes": k, "success_rate": k / n, "ci_low": lo, "ci_high": hi,
                         "weight": e["weight"].iloc[0] if s != "all" else None, "success_step_mean": float(st.mean()) if k else np.nan,
                         "success_step_median": float(np.median(st)) if k else np.nan, "success_step_p95": metrics._q(st, 95),
                         "success_step_min": float(st.min()) if k else np.nan, "success_step_max": float(st.max()) if k else np.nan,
                         "success_step_ci95_low": st_lo, "success_step_ci95_high": st_hi, "episode_steps_mean": float(e["n_steps"].mean()),
                         "failures_at_step_limit": int((~e["success"] & (e["n_steps"] == e["max_steps"])).sum()),
                         "paper_suite_mean_10_tasks": PAPER_SUITE_LEVEL.get(s, {}).get(m)})  # fmt: skip
    out = pd.DataFrame(rows)
    base = out[out["method"] == "none"].set_index("suite")["success_rate"]
    out["delta_vs_vanilla_pts"] = 100 * (out["success_rate"] - out["suite"].map(base))
    return out


def _bootstrap_delta(j: pd.DataFrame, reps: int = 20_000, seed: int = 0) -> tuple[float, float]:
    """95% percentile CI of SR_to - SR_from (points), resampling episode pairs within each task (paired bootstrap)."""
    rng = np.random.default_rng(seed)
    boots = []
    for _, g in j.groupby(level="suite"):
        d = g["success_b"].to_numpy(float) - g["success_a"].to_numpy(float)
        boots.append(d[rng.integers(0, len(d), size=(reps, len(d)))].mean(axis=1))
    boot = 100 * np.mean(boots, axis=0)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def paired(ep: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for a, b in COMPARISONS:
        for s in [*SUITES, "all"]:
            x = ep[(ep["method"] == a) & ((ep["suite"] == s) | (s == "all"))].set_index(["suite", "episode_index"])
            y = ep[(ep["method"] == b) & ((ep["suite"] == s) | (s == "all"))].set_index(["suite", "episode_index"])
            j = x.join(y, lsuffix="_a", rsuffix="_b", how="inner")
            sa, sb = j["success_a"].astype(bool), j["success_b"].astype(bool)
            up, down = int((~sa & sb).sum()), int((sa & ~sb).sum())
            lo, hi = _bootstrap_delta(j)
            st = j[j["init_state_a"] == j["init_state_b"]]
            ta, tb = st["success_a"].astype(bool), st["success_b"].astype(bool)
            sup, sdown = int((~ta & tb).sum()), int((ta & ~tb).sum())
            rows.append({"comparison": f"{LABEL[a]} -> {LABEL[b]}", "from": a, "to": b, "suite": s, "level": "pooled" if s == "all" else "task", "pairs": len(j),
                         "both_success": int((sa & sb).sum()), "only_to": up, "only_from": down, "both_fail": int((~sa & ~sb).sum()),
                         "sr_from": float(sa.mean()), "sr_to": float(sb.mean()), "delta_pts": 100 * float(sb.mean() - sa.mean()),
                         "delta_ci95_low": lo, "delta_ci95_high": hi, "mcnemar_p": mcnemar_exact(up, down),
                         "strict_pairs": len(st), "strict_share": len(st) / len(j), "strict_both_success": int((ta & tb).sum()), "strict_only_to": sup,
                         "strict_only_from": sdown, "strict_both_fail": int((~ta & ~tb).sum()),
                         "strict_delta_pts": 100 * float(tb.mean() - ta.mean()) if len(st) else np.nan, "strict_mcnemar_p": mcnemar_exact(sup, sdown)})  # fmt: skip
    out = pd.DataFrame(rows)
    out["mcnemar_p_holm"] = np.nan  # Holm within each family: the pooled tests of all comparisons, and the task-level tests
    for level in ("pooled", "task"):
        mask = out["level"] == level
        out.loc[mask, "mcnemar_p_holm"] = holm(out.loc[mask, "mcnemar_p"].tolist())
    return out


def paired_steps(ep: pd.DataFrame) -> pd.DataFrame:
    """Success steps of episodes that succeed under both methods (shared metric), seed-paired and strictly paired."""
    frames = []
    for a, b in COMPARISONS:
        two = ep[ep["method"].isin([a, b])]
        wide = two.pivot_table(index=["suite", "episode_index"], columns="method", values="init_state", aggfunc="first")
        keep = wide[wide[a] == wide[b]].index
        strict = two.set_index(["suite", "episode_index"]).loc[keep].reset_index()
        for name, df in (("seed-paired", two), ("strictly paired", strict)):
            t = metrics.paired_success_steps(df, [a, b])
            frames.append(t[t["level"].isin(["overall", "task"])].assign(pairing=name))
    out = pd.concat(frames, ignore_index=True)
    out["suite"] = out["suite"].fillna("all")
    return out


def guidance_norms(chunks: pd.DataFrame, ep: pd.DataFrame) -> pd.DataFrame:
    rows = []
    w = ep.groupby(["method", "suite"])["weight"].first()
    for (m, s), g in chunks.groupby(["method", "suite"], sort=False):
        n = g["guidance_norm"].to_numpy(float)
        rows.append({"method": m, "suite": s, "weight": w[(m, s)], "chunks": len(n), "norm_mean": float(n.mean()), "norm_median": float(np.median(n)),
                     "norm_p95": float(np.percentile(n, 95)), "norm_max": float(n.max()), "weighted_norm_mean": float(w[(m, s)] * n.mean()),
                     "share_chunks_at_qgf_clip": float((n >= 0.999).mean()) if m == "qgf" else np.nan,
                     "q_mean": float(g["q_mean"].astype(float).mean()) if m == "qgf" else np.nan})  # fmt: skip
    return pd.DataFrame(rows)


def step_budget(ep: pd.DataFrame) -> pd.DataFrame:
    e2_path = REPO_ROOT / "reports/tables/EXP002_episodes_all.csv"
    e2 = pd.read_csv(e2_path) if e2_path.exists() else None
    rows = []
    for s in SUITES:
        e = ep[(ep["method"] == "none") & (ep["suite"] == s)]
        row = {"suite": s, "limit_this_run": 300, "limit_official_libero_pro_table": STEP_LIMITS["official_libero_pro_table"][s],
               "limit_exp002_007": STEP_LIMITS["exp002_007"][s], "vanilla_successes_of_50": int(e["success"].sum())}
        for name in ("official_libero_pro_table", "exp002_007"):
            lim = STEP_LIMITS[name][s]
            row[f"vanilla_successes_within_{name}_limit"] = int((e["success"] & (e["n_steps"] <= lim)).sum()) if lim <= 300 else None  # > 300 was not run
        ok = e[e["success"]]["n_steps"]
        row["vanilla_success_step_max"] = int(ok.max()) if len(ok) else None
        row["vanilla_successes_in_last_50_steps"] = int((ok > 250).sum())
        if e2 is not None:
            b = e2[(e2["method"] == "base_s10") & (e2["suite"] == s)]
            t0 = b[b["task_id"] == 0]
            row.update(exp002_base_s10_suite_sr=float(b["success"].mean()), exp002_base_s10_suite_sr_if_cut_at_300=float((b["success"].astype(bool) & (b["n_steps"] <= 300)).mean()),
                       exp002_base_s10_task0_successes_of_10=int(t0["success"].sum()), exp002_base_s10_task0_successes_by_300=int((t0["success"].astype(bool) & (t0["n_steps"] <= 300)).sum()))  # fmt: skip
        rows.append(row)
    return pd.DataFrame(rows)


def sr_by_step(ep: pd.DataFrame) -> pd.DataFrame:
    """Share of the 50 episodes that have succeeded by env step T (what a smaller step limit would have reported)."""
    rows = []
    for (m, s), e in ep.groupby(["method", "suite"], sort=False):
        st = np.sort(e[e["success"]]["n_steps"].to_numpy())
        rows += [{"method": m, "suite": s, "step": t, "success_rate": float(np.searchsorted(st, t, side="right") / len(e))} for t in range(0, 301, 5)]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- latency, integration
def latency_tables() -> tuple[pd.DataFrame | None, pd.DataFrame | None, dict | None]:
    path = root() / "latency/official_latency.json"
    if not path.exists():
        return None, None, None
    raw = json.loads(path.read_text())
    rows = []
    for r in raw["rows"]:
        g = r["guidance_step"] or {}
        rows.append({"suite": r["suite"], "mode": r["mode"], "weight": r["weight"], "n": r["n"], "chunk_mean_ms": r["mean_ms"], "chunk_median_ms": r["median_ms"],
                     "chunk_p95_ms": r["p95_ms"], "chunk_std_ms": r["std_ms"], "chunk_min_ms": r["min_ms"], "chunk_max_ms": r["max_ms"],
                     "round_mean_ms": "/".join(f"{x:.1f}" for x in r["round_mean_ms"]), "d_steps_mean": r["d_steps_mean_latency"], "d_steps_p95": r["d_steps_p95_latency"],
                     "overhead_ms": r["overhead_ms"], "overhead_median_ms": r["overhead_median_ms"], "overhead_per_flow_step_ms": r["overhead_per_flow_step_ms"],
                     "overhead_relative": r["overhead_relative"], "guidance_step_n": g.get("n"), "guidance_step_mean_ms": g.get("mean_ms"),
                     "guidance_step_median_ms": g.get("median_ms"), "guidance_step_p95_ms": g.get("p95_ms"),
                     "guidance_steps_x10_ms": 10 * g["mean_ms"] if g else 0.0, "denoise_step_mean_ms": r["denoise_step"]["mean_ms"],
                     "prefix_mean_ms": r["prefix"]["mean_ms"], "instrumented_chunk_mean_ms": r["instrumented_chunk"]["mean_ms"],
                     "peak_allocated_mb": r["peak_allocated_mb"], "allocated_before_mb": r["allocated_before_mb"], "peak_minus_before_mb": r["peak_minus_before_mb"],
                     "peak_reserved_mb": r["peak_reserved_mb"], "chunk_repeat_max_abs_diff": r["chunk_repeat_max_abs_diff"],
                     "chunk_vs_reference_max_abs_diff": r["chunk_vs_reference_max_abs_diff"], "critic_params": r["params"]["critic_target_ensemble"],
                     "guidance_net_params": r["params"]["guidance_net_total"], "guidance_net_params_excl_encoder": r["params"]["guidance_net_excl_encoder"]})  # fmt: skip
    lat = pd.DataFrame(rows)
    num = ["chunk_mean_ms", "chunk_median_ms", "chunk_p95_ms", "overhead_ms", "overhead_median_ms", "overhead_per_flow_step_ms", "overhead_relative",
           "guidance_step_mean_ms", "guidance_step_median_ms", "guidance_step_p95_ms", "guidance_steps_x10_ms", "denoise_step_mean_ms", "prefix_mean_ms",
           "peak_allocated_mb", "allocated_before_mb", "peak_minus_before_mb"]  # fmt: skip
    mode = lat.groupby("mode", sort=False)[num].mean().reset_index()  # mean over the four batches (one per suite)
    mode["chunk_p95_ms_max"] = lat.groupby("mode", sort=False)["chunk_p95_ms"].max().to_numpy()
    mode["d_steps_mean"] = np.ceil(mode["chunk_mean_ms"] * 20 / 1e3 - 1e-9).astype(int)
    mode["critic_params"] = lat.groupby("mode", sort=False)["critic_params"].first().to_numpy()
    mode["guidance_net_params"] = lat.groupby("mode", sort=False)["guidance_net_params"].first().to_numpy()
    ref = mode.set_index("mode")
    for target in ("agf_m1", "agf_m4"):
        mode[f"guidance_step_ratio_vs_{target}"] = mode["guidance_step_mean_ms"] / ref.loc[target, "guidance_step_mean_ms"]
        mode[f"chunk_ratio_vs_{target}"] = mode["chunk_mean_ms"] / ref.loc[target, "chunk_mean_ms"]
    mode["chunk_ratio_vs_vanilla"] = mode["chunk_mean_ms"] / ref.loc["none", "chunk_mean_ms"]
    return lat, mode, raw


def guidance_region() -> tuple[pd.DataFrame, pd.DataFrame]:
    import torch

    path = root() / "integration/official_reference_4suites.pt"
    ref = torch.load(path if path.exists() else root() / "integration/official_reference.pt", map_location="cpu", weights_only=False)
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


def first_chunk_check(runs: dict) -> pd.DataFrame | None:
    """Episode 0's first-chunk guidance log of every guided rollout (one GPU per method) vs the reference recorded later on a single GPU."""
    import torch

    path = root() / "integration/official_reference_4suites.pt"
    if not path.exists():
        return None
    ref = torch.load(path, map_location="cpu", weights_only=False)
    rows = []
    for c in ref["cases"]:
        if c["mode"] == "none" or (c["mode"], c["suite"]) not in runs:
            continue
        r = runs[(c["mode"], c["suite"])]
        log = r["res"]["tasks"]["0"]["episodes"][0]["q_logs"][0]
        keys = sorted(c["info"])
        rows.append({"method": c["mode"], "suite": c["suite"], "rollout_gpu": r["meta"]["physical_gpu"], "values_compared": ", ".join(keys),
                     "max_abs_diff": max(abs(log[k] - c["info"][k]) for k in keys), "identical": all(log[k] == c["info"][k] for k in keys)})  # fmt: skip
    return pd.DataFrame(rows)


def load_json(rel: str) -> dict | None:
    path = root() / rel
    return json.loads(path.read_text()) if path.exists() else None


# ---------------------------------------------------------------------------------------------- figures
def figures(prefix: Path, sr, pr, lat_mode, sr_step, eff, limits) -> list[str]:
    plt = style()
    out = []
    groups = [*SUITES, "all"]
    fig, ax = plt.subplots(figsize=(8.2, 3.6))  # fig 1: success per task and pooled
    w = 0.19
    for i, m in enumerate(METHODS):
        sub = sr[sr["method"] == m].set_index("suite").reindex(groups)
        x = np.arange(len(groups)) + (i - 1.5) * w
        ax.bar(x, 100 * sub["success_rate"], width=w * 0.88, color=COLOR[m], label=LABEL[m], zorder=2)
        errbar(ax, x, 100 * sub["success_rate"], 100 * sub["ci_low"], 100 * sub["ci_high"])
        for xx, v, hi in zip(x, 100 * sub["success_rate"], 100 * sub["ci_high"], strict=True):
            ax.annotate(f"{v:.0f}", (xx, hi), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6.5, color=INK)
    ax.axvline(len(SUITES) - 0.5, color=INK_2, linewidth=0.8, linestyle=(0, (2, 2)))
    ax.set_xticks(range(len(groups)), [suite_label(s) + ("\n(n = 200)" if s == "all" else "\n(n = 50)") for s in groups])
    ax.set_ylim(0, 112)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Official AGF reproduction: task 0 of each suite, 300-step limit, 95% Wilson CI", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=8)
    save(fig, prefix, "fig1_success", sr)
    plt.close(fig)
    out.append("fig1_success")

    comps = [c for c in COMPARISONS if c[0] == "none"]  # fig 2: discordant pairs against Vanilla
    fig, axes = plt.subplots(1, len(comps), figsize=(9.0, 3.0), sharey=True)
    lim = max(pr["only_to"].max(), pr["only_from"].max()) + 4
    right = lim + 20  # room for the p-value column
    for ax, (a, b) in zip(axes, comps, strict=True):
        sub = pr[(pr["from"] == a) & (pr["to"] == b)].set_index("suite").reindex(groups)
        y = np.arange(len(groups))[::-1]
        ax.barh(y, sub["only_to"], height=0.6, color=COLOR[b], zorder=2, label="guided succeeds, Vanilla fails")
        ax.barh(y, -sub["only_from"], height=0.6, color="#b0b0b0", zorder=2, label="Vanilla succeeds, guided fails")
        for yy, (_, r) in zip(y, sub.iterrows(), strict=True):
            ax.annotate(f"{int(r['only_to'])}", (r["only_to"], yy), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK)
            ax.annotate(f"{int(r['only_from'])}", (-r["only_from"], yy), xytext=(-3, 0), textcoords="offset points", va="center", ha="right", fontsize=7.5, color=INK)
            ax.annotate(f"p = {r['mcnemar_p']:.2f}", (right - 0.5, yy), ha="right", va="center", fontsize=7, color=INK_2)
        ax.axvline(0, color=INK_2, linewidth=0.8)
        ax.set_xlim(-lim, right)
        ax.set_yticks(y, [suite_label(s) for s in groups])
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"Vanilla vs {LABEL[b]}", fontsize=9)
        ticks = [t for t in range(-30, 31, 10) if abs(t) <= lim]
        ax.set_xticks(ticks, [f"{abs(t)}" for t in ticks])
    handles = [plt.Rectangle((0, 0), 1, 1, color=INK_2), plt.Rectangle((0, 0), 1, 1, color="#b0b0b0")]
    fig.supxlabel("Discordant episode pairs at the same episode index (same seed)", fontsize=8.5, y=-0.03)
    fig.legend(handles, ["right of 0: guided succeeds, Vanilla fails (method colour)", "left of 0: Vanilla succeeds, guided fails"], loc="lower center", ncol=2,
               fontsize=7.5, bbox_to_anchor=(0.5, -0.17))  # fmt: skip
    fig.suptitle("Paired outcome changes against Vanilla (exact McNemar p, unadjusted)", fontsize=9.5, y=1.02)
    save(fig, prefix, "fig2_paired_transitions", pr)
    plt.close(fig)
    out.append("fig2_paired_transitions")

    if lat_mode is not None:  # fig 3: two separate measures, two panels, one axis each
        order = ["none", "qgf", "qgf_vmap", "agf_m1", "agf_m4"]
        lm = lat_mode.set_index("mode").reindex(order)
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 3.4))
        x = np.arange(len(order))
        a1.bar(x, lm["chunk_mean_ms"], width=0.62, color=[COLOR[m] for m in order], hatch=["", "", "///", "", ""], edgecolor="white", linewidth=0.5, zorder=2)
        a1.scatter(x, lm["chunk_p95_ms_max"], marker="_", s=160, color=INK, zorder=3, label="p95 (largest of the four batches)")
        for xx, v, o, top in zip(x, lm["chunk_mean_ms"], lm["overhead_ms"], lm["chunk_p95_ms_max"], strict=True):
            a1.annotate(f"{v:.0f}" + ("" if abs(o) < 1e-9 else f"\n({o:+.0f})"), (xx, max(v, top)), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7, color=INK)
        a1.set_xticks(x, ["Vanilla", "QGF\n(released)", "QGF\n(vmap critic)", "AGF M=1", "AGF M=4"], fontsize=7.5)
        a1.set_ylim(0, lm["chunk_p95_ms_max"].max() * 1.3)
        a1.set_ylabel("Chunk generation latency (ms)")
        a1.set_title("Whole chunk: prefix + 10 flow steps (overhead vs Vanilla)", fontsize=8.5)
        a1.legend(loc="upper left", fontsize=7)
        g = lm.loc[order[1:]]
        xg = np.arange(len(g))
        a2.bar(xg, g["guidance_step_mean_ms"], width=0.62, color=[COLOR[m] for m in g.index], hatch=["", "///", "", ""], edgecolor="white", linewidth=0.5, zorder=2)
        a2.scatter(xg, g["guidance_step_p95_ms"], marker="_", s=160, color=INK, zorder=3, label="p95 (mean of the four batches)")
        for xx, v, r, top in zip(xg, g["guidance_step_mean_ms"], g["guidance_step_ratio_vs_agf_m4"], g["guidance_step_p95_ms"], strict=True):
            a2.annotate(f"{v:.2f} ms\n{r:.1f}x AGF M=4", (xx, max(v, top)), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7, color=INK)
        a2.set_xticks(xg, ["QGF\n(released)", "QGF\n(vmap critic)", "AGF M=1", "AGF M=4"], fontsize=7.5)
        a2.set_ylim(0, g["guidance_step_p95_ms"].max() * 1.35)
        a2.set_ylabel("Latency of one guidance step (ms)")
        a2.set_title("One guidance step only (not the chunk)", fontsize=8.5)
        a2.legend(loc="upper right", fontsize=7)
        fig.suptitle("Official sampler latency on one Tesla V100, batch 1, same batch and noise for every mode (mean of four task batches)", fontsize=9, y=1.02)
        save(fig, prefix, "fig3_latency", lat_mode)
        plt.close(fig)
        out.append("fig3_latency")

        fig, ax = plt.subplots(figsize=(5.6, 3.6))  # fig 4: success vs chunk latency
        pooled = sr[sr["suite"] == "all"].set_index("method")
        data = []
        for m in METHODS:
            xv, yv = lm.loc[m, "chunk_mean_ms"], 100 * pooled.loc[m, "success_rate"]
            ax.errorbar([xv], [yv], yerr=[[yv - 100 * pooled.loc[m, "ci_low"]], [100 * pooled.loc[m, "ci_high"] - yv]], fmt="none", ecolor=INK_2, elinewidth=1, capsize=3, zorder=2)
            ax.scatter([xv], [yv], s=70, marker=MARKER[m], color=COLOR[m], edgecolor="white", linewidth=1.2, zorder=3)
            dx, dy, ha = {"none": (-10, -4, "right"), "qgf": (10, -4, "left"), "agf_m1": (10, -30, "left"), "agf_m4": (10, 22, "left")}[m]
            ax.annotate(f"{LABEL[m]}\n{yv:.1f} % · {xv:.0f} ms", (xv, yv), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color=INK, ha=ha)
            data.append({"method": m, "chunk_mean_ms": xv, "success_rate_4_tasks": yv, "ci_low": 100 * pooled.loc[m, "ci_low"], "ci_high": 100 * pooled.loc[m, "ci_high"]})
        ax.set_xlim(lm.loc[METHODS, "chunk_mean_ms"].min() - 120, lm.loc[METHODS, "chunk_mean_ms"].max() + 110)
        ax.set_ylim(50, 76)
        ax.set_xlabel("Chunk generation latency on a V100 (ms, mean)")
        ax.set_ylabel("Success rate, 4 tasks x 50 episodes (%)")
        ax.set_title("Success vs latency (95% Wilson CI; latency from the separate benchmark)", fontsize=8.5)
        save(fig, prefix, "fig4_success_vs_latency", pd.DataFrame(data))
        plt.close(fig)
        out.append("fig4_success_vs_latency")

    fig, axes = plt.subplots(1, 4, figsize=(11.0, 3.0), sharey=True)  # fig 5: success by step budget
    for ax, s in zip(axes, SUITES, strict=True):
        ends = {}
        for m in METHODS:
            g = sr_step[(sr_step["method"] == m) & (sr_step["suite"] == s)]
            ax.plot(g["step"], 100 * g["success_rate"], color=COLOR[m], linewidth=1.8, label=LABEL[m])
            ends[m] = 100 * g["success_rate"].iloc[-1]
        order = sorted(METHODS, key=lambda m: ends[m])  # direct labels at the right edge, spread so they do not collide
        pos = [ends[order[0]]]
        for m in order[1:]:
            pos.append(max(ends[m], pos[-1] + 6.5))
        shift = min(0.0, 103 - pos[-1])
        for m, y in zip(order, pos, strict=True):
            ax.annotate(f"{LABEL[m]} {ends[m]:.0f}", (300, ends[m]), xytext=(330, y + shift), fontsize=6.5, color=INK, va="center",
                        arrowprops={"arrowstyle": "-", "color": COLOR[m], "linewidth": 1.0, "shrinkA": 0, "shrinkB": 3})  # fmt: skip
        for lim in sorted({v[s] for v in limits.values() if v[s] < 300}):
            ax.axvline(lim, color=INK_2, linewidth=0.8, linestyle=(0, (2, 2)))
            ax.annotate(f"{lim}", (lim, 2), xytext=(-2, 0), textcoords="offset points", ha="right", fontsize=6.5, color=INK_2)
        ax.set_title(f"{metrics.SUITE_LABELS[s]} task 0" + (" (usual limit 520: not run)" if s == "libero_10" else ""), fontsize=8.5)
        ax.set_xlim(0, 440)
        ax.set_xticks([0, 100, 200, 300])
        ax.set_xlabel("Env-step budget T")
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("Episodes succeeded by step T (%)")
    axes[3].legend(loc="upper left", fontsize=7)
    fig.suptitle("Success as a function of the step budget (recorded 300-step rollouts; dashed: step limits used elsewhere)", fontsize=9, y=1.03)
    save(fig, prefix, "fig5_success_by_step_budget", sr_step)
    plt.close(fig)
    out.append("fig5_success_by_step_budget")

    suites = [s for s in SUITES if s in set(eff["suite"])]  # fig 6: where guidance changes the chunk
    fig, axes = plt.subplots(1, len(suites), figsize=(2.7 * len(suites), 2.8), sharey=True, squeeze=False)
    for ax, s in zip(axes[0], suites, strict=True):
        for m in METHODS[1:]:
            g = eff[(eff["suite"] == s) & (eff["mode"] == m)]
            ax.plot(g["index"], g["abs_effect"], linewidth=1.6, color=COLOR[m], label=f"{LABEL[m]}")
        ax.axvspan(-0.5, 9.5, color="#f2a600", alpha=0.10, zorder=0)
        ax.axvline(9.5, color=INK_2, linewidth=0.8, linestyle=(0, (2, 2)))
        ax.set_title(f"{metrics.SUITE_LABELS[s]} task 0", fontsize=8.5)
        ax.set_xlabel("Chunk index")
    axes[0][0].set_ylabel("|guided - vanilla| (model space)")
    axes[0][0].legend(loc="upper right", fontsize=6.5)
    fig.suptitle("Where guidance changes the 50-action chunk (official sampler, first observation, same noise; shaded: guided indices 0-9)", fontsize=9, y=1.03)
    save(fig, prefix, "fig6_guidance_region", eff)
    plt.close(fig)
    out.append("fig6_guidance_region")
    return out


# ---------------------------------------------------------------------------------------------- report
def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--reports-dir", type=Path, default=REPO_ROOT / "reports")
    args = cli.parse_args(argv)
    tables, figs = args.reports_dir / "tables", args.reports_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    tp, fp = tables / "EXP008", figs / "EXP008"
    runs = load_runs()
    ep, chunks = load_episodes(runs)
    integ = integrity(runs, ep)
    Path(f"{tp}_integrity.json").write_text(json.dumps(integ, indent=2, default=str))
    if not integ["passed"]:
        raise SystemExit(f"[analysis] EXP008 integrity gate failed: {[k for k, v in integ['checks'].items() if not v]}")
    init, cover = init_state_check(runs, ep)
    sr, pr, ps, gn, sb, srs = sr_table(ep), paired(ep), paired_steps(ep), guidance_norms(chunks, ep), step_budget(ep), sr_by_step(ep)
    lat, lat_mode, lat_raw = latency_tables()
    eff, starts = guidance_region()
    fc = first_chunk_check(runs)
    adapter = load_json("integration/adapter_vs_official_4suites.json") or load_json("integration/adapter_vs_official.json")
    assets, ckpt = load_json("asset_check/official_checkpoints.json"), load_json("asset_check/smolvla_checkpoint_comparison.json")
    for name, df in (("episodes", ep), ("success", sr), ("paired", pr), ("paired_success_steps", ps), ("guidance_norms", gn), ("step_budget", sb),
                     ("init_state_check", init), ("init_state_coverage", cover), ("guidance_effect_by_index", eff), ("async_start_index", starts),
                     ("latency", lat), ("latency_by_mode", lat_mode), ("first_chunk_cross_gpu", fc)):  # fmt: skip
        if df is not None:
            df.to_csv(f"{tp}_{name}.csv", index=False, na_rep="N/A")
    paper = pd.DataFrame([{"suite": s, "method": m, "paper_suite_mean_10_tasks_pct": PAPER_SUITE_LEVEL[s][m],
                           "paper_delta_vs_base_pts": PAPER_SUITE_LEVEL[s][m] - PAPER_SUITE_LEVEL[s]["none"],
                           **(lambda r: {"ours_task0_pct": 100 * r["success_rate"], "ours_ci_low": 100 * r["ci_low"], "ours_ci_high": 100 * r["ci_high"],
                                         "ours_delta_vs_vanilla_pts": r["delta_vs_vanilla_pts"]})(sr[(sr.method == m) & (sr.suite == s)].iloc[0])}
                          for s in SUITES for m in METHODS])  # fmt: skip
    paper.to_csv(f"{tp}_paper_comparison.csv", index=False)

    def cell(m, s):
        r = sr[(sr.method == m) & (sr.suite == s)].iloc[0]
        return f"{r['successes']}/{r['episodes']} = {100 * r['success_rate']:.0f} %" + (f" (w {F(r['weight'], 'g')})" if m != "none" and s != "all" else "")

    sr_md = _md_table(["Method", *[suite_label(s) for s in SUITES], "All 4 tasks", "95% CI (all)", "Δ vs Vanilla (all)"],
                      [[LABEL[m], *[cell(m, s) for s in SUITES], cell(m, "all"),
                        (lambda r: f"[{100 * r['ci_low']:.1f}, {100 * r['ci_high']:.1f}]")(sr[(sr.method == m) & (sr.suite == "all")].iloc[0]),
                        (lambda r: "–" if m == "none" else f"{r['delta_vs_vanilla_pts']:+.1f} pts")(sr[(sr.method == m) & (sr.suite == "all")].iloc[0])] for m in METHODS],
                      ["l"] + ["r"] * 7)  # fmt: skip
    ci_md = _md_table(["Method", *[suite_label(s) for s in SUITES]],
                      [[LABEL[m], *[(lambda r: f"{100 * r['success_rate']:.0f} [{100 * r['ci_low']:.0f}, {100 * r['ci_high']:.0f}]")(sr[(sr.method == m) & (sr.suite == s)].iloc[0])
                                    for s in SUITES]] for m in METHODS], ["l"] + ["r"] * 4)  # fmt: skip
    pr_md = _md_table(["Comparison", "Task", "Pairs", "SR from → to", "Δ pts [95% CI]", "Both S / only-to / only-from / both F", "McNemar p", "Holm p", "Strictly paired", "Strict only-to / only-from", "Strict Δ pts", "Strict p"],
                      [[r["comparison"], suite_label(r["suite"]), str(r["pairs"]), f"{100 * r['sr_from']:.1f} → {100 * r['sr_to']:.1f}",
                        f"{r['delta_pts']:+.1f} [{r['delta_ci95_low']:+.1f}, {r['delta_ci95_high']:+.1f}]",
                        f"{r['both_success']} / {r['only_to']} / {r['only_from']} / {r['both_fail']}", f"{r['mcnemar_p']:.3f}", f"{r['mcnemar_p_holm']:.3f}",
                        f"{r['strict_pairs']} ({100 * r['strict_share']:.0f} %)", f"{r['strict_only_to']} / {r['strict_only_from']}", F(r["strict_delta_pts"], "+.1f"),
                        f"{r['strict_mcnemar_p']:.3f}"] for _, r in pr.iterrows()], ["l", "l"] + ["r"] * 10)  # fmt: skip
    st_md = _md_table(["Method", *[f"{suite_label(s)}: mean / median / p95 (n)" for s in [*SUITES, "all"]]],
                      [[LABEL[m], *[(lambda r: f"{F(r['success_step_mean'], '.0f')} / {F(r['success_step_median'], '.0f')} / {F(r['success_step_p95'], '.0f')} ({r['successes']})")(
                          sr[(sr.method == m) & (sr.suite == s)].iloc[0]) for s in [*SUITES, "all"]]] for m in METHODS], ["l"] + ["r"] * 5)  # fmt: skip
    ps_o = ps[ps["level"] == "overall"]
    ps_md = _md_table(["Comparison", "Pairing", "Both succeed", "Steps from → to (mean)", "Δ mean [95% CI]", "Δ median", "Faster / slower / equal", "Wilcoxon p"],
                      [[f"{LABEL[r['from']]} -> {LABEL[r['to']]}", r["pairing"], str(r["common_success_n"]), f"{F(r['steps_from_mean'], '.1f')} → {F(r['steps_to_mean'], '.1f')}",
                        f"{F(r['diff_mean'], '+.1f')} [{F(r['diff_ci95_low'], '+.1f')}, {F(r['diff_ci95_high'], '+.1f')}]", F(r["diff_median"], "+.1f"),
                        f"{r['to_faster_n']} / {r['to_slower_n']} / {r['equal_n']}", F(r["wilcoxon_p"], ".3f")] for _, r in ps_o.iterrows()], ["l", "l"] + ["r"] * 6)  # fmt: skip
    init_md = _md_table(["Task", "Same-episode pairs, rule says same state (max first-frame diff)", "rule says different state (min diff)", "Rule separates all pairs",
                         "Other-episode pairs with the same predicted state (min – max diff)", "Episodes shared by all four methods"],
                        [[suite_label(r["suite"]), f"{r['same_episode_pairs_predicted_same']} ({r['same_max_diff']:.2f})",
                          f"{r['same_episode_pairs_predicted_different']} ({r['different_min_diff']:.2f})", str(r["rule_separates_all_pairs"]),
                          f"{r['other_episode_same_predicted_state_pairs']} ({r['other_episode_same_state_min_diff']:.2f} – {r['other_episode_same_state_max_diff']:.2f})",
                          f"{r['episodes_all_four_methods_share_init_state']} / 50"] for _, r in init.iterrows()], ["l"] + ["r"] * 5)  # fmt: skip
    cov = cover.pivot(index="method", columns="suite", values="distinct_init_states").reindex(METHODS)[SUITES]
    cov_md = _md_table(["Method", *[f"{suite_label(s)}: distinct init states of 50" for s in SUITES]], [[LABEL[m], *[str(int(cov.loc[m, s])) for s in SUITES]] for m in METHODS], ["l"] + ["r"] * 4)
    gn_md = _md_table(["Method", "Task", "w", "Chunks", "Guidance norm mean / median / p95 / max", "w x mean norm", "Chunks at the QGF clip (norm = 1)"],
                      [[LABEL[r["method"]], suite_label(r["suite"]), F(r["weight"], "g"), str(r["chunks"]),
                        f"{r['norm_mean']:.3f} / {r['norm_median']:.3f} / {r['norm_p95']:.3f} / {r['norm_max']:.3f}", f"{r['weighted_norm_mean']:.3f}",
                        F(None if pd.isna(r["share_chunks_at_qgf_clip"]) else 100 * r["share_chunks_at_qgf_clip"], ".1f") + (" %" if r["method"] == "qgf" else "")]
                       for _, r in gn.iterrows()], ["l", "l"] + ["r"] * 5)  # fmt: skip
    sb_md = _md_table(["Task", "Limit: this run / official LIBERO-PRO table / EXP002-007", "Vanilla successes of 50", "… within the LIBERO-PRO-table limit", "… within the EXP002-007 limit",
                       "Latest success step", "Successes after step 250", "EXP002 base_s10 suite SR (own limit → cut at 300)", "EXP002 base_s10 task 0 (of 10, own limit → by 300)"],
                      [[suite_label(r["suite"]), f"{r['limit_this_run']} / {r['limit_official_libero_pro_table']} / {r['limit_exp002_007']}", str(r["vanilla_successes_of_50"]),
                        F(r["vanilla_successes_within_official_libero_pro_table_limit"], ".0f") if pd.notna(r["vanilla_successes_within_official_libero_pro_table_limit"]) else "not run (> 300)",
                        F(r["vanilla_successes_within_exp002_007_limit"], ".0f") if pd.notna(r["vanilla_successes_within_exp002_007_limit"]) else "not run (> 300)",
                        F(r["vanilla_success_step_max"], ".0f"), str(r["vanilla_successes_in_last_50_steps"]),
                        f"{100 * r['exp002_base_s10_suite_sr']:.1f} → {100 * r['exp002_base_s10_suite_sr_if_cut_at_300']:.1f}" if "exp002_base_s10_suite_sr" in r else "N/A",
                        f"{r['exp002_base_s10_task0_successes_of_10']} → {r['exp002_base_s10_task0_successes_by_300']}" if "exp002_base_s10_suite_sr" in r else "N/A"]
                       for _, r in sb.iterrows()], ["l"] + ["r"] * 8)  # fmt: skip
    paper_md = _md_table(["Suite", "Method", "Paper: mean of 10 tasks (Δ vs Base)", "Here: task 0 only [95% CI] (Δ vs Vanilla)"],
                         [[metrics.SUITE_LABELS[r["suite"]], LABEL[r["method"]], f"{r['paper_suite_mean_10_tasks_pct']:.1f} ({r['paper_delta_vs_base_pts']:+.1f})",
                           f"{r['ours_task0_pct']:.0f} [{r['ours_ci_low']:.0f}, {r['ours_ci_high']:.0f}] ({r['ours_delta_vs_vanilla_pts']:+.0f})"] for _, r in paper.iterrows()],
                         ["l", "l", "r", "r"])  # fmt: skip
    if lat is not None:
        lat_md = _md_table(["Mode", "Chunk mean / median / p95 ms", "d = ceil(mean x 20 Hz)", "Overhead vs Vanilla: ms per chunk (%), per flow step", "One guidance step: mean / median / p95 ms",
                            "10 guidance steps ms", "Guidance step vs AGF M=4", "Chunk vs AGF M=4", "Peak GPU memory MB (weights / + sampling)"],
                           [[LABEL[r["mode"]] + (" (released loop)" if r["mode"] == "qgf" else ""), f"{r['chunk_mean_ms']:.1f} / {r['chunk_median_ms']:.1f} / {r['chunk_p95_ms']:.1f}", str(r["d_steps_mean"]),
                             "–" if r["mode"] == "none" else f"{r['overhead_ms']:+.1f} ({100 * r['overhead_relative']:+.1f} %), {r['overhead_per_flow_step_ms']:+.2f}",
                             "–" if pd.isna(r["guidance_step_mean_ms"]) else f"{r['guidance_step_mean_ms']:.2f} / {r['guidance_step_median_ms']:.2f} / {r['guidance_step_p95_ms']:.2f}",
                             "–" if pd.isna(r["guidance_step_mean_ms"]) else f"{r['guidance_steps_x10_ms']:.1f}",
                             "–" if pd.isna(r["guidance_step_mean_ms"]) else f"{r['guidance_step_ratio_vs_agf_m4']:.2f}x", f"{r['chunk_ratio_vs_agf_m4']:.3f}x",
                             f"{r['peak_allocated_mb']:.0f} ({r['allocated_before_mb']:.0f} / +{r['peak_minus_before_mb']:.0f})"] for _, r in lat_mode.iterrows()], ["l"] + ["r"] * 8)  # fmt: skip
        lat_suite_md = _md_table(["Batch", "Mode", "w", "n", "Chunk mean / median / p95 ms (rounds)", "Overhead ms", "Guidance step mean / median / p95 ms", "Peak MB", "Repeat / reference chunk diff"],
                                 [[suite_label(r["suite"]), LABEL[r["mode"]], f"{r['weight']:g}", str(r["n"]), f"{r['chunk_mean_ms']:.1f} / {r['chunk_median_ms']:.1f} / {r['chunk_p95_ms']:.1f} ({r['round_mean_ms']})",
                                   f"{r['overhead_ms']:+.1f}", "–" if pd.isna(r["guidance_step_mean_ms"]) else f"{r['guidance_step_mean_ms']:.2f} / {r['guidance_step_median_ms']:.2f} / {r['guidance_step_p95_ms']:.2f}",
                                   f"{r['peak_allocated_mb']:.0f}", f"{r['chunk_repeat_max_abs_diff']:.1e} / {r['chunk_vs_reference_max_abs_diff']:.1e}"] for _, r in lat.iterrows()],
                                 ["l", "l"] + ["r"] * 7)  # fmt: skip
        m = lat_raw["meta"]
        lat_head = (f"{m['gpu']} (CUDA_VISIBLE_DEVICES={m['cuda_visible_devices']}), torch {m['torch']}, batch 1, {m['rounds']} rounds x {m['n_timed_per_round']} timed chunk calls "
                    f"(+ {m['n_warmup']} warm-up) and {m['rounds']} x {m['n_instrumented_per_round']} instrumented calls per batch and mode, CUDA-synchronised; "
                    f"AGF commit {m['agf_repo']['commit'][:7]}, main commit {m['main_repo']['commit'][:7]} (dirty: {m['main_repo']['dirty']}); "
                    f"load average {m['loadavg_start'][0]:.2f} → {m['loadavg_end'][0]:.2f}.\n\n")  # fmt: skip
        lat_md = lat_head + "Mean over the four task batches (first observation of task 0 of each suite):\n\n" + lat_md + "\nPer batch:\n\n" + lat_suite_md
        vm = lat_raw["vmap_check"]
        lat_md += ("\nvmap critic vs the released loop on the same inputs: max |ΔQ| " + f"{max(v['q_abs_diff'] for v in vm.values()):.1e}, max |Δ∇Q| "
                   + f"{max(v['grad_max_abs_diff'] for v in vm.values()):.1e}" + f" (|∇Q| max {max(v['grad_abs_max'] for v in vm.values()):.3f}).\n")
    else:
        lat_md = "TBD (latency benchmark not run)\n"
    if adapter is not None:
        int_md = _md_table(["Task", "Mode", "w", "Component max |ΔQ|", "max |Δg| (rel.)", "min cos(g)", "max |Δv guided|", "‖g‖ / ‖v‖ mean (x w)", "Clip / clamp active steps",
                            "Chunk max |Δ| (mean)", "Effect max", "Effect max |Δ|", "Effect cosine (indices 0-9)"],
                           [[suite_label(c["suite"]), LABEL[c["mode"]], f"{c['weight']:g}", F(c.get("component_max_abs_dq"), ".1e"),
                             "–" if c["mode"] == "none" else f"{F(c.get('component_max_abs_dg'), '.1e')} ({F(c.get('component_max_rel_dg'), '.1e')})", F(c.get("component_min_cosine_g"), ".6f"),
                             F(c.get("component_max_abs_dv"), ".1e"),
                             "–" if c["mode"] == "none" else f"{F(c.get('guidance_over_velocity_norm_mean'), '.4f')} ({F(c.get('weighted_guidance_over_velocity_norm_mean'), '.3f')})",
                             "–" if c["mode"] == "none" else f"{c.get('clip_active_steps', 'N/A')} / {c.get('component_steps', 'N/A')}",
                             f"{c['chunk_max_abs_diff']:.4f} ({c['chunk_mean_abs_diff']:.4f})", F(c.get("effect_official_max"), ".4f"), F(c.get("effect_diff_max"), ".4f"),
                             "–" if c["mode"] == "none" else f"{F(c.get('effect_cosine'), '.3f')} ({F(c.get('effect_first10_cosine'), '.3f')})"] for c in adapter["cases"]],
                           ["l", "l"] + ["r"] * 11)  # fmt: skip
    else:
        int_md = "TBD\n"
    nrows = assets["rows"]
    cc = {json.dumps(r["critic_cfg"], sort_keys=True) for r in nrows}
    asset_md = (f"{len(nrows)} tasks x (critic, AGF M=1, AGF M=4) = {3 * len(nrows)} checkpoints loaded with the official loaders (strict `load_state_dict`); problems: {assets['problems'] or 'none'}.\n\n"
                + _md_table(["Check", "Result"],
                            [["Critic step / optimizer state in file", f"{sorted({r['critic_step'] for r in nrows})} / {sorted({r['critic_has_optimizer'] for r in nrows})}"],
                             ["Critic configs (distinct across 40 tasks)", f"{len(cc)}: {next(iter(cc))}"],
                             ["Critic parameters (q + q_target)", f"{sorted({r['critic_params'] for r in nrows})}"],
                             ["Critic forward on random input finite", str(all(r["critic_q_finite"] for r in nrows))],
                             ["Target network differs from online network", f"{sum(r['critic_target_differs_from_online'] for r in nrows)} / {len(nrows)}"],
                             ["AGF step (M=1 / M=4)", f"{sorted({r['m1']['step'] for r in nrows})} / {sorted({r['m4']['step'] for r in nrows})}"],
                             ["AGF parameters total / excl. frozen encoder", f"{sorted({r['m4']['params_total'] for r in nrows})} / {sorted({r['m4']['params_trainable_excl_encoder'] for r in nrows})}"],
                             ["AGF encoder equals the task critic's q_target member 0", f"M=1 {sum(r['m1']['encoder_equals_critic_target0'] for r in nrows)} / {len(nrows)}, M=4 {sum(r['m4']['encoder_equals_critic_target0'] for r in nrows)} / {len(nrows)}"],
                             ["AGF output finite, shape", f"{all(r[k]['output_finite'] for r in nrows for k in ('m1', 'm4'))}, {sorted({tuple(r[k]['output_shape']) for r in nrows for k in ('m1', 'm4')})}"],
                             ["AGF output outside chunk indices 0-9 x dims 0-6 (max abs)", f"{max(r[k]['output_outside_region_max'] for r in nrows for k in ('m1', 'm4')):g}"],
                             ["AGF optimizer state in file", f"{sorted({r[k]['has_optimizer'] for r in nrows for k in ('m1', 'm4')})}"],
                             ["md5 of the 12 checkpoint files used here (4 critics, 8 guidance networks) = MANIFEST.tsv", str(integ["checks"]["checkpoint_md5_matches_manifest"])]], ["l", "l"]))  # fmt: skip
    if ckpt is not None:
        wd, st = ckpt["weights"], ckpt["normalisation_stat_max_abs_diff"]
        cd = ckpt["config_differences"]
        ckpt_md = (_md_table(["", "A: " + ckpt["a"]["spec"].split("@")[0] + " @ " + ckpt["a"]["spec"].split("@")[1][:7], "B: " + ckpt["b"]["spec"].split("@")[0] + " @ " + ckpt["b"]["spec"].split("@")[1][:7]],
                             [["Used by", "official AGF code, critics, guidance networks, EXP008", "EXP000 – EXP007"],
                              ["Tensors / parameters", f"{ckpt['a']['tensors']} / {ckpt['a']['params']:,}", f"{ckpt['b']['tensors']} / {ckpt['b']['params']:,}"],
                              ["VLM", f"{cd['vlm_model_name']['a']}, num_vlm_layers {cd['num_vlm_layers']['a']} (all layers)", f"{cd['vlm_model_name']['b']}, num_vlm_layers {cd['num_vlm_layers']['b']}"],
                              ["Action expert width multiplier", str(cd["expert_width_multiplier"]["a"]), str(cd["expert_width_multiplier"]["b"])],
                              ["Training", f"train_expert_only {cd['train_expert_only']['a']}, freeze_vision_encoder {cd['freeze_vision_encoder']['a']}",
                               f"train_expert_only {cd['train_expert_only']['b']}, freeze_vision_encoder {cd['freeze_vision_encoder']['b']}"],
                              ["Language padding / n_action_steps in config", f"{cd['pad_language_to']['a']} / {cd['n_action_steps']['a']}", f"{cd['pad_language_to']['b']} / {cd['n_action_steps']['b']}"],
                              ["Camera feature names", "observation.images.image / image2", "observation.images.camera1 / camera2 (renamed from image / image2)"],
                              ["Normalisation", str(ckpt["normalisation"]["preprocessor"]["a"]["norm_map"]), str(ckpt["normalisation"]["preprocessor"]["b"]["norm_map"])]], ["l", "l", "l"])
                   + f"\nWeights: {wd['common']} tensor names in common, {wd['common_same_shape']} with the same shape, {wd['same_shape_bit_equal']} of those bit-equal "
                   f"({wd['same_shape_bit_equal_params']:,} parameters); {wd['only_in_a']} tensors only in A; max |Δ| on same-shape tensors {wd['same_shape_max_abs_diff']:.3f}. "
                   f"Identical: weights {ckpt['identical']['weights']}, config {ckpt['identical']['config']}.\n"
                   f"Normalisation statistics (max |Δ|): " + ", ".join(f"{k} {v:.1e}" for k, v in st.items()) + ".\n")  # fmt: skip
    else:
        ckpt_md = "TBD\n"
    st_md2 = _md_table(["EXP007 arm", "Later chunks", "Start index d >= 10", "Directly guided actions executed per chunk", "d range"],
                       [[r["arm"], str(r["chunks"]), f"{100 * r['start_index_ge_10']:.1f} %", f"{r['guided_actions_executed_per_chunk']:.2f}",
                         f"{r['start_index_min']}–{r['start_index_max']}"] for _, r in starts.iterrows()], ["l"] + ["r"] * 4)  # fmt: skip
    region = eff.assign(region=np.where(eff["index"] < 10, "0-9", np.where(eff["index"] < 20, "10-19", "20-49")))
    reg = region.groupby(["suite", "mode", "region"])["abs_effect"].mean().unstack()
    reg_share = eff[eff["index"] < 10].groupby(["suite", "mode"])["abs_effect"].sum() / eff.groupby(["suite", "mode"])["abs_effect"].sum()
    reg_md = _md_table(["Task", "Mode", "Mean |effect| indices 0-9", "10-19", "20-49", "Share of total effect in 0-9"],
                       [[suite_label(s), LABEL[m], f"{reg.loc[(s, m), '0-9']:.4f}", f"{reg.loc[(s, m), '10-19']:.4f}", f"{reg.loc[(s, m), '20-49']:.4f}", f"{reg_share.loc[(s, m)]:.2f}"]
                        for s in SUITES for m in METHODS[1:] if (s, m) in reg.index], ["l", "l"] + ["r"] * 4)  # fmt: skip
    prov_md = _md_table(["Check", "Passed"], [[k, str(v)] for k, v in integ["checks"].items()], ["l", "l"])
    prov_md += (f"\nAGF commit {integ['agf_commits']}; main-repo commits recorded at job start: "
                + "; ".join(f"{c}: {', '.join(v)}" for c, v in integ["runs_by_main_commit"].items())
                + f". Files changed between those commits: {integ['files_changed_between_main_commits']}; launcher files ({integ['launcher_files']}) changed: "
                f"{integ['launcher_files_changed'] or 'none'}. GPU per method: {integ['gpu_by_method']}. Runs {integ['first_start']} – {integ['last_end']}.\n")
    if fc is not None:
        prov_md += (f"\nCross-GPU determinism: the first-chunk guidance log of episode 0 in each guided rollout (GPUs {sorted(fc['rollout_gpu'].unique().tolist())}) against the "
                    f"reference recorded separately on a single V100: {int(fc['identical'].sum())} / {len(fc)} identical to the last digit (max |Δ| {fc['max_abs_diff'].max():.1e}). "
                    "Vanilla logs nothing per chunk, so its rollouts (GPU 0) cannot be checked this way.\n")
    md = ("# EXP008 — official AGF reproduction: tables\n\nGenerated by `python -m qguided_rtc.analysis.agf_official_evaluation` from the recorded runs (no rollout is repeated). "
          "All success numbers are for task 0 of each suite only, 50 episodes, official `evaluate.py --env libero` (300 env steps for every suite, 10 executed actions per chunk, ideal sync).\n"
          "\n## 1. Integrity gate\n\n" + prov_md
          + "\n## 2. Checkpoint compatibility (SmolVLA base policies)\n\n" + ckpt_md
          + "\n## 3. Official checkpoints (asset check)\n\n" + asset_md
          + "\n## 4. Success rate\n\n" + sr_md + "\nPer task with 95% Wilson CI (%):\n\n" + ci_md
          + "\n## 5. Paired outcomes (episode index = same seed), exact McNemar, Holm, paired bootstrap CI\n\n" + pr_md
          + "\nHolm is applied within two families: the pooled tests of the four comparisons, and the 16 task-level tests. CI: paired bootstrap over episodes within task, 20,000 resamples. "
          "Strictly paired = the pairs that also start from the same init state.\n"
          + "\n## 6. Init state per episode (pairing check)\n\n" + init_md + "\n" + cov_md
          + "\n## 7. Success steps (successful episodes only)\n\n" + st_md + "\nEpisodes that succeed under both methods (all four tasks):\n\n" + ps_md
          + "\n## 8. Guidance magnitude during the rollouts (results.json `q_logs`, one value per chunk = mean over the 10 flow steps)\n\n" + gn_md
          + "\n## 9. Step budget\n\n" + sb_md
          + "\nEXP002 `base_s10` uses a different base checkpoint (`lerobot/smolvla_libero`) and 10 episodes per task; the cut at 300 steps is exact for those synchronous rollouts "
          "(an episode's first 300 steps do not depend on the limit).\n"
          + "\n## 10. Latency (official sampler, separate benchmark, not measured during the rollouts)\n\n" + lat_md
          + f"\nPaper: AGF {PAPER_GUIDANCE_STEP['speedup_vs_vectorised_qgf']}x faster per guidance step than *vectorized* QGF (Fig. 4b; its GPU is not stated, the paper's other timings use an RTX 4090: AGF {PAPER_GUIDANCE_STEP['agf_ms_fig4b']} ms, QGF {PAPER_GUIDANCE_STEP['qgf_vmap_ms_fig4b']} ms), "
          f"{PAPER_GUIDANCE_STEP['parameter_ratio']}x fewer parameters; real robot (MolmoAct2) {PAPER_GUIDANCE_STEP['real_robot_agf_ms_per_flow_step']} vs {PAPER_GUIDANCE_STEP['real_robot_qgf_ms_per_flow_step']} ms per flow step. "
          "These are per-guidance-step figures, not chunk latencies.\n"
          + "\n## 11. Integration: our adapter vs the official sampler (identical batch and noise)\n\n" + int_md
          + "\nComponent = each official step input through our adapter (float32): Q value, guidance vector g (official g = (v − v_guided) / w), guided velocity. "
          "Chunk = HuggingFaceVLA/smolvla_libero through LeRobot v0.7.0 (ours) vs LeRobot 0.5.2 (official), bf16 VLM weights on both sides; effect = guided − vanilla chunk. "
          "‖g‖ / ‖v‖: official guidance norm relative to the velocity norm on chunk indices 0-9, action dims 0-6.\n"
          + "\n## 12. Guidance region (official sampler, first observation)\n\n" + reg_md
          + "\nStart index of later chunks in our asynchronous scheduler (EXP007, measured latency):\n\n" + st_md2
          + "\n## 13. Paper Table 2 next to this run (not equivalent: 10-task suite means vs task 0 only)\n\n" + paper_md)  # fmt: skip
    Path(f"{tp}_results.md").write_text(md)
    written = figures(fp, sr, pr, lat_mode, srs, eff, {k: v for k, v in STEP_LIMITS.items() if k != "official_libero_default"})
    Path(f"{tp}_analysis.json").write_text(json.dumps({
        "integrity": integ, "success": sr.to_dict("records"), "paired": pr.to_dict("records"), "paired_success_steps": ps.to_dict("records"),
        "init_state_check": init.to_dict("records"), "init_state_coverage": cover.to_dict("records"), "guidance_norms": gn.to_dict("records"),
        "step_budget": sb.to_dict("records"), "latency_by_mode": None if lat_mode is None else lat_mode.to_dict("records"),
        "latency": None if lat is None else lat.to_dict("records"), "latency_meta": None if lat_raw is None else lat_raw["meta"],
        "paper": {"table2_suite_level": PAPER_SUITE_LEVEL, "guidance_step": PAPER_GUIDANCE_STEP}, "paper_comparison": paper.to_dict("records"),
        "async_start_index": starts.to_dict("records"), "first_chunk_cross_gpu": None if fc is None else fc.to_dict("records"), "integration": adapter, "checkpoint_comparison": ckpt, "step_limits": STEP_LIMITS}, indent=2, default=float))  # fmt: skip
    print(f"[analysis] EXP008 integrity passed; tables -> {tp}_*; figures -> {written}")


if __name__ == "__main__":
    main()
