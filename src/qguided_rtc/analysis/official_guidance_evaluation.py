"""Analyse EXP009: official QGF and AGF (M = 4) on the official AGF base policy in our evaluation pipeline.

Arms (configs/experiment/exp009_*.yaml), paired by episode (same task, init state, reset seed, sampling seed):
  vanilla_s10   HuggingFaceVLA/smolvla_libero, ideal sync, 10 of 50 actions executed per chunk
  qgf_s10       + official QGF  (official critic of the task, Table 10 suite weight)
  agf_m4_s10    + official AGF M = 4 (official guidance network of the task, Table 10 suite weight)
  *_w0_s10      (verify run only) the two guidance paths at weight 0: must reproduce vanilla action for action
  *_rerun_s10   (verify run only) vanilla and both weight-0 arms once more: how often identical runs split (render noise, K24)

Gate (`--gate-only`, also the first step of the full analysis): the pipeline's integrity and pairing gate
(horizon_sweep.check_integrity: every episode present once, init state = episode index, identical reset seed, sampling
seed and initial observation across arms) plus the protocol checks of this experiment: suite step limits, termination
at success or exactly at the limit, one chunk per 10 executed actions, 10 guided flow steps per chunk with a finite
guidance vector, the Table 10 weight of the episode's suite, official checkpoints with the release's md5, and the
weight-0 arms equal to vanilla (in at least one of the repeated runs; every run-to-run split is reported).

Full analysis (main config): success by overall / suite / task with the shared metric tables (analysis.metrics), paired
outcomes (exact McNemar, Holm, task-cluster bootstrap), success steps, success within an action budget (the recorded
rollouts cut at T; exact under ideal sync), latency recorded in the rollouts and in the separate same-GPU benchmark
(evaluation.latency_benchmark), guidance / velocity norm ratio per chunk, and the paper's and EXP008's numbers next to
ours. Ideal sync: inference time does not enter any success rate here.

Outputs: reports/tables/EXP009_*.{md,csv,json}, reports/figures/EXP009_fig1-7 (+ _data.csv)
Usage:  python -m qguided_rtc.analysis.official_guidance_evaluation [--config exp009_verify --gate-only]
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import qguided_rtc
from qguided_rtc.analysis import metrics
from qguided_rtc.analysis.horizon_sweep import _md_table, check_integrity, holm, load_sweep
from qguided_rtc.analysis.plotting import INK, INK_2, METHOD_COLORS, errbar, save, style
from qguided_rtc.analysis.rtc_evaluation import paired_table
from qguided_rtc.evaluation.sweep import arm_overrides, list_suite_tasks, sweep_arms
from qguided_rtc.utils.config import load_experiment_config

REPO_ROOT = Path(qguided_rtc.__file__).resolve().parents[2]
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
STEP_LIMITS = {"libero_spatial": 280, "libero_object": 280, "libero_goal": 300, "libero_10": 520}  # as EXP002-EXP007
OFFICIAL_LIMIT = 300  # official evaluate.py --env libero: every suite (EXP008, K39)
VANILLA, QGF, AGF = "vanilla_s10", "qgf_s10", "agf_m4_s10"
METHODS = [VANILLA, QGF, AGF]
ZERO_ARMS = {"qgf_w0_s10": QGF, "agf_m4_w0_s10": AGF}  # verify run: guidance path at weight 0
RERUN_OF = {"vanilla_rerun_s10": VANILLA, "qgf_w0_rerun_s10": "qgf_w0_s10", "agf_m4_w0_rerun_s10": "agf_m4_w0_s10"}  # verify run: same configuration again
PAIRS = [(VANILLA, QGF), (VANILLA, AGF), (QGF, AGF)]
LABEL = {VANILLA: "Vanilla", QGF: "QGF", AGF: "AGF M=4"}
BENCH_LABEL = {**LABEL, VANILLA: "Vanilla (inference mode, as in the rollouts)", "no_grad_context": "Vanilla under no_grad", "hook_no_guidance": "Guided sampling path, no guidance"}
COLOR = {VANILLA: METHOD_COLORS[0], QGF: METHOD_COLORS[1], AGF: "#f2a600"}  # the colours these methods have in EXP008
MARKER = {VANILLA: "o", QGF: "s", AGF: "D"}
HORIZON, CONTROL_HZ, FLOW_STEPS = 10, 20, 10
BENCH_VARIANT = {VANILLA: "base_inference_mode", QGF: "official_qgf", AGF: "official_agf"}
PAPER_SUITE = {  # AGF paper Table 2, suite-level calibration, SmolVLA LIBERO: 10 tasks x 50 episodes per suite
    "libero_spatial": {VANILLA: 71.6, QGF: 73.0, AGF: 74.6}, "libero_object": {VANILLA: 89.6, QGF: 93.6, AGF: 93.4},
    "libero_goal": {VANILLA: 76.6, QGF: 80.6, AGF: 81.0}, "libero_10": {VANILLA: 33.6, QGF: 36.0, AGF: 36.8},
}
PAPER_PAIRED = {  # AGF paper Table 9 (delta SR in points, exact McNemar p), 500 pairs per suite, 2,000 pooled
    (VANILLA, AGF): {"libero_goal": (4.4, 0.021), "libero_object": (3.8, 0.020), "libero_spatial": (3.0, 0.191), "libero_10": (3.2, 0.195), "all": (3.6, 3.4e-4)},
    (QGF, AGF): {"libero_goal": (0.4, 0.913), "libero_object": (-0.2, 1.000), "libero_spatial": (1.6, 0.526), "libero_10": (0.8, 0.801), "all": (0.7, 0.542)},
}
EXP008_METHOD = {VANILLA: "none", QGF: "qgf", AGF: "agf_m4"}
F = metrics._fmt


def scope_label(s: str) -> str:
    return "All 40 tasks" if s == "all" else metrics.SUITE_LABELS[s]


def load_config(stem: str) -> dict:
    return load_experiment_config(REPO_ROOT / "configs/experiment" / f"{stem}.yaml")


def arm_guidance(cfg: dict, arm: str) -> dict:
    """Resolved guidance block of one arm (method file + the arm's overrides)."""
    spec = next(a for a in sweep_arms(cfg) if a["name"] == arm)
    return load_experiment_config(cfg["config_files"]["experiment"], arm_overrides(spec), groups={"method": spec["method"]})["method"]["guidance"]


def executed_actions(row: pd.Series) -> np.ndarray:
    with np.load(Path(row["run_dir"]) / row["trajectory_path"], allow_pickle=True) as z:
        return z["executed_actions_norm"]


def first_split(a: pd.Series, b: pd.Series) -> int | None:
    """First env step at which two episodes executed different actions (None: identical for their whole length)."""
    xa, xb = executed_actions(a), executed_actions(b)
    n = min(len(xa), len(xb))
    differs = np.abs(xa[:n] - xb[:n]).max(axis=1) > 0 if n else np.zeros(0, bool)
    if differs.any():
        return int(np.argmax(differs))
    return None if len(xa) == len(xb) else n


# ---------------------------------------------------------------------------------------------- gate
def protocol_checks(cfg: dict, ep: pd.DataFrame, sources: dict) -> dict:
    arms = [a["name"] for a in sweep_arms(cfg)]
    checks: dict[str, bool] = {}
    detail: dict = {}
    limit = ep["suite"].map(STEP_LIMITS)
    success = ep["success"].astype(bool)
    checks["step_limits_280_280_300_520"] = bool((ep["max_steps"] == limit).all())
    checks["ends_at_success_or_exactly_at_limit"] = bool(((success & (ep["n_steps"] <= limit)) | (~success & (ep["n_steps"] == limit))).all())
    checks["termination_reasons_success_or_timeout"] = set(ep["termination_reason"].unique()) <= {"success", "timeout"}
    checks["ideal_sync_no_holds"] = bool((ep["execution_mode"] == "sync").all() and (ep["hold_steps"] == 0).all() and (ep["execution_horizon"] == HORIZON).all())
    checks["one_chunk_per_10_actions"] = bool((ep["n_policy_calls"] == np.ceil(ep["n_steps"] / HORIZON)).all() and ep["replan_steps_ok"].all())
    checks["actions_finite"] = bool((ep["action_nonfinite"] == 0).all())
    manifest = pd.read_csv(Path(os.environ["QRTC_CHECKPOINT_ROOT"]) / "agf_official/metadata/MANIFEST.tsv", sep="\t").set_index("dest")["md5"].to_dict()
    weights_ok, steps_ok, finite_ok, md5_ok, vanilla_ok = True, True, True, True, True
    for arm in arms:
        e = ep[ep["method"] == arm]
        g = arm_guidance(cfg, arm)
        if g["type"] == "none":
            vanilla_ok &= bool(e["critic_calls"].isna().all()) if "critic_calls" in e else True
            continue
        weights_ok &= bool((e["qgf_weight"] == e["suite"].map({k: float(v) for k, v in g["weights"].items()})).all())
        expected_calls = 0 if (g["type"] == "official_qgf" and not any(g["weights"].values())) else HORIZON  # official QGF skips the critic at w = 0
        steps_ok &= bool((e["critic_calls"] == expected_calls * e["n_policy_calls"]).all())
        finite_ok &= bool((e["qgf_nonfinite_steps"] == 0).all())
        for run_dir in sorted(e["run_dir"].unique()):
            info = json.loads((Path(run_dir) / "summary.json").read_text())["evaluation"]["critic"]
            for key, c in info.items():
                suite, task = key.split("/")
                md5_ok &= c["critic_md5"] == manifest[f"critics/smolvla_libero/{suite}_{task}/qpilots_libero_q_step010000.pt"]
                if g["type"] == "official_agf":
                    md5_ok &= c["guidance_net_md5"] == manifest[f"agf/smolvla_libero/{suite}_{task}/m{g['m']}/ckpt_step_5000.pt"]
                md5_ok &= c["guidance"]["weight"] == float(g["weights"][suite]) and c["guidance"]["type"] == g["type"]
    checks.update(guidance_weight_is_the_suite_weight=weights_ok, ten_guided_flow_steps_per_chunk=steps_ok, guidance_vectors_finite=finite_ok,
                  official_checkpoints_match_manifest=md5_ok, vanilla_has_no_guidance_calls=vanilla_ok)  # fmt: skip
    wide = ep.set_index(["method", "episode_id"])
    # Weight 0 must be the base policy action for action. Two runs of one configuration can still split in mid-episode
    # when a rendered frame differs (K24), so the verify run repeats Vanilla and both weight-0 arms: an episode passes
    # when some weight-0 run equals some Vanilla run for its whole length, and every split is listed.
    family = lambda a: [x for x in arms if x == a or RERUN_OF.get(x) == a]  # noqa: E731
    pairs = [(a, b) for b, a in RERUN_OF.items() if a in arms and b in arms] + [(z, v) for zero in ZERO_ARMS if zero in arms for z in family(zero) for v in family(VANILLA)]
    splits = []
    for a, b in pairs:
        ids = sorted(set(ep[ep["method"] == a]["episode_id"]) & set(ep[ep["method"] == b]["episode_id"]))
        found = {i: first_split(wide.loc[(a, i)], wide.loc[(b, i)]) for i in ids}
        splits.append({"runs": f"{a} vs {b}", "same_configuration": RERUN_OF.get(b) == a, "episodes": len(ids), "identical": sum(v is None for v in found.values()),
                       "first_chunk_equal": int(sum(wide.loc[(a, i), "first_chunk_fingerprint"] == wide.loc[(b, i), "first_chunk_fingerprint"] for i in ids)),
                       "splits": [{"episode_id": i, "first_differing_step": v} for i, v in found.items() if v is not None]})  # fmt: skip
    detail["run_to_run"] = splits
    for zero in [a for a in arms if a in ZERO_ARMS]:
        ids = sorted(set(ep[ep["method"] == zero]["episode_id"]) & set(ep[ep["method"] == VANILLA]["episode_id"]))
        equal = {i: any(first_split(wide.loc[(z, i)], wide.loc[(v, i)]) is None for z in family(zero) for v in family(VANILLA)
                        if (z, i) in wide.index and (v, i) in wide.index) for i in ids}  # fmt: skip
        checks[f"{zero}_equals_vanilla"] = bool(ids) and all(equal.values())
        detail[zero] = {"episodes": len(ids), "equal_to_vanilla_in_some_run": int(sum(equal.values())), "never_equal": [i for i, ok in equal.items() if not ok]}
    guided = ep[ep["method"].isin([QGF, AGF])]
    detail["clip_or_clamp_active_steps"] = {m: int(g["clip_active_steps"].sum()) for m, g in guided.groupby("method")}
    detail["guided_flow_steps"] = {m: int(g["critic_calls"].sum()) for m, g in guided.groupby("method")}
    detail["commits_used"] = sorted({s["commit"] for r, s in sources["runs"].items() if r in set(ep["run_dir"])})
    return {"passed": all(checks.values()), "checks": checks, **detail}


def gate(stem: str) -> tuple[dict, pd.DataFrame, pd.DataFrame, dict]:
    cfg = load_config(stem)
    ep, tk, sources = load_sweep(cfg)
    wanted = cfg["eval"]["task_ids"]
    tasks = [t for t in list_suite_tasks(SUITES) if wanted is None or t["task_id"] in wanted]
    integrity = check_integrity(cfg, ep, sources, tasks)
    protocol = protocol_checks(cfg, ep, sources) if len(ep) else {"passed": False, "checks": {}}
    report = {"config": stem, "passed": bool(integrity["passed"] and protocol["passed"]), "integrity": integrity, "protocol": protocol,
              "success": {m: f"{int(g['success'].sum())}/{len(g)}" for m, g in ep.groupby("method", sort=False)} if len(ep) else {}}  # fmt: skip
    return report, ep, tk, cfg


# ---------------------------------------------------------------------------------------------- tables
def paired(ep: pd.DataFrame) -> pd.DataFrame:
    """Episode-level paired outcomes for the three comparisons, pooled and per suite; Holm within each family."""
    frames = []
    for scope in ["all", *SUITES]:
        data = ep if scope == "all" else ep[ep["suite"] == scope]
        t = paired_table(data, PAIRS).drop(columns=["mcnemar_p_holm"])
        frames.append(t.assign(scope=scope, level="pooled" if scope == "all" else "suite"))
    out = pd.concat(frames, ignore_index=True)
    out["mcnemar_p_holm"] = np.nan
    for level in ("pooled", "suite"):  # the 3 pooled tests; the 12 suite-level tests
        mask = out["level"] == level
        out.loc[mask, "mcnemar_p_holm"] = holm(out.loc[mask, "mcnemar_p"].tolist())
    return out


def task_table(ep: pd.DataFrame) -> pd.DataFrame:
    wide = ep.pivot_table(index=["suite", "task_id", "task_description"], columns="method", values="success", aggfunc="sum").reindex(columns=METHODS).reset_index()
    wide["suite_order"] = wide["suite"].map({s: i for i, s in enumerate(SUITES)})
    wide = wide.sort_values(["suite_order", "task_id"]).drop(columns="suite_order")
    for m in (QGF, AGF):
        wide[f"{m}_minus_vanilla"] = wide[m] - wide[VANILLA]
    return wide


def budget_curve(ep: pd.DataFrame) -> pd.DataFrame:
    """Share of episodes that have succeeded by env step T (= executed actions under ideal sync), per scope and method."""
    rows = []
    for scope in ["all", *SUITES]:
        data = ep if scope == "all" else ep[ep["suite"] == scope]
        top = max(STEP_LIMITS.values()) if scope == "all" else STEP_LIMITS[scope]
        for m in METHODS:
            e = data[data["method"] == m]
            st = np.sort(e[e["success"].astype(bool)]["n_steps"].to_numpy())
            rows += [{"scope": scope, "method": m, "budget": t, "success_rate": float(np.searchsorted(st, t, side="right") / len(e))} for t in range(0, top + 1, 5)]
    return pd.DataFrame(rows)


def budget_table(ep: pd.DataFrame) -> pd.DataFrame:
    """Success within selected action budgets: the suite's own limit, the official evaluation's 300, and smaller cuts."""
    rows = []
    for s in SUITES:
        budgets = sorted({b for b in (150, 220, 280, OFFICIAL_LIMIT, 400, STEP_LIMITS[s]) if b <= STEP_LIMITS[s]})
        for m in METHODS:
            e = ep[(ep["suite"] == s) & (ep["method"] == m)]
            ok = e["success"].astype(bool)
            for b in budgets:
                k = int((ok & (e["n_steps"] <= b)).sum())
                lo, hi = metrics.wilson(k, len(e))
                rows.append({"suite": s, "method": m, "budget": b, "is_suite_limit": b == STEP_LIMITS[s], "is_official_limit": b == OFFICIAL_LIMIT,
                             "successes": k, "episodes": len(e), "success_rate": k / len(e), "ci_low": lo, "ci_high": hi})  # fmt: skip
    return pd.DataFrame(rows)


def chunk_table(ep: pd.DataFrame) -> pd.DataFrame:
    """One row per generated chunk: latency recorded in the rollout and the guidance log of the official adapter."""
    rows = []
    for _, r in ep.iterrows():
        with np.load(Path(r["run_dir"]) / r["trajectory_path"], allow_pickle=True) as z:
            lat = z["chunk_latency_ms"]
            get = lambda k: z[k] if k in z.files else np.full(len(lat), np.nan)  # noqa: E731,B023
            cols = {k: get(f"chunk_{k}") for k in ("critic_ms", "guided_steps", "guidance_velocity_ratio", "guidance_velocity_ratio_max", "clip_active_steps",
                                                    "region_guidance_norm", "region_velocity_norm", "q_grad_norm", "q_tweedie_first", "q_tweedie_last")}  # fmt: skip
        for i in range(len(lat)):
            rows.append({"method": r["method"], "suite": r["suite"], "task_id": r["task_id"], "episode_id": r["episode_id"], "chunk": i, "latency_ms": float(lat[i]),
                         "run_dir": r["run_dir"], **{k: float(v[i]) for k, v in cols.items()}})  # fmt: skip
    out = pd.DataFrame(rows)
    out["guidance_step_ms"] = out["critic_ms"] / out["guided_steps"]
    return out


def _stat(x: np.ndarray) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {"n": int(x.size), "mean": float(x.mean()) if x.size else np.nan, "median": float(np.median(x)) if x.size else np.nan,
            "p95": float(np.percentile(x, 95)) if x.size else np.nan, "max": float(x.max()) if x.size else np.nan}  # fmt: skip


def rollout_latency(chunks: pd.DataFrame, sources: dict) -> pd.DataFrame:
    gpu = {r: (s.get("devices") or {}).get("compute_physical_gpu") for r, s in sources["runs"].items()}
    rows = []
    base = chunks[chunks["method"] == VANILLA]["latency_ms"].mean()
    for m in METHODS:
        c = chunks[chunks["method"] == m]
        lat, step = _stat(c["latency_ms"]), _stat(c["guidance_step_ms"])
        rows.append({"method": m, "chunks": lat["n"], "chunk_mean_ms": lat["mean"], "chunk_median_ms": lat["median"], "chunk_p95_ms": lat["p95"],
                     "overhead_vs_vanilla_ms": lat["mean"] - base, "overhead_vs_vanilla_pct": 100 * (lat["mean"] / base - 1),
                     "guidance_step_mean_ms": step["mean"], "guidance_step_median_ms": step["median"], "guidance_step_p95_ms": step["p95"],
                     "guidance_per_chunk_mean_ms": float(c["critic_ms"].mean()) if step["n"] else np.nan,
                     "delay_steps_at_20hz": int(np.ceil(lat["mean"] * CONTROL_HZ / 1e3 - 1e-9)),
                     "gpus": sorted({str(gpu.get(r)) for r in c["run_dir"].unique()})})  # fmt: skip
    return pd.DataFrame(rows)


def benchmark_latency(cfg: dict) -> tuple[pd.DataFrame | None, dict | None]:
    """Latest completed run of evaluation.latency_benchmark for this experiment (same GPU, inputs and noise for all variants).

    Rows: the three methods as the rollouts run them, plus the two baselines that separate our integration from the
    guidance itself: plain sampling under no_grad, and the guided sampling path without guidance (hook_no_guidance).
    """
    base = Path(cfg["output"]["root"]) / cfg["experiment_id"] / cfg["benchmark"]["name"] / "latency_benchmark" / f"seed_{cfg['seed']}"
    runs = sorted(p for p in base.glob("run_*") if (p / "summary.json").exists()) if base.exists() else []
    if not runs:
        return None, None
    summary = json.loads((runs[-1] / "summary.json").read_text())
    hook = ((summary["variants"].get("hook_no_guidance") or {}).get("chunk_latency_ms") or {}).get("mean")
    rows = []
    for name, variant in ((VANILLA, BENCH_VARIANT[VANILLA]), ("no_grad_context", "base_no_grad"), ("hook_no_guidance", "hook_no_guidance"),
                          (QGF, BENCH_VARIANT[QGF]), (AGF, BENCH_VARIANT[AGF])):  # fmt: skip
        v = summary["variants"].get(variant)
        if v is None:
            continue
        lat, step = v["chunk_latency_ms"], v.get("guidance_step_ms") or {}
        rows.append({"method": name, "variant": variant, "n": lat["n"], "chunk_mean_ms": lat["mean"], "chunk_median_ms": lat["median"], "chunk_p95_ms": lat["p95"],
                     "overhead_vs_vanilla_ms": v["overhead_vs_base_ms"], "overhead_vs_vanilla_pct": 100 * (v["overhead_vs_base_ratio"] - 1),
                     "overhead_vs_same_path_ms": lat["mean"] - hook if (hook is not None and name in (QGF, AGF)) else np.nan,
                     "guidance_step_mean_ms": step.get("mean"), "guidance_step_median_ms": step.get("median"), "guidance_step_p95_ms": step.get("p95"),
                     "guidance_per_chunk_mean_ms": (v.get("guidance_ms_per_chunk") or {}).get("mean"), "peak_mem_allocated_gb": v["peak_mem_allocated_gb"],
                     "allocated_before_gb": v.get("allocated_before_gb"), "delay_steps_at_20hz": v["implied_delay_steps_mean"]})  # fmt: skip
    return pd.DataFrame(rows), {"run_dir": str(runs[-1]), **summary["settings"]}


def guidance_ratio(chunks: pd.DataFrame, ep: pd.DataFrame) -> pd.DataFrame:
    w = ep.groupby(["method", "suite"])["qgf_weight"].first()
    rows = []
    for m in (QGF, AGF):
        for s in [*SUITES, "all"]:
            c = chunks[(chunks["method"] == m) & ((chunks["suite"] == s) | (s == "all"))]
            r = _stat(c["guidance_velocity_ratio"])
            weighted = c["guidance_velocity_ratio"] * c["suite"].map(lambda x: w[(m, x)])  # noqa: B023
            rows.append({"method": m, "suite": s, "weight": float(w[(m, s)]) if s != "all" else np.nan, "chunks": r["n"], "ratio_mean": r["mean"], "ratio_median": r["median"],
                         "ratio_p95": r["p95"], "ratio_chunk_mean_max": r["max"], "ratio_step_max": float(c["guidance_velocity_ratio_max"].max()),
                         "weighted_ratio_mean": float(weighted.mean()), "weighted_ratio_p95": float(np.percentile(weighted, 95)),
                         "guidance_norm_mean": float(c["region_guidance_norm"].mean()), "velocity_norm_mean": float(c["region_velocity_norm"].mean()),
                         "raw_norm_mean": float(c["q_grad_norm"].mean()), "guided_steps": int(c["guided_steps"].sum()),
                         "clip_active_steps": int(c["clip_active_steps"].sum()), "chunks_with_active_clip": int((c["clip_active_steps"] > 0).sum())})  # fmt: skip
    return pd.DataFrame(rows)


def paper_table(suite_m: pd.DataFrame, budgets: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for s in SUITES:
        for m in METHODS:
            r = suite_m[(suite_m["suite"] == s) & (suite_m["method"] == m)].iloc[0]
            cut = budgets[(budgets["suite"] == s) & (budgets["method"] == m) & budgets["is_official_limit"]]
            rows.append({"suite": s, "method": m, "paper_pct": PAPER_SUITE[s][m], "paper_delta_vs_base_pts": PAPER_SUITE[s][m] - PAPER_SUITE[s][VANILLA],
                         "ours_pct": 100 * r["success_rate"], "ours_ci_low": 100 * r["success_rate_ci95_low"], "ours_ci_high": 100 * r["success_rate_ci95_high"],
                         "ours_at_300_steps_pct": 100 * float(cut["success_rate"].iloc[0]) if len(cut) else np.nan, "ours_step_limit": STEP_LIMITS[s]})  # fmt: skip
    out = pd.DataFrame(rows)
    out["ours_delta_vs_vanilla_pts"] = out["ours_pct"] - out["suite"].map(out[out["method"] == VANILLA].set_index("suite")["ours_pct"])
    return out


def exp008_table(ep: pd.DataFrame) -> pd.DataFrame | None:
    path = REPO_ROOT / "reports/tables/EXP008_success.csv"
    if not path.exists():
        return None
    e8 = pd.read_csv(path)
    rows = []
    for s in SUITES:
        for m in METHODS:
            a = e8[(e8["method"] == EXP008_METHOD[m]) & (e8["suite"] == s)].iloc[0]
            b = ep[(ep["method"] == m) & (ep["suite"] == s) & (ep["task_id"] == 0)]
            ok = b["success"].astype(bool)
            rows.append({"suite": s, "method": m, "exp008_successes": int(a["successes"]), "exp008_episodes": int(a["episodes"]), "exp008_pct": 100 * a["success_rate"],
                         "exp009_successes": int(ok.sum()), "exp009_episodes": len(b), "exp009_pct": 100 * float(ok.mean()),
                         "exp009_successes_by_300_steps": int((ok & (b["n_steps"] <= OFFICIAL_LIMIT)).sum())})  # fmt: skip
    return pd.DataFrame(rows)


def budget_paired(ep: pd.DataFrame, suite: str = "libero_10") -> pd.DataFrame:
    """Paired outcomes of one suite with success counted only up to an action budget T (the same rollouts, cut at T)."""
    data = ep[ep["suite"] == suite]
    frames = []
    for b in sorted({OFFICIAL_LIMIT, 400, STEP_LIMITS[suite]}):
        cut = data.assign(success=data["success"].astype(bool) & (data["n_steps"] <= b))
        frames.append(paired_table(cut, PAIRS).drop(columns=["mcnemar_p_holm"]).assign(suite=suite, budget=b))
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------------------------- figures
def figures(prefix: Path, suite_m: pd.DataFrame, overall_m: pd.DataFrame, pr: pd.DataFrame, curve: pd.DataFrame, roll: pd.DataFrame,
            bench: pd.DataFrame | None, chunks: pd.DataFrame, tasks: pd.DataFrame) -> list[str]:  # fmt: skip
    plt = style()
    out = []
    scopes = [*SUITES, "all"]
    sr = pd.concat([suite_m.assign(scope=suite_m["suite"]), overall_m.assign(scope="all")], ignore_index=True)

    fig, ax = plt.subplots(figsize=(8.0, 3.6))  # fig 1: suite-level success
    w = 0.25
    for i, m in enumerate(METHODS):
        sub = sr[sr["method"] == m].set_index("scope").reindex(scopes)
        x = np.arange(len(scopes)) + (i - 1) * w
        ax.bar(x, 100 * sub["success_rate"], width=w * 0.9, color=COLOR[m], label=LABEL[m], zorder=2)
        errbar(ax, x, 100 * sub["success_rate"], 100 * sub["success_rate_ci95_low"], 100 * sub["success_rate_ci95_high"])
        for xx, v, hi in zip(x, 100 * sub["success_rate"], 100 * sub["success_rate_ci95_high"], strict=True):
            ax.annotate(f"{v:.1f}", (xx, hi), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6.5, color=INK)
    ax.axvline(len(SUITES) - 0.5, color=INK_2, linewidth=0.8, linestyle=(0, (2, 2)))
    ax.set_xticks(range(len(scopes)), [scope_label(s) + ("\n(n = 400)" if s == "all" else "\n(n = 100)") for s in scopes])
    ax.set_ylim(0, 112)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("Official QGF / AGF on the official base policy: 40 LIBERO tasks x 10 episodes, ideal sync, 95% Wilson CI", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8)
    save(fig, prefix, "fig1_suite_success", sr[["scope", "method", "episodes", "successes", "success_rate", "success_rate_ci95_low", "success_rate_ci95_high"]])
    plt.close(fig)
    out.append("fig1_suite_success")

    fig, axes = plt.subplots(1, len(PAIRS), figsize=(10.2, 3.0), sharey=True, gridspec_kw={"wspace": 0.42})  # fig 2: discordant pairs
    lim = max(pr["improved"].max(), pr["regressed"].max()) + 9  # room for the count next to the longest bar
    for ax, (a, b) in zip(axes, PAIRS, strict=True):
        sub = pr[(pr["from"] == a) & (pr["to"] == b)].set_index("scope").reindex(scopes)
        y = np.arange(len(scopes))[::-1]
        ax.barh(y, sub["improved"], height=0.6, color=COLOR[b], zorder=2)
        ax.barh(y, -sub["regressed"], height=0.6, color="#b0b0b0", zorder=2)
        for yy, (_, r) in zip(y, sub.iterrows(), strict=True):
            ax.annotate(f"{int(r['improved'])}", (r["improved"], yy), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK)
            ax.annotate(f"{int(r['regressed'])}", (-r["regressed"], yy), xytext=(-3, 0), textcoords="offset points", va="center", ha="right", fontsize=7.5, color=INK)
            ax.annotate(f"p = {r['mcnemar_p']:.2f}", (1.03, yy), xycoords=("axes fraction", "data"), ha="left", va="center", fontsize=7, color=INK_2, annotation_clip=False)
        ax.axvline(0, color=INK_2, linewidth=0.8)
        ax.set_xlim(-lim, lim)
        ax.set_yticks(y, [scope_label(s) for s in scopes])
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
        ax.grid(axis="y", visible=False)
        ax.set_title(f"{LABEL[a]} vs {LABEL[b]}", fontsize=9)
        step = 10 if lim <= 45 else 20
        ticks = [t for t in range(-200, 201, step) if abs(t) <= lim]
        ax.set_xticks(ticks, [f"{abs(t)}" for t in ticks])
    fig.supxlabel("Discordant episode pairs (same task, init state and seeds)", fontsize=8.5, y=-0.03)
    handles = [plt.Rectangle((0, 0), 1, 1, color=INK_2), plt.Rectangle((0, 0), 1, 1, color="#b0b0b0")]
    fig.legend(handles, ["right of 0: only the second method succeeds (its colour)", "left of 0: only the first method succeeds"], loc="lower center", ncol=2,
               fontsize=7.5, bbox_to_anchor=(0.5, -0.17))  # fmt: skip
    fig.suptitle("Paired outcome changes (exact McNemar p, unadjusted)", fontsize=9.5, y=1.02)
    save(fig, prefix, "fig2_paired_transitions", pr)
    plt.close(fig)
    out.append("fig2_paired_transitions")

    fig, axes = plt.subplots(1, 4, figsize=(11.0, 3.0), sharey=True)  # fig 3: success within an action budget
    for ax, s in zip(axes, SUITES, strict=True):
        top = STEP_LIMITS[s]
        for m in METHODS:
            g = curve[(curve["scope"] == s) & (curve["method"] == m)]
            ax.plot(g["budget"], 100 * g["success_rate"], color=COLOR[m], linewidth=1.8, label=f"{LABEL[m]}: {100 * g['success_rate'].iloc[-1]:.0f} % at {top}")
        if top > OFFICIAL_LIMIT:
            ax.plot([OFFICIAL_LIMIT] * 2, [0, 100], color=INK_2, linewidth=0.8, linestyle=(0, (2, 2)))  # stops below the legend
            ax.annotate("official limit 300", (OFFICIAL_LIMIT, 74), xytext=(4, 0), textcoords="offset points", ha="left", fontsize=6.5, color=INK_2)
        ax.set_title(f"{metrics.SUITE_LABELS[s]} (limit {top})", fontsize=8.5)
        ax.set_xlim(0, top * 1.03)
        ax.set_xticks([t for t in ((0, 100, 200, 300, 400, 500) if top > 300 else (0, 50, 100, 150, 200, 250, 300)) if t <= top])
        ax.set_xlabel("Action budget T (env steps)")
        ax.legend(loc="upper left", fontsize=6.5, handlelength=1.4)
    axes[0].set_ylim(0, 128)
    axes[0].set_yticks([0, 20, 40, 60, 80, 100])
    axes[0].set_ylabel("Episodes succeeded within T (%)")
    fig.suptitle("Success within an action budget (recorded rollouts cut at T; ideal sync: one action per env step)", fontsize=9, y=1.03)
    save(fig, prefix, "fig3_success_vs_action_budget", curve)
    plt.close(fig)
    out.append("fig3_success_vs_action_budget")

    src = bench[bench["method"].isin(METHODS)] if bench is not None else roll  # fig 4: chunk and guidance-step latency (benchmark; rollout means as ticks)
    lm, rm = src.set_index("method").reindex(METHODS), roll.set_index("method").reindex(METHODS)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(8.6, 3.4))
    x = np.arange(len(METHODS))
    a1.bar(x, lm["chunk_mean_ms"], width=0.6, color=[COLOR[m] for m in METHODS], zorder=2)
    a1.scatter(x, lm["chunk_p95_ms"], marker="_", s=160, color=INK, zorder=3, label="p95")
    a1.scatter(x, rm["chunk_mean_ms"], marker="x", s=30, color=INK_2, zorder=4, label="mean recorded in the rollouts")
    for xx, v, o, top in zip(x, lm["chunk_mean_ms"], lm["overhead_vs_vanilla_ms"], np.maximum(lm["chunk_p95_ms"], rm["chunk_mean_ms"]), strict=True):
        a1.annotate(f"{v:.0f}" + ("" if abs(o) < 1e-9 else f"\n({o:+.0f})"), (xx, max(v, top)), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7, color=INK)
    a1.set_xticks(x, [LABEL[m] for m in METHODS])
    a1.set_ylim(0, max(lm["chunk_p95_ms"].max(), rm["chunk_mean_ms"].max()) * 1.32)
    a1.set_ylabel("Chunk generation latency (ms)")
    a1.set_title("Whole chunk: prefix + 10 flow steps (overhead vs Vanilla)", fontsize=8.5)
    a1.legend(loc="upper left", fontsize=7)
    g, gr = lm.loc[[QGF, AGF]], rm.loc[[QGF, AGF]]
    xg = np.arange(2)
    a2.bar(xg, g["guidance_step_mean_ms"].astype(float), width=0.5, color=[COLOR[m] for m in g.index], zorder=2)
    a2.scatter(xg, g["guidance_step_p95_ms"].astype(float), marker="_", s=160, color=INK, zorder=3, label="p95")
    a2.scatter(xg, gr["guidance_step_mean_ms"].astype(float), marker="x", s=30, color=INK_2, zorder=4, label="mean recorded in the rollouts")
    ratio = float(g.loc[QGF, "guidance_step_mean_ms"]) / float(g.loc[AGF, "guidance_step_mean_ms"])
    for xx, m in zip(xg, g.index, strict=True):
        v, top = float(g.loc[m, "guidance_step_mean_ms"]), max(float(g.loc[m, "guidance_step_p95_ms"]), float(gr.loc[m, "guidance_step_mean_ms"]))
        a2.annotate(f"{v:.2f} ms" + (f"\n{ratio:.1f}x AGF M=4" if m == QGF else ""), (xx, max(v, top)), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7, color=INK)
    a2.set_xticks(xg, ["QGF\n(released loop over 10 critics)", "AGF M=4"], fontsize=7.5)
    a2.set_xlim(-0.6, 1.6)
    a2.set_ylim(0, float(np.nanmax([g["guidance_step_p95_ms"].astype(float).max(), gr["guidance_step_mean_ms"].astype(float).max()])) * 1.35)
    a2.set_ylabel("Latency of one guidance step (ms)")
    a2.set_title("One guidance step only (not the chunk)", fontsize=8.5)
    a2.legend(loc="upper right", fontsize=7)
    fig.suptitle("Latency in our pipeline on one Tesla V100, batch 1 (bars: same-GPU benchmark, same inputs and noise)" if bench is not None
                 else "Latency recorded in the rollouts (no separate benchmark found)", fontsize=9, y=1.02)  # fmt: skip
    save(fig, prefix, "fig4_latency", src.assign(source="benchmark" if bench is not None else "rollout"))
    plt.close(fig)
    out.append("fig4_latency")

    fig, ax = plt.subplots(figsize=(5.8, 3.6))  # fig 5: success vs chunk latency
    pooled = overall_m.set_index("method")
    data = []
    offsets = {VANILLA: (-10, -4, "right"), QGF: (10, -4, "left"), AGF: (10, 18, "left")}
    for m in METHODS:
        xv, yv = float(lm.loc[m, "chunk_mean_ms"]), 100 * pooled.loc[m, "success_rate"]
        lo, hi = 100 * pooled.loc[m, "success_rate_ci95_low"], 100 * pooled.loc[m, "success_rate_ci95_high"]
        ax.errorbar([xv], [yv], yerr=[[yv - lo], [hi - yv]], fmt="none", ecolor=INK_2, elinewidth=1, capsize=3, zorder=2)
        ax.scatter([xv], [yv], s=70, marker=MARKER[m], color=COLOR[m], edgecolor="white", linewidth=1.2, zorder=3)
        dx, dy, ha = offsets[m]
        ax.annotate(f"{LABEL[m]}\n{yv:.1f} % · {xv:.0f} ms", (xv, yv), xytext=(dx, dy), textcoords="offset points", fontsize=7.5, color=INK, ha=ha)
        data.append({"method": m, "chunk_mean_ms": xv, "success_rate_pct": yv, "ci_low": lo, "ci_high": hi})
    xs = [d["chunk_mean_ms"] for d in data]
    ax.set_xlim(min(xs) - 150, max(xs) + 170)
    ax.set_ylim(max(0, min(d["ci_low"] for d in data) - 6), min(100, max(d["ci_high"] for d in data) + 6))
    ax.set_xlabel("Chunk generation latency on a V100 (ms, mean)")
    ax.set_ylabel("Success rate, 40 tasks x 10 episodes (%)")
    ax.set_title("Success (ideal sync) vs chunk latency (95% Wilson CI)", fontsize=8.5)
    save(fig, prefix, "fig5_success_vs_latency", pd.DataFrame(data))
    plt.close(fig)
    out.append("fig5_success_vs_latency")

    fig, axes = plt.subplots(1, 4, figsize=(11.0, 2.9), sharey=True)  # fig 6: guidance / velocity norm ratio per chunk
    rows6 = []
    for ax, s in zip(axes, SUITES, strict=True):
        for m in (QGF, AGF):
            r = np.sort(chunks[(chunks["method"] == m) & (chunks["suite"] == s)]["guidance_velocity_ratio"].dropna().to_numpy())
            r = r[r > 0]
            y = np.arange(1, len(r) + 1) / len(r)
            ax.plot(100 * r, y, color=COLOR[m], linewidth=1.8, label=f"{LABEL[m]}: median {100 * np.median(r):.2f} %")
            for q in (0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0):
                rows6.append({"suite": s, "method": m, "quantile": q, "ratio_pct": 100 * float(np.quantile(r, q))})
        ax.set_xscale("log")
        ax.set_title(metrics.SUITE_LABELS[s], fontsize=8.5)
        ax.set_xlabel("|g| / |v| on the guided region (%)")
        ax.legend(loc="upper left", fontsize=6.5, handlelength=1.4)
    axes[0].set_ylim(0, 1.3)
    axes[0].set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axes[0].set_ylabel("Share of chunks")
    fig.suptitle("Guidance norm relative to the base velocity norm, per chunk (mean over its 10 flow steps; before the weight w)", fontsize=9, y=1.03)
    save(fig, prefix, "fig6_guidance_velocity_ratio", pd.DataFrame(rows6))
    plt.close(fig)
    out.append("fig6_guidance_velocity_ratio")

    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.0), sharey=True)  # fig 7: task-level success
    for ax, s in zip(axes, SUITES, strict=True):
        t = tasks[tasks["suite"] == s].sort_values("task_id")
        x = np.arange(len(t))
        for i, m in enumerate(METHODS):
            ax.bar(x + (i - 1) * 0.27, t[m], width=0.25, color=COLOR[m], label=LABEL[m], zorder=2)
        ax.set_xticks(x, [str(i) for i in t["task_id"]])
        ax.set_title(metrics.SUITE_LABELS[s], fontsize=8.5)
        ax.set_xlabel("Task id")
    axes[0].set_ylabel("Successes of 10 episodes")
    axes[0].set_ylim(0, 10.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.12))
    fig.suptitle("Task-level success (10 episodes per task and method)", fontsize=9, y=1.03)
    save(fig, prefix, "fig7_task_success", tasks)
    plt.close(fig)
    out.append("fig7_task_success")
    return out


# ---------------------------------------------------------------------------------------------- report
def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--config", default="exp009_official_guidance", help="experiment config stem (exp009_verify | exp009_official_guidance)")
    cli.add_argument("--gate-only", action="store_true")
    cli.add_argument("--reports-dir", type=Path, default=REPO_ROOT / "reports")
    args = cli.parse_args(argv)
    report, ep, tk, cfg = gate(args.config)
    tables, figs = args.reports_dir / "tables", args.reports_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.config == "exp009_official_guidance" else "_" + args.config.removeprefix("exp009_")
    (tables / f"EXP009{suffix}_integrity.json").write_text(json.dumps(report, indent=2, default=str))
    per = {m: v["passed"] for m, v in report["integrity"]["per_method"].items()}
    print(f"[gate] {args.config}: integrity {report['integrity']['passed']} (per arm {per}, pairing {report['integrity']['pairing_passed']}), "
          f"protocol {report['protocol']['passed']} {[k for k, v in report['protocol']['checks'].items() if not v] or ''}")
    print(f"[gate] success per arm: {report['success']}")
    if not report["passed"]:
        raise SystemExit("[gate] EXP009 gate failed")
    if args.gate_only:
        return

    tp, fp = tables / f"EXP009{suffix}", figs / f"EXP009{suffix}"
    ep = ep[ep["method"].isin(METHODS)].copy()
    tk = tk[tk["method"].isin(METHODS)].copy()
    _, _, sources = load_sweep(cfg)
    mt = metrics.write_metric_tables(tp, ep, tk, METHODS, control_hz=CONTROL_HZ, num_steps=FLOW_STEPS)  # master / suite / task metrics, paired success steps
    overall_m, suite_m, steps_p = mt["overall"], mt["suite"], mt["paired"]
    pr, tasks, curve, budgets, long_cut = paired(ep), task_table(ep), budget_curve(ep), budget_table(ep), budget_paired(ep)
    chunks = chunk_table(ep)
    roll = rollout_latency(chunks, sources)
    bench, bench_meta = benchmark_latency(cfg)
    ratio = guidance_ratio(chunks, ep)
    paper, e8 = paper_table(suite_m, budgets), exp008_table(ep)
    ep.drop(columns=[c for c in ("init_obs_fingerprint", "first_chunk_fingerprint") if c in ep]).to_csv(f"{tp}_episodes.csv", index=False)
    for name, df in (("paired", pr), ("task_success", tasks), ("success_vs_action_budget", budgets), ("long_paired_within_budget", long_cut),
                     ("latency_rollout", roll), ("latency_benchmark", bench),
                     ("guidance_velocity_ratio", ratio), ("paper_comparison", paper), ("exp008_comparison", e8)):  # fmt: skip
        if df is not None:
            df.to_csv(f"{tp}_{name}.csv", index=False, na_rep="N/A")
    chunks.drop(columns=["run_dir"]).to_csv(f"{tp}_chunks.csv.gz", index=False, compression="gzip")

    om, sm = overall_m.set_index("method"), suite_m.set_index(["suite", "method"])
    sr_md = _md_table(["Method", *[f"{metrics.SUITE_LABELS[s]} (limit {STEP_LIMITS[s]})" for s in SUITES], "All 40 tasks", "95% CI (all)", "Δ vs Vanilla (all)"],
                      [[LABEL[m], *[f"{int(sm.loc[(s, m), 'successes'])}/{int(sm.loc[(s, m), 'episodes'])} = {100 * sm.loc[(s, m), 'success_rate']:.0f} %" for s in SUITES],
                        f"{int(om.loc[m, 'successes'])}/{int(om.loc[m, 'episodes'])} = {100 * om.loc[m, 'success_rate']:.1f} %",
                        f"[{100 * om.loc[m, 'success_rate_ci95_low']:.1f}, {100 * om.loc[m, 'success_rate_ci95_high']:.1f}]",
                        "–" if m == VANILLA else f"{100 * (om.loc[m, 'success_rate'] - om.loc[VANILLA, 'success_rate']):+.1f} pts"] for m in METHODS], ["l"] + ["r"] * 7)  # fmt: skip
    pr_md = _md_table(["Comparison", "Scope", "Pairs", "SR % from → to", "Δ pts [95% CI, task bootstrap]", "Both S / only-to / only-from / both F", "McNemar p", "Holm p",
                       "Tasks better / worse / tied"],
                      [[f"{LABEL[r['from']]} → {LABEL[r['to']]}", scope_label(r["scope"]), str(r["pairs"]), f"{100 * r['sr_from']:.1f} → {100 * r['sr_to']:.1f}",
                        f"{100 * r['sr_change']:+.1f} [{100 * r['bootstrap_ci95_low']:+.1f}, {100 * r['bootstrap_ci95_high']:+.1f}]",
                        f"{r['both_success']} / {r['improved']} / {r['regressed']} / {r['both_failure']}", f"{r['mcnemar_p']:.3f}", f"{r['mcnemar_p_holm']:.3f}",
                        f"{r['tasks_improved']} / {r['tasks_regressed']} / {r['tasks_tied']}"] for _, r in pr.iterrows()], ["l", "l"] + ["r"] * 7)  # fmt: skip
    st_md = _md_table(["Method", *[f"{scope_label(s)}: mean / median / p95 (n)" for s in [*SUITES, "all"]]],
                      [[LABEL[m], *[(lambda r: f"{F(r['success_step_mean'], '.0f')} / {F(r['success_step_median'], '.0f')} / {F(r['success_step_p95'], '.0f')} ({int(r['successes'])})")(
                          sm.loc[(s, m)] if s != "all" else om.loc[m]) for s in [*SUITES, "all"]]] for m in METHODS], ["l"] + ["r"] * 5)  # fmt: skip
    so = steps_p[steps_p["level"] == "overall"]
    so = so[[tuple(x) in PAIRS for x in zip(so["from"], so["to"], strict=True)]]
    ps_md = _md_table(["Comparison", "Both succeed", "Steps from → to (mean)", "Δ mean [95% CI]", "Δ median", "Faster / slower / equal", "Wilcoxon p"],
                      [[f"{LABEL[r['from']]} → {LABEL[r['to']]}", str(r["common_success_n"]), f"{F(r['steps_from_mean'], '.1f')} → {F(r['steps_to_mean'], '.1f')}",
                        f"{F(r['diff_mean'], '+.1f')} [{F(r['diff_ci95_low'], '+.1f')}, {F(r['diff_ci95_high'], '+.1f')}]", F(r["diff_median"], "+.1f"),
                        f"{r['to_faster_n']} / {r['to_slower_n']} / {r['equal_n']}", "< 0.001" if r["wilcoxon_p"] < 1e-3 else F(r["wilcoxon_p"], ".3f")]
                       for _, r in so.iterrows()], ["l"] + ["r"] * 6)  # fmt: skip
    bw = budgets.pivot_table(index=["suite", "budget"], columns="method", values="successes", aggfunc="first").reindex(columns=METHODS).reset_index()
    bw["order"] = bw["suite"].map({s: i for i, s in enumerate(SUITES)})
    bud_md = _md_table(["Suite", "Action budget T", *[f"{LABEL[m]}: successes within T (of 100)" for m in METHODS]],
                       [[metrics.SUITE_LABELS[r["suite"]], f"{int(r['budget'])}" + (" (suite limit)" if r["budget"] == STEP_LIMITS[r["suite"]] else "")
                         + (" (official limit)" if r["budget"] == OFFICIAL_LIMIT and STEP_LIMITS[r["suite"]] != OFFICIAL_LIMIT else ""),
                         *[str(int(r[m])) for m in METHODS]] for _, r in bw.sort_values(["order", "budget"]).iterrows()], ["l", "l"] + ["r"] * 3)  # fmt: skip
    cut_md = _md_table(["Action budget T", "Comparison", "Successes within T from → to (of 100)", "Only-to / only-from succeeds", "McNemar p (unadjusted)"],
                       [[f"{int(r['budget'])}" + (" (suite limit)" if r["budget"] == STEP_LIMITS["libero_10"] else " (official limit)" if r["budget"] == OFFICIAL_LIMIT else ""),
                         f"{LABEL[r['from']]} → {LABEL[r['to']]}", f"{r['both_success'] + r['regressed']} → {r['both_success'] + r['improved']}",
                         f"{r['improved']} / {r['regressed']}", f"{r['mcnemar_p']:.3f}"] for _, r in long_cut.iterrows()], ["l", "l", "r", "r", "r"])  # fmt: skip

    def lat_md(df: pd.DataFrame, extra: bool) -> str:
        head = ["Method", "Chunk mean / median / p95 ms", "d = ceil(mean x 20 Hz)", "Overhead vs Vanilla per chunk",
                *(["Overhead vs the same path without guidance"] if extra else []), "One guidance step: mean / median / p95 ms",
                "Guidance per chunk ms"] + (["Peak GPU memory GB (weights)"] if extra else ["Chunks", "GPUs"])  # fmt: skip
        rows = []
        for _, r in df.iterrows():
            guided = r["method"] in (QGF, AGF) and pd.notna(r["guidance_step_mean_ms"])
            rows.append([(BENCH_LABEL if extra else LABEL)[r["method"]], f"{r['chunk_mean_ms']:.1f} / {r['chunk_median_ms']:.1f} / {r['chunk_p95_ms']:.1f}",
                         str(int(r["delay_steps_at_20hz"])),
                         "–" if r["method"] == VANILLA else f"{r['overhead_vs_vanilla_ms']:+.1f} ms ({r['overhead_vs_vanilla_pct']:+.1f} %)",
                         *([F(None if pd.isna(r["overhead_vs_same_path_ms"]) else r["overhead_vs_same_path_ms"], "+.1f")] if extra else []),
                         f"{r['guidance_step_mean_ms']:.2f} / {r['guidance_step_median_ms']:.2f} / {r['guidance_step_p95_ms']:.2f}" if guided else "–",
                         f"{r['guidance_per_chunk_mean_ms']:.1f}" if guided else "–",
                         *([f"{r['peak_mem_allocated_gb']:.3f} ({F(r['allocated_before_gb'], '.3f')})"] if extra else [str(int(r["chunks"])), ", ".join(r["gpus"])])])  # fmt: skip
        return _md_table(head, rows, ["l"] + ["r"] * (len(head) - 1))

    cost_md = _md_table(["Method", "Policy calls / episode", "Inference / episode (s)", "Inference / success (s)", "GPU peak in rollouts (GB)", "Episode steps (mean)", "Timeouts"],
                        [[LABEL[m], f"{om.loc[m, 'policy_calls_per_episode']:.1f}", f"{om.loc[m, 'inference_time_per_episode_s']:.1f}", F(om.loc[m, "inference_cost_per_success_s"], ".1f"),
                          F(om.loc[m, "gpu_peak_mem_allocated_gb"], ".3f"), f"{om.loc[m, 'episode_steps_mean']:.1f}", str(int(om.loc[m, "timeouts"]))] for m in METHODS], ["l"] + ["r"] * 6)  # fmt: skip
    ratio_md = _md_table(["Method", "Suite", "w", "Chunks", "|g| / |v| per chunk: mean / median / p95 / max (%)", "Largest single step (%)", "w x |g| / |v| mean / p95 (%)",
                          "|g| mean", "|v| mean", "Flow steps with the official bound active"],
                         [[LABEL[r["method"]], scope_label(r["suite"]), F(None if pd.isna(r["weight"]) else r["weight"], "g"), str(r["chunks"]),
                           f"{100 * r['ratio_mean']:.2f} / {100 * r['ratio_median']:.2f} / {100 * r['ratio_p95']:.2f} / {100 * r['ratio_chunk_mean_max']:.2f}",
                           f"{100 * r['ratio_step_max']:.1f}", f"{100 * r['weighted_ratio_mean']:.2f} / {100 * r['weighted_ratio_p95']:.2f}", f"{r['guidance_norm_mean']:.3f}",
                           f"{r['velocity_norm_mean']:.2f}", f"{r['clip_active_steps']} of {r['guided_steps']} ({r['chunks_with_active_clip']} chunks)"] for _, r in ratio.iterrows()],
                         ["l", "l"] + ["r"] * 8)  # fmt: skip
    task_md = _md_table(["Suite", "Task", "Instruction", *[LABEL[m] for m in METHODS], "QGF − Vanilla", "AGF − Vanilla"],
                        [[metrics.SUITE_LABELS[r["suite"]], str(r["task_id"]), str(r["task_description"]), *[str(int(r[m])) for m in METHODS],
                          f"{int(r[f'{QGF}_minus_vanilla']):+d}", f"{int(r[f'{AGF}_minus_vanilla']):+d}"] for _, r in tasks.iterrows()], ["l", "r", "l"] + ["r"] * 5)  # fmt: skip
    paper_md = _md_table(["Suite", "Method", "Paper Table 2: 10 tasks x 50 episodes; released code: 300 steps (Δ vs Base)", "Here: 10 tasks x 10 episodes, suite limit [95% CI] (Δ vs Vanilla)", "Here, cut at 300 steps"],
                         [[metrics.SUITE_LABELS[r["suite"]], LABEL[r["method"]], f"{r['paper_pct']:.1f} ({r['paper_delta_vs_base_pts']:+.1f})",
                           f"{r['ours_pct']:.0f} [{r['ours_ci_low']:.0f}, {r['ours_ci_high']:.0f}] ({r['ours_delta_vs_vanilla_pts']:+.0f})", "– (limit 280)" if pd.isna(r["ours_at_300_steps_pct"]) else f"{r['ours_at_300_steps_pct']:.0f}"]
                          for _, r in paper.iterrows()], ["l", "l", "r", "r", "r"])  # fmt: skip
    pp_rows = []
    for (a, b), by in PAPER_PAIRED.items():
        for s in [*SUITES, "all"]:
            r = pr[(pr["from"] == a) & (pr["to"] == b) & (pr["scope"] == s)].iloc[0]
            pp_rows.append([f"{LABEL[a]} → {LABEL[b]}", scope_label(s), f"{by[s][0]:+.1f} (p {by[s][1]:.3g}; {2000 if s == 'all' else 500} pairs)",
                            f"{100 * r['sr_change']:+.1f} [{100 * r['bootstrap_ci95_low']:+.1f}, {100 * r['bootstrap_ci95_high']:+.1f}] (p {r['mcnemar_p']:.3f}; {r['pairs']} pairs)"])
    pp_md = _md_table(["Comparison", "Scope", "Paper Table 9: Δ pts", "Here: Δ pts [95% CI]"], pp_rows, ["l", "l", "r", "r"])
    e8_md = "EXP008 tables not found.\n" if e8 is None else _md_table(
        ["Suite, task 0", "Method", "EXP008: official pipeline, 50 episodes, 300 steps", "EXP009: our pipeline, 10 episodes, suite limit", "EXP009 successes by step 300"],
        [[metrics.SUITE_LABELS[r["suite"]], LABEL[r["method"]], f"{r['exp008_successes']}/{r['exp008_episodes']} = {r['exp008_pct']:.0f} %",
          f"{r['exp009_successes']}/{r['exp009_episodes']} = {r['exp009_pct']:.0f} %", str(r["exp009_successes_by_300_steps"])] for _, r in e8.iterrows()], ["l", "l", "r", "r", "r"])  # fmt: skip
    gate_md = _md_table(["Check", "Passed"], [["integrity: every episode once, init state = episode index, success = rollout check", str(report["integrity"]["passed"])],
                                              ["pairing: reset seed, sampling seed, init state vector, init images across the arms", str(report["integrity"]["pairing_passed"])],
                                              *[[k, str(v)] for k, v in report["protocol"]["checks"].items()]], ["l", "l"])  # fmt: skip
    pairing = report["integrity"]["pairing"]
    gate_md += ("\nPairing detail: " + "; ".join(f"{k} {v['identical_across_methods']}/{v['of']}" for k, v in pairing.items())
                + f". Commits of the runs: {report['protocol']['commits_used']}; dirty runs: {len(report['integrity']['dirty_runs_used'])}. "
                + f"Guided flow steps: {report['protocol']['guided_flow_steps']}; steps with the official clip / clamp active: {report['protocol']['clip_or_clamp_active_steps']}.\n")
    bench_md = ("TBD (separate benchmark not run)\n" if bench is None else
                f"{bench_meta['gpu']} (CUDA_VISIBLE_DEVICES={bench_meta['cuda_visible_devices']}), {bench_meta['n_inputs']} inputs ({', '.join(bench_meta['inputs'])}), "
                f"{bench_meta['n_timed_per_input']} timed calls per input and method after {bench_meta['n_warmup']} warm-up calls, the same noise for every method, "
                f"CUDA-synchronised; run `{Path(bench_meta['run_dir']).name}`.\n\n" + lat_md(bench, True))  # fmt: skip
    md = ("# EXP009 — official QGF and AGF M=4 on the official base policy, 40 LIBERO tasks: tables\n\n"
          "Generated by `python -m qguided_rtc.analysis.official_guidance_evaluation`. Base policy `HuggingFaceVLA/smolvla_libero`, our LeRobot v0.7.0 pipeline, ideal sync "
          "(the simulator waits for the policy: no success rate below contains any effect of inference time), 10 of 50 actions executed per chunk, 10 episodes per task "
          "(init states 0-9), seed 42, suite limits 280 / 280 / 300 / 520, Table 10 suite-level weights, released guidance code.\n"
          "\n## 1. Gate\n\n" + gate_md
          + "\n## 2. Success rate\n\n" + sr_md
          + "\n## 3. Paired outcomes (same task, init state, reset seed and sampling seed)\n\n" + pr_md
          + "\nExact McNemar test on the discordant pairs; Holm within two families (the 3 pooled tests, the 12 suite-level tests); CI of ΔSR: bootstrap over tasks (10,000 resamples).\n"
          + "\n## 4. Success steps (successful episodes only)\n\n" + st_md + "\nEpisodes that succeed under both methods of a pair:\n\n" + ps_md
          + "\n## 5. Success within an action budget (recorded rollouts cut at T)\n\n" + bud_md
          + "\nLong, paired, with success counted only up to T:\n\n" + cut_md
          + "\n## 6. Latency recorded in the rollouts (one job per GPU, four jobs on the machine)\n\n" + lat_md(roll, False)
          + "\nTimer: the scheduler's, around one chunk request (pre-processing, prefix, 10 flow steps, guidance). Section 13 uses the runner's timer inside the policy "
          "call, a few ms shorter. Ideal sync: none of this time reaches the simulator.\n"
          + "\n## 7. Latency in the separate benchmark (one GPU, same inputs and noise for every method)\n\n" + bench_md
          + "\n## 8. Inference cost in the rollouts\n\n" + cost_md
          + "\n## 9. Guidance norm relative to the base velocity norm (guided region: chunk indices 0-9, action dims 0-6)\n\n" + ratio_md
          + "\n## 10. Task-level success (of 10 episodes)\n\n" + task_md
          + "\n## 11. Next to the AGF paper (different protocol and sample size)\n\n" + paper_md + "\n" + pp_md
          + "\n## 12. Next to EXP008 (task 0 of each suite; reference only)\n\n" + e8_md
          + "\n## 13. Shared metric table (analysis.metrics)\n\n" + metrics.master_markdown(overall_m, LABEL))  # fmt: skip
    Path(f"{tp}_results.md").write_text(md)
    written = figures(fp, suite_m, overall_m, pr, curve, roll, bench, chunks, tasks)
    Path(f"{tp}_analysis.json").write_text(json.dumps({
        "gate": report, "overall": overall_m.to_dict("records"), "suite": suite_m.to_dict("records"), "paired": pr.to_dict("records"),
        "paired_success_steps": so.to_dict("records"), "success_vs_action_budget": budgets.to_dict("records"), "long_paired_within_budget": long_cut.to_dict("records"), "latency_rollout": roll.to_dict("records"),
        "latency_benchmark": None if bench is None else bench.to_dict("records"), "latency_benchmark_settings": bench_meta,
        "guidance_velocity_ratio": ratio.to_dict("records"), "paper_comparison": paper.to_dict("records"), "paper": {"table2": PAPER_SUITE, "table9": {f"{a}->{b}": v for (a, b), v in PAPER_PAIRED.items()}},
        "exp008_comparison": None if e8 is None else e8.to_dict("records"), "step_limits": STEP_LIMITS}, indent=2, default=str))  # fmt: skip
    print(f"[analysis] EXP009 tables -> {tp}_*; figures -> {written}")


if __name__ == "__main__":
    main()
