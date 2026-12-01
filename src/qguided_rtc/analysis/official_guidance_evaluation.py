"""Analyse EXP009: official QGF and AGF (M = 4) on the official AGF base policy in our evaluation pipeline.

Arms (configs/experiment/exp009_*.yaml), paired by episode (same task, init state, reset seed, sampling seed):
  vanilla_s10   HuggingFaceVLA/smolvla_libero, ideal sync, 10 of 50 actions executed per chunk
  qgf_s10       + official QGF  (official critic of the task, Table 10 suite weight)
  agf_m4_s10    + official AGF M = 4 (official guidance network of the task, Table 10 suite weight)
  *_w0_s10      (verify run only) the two guidance paths at weight 0: must reproduce vanilla action for action

Gate (`--gate-only`, also the first step of the full analysis): the pipeline's integrity and pairing gate
(horizon_sweep.check_integrity: every episode present once, init state = episode index, identical reset seed, sampling
seed and initial observation across arms) plus the protocol checks of this experiment: suite step limits, termination
at success or exactly at the limit, one chunk per 10 executed actions, 10 guided flow steps per chunk with a finite
guidance vector, the Table 10 weight of the episode's suite, official checkpoints with the release's md5, and the
weight-0 arms equal to vanilla.

Usage:  python -m qguided_rtc.analysis.official_guidance_evaluation --config exp009_verify --gate-only
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import qguided_rtc
from qguided_rtc.analysis.horizon_sweep import check_integrity, load_sweep
from qguided_rtc.evaluation.sweep import arm_overrides, list_suite_tasks, sweep_arms
from qguided_rtc.utils.config import load_experiment_config

REPO_ROOT = Path(qguided_rtc.__file__).resolve().parents[2]
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
STEP_LIMITS = {"libero_spatial": 280, "libero_object": 280, "libero_goal": 300, "libero_10": 520}  # as EXP002-EXP007
VANILLA, QGF, AGF = "vanilla_s10", "qgf_s10", "agf_m4_s10"
METHODS = [VANILLA, QGF, AGF]
ZERO_ARMS = {"qgf_w0_s10": QGF, "agf_m4_w0_s10": AGF}  # verify run: guidance path at weight 0
HORIZON = 10


def load_config(stem: str) -> dict:
    return load_experiment_config(REPO_ROOT / "configs/experiment" / f"{stem}.yaml")


def arm_guidance(cfg: dict, arm: str) -> dict:
    """Resolved guidance block of one arm (method file + the arm's overrides)."""
    spec = next(a for a in sweep_arms(cfg) if a["name"] == arm)
    return load_experiment_config(cfg["config_files"]["experiment"], arm_overrides(spec), groups={"method": spec["method"]})["method"]["guidance"]


def executed_actions(row: pd.Series) -> np.ndarray:
    with np.load(Path(row["run_dir"]) / row["trajectory_path"], allow_pickle=True) as z:
        return z["executed_actions_norm"]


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
    for zero in [a for a in arms if a in ZERO_ARMS]:  # weight 0 must be the base policy, action for action
        ids = sorted(set(ep[ep["method"] == zero]["episode_id"]) & set(ep[ep["method"] == VANILLA]["episode_id"]))
        same_outcome = all(wide.loc[(zero, i), "success"] == wide.loc[(VANILLA, i), "success"] and wide.loc[(zero, i), "n_steps"] == wide.loc[(VANILLA, i), "n_steps"] for i in ids)
        diffs = []
        for i in ids:
            a, b = executed_actions(wide.loc[(zero, i)]), executed_actions(wide.loc[(VANILLA, i)])
            diffs.append(float(np.abs(a - b).max()) if a.shape == b.shape else float("inf"))
        checks[f"{zero}_equals_vanilla"] = bool(ids) and same_outcome and max(diffs) == 0.0
        detail[zero] = {"episodes": len(ids), "same_outcome_and_steps": same_outcome, "max_abs_action_diff": max(diffs) if diffs else None,
                        "first_chunk_fingerprint_equal": int(sum(wide.loc[(zero, i), "first_chunk_fingerprint"] == wide.loc[(VANILLA, i), "first_chunk_fingerprint"] for i in ids))}  # fmt: skip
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


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--config", default="exp009_official_guidance", help="experiment config stem (exp009_verify | exp009_official_guidance)")
    cli.add_argument("--gate-only", action="store_true")
    cli.add_argument("--reports-dir", type=Path, default=REPO_ROOT / "reports")
    args = cli.parse_args(argv)
    report, ep, _, _ = gate(args.config)
    tables = args.reports_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.config == "exp009_official_guidance" else "_" + args.config.removeprefix("exp009_")
    (tables / f"EXP009{suffix}_integrity.json").write_text(json.dumps(report, indent=2, default=str))
    per = {m: v["passed"] for m, v in report["integrity"]["per_method"].items()}
    print(f"[gate] {args.config}: integrity {report['integrity']['passed']} (per arm {per}, pairing {report['integrity']['pairing_passed']}), "
          f"protocol {report['protocol']['passed']} {[k for k, v in report['protocol']['checks'].items() if not v] or ''}")
    print(f"[gate] success per arm: {report['success']}")
    if not report["passed"]:
        raise SystemExit("[gate] EXP009 gate failed")
    if not args.gate_only:
        raise SystemExit("[analysis] full analysis not available in this revision (gate only)")


if __name__ == "__main__":
    main()
