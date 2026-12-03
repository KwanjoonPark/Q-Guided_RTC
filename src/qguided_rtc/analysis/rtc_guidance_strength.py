"""Analyse EXP011: RTC-Identity with max guidance weight beta = 1, 3, 10 (new) and 5 (EXP010's rtc_s10 / rtc_s25, reused)
at s = 10 / 25 on the official AGF base policy, measured latency, action budget; EXP010's naive async is the reference
without an RTC correction.

Arm names: rtc_b<beta>_s<horizon> (main and measured verify run); the fixed-delay verify run adds _d<d>, _rerun (second
run), rtc_b0 (beta = 1e-30: the correction is below float resolution), rtc_s*_d* (beta = 5, EXP010's arm names) and
naive_s*_d*. beta is the upper bound of LeRobot's flow-time dependent guidance weight (guidance/rtc.py).

Gate (`--gate-only`), per config:
  integrity   every episode once, init state = episode index, success = the rollout's check; the same reset seed,
              sampling seed and initial observation in every arm (horizon_sweep.check_integrity)
  invariants  of every recorded episode, from its trajectory (guided_realtime_evaluation.check_episode): counters,
              termination at success or at the action budget, first chunk, time alignment, requests (at index s, or at
              release when d > s), delays, RTC prefix and delay estimate, underflow, video frames
  settings    measured-latency arms: the resolved policy, benchmark, evaluation and method settings of every run against
              EXP010's recorded RTC run of the same horizon and suite; only method.rtc.max_guidance_weight differs
              (method.execution.shadow_rtc_betas is the probe switch added for this experiment, off)
  strength    of every recorded episode: 10 guided flow steps on every later chunk and none on the first; the guidance
              weight LeRobot applied in every flow step = min(beta, ((1 - tau)^2 + tau^2) / (tau (1 - tau))); beta =
              1e-30: the RTC term is exactly zero; probe arms: the probe at the arm's own beta is the executed chunk bit
              for bit, at beta = 0 its RTC term is zero, and every probe weight follows the same rule
  first chunk measured-latency arms: the first chunk of an episode has no prefix and must equal EXP010's RTC run of the
              same horizon on every episode with an identical initial observation
  equalities  exp011_verify_fixed only (identical delay schedule; rules as in guided_realtime_evaluation): beta = 5 at
              this commit = EXP010's run, beta = 1e-30 = naive async, and other betas differ from beta = 5
Usage:  python -m qguided_rtc.analysis.rtc_guidance_strength --config exp011_verify_fixed --gate-only
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from qguided_rtc.analysis import guided_realtime_evaluation as G
from qguided_rtc.analysis.horizon_sweep import check_integrity, load_sweep
from qguided_rtc.evaluation.sweep import list_suite_tasks, select_arms, sweep_arms

REPO_ROOT = G.REPO_ROOT
REFERENCE_BETA = 5.0  # EXP010
SECTIONS = ("policy", "benchmark", "seed", "latency", "eval", "method")  # of a run's resolved experiment config
ALLOWED = {"method.rtc.max_guidance_weight", "method.execution.shadow_rtc_betas", "method.name", "eval.task_ids", "eval.n_episodes"}
# exp011_verify_fixed: executed actions that must coincide / must differ under the same fixed delay schedule
EQUAL = [("rtc_s10_d18", "exp010:rtc_s10_d18"), ("naive_s10_d18", "exp010:naive_s10_d18"), ("rtc_b0_s10_d18", "naive_s10_d18"),
         ("rtc_b0_s25_d27", "naive_s25_d27")]  # fmt: skip
REPORTED = [("rtc_s25_d27", "exp010:rtc_s25_d27"), ("naive_s25_d27", "exp010:naive_s25_d27")]  # EXP010 recorded no input images there
DIFFERENT = [("rtc_b0_s10_d18", "rtc_s10_d18"), ("rtc_b0_s25_d27", "rtc_s25_d27"),
             *[(f"rtc_b{b}_s{s}_d20", f"rtc_b5_s{s}_d20") for s in (10, 25) for b in (1, 3, 10)]]  # fmt: skip


def free_weight(time: float) -> float:
    """The paper's guidance weight before the bound beta: ((1 - tau)^2 + tau^2) / (tau (1 - tau)), tau = 1 - time."""
    tau = 1.0 - time
    return math.inf if tau <= 0 else ((1 - tau) ** 2 + tau**2) / (tau * (1 - tau))


def expected_weights(beta: float, times: np.ndarray) -> np.ndarray:
    return np.array([min(beta, free_weight(float(t))) for t in times])


def beta_of(method: dict) -> float | None:
    """Max guidance weight of an arm's resolved method block (None: no RTC)."""
    return float(method["rtc"]["max_guidance_weight"]) if method["rtc"]["enabled"] else None


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        out.update(_flat(v, f"{prefix}{k}.") if isinstance(v, dict) else {f"{prefix}{k}": v})
    return out


def _resolved(run_dir: str) -> dict:
    cfg = yaml.safe_load((Path(run_dir) / "config_resolved.yaml").read_text())
    return {**_flat({k: cfg["experiment"][k] for k in SECTIONS}), **_flat(cfg["checked_policy_fields"], "checked_policy_fields.")}


# ---------------------------------------------------------------------------------------------- gate
def settings(ep: pd.DataFrame, config: dict, reference: pd.DataFrame) -> dict:
    """Measured-latency RTC arms against EXP010's recorded RTC run of the same horizon and suite (a job runs one suite): what
    differs in the resolved settings."""
    out = {}
    for arm in [a["name"] for a in sweep_arms(config)]:
        method, runs = G.arm_method(config, arm), sorted(set(ep[ep["method"] == arm]["run_dir"]))
        if method["execution"]["delay_source"] != "measured" or not runs:
            continue
        old_runs = {tuple(_resolved(r)["eval.suites"]): r for r in sorted(set(reference[reference["method"] == f"rtc_s{method['execution']['horizon']}"]["run_dir"]))}
        differing, unmatched = {}, []
        for run in runs:
            new = _resolved(run)
            if tuple(new["eval.suites"]) not in old_runs:
                unmatched.append(Path(run).name)
                continue
            old = _resolved(old_runs[tuple(new["eval.suites"])])
            differing.update({k: {"exp010": old.get(k), "exp011": new.get(k)} for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)})
        beta = beta_of(method)
        want_beta = "method.rtc.max_guidance_weight" in differing if beta != REFERENCE_BETA else "method.rtc.max_guidance_weight" not in differing
        out[arm] = {"reference_runs": {"/".join(k): Path(v).name for k, v in old_runs.items()}, "runs_without_reference": unmatched, "beta": beta,
                    "differences": differing,
                    "passed": (not unmatched and set(differing) <= ALLOWED and want_beta
                               and differing.get("method.execution.shadow_rtc_betas", {}).get("exp011") is None)}  # fmt: skip
    return out


def check_strength(r: pd.Series, method: dict) -> tuple[dict[str, bool], dict]:
    """Guidance weights and RTC term of one recorded RTC episode, from its trajectory (see the module docstring)."""
    beta = beta_of(method)
    with np.load(Path(r["run_dir"]) / r["trajectory_path"], allow_pickle=True) as z:
        steps, weights, times, corr = z["chunk_rtc_steps"], z["chunk_rtc_weight_by_step"], z["chunk_rtc_flow_time_by_step"], z["chunk_rtc_corr_norm"]
        chunks = z["chunks_norm"]
        probe = {k: z[k] for k in z.files if "shadow_rtc" in k}
    later = np.arange(1, len(steps))
    want = np.stack([expected_weights(beta, t) for t in times[later]]) if len(later) else np.zeros((0, G.FLOW_STEPS))
    at_beta = (weights[later] == np.float32(beta)).sum(axis=1) if len(later) else np.zeros(0, int)
    ok = {"guided_steps": steps[0] == 0 and bool(np.all(steps[later] == G.FLOW_STEPS)) and bool(np.isnan(weights[0]).all()),
          "weights": bool(np.allclose(weights[later], want, rtol=1e-5, atol=0.0)),
          "rtc_term": bool(np.all(corr[later] > 0)) if beta >= 1e-6 else bool(np.all(corr[later] == 0.0))}  # fmt: skip
    wanted = method["execution"].get("shadow_rtc_betas")
    ok["probe"] = bool(probe) == bool(wanted)
    if probe and wanted:
        betas, actions = probe["shadow_rtc_betas"], probe["chunk_shadow_rtc_actions"]
        own = int(np.flatnonzero(betas == beta)[0])
        ok["probe"] = (list(betas) == [float(b) for b in wanted] and bool(np.isnan(actions[0]).all())
                       and all(np.array_equal(actions[c, own], chunks[c]) for c in later)
                       and all(np.allclose(probe["chunk_shadow_rtc_rtc_weight_by_step"][c, j], expected_weights(b, times[c]), rtol=1e-5, atol=0.0)
                               for c in later for j, b in enumerate(betas))
                       and bool(np.all(probe["chunk_shadow_rtc_rtc_corr_norm_by_step"][later][:, betas == 0] == 0.0)))  # fmt: skip
    return ok, {"later_chunks": len(later), "steps_at_beta": int(at_beta.sum()), "guided_steps": int(G.FLOW_STEPS * len(later)),
                "probed_chunks": len(later) if (probe and wanted) else 0}  # fmt: skip


def strength(ep: pd.DataFrame, config: dict) -> dict:
    out = {}
    for arm in [a["name"] for a in sweep_arms(config)]:
        e, method = ep[ep["method"] == arm], G.arm_method(config, arm)
        if not len(e) or beta_of(method) is None:
            continue
        failures, totals = [], {}
        for _, r in e.iterrows():
            ok, stats = check_strength(r, method)
            for k, v in stats.items():
                totals[k] = totals.get(k, 0) + v
            if not all(ok.values()):
                failures.append({"episode_id": r["episode_id"], "failed": [k for k, v in ok.items() if not v]})
        out[arm] = {"beta": beta_of(method), "episodes": len(e), "failures": failures, "passed": not failures, **totals,
                    "share_of_steps_at_beta": totals["steps_at_beta"] / totals["guided_steps"] if totals["guided_steps"] else np.nan}  # fmt: skip
    return out


def first_chunks(ep: pd.DataFrame, config: dict, reference: pd.DataFrame) -> dict:
    """Measured-latency arms: the episode's first chunk (no prefix, so no RTC term) against EXP010's RTC run of the same horizon."""
    out = {}
    for arm in [a["name"] for a in sweep_arms(config)]:
        method, e = G.arm_method(config, arm), ep[ep["method"] == arm].set_index("episode_id")
        if method["execution"]["delay_source"] != "measured" or not len(e):
            continue
        ref = reference[reference["method"] == f"rtc_s{method['execution']['horizon']}"].set_index("episode_id")
        ids = e.index.intersection(ref.index)
        obs = (e.loc[ids, "init_obs_fingerprint"] == ref.loc[ids, "init_obs_fingerprint"]).to_numpy()
        chunk = (e.loc[ids, "first_chunk_fingerprint"] == ref.loc[ids, "first_chunk_fingerprint"]).to_numpy()
        out[arm] = {"episodes": len(ids), "initial_observation_identical": int(obs.sum()), "first_chunk_identical": int(chunk.sum()),
                    "first_chunk_differs_same_observation": int((obs & ~chunk).sum()),
                    "passed": len(ids) == len(e) and not (obs & ~chunk).any() and bool(obs.any())}  # fmt: skip
    return out


def equalities(ep: pd.DataFrame) -> dict:
    """exp011_verify_fixed: executed actions of arm pairs under one fixed delay schedule; "exp010:" = EXP010's verify_fixed run."""
    old, _, _ = load_sweep(G.cfg("exp010_verify_fixed"))
    both = pd.concat([ep, old.assign(method="exp010:" + old["method"])], ignore_index=True)
    by = lambda m: both[both["method"] == m]  # noqa: E731
    checks: dict = {}
    for a, b in EQUAL:
        checks[f"{a} == {b}"] = {**G.compare_runs(both, a, b), "must_be": "identical"}
    for a, b in REPORTED:
        checks[f"{a} ~ {b}"] = {**G.compare(by(a), by(b)), "must_be": "reported"}
    for a, b in DIFFERENT:
        checks[f"{a} != {b}"] = {**G.compare(by(a), by(b)), "must_be": "different"}
    for arm in sorted(set(ep["method"])):  # the same configuration twice: how often identical runs split (informative)
        if arm + "_rerun" in set(ep["method"]):
            checks[f"{arm} ~ {arm}_rerun"] = {**G.compare(by(arm), by(arm + "_rerun")), "must_be": "reported"}
    return G.judge(checks)


def gate(stem: str, arms: str | None = None) -> tuple[dict, pd.DataFrame, pd.DataFrame, dict]:
    """Gate of one config; a comma-separated list of arm names restricts it to the arms that have been run so far."""
    config = select_arms(G.cfg(stem), arms)
    ep, tk, sources = load_sweep(config)
    wanted = config["eval"]["task_ids"]
    tasks = [t for t in list_suite_tasks(config["eval"]["suites"]) if wanted is None or t["task_id"] in wanted]
    integrity = check_integrity(config, ep, sources, tasks)
    report = {"config": stem, "arms": [a["name"] for a in sweep_arms(config)], "integrity": integrity}
    if len(ep):
        reference, _, _ = load_sweep(select_arms(G.cfg("exp010_phase_a"), "rtc_s10,rtc_s25"))
        report.update(invariants=G.invariants(ep, config), settings=settings(ep, config, reference), strength=strength(ep, config),
                      first_chunk=first_chunks(ep, config, reference), equalities=equalities(ep) if stem == "exp011_verify_fixed" else {},
                      success={m: f"{int(g['success'].sum())}/{len(g)}" for m, g in ep.groupby("method", sort=False)})  # fmt: skip
    parts = [report.get(k) for k in ("invariants", "settings", "strength", "first_chunk", "equalities")]
    report["passed"] = bool(integrity["passed"] and report.get("invariants") and all(v["passed"] for part in parts for v in (part or {}).values()))
    return report, ep, tk, config


def print_gate(report: dict) -> None:
    integ = report["integrity"]
    print(f"[gate] {report['config']}: passed {report['passed']} | integrity {integ['passed']} (pairing {integ['pairing_passed']}; "
          f"commits {[c[:7] for c in integ['commits_used']]}; dirty runs {len(integ['dirty_runs_used'])})")
    for arm, v in report.get("invariants", {}).items():
        st, se, fc = report["strength"].get(arm), report["settings"].get(arm), report["first_chunk"].get(arm)
        flag = "ok  " if (v["passed"] and all(x is None or x["passed"] for x in (st, se, fc))) else "FAIL"
        print(f"  {flag} {arm:22s} ep {v['episodes']:3d} SR {v['successes']}/{v['episodes']} chunks {v['chunks']:5d} late {v['late_chunks']:5d} "
              f"miss {v['deadline_misses']:4d} underflow {v['underflow_steps']:4d}"
              + (f" | beta {st['beta']:g}: steps at beta {100 * st['share_of_steps_at_beta']:.0f} %" + (f", probed chunks {st['probed_chunks']}" if st["probed_chunks"] else "") if st else "")
              + (f" | settings differ in {sorted(se['differences'])}" if se else "")
              + (f" | first chunk = EXP010 {fc['first_chunk_identical']}/{fc['episodes']} (obs {fc['initial_observation_identical']})" if fc else "")
              + (f"  {v['failures'][:3]}" if v["failures"] else "") + (f"  {st['failures'][:3]}" if st and st["failures"] else ""))
    for name, c in report.get("equalities", {}).items():
        note = ""
        if c["must_be"] != "different" and c["splits"]:
            recorded = [sp for sp in c["splits"] if sp.get("observation_recorded")]
            note = (f"| splits {len(c['splits'])}, recorded {len(recorded)}: image values differing {[sp['image_values_differing'] for sp in recorded]}"
                    + (f" | render-noise only: {c['explained_by_render_noise']}, unexplained: {c['unexplained']}" if "unexplained" in c else ""))
        print(f"  {'ok  ' if c['passed'] else 'FAIL'} {name}: identical {c['identical']}/{c['episodes']} {note}")


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--config", required=True, help="exp011_verify_fixed | exp011_verify_measured | exp011_rtc_guidance_strength")
    cli.add_argument("--gate-only", action="store_true", required=True)
    cli.add_argument("--arms", help="gate only these arms (comma-separated), e.g. while the other arms are still pending")
    cli.add_argument("--reports-dir", type=Path, default=REPO_ROOT / "reports")
    args = cli.parse_args(argv)
    tables = args.reports_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    report, _, _, _ = gate(args.config, args.arms)
    (tables / f"EXP011_{args.config.removeprefix('exp011_')}_integrity.json").write_text(json.dumps(report, indent=2, default=str))
    print_gate(report)
    if not report["passed"]:
        raise SystemExit(f"[gate] {args.config} failed")


if __name__ == "__main__":
    main()
