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
Full analysis (no --gate-only; --source main reads EXP010's naive_s* / rtc_s* and exp011_rtc_guidance_strength; --source
verify reads exp011_verify_measured, to test the pipeline): 10 conditions = naive async and RTC at beta = 1, 3, 5, 10, at
s = 10 and 25. One action-budget rollout per episode; the time-constrained outcome is the same rollout cut at the suite
limit in env steps, and SR(T) comes from the recorded success times.
Tables: success (suites, action budget, time-constrained, SR(T)), master metrics, paired comparisons (exact McNemar,
Holm per family: beta against 5, the other beta pairs, naive async against every beta, s = 25 against s = 10; bootstrap
over tasks), the horizon effect dSR(beta) = SR(s = 10) - SR(s = 25) and its interaction with beta = 5, action continuity
and RTC correction by region of the chunk (frozen / intermediate / new), guidance weight per flow step, real-time
quantities (latency, delay, re-planning interval, late chunks, deadline misses, delay-estimate error, underflow, holds),
chunk latency and delay per rollout job (one condition on one suite), the action variation at the end of failed
episodes (exploratory),
suite-level comparisons, the episodes only one of two betas solves, and from exp011_verify_fixed the same-input probe
and the fixed-delay rollouts per beta.
Outputs: reports/tables/EXP011_*.{md,csv,json}, reports/figures/EXP011_fig1-14 (+ _data.csv)
Usage:  python -m qguided_rtc.analysis.rtc_guidance_strength --config exp011_verify_fixed --gate-only
        python -m qguided_rtc.analysis.rtc_guidance_strength            # gate of the main run + tables + figures
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from qguided_rtc.analysis import budget_matched_evaluation as B
from qguided_rtc.analysis import guided_realtime_evaluation as G
from qguided_rtc.analysis import metrics
from qguided_rtc.analysis.horizon_sweep import _md_table, check_integrity, holm, load_sweep
from qguided_rtc.analysis.plotting import GRID, INK, INK_2, METHOD_COLORS, SEQ_BLUE, errbar, save, style
from qguided_rtc.analysis.rtc_evaluation import paired_table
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


# ---------------------------------------------------------------------------------------------- conditions
BETAS, HORIZONS, SUITES, H, CONTROL_HZ = (1.0, 3.0, 5.0, 10.0), (10, 25), G.SUITES, G.H, G.CONTROL_HZ
F = metrics._fmt


def _signed(v: float) -> str:
    """Signed number with one decimal; a value that rounds to zero is +0.0, never -0.0."""
    return f"{round(float(v), 1) + 0.0:+.1f}"


def cond(beta: float | None, s: int) -> str:
    """Condition name: EXP010's naive_s* (no RTC), EXP010's rtc_s* (beta = 5), EXP011's rtc_b<beta>_s*."""
    if beta is None:
        return f"naive_s{s}"
    return f"rtc_s{s}" if beta == REFERENCE_BETA else f"rtc_b{beta:g}_s{s}"


ORDER = [cond(b, s) for s in HORIZONS for b in (None, *BETAS)]
INFO = {cond(b, s): {"exec": "naive" if b is None else "rtc", "beta": np.nan if b is None else b, "horizon": s} for s in HORIZONS for b in (None, *BETAS)}
LABEL = {m: (f"Naive-S{i['horizon']}" if i["exec"] == "naive" else f"RTC β={i['beta']:g}-S{i['horizon']}") for m, i in INFO.items()}
PROTO = {m: i["exec"] for m, i in INFO.items()}  # names of B.master
# (config, arms, rename): EXP010's naive async and RTC (beta = 5) are reused; the verify run has beta = 5 at this commit
SOURCES = {"main": [("exp010_phase_a", "naive_s10,naive_s25,rtc_s10,rtc_s25", {}), ("exp011_rtc_guidance_strength", None, {})],
           "verify": [("exp011_verify_measured", None, {"rtc_b5_s10": "rtc_s10", "rtc_b5_s25": "rtc_s25"})]}  # fmt: skip
PROBE_ARMS, FIXED_ARMS = "rtc_b5_s10_d20,rtc_b5_s25_d20", [f"rtc_b{b}_s{s}_d20" for s in HORIZONS for b in (1, 3, 5, 10)]
HORIZON_COLOR = {10: METHOD_COLORS[0], 25: METHOD_COLORS[1]}  # two categorical slots of the reference palette
BETA_COLOR = dict(zip(BETAS, (SEQ_BLUE[3], SEQ_BLUE[4], SEQ_BLUE[6], SEQ_BLUE[7]), strict=True))  # ordinal: one hue, light to dark
REGIONS = ("frozen", "intermediate", "new")


def load_conditions(source: str) -> dict:
    """Episodes / tasks of every condition that has runs, under the condition names above, and the joint gate."""
    eps, tks, sources, last = [], [], {"used": [], "duplicates": [], "runs": {}}, None
    for stem, arms, rename in SOURCES[source]:
        config = select_arms(G.cfg(stem), arms)
        ep, tk, src = load_sweep(config)
        if not len(ep):
            continue
        eps.append(ep.assign(method=ep["method"].replace(rename)))
        tks.append(tk.assign(method=tk["method"].replace(rename)))
        for u in src["used"]:
            u["method"] = rename.get(u["method"], u["method"])
        for k in ("used", "duplicates"):
            sources[k] += src[k]
        sources["runs"].update(src["runs"])
        last = config
    ep, tk = pd.concat(eps, ignore_index=True), pd.concat(tks, ignore_index=True)
    methods = [m for m in ORDER if m in set(ep["method"])]
    wanted = last["eval"]["task_ids"]
    tasks = [t for t in list_suite_tasks(SUITES) if wanted is None or t["task_id"] in wanted]
    if wanted is not None:  # verify source: only the verify tasks / episodes exist
        ep = ep[ep["task_id"].isin(wanted)]
    gate_cfg = {**last, "sweep": {**last["sweep"], "arms": [{"name": m, "method": m} for m in methods]}}
    integrity = check_integrity(gate_cfg, ep, sources, tasks)
    ep = ep.copy()
    for key in ("exec", "beta", "horizon"):
        ep[key] = ep["method"].map(lambda m, key=key: INFO[m][key])
    ep["limit"] = ep["suite"].map(G.LIMIT)
    ep["holds"] = pd.to_numeric(ep["hold_steps"], errors="coerce").fillna(0.0)
    ep["actions"] = ep["n_steps"] - ep["holds"]
    ep["success"] = ep["success"].astype(bool)
    ep["success_tc"] = ep["success"] & (ep["n_steps"] <= ep["limit"])  # time-constrained: the same rollout cut at L env steps
    return {"ep": ep, "tk": tk, "methods": methods, "integrity": integrity, "sources": sources}


def _mean(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.nanmean(x)) if np.isfinite(x).any() else np.nan


def chunk_table(ep: pd.DataFrame, betas: dict[str, float]) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    """One row per generated chunk: timing, the three RTC regions, what was executed of it, its distance to the plan it
    replaces and the RTC correction; and per method the per-flow-step arrays of its later chunks (recorded in EXP011's runs).
    `betas`: max guidance weight per method (NaN without RTC).

    Regions of a later chunk (request index r of the previous chunk, prefix = its rest, length H - r; delay estimate d_est):
    frozen = indices [0, min(d_est, H - r)) (prefix weight 1), intermediate = up to H - r (weights falling to 0), new = the
    rest (weight 0). Chunk index i is planned for the same control step as index r + i of the previous chunk.
    """
    rows, steps = [], {}
    for r in ep[ep["trajectory_path"].notna() & (ep["trajectory_path"] != "")].itertuples():
        with np.load(Path(r.run_dir) / r.trajectory_path, allow_pickle=True) as z:
            src, idx, executed, chunks = z["executed_source_chunk"], z["executed_chunk_index"], z["executed_actions_norm"], z["chunks_norm"]
            col = {k: z[f"chunk_{k}"] for k in ("request_step", "request_index", "d_actual", "d_est", "prefix_len", "latency_ms")}
            rtc = {k: z[f"chunk_{k}"] for k in ("rtc_corr_norm", "rtc_velocity_ratio", "rtc_disp_by_index") if f"chunk_{k}" in z.files}
            per_step = {k: z[f"chunk_{k}"] for k in ("rtc_weight_by_step", "rtc_flow_time_by_step", "rtc_corr_norm_by_step", "velocity_norm_by_step")
                        if f"chunk_{k}" in z.files}  # fmt: skip
        last, acted, beta = (int(src.max()) if len(src) else -1), np.flatnonzero(src >= 0), betas[r.method]
        for c in range(len(chunks)):
            pos = np.flatnonzero(src == c)
            done = idx[pos]
            row = {"method": r.method, "suite": r.suite, "task_id": r.task_id, "episode_id": r.episode_id, "chunk": c, "first": c == 0,
                   "started": bool(len(done)), "last_started": c == last, "executed": int(len(done)), **{k: float(v[c]) for k, v in col.items()}}  # fmt: skip
            if c > 0:
                req = int(col["request_index"][c])
                end = H - req
                frozen = min(int(col["d_est"][c]), end)
                diff = np.linalg.norm(chunks[c][:end] - chunks[c - 1][req:], axis=1)  # distance to the plan this chunk replaces
                row.update(frozen_len=frozen, intermediate_len=end - frozen, new_len=H - end, frozen_error=_mean(diff[:frozen]),
                           intermediate_error=_mean(diff[frozen:end]), executed_frozen=int((done < frozen).sum()),
                           executed_intermediate=int(((done >= frozen) & (done < end)).sum()), executed_new=int((done >= end).sum()),
                           executed_overlap_error=_mean(diff[done[done < end]]))  # fmt: skip
                before = acted[acted < pos[0]] if len(pos) else acted[:0]
                if len(before):
                    jump = executed[pos[0]] - executed[before[-1]]
                    row.update(boundary_jump=float(np.linalg.norm(jump)), boundary_jump_arm=float(np.linalg.norm(jump[:6])))
                if rtc:
                    disp = rtc["rtc_disp_by_index"][c]
                    row.update(rtc_corr_norm=float(rtc["rtc_corr_norm"][c]), rtc_velocity_ratio=float(rtc["rtc_velocity_ratio"][c]),
                               disp_frozen=_mean(disp[:frozen]), disp_intermediate=_mean(disp[frozen:end]), disp_new=_mean(disp[end:]),
                               disp_executed=_mean(disp[done]))  # fmt: skip
                if per_step:
                    row["steps_at_beta"] = int((per_step["rtc_weight_by_step"][c] == np.float32(beta)).sum())
                    for k, v in per_step.items():
                        steps.setdefault(r.method, {}).setdefault(k, []).append(v[c])
            rows.append(row)
    return pd.DataFrame(rows), {m: {k: np.stack(v) for k, v in d.items()} for m, d in steps.items()}


# ---------------------------------------------------------------------------------------------- tables
def task_ci(per_task: np.ndarray, reps: int = 10_000) -> tuple[float, float]:
    """95 % interval of the mean over tasks: bootstrap over the tasks (the same resamples for every call)."""
    v = np.asarray(per_task, dtype=float)
    v = v[np.isfinite(v)]
    boot = v[np.random.default_rng(0).integers(0, len(v), size=(reps, len(v)))].mean(axis=1)
    return float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def comparisons(methods: list[str]) -> dict[str, list[tuple[str, str]]]:
    """Paired comparisons by family (only pairs whose two conditions exist)."""
    fam = {"beta_vs_5": [(cond(REFERENCE_BETA, s), cond(b, s)) for s in HORIZONS for b in BETAS if b != REFERENCE_BETA],
           "beta_other": [(cond(a, s), cond(b, s)) for s in HORIZONS for a, b in ((1.0, 3.0), (1.0, 10.0), (3.0, 10.0))],
           "naive_reference": [(cond(None, s), cond(b, s)) for s in HORIZONS for b in BETAS],
           "horizon": [(cond(b, 25), cond(b, 10)) for b in (None, *BETAS)]}  # fmt: skip
    return {k: [(a, b) for a, b in v if a in methods and b in methods] for k, v in fam.items()}


def paired_suites(ep: pd.DataFrame, families: dict) -> pd.DataFrame:
    frames = []
    for family in ("beta_vs_5", "horizon"):
        for suite in SUITES:
            if families[family]:
                t = paired_table(ep[ep["suite"] == suite], families[family]).drop(columns=["mcnemar_p_holm"])
                frames.append(t.assign(family=family, scope=suite))
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if len(out):
        out["mcnemar_p_holm"] = np.nan
        for family in out["family"].unique():  # Holm over the suite-level tests of a family
            mask = out["family"] == family
            out.loc[mask, "mcnemar_p_holm"] = holm(out.loc[mask, "mcnemar_p"].tolist())
    return out


def horizon_effect(ep: pd.DataFrame, methods: list[str], outcome: str = "success", reps: int = 10_000) -> pd.DataFrame:
    """Per beta: dSR(beta) = SR(s = 10, beta) - SR(s = 25, beta), and interaction(beta) = dSR(beta) - dSR(5), in points.

    Intervals: bootstrap over the 40 tasks, with the four conditions of a row resampled together (paired on tasks).
    """
    task = ep.assign(y=ep[outcome].astype(float)).pivot_table(index=["suite", "task_id"], columns="method", values="y", aggfunc="mean")
    pick = np.random.default_rng(0).integers(0, len(task), size=(reps, len(task)))
    stat = lambda v: {"pts": 100 * float(v.mean()), "ci_low": 100 * float(np.percentile(v[pick].mean(axis=1), 2.5)),
                      "ci_high": 100 * float(np.percentile(v[pick].mean(axis=1), 97.5))}  # noqa: E731
    delta = {b: (task[cond(b, 10)] - task[cond(b, 25)]).to_numpy(float) for b in (None, *BETAS) if cond(b, 10) in methods and cond(b, 25) in methods}
    rows = []
    for b, d in delta.items():
        row = {"condition": "Naive async" if b is None else f"RTC β={b:g}", "exec": "naive" if b is None else "rtc", "beta": np.nan if b is None else b,
               "tasks": len(d), "sr_s10": 100 * float(task[cond(b, 10)].mean()), "sr_s25": 100 * float(task[cond(b, 25)].mean()),
               **{f"delta_{k}": v for k, v in stat(d).items()}}  # fmt: skip
        if REFERENCE_BETA in delta and b != REFERENCE_BETA:
            row.update({f"interaction_{k}": v for k, v in stat(d - delta[REFERENCE_BETA]).items()})
        rows.append(row)
    return pd.DataFrame(rows)


def continuity_table(ep: pd.DataFrame, chunks: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Action continuity and RTC correction per condition (later chunks that were started), with the regions told apart."""
    rows = []
    for m in methods:
        e, c = ep[ep["method"] == m], chunks[(chunks["method"] == m) & ~chunks["first"] & chunks["started"]]
        num = lambda col: pd.to_numeric(e[col], errors="coerce")  # noqa: E731,B023
        per_task = lambda col: e.assign(v=num(col)).groupby(["suite", "task_id"])["v"].mean().to_numpy()  # noqa: E731,B023
        lo, hi = task_ci(per_task("boundary_jump_mean"))
        full = c[~c["last_started"]]  # the last chunk of an episode is cut by the end of the episode
        n_exec = full[["executed_frozen", "executed_intermediate", "executed_new"]].sum()
        row = {"method": m, "label": LABEL[m], **INFO[m], "later_chunks": len(c),
               "boundary_jump": float(num("boundary_jump_mean").mean()), "boundary_jump_ci_low": lo, "boundary_jump_ci_high": hi,
               "boundary_jump_arm": float(num("boundary_jump_arm_mean").mean()), "within_chunk_jump": float(num("within_chunk_jump_mean").mean()),
               "boundary_jump_per_chunk": float(c["boundary_jump"].mean()), "boundary_jump_p95": float(np.nanpercentile(c["boundary_jump"], 95)),
               "frozen_error": float(c["frozen_error"].mean()), "intermediate_error": float(c["intermediate_error"].mean()),
               "executed_overlap_error": float(c["executed_overlap_error"].mean()),
               "frozen_len": float(c["frozen_len"].mean()), "intermediate_len": float(c["intermediate_len"].mean()), "new_len": float(c["new_len"].mean()),
               "executed_per_chunk": float(full["executed"].mean()), "executed_per_chunk_median": float(full["executed"].median()),
               **{f"executed_{k}_share": float(n_exec[f"executed_{k}"] / n_exec.sum()) for k in REGIONS}}  # fmt: skip
        row["boundary_to_within_ratio"] = row["boundary_jump"] / row["within_chunk_jump"]
        if "rtc_corr_norm" in c and c["rtc_corr_norm"].notna().any():
            lo, hi = task_ci(c.groupby(["suite", "task_id"])["rtc_velocity_ratio"].mean().to_numpy())
            row.update(rtc_corr_norm=float(c["rtc_corr_norm"].mean()), rtc_velocity_ratio=float(c["rtc_velocity_ratio"].mean()),
                       rtc_velocity_ratio_ci_low=lo, rtc_velocity_ratio_ci_high=hi,
                       **{f"disp_{k}": float(c[f"disp_{k}"].mean()) for k in (*REGIONS, "executed")})  # fmt: skip
        rows.append(row)
    return pd.DataFrame(rows)


def weights_table(steps: dict, methods: list[str]) -> pd.DataFrame:
    """Guidance weight per flow step: what LeRobot applied (recorded in EXP011's runs) next to min(beta, flow-time weight)."""
    times = np.array([1.0 + k * (-1.0 / G.FLOW_STEPS) for k in range(G.FLOW_STEPS)])  # LeRobot's uniform schedule
    rows = []
    for m in methods:
        beta = INFO[m]["beta"]
        if INFO[m]["exec"] != "rtc":
            continue
        want, rec = expected_weights(beta, times), steps.get(m)
        for k in range(G.FLOW_STEPS):
            row = {"method": m, "label": LABEL[m], **INFO[m], "step": k, "flow_time": float(times[k]), "tau": float(1 - times[k]),
                   "free_weight": free_weight(float(times[k])), "expected_weight": float(want[k]), "expected_at_beta": bool(want[k] == beta),
                   "recorded": rec is not None}  # fmt: skip
            if rec is not None:
                w, c, v = rec["rtc_weight_by_step"][:, k], rec["rtc_corr_norm_by_step"][:, k], rec["velocity_norm_by_step"][:, k]
                row.update(chunks=len(w), weight_mean=float(w.mean()), weight_min=float(w.min()), weight_max=float(w.max()),
                           share_at_beta=float((w == np.float32(beta)).mean()), corr_norm_mean=float(c.mean()), velocity_norm_mean=float(v.mean()),
                           corr_over_velocity_mean=float((c / v).mean()))  # fmt: skip
            rows.append(row)
    return pd.DataFrame(rows)


def realtime_table(ep: pd.DataFrame, chunks: pd.DataFrame, master: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Real-time quantities per condition. Definitions (later chunks = every chunk after the episode's first one):
    late chunk = d_actual > s; deadline miss (RTC) = d_actual > d_est, the estimate RTC was given at request time, over all
    later chunks (each has a prefix); delay-estimate error = d_actual - d_est; estimate capped = d_est equals the prefix
    length; underflow = hold steps because the current chunk ran out before the next was released."""
    mi, rows = master.set_index("method"), []
    for m in methods:
        e, c, i = ep[ep["method"] == m], chunks[chunks["method"] == m], INFO[m]
        later, rtc = c[~c["first"]], INFO[m]["exec"] == "rtc"
        num = lambda col: pd.to_numeric(e[col], errors="coerce")  # noqa: E731,B023
        lat, err = c["latency_ms"], later["d_actual"] - later["d_est"]
        full = later[later["started"] & ~later["last_started"]]
        rows.append({
            "method": m, "label": LABEL[m], **i, "chunks": len(c), "later_chunks": len(later),
            "latency_mean_ms": float(lat.mean()), "latency_median_ms": float(lat.median()), "latency_p95_ms": float(np.percentile(lat, 95)),
            "delay_steps_mean": float(later["d_actual"].mean()), "delay_steps_median": float(later["d_actual"].median()),
            "delay_steps_p95": float(np.percentile(later["d_actual"], 95)),
            "replan_interval_steps": float(num("replan_interval_mean").mean()), "executed_per_chunk": float(full["executed"].mean()),
            "action_age_steps": float(num("action_age_mean").mean()),
            "late_chunk_rate": float((later["d_actual"] > i["horizon"]).mean()),
            "deadline_miss_rate": float((err > 0).mean()) if rtc else np.nan, "deadline_misses": int((err > 0).sum()) if rtc else 0,
            "delay_error_mean": float(err.mean()) if rtc else np.nan, "delay_error_exact_rate": float((err == 0).mean()) if rtc else np.nan,
            "delay_error_early_rate": float((err < 0).mean()) if rtc else np.nan,
            "estimate_capped_rate": float((later["d_est"] == later["prefix_len"]).mean()) if rtc else np.nan,
            "d_est_mean": float(later["d_est"].mean()) if rtc else np.nan,
            "underflow_steps_per_episode": float(num("underflow_steps").mean()), "underflow_episode_share": float((num("underflow_steps") > 0).mean()),
            "first_hold_steps_per_episode": float(num("first_chunk_hold_steps").mean()),
            "hold_steps_per_episode": float(e["holds"].mean()), "hold_s_per_episode": float(e["holds"].mean() / CONTROL_HZ),
            "hold_time_ratio": float(e["holds"].sum() / e["n_steps"].sum()),
            "inference_cost_per_success_s": float(mi.loc[m, "inference_cost_per_success_s"]),
            "policy_calls_per_episode": float(mi.loc[m, "policy_calls_per_episode"]),
        })  # fmt: skip
    return pd.DataFrame(rows)


def job_latency_table(ep: pd.DataFrame, chunks: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Chunk latency and delay of the later chunks per rollout job. A job is one condition on one suite (one process on one
    GPU); jobs differ in their latency level, and near a multiple of the control period a few per cent move a whole job to
    another number of delay steps, for a reason that is not the condition. `*_vs_beta5`: against the beta = 5 job of the
    same horizon and suite. Delay bins around 20 steps, RTC's initial delay estimate."""
    rows = []
    for m in methods:
        i, rtc = INFO[m], INFO[m]["exec"] == "rtc"
        for suite in SUITES:
            e = ep[(ep["method"] == m) & (ep["suite"] == suite)]
            c = chunks[(chunks["method"] == m) & (chunks["suite"] == suite) & ~chunks["first"]]
            if not len(e) or not len(c):
                continue
            lat, d = c["latency_ms"].to_numpy(dtype=float), c["d_actual"].to_numpy(dtype=float)
            stamps = sorted(Path(x).name.split("_")[1] for x in e["run_dir"].astype(str).unique())  # run_<YYYYmmdd-HHMMSS>_...
            t0 = stamps[0]
            rows.append({"method": m, "label": LABEL[m], **i, "suite": suite, "runs": len(stamps),
                         "started": f"{t0[:4]}-{t0[4:6]}-{t0[6:8]} {t0[9:11]}:{t0[11:13]}", "episodes": len(e),
                         "successes": int(e["success"].astype(bool).sum()), "later_chunks": len(c),
                         "latency_median_ms": float(np.median(lat)), "latency_mean_ms": float(lat.mean()),
                         "latency_p5_ms": float(np.percentile(lat, 5)), "latency_p95_ms": float(np.percentile(lat, 95)),
                         "delay_steps_mean": float(d.mean()), "delay_le19_share": float((d <= 19).mean()), "delay_20_share": float((d == 20).mean()),
                         "delay_21_share": float((d == 21).mean()), "delay_ge22_share": float((d >= 22).mean()),
                         "d_est_mean": float(c["d_est"].mean()) if rtc else np.nan,
                         "deadline_miss_rate": float((c["d_actual"] > c["d_est"]).mean()) if rtc else np.nan})  # fmt: skip
    t = pd.DataFrame(rows)
    if len(t):
        ref = t[t["beta"] == REFERENCE_BETA].set_index(["horizon", "suite"])
        keys = list(zip(t["horizon"], t["suite"], strict=True))
        for col, name in (("latency_median_ms", "latency_median_vs_beta5_ms"), ("delay_steps_mean", "delay_steps_mean_vs_beta5"),
                          ("successes", "successes_vs_beta5")):  # fmt: skip
            base = np.array([ref[col].get(k, np.nan) for k in keys], dtype=float)
            t[name] = np.where(t["exec"] == "rtc", t[col] - base, np.nan)
    return t


def job_latency_association(jobs: pd.DataFrame) -> dict:
    """Exploratory, not part of the plan: over the rollout jobs with beta != 5, the difference in mean delay from the beta = 5
    job of the same horizon and suite against the difference in successes (Spearman). beta differs between these jobs as
    well and the jobs of a condition are not independent draws, so this describes the runs; it is not an estimate of the
    effect of the delay."""
    from scipy.stats import spearmanr

    if not len(jobs) or "successes_vs_beta5" not in jobs:
        return {"jobs": 0}
    g = jobs[(jobs["exec"] == "rtc") & (jobs["beta"] != REFERENCE_BETA)].dropna(subset=["delay_steps_mean_vs_beta5", "successes_vs_beta5"])
    out = {"jobs": int(len(g))}
    if len(g) >= 4:
        rho, p = spearmanr(g["delay_steps_mean_vs_beta5"], g["successes_vs_beta5"])
        out.update(slower_than_beta5_job=int((g["latency_median_vs_beta5_ms"] > 0).sum()),
                   latency_median_diff_mean_ms=float(g["latency_median_vs_beta5_ms"].mean()), delay_diff_mean=float(g["delay_steps_mean_vs_beta5"].mean()),
                   delay_diff_min=float(g["delay_steps_mean_vs_beta5"].min()), delay_diff_max=float(g["delay_steps_mean_vs_beta5"].max()),
                   spearman_rho=float(rho), spearman_p=float(p))  # fmt: skip
    return out


def failure_end_table(ep: pd.DataFrame, methods: list[str], window: int = 100, low: float = 0.2) -> pd.DataFrame:
    """Exploratory, not part of the plan: how much the executed arm action still varies at the end of failed episodes. Per
    failed episode, the standard deviation of the arm action norm (dimensions 0-5, normalised units) over its last `window`
    executed actions (hold steps left out). `low_variation_share`: episodes below `low`, a threshold set by hand. A rollout
    that keeps one motion going until the budget ends has a low value; the number does not say why it does."""
    rows = []
    failed = ep[~ep["success"].astype(bool) & ep["trajectory_path"].notna() & (ep["trajectory_path"] != "")]
    for r in failed.itertuples():
        with np.load(Path(r.run_dir) / r.trajectory_path, allow_pickle=True) as z:
            tail = z["executed_actions_norm"][z["executed_source_chunk"] >= 0][-window:]
        if len(tail) >= window // 2:
            rows.append({"method": r.method, "suite": r.suite, "std": float(np.linalg.norm(tail[:, :6], axis=1).std())})
    d, out = pd.DataFrame(rows, columns=["method", "suite", "std"]), []
    for m in methods:
        for scope in ("all", *SUITES):
            g = d[(d["method"] == m) & ((d["suite"] == scope) | (scope == "all"))]["std"]
            if len(g):
                out.append({"method": m, "label": LABEL[m], **INFO[m], "scope": scope, "failed_episodes": int(len(g)), "end_action_std_median": float(g.median()),
                            "end_action_std_q25": float(g.quantile(0.25)), "end_action_std_q75": float(g.quantile(0.75)),
                            "low_variation_share": float((g < low).mean()), "window_actions": window, "low_threshold": low})  # fmt: skip
    return pd.DataFrame(out)


def transitions(ep: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Per episode and horizon: the outcome under every beta (and naive async), for the lists of episodes only some betas solve."""
    rows = []
    for s in HORIZONS:
        have = [m for m in methods if INFO[m]["horizon"] == s]
        wide = ep[ep["method"].isin(have)].pivot_table(index=["suite", "task_id", "episode_index", "episode_id"], columns="method", values="success", aggfunc="first")
        jump = ep[ep["method"].isin(have)].assign(v=pd.to_numeric(ep["boundary_jump_mean"], errors="coerce")).pivot_table(index="episode_id", columns="method", values="v")
        for (suite, task_id, k, eid), r in wide.iterrows():
            row = {"horizon": s, "suite": suite, "task_id": task_id, "episode_index": k, "episode_id": eid}
            for m in have:
                key = "naive" if INFO[m]["exec"] == "naive" else f"beta_{INFO[m]['beta']:g}"
                row[f"success_{key}"], row[f"boundary_jump_{key}"] = bool(r[m]), float(jump.loc[eid, m])
            rows.append(row)
    return pd.DataFrame(rows)


def transition_counts(tr: pd.DataFrame) -> pd.DataFrame:
    """How many episodes only the lower / only the higher beta solves, per horizon and suite (and in all suites)."""
    rows = []
    for s in HORIZONS:
        t = tr[tr["horizon"] == s]
        for a, b in ((1.0, 10.0), (1.0, 5.0), (3.0, 5.0), (5.0, 10.0), (3.0, 10.0), (1.0, 3.0)):
            ka, kb = f"success_beta_{a:g}", f"success_beta_{b:g}"
            if ka not in t or kb not in t or t[ka].isna().all() or t[kb].isna().all():  # a beta that was not run at this horizon
                continue
            for scope in (*SUITES, "all"):
                x = t if scope == "all" else t[t["suite"] == scope]
                low, high = x[ka].astype(bool), x[kb].astype(bool)
                smoother = x[f"boundary_jump_beta_{b:g}"] < x[f"boundary_jump_beta_{a:g}"]
                rows.append({"horizon": s, "low_beta": a, "high_beta": b, "scope": scope, "episodes": len(x), "both": int((low & high).sum()),
                             "only_low_beta": int((low & ~high).sum()), "only_high_beta": int((~low & high).sum()), "neither": int((~low & ~high).sum()),
                             "only_low_beta_and_high_beta_smoother": int((low & ~high & smoother).sum())})  # fmt: skip
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- fixed-delay diagnostics
def probe_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None:
    """Same-input probe (exp011_verify_fixed, beta = 5 rollouts at a fixed delay of 20 steps): every chunk with a prefix sampled
    again at beta = 0, 1, 3, 5, 10 from the same observation, noise, prefix and delay estimate.

    Per chunk and beta, on the frozen / intermediate / new indices and on the indices the robot executed: distance to the
    chunk without RTC (beta = 0), distance to the plan it replaces, and pull = the share of the way from the chunk without
    RTC to the replaced plan (projection; 0 = the new observation's own chunk, 1 = the old plan). These are proxies of how
    much the guidance holds the new chunk to the old plan; they do not measure adaptation to a changed scene.
    """
    ep, _, _ = load_sweep(select_arms(G.cfg("exp011_verify_fixed"), PROBE_ARMS))
    if not len(ep):
        return None
    rows, by_step = [], []
    for r in ep.itertuples():
        with np.load(Path(r.run_dir) / r.trajectory_path, allow_pickle=True) as z:
            if "chunk_shadow_rtc_actions" not in z.files:
                continue
            betas, actions, chunks = z["shadow_rtc_betas"], z["chunk_shadow_rtc_actions"], z["chunks_norm"]
            src, idx, rqi, dest = z["executed_source_chunk"], z["executed_chunk_index"], z["chunk_request_index"], z["chunk_d_est"]
            w, cn, vn, disp = (z[f"chunk_shadow_rtc_{k}"] for k in ("rtc_weight_by_step", "rtc_corr_norm_by_step", "velocity_norm_by_step", "rtc_disp_by_index"))
        s, zero = int(r.execution_horizon), int(np.flatnonzero(betas == 0)[0])
        for c in range(1, len(chunks)):
            done = idx[src == c]
            if not len(done):
                continue
            req = int(rqi[c])
            end = H - req
            frozen = min(int(dest[c]), end)
            old = chunks[c - 1][req:]
            base = actions[c, zero]
            sets = {"frozen": np.arange(frozen), "intermediate": np.arange(frozen, end), "new": np.arange(end, H), "executed": done,
                    "executed_overlap": done[done < end], "executed_new": done[done >= end]}  # fmt: skip
            for j, b in enumerate(betas):
                a = actions[c, j]
                row = {"horizon": s, "suite": r.suite, "episode_id": r.episode_id, "chunk": c, "beta": float(b),
                       "corr_norm": float(cn[c, j].mean()), "corr_over_velocity": float((cn[c, j] / vn[c, j]).mean()),
                       "steps_at_beta": int((w[c, j] == np.float32(b)).sum())}  # fmt: skip
                for name, ix in sets.items():
                    if not len(ix):
                        continue
                    row[f"to_unguided_{name}"] = float(np.linalg.norm(a[ix] - base[ix], axis=1).mean())
                    row[f"rtc_disp_{name}"] = float(disp[c, j][ix].mean())
                    if name in ("frozen", "intermediate", "executed_overlap"):
                        gap = old[ix] - base[ix]
                        row[f"to_previous_{name}"] = float(np.linalg.norm(a[ix] - old[ix], axis=1).mean())
                        row[f"unguided_to_previous_{name}"] = float(np.linalg.norm(gap, axis=1).mean())
                        row[f"pull_{name}"] = float(((a[ix] - base[ix]) * gap).sum() / np.square(gap).sum())
                rows.append(row)
                by_step += [{"horizon": s, "beta": float(b), "step": k, "weight": float(w[c, j, k]), "corr_norm": float(cn[c, j, k]),
                             "velocity_norm": float(vn[c, j, k]), "corr_over_velocity": float(cn[c, j, k] / vn[c, j, k])} for k in range(w.shape[2])]  # fmt: skip
    if not rows:
        return None
    per_chunk = pd.DataFrame(rows)
    summary = per_chunk.drop(columns=["suite", "episode_id", "chunk"]).groupby(["horizon", "beta"]).mean().reset_index()
    summary.insert(2, "chunks", per_chunk.groupby(["horizon", "beta"]).size().to_numpy())
    summary.insert(3, "episodes", per_chunk.groupby(["horizon", "beta"])["episode_id"].nunique().to_numpy())
    return per_chunk, summary, pd.DataFrame(by_step).groupby(["horizon", "beta", "step"]).mean().reset_index()


def fixed_delay_table() -> pd.DataFrame | None:
    """exp011_verify_fixed, rollouts at beta = 1, 3, 5, 10 under one fixed delay of 20 steps (8 episodes each): the schedule is the
    same for every beta, so differences in continuity are not caused by latency. Too few episodes for success rates."""
    config = select_arms(G.cfg("exp011_verify_fixed"), ",".join(FIXED_ARMS))
    ep, _, _ = load_sweep(config)
    if not len(ep):
        return None
    info = {a: {"beta": float(a.split("_b")[1].split("_")[0]), "horizon": int(a.split("_s")[1].split("_")[0])} for a in FIXED_ARMS}
    chunks, _ = chunk_table(ep, {a: v["beta"] for a, v in info.items()})
    rows = []
    for a in FIXED_ARMS:
        e, c = ep[ep["method"] == a], chunks[(chunks["method"] == a) & ~chunks["first"] & chunks["started"]]
        if not len(e):
            continue
        num = lambda col: pd.to_numeric(e[col], errors="coerce")  # noqa: E731,B023
        rows.append({"arm": a, **info[a], "episodes": len(e), "successes": int(e["success"].astype(bool).sum()), "chunks": len(c),
                     "request_schedule_as_expected": bool(e["request_steps_ok"].astype(str).eq("True").all()),
                     "replan_interval_steps": float(num("replan_interval_mean").mean()), "underflow_steps": int(num("underflow_steps").sum()),
                     "boundary_jump": float(num("boundary_jump_mean").mean()), "within_chunk_jump": float(num("within_chunk_jump_mean").mean()),
                     "frozen_error": float(c["frozen_error"].mean()), "intermediate_error": float(c["intermediate_error"].mean()),
                     "executed_overlap_error": float(c["executed_overlap_error"].mean()),
                     "rtc_velocity_ratio": float(c["rtc_velocity_ratio"].mean()), "disp_executed": float(c["disp_executed"].mean())})  # fmt: skip
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- figures
def figures(prefix: Path, d: dict) -> list[str]:
    plt = style()
    m, cont, rt, methods, ep, chunks = d["master"], d["continuity"].set_index("method"), d["realtime"].set_index("method"), d["methods"], d["ep"], d["chunks"]
    mi, out = m.set_index("method"), []
    have = lambda b, s: cond(b, s) in methods  # noqa: E731
    betas = [b for b in BETAS if any(have(b, s) for s in HORIZONS)]
    xpos = {b: k for k, b in enumerate(betas)}
    ticks = [f"{b:g}\n(EXP010)" if b == REFERENCE_BETA else f"{b:g}" for b in betas]
    shift = {10: -0.05, 25: 0.05}
    n_tasks, n_eps = ep.groupby(["suite", "task_id"]).ngroups, int(round(len(ep) / len(methods)))

    def finish(fig, name, data, legend_from=None, ncol=4, y=-0.06):
        if legend_from is not None:
            fig.legend(*legend_from.get_legend_handles_labels(), loc="lower center", ncol=ncol, fontsize=8, bbox_to_anchor=(0.5, y))
        save(fig, prefix, name, data)
        plt.close(fig)
        out.append(name)

    def beta_axis(ax):
        ax.set_xticks(range(len(betas)), ticks)
        ax.set_xlim(-0.45, len(betas) - 0.55)
        ax.set_xlabel("RTC max guidance weight β")

    def naive_line(ax, s, value, text, where="right", below=False):
        """EXP010's naive async as a reference level in the horizon's colour (no RTC: not a point of the β axis)."""
        if np.isfinite(value):
            ax.axhline(value, color=HORIZON_COLOR[s], linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
            x = len(betas) - 0.57 if where == "right" else -0.43
            ax.annotate(text, (x, value), xytext=(0, -3 if below else 3), textcoords="offset points", ha=where, va="top" if below else "bottom", fontsize=7, color=INK_2)

    def over_beta(ax, s, values, lo=None, hi=None, label=None):
        bs = [b for b in betas if have(b, s)]
        x = [xpos[b] + shift[s] for b in bs]
        y = [values[cond(b, s)] for b in bs]
        ax.plot(x, y, color=HORIZON_COLOR[s], linewidth=2, marker="o", markersize=6, markeredgecolor="white", markeredgewidth=1.0, zorder=3,
                label=label or f"RTC-Identity, s = {s}")  # fmt: skip
        if lo is not None:
            errbar(ax, x, y, [lo[cond(b, s)] for b in bs], [hi[cond(b, s)] for b in bs])
        return bs, x, y

    # fig1 success rate vs RTC guidance scale
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    sr, lo, hi = (100 * mi[c] for c in ("success_rate", "sr_ci_low", "sr_ci_high"))
    for s in HORIZONS:
        bs, x, y = over_beta(ax, s, sr, lo, hi)
        for xv, yv in zip(x, y, strict=True):
            ax.annotate(f"{yv:.1f}", (xv, yv), xytext=(7 if s == 25 else -7, 5), textcoords="offset points", ha="left" if s == 25 else "right", fontsize=7.5, color=INK)
        if have(None, s):
            naive_line(ax, s, sr[cond(None, s)], f"Naive async, s = {s} (EXP010): {sr[cond(None, s)]:.1f}", "right" if s == 10 else "left")
    beta_axis(ax)
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(max(0.0, float(lo.min()) - 8), float(hi.max()) + 8)
    ax.set_title(f"Success within the action budget vs RTC guidance scale\n({n_eps} episodes in {n_tasks} tasks per point, 95% Wilson CI; dashed: no RTC)", fontsize=9)
    finish(fig, "fig1_success_vs_guidance_scale", m[["method", "label", "successes", "episodes", "success_rate", "sr_ci_low", "sr_ci_high", "sr_time_constrained"]], ax, y=-0.17)

    # fig2 boundary jump vs RTC guidance scale
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for s in HORIZONS:
        bs, x, y = over_beta(ax, s, cont["boundary_jump"], cont["boundary_jump_ci_low"], cont["boundary_jump_ci_high"])
        for xv, yv in zip(x, y, strict=True):
            ax.annotate(f"{yv:.2f}", (xv, yv), xytext=(7 if s == 25 else -7, 5), textcoords="offset points", ha="left" if s == 25 else "right", fontsize=7.5, color=INK)
        if have(None, s):
            naive_line(ax, s, cont.loc[cond(None, s), "boundary_jump"], f"Naive async, s = {s}: {cont.loc[cond(None, s), 'boundary_jump']:.2f}", "right" if s == 10 else "left",
                       below=cont.loc[cond(None, s), "boundary_jump"] == min(cont.loc[cond(None, h), "boundary_jump"] for h in HORIZONS if have(None, h)))
    within = float(cont.loc[[cond(b, s) for s in HORIZONS for b in betas if have(b, s)], "within_chunk_jump"].mean())
    ax.axhline(within, color=INK_2, linewidth=0.9, linestyle=":", zorder=1)
    ax.annotate(f"step inside a chunk: {within:.2f}", (-0.43, within), xytext=(0, -9), textcoords="offset points", ha="left", fontsize=7, color=INK_2)
    beta_axis(ax)
    ax.set_ylabel("Action jump at a chunk switch (normalised units)")
    ax.set_ylim(0, None)
    ax.set_title("Chunk boundary jump vs RTC guidance scale\n(mean over episodes, 95% CI by bootstrap over tasks)", fontsize=9)
    cols = ["label", "exec", "beta", "horizon", "boundary_jump", "boundary_jump_ci_low", "boundary_jump_ci_high", "boundary_jump_arm", "within_chunk_jump"]
    finish(fig, "fig2_boundary_jump_vs_guidance_scale", cont.reset_index()[["method", *cols]], ax, y=-0.17)

    # fig3 success rate vs boundary jump: every condition (left) and the RTC conditions alone (right). The RTC points lie close
    # together, so beta is the marker shape and the line joins the points of a horizon in the order of beta
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    shape = dict(zip(BETAS, ("o", "s", "^", "D"), strict=True))
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw={"width_ratios": [1, 1.25]})
    rows3 = []
    for s in HORIZONS:
        bs = [b for b in betas if have(b, s)]
        x, y = [cont.loc[cond(b, s), "boundary_jump"] for b in bs], [sr[cond(b, s)] for b in bs]
        for ax in axes:
            ax.plot(x, y, color=HORIZON_COLOR[s], linewidth=1.2, zorder=2)
            for b, xv, yv in zip(bs, x, y, strict=True):
                ax.plot([xv], [yv], linestyle="", marker=shape[b], markersize=7.5, color=HORIZON_COLOR[s], markeredgecolor="white", markeredgewidth=1.0, zorder=3)
        rows3 += [{"method": cond(b, s), "label": LABEL[cond(b, s)], "boundary_jump": xv, "success_rate_pct": yv} for b, xv, yv in zip(bs, x, y, strict=True)]
        if have(None, s):
            xv, yv = cont.loc[cond(None, s), "boundary_jump"], sr[cond(None, s)]
            axes[0].scatter([xv], [yv], s=55, marker="o", facecolor="white", edgecolor=HORIZON_COLOR[s], linewidth=1.6, zorder=3)
            axes[0].annotate(f"Naive async, s = {s} (EXP010)", (xv, yv), xytext=(-8, 0), textcoords="offset points", ha="right", va="center", fontsize=7.5, color=INK_2)
            rows3.append({"method": cond(None, s), "label": LABEL[cond(None, s)], "boundary_jump": xv, "success_rate_pct": yv})
    data3 = pd.DataFrame(rows3)
    rtc3 = data3[[INFO[x]["exec"] == "rtc" for x in data3["method"]]]
    px = 0.12 * max(float(rtc3["boundary_jump"].max() - rtc3["boundary_jump"].min()), 0.05)
    py = 0.15 * max(float(rtc3["success_rate_pct"].max() - rtc3["success_rate_pct"].min()), 1.0)
    x0, x1 = float(rtc3["boundary_jump"].min()) - px, float(rtc3["boundary_jump"].max()) + px
    y0, y1 = float(rtc3["success_rate_pct"].min()) - py, float(rtc3["success_rate_pct"].max()) + py
    axes[1].set_xlim(x0, x1)
    axes[1].set_ylim(y0, y1)
    axes[0].add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=INK_2, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1))
    axes[0].margins(x=0.08, y=0.25)
    axes[0].set_title("All conditions (dashed frame: the panel on the right)", fontsize=9)
    axes[1].set_title("RTC conditions; the line joins β = 1, 3, 5, 10 in this order", fontsize=9)
    axes[0].set_ylabel("Success rate (%)")
    for ax in axes:
        ax.set_xlabel("Action jump at a chunk switch (normalised units)")
        ax.grid(axis="x", color=GRID, linewidth=0.8)
    handles = [Line2D([], [], color=HORIZON_COLOR[s], linewidth=2, label=f"RTC-Identity, s = {s}") for s in HORIZONS]
    handles += [Line2D([], [], linestyle="", marker=shape[b], markersize=7, color=INK_2, markeredgecolor="white", label=f"β = {b:g}") for b in betas]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(f"Success rate vs chunk boundary jump (one point per condition, {n_eps} episodes each)", fontsize=9, y=1.0)
    finish(fig, "fig3_success_vs_boundary_jump", data3)

    # fig4 execution horizon effect dSR(beta) = SR(s = 10) - SR(s = 25)
    hz = d["horizon_effect"]
    if len(hz):
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        order = [r for _, r in hz.iterrows()]
        for k, r in enumerate(order):
            naive = r["exec"] == "naive"
            ax.bar([k], [r["delta_pts"]], width=0.56, color="#b0b0b0" if naive else METHOD_COLORS[0], zorder=2)
            errbar(ax, [k], [r["delta_pts"]], [r["delta_ci_low"]], [r["delta_ci_high"]])
            ax.annotate(_signed(r["delta_pts"]), (k, r["delta_ci_high"]), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)
        ax.axhline(0, color=INK_2, linewidth=0.8)
        span = max(float(hz["delta_ci_high"].max()), 0.0) - min(float(hz["delta_ci_low"].min()), 0.0)
        ax.set_ylim(min(float(hz["delta_ci_low"].min()), 0.0) - 0.08 * span, max(float(hz["delta_ci_high"].max()), 0.0) + 0.16 * span)
        ax.set_xticks(range(len(order)), ["Naive async\n(EXP010, no RTC)" if r["exec"] == "naive" else (f"β = {r['beta']:g}\n(EXP010)" if r["beta"] == REFERENCE_BETA else f"β = {r['beta']:g}") for r in order])
        ax.set_ylabel("ΔSR = SR(s = 10) − SR(s = 25)  (points)")
        ax.set_title(f"Effect of the shorter execution horizon per RTC guidance scale\n({int(hz['tasks'].iloc[0])} tasks, 95% CI by bootstrap over tasks)", fontsize=9)
        finish(fig, "fig4_horizon_effect_by_guidance_scale", hz)

    # fig5 RTC correction / base velocity norm ratio: rollouts (per chunk) and the same-input probe (per flow step)
    probe_steps = d.get("probe_by_step")
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.7))
    ax = axes[0]
    rtc_methods = [x for x in methods if INFO[x]["exec"] == "rtc"]
    if "rtc_velocity_ratio" in cont:
        for s in HORIZONS:
            over_beta(ax, s, cont["rtc_velocity_ratio"], cont["rtc_velocity_ratio_ci_low"], cont["rtc_velocity_ratio_ci_high"])
    beta_axis(ax)
    ax.set_ylim(0, None)
    ax.set_ylabel("|RTC correction| / |base velocity|")
    ax.set_title("Rollouts: mean over the 10 flow steps of a chunk\n(later chunks; 95% CI by bootstrap over tasks)", fontsize=8.5)
    ax.legend(fontsize=7.5, loc="upper left")
    ax = axes[1]
    if probe_steps is not None:
        ps = probe_steps[(probe_steps["horizon"] == 10) & (probe_steps["beta"] > 0)]
        for b, g in ps.groupby("beta"):
            ax.plot(g["step"], g["corr_over_velocity"], color=BETA_COLOR[b], linewidth=2, marker="o", markersize=4.5, markeredgecolor="white", markeredgewidth=0.8, label=f"β = {b:g}")
            ax.annotate(f"β={b:g}", (g["step"].iloc[0], g["corr_over_velocity"].iloc[0]), xytext=(-5, 0), textcoords="offset points", ha="right", va="center", fontsize=7, color=INK)
        ax.set_xticks(range(G.FLOW_STEPS), [f"{k / G.FLOW_STEPS:.1f}" for k in range(G.FLOW_STEPS)])
        ax.set_xlim(-1.0, G.FLOW_STEPS - 0.5)
        ax.legend(fontsize=7.5, loc="upper right")
    ax.set_ylim(0, None)
    ax.set_xlabel("Flow time τ of the step (0 = noise)")
    ax.set_title("Same-input probe (s = 10, fixed delay 20): per flow step\n(the same observation, noise and prefix at every β)", fontsize=8.5)
    fig.suptitle("RTC correction relative to the base velocity (action dimensions 0-6, whole chunk)", fontsize=9, y=1.02)
    data5 = cont.reset_index()[["method", "label", "beta", "horizon", *[c for c in ("rtc_corr_norm", "rtc_velocity_ratio", "rtc_velocity_ratio_ci_low", "rtc_velocity_ratio_ci_high") if c in cont]]]
    finish(fig, "fig5_correction_velocity_ratio", data5[data5["method"].isin(rtc_methods)])

    # fig6 region-wise action correction: the direct RTC displacement (rollouts) and the change of the chunk (probe)
    probe = d.get("probe_summary")
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.2), sharey="row")
    names = [*REGIONS, "executed"]
    width = 0.8 / max(len(betas), 1)
    rows6 = []
    for col, s in enumerate(HORIZONS):
        ax = axes[0][col]
        for k, b in enumerate(betas):
            if have(b, s) and f"disp_{names[0]}" in cont:
                vals = [cont.loc[cond(b, s), f"disp_{n}"] for n in names]
                ax.bar(np.arange(len(names)) + (k - (len(betas) - 1) / 2) * width, vals, width=width * 0.92, color=BETA_COLOR[b], zorder=2, label=f"β = {b:g}")
                rows6 += [{"source": "rollouts", "horizon": s, "beta": b, "region": n, "value": v} for n, v in zip(names, vals, strict=True)]
        c0 = next((cont.loc[cond(b, s)] for b in (REFERENCE_BETA, *betas) if have(b, s)), None)
        region_ticks = ["frozen", "intermediate", "new", "executed"] if c0 is None else [
            f"frozen\n(~{c0['frozen_len']:.0f} indices)", f"intermediate\n(~{c0['intermediate_len']:.0f})", f"new\n(~{c0['new_len']:.0f})",
            f"executed\n(~{c0['executed_per_chunk']:.0f})"]  # fmt: skip
        ax.set_title(f"s = {s}: direct RTC displacement (rollouts)", fontsize=8.5)
        ax.set_xticks(range(len(names)), region_ticks)
        ax = axes[1][col]
        if probe is not None:
            for k, b in enumerate(betas):
                g = probe[(probe["horizon"] == s) & (probe["beta"] == b)]
                if len(g):
                    vals = [float(g[f"to_unguided_{n}"].iloc[0]) for n in names]
                    ax.bar(np.arange(len(names)) + (k - (len(betas) - 1) / 2) * width, vals, width=width * 0.92, color=BETA_COLOR[b], zorder=2, label=f"β = {b:g}")
                    rows6 += [{"source": "probe", "horizon": s, "beta": b, "region": n, "value": v} for n, v in zip(names, vals, strict=True)]
        ax.set_title(f"s = {s}: distance to the same chunk without RTC (same-input probe)", fontsize=8.5)
        ax.set_xticks(range(len(names)), ["frozen", "intermediate", "new", "executed"])
    axes[0][0].set_ylabel("Norm of the mean RTC correction\nover the flow steps, per action")
    axes[1][0].set_ylabel("|chunk(β) − chunk(β = 0)| per action")
    fig.suptitle("Where RTC changes the chunk, by region of the chunk (normalised action units; a step inside a chunk is about 0.45)", fontsize=9, y=0.98)
    fig.subplots_adjust(hspace=0.42)
    finish(fig, "fig6_region_wise_correction", pd.DataFrame(rows6), axes[0][0], y=0.0)

    # fig7 effective guidance weight across flow time
    wt = d["weights"]
    if len(wt):
        fig, ax = plt.subplots(figsize=(6.6, 3.8))
        ref = wt.drop_duplicates("step").sort_values("step")
        top = 11.5
        free = np.minimum(ref["free_weight"].to_numpy(float), 1e3)
        ax.plot(ref["step"], free, color=INK_2, linewidth=1.0, linestyle=(0, (4, 3)), zorder=1, label="flow-time weight before the bound β")
        for b in betas:
            g = wt[(wt["beta"] == b)].drop_duplicates("step").sort_values("step")
            y = g["weight_mean"] if ("weight_mean" in g and g["weight_mean"].notna().all()) else g["expected_weight"]
            share = int(g["expected_at_beta"].sum())
            ax.plot(g["step"], y, color=BETA_COLOR[b], linewidth=2, marker="o", markersize=5, markeredgecolor="white", markeredgewidth=0.8, zorder=3,
                    label=f"β = {b:g}: the weight is β in {share} of {G.FLOW_STEPS} steps" + ("" if g["recorded"].all() else " (rule; not recorded in EXP010)"))  # fmt: skip
        ax.annotate("unbounded at τ = 0", (1.12, 10.7), fontsize=7, color=INK_2, va="center")
        ax.set_ylim(0, top)
        ax.set_xticks(range(G.FLOW_STEPS), [f"{k / G.FLOW_STEPS:.1f}" for k in range(G.FLOW_STEPS)])
        ax.set_xlabel("Flow time τ of the step (0 = noise)")
        ax.set_ylabel("Guidance weight applied by LeRobot")
        ax.set_title("Effective RTC guidance weight across flow time: min(β, ((1−τ)² + τ²) / (τ(1−τ)))", fontsize=9)
        finish(fig, "fig7_guidance_weight_across_flow_time", wt, ax, ncol=1, y=-0.32)

    # fig8 success rate within a time budget SR(T)
    curve = d["curve"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6), sharey=True)
    for ax, s in zip(axes, HORIZONS, strict=True):
        if have(None, s):
            g = curve[curve["method"] == cond(None, s)]
            ax.plot(g["t_s"], 100 * g["success_rate"], color=INK_2, linewidth=1.4, linestyle=(0, (4, 3)), label="Naive async (EXP010)")
        for b in betas:
            if have(b, s):
                g = curve[curve["method"] == cond(b, s)]
                ax.plot(g["t_s"], 100 * g["success_rate"], color=BETA_COLOR[b], linewidth=1.8, label=f"RTC β = {b:g}")
        ax.set_title(f"Execution horizon s = {s}", fontsize=9)
        ax.set_xlabel("Available time T (s, 20 Hz env steps)")
        ax.set_ylim(0, None)
    axes[0].set_ylabel("Episodes successful within T (%)")
    fig.suptitle("Success rate vs available time SR(T) (recorded success times of the action-budget rollouts)", fontsize=9, y=1.0)
    finish(fig, "fig8_success_vs_time_budget", curve, axes[0], ncol=5, y=-0.1)

    # fig9 suite-level success
    suite = d["suite"]
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6), sharey=True)
    series = [None, *betas]
    width = 0.8 / len(series)
    for ax, s in zip(axes, HORIZONS, strict=True):
        for k, b in enumerate(series):
            if not have(b, s):
                continue
            g = suite[suite["method"] == cond(b, s)].set_index("suite").reindex(SUITES)
            ci = np.array([metrics.wilson(int(k_), int(n_)) for k_, n_ in zip(g["successes"], g["episodes"], strict=True)])
            x = np.arange(len(SUITES)) + (k - (len(series) - 1) / 2) * width
            ax.bar(x, 100 * g["success_rate"], width=width * 0.92, color="#b0b0b0" if b is None else BETA_COLOR[b], zorder=2,
                   label="Naive async (EXP010)" if b is None else f"RTC β = {b:g}")  # fmt: skip
            errbar(ax, x, 100 * g["success_rate"], 100 * ci[:, 0], 100 * ci[:, 1])
        ax.set_xticks(range(len(SUITES)), [metrics.SUITE_LABELS[x] for x in SUITES])
        ax.set_title(f"Execution horizon s = {s}", fontsize=9)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("Success rate (%)")
    fig.suptitle("Suite-level success (10 tasks x 10 episodes per bar, 95% Wilson CI)", fontsize=9, y=1.0)
    finish(fig, "fig9_suite_success", suite, axes[0], ncol=5, y=-0.1)

    # fig10 late chunks, deadline misses, buffer underflow
    order = [x for x in methods][::-1]
    colors = ["#b0b0b0" if INFO[x]["exec"] == "naive" else BETA_COLOR[INFO[x]["beta"]] for x in order]
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 0.3 * len(order) + 1.4), sharey=True)
    specs = (("late_chunk_rate", 100, "Late chunks: d > s (% of later chunks)", "{:.0f}"),
             ("deadline_miss_rate", 100, "Deadline misses: d > d_est (% of later chunks, RTC)", "{:.1f}"),
             ("underflow_steps_per_episode", 1, "Buffer underflow (hold steps per episode)", "{:.2f}"))  # fmt: skip
    for ax, (col, scale, title, fmt) in zip(axes, specs, strict=True):
        vals = np.array([rt.loc[x, col] * scale for x in order], dtype=float)
        ax.barh(np.arange(len(order)), np.nan_to_num(vals), color=colors, zorder=2)
        for yy, v in enumerate(vals):
            ax.annotate("n/a" if np.isnan(v) else fmt.format(v), (0 if np.isnan(v) else v, yy), xytext=(4, 0), textcoords="offset points", va="center", fontsize=6.5)
        ax.set_title(title, fontsize=8.5)
        ax.set_xlim(0, max(1.0, float(np.nanmax(vals)) * 1.25))
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(np.arange(len(order)), [LABEL[x] for x in order], fontsize=7.5)
    fig.suptitle("Asynchronous execution outside its regular regime (d <= s and d <= H - s)", fontsize=9, y=1.02)
    finish(fig, "fig10_deadline_late_underflow", rt.reset_index()[["method", "label", "late_chunk_rate", "deadline_miss_rate", "deadline_misses", "later_chunks", "delay_error_mean", "underflow_steps_per_episode", "underflow_episode_share"]])

    # fig11 effective re-planning interval against the nominal execution horizon
    fig, ax = plt.subplots(figsize=(7.4, 0.3 * len(order) + 1.3))
    vals = np.array([rt.loc[x, "replan_interval_steps"] for x in order], dtype=float)
    ax.barh(np.arange(len(order)), vals, color=colors, zorder=2)
    for yy, x in enumerate(order):
        ax.plot([INFO[x]["horizon"]] * 2, [yy - 0.4, yy + 0.4], color=INK, linewidth=1.6, zorder=3)
        ax.annotate(f"{vals[yy]:.1f} steps (delay {rt.loc[x, 'delay_steps_mean']:.1f}, latency {rt.loc[x, 'latency_mean_ms']:.0f} ms)", (vals[yy], yy), xytext=(4, 0), textcoords="offset points", va="center", fontsize=6.5)
    ax.set_yticks(np.arange(len(order)), [LABEL[x] for x in order], fontsize=7.5)
    ax.set_xlim(0, float(vals.max()) * 1.75)
    ax.set_xlabel("Control steps between two chunk requests (20 Hz); black tick: nominal execution horizon s")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_title("Effective re-planning interval (mean over episodes)", fontsize=9)
    finish(fig, "fig11_replanning_interval", rt.reset_index()[["method", "label", "horizon", "replan_interval_steps", "executed_per_chunk", "delay_steps_mean", "latency_mean_ms", "latency_median_ms", "latency_p95_ms", "action_age_steps"]])

    # fig12 paired success / failure transitions
    pr = d["paired"]
    pr = pr[pr["family"].isin(["beta_vs_5", "beta_other", "horizon"])] if len(pr) else pr
    if len(pr):
        fig, ax = plt.subplots(figsize=(8.0, 0.27 * len(pr) + 1.3))
        yp = np.arange(len(pr))[::-1]
        ax.barh(yp, pr["improved"], color=METHOD_COLORS[0], zorder=2, label="only the second condition succeeds")
        ax.barh(yp, -pr["regressed"], color="#b0b0b0", zorder=2, label="only the first condition succeeds")
        lim = max(pr["improved"].max(), pr["regressed"].max()) * 1.18 + 4
        for yy, r in zip(yp, pr.itertuples(), strict=True):
            ax.annotate(f"{r.improved}", (r.improved, yy), xytext=(3, 0), textcoords="offset points", va="center", fontsize=6.5)
            ax.annotate(f"{r.regressed}", (-r.regressed, yy), xytext=(-3, 0), textcoords="offset points", va="center", ha="right", fontsize=6.5)
            ax.annotate(f"{100 * r.sr_change:+.1f} pts, p {G._p(r.mcnemar_p)}", (1.02, yy), xycoords=("axes fraction", "data"), va="center", fontsize=6.5, color=INK_2, annotation_clip=False)
        ax.set_yticks(yp, [f"{LABEL[r['from']]}  →  {LABEL[r['to']]}" for _, r in pr.iterrows()], fontsize=7)
        ax.set_xlim(-lim, lim)
        ax.axvline(0, color=INK_2, linewidth=0.8)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(f"Discordant episode pairs of {int(pr['pairs'].iloc[0])} (same task, init state and seeds)")
        ax.set_title("Paired outcome changes (action budget; exact McNemar p, unadjusted)", fontsize=9)
        finish(fig, "fig12_paired_transitions", pr, ax, ncol=2, y=-0.03)

    # fig13 (supplementary) executed actions of rule-selected episode pairs: the lowest episode of Long / Object at s = 10 that
    # only the lowest beta solves, and the lowest one that only the highest beta solves
    cases = d.get("cases") or []
    if cases:
        fig, axes = plt.subplots(len(cases), 1, figsize=(9.6, 2.2 * len(cases) + 0.6), squeeze=False)
        rows13 = []
        for ax, case in zip(axes[:, 0], cases, strict=True):
            for b, tr in case["runs"].items():
                speed = np.linalg.norm(tr["executed"][:, :6], axis=1)
                ax.plot(np.arange(len(speed)) / CONTROL_HZ, speed, color=BETA_COLOR[b], linewidth=1.1, label=f"β = {b:g}")
                switch = np.flatnonzero(np.diff(tr["source"]) != 0) + 1
                ax.plot(switch / CONTROL_HZ, np.full(len(switch), -0.12 - 0.12 * list(case["runs"]).index(b)), linestyle="", marker="|", markersize=5, color=BETA_COLOR[b])
                rows13 += [{"case": case["title"], "beta": b, "t_s": k / CONTROL_HZ, "arm_action_norm": float(v), "source_chunk": int(c)}
                           for k, (v, c) in enumerate(zip(speed, tr["source"], strict=True))]  # fmt: skip
            ax.set_title(case["title"], fontsize=8.5)
            ax.set_ylabel("|arm action|")
        axes[-1, 0].set_xlabel("Time (s); ticks below the curves: chunk switches")
        fig.suptitle("Executed actions of rule-selected episode pairs (normalised units; holds are zero-motion steps)", fontsize=9, y=1.0)
        fig.tight_layout()
        finish(fig, "fig13_selected_episode_actions", pd.DataFrame(rows13), axes[0, 0], ncol=2, y=-0.02)

    # fig14 (supplementary) chunk latency per rollout job = one condition on one suite. y ticks are multiples of the control
    # period, so every grid line is a boundary between two numbers of delay steps
    jobs = d.get("jobs")
    if jobs is not None and len(jobs):
        from matplotlib.lines import Line2D

        period = 1000.0 / CONTROL_HZ
        marker = dict(zip(SUITES, ("o", "s", "^", "D"), strict=True))
        offset = dict(zip(SUITES, np.linspace(-0.27, 0.27, len(SUITES)), strict=True))
        series = [None, *betas]
        names = ["Naive async\n(EXP010)", *[f"β = {b:g}" + ("\n(EXP010)" if b == REFERENCE_BETA else "") for b in betas]]
        lo = np.floor(float(jobs["latency_p5_ms"].min()) / period) * period
        hi = np.ceil(float(jobs["latency_p95_ms"].max()) / period) * period
        fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), sharey=True)
        for ax, s in zip(axes, HORIZONS, strict=True):
            for k, b in enumerate(series):
                g = jobs[jobs["method"] == cond(b, s)] if have(b, s) else jobs.iloc[:0]
                for _, r in g.iterrows():
                    x = k + offset[r["suite"]]
                    ax.plot([x, x], [r["latency_p5_ms"], r["latency_p95_ms"]], color=INK_2, linewidth=0.8, zorder=2)
                    ax.plot([x], [r["latency_median_ms"]], linestyle="", marker=marker[r["suite"]], markersize=7, markeredgecolor="white", markeredgewidth=1.0,
                            color="#b0b0b0" if b is None else BETA_COLOR[b], zorder=3)  # fmt: skip
            ax.set_xticks(range(len(series)), names)
            ax.set_xlim(-0.55, len(series) - 0.45)
            ax.set_yticks(np.arange(lo, hi + 1, period))
            ax.set_ylim(lo, hi)
            ax.set_title(f"Execution horizon s = {s}", fontsize=9)
        axes[0].set_ylabel("Chunk latency (ms)")
        for edge in np.arange(lo, hi, period):  # the band between two grid lines is one number of delay steps
            axes[1].annotate(f"d = {int(round((edge + period) / period))}", (1.01, edge + period / 2), xycoords=("axes fraction", "data"), va="center", fontsize=7, color=INK_2)
        handles = [Line2D([], [], linestyle="", marker=marker[x], markersize=7, color=INK_2, markeredgecolor="white", label=metrics.SUITE_LABELS[x]) for x in SUITES]
        fig.legend(handles=handles, loc="lower center", ncol=len(SUITES), fontsize=8, bbox_to_anchor=(0.5, -0.08))
        fig.suptitle("Chunk latency per rollout job (one condition on one suite): median of the later chunks, whiskers 5th to 95th percentile;\n"
                     "d = delay in control steps, ceil(latency x 20 Hz)", fontsize=9, y=1.04)  # fmt: skip
        finish(fig, "fig14_latency_by_rollout_job", jobs)
    return out


# ---------------------------------------------------------------------------------------------- report
def selected_cases(ep: pd.DataFrame, methods: list[str]) -> list[dict]:
    """Episode pairs for the action plot, chosen by rule: in LIBERO-Long and LIBERO-Object at s = 10, the lowest episode (task,
    then episode index) that only the lowest beta solves, and the lowest one that only the highest beta solves."""
    have = [b for b in BETAS if cond(b, 10) in methods]
    if len(have) < 2:
        return []
    low, high, cases = have[0], have[-1], []
    for suite in ("libero_10", "libero_object"):
        e = ep[(ep["suite"] == suite) & ep["method"].isin([cond(low, 10), cond(high, 10)])].sort_values(["task_id", "episode_index"])
        wide = e.pivot_table(index=["task_id", "episode_index"], columns="method", values="success", aggfunc="first").astype(bool)
        for winner, loser in ((low, high), (high, low)):
            ids = wide.index[wide[cond(winner, 10)] & ~wide[cond(loser, 10)]]
            if not len(ids):
                continue
            task_id, k = ids[0]
            runs = {}
            for b in (low, high):
                r = e[(e["method"] == cond(b, 10)) & (e["task_id"] == task_id) & (e["episode_index"] == k)].iloc[0]
                with np.load(Path(r["run_dir"]) / r["trajectory_path"], allow_pickle=True) as z:
                    runs[b] = {"executed": z["executed_actions_norm"], "source": z["executed_source_chunk"], "success": bool(r["success"]),
                               "episode_id": r["episode_id"]}  # fmt: skip
            cases.append({"title": f"{metrics.SUITE_LABELS[suite]} task {task_id}, episode {k}, s = 10: only β = {winner:g} succeeds", "suite": suite,
                          "task_id": int(task_id), "episode_index": int(k), "winner": winner, "runs": runs})  # fmt: skip
    return cases


def _pair_md(df: pd.DataFrame) -> str:
    return _md_table(["Family", "Comparison", "SR % from → to", "Δ pts [95% CI, task bootstrap]", "Only-to / only-from succeeds", "McNemar p", "Holm p",
                      "Tasks better / worse / tied"],
                     [[r["family"], f"{LABEL[r['from']]} → {LABEL[r['to']]}", f"{100 * r['sr_from']:.1f} → {100 * r['sr_to']:.1f}",
                       f"{_signed(100 * r['sr_change'])} [{_signed(100 * r['bootstrap_ci95_low'])}, {_signed(100 * r['bootstrap_ci95_high'])}]",
                       f"{r['improved']} / {r['regressed']}", G._p(r["mcnemar_p"]), G._p(r["mcnemar_p_holm"]),
                       f"{r['tasks_improved']} / {r['tasks_regressed']} / {r['tasks_tied']}"] for _, r in df.iterrows()], ["l", "l"] + ["r"] * 6)  # fmt: skip


def analyse(source: str, reports_dir: Path) -> None:
    data = load_conditions(source)
    ep, tk, methods, integrity = data["ep"], data["tk"], data["methods"], data["integrity"]
    suffix = "" if source == "main" else f"_{source}"
    tables, figs = reports_dir / "tables", reports_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    tp, fp = tables / f"EXP011{suffix}", figs / f"EXP011{suffix}"
    print(f"[analysis] {source}: {len(methods)} conditions, {len(ep)} episodes; integrity {integrity['passed']} (pairing {integrity['pairing_passed']})")
    if not integrity["passed"]:
        Path(f"{tp}_joint_integrity.json").write_text(json.dumps(integrity, indent=2, default=str))
        raise SystemExit("[analysis] joint integrity / pairing gate failed")
    label, proto = {m: LABEL[m] for m in methods}, {m: PROTO[m] for m in methods}
    chunks, steps = chunk_table(ep, {m: INFO[m]["beta"] for m in methods})
    master = B.master(ep, tk, chunks[~chunks["first"]].rename(columns={"d_actual": "delay_steps"}), methods, label, proto)
    master["sr_time_constrained"] = [float(ep[ep["method"] == m]["success_tc"].mean()) for m in methods]
    master["gpu_peak_mem_gb"] = [float(tk[tk["method"] == m]["gpu_peak_mem_allocated_gb"].max()) for m in methods]
    suite, _ = B.suite_table(ep, methods, label)
    families = comparisons(methods)
    pr, pr_tc, pr_suite = G.paired(ep, families, "success"), G.paired(ep, families, "success_tc"), paired_suites(ep, families)
    hz, hz_tc = horizon_effect(ep, methods), horizon_effect(ep, methods, "success_tc")
    cont, rt, wt = continuity_table(ep, chunks, methods), realtime_table(ep, chunks, master, methods), weights_table(steps, methods)
    jobs = job_latency_table(ep, chunks, methods)
    assoc = job_latency_association(jobs)
    ends = failure_end_table(ep, methods)
    tr = transitions(ep, methods)
    counts = transition_counts(tr)
    probe, fixed = probe_tables(), fixed_delay_table()
    t_max = float(np.ceil(ep["n_steps"].max() / CONTROL_HZ))
    curve = B.time_budget_curve(ep, t_max, 0.25, methods, label, proto)
    points = [t for t in (10, 15, 20, 30, 45) if t <= t_max]
    sr_t = curve[curve["t_s"].isin(points)].pivot_table(index="method", columns="t_s", values="success_rate").reindex(methods)
    task = ep.pivot_table(index=["suite", "task_id"], columns="method", values="success", aggfunc="sum").reindex(columns=methods).reset_index()
    for name, df in (("master_metrics", master), ("suite_success", suite), ("task_success", task), ("paired", pr), ("paired_time_constrained", pr_tc),
                     ("paired_by_suite", pr_suite), ("horizon_effect", hz), ("horizon_effect_time_constrained", hz_tc), ("continuity", cont),
                     ("realtime", rt), ("latency_by_rollout_job", jobs), ("failed_episode_end_motion", ends), ("guidance_weight_by_step", wt), ("episode_outcomes_by_beta", tr), ("transition_counts", counts),
                     ("adaptability_probe", None if probe is None else probe[1]), ("adaptability_probe_by_step", None if probe is None else probe[2]),
                     ("fixed_delay_rollouts", fixed), ("success_within_time", sr_t.reset_index())):  # fmt: skip
        if df is not None and len(df):
            df.to_csv(f"{tp}_{name}.csv", index=False, na_rep="N/A")
    ep.drop(columns=[c for c in ("init_obs_fingerprint", "first_chunk_fingerprint") if c in ep]).to_csv(f"{tp}_episodes.csv.gz", index=False, compression="gzip")
    chunks.to_csv(f"{tp}_chunks.csv.gz", index=False, compression="gzip")
    if probe is not None:
        probe[0].to_csv(f"{tp}_adaptability_probe_chunks.csv.gz", index=False, compression="gzip")

    mi, ci_, ri = master.set_index("method"), cont.set_index("method"), rt.set_index("method")
    pc = lambda v, spec=".1f": F(100 * v, spec) if pd.notna(v) else "–"  # noqa: E731
    sr_md = _md_table(["Condition", *[metrics.SUITE_LABELS[s] for s in SUITES], "All: action budget [95% CI]", "All: time-constrained", "Completion s",
                       *[f"SR({t} s)" for t in points]],
                      [[LABEL[m], *[f"{int(suite[(suite['method'] == m) & (suite['suite'] == s)]['successes'].iloc[0])}" for s in SUITES],
                        f"{100 * mi.loc[m, 'success_rate']:.1f} [{100 * mi.loc[m, 'sr_ci_low']:.1f}, {100 * mi.loc[m, 'sr_ci_high']:.1f}]",
                        f"{100 * mi.loc[m, 'sr_time_constrained']:.1f}", f"{mi.loc[m, 'completion_time_s_mean']:.2f}",
                        *[f"{100 * sr_t.loc[m, t]:.1f}" for t in points]] for m in methods], ["l"] + ["r"] * (7 + len(points)))  # fmt: skip
    ci3 = lambda r, k: f"{_signed(r[k + '_pts'])} [{_signed(r[k + '_ci_low'])}, {_signed(r[k + '_ci_high'])}]"  # noqa: E731
    hz_md = lambda t: _md_table(["Condition", "SR % s = 10", "SR % s = 25", "ΔSR = SR(10) − SR(25) [95% CI]", "Interaction = ΔSR(β) − ΔSR(5) [95% CI]"],  # noqa: E731
                                [[r["condition"], f"{r['sr_s10']:.1f}", f"{r['sr_s25']:.1f}", ci3(r, "delta"),
                                  ci3(r, "interaction") if pd.notna(r.get("interaction_pts")) else "–"] for _, r in t.iterrows()],
                                ["l"] + ["r"] * 4) if len(t) else "both horizons of a condition are needed\n"  # fmt: skip
    has_rtc = "rtc_velocity_ratio" in cont
    cont_md = _md_table(["Condition", "Boundary jump 7-D [95% CI] / arm", "Within-chunk step", "Jump / step", "Distance to the replaced plan: frozen / intermediate / executed overlap",
                         "RTC correction norm", "Correction / base velocity", "RTC displacement per action: frozen / intermediate / new / executed",
                         "Region sizes: frozen / intermediate / new", "Executed per chunk: actions (frozen / intermediate / new %)"],
                        [[r["label"], f"{r['boundary_jump']:.3f} [{r['boundary_jump_ci_low']:.3f}, {r['boundary_jump_ci_high']:.3f}] / {r['boundary_jump_arm']:.3f}",
                          f"{r['within_chunk_jump']:.3f}", f"{r['boundary_to_within_ratio']:.2f}",
                          f"{r['frozen_error']:.3f} / {r['intermediate_error']:.3f} / {r['executed_overlap_error']:.3f}",
                          F(r.get("rtc_corr_norm", np.nan), ".2f") if has_rtc else "–", F(r.get("rtc_velocity_ratio", np.nan), ".3f") if has_rtc else "–",
                          " / ".join(F(r.get(f"disp_{k}", np.nan), ".3f") for k in (*REGIONS, "executed")) if has_rtc else "–",
                          f"{r['frozen_len']:.1f} / {r['intermediate_len']:.1f} / {r['new_len']:.1f}",
                          f"{r['executed_per_chunk']:.1f} ({pc(r['executed_frozen_share'], '.0f')} / {pc(r['executed_intermediate_share'], '.0f')} / {pc(r['executed_new_share'], '.0f')})"]
                         for _, r in cont.iterrows()], ["l"] + ["r"] * 9)  # fmt: skip
    wrows = []
    for m in methods:
        g = wt[wt["method"] == m].sort_values("step") if len(wt) else wt
        if not len(g):
            continue
        rec = bool(g["recorded"].all())
        w = g["weight_mean"] if rec else g["expected_weight"]
        wrows.append([LABEL[m], "recorded" if rec else "rule (EXP010 recorded no weights)", *[f"{x:.2f}" for x in w],
                      f"{int(g['expected_at_beta'].sum())} / {len(g)}" + (f" ({100 * g['share_at_beta'].mean():.0f} % recorded)" if rec else ""),
                      " / ".join(f"{x:.2f}" for x in g["corr_over_velocity_mean"]) if rec else "–"])  # fmt: skip
    w_md = _md_table(["Condition", "Source", *[f"τ={k / G.FLOW_STEPS:.1f}" for k in range(G.FLOW_STEPS)], "Steps at β", "Correction / base velocity per step"],
                     wrows, ["l", "l"] + ["r"] * (G.FLOW_STEPS + 2)) if wrows else "no RTC condition\n"  # fmt: skip
    rt_md = _md_table(["Condition", "Chunk latency mean / median / p95 ms", "Delay d mean / median / p95", "Re-plan interval", "Executed per chunk", "Obs→action age",
                       "Late chunks d > s %", "Deadline miss % (misses / later chunks)", "d_actual − d_est mean (exact / early %)", "d_est capped by prefix %",
                       "Underflow steps / ep (episodes %)", "Hold steps / ep (ratio %)", "Calls / ep", "Inference / success s"],
                      [[r["label"], f"{r['latency_mean_ms']:.1f} / {r['latency_median_ms']:.1f} / {r['latency_p95_ms']:.1f}",
                        f"{r['delay_steps_mean']:.2f} / {r['delay_steps_median']:.0f} / {r['delay_steps_p95']:.0f}", f"{r['replan_interval_steps']:.1f}",
                        f"{r['executed_per_chunk']:.1f}", f"{r['action_age_steps']:.1f}", pc(r["late_chunk_rate"]),
                        f"{pc(r['deadline_miss_rate'])} ({r['deadline_misses']} / {r['later_chunks']})" if pd.notna(r["deadline_miss_rate"]) else "–",
                        f"{r['delay_error_mean']:+.2f} ({pc(r['delay_error_exact_rate'])} / {pc(r['delay_error_early_rate'])})" if pd.notna(r["delay_error_mean"]) else "–",
                        pc(r["estimate_capped_rate"]), f"{r['underflow_steps_per_episode']:.2f} ({pc(r['underflow_episode_share'], '.0f')})",
                        f"{r['hold_steps_per_episode']:.1f} ({pc(r['hold_time_ratio'])})", f"{r['policy_calls_per_episode']:.1f}",
                        f"{r['inference_cost_per_success_s']:.1f}"] for _, r in rt.iterrows()], ["l"] + ["r"] * 13)  # fmt: skip
    suite_pair = pr_suite[pr_suite["family"] == "beta_vs_5"] if len(pr_suite) else pr_suite
    sp_md = _md_table(["Suite", "Comparison", "Successes of 100 from → to", "Δ pts", "Only-to / only-from", "McNemar p", "Holm p (24 tests)"],
                      [[metrics.SUITE_LABELS[r["scope"]], f"{LABEL[r['from']]} → {LABEL[r['to']]}", f"{100 * r['sr_from']:.0f} → {100 * r['sr_to']:.0f}",
                        f"{100 * r['sr_change']:+.0f}", f"{r['improved']} / {r['regressed']}", G._p(r["mcnemar_p"]), G._p(r["mcnemar_p_holm"])]
                       for _, r in suite_pair.iterrows()], ["l", "l"] + ["r"] * 5) if len(suite_pair) else "no pairs\n"  # fmt: skip
    cnt = counts[counts["scope"].isin(["all", "libero_10", "libero_object"])] if len(counts) else counts
    cnt_md = _md_table(["s", "β low vs high", "Scope", "Both", "Only low β", "Only high β", "Neither", "Only low β while high β has the smaller jump"],
                       [[str(r["horizon"]), f"{r['low_beta']:g} vs {r['high_beta']:g}", "All" if r["scope"] == "all" else metrics.SUITE_LABELS[r["scope"]],
                         str(r["both"]), str(r["only_low_beta"]), str(r["only_high_beta"]), str(r["neither"]), str(r["only_low_beta_and_high_beta_smoother"])]
                        for _, r in cnt.iterrows()], ["r", "l", "l"] + ["r"] * 5) if len(cnt) else "fewer than two β\n"  # fmt: skip
    if probe is None:
        probe_md = "not recorded (exp011_verify_fixed has no probe arm runs)\n"
    else:
        probe_md = _md_table(["s", "β", "Chunks (episodes)", "Steps at β", "Correction / base velocity", "Distance to the chunk without RTC: frozen / intermediate / new / executed",
                              "Distance to the replaced plan: frozen / intermediate / executed overlap", "… of the chunk without RTC",
                              "Pull towards the replaced plan: frozen / intermediate / executed overlap"],
                             [[str(int(r["horizon"])), f"{r['beta']:g}", f"{int(r['chunks'])} ({int(r['episodes'])})", "–" if r["beta"] == 0 else f"{r['steps_at_beta']:.0f} / {G.FLOW_STEPS}",
                               f"{r['corr_over_velocity']:.3f}", " / ".join(f"{r[f'to_unguided_{k}']:.3f}" for k in (*REGIONS, "executed")),
                               " / ".join(f"{r[f'to_previous_{k}']:.3f}" for k in ("frozen", "intermediate", "executed_overlap")),
                               " / ".join(f"{r[f'unguided_to_previous_{k}']:.3f}" for k in ("frozen", "intermediate", "executed_overlap")),
                               " / ".join(f"{r[f'pull_{k}']:.2f}" for k in ("frozen", "intermediate", "executed_overlap"))] for _, r in probe[1].iterrows()],
                             ["r", "r"] + ["r"] * 7)  # fmt: skip
    fixed_md = "not recorded\n" if fixed is None else _md_table(
        ["Arm", "Episodes (successes)", "Requests as scheduled", "Re-plan interval", "Boundary jump", "Within-chunk step",
         "Distance to the replaced plan: frozen / intermediate / executed overlap", "Correction / base velocity", "RTC displacement on executed actions"],
        [[r["arm"], f"{r['episodes']} ({r['successes']})", str(r["request_schedule_as_expected"]), f"{r['replan_interval_steps']:.1f}", f"{r['boundary_jump']:.3f}",
          f"{r['within_chunk_jump']:.3f}", f"{r['frozen_error']:.3f} / {r['intermediate_error']:.3f} / {r['executed_overlap_error']:.3f}",
          f"{r['rtc_velocity_ratio']:.3f}", f"{r['disp_executed']:.3f}"] for _, r in fixed.iterrows()], ["l"] + ["r"] * 8)  # fmt: skip
    job_md = _md_table(["Condition", "Suite", "Started", "Successes (vs β = 5 job)", "Latency median [p5, p95] ms", "vs β = 5 job ms", "Delay d mean (vs β = 5 job)",
                        "d ≤ 19 / 20 / 21 / ≥ 22 %", "d_est mean", "Deadline miss %"],
                       [[r["label"], metrics.SUITE_LABELS[r["suite"]], r["started"] + ("" if r["runs"] == 1 else f" ({r['runs']} runs)"),
                         f"{r['successes']} / {r['episodes']}" + (f" ({r['successes_vs_beta5']:+.0f})" if pd.notna(r["successes_vs_beta5"]) and r["beta"] != REFERENCE_BETA else ""),
                         f"{r['latency_median_ms']:.0f} [{r['latency_p5_ms']:.0f}, {r['latency_p95_ms']:.0f}]",
                         f"{r['latency_median_vs_beta5_ms']:+.0f}" if pd.notna(r["latency_median_vs_beta5_ms"]) and r["beta"] != REFERENCE_BETA else "–",
                         f"{r['delay_steps_mean']:.2f}" + (f" ({r['delay_steps_mean_vs_beta5']:+.2f})" if pd.notna(r["delay_steps_mean_vs_beta5"]) and r["beta"] != REFERENCE_BETA else ""),
                         " / ".join(pc(r[k], ".0f") for k in ("delay_le19_share", "delay_20_share", "delay_21_share", "delay_ge22_share")),
                         F(r["d_est_mean"], ".2f"), pc(r["deadline_miss_rate"])] for _, r in jobs.iterrows()], ["l", "l", "l"] + ["r"] * 7)  # fmt: skip
    ei = ends.set_index(["method", "scope"]) if len(ends) else ends
    end_md = _md_table(["Condition", "Failed episodes", "Std of the arm action norm, last 100 actions: median [q25, q75]",
                        *[f"Below 0.2: {x} %" for x in ("all", *[metrics.SUITE_LABELS[s] for s in SUITES])]],
                       [[LABEL[m], str(int(ei.loc[(m, "all"), "failed_episodes"])),
                         f"{ei.loc[(m, 'all'), 'end_action_std_median']:.3f} [{ei.loc[(m, 'all'), 'end_action_std_q25']:.3f}, {ei.loc[(m, 'all'), 'end_action_std_q75']:.3f}]",
                         *[f"{pc(ei.loc[(m, s), 'low_variation_share'], '.0f')} ({int(ei.loc[(m, s), 'failed_episodes'])})" if (m, s) in ei.index else "–" for s in ("all", *SUITES)]]
                        for m in methods if (m, "all") in ei.index], ["l"] + ["r"] * 7) if len(ends) else "no failed episode\n"  # fmt: skip
    pairing = integrity["pairing"]
    md = (f"# EXP011 — RTC guidance strength ablation: tables ({source})\n\n"
          "Generated by `python -m qguided_rtc.analysis.rtc_guidance_strength`. Base policy `HuggingFaceVLA/smolvla_libero`, RTC-Identity (LeRobot's "
          "processor, exponential prefix mask), measured latency (d = ceil(latency x 20 Hz)), action budget 280 / 280 / 300 / 520, 10 episodes per task "
          "(init states 0-9), seed 42. β = max guidance weight: the upper bound of the flow-time dependent weight. β = 5 and naive async are EXP010's "
          "runs (reused); naive async is the reference without an RTC correction and is not a β = 0 condition (another sampling path and latency).\n"
          + f"\n## 1. Joint gate\n\n{len(methods)} conditions, {len(ep)} episodes; integrity {integrity['passed']}, pairing {integrity['pairing_passed']} ("
          + "; ".join(f"{k} {v['identical_across_methods']}/{v['of']}" for k, v in pairing.items()) + f"). Commits: {[c[:7] for c in integrity['commits_used']]}; dirty runs: "
          f"{len(integrity['dirty_runs_used'])}. Per-config gates: `EXP011_*_integrity.json`.\n"
          "\n## 2. Success: action budget, time-constrained, within a time budget\n\nSuite columns: successes of 100 (action budget). Time-constrained: the "
          "same rollout cut at the budget in env steps. Completion: mean over successful episodes, holds included.\n\n" + sr_md
          + "\n## 3. Master metrics\n\n" + B.master_md(master)
          + "\n## 4. Paired comparisons, action-budget outcome\n\n" + (_pair_md(pr) if len(pr) else "no pairs\n")
          + "\nExact McNemar test on the 400 episode pairs; Holm within each family (beta_vs_5: 6 tests, beta_other: 6, naive_reference: 8, horizon: 5); "
          "CI of ΔSR: bootstrap over tasks (10,000). The naive_reference tests at β = 5 repeat EXP010's.\n"
          + "\n## 5. Paired comparisons, time-constrained outcome\n\n" + (_pair_md(pr_tc) if len(pr_tc) else "no pairs\n")
          + "\n## 6. Execution horizon x guidance scale\n\nΔSR(β) = SR(s = 10, β) − SR(s = 25, β) in points; interaction(β) = ΔSR(β) − ΔSR(5). Intervals: "
          "bootstrap over the 40 tasks, all conditions of a row resampled together.\n\nAction budget:\n\n" + hz_md(hz) + "\nTime-constrained:\n\n" + hz_md(hz_tc)
          + "\n## 7. Action continuity and RTC correction (later chunks that were started)\n\nRegions of a chunk: frozen = the first min(d_est, prefix length) "
          "indices (prefix weight 1), intermediate = up to the end of the prefix (weights falling to 0), new = the rest (weight 0). Distance to the "
          "replaced plan = |new chunk − rest of the previous chunk| per index. RTC displacement = norm of the mean RTC correction over the flow steps, "
          "per action. Executed per chunk: chunks other than the first and the last of an episode. Normalised action units.\n\n" + cont_md
          + "\n## 8. Guidance weight per flow step\n\nWeight LeRobot applied (mean over the later chunks of the condition), flow time τ = 1 − time. "
          "The rule min(β, ((1 − τ)² + τ²) / (τ(1 − τ))) is checked for every recorded chunk by the gate.\n\n" + w_md
          + "\n## 9. Real-time quantities\n\nLater chunks = every chunk after the first of an episode. Late chunk: d_actual > s. Deadline miss (RTC): "
          "d_actual > d_est, where d_est = min(max of the last 10 measured delays or the initial estimate 20, prefix length) is what RTC was given when "
          "the chunk was requested; denominator = all later chunks. Delay-estimate error: d_actual − d_est. Underflow: hold steps because the current "
          "chunk ran out. Inference / success: total inference time of the condition divided by its successes. Latency per rollout job: section 14.\n\n" + rt_md
          + "\n## 10. Suite-level comparisons with β = 5\n\n" + sp_md
          + "\n## 11. Episodes only one of two β solves\n\nSame task, init state and seeds. Last column: the episodes only the lower β solves in which "
          "the higher β had the smaller mean boundary jump.\n\n" + cnt_md
          + "\n## 12. Same-input probe: what β changes on one and the same input\n\nexp011_verify_fixed, β = 5 rollouts at a fixed delay of 20 steps: every "
          "chunk with a prefix sampled again at β = 0, 1, 3, 5, 10 from the same observation, noise, prefix and delay estimate. Pull = share of the "
          "way from the chunk without RTC to the replaced plan (projection). These are proxies of how much the guidance holds the new chunk to the old "
          "plan; they do not measure adaptation to a changed scene.\n\n" + probe_md
          + "\n## 13. Fixed-delay rollouts per β (delay 20 steps, 8 episodes each)\n\nThe request schedule is the same for every β; too few episodes for "
          "success rates.\n\n" + fixed_md
          + "\n## 14. Chunk latency per rollout job\n\nA rollout job is one condition on one suite: one process on one GPU. Later chunks only; [p5, p95] is the "
          "spread inside the job. β = 5 and naive async are EXP010's jobs, run on another day. vs β = 5 job: median latency, or mean delay, minus that "
          "of the β = 5 job of the same horizon and suite; a difference there is a difference between two jobs and is not caused by β (the sampling "
          "cost does not depend on β). Delay d = ceil(latency x 20 Hz): 1,000 ms is the boundary between 20 and 21 steps.\n\n" + job_md
          + ("" if "spearman_rho" not in assoc else
             f"\nExploratory (not part of the plan): over the {assoc['jobs']} jobs with β ≠ 5, {assoc['slower_than_beta5_job']} have a higher median latency than "
             f"the β = 5 job of their horizon and suite (mean difference {assoc['latency_median_diff_mean_ms']:+.1f} ms; mean delay {assoc['delay_diff_mean']:+.2f} steps, "
             f"from {assoc['delay_diff_min']:+.2f} to {assoc['delay_diff_max']:+.2f}). Rank correlation between a job's difference in mean delay and its difference in "
             f"successes from that β = 5 job: Spearman ρ = {assoc['spearman_rho']:+.2f} (p = {assoc['spearman_p']:.3f}, unadjusted). β differs between these "
             "jobs as well, so this is not an estimate of the effect of the delay.\n")
          + "\n## 15. End of failed episodes (exploratory)\n\nNot part of the plan. Per failed episode: standard deviation of the arm action norm (dimensions 0-5, "
          "normalised units) over its last 100 executed actions, hold steps left out. A rollout that keeps one motion going until the budget ends has a low "
          "value. Below 0.2: share of the failed episodes under a threshold set by hand (number of failed episodes in brackets). The number does not say why "
          "a rollout ends this way.\n\n" + end_md)  # fmt: skip
    Path(f"{tp}_results.md").write_text(md)
    made = figures(fp, {"master": master, "continuity": cont, "realtime": rt, "methods": methods, "ep": ep, "chunks": chunks, "curve": curve, "suite": suite,
                        "paired": pr, "horizon_effect": hz, "weights": wt, "jobs": jobs, "probe_summary": None if probe is None else probe[1],
                        "probe_by_step": None if probe is None else probe[2], "cases": selected_cases(ep, methods)})  # fmt: skip
    Path(f"{tp}_analysis.json").write_text(json.dumps({
        "source": source, "conditions": methods, "joint_integrity": integrity, "master": master.to_dict("records"), "paired": pr.to_dict("records"),
        "paired_time_constrained": pr_tc.to_dict("records"), "horizon_effect": hz.to_dict("records"),
        "horizon_effect_time_constrained": hz_tc.to_dict("records"), "continuity": cont.to_dict("records"), "realtime": rt.to_dict("records"),
        "latency_by_rollout_job": jobs.to_dict("records"), "latency_by_rollout_job_association": assoc, "failed_episode_end_motion": ends.to_dict("records"), "transition_counts": counts.to_dict("records"), "adaptability_probe": None if probe is None else probe[1].to_dict("records"),
        "fixed_delay_rollouts": None if fixed is None else fixed.to_dict("records")}, indent=2, default=str))  # fmt: skip
    print(f"[analysis] EXP011 tables -> {tp}_*; figures -> {made}")


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--config", help="gate of one config (exp011_verify_fixed | exp011_verify_measured | exp011_rtc_guidance_strength)")
    cli.add_argument("--gate-only", action="store_true")
    cli.add_argument("--arms", help="with --config: gate only these arms (comma-separated), e.g. while the other arms are still pending")
    cli.add_argument("--source", choices=sorted(SOURCES), default="main", help="conditions for the full analysis")
    cli.add_argument("--reports-dir", type=Path, default=REPO_ROOT / "reports")
    args = cli.parse_args(argv)
    tables = args.reports_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    stems = [args.config] if args.config else [s for s, _, _ in SOURCES[args.source] if s.startswith("exp011")]
    for stem in stems:
        report, _, _, _ = gate(stem, args.arms if args.config else None)
        (tables / f"EXP011_{stem.removeprefix('exp011_')}_integrity.json").write_text(json.dumps(report, indent=2, default=str))
        print_gate(report)
        if not report["passed"]:
            raise SystemExit(f"[gate] {stem} failed")
    if not args.gate_only:
        analyse(args.source, args.reports_dir)


if __name__ == "__main__":
    main()
