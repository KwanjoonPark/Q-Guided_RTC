"""Analyse EXP010: real-time execution (action-budget delayed sync, naive async, RTC-Identity; measured latency) on the
official AGF base policy, without and with the official QGF / AGF M=4 value guidance, next to ideal sync (EXP009).

Arm names: <execution>[_<guidance>[_<variant>]]_s<horizon>, execution in sync | ds | naive | rtc, guidance in qgf |
agf_m4, variant (Phase C, RTC only) in hm (hard mask, window 0-9) | da (hard mask + delay-aligned window).
EXP009's ideal-sync arms vanilla_s10 / qgf_s10 / agf_m4_s10 are read as sync_s10 / sync_qgf_s10 / sync_agf_m4_s10.
Verify arms add _w0 (guidance weight 0), rtc0 (RTC correction switched off), _d<d> (fixed delay), _rerun (second run).

Gate (`--gate-only`, also the first step of the full analysis), per config:
  integrity   every episode once, init state = episode index, success = the rollout's check; the same reset seed,
              sampling seed and initial observation in every arm (horizon_sweep.check_integrity)
  invariants  of every recorded episode, from its trajectory: counters (env steps = actions + holds; holds = first-chunk
              hold + underflow, or the per-chunk holds of delayed sync), termination (success, or exactly the action
              budget, below the safety cap), first chunk (held for its delay, then from index 0), alignment (a later
              asynchronous chunk starts at its index d at its release step), requests (at index s, or at release when
              d > s), delays (d = ceil(latency x 20 Hz) / the fixed d), RTC (every later chunk has a prefix = the rest
              of the current chunk; d_est = min(max(last 10 delays or the initial estimate), prefix length)), underflow
              (a later hold only when the current chunk is used up), guidance (10 guided flow steps on every chunk incl.
              the first, the suite's weight, value term zero outside the guided window, alignment counters = the
              trajectory; Phase C: nothing on the frozen indices, frozen indices = d_est, window = [d_est, d_est + 10)
              on later chunks and [0, 10) on the first, a window that does not fit omitted and counted, a fixed window
              inside the frozen indices fully masked), frames (raw video frames = env steps)
  equalities  verify configs only (identical delay schedule): executed actions of arm pairs that must coincide. Two
              runs of one configuration can split in mid-episode when a rendered frame differs by a pixel level (K24),
              so every arm of such a pair is run twice (<arm> and <arm>_rerun, the second with the policy's input
              images recorded): an episode passes when some run of one arm equals some run of the other for its whole
              length, or when its split between the two recorded runs is a verified render-noise split: every chunk
              and every recorded observation before the first differing chunk identical, the proprioceptive state of
              that chunk identical, and its input images different. Every split is listed, with this evidence where
              both runs were recorded; the pairs of identical configurations give the rate of such splits.
Full analysis (no --gate-only; --source main reads EXP009's main run + exp010_phase_a + exp010_phase_b + exp010_phase_c,
whatever of them exists; --source verify reads exp010_verify_measured + exp010_verify_c_measured, to test the pipeline):
22 conditions = execution (ideal sync, action-budget delayed sync, naive async, RTC-Identity) x guidance (none, QGF,
AGF M=4) x s (10, 25); ideal sync with guidance exists at s = 10 only (EXP009); Phase C adds RTC-Identity + QGF / AGF
M=4 with the delay-aligned hard mask (and, in the verify source, the mask-only diagnostic). Arms listed under
`sweep.not_run` of a config were dropped from the plan and are not expected by the gate; tables and figures hold the
conditions that exist. One action-budget rollout per episode; the time-constrained outcome is the same rollout cut at
the suite limit L in env steps, and SR(T) comes from the recorded success times.
Tables: master metrics, suite / task success, paired comparisons (exact McNemar, Holm per family, bootstrap over
tasks) for the action-budget and the time-constrained outcome, paired completion, RTC x value interaction, real-time
quantities, latency (rollouts, and the separate microbenchmark), guidance and correction statistics (first chunk vs
later chunks), guidance-execution alignment with the guidance utilization rate (GUR), shadow probe (verify run), RTC +
value guidance variants (simple sum / mask only / delay-aligned), delay-estimate error and GUR by that error, Q of the
critic's window in the QGF conditions.
Outputs: reports/tables/EXP010_*.{md,csv,json}, reports/figures/EXP010_fig1-12 (+ _data.csv)
Usage:  python -m qguided_rtc.analysis.guided_realtime_evaluation --config exp010_verify_fixed --gate-only
        python -m qguided_rtc.analysis.guided_realtime_evaluation            # gate of both phases + tables + figures
"""

import argparse
import json
import math
import re
from pathlib import Path

import av
import numpy as np
import pandas as pd

import qguided_rtc
from qguided_rtc.analysis import budget_matched_evaluation as B
from qguided_rtc.analysis import metrics
from qguided_rtc.analysis.horizon_sweep import _md_table, check_integrity, holm, load_sweep
from qguided_rtc.analysis.plotting import GRID, INK, INK_2, METHOD_COLORS, errbar, save, style
from qguided_rtc.analysis.rtc_evaluation import paired_table
from qguided_rtc.analysis.official_guidance_evaluation import first_split
from qguided_rtc.evaluation.sweep import arm_overrides, list_suite_tasks, method_runs, select_arms, sweep_arms
from qguided_rtc.utils.config import load_experiment_config

REPO_ROOT = Path(qguided_rtc.__file__).resolve().parents[2]
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
LIMIT = {"libero_spatial": 280, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
H, CONTROL_HZ, FLOW_STEPS, REGION = 50, 20.0, 10, 10
EXEC_MODE = {"sync": "sync", "ds": "delayed_sync", "naive": "naive_async", "rtc": "rtc", "rtc0": "rtc"}
EXP009_ARMS = {"vanilla_s10": "sync_s10", "qgf_s10": "sync_qgf_s10", "agf_m4_s10": "sync_agf_m4_s10"}
ARM = re.compile(r"^(?P<exec>sync|ds|naive|rtc0|rtc|rtcid)(_(?P<guide>qgf|agf_m4))?(_(?P<variant>hm|da))?(?P<w0>_w0)?_s(?P<s>\d+)(_d(?P<d>\d+))?(?P<rerun>_rerun)?$")
# verify_fixed: arms that implement the same computation under the same fixed delay schedule
EQUAL = [("ds_qgf_w0_s10_d18", "ds_s10_d18"), ("ds_agf_m4_w0_s10_d18", "ds_s10_d18"),
         ("naive_qgf_w0_s10_d18", "naive_s10_d18"), ("naive_agf_m4_w0_s10_d18", "naive_s10_d18"),
         ("rtc_qgf_w0_s10_d18", "rtc_s10_d18"), ("rtc_agf_m4_w0_s10_d18", "rtc_s10_d18"),
         ("rtc0_qgf_s10_d18", "naive_qgf_s10_d18"), ("rtc0_agf_m4_s10_d18", "naive_agf_m4_s10_d18"),
         ("rtc_agf_m4_w0_s25_d27", "rtc_s25_d27")]  # fmt: skip
DIFFERENT = [("rtc_s10_d18", "naive_s10_d18"), ("naive_qgf_s10_d18", "naive_s10_d18"), ("naive_agf_m4_s10_d18", "naive_s10_d18")]
# verify_c_fixed (Phase C): delay-aligned hard mask at d_est = 0 = the simple sum; at weight 0 = RTC-Identity alone
EQUAL_C = [("rtc_qgf_da_s10_d0", "rtc_qgf_s10_d0"), ("rtc_agf_m4_da_s10_d0", "rtc_agf_m4_s10_d0"),
           ("rtc_qgf_da_w0_s10_d18", "rtc_s10_d18"), ("rtc_agf_m4_da_w0_s10_d18", "rtc_s10_d18")]  # fmt: skip
DIFFERENT_C = [("rtc_qgf_da_s10_d18", "rtc_s10_d18"), ("rtc_agf_m4_da_s10_d18", "rtc_s10_d18"), ("rtc_qgf_hm_s10_d18", "rtc_s10_d18"),
               ("rtc_agf_m4_hm_s10_d18", "rtc_s10_d18")]  # fmt: skip


def cfg(stem: str) -> dict:
    return load_experiment_config(REPO_ROOT / "configs/experiment" / f"{stem}.yaml")


def parse_arm(name: str) -> dict:
    m = ARM.match(name)
    if m is None:
        raise ValueError(f"not an EXP010 arm name: {name}")
    return {"exec": m["exec"], "guide": m["guide"] or "", "variant": m["variant"] or "", "weight_zero": bool(m["w0"]), "horizon": int(m["s"]),
            "fixed_delay": None if m["d"] is None else int(m["d"])}  # fmt: skip


def arm_method(config: dict, arm: str) -> dict:
    """Resolved method block of one arm (method file + the arm's overrides)."""
    spec = next(a for a in sweep_arms(config) if a["name"] == arm)
    return load_experiment_config(config["config_files"]["experiment"], arm_overrides(spec), groups={"method": spec["method"]})["method"]


def frame_count(path: Path) -> int:
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        return int(stream.frames) if stream.frames else sum(1 for _ in container.decode(video=0))


# ---------------------------------------------------------------------------------------------- invariants
def check_episode(r: pd.Series, method: dict) -> tuple[dict[str, bool], dict]:
    """Scheduler and guidance invariants of one recorded episode (see the module docstring); plus counts for the report."""
    ex, guide = method["execution"], method["guidance"]
    mode, s, measured = ex["mode"], int(ex["horizon"]), ex["delay_source"] == "measured"
    asynchronous, rtc = mode in ("naive_async", "rtc"), mode == "rtc"
    with np.load(Path(r["run_dir"]) / r["trajectory_path"], allow_pickle=True) as z:
        src, idx = z["executed_source_chunk"], z["executed_chunk_index"]
        req, rel = z["chunk_request_step"].astype(int), z["chunk_release_step"].astype(int)
        start, d, lat = z["chunk_start_index"].astype(int), z["chunk_d_actual"].astype(int), z["chunk_latency_ms"]
        dest, rqi, guided = z["chunk_d_est"], z["chunk_request_index"], z["chunk_guided"].astype(bool)
        prefix = z["chunk_prefix_len"] if "chunk_prefix_len" in z.files else np.full(len(req), np.nan)
        budget, cap = int(z["action_budget"]), int(z["env_step_cap"])
        g = {k: z[k] for k in ("chunk_guided_steps", "chunk_value_disp_by_index", "chunk_value_corr_outside_max", "chunk_rtc_steps",
                               "chunk_rtc_corr_norm", "chunk_value_window_start", "chunk_frozen_indices", "chunk_value_skipped_steps",
                               "chunk_value_corr_norm_premask", "chunk_value_corr_norm_applied", "chunk_value_frozen_max") if k in z.files}  # fmt: skip
        recorded_mode = (str(z["config"][0]), int(z["config"][1]), str(z["config"][3]))
    n, acts, holds, nc = int(r["n_steps"]), int((src >= 0).sum()), int((src < 0).sum()), len(req)
    ok: dict[str, bool] = {"config": recorded_mode == (mode, s, ex["delay_source"])}
    first_hold, underflow = int(r["first_chunk_hold_steps"]), int(r["underflow_steps"])
    if mode == "delayed_sync":  # every chunk is held for its delay (the last one possibly cut by the end of the episode)
        expected_holds = int(sum(min(int(d[c]), n - int(req[c])) for c in range(nc) if req[c] < n))
        ok["counters"] = holds == int(r["hold_steps"]) == expected_holds and underflow == 0
    else:
        ok["counters"] = holds == int(r["hold_steps"]) == first_hold + underflow
    ok["counters"] &= n == acts + holds == len(src) and acts == int(r["executed_actions"])
    if budget > 0:
        ok["termination"] = (((bool(r["success"]) and acts <= budget) or (acts == budget and src[-1] >= 0)) and n < cap
                             and r["termination_reason"] in ("success", "timeout") and budget == LIMIT[r["suite"]])  # fmt: skip
    else:  # ideal sync: the suite limit counts env steps (EXP009)
        ok["termination"] = holds == 0 and ((bool(r["success"]) and n <= LIMIT[r["suite"]]) or n == LIMIT[r["suite"]])
    ok["success_flag"] = bool(r["success"]) == bool(r["success_check"])
    d0 = int(d[0])
    ok["first_chunk"] = start[0] == 0 and bool((src[: min(d0, n)] < 0).all()) and (n <= d0 or (src[d0] == 0 and idx[d0] == 0))
    aligned = True
    for c in range(nc):
        steps = np.flatnonzero(src == c)
        want = int(d[c]) if (asynchronous and c > 0) else 0
        aligned &= int(start[c]) == want
        if steps.size:
            aligned &= steps[0] == rel[c] and idx[steps[0]] == want and bool(np.all(np.diff(idx[steps]) == 1)) and bool(np.all(np.diff(steps) == 1))
    ok["alignment"] = bool(aligned)
    ok["requests"] = bool(np.all(rel == req + d)) and all(req[c + 1] == rel[c] + max(0, s - int(start[c])) for c in range(nc - 1))
    held_first = bool(ex.get("first_chunk_delay")) and mode != "sync"  # otherwise the first chunk is ready at t = 0
    if mode == "sync":
        want_d = np.zeros(nc, int)
    elif measured:
        want_d = np.array([math.ceil(li * CONTROL_HZ / 1e3 - 1e-9) for li in lat])
    else:
        want_d = np.full(nc, int(ex["delay"]))
    want_d[0] = want_d[0] if held_first else 0
    ok["delays"] = bool(np.array_equal(d, want_d))
    misses = 0
    if rtc:
        init = ex["delay"] if ex.get("initial_delay") is None else ex["initial_delay"]
        est_ok = not guided[0]
        for c in range(1, nc):
            left = H - int(rqi[c])
            want = min(int(ex["delay"]) if not measured else max(list(d[1:c])[-int(ex["delay_buffer"]):] or [int(init)]), left)
            est_ok &= bool(guided[c]) and int(dest[c]) == want and int(prefix[c]) == left
            misses += int(d[c] > dest[c])
        ok["rtc_prefix_and_estimate"] = bool(est_ok) and int(r["deadline_misses"]) == (misses if measured else 0)
        if "chunk_rtc_steps" in g:
            ok["rtc_prefix_and_estimate"] &= bool(np.all(g["chunk_rtc_steps"][1:] == FLOW_STEPS)) and g["chunk_rtc_steps"][0] == 0
    else:
        ok["no_prefix_without_rtc"] = not guided.any()
    later_holds = np.flatnonzero((src < 0) & (np.arange(n) >= rel[0]))
    if asynchronous:
        ok["underflow"] = all(idx[k - 1] == H - 1 or src[k - 1] < 0 for k in later_holds) and underflow == len(later_holds)
    executed_region = generated = skipped_windows = masked_out = 0
    if guide["type"] != "none":
        weight = float(guide["weights"][r["suite"]])
        hard_mask, aligned = bool(guide.get("hard_mask", False)), guide.get("window", "fixed") == "delay_aligned"
        window = g["chunk_value_window_start"].astype(int) if "chunk_value_window_start" in g else np.zeros(nc, int)
        omitted = (g["chunk_value_skipped_steps"] > 0) if "chunk_value_skipped_steps" in g else np.zeros(nc, bool)
        skipped_windows = int(omitted.sum())
        expect_steps = 0 if (guide["type"] == "official_qgf" and weight == 0.0) else FLOW_STEPS  # official QGF skips the critic at w = 0
        ok["guidance"] = (bool(np.all(g["chunk_guided_steps"][~omitted] == expect_steps)) and bool(np.all(g["chunk_guided_steps"][omitted] == 0))
                          and float(r["qgf_weight"]) == weight and float(np.nanmax(g["chunk_value_corr_outside_max"])) == 0.0
                          and int(r["qgf_nonfinite_steps"]) == 0)  # fmt: skip
        disp = g["chunk_value_disp_by_index"]
        if hard_mask or aligned:  # Phase C: frozen indices = the estimate RTC was given; nothing of the value term on them
            frozen = g["chunk_frozen_indices"].astype(int)
            est = np.array([0, *[int(x) for x in dest[1:]]])
            want_window = np.where(omitted, 0, est) if aligned else np.zeros(nc, int)  # first chunk: indices 0-9
            ok["frozen_and_window"] = (bool(np.array_equal(frozen, est)) and float(np.nanmax(g["chunk_value_frozen_max"])) == 0.0
                                       and bool(np.array_equal(window, want_window)) and bool(np.all(omitted == (aligned & (est + REGION > H)))))  # fmt: skip
            if hard_mask and not aligned and weight > 0:  # mask only: a window 0-9 inside the frozen indices is removed entirely
                gone = g["chunk_value_corr_norm_applied"] == 0
                ok["frozen_and_window"] &= bool(np.array_equal(gone, est >= REGION)) and bool(np.all(g["chunk_value_corr_norm_premask"] > 0))
                masked_out = int(gone.sum())
        else:
            ok["no_mask_without_phase_c"] = "chunk_value_frozen_max" not in g or bool(np.allclose(g["chunk_value_corr_norm_applied"], g["chunk_value_corr_norm_premask"]))
        if weight > 0:
            acts = disp.sum(axis=1) > 0  # chunks on which the value term acts: all but omitted windows / fully masked ones
            ok["guidance"] &= bool(acts[0]) and bool(np.array_equal(acts, ~omitted & (g["chunk_value_corr_norm_applied"] > 0 if "chunk_value_corr_norm_applied" in g else acts)))
            for c in np.flatnonzero(acts):
                rel = idx[src == c] - window[c]
                executed_region += int(((rel >= 0) & (rel < REGION)).sum())
            generated = REGION * int(acts.sum())
            ok["guidance_alignment_counters"] = (int(r["guided_region_generated"]) == generated and int(r["guided_region_executed"]) == executed_region)
    raw = Path(r["run_dir"]) / str(r.get("raw_video_path") or "")
    ok["frames"] = raw.is_file() and frame_count(raw) == n
    later = np.arange(1, nc)
    stats = {"chunks": nc, "later_chunks": len(later), "late_chunks": int((d[later] > s).sum()), "deadline_misses": misses,
             "underflow_steps": underflow, "delay_over_rest": int(sum(d[c] > H - int(rqi[c]) for c in later)) if asynchronous else 0,
             "estimate_capped": int(sum(dest[c] == H - int(rqi[c]) for c in later)) if rtc else 0,
             "guided_region_generated": generated, "guided_region_executed": executed_region, "over_990_steps": int(n > 990),
             "omitted_windows": skipped_windows, "fully_masked_chunks": masked_out}  # fmt: skip
    return ok, stats


def invariants(ep: pd.DataFrame, config: dict) -> dict:
    out: dict = {}
    for arm in [a["name"] for a in sweep_arms(config)]:
        e = ep[ep["method"] == arm]
        if not len(e):
            continue
        method = arm_method(config, arm)
        failures, totals = [], {}
        for _, r in e.iterrows():
            ok, stats = check_episode(r, method)
            for k, v in stats.items():
                totals[k] = totals.get(k, 0) + v
            if not all(ok.values()):
                failures.append({"episode_id": r["episode_id"], "failed": [k for k, v in ok.items() if not v]})
        out[arm] = {"episodes": len(e), "failures": failures, "passed": not failures, **totals,
                    "terminations": e["termination_reason"].value_counts().to_dict(), "successes": int(e["success"].astype(bool).sum())}  # fmt: skip
    return out


# ---------------------------------------------------------------------------------------------- equalities
def split_evidence(ra: pd.Series, rb: pd.Series) -> dict:
    """Where two episodes first differ: the chunk, how much it differs, and (if recorded) whether its input images differ."""
    with np.load(Path(ra["run_dir"]) / ra["trajectory_path"], allow_pickle=True) as za, np.load(Path(rb["run_dir"]) / rb["trajectory_path"], allow_pickle=True) as zb:
        ca, cb = za["chunks_norm"], zb["chunks_norm"]
        n = min(len(ca), len(cb))
        diff = np.array([float(np.abs(ca[i] - cb[i]).max()) for i in range(n)])
        if not (diff > 0).any():
            return {"first_differing_chunk": None}
        c = int(np.argmax(diff > 0))
        out = {"first_differing_chunk": c, "chunk_request_step": int(za["chunk_request_step"][c]), "chunk_max_abs_diff": float(diff[c]),
               "earlier_chunks_identical": bool((diff[:c] == 0).all())}  # fmt: skip
        if "obs_images" in za.files and "obs_images" in zb.files:
            ia, ib = za["obs_images"][c].astype(int), zb["obs_images"][c].astype(int)
            out.update(observation_recorded=True, image_values_differing=int((ia != ib).sum()), image_max_level_diff=int(np.abs(ia - ib).max()),
                       state_max_abs_diff=float(np.abs(za["obs_state"][c] - zb["obs_state"][c]).max()),
                       earlier_observations_identical=bool(c == 0 or (np.array_equal(za["obs_images"][:c], zb["obs_images"][:c])
                                                                      and np.array_equal(za["obs_state"][:c], zb["obs_state"][:c]))))  # fmt: skip
        else:
            out["observation_recorded"] = False
        return out


def compare(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Executed actions of two runs, episode by episode (first differing env step where they are not identical)."""
    wa, wb = a.set_index("episode_id"), b.set_index("episode_id")
    ids = sorted(set(wa.index) & set(wb.index))
    found = {i: first_split(wa.loc[i], wb.loc[i]) for i in ids}
    return {"episodes": len(ids), "identical": sum(v is None for v in found.values()),
            "splits": [{"episode_id": i, "first_differing_step": v, **split_evidence(wa.loc[i], wb.loc[i])} for i, v in found.items() if v is not None]}  # fmt: skip


def compare_runs(ep: pd.DataFrame, a: str, b: str) -> dict:
    """Arms a and b, each possibly run twice (<arm>, <arm>_rerun): per episode identical in at least one pairing of runs."""
    arms = set(ep["method"])
    runs = lambda m: [x for x in (m, m + "_rerun") if x in arms]  # noqa: E731
    pairings = {f"{x} vs {y}": compare(ep[ep["method"] == x], ep[ep["method"] == y]) for x in runs(a) for y in runs(b)}
    ids = sorted(set(ep[ep["method"] == a]["episode_id"]) & set(ep[ep["method"] == b]["episode_id"]))
    never = [i for i in ids if all(any(sp["episode_id"] == i for sp in c["splits"]) for c in pairings.values())]
    first = pairings[f"{a} vs {b}"]
    splits = [{"runs": k, **sp} for k, c in pairings.items() for sp in c["splits"]]
    noise = {sp["episode_id"] for sp in splits if render_noise_split(sp)}
    return {"episodes": len(ids), "identical": len(ids) - len(never), "identical_first_runs": first["identical"], "never_identical": never,
            "explained_by_render_noise": sorted(set(never) & noise), "unexplained": sorted(set(never) - noise), "splits": splits}  # fmt: skip


def render_noise_split(sp: dict) -> bool:
    """A split between two recorded runs whose only difference up to the first differing chunk is that chunk's input images."""
    return bool(sp.get("observation_recorded") and sp["image_values_differing"] > 0 and sp["state_max_abs_diff"] == 0.0
                and sp["earlier_observations_identical"] and sp["earlier_chunks_identical"])  # fmt: skip


def equalities(stem: str, ep: pd.DataFrame) -> dict:
    by = lambda m, frame=ep: frame[frame["method"] == m]  # noqa: E731
    checks: dict = {}
    if stem == "exp010_verify_fixed":
        for a, b in EQUAL:
            checks[f"{a} == {b}"] = {**compare_runs(ep, a, b), "must_be": "identical"}
        for a, b in DIFFERENT:  # sanity: the methods do something
            checks[f"{a} != {b}"] = {**compare(by(a), by(b)), "must_be": "different"}
        for arm in sorted(set(ep["method"])):  # the same configuration twice: how often identical runs split (informative)
            if arm + "_rerun" in set(ep["method"]):
                checks[f"{arm} ~ {arm}_rerun"] = {**compare(by(arm), by(arm + "_rerun")), "must_be": "reported"}
    elif stem == "exp010_verify_c_fixed":
        for a, b in EQUAL_C:
            checks[f"{a} == {b}"] = {**compare_runs(ep, a, b), "must_be": "identical"}
        for a, b in DIFFERENT_C:
            checks[f"{a} != {b}"] = {**compare(by(a), by(b)), "must_be": "different"}
        for arm in sorted(set(ep["method"])):
            if arm + "_rerun" in set(ep["method"]):
                checks[f"{arm} ~ {arm}_rerun"] = {**compare(by(arm), by(arm + "_rerun")), "must_be": "reported"}
    elif stem == "exp010_verify_exp007":
        old, _, _ = load_sweep(cfg("exp007_verify_exp003"))
        for arm in ("naive_s25_d10", "rtcid_s25_d10"):
            checks[f"{arm} == EXP007 {arm}"] = {**compare(by(arm), by(arm, old)), "must_be": "identical"}
    elif stem == "exp010_verify_measured":
        e9, _, _ = load_sweep(cfg("exp009_official_guidance"))
        checks["sync_s10 == EXP009 vanilla_s10"] = {**compare(by("sync_s10"), by("vanilla_s10", e9)), "must_be": "identical"}
    return judge(checks)


def judge(checks: dict) -> dict:
    """Set `passed` on every comparison according to its `must_be` (identical | different | reported)."""
    for c in checks.values():
        if c["must_be"] == "identical":  # whole episodes, or a verified render-noise split in the recorded pairing
            c["passed"] = c["episodes"] > 0 and not c.get("unexplained", [None] * (c["episodes"] - c["identical"]))
        else:
            c["passed"] = c["episodes"] > 0 and (c["must_be"] == "reported" or c["identical"] < c["episodes"])
        if c["must_be"] != "different":  # no split between two recorded runs may have identical inputs at the first differing chunk
            c["passed"] &= all(render_noise_split(sp) for sp in c["splits"] if sp.get("observation_recorded"))
    return checks


def gate(stem: str, arms: str | None = None) -> tuple[dict, pd.DataFrame, pd.DataFrame, dict]:
    """Gate of one config; a comma-separated list of arm names restricts it to the arms that have been run so far.

    Arms listed under `sweep.not_run` of the config (dropped from the plan, never started) are not expected and are reported.
    """
    config = cfg(stem)
    dropped = list(config["sweep"].get("not_run") or [])
    if not arms and dropped:
        if any(len(method_runs(config, a)) for a in dropped):
            raise SystemExit(f"[gate] {stem}: an arm listed under sweep.not_run has runs; remove it from that list")
        arms = ",".join(a["name"] for a in sweep_arms(config) if a["name"] not in dropped)
    config = select_arms(config, arms)
    ep, tk, sources = load_sweep(config)
    wanted = config["eval"]["task_ids"]
    tasks = [t for t in list_suite_tasks(config["eval"]["suites"]) if wanted is None or t["task_id"] in wanted]
    integrity = check_integrity(config, ep, sources, tasks)
    inv = invariants(ep, config) if len(ep) else {}
    eq = equalities(stem, ep) if len(ep) else {}
    passed = bool(integrity["passed"] and inv and all(v["passed"] for v in inv.values()) and all(c["passed"] for c in eq.values()))
    report = {"config": stem, "arms": [a["name"] for a in sweep_arms(config)], "not_run": dropped, "passed": passed, "integrity": integrity, "invariants": inv, "equalities": eq,
              "success": {m: f"{int(g['success'].sum())}/{len(g)}" for m, g in ep.groupby("method", sort=False)} if len(ep) else {}}  # fmt: skip
    return report, ep, tk, config


def print_gate(report: dict) -> None:
    integ = report["integrity"]
    print(f"[gate] {report['config']}: passed {report['passed']} | integrity {integ['passed']} (pairing {integ['pairing_passed']}; "
          f"commits {[c[:7] for c in integ['commits_used']]}; dirty runs {len(integ['dirty_runs_used'])})")
    for arm, v in report["invariants"].items():
        flag = "ok  " if v["passed"] else "FAIL"
        print(f"  {flag} {arm:26s} ep {v['episodes']:3d} SR {v['successes']}/{v['episodes']} chunks {v['chunks']:5d} late {v['late_chunks']:5d} "
              f"miss {v['deadline_misses']:4d} underflow {v['underflow_steps']:4d} d>rest {v['delay_over_rest']:3d} "
              f"guided actions {v['guided_region_executed']}/{v['guided_region_generated']} masked chunks {v.get('fully_masked_chunks', 0)} "
              f"omitted windows {v.get('omitted_windows', 0)}" + (f"  {v['failures'][:3]}" if v["failures"] else ""))
    for name, c in report["equalities"].items():
        note = ""
        if c["must_be"] != "different" and c["splits"]:
            recorded = [sp for sp in c["splits"] if sp.get("observation_recorded")]
            note = (f"| splits {len(c['splits'])}, recorded {len(recorded)}: image values differing {[sp['image_values_differing'] for sp in recorded]}"
                    + (f" | render-noise only: {c['explained_by_render_noise']}, unexplained: {c['unexplained']}" if "unexplained" in c else ""))
        print(f"  {'ok  ' if c['passed'] else 'FAIL'} {name}: identical {c['identical']}/{c['episodes']} {note}")
    same = [c for name, c in report["equalities"].items() if c["must_be"] == "reported"]
    if same:
        print(f"  identical configurations run twice: {sum(c['identical'] for c in same)}/{sum(c['episodes'] for c in same)} episodes identical")


# ---------------------------------------------------------------------------------------------- conditions
EXECS, GUIDES, HORIZONS = ("sync", "ds", "naive", "rtc"), ("", "qgf", "agf_m4"), (10, 25)
# Phase C (RTC only): the value term with a hard mask on the frozen indices; "hm" keeps the window 0-9 (4-task diagnostic),
# "da" moves it to [d_est, d_est + 10). As a condition key the variant is part of the guidance: qgf_da, agf_m4_hm, ...
VARIANTS = {"hm": "mask only", "da": "delay-aligned"}
VARIANT_GUIDES = tuple(f"{g}_{v}" for v in VARIANTS for g in GUIDES[1:])
BASE_GUIDE = {**{g: g for g in GUIDES}, **{f"{g}_{v}": g for v in VARIANTS for g in GUIDES[1:]}}
EXEC_LABEL = {"sync": "Ideal sync", "ds": "AB delayed sync", "naive": "Naive async", "rtc": "RTC-Identity"}
EXEC_SHORT = {"sync": "Sync", "ds": "AB-DS", "naive": "Naive", "rtc": "RTC"}
GUIDE_LABEL = {"": "Vanilla", "qgf": "QGF", "agf_m4": "AGF M=4"}
GUIDE_LABEL.update({f"{g}_{v}": f"{GUIDE_LABEL[g]} ({name})" for v, name in VARIANTS.items() for g in GUIDES[1:]})
EXEC_COLOR = {"sync": METHOD_COLORS[0], "ds": METHOD_COLORS[2], "naive": "#f2a600", "rtc": "#ee7fac"}  # as EXP006 / EXP007
GUIDE_COLOR = {"": METHOD_COLORS[0], "qgf": METHOD_COLORS[1], "agf_m4": "#f2a600",  # as EXP009; variants: lighter (hm) / darker (da)
               "qgf_hm": "#f9b693", "agf_m4_hm": "#f8d27f", "qgf_da": "#a6431a", "agf_m4_da": "#9a6a00"}  # fmt: skip
GUIDE_STYLE = {"": "-", "qgf": "--", "agf_m4": ":", **{g: "-." for g in VARIANT_GUIDES}}
GUIDE_MARKER = {"": "o", "qgf": "s", "agf_m4": "D", "qgf_hm": "<", "agf_m4_hm": ">", "qgf_da": "P", "agf_m4_da": "X"}


def cond(e: str, g: str, s: int) -> str:
    return f"{e}{'_' + g if g else ''}_s{s}"


ALL = [(e, g, s) for e in EXECS for g in GUIDES for s in HORIZONS if not (e == "sync" and g and s == 25)]
ALL += [("rtc", g, s) for g in VARIANT_GUIDES for s in HORIZONS]
INFO = {cond(e, g, s): {"exec": e, "guide": g, "horizon": s} for e, g, s in ALL}
LABEL = {m: f"{EXEC_SHORT[i['exec']]}{' + ' + GUIDE_LABEL[i['guide']] if i['guide'] else ''}-S{i['horizon']}" for m, i in INFO.items()}
PROTO = {m: {"sync": "sync", "ds": "ab", "naive": "naive", "rtc": "rtc"}[i["exec"]] for m, i in INFO.items()}  # names of B.master
SOURCES = {"main": ["exp009_official_guidance", "exp010_phase_a", "exp010_phase_b", "exp010_phase_c"],
           "verify": ["exp010_verify_measured", "exp010_verify_c_measured"]}  # fmt: skip
ERROR_BINS = [(-99, -2, "<= -2"), (-1, -1, "-1"), (0, 0, "0"), (1, 1, "+1"), (2, 2, "+2"), (3, 4, "+3..4"), (5, 99, ">= +5")]  # d_actual - d_est
F = metrics._fmt


def load_conditions(stems: list[str]) -> dict:
    """Episodes / tasks of every condition that has runs, EXP009's arms under their EXP010 names, and the joint gate."""
    eps, tks, sources, last = [], [], {"used": [], "duplicates": [], "runs": {}}, None
    for stem in stems:
        config = cfg(stem)
        ep, tk, src = load_sweep(config)
        if not len(ep):
            continue
        if stem.startswith("exp009"):
            ep, tk = (x[x["method"].isin(EXP009_ARMS)].assign(method=lambda d: d["method"].map(EXP009_ARMS)) for x in (ep, tk))
            for u in src["used"]:
                u["method"] = EXP009_ARMS.get(u["method"], u["method"])
        eps.append(ep)
        tks.append(tk)
        last = config
        for k in ("used", "duplicates"):
            sources[k] += src[k]
        sources["runs"].update(src["runs"])
    ep, tk = pd.concat(eps, ignore_index=True), pd.concat(tks, ignore_index=True)
    methods = [m for m in INFO if m in set(ep["method"])]
    ep, tk = ep[ep["method"].isin(methods)].copy(), tk[tk["method"].isin(methods)].copy()
    wanted = last["eval"]["task_ids"]
    tasks = [t for t in list_suite_tasks(SUITES) if wanted is None or t["task_id"] in wanted]
    if wanted is not None:  # verify source: EXP009 is not loaded, and only the verify tasks / episodes exist
        ep = ep[ep["task_id"].isin(wanted)]
    gate_cfg = {**last, "sweep": {**last["sweep"], "arms": [{"name": m, "method": m} for m in methods]}}
    integrity = check_integrity(gate_cfg, ep, sources, tasks)
    for key in ("exec", "guide", "horizon"):
        ep[key] = ep["method"].map(lambda m, key=key: INFO[m][key])
    ep["limit"] = ep["suite"].map(LIMIT)
    ep["holds"] = pd.to_numeric(ep.get("hold_steps"), errors="coerce").fillna(0.0)
    ep["actions"] = ep["n_steps"] - ep["holds"]
    ep["success"] = ep["success"].astype(bool)
    ep["success_tc"] = ep["success"] & (ep["n_steps"] <= ep["limit"])  # time-constrained: the same rollout cut at L env steps
    return {"ep": ep, "tk": tk, "methods": methods, "integrity": integrity, "sources": sources}


def chunk_table(ep: pd.DataFrame) -> pd.DataFrame:
    """One row per generated chunk: timing, delay, what was executed of it, and the guidance / correction statistics."""
    rows = []
    scalar = ("guided_steps", "guidance_velocity_ratio", "critic_ms", "clip_active_steps", "rtc_steps", "rtc_corr_norm", "rtc_corr_norm_region",
              "rtc_velocity_ratio", "rtc_velocity_ratio_region", "value_corr_norm", "value_velocity_ratio_region", "rtc_value_cosine",
              "rtc_value_cosine_min", "disp_cosine", "value_window_start", "frozen_indices", "value_skipped_steps", "value_corr_norm_premask",
              "value_corr_norm_applied", "q_tweedie_first", "q_tweedie_last")  # fmt: skip
    for r in ep[ep["trajectory_path"].notna() & (ep["trajectory_path"] != "")].itertuples():
        with np.load(Path(r.run_dir) / r.trajectory_path, allow_pickle=True) as z:
            src, idx = z["executed_source_chunk"], z["executed_chunk_index"]
            nc = len(z["chunk_request_step"])
            get = lambda k: z[k] if k in z.files else np.full(nc, np.nan)  # noqa: E731,B023
            cols = {k: get(f"chunk_{k}") for k in ("request_step", "latency_ms", "d_actual", "d_est", "start_index", "prefix_len", *scalar)}
            vd, nd, rd, sh = (z[k] if k in z.files else None for k in ("chunk_value_disp_by_index", "chunk_net_disp_by_index",
                                                                       "chunk_rtc_disp_by_index", "chunk_shadow_delta_by_index"))  # fmt: skip
        last = int(src.max()) if len(src) else -1
        for c in range(nc):
            done = idx[src == c]
            w = int(cols["value_window_start"][c]) if np.isfinite(cols["value_window_start"][c]) else 0  # the value window is [w, w + REGION)
            window = np.arange(w, w + REGION)
            row = {"method": r.method, "suite": r.suite, "task_id": r.task_id, "episode_id": r.episode_id, "chunk": c, "first": c == 0,
                   "started": bool(len(done)), "after_last_executed": c > last, "executed": int(len(done)),
                   "executed_region": int(np.isin(window, done).sum()), **{k: float(v[c]) for k, v in cols.items()}}  # fmt: skip
            if vd is not None and np.isfinite(vd[c]).all():
                guided = window[: vd.shape[1]][vd[c] > 0]  # chunk indices whose value term is not zero (a hard mask can remove all of them)
                hit = np.isin(guided, done)
                row.update(guided_generated=int(len(guided)), guided_executed=int(hit.sum()), value_disp=float(vd[c].sum()),
                           value_disp_executed=float(vd[c][guided[hit] - w].sum()), net_disp=float(nd[c].sum()),
                           rtc_disp_region=float(rd[c][w : w + vd.shape[1]].sum()), rtc_disp_executed=float(rd[c][done].sum()) if len(done) else 0.0)  # fmt: skip
            if sh is not None and np.isfinite(sh[c]).all():
                rest = np.setdiff1d(np.arange(H), np.concatenate([window, done]))
                row.update(shadow_region=float(sh[c][window[window < H]].mean()), shadow_executed=float(sh[c][done].mean()) if len(done) else np.nan,
                           shadow_rest=float(sh[c][rest].mean()) if len(rest) else np.nan)  # fmt: skip
            rows.append(row)
    out = pd.DataFrame(rows)
    out["guidance_step_ms"] = out["critic_ms"] / out["guided_steps"].where(out["guided_steps"] > 0)
    for key in ("exec", "guide", "horizon"):
        out[key] = out["method"].map(lambda m, key=key: INFO[m][key])
    return out


# ---------------------------------------------------------------------------------------------- tables
def comparisons(methods: list[str]) -> dict[str, list[tuple[str, str]]]:
    """Required comparisons by family (only pairs whose two conditions exist)."""
    fam: dict[str, list[tuple[str, str]]] = {"execution": [], "guidance": [], "guidance_ideal_sync": [], "combined": [], "hard_mask": [], "horizon": []}
    for s in HORIZONS:
        fam["execution"] += [(cond("sync", "", s), cond("ds", "", s)), (cond("ds", "", s), cond("naive", "", s)), (cond("naive", "", s), cond("rtc", "", s))]
        for e in EXECS:
            key = "guidance_ideal_sync" if e == "sync" else "guidance"
            fam[key] += [(cond(e, "", s), cond(e, "qgf", s)), (cond(e, "", s), cond(e, "agf_m4", s)), (cond(e, "qgf", s), cond(e, "agf_m4", s))]
        fam["combined"] += [(cond("naive", g, s), cond("rtc", g, s)) for g in ("qgf", "agf_m4")]
        for v in VARIANTS:  # Phase C: RTC -> variant, simple sum -> variant, and QGF vs AGF under the variant
            for g in ("qgf", "agf_m4"):
                fam["hard_mask"] += [(cond("rtc", "", s), cond("rtc", f"{g}_{v}", s)), (cond("rtc", g, s), cond("rtc", f"{g}_{v}", s))]
            fam["hard_mask"].append((cond("rtc", f"qgf_{v}", s), cond("rtc", f"agf_m4_{v}", s)))
    fam["horizon"] = [(cond(e, g, 10), cond(e, g, 25)) for e in EXECS for g in GUIDES] + [(cond("rtc", g, 10), cond("rtc", g, 25)) for g in VARIANT_GUIDES]
    return {k: [(a, b) for a, b in v if a in methods and b in methods] for k, v in fam.items()}


def paired(ep: pd.DataFrame, families: dict, outcome: str) -> pd.DataFrame:
    """Episode-level paired outcomes (same task, init state, seeds); Holm within each family; `outcome` = success | success_tc."""
    data = ep.assign(success=ep[outcome])
    frames = []
    for family, pairs in families.items():
        if pairs:
            t = paired_table(data, pairs).drop(columns=["mcnemar_p_holm"])
            frames.append(t.assign(family=family, outcome=outcome, mcnemar_p_holm=holm(t["mcnemar_p"].tolist())))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def paired_suites(ep: pd.DataFrame, families: dict) -> pd.DataFrame:
    frames = []
    for family in ("execution", "guidance", "combined", "hard_mask"):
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


def paired_completion(ep: pd.DataFrame, pairs: list[tuple[str, str]]) -> pd.DataFrame:
    """Episodes that succeed under both conditions: completion time (env steps / 20 Hz) and executed actions."""
    from scipy.stats import wilcoxon

    wide_n = ep.pivot_table(index="episode_id", columns="method", values="n_steps", aggfunc="first")
    wide_a = ep.pivot_table(index="episode_id", columns="method", values="actions", aggfunc="first")
    wide_s = ep.pivot_table(index="episode_id", columns="method", values="success", aggfunc="first")
    rows = []
    for a, b in pairs:
        both = wide_s[a].astype(bool) & wide_s[b].astype(bool)
        dt = (wide_n.loc[both, b] - wide_n.loc[both, a]) / CONTROL_HZ
        da = wide_a.loc[both, b] - wide_a.loc[both, a]
        p = float(wilcoxon(dt[dt != 0]).pvalue) if (dt != 0).sum() >= 10 else np.nan
        rows.append({"from": a, "to": b, "both_succeed": int(both.sum()), "completion_s_from": float(wide_n.loc[both, a].mean() / CONTROL_HZ),
                     "completion_s_to": float(wide_n.loc[both, b].mean() / CONTROL_HZ), "completion_s_diff_mean": float(dt.mean()),
                     "completion_s_diff_median": float(dt.median()), "action_steps_diff_mean": float(da.mean()),
                     "faster": int((dt < 0).sum()), "slower": int((dt > 0).sum()), "wilcoxon_p": p})  # fmt: skip
    return pd.DataFrame(rows)


def interaction(ep: pd.DataFrame, methods: list[str], outcome: str = "success", reps: int = 10_000) -> pd.DataFrame:
    """RTC x value guidance, in success-rate points over the 40 tasks: is the combination the sum of its parts?

    rtc_effect = RTC - naive, value_effect = naive + g - naive, combined = RTC + g - naive,
    interaction = combined - rtc_effect - value_effect = (RTC + g - RTC) - (naive + g - naive); CI: bootstrap over tasks.
    """
    task = ep.assign(y=ep[outcome].astype(float)).pivot_table(index=["suite", "task_id"], columns="method", values="y", aggfunc="mean")
    rng, rows = np.random.default_rng(0), []
    for s in HORIZONS:
        for g in ("qgf", "agf_m4"):
            need = [cond("naive", "", s), cond("rtc", "", s), cond("naive", g, s), cond("rtc", g, s)]
            if not all(m in methods for m in need):
                continue
            n, r, ng, rg = (task[m].to_numpy(float) for m in need)
            terms = {"rtc_effect": r - n, "value_effect": ng - n, "combined_effect": rg - n, "interaction": (rg - r) - (ng - n),
                     "value_effect_under_rtc": rg - r}  # fmt: skip
            pick = rng.integers(0, len(n), size=(reps, len(n)))
            row = {"horizon": s, "guide": g, "tasks": len(n)}
            for name, v in terms.items():
                boot = v[pick].mean(axis=1)
                row.update({f"{name}_pts": 100 * float(v.mean()), f"{name}_ci_low": 100 * float(np.percentile(boot, 2.5)),
                            f"{name}_ci_high": 100 * float(np.percentile(boot, 97.5))})  # fmt: skip
            rows.append(row)
    return pd.DataFrame(rows)


def realtime_table(ep: pd.DataFrame, chunks: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    rows = []
    for m in methods:
        e, c, i = ep[ep["method"] == m], chunks[chunks["method"] == m], INFO[m]
        later = c[~c["first"]]
        num = lambda col: pd.to_numeric(e[col], errors="coerce") if col in e else pd.Series(dtype=float)  # noqa: E731,B023
        asynchronous, rtc = i["exec"] in ("naive", "rtc"), i["exec"] == "rtc"
        second = later[later["chunk"] == 1]
        rest = later[later["chunk"] > 1]
        miss = lambda x: float((x["d_actual"] > x["d_est"]).mean()) if (rtc and len(x)) else np.nan  # noqa: E731,B023
        rows.append({
            "method": m, "label": LABEL[m], **i, "sr": float(e["success"].mean()), "sr_time_constrained": float(e["success_tc"].mean()),
            "delay_steps_mean": float(later["d_actual"].mean()) if i["exec"] != "sync" else np.nan,
            "delay_steps_p95": float(np.percentile(later["d_actual"], 95)) if (i["exec"] != "sync" and len(later)) else np.nan,
            "replan_interval_steps": float(num("replan_interval_mean").mean()), "action_age_steps": float(num("action_age_mean").mean()),
            "late_chunk_rate": float((later["d_actual"] > i["horizon"]).mean()) if asynchronous else np.nan,
            "delay_over_rest_rate": float((later["d_actual"] > later["prefix_len"]).mean()) if rtc else np.nan,
            "deadline_miss_rate": miss(later), "deadline_miss_rate_first_guided": miss(second), "deadline_miss_rate_later": miss(rest),
            "estimate_capped_rate": float((later["d_est"] == later["prefix_len"]).mean()) if rtc else np.nan,
            "prefix_len_mean": float(later["prefix_len"].mean()) if rtc else np.nan,
            "underflow_steps_per_episode": float(num("underflow_steps").mean()) if asynchronous else np.nan,
            "underflow_episode_share": float((num("underflow_steps") > 0).mean()) if asynchronous else np.nan,
            "first_hold_steps_per_episode": float(num("first_chunk_hold_steps").mean()) if i["exec"] != "sync" else 0.0,
            "hold_steps_per_episode": float(e["holds"].mean()), "hold_time_ratio": float(e["holds"].sum() / e["n_steps"].sum()),
            "boundary_jump": float(num("boundary_jump_mean").mean()), "boundary_jump_arm": float(num("boundary_jump_arm_mean").mean()),
            "within_chunk_jump": float(num("within_chunk_jump_mean").mean()),
            "frozen_prefix_error": float(num("frozen_prefix_error_mean").mean()) if asynchronous else np.nan,
            "overlap_error": float(num("overlap_error_mean").mean()) if asynchronous else np.nan,
        })  # fmt: skip
    return pd.DataFrame(rows)


def _q(x: pd.Series) -> dict:
    x = pd.to_numeric(x, errors="coerce").dropna()
    return {"n": int(len(x)), "mean": float(x.mean()) if len(x) else np.nan, "median": float(x.median()) if len(x) else np.nan,
            "p95": float(np.percentile(x, 95)) if len(x) else np.nan}  # fmt: skip


def latency_rollout(chunks: pd.DataFrame, tk: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    rows = []
    for m in methods:
        c = chunks[chunks["method"] == m]
        lat, step = _q(c["latency_ms"]), _q(c["guidance_step_ms"])
        rows.append({"method": m, "label": LABEL[m], **INFO[m], "chunks": lat["n"], "chunk_mean_ms": lat["mean"], "chunk_median_ms": lat["median"],
                     "chunk_p95_ms": lat["p95"], "delay_steps_at_20hz": int(np.ceil(lat["mean"] * CONTROL_HZ / 1e3 - 1e-9)),
                     "guidance_step_mean_ms": step["mean"], "guidance_step_median_ms": step["median"], "guidance_step_p95_ms": step["p95"],
                     "guidance_per_chunk_mean_ms": float(c["critic_ms"].mean()) if step["n"] else np.nan,
                     "gpu_peak_mem_gb": float(tk[tk["method"] == m]["gpu_peak_mem_allocated_gb"].max())})  # fmt: skip
    out = pd.DataFrame(rows)
    base = out.set_index("method")["chunk_mean_ms"]
    out["overhead_vs_vanilla_ms"] = [r["chunk_mean_ms"] - base.get(cond(r["exec"], "", r["horizon"]), np.nan) for _, r in out.iterrows()]
    return out


def latency_benchmark() -> tuple[pd.DataFrame | None, list[dict] | None]:
    """Completed microbenchmarks of EXP010, oldest first (Phase B's variants, then Phase C's): one GPU, the same inputs and noise
    for every sampling variant of a run. Latencies of different runs are not compared with each other."""
    base = Path(cfg("exp010_phase_b")["output"]["root"]) / "EXP010/libero/latency_benchmark/seed_42"
    runs = sorted(q for q in base.glob("run_*") if (q / "summary.json").exists()) if base.exists() else []
    if not runs:
        return None, None
    reference = {"base_no_grad": "base_inference_mode", "hook_no_guidance": "base_no_grad", "rtc_identity": "hook_no_guidance",
                 "official_qgf": "hook_no_guidance", "official_agf": "hook_no_guidance", "rtc_official_qgf": "rtc_identity",
                 "rtc_official_agf": "rtc_identity", "rtc_official_qgf_da": "rtc_identity", "rtc_official_agf_da": "rtc_identity"}  # adds one component to
    rows, metas = [], []
    for run in runs:
        summary = json.loads((run / "summary.json").read_text())
        v = summary["variants"]
        metas.append({"run": run.name, "run_dir": str(run), **summary["settings"]})
        for name, x in v.items():
            lat, step = x["chunk_latency_ms"], x.get("guidance_step_ms") or {}
            to = reference.get(name) if reference.get(name) in v else ("base_inference_mode" if name == "rtc_identity" else None)
            rows.append({"run": run.name, "variant": name, "n": lat["n"], "chunk_mean_ms": lat["mean"], "chunk_median_ms": lat["median"],
                         "chunk_p95_ms": lat["p95"], "delay_steps_at_20hz": x["implied_delay_steps_mean"], "delay_steps_p95": x["implied_delay_steps_p95"],
                         "overhead_vs_inference_mode_ms": x["overhead_vs_base_ms"], "added_to": to,
                         "added_ms": lat["mean"] - v[to]["chunk_latency_ms"]["mean"] if to else np.nan,
                         "guidance_step_mean_ms": step.get("mean"), "guidance_step_p95_ms": step.get("p95"),
                         "guidance_per_chunk_mean_ms": (x.get("guidance_ms_per_chunk") or {}).get("mean"),
                         "peak_mem_allocated_gb": x["peak_mem_allocated_gb"], "allocated_before_gb": x.get("allocated_before_gb")})  # fmt: skip
    return pd.DataFrame(rows), metas


def guidance_table(chunks: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Value guidance and RTC correction per condition, for the episode's first chunk and for the later chunks."""
    rows = []
    for m in methods:
        i = INFO[m]
        if not i["guide"] and i["exec"] != "rtc":
            continue
        for part, c in (("first chunk", chunks[(chunks["method"] == m) & chunks["first"]]), ("later chunks", chunks[(chunks["method"] == m) & ~chunks["first"]])):
            if not len(c):
                continue
            ratio, cos = _q(c["guidance_velocity_ratio"]), pd.to_numeric(c["rtc_value_cosine"], errors="coerce").dropna()
            rows.append({"method": m, "label": LABEL[m], **i, "part": part, "chunks": len(c),
                         "value_velocity_ratio_mean": ratio["mean"], "value_velocity_ratio_median": ratio["median"], "value_velocity_ratio_p95": ratio["p95"],
                         "value_corr_norm_mean": float(c["value_corr_norm"].mean()), "clip_active_steps": float(c["clip_active_steps"].sum()),
                         "rtc_corr_norm_mean": float(c["rtc_corr_norm"].mean()), "rtc_corr_norm_region_mean": float(c["rtc_corr_norm_region"].mean()),
                         "rtc_velocity_ratio_mean": float(c["rtc_velocity_ratio"].mean()),
                         "rtc_velocity_ratio_region_mean": float(c["rtc_velocity_ratio_region"].mean()),
                         "rtc_value_cosine_mean": float(cos.mean()) if len(cos) else np.nan, "rtc_value_cosine_median": float(cos.median()) if len(cos) else np.nan,
                         "rtc_value_cosine_negative_share": float((cos < 0).mean()) if len(cos) else np.nan,
                         "disp_cosine_mean": float(c["disp_cosine"].mean()),
                         "value_disp_sum": float(c["value_disp"].sum()) if "value_disp" in c else np.nan,
                         "net_over_value_disp": float(c["net_disp"].sum() / c["value_disp"].sum()) if ("value_disp" in c and c["value_disp"].sum() > 0) else np.nan,
                         "rtc_over_value_disp_region": float(c["rtc_disp_region"].sum() / c["value_disp"].sum()) if ("value_disp" in c and c["value_disp"].sum() > 0) else np.nan})  # fmt: skip
    return pd.DataFrame(rows)


def alignment_table(chunks: pd.DataFrame, ep: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """Guidance utilization: how many of the directly value-guided actions the robot executed; first chunk, later chunks, all.

    A guided action is a chunk index whose value term is not zero: indices 0-9, or [d_est, d_est + 10) with the delay-aligned
    window, minus what a hard mask removed. GUR = guided actions executed / generated. The last chunk of an episode is often
    generated and never started (the episode ends first); `_started` restricts the rate to chunks the robot began to execute.
    The displacement share weights each guided index with the norm of its mean value correction over the flow steps.
    """
    rows = []
    for m in methods:
        if not INFO[m]["guide"]:
            continue
        c = chunks[(chunks["method"] == m) & chunks["value_disp"].notna()] if "value_disp" in chunks else chunks.iloc[:0]
        for part, x in (("first chunk", c[c["first"]]), ("later chunks", c[~c["first"]]), ("all chunks", c)):
            if not len(x):
                continue
            g, started = x[x["guided_generated"] > 0], x[x["started"] & (x["guided_generated"] > 0)]
            gen, exe, disp = x["guided_generated"].sum(), x["guided_executed"].sum(), x["value_disp"].sum()
            rows.append({"method": m, "label": LABEL[m], **INFO[m], "part": part, "chunks": len(x),
                         "chunks_without_guidance_share": float((x["guided_generated"] == 0).mean()),
                         "window_start_mean": float(g["value_window_start"].fillna(0).mean()) if len(g) else np.nan,
                         "start_index_mean": float(x["start_index"].mean()), "start_index_min": float(x["start_index"].min()),
                         "guided_actions_generated": int(gen), "guided_actions_executed": int(exe),
                         "guided_actions_executed_share": float(exe / gen) if gen else np.nan,
                         "guided_actions_executed_share_started": float(started["guided_executed"].sum() / started["guided_generated"].sum()) if len(started) else np.nan,
                         "chunks_never_started_share": float((~g["started"]).mean()) if len(g) else np.nan,
                         "chunks_fully_skipped_share": float((g["guided_executed"] == 0).mean()) if len(g) else np.nan,
                         "chunks_fully_executed_share": float((g["guided_executed"] == g["guided_generated"]).mean()) if len(g) else np.nan,
                         "value_disp_executed_share": float(x["value_disp_executed"].sum() / disp) if disp > 0 else np.nan,
                         "value_disp_skipped_share": float(1 - x["value_disp_executed"].sum() / disp) if disp > 0 else np.nan,
                         "executed_actions_directly_guided_share": float(exe / max(x["executed"].sum(), 1))})  # fmt: skip
    return pd.DataFrame(rows)


def delay_estimate_tables(chunks: pd.DataFrame, methods: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """RTC + value guidance, later chunks: d_actual - d_est (RTC's estimate at request time) and the utilization by that error."""
    summary, by_bin = [], []
    for m in methods:
        if INFO[m]["exec"] != "rtc" or not INFO[m]["guide"]:
            continue
        c = chunks[(chunks["method"] == m) & ~chunks["first"] & chunks["d_est"].notna()].copy()
        if not len(c) or "guided_generated" not in c:
            continue
        c["err"] = c["d_actual"] - c["d_est"]
        g = c[c["started"] & (c["guided_generated"] > 0)]
        gur = g["guided_executed"] / g["guided_generated"]
        summary.append({"method": m, "label": LABEL[m], **INFO[m], "chunks": len(c), "d_actual_mean": float(c["d_actual"].mean()), "d_est_mean": float(c["d_est"].mean()),
                        "error_mean": float(c["err"].mean()), "error_median": float(c["err"].median()), "error_p95": float(np.percentile(c["err"], 95)),
                        "late_share": float((c["err"] > 0).mean()), "exact_share": float((c["err"] == 0).mean()), "early_share": float((c["err"] < 0).mean()),
                        "estimate_capped_share": float((c["d_est"] == c["prefix_len"]).mean()),
                        "corr_error_gur_started": float(np.corrcoef(g["err"], gur)[0, 1]) if len(g) > 2 and gur.std() > 0 and g["err"].std() > 0 else np.nan})  # fmt: skip
        for lo, hi, name in ERROR_BINS:
            x = c[(c["err"] >= lo) & (c["err"] <= hi)]
            s = x[x["started"]]
            by_bin.append({"method": m, "label": LABEL[m], **INFO[m], "error_bin": name, "chunks": len(x), "chunks_share": len(x) / len(c),
                           "guided_actions_executed_share": float(x["guided_executed"].sum() / x["guided_generated"].sum()) if x["guided_generated"].sum() else np.nan,
                           "guided_actions_executed_share_started": float(s["guided_executed"].sum() / s["guided_generated"].sum()) if s["guided_generated"].sum() else np.nan,
                           "value_disp_executed_share": float(x["value_disp_executed"].sum() / x["value_disp"].sum()) if x["value_disp"].sum() > 0 else np.nan})  # fmt: skip
    return pd.DataFrame(summary), pd.DataFrame(by_bin)


def q_table(ep: pd.DataFrame, chunks: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """QGF conditions: Q of the critic's window (Tweedie clean estimate) at the first and the last guided flow step.

    The window is what the critic was given: indices 0-9, or [d_est, d_est + 10) with the delay-aligned window, so the two are
    not Q of the same actions. No chunk is generated without guidance in these rollouts: the change over the flow steps is not
    the effect of the guidance. Conditions without a critic call (Vanilla, AGF) record no Q.
    """
    rows = []
    if "q_tweedie_last" not in chunks:
        return pd.DataFrame(rows)
    ok = ep.set_index(["method", "episode_id"])["success"]
    for m in methods:
        c = chunks[(chunks["method"] == m) & chunks["q_tweedie_last"].notna()]
        if not len(c):
            continue
        for part, x in (("first chunk", c[c["first"]]), ("later chunks", c[~c["first"]])):
            if not len(x):
                continue
            per_ep = x.groupby("episode_id")["q_tweedie_last"].mean()
            good = np.array([bool(ok[(m, e)]) for e in per_ep.index])
            rows.append({"method": m, "label": LABEL[m], **INFO[m], "part": part, "chunks": len(x), "q_first_step_mean": float(x["q_tweedie_first"].mean()),
                         "q_last_step_mean": float(x["q_tweedie_last"].mean()), "q_change_over_flow_mean": float((x["q_tweedie_last"] - x["q_tweedie_first"]).mean()),
                         "q_last_step_success_episodes": float(per_ep[good].mean()) if good.any() else np.nan,
                         "q_last_step_failure_episodes": float(per_ep[~good].mean()) if (~good).any() else np.nan})  # fmt: skip
    return pd.DataFrame(rows)


def variant_table(ep: pd.DataFrame, chunks: pd.DataFrame, rt: pd.DataFrame, align: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    """RTC / simple sum / mask only / delay-aligned hard mask, per horizon and guidance: success, real-time state, utilization."""
    rows = []
    ri = rt.set_index("method")
    later = align[align["part"] == "later chunks"].set_index("method") if len(align) else pd.DataFrame()
    wide = ep.pivot_table(index="episode_id", columns="method", values="success", aggfunc="first")
    for s in HORIZONS:
        for g in GUIDES[1:]:
            for variant, key in (("RTC", ""), ("simple sum", g), *((name, f"{g}_{v}") for v, name in VARIANTS.items())):
                m = cond("rtc", key, s)
                if m not in methods:
                    continue
                e, c = ep[ep["method"] == m], chunks[(chunks["method"] == m) & ~chunks["first"]]
                base = cond("rtc", "", s)
                shared = wide[[base, m]].dropna() if (base in wide and m != base) else None
                row = {"horizon": s, "guidance": GUIDE_LABEL[g], "variant": variant, "method": m, "episodes": len(e), "successes": int(e["success"].sum()),
                       "sr": float(e["success"].mean()), "sr_change_vs_rtc_same_episodes": float(shared[m].mean() - shared[base].mean()) if shared is not None and len(shared) else np.nan,
                       "latency_ms": float(c["latency_ms"].mean()), "delay_steps": float(ri.loc[m, "delay_steps_mean"]), "deadline_miss_rate": float(ri.loc[m, "deadline_miss_rate"]),
                       "underflow_steps_per_episode": float(ri.loc[m, "underflow_steps_per_episode"]), "boundary_jump": float(ri.loc[m, "boundary_jump"]),
                       "value_norm_premask": float(c["value_corr_norm_premask"].mean()) if key else np.nan,
                       "value_norm_applied": float(c["value_corr_norm_applied"].mean()) if key else np.nan,
                       "value_norm": float(c["value_corr_norm"].mean()) if key else np.nan}  # fmt: skip
                for col in ("chunks_without_guidance_share", "guided_actions_executed_share", "guided_actions_executed_share_started", "value_disp_executed_share",
                            "executed_actions_directly_guided_share"):  # fmt: skip
                    row[f"later_{col}"] = float(later.loc[m, col]) if (key and m in later.index) else np.nan
                rows.append(row)
    return pd.DataFrame(rows)


def first_chunk_table(ep: pd.DataFrame, methods: list[str], runs: dict) -> pd.DataFrame:
    """First chunk of an episode across the conditions of one guidance. No previous chunk exists when it is generated, so the execution mode, the horizon
    and the hard-mask variant must not change it; the conditions ran at different commits, which makes this the check that they stayed comparable.
    Reference = the first condition of the guidance. Episodes whose rendered initial observation differs between two runs are counted separately."""
    rows = []
    commit = ep["run_dir"].map(lambda r: runs[r]["commit"][:7])
    for g in GUIDES:
        group = [m for m in methods if BASE_GUIDE[INFO[m]["guide"]] == g]
        ref = ep[ep["method"] == group[0]].set_index("episode_id") if group else None
        for m in group[1:]:
            e = ep[ep["method"] == m].set_index("episode_id")
            ids = ref.index.intersection(e.index)
            obs = (ref.loc[ids, "init_obs_fingerprint"] == e.loc[ids, "init_obs_fingerprint"]).to_numpy()
            chunk = (ref.loc[ids, "first_chunk_fingerprint"] == e.loc[ids, "first_chunk_fingerprint"]).to_numpy()
            rows.append({"guidance": GUIDE_LABEL[g], "reference": group[0], "reference_label": LABEL[group[0]], "method": m, "label": LABEL[m],
                         "episodes": len(ids), "initial_observation_identical": int(obs.sum()), "first_chunk_identical": int(chunk.sum()),
                         "first_chunk_differs_same_observation": int((obs & ~chunk).sum()),
                         "first_chunk_identical_other_observation": int((~obs & chunk).sum()),
                         "commits_reference": ", ".join(sorted(set(commit[ep["method"] == group[0]]))),
                         "commits": ", ".join(sorted(set(commit[ep["method"] == m])))})  # fmt: skip
    return pd.DataFrame(rows)


def shadow_table(chunks: pd.DataFrame) -> pd.DataFrame | None:
    """Verify-run probe: |chunk with value guidance - the same chunk at weight 0| per index group (normalised action units)."""
    if "shadow_region" not in chunks or not chunks["shadow_region"].notna().any():
        return None
    rows = []
    for (m, first), c in chunks[chunks["shadow_region"].notna()].groupby(["method", "first"], sort=False):
        rows.append({"method": m, "label": LABEL[m], **INFO[m], "part": "first chunk" if first else "later chunks", "chunks": len(c),
                     "delta_guided_indices_mean": float(c["shadow_region"].mean()), "delta_executed_indices_mean": float(c["shadow_executed"].mean()),
                     "delta_other_indices_mean": float(c["shadow_rest"].mean()), "executed_region_share": float(c["executed_region"].sum() / (REGION * len(c)))})  # fmt: skip
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------- figures
def _grouped(ax, table: pd.DataFrame, col: str, s: int, scale: float = 1.0, lo: str | None = None, hi: str | None = None, fmt: str = "{:.0f}",
             execs: tuple[str, ...] = EXECS) -> None:  # fmt: skip
    """Bars of one horizon: groups = execution mode, bars = guidance (Vanilla / QGF / AGF M=4)."""
    idx = table.set_index("method")
    w = 0.26
    for j, g in enumerate(GUIDES):
        xs, ys, los, his = [], [], [], []
        for k, e in enumerate(execs):
            m = cond(e, g, s)
            if m in idx.index and pd.notna(idx.loc[m, col]):
                xs.append(k + (j - 1) * w)
                ys.append(scale * idx.loc[m, col])
                if lo:
                    los.append(scale * idx.loc[m, lo])
                    his.append(scale * idx.loc[m, hi])
        ax.bar(xs, ys, width=w * 0.92, color=GUIDE_COLOR[g], label=GUIDE_LABEL[g], zorder=2)
        if lo and xs:
            errbar(ax, xs, ys, los, his)
        for x, y, top in zip(xs, ys, his if lo else ys, strict=True):
            ax.annotate(fmt.format(y), (x, top), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6.5, color=INK)
    ax.set_xticks(range(len(execs)), [EXEC_SHORT[e] for e in execs])
    ax.set_title(f"Execution horizon s = {s}", fontsize=9)


def figures(prefix: Path, d: dict) -> list[str]:
    plt = style()
    m, rt, lat, methods, ep, chunks = d["master"], d["realtime"], d["latency_rollout"], d["methods"], d["ep"], d["chunks"]
    out = []

    def finish(fig, name, data, legend_from=None, ncol=3, y=-0.08):
        if legend_from is not None:
            fig.legend(*legend_from.get_legend_handles_labels(), loc="lower center", ncol=ncol, fontsize=8, bbox_to_anchor=(0.5, y))
        save(fig, prefix, name, data)
        plt.close(fig)
        out.append(name)

    # fig1 success rate vs execution horizon (action-budget outcome)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=True)
    for ax, s in zip(axes, HORIZONS, strict=True):
        _grouped(ax, m, "success_rate", s, 100, "sr_ci_low", "sr_ci_high", "{:.1f}")
        ax.set_ylim(0, 112)
    axes[0].set_ylabel("Success rate (%)")
    fig.suptitle("Success within the action budget (40 tasks x 10 episodes, 95% Wilson CI); ideal sync contains no inference delay", fontsize=9, y=1.02)
    finish(fig, "fig1_success_vs_horizon", m[["method", "label", "success_rate", "sr_ci_low", "sr_ci_high", "sr_time_constrained"]], axes[0])

    # fig2 SR(T): rows = horizon, columns = guidance, lines = execution mode
    curve = d["curve"]
    fig, axes = plt.subplots(len(HORIZONS), len(GUIDES), figsize=(10.4, 5.6), sharex=True, sharey=True)
    for row, s in zip(axes, HORIZONS, strict=True):
        for ax, g in zip(row, GUIDES, strict=True):
            for e in EXECS:
                c = curve[curve["method"] == cond(e, g, s)]
                if len(c):
                    ax.plot(c["t_s"], 100 * c["success_rate"], color=EXEC_COLOR[e], linewidth=1.6, label=EXEC_LABEL[e])
            ax.set_title(f"{GUIDE_LABEL[g]} · s = {s}", fontsize=8.5)
            ax.set_ylim(0, 100)
    for ax in axes[-1]:
        ax.set_xlabel("Available time T (s, 20 Hz env steps)", fontsize=8)
    for row in axes:
        row[0].set_ylabel("Episodes successful within T (%)", fontsize=8)
    fig.suptitle("Success rate vs available time SR(T) (recorded success times of the action-budget rollouts)", fontsize=9, y=0.99)
    finish(fig, "fig2_success_vs_time_budget", curve, axes[0][0], ncol=4, y=-0.03)

    # fig3 completion time of successes
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2), sharey=True)
    for ax, s in zip(axes, HORIZONS, strict=True):
        _grouped(ax, m, "completion_time_s_mean", s, 1.0, fmt="{:.1f}")
    axes[0].set_ylabel("Completion time of successes (s, mean)")
    fig.suptitle("Completion time = env steps / 20 Hz, holds included (ideal sync: the inference wait is not simulated)", fontsize=9, y=1.02)
    finish(fig, "fig3_completion_time", m[["method", "label", "completion_time_s_mean", "completion_time_s_median", "execution_time_s_mean", "hold_duration_s_mean"]], axes[0])

    # fig4 action / hold time per episode
    order = [x for x in methods][::-1]
    idx = m.set_index("method")
    act = np.array([idx.loc[x, "action_steps_per_episode"] / CONTROL_HZ for x in order])
    hold = np.array([idx.loc[x, "hold_steps_per_episode"] / CONTROL_HZ for x in order])
    fig, ax = plt.subplots(figsize=(7.6, 0.27 * len(order) + 1.2))
    ypos = np.arange(len(order))
    ax.barh(ypos, act, color=B.COLOR["motion"], label="executing actions", zorder=2)
    ax.barh(ypos, hold, left=act, color=B.COLOR["hold"], label="holding (waiting for a chunk)", zorder=2)
    for yy, a, h in zip(ypos, act, hold, strict=True):
        ax.annotate(f"{a:.1f} + {h:.1f} s ({100 * h / (a + h):.0f} % hold)", (a + h, yy), xytext=(4, 0), textcoords="offset points", va="center", fontsize=6.5, color=INK)
    ax.set_yticks(ypos, [LABEL[x] for x in order], fontsize=7.5)
    ax.set_xlim(0, (act + hold).max() * 1.35)
    ax.set_xlabel("Mean time per episode (s)")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_title("Time per episode: executing vs holding (all episodes)", fontsize=9)
    ax.legend(loc="lower right", fontsize=7.5)  # inside the axes: a legend below a figure this tall leaves an empty band
    finish(fig, "fig4_action_hold_decomposition", pd.DataFrame({"method": order, "action_s": act, "hold_s": hold}))

    # fig5 success vs completion time
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6), sharey=True)
    rows5 = []
    for ax, s in zip(axes, HORIZONS, strict=True):
        for x in methods:
            i = INFO[x]
            if i["horizon"] != s:
                continue
            xv, yv = idx.loc[x, "completion_time_s_mean"], 100 * idx.loc[x, "success_rate"]
            ax.scatter([xv], [yv], s=55, marker=GUIDE_MARKER[i["guide"]], color=EXEC_COLOR[i["exec"]], edgecolor="white", linewidth=1.0, zorder=3)
            rows5.append({"method": x, "label": LABEL[x], "completion_time_s_mean": xv, "success_rate_pct": yv})
        ax.set_title(f"Execution horizon s = {s}", fontsize=9)
        ax.set_xlabel("Completion time of successes (s, mean)")
    axes[0].set_ylabel("Success rate (%)")
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=EXEC_COLOR[e], label=EXEC_LABEL[e]) for e in EXECS]
    drawn = [g for g in GUIDE_MARKER if any(INFO[x]["guide"] == g for x in methods)]
    handles += [plt.Line2D([], [], marker=GUIDE_MARKER[g], linestyle="", color=INK_2, label=GUIDE_LABEL[g]) for g in drawn]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=7.5, bbox_to_anchor=(0.5, -0.16))
    fig.suptitle("Success vs completion time (colour: execution, marker: guidance)", fontsize=9, y=1.0)
    finish(fig, "fig5_success_vs_completion_time", pd.DataFrame(rows5))

    # fig6 latency: rollout chunk latency per condition, and the microbenchmark's decomposition
    bench = d["latency_benchmark"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 0.24 * len(order) + 1.6), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.55})
    li = lat.set_index("method")
    vals = np.array([li.loc[x, "chunk_mean_ms"] for x in order])
    a1.barh(ypos, vals, color=[GUIDE_COLOR[INFO[x]["guide"]] for x in order], zorder=2)
    a1.scatter([li.loc[x, "chunk_p95_ms"] for x in order], ypos, marker="|", s=60, color=INK, zorder=3, label="p95")
    for yy, x, v in zip(ypos, order, vals, strict=True):
        a1.annotate(f"{v:.0f} ms · d {int(li.loc[x, 'delay_steps_at_20hz'])}", (li.loc[x, "chunk_p95_ms"], yy), xytext=(5, 0), textcoords="offset points", va="center", fontsize=6.5, color=INK)
    a1.set_yticks(ypos, [LABEL[x] for x in order], fontsize=7.5)
    a1.set_xlim(0, np.nanmax([li.loc[x, "chunk_p95_ms"] for x in order]) * 1.28)
    a1.set_xlabel("Chunk latency recorded in the rollouts (ms, mean; four jobs on the machine)")
    a1.grid(axis="x", color=GRID, linewidth=0.8)
    a1.grid(axis="y", visible=False)
    a1.legend(loc="upper right", fontsize=7)
    if bench is not None:
        bi = bench[bench["run"] == bench["run"].iloc[0]].set_index("variant")  # the first run holds the full decomposition
        names = [n for n in ("base_inference_mode", "base_no_grad", "hook_no_guidance", "rtc_identity", "official_agf", "rtc_official_agf", "official_qgf", "rtc_official_qgf") if n in bi.index][::-1]
        short = {"base_inference_mode": "Plain (inference mode)", "base_no_grad": "Plain (no_grad)", "hook_no_guidance": "Guided path, nothing added", "rtc_identity": "RTC-Identity",
                 "official_agf": "AGF M=4", "rtc_official_agf": "RTC + AGF M=4", "official_qgf": "QGF", "rtc_official_qgf": "RTC + QGF"}  # fmt: skip
        yb = np.arange(len(names))
        a2.barh(yb, [bi.loc[n, "chunk_mean_ms"] for n in names], color=INK_2, zorder=2)
        for yy, n in zip(yb, names, strict=True):
            a2.annotate(f"{bi.loc[n, 'chunk_mean_ms']:.0f} ms (+{bi.loc[n, 'overhead_vs_inference_mode_ms']:.0f})", (bi.loc[n, "chunk_mean_ms"], yy), xytext=(4, 0), textcoords="offset points", va="center", fontsize=6.5, color=INK)
        a2.set_yticks(yb, [short[n] for n in names], fontsize=7.5)
        a2.set_xlim(0, max(bi.loc[n, "chunk_mean_ms"] for n in names) * 1.3)
        a2.set_xlabel("Microbenchmark: one idle V100, same inputs and noise (ms, mean)")
        a2.grid(axis="x", color=GRID, linewidth=0.8)
        a2.grid(axis="y", visible=False)
    fig.suptitle("Chunk generation latency (bar colour: guidance; the latency is what the scheduler converts into delay steps d)", fontsize=9, y=0.94)
    finish(fig, "fig6_latency", lat)

    # fig7 chunk-boundary jump vs within-chunk step (arm dimensions for the boundary)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.2), sharey=True)
    for ax, s in zip(axes, HORIZONS, strict=True):
        _grouped(ax, rt, "boundary_jump", s, 1.0, fmt="{:.2f}")
        ref = rt[(rt["horizon"] == s)]["within_chunk_jump"].mean()
        ax.axhline(ref, color=INK_2, linewidth=0.9, linestyle=(0, (3, 2)), zorder=1)
        ax.annotate(f"within-chunk step {ref:.2f}", (len(EXECS) - 0.55, ref), xytext=(0, 3), textcoords="offset points", ha="right", fontsize=6.5, color=INK_2)
    axes[0].set_ylabel("Action jump at a chunk switch (7-D, normalised)")
    fig.suptitle("Action continuity at chunk boundaries (mean jump between the last action of a chunk and the first of the next)", fontsize=9, y=1.02)
    finish(fig, "fig7_boundary_jump", rt[["method", "label", "boundary_jump", "boundary_jump_arm", "within_chunk_jump", "frozen_prefix_error", "overlap_error"]], axes[0])

    # fig8 late chunks, deadline misses, underflow (asynchronous conditions)
    asyn = [x for x in methods if INFO[x]["exec"] in ("naive", "rtc")]
    ri = rt.set_index("method")
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 0.26 * len(asyn) + 1.5), sharey=True)
    ya = np.arange(len(asyn))[::-1]
    for ax, col, title, scale, f in zip(axes, ("late_chunk_rate", "deadline_miss_rate", "underflow_steps_per_episode"),
                                        ("Late chunks: d > s (%)", "Deadline misses: d > d_est (% of RTC chunks)", "Buffer underflow (hold steps per episode)"),
                                        (100, 100, 1), ("{:.0f}", "{:.1f}", "{:.2f}"), strict=True):  # fmt: skip
        v = np.array([scale * ri.loc[x, col] if pd.notna(ri.loc[x, col]) else 0.0 for x in asyn])
        ax.barh(ya, v, color=[GUIDE_COLOR[INFO[x]["guide"]] for x in asyn], zorder=2)
        for yy, x, val in zip(ya, asyn, v, strict=True):
            ax.annotate(f.format(val) if pd.notna(ri.loc[x, col]) else "n/a", (val, yy), xytext=(4, 0), textcoords="offset points", va="center", fontsize=6.5, color=INK)
        ax.set_title(title, fontsize=8.5)
        ax.set_xlim(0, max(v.max() * 1.25, 1e-6))
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(ya, [LABEL[x] for x in asyn], fontsize=7.5)
    fig.suptitle("Asynchronous execution outside its regular regime (d <= s and d <= H - s)", fontsize=9, y=1.0)
    finish(fig, "fig8_deadline_underflow", rt[rt["method"].isin(asyn)][["method", "label", "late_chunk_rate", "deadline_miss_rate", "deadline_miss_rate_first_guided", "deadline_miss_rate_later", "underflow_steps_per_episode", "underflow_episode_share", "delay_over_rest_rate"]])

    # fig9 guidance-execution alignment
    al = d["alignment"]
    if len(al):
        guided = [x for x in methods if INFO[x]["guide"] and x in set(al["method"])]
        yg = np.arange(len(guided))[::-1]
        fig, axes = plt.subplots(1, 2, figsize=(10.6, 0.27 * len(guided) + 1.5), sharey=True)
        for ax, part, title in zip(axes, ("first chunk", "later chunks"), ("First chunk of an episode (runs from index 0)", "Later chunks"), strict=True):
            a = al[al["part"] == part].set_index("method")
            v = np.nan_to_num(np.array([100 * a.loc[x, "guided_actions_executed_share"] if x in a.index else 0.0 for x in guided]))
            dshare = np.nan_to_num(np.array([100 * a.loc[x, "value_disp_executed_share"] if x in a.index else 0.0 for x in guided]))
            ax.barh(yg, v, color=[GUIDE_COLOR[INFO[x]["guide"]] for x in guided], zorder=2)
            ax.scatter(dshare, yg, marker="D", s=22, color=INK, zorder=3, label="share of the direct guidance displacement executed")
            for yy, val in zip(yg, v, strict=True):
                ax.annotate(f"{val:.0f} %", (max(val, 0), yy), xytext=(6, 0), textcoords="offset points", va="center", fontsize=6.5, color=INK)
            ax.set_xlim(0, 118)
            ax.set_title(title, fontsize=8.5)
            ax.set_xlabel("Value-guided actions that were executed (%)")
            ax.grid(axis="x", color=GRID, linewidth=0.8)
            ax.grid(axis="y", visible=False)
        axes[0].set_yticks(yg, [LABEL[x] for x in guided], fontsize=7.5)
        fig.suptitle("Guidance utilization: the value guidance acts on chunk indices 0-9 (delay-aligned: d_est ... d_est + 9);\n"
                     "an asynchronous chunk starts at its index d", fontsize=9, y=1.04)  # fmt: skip
        finish(fig, "fig9_guidance_execution_alignment", al, axes[0], ncol=1, y=-0.1)

    # fig10 RTC vs value guidance on the guided region
    both = chunks[(chunks["exec"] == "rtc") & chunks["guide"].isin(GUIDES[1:]) & ~chunks["first"]] if len(chunks) else chunks  # the simple sum
    if len(both) and both["rtc_value_cosine"].notna().any():
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.6, 3.4), gridspec_kw={"wspace": 0.3})
        rows10 = []
        for (g, s), c in both.groupby(["guide", "horizon"], sort=False):
            cos = np.sort(c["rtc_value_cosine"].dropna().to_numpy())
            a1.plot(cos, np.arange(1, len(cos) + 1) / len(cos), color=GUIDE_COLOR[g], linestyle="-" if s == 10 else "--", linewidth=1.7,
                    label=f"RTC + {GUIDE_LABEL[g]} s = {s}: median {np.median(cos):+.2f}")  # fmt: skip
            rows10 += [{"guide": g, "horizon": s, "quantile": q, "cosine": float(np.quantile(cos, q))} for q in (0.05, 0.25, 0.5, 0.75, 0.95)]
        a1.axvline(0, color=INK_2, linewidth=0.8)
        a1.set_xlim(-1, 1)
        a1.set_xlabel("cos(RTC correction, value correction) on indices 0-9, per chunk", fontsize=8)
        a1.set_ylabel("Share of chunks")
        a1.legend(loc="center right", fontsize=6.5)
        gt = d["guidance"]
        gt = gt[(gt["exec"] == "rtc") & gt["guide"].isin(GUIDES[1:]) & (gt["part"] == "later chunks")]
        xs = np.arange(len(gt))
        a2.bar(xs - 0.2, gt["rtc_corr_norm_region_mean"], width=0.38, color=EXEC_COLOR["rtc"], label="RTC correction", zorder=2)
        a2.bar(xs + 0.2, gt["value_corr_norm_mean"], width=0.38, color=INK_2, label="value correction (w x g)", zorder=2)
        for x, r in zip(xs, gt.itertuples(), strict=True):
            a2.annotate(f"{r.rtc_corr_norm_region_mean:.2f}", (x - 0.2, r.rtc_corr_norm_region_mean), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6.5)
            a2.annotate(f"{r.value_corr_norm_mean:.3f}", (x + 0.2, r.value_corr_norm_mean), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6.5)
        a2.set_yscale("log")
        a2.set_xticks(xs, [LABEL[x].replace("RTC + ", "RTC +\n") for x in gt["method"]], fontsize=7)
        a2.set_ylabel("Correction norm, indices 0-9 (log)", fontsize=8)
        a2.set_ylim(top=a2.get_ylim()[1] * 4)
        a2.legend(loc="upper center", ncol=2, fontsize=7)
        fig.suptitle("RTC and value guidance on the same actions (later chunks of the RTC + guidance rollouts)", fontsize=9, y=1.0)
        finish(fig, "fig10_rtc_value_conflict", pd.DataFrame(rows10))

    # fig11 suite-level success (heat map)
    suite = d["suite"]
    grid = suite.pivot_table(index="method", columns="suite", values="success_rate", aggfunc="first").reindex(index=methods, columns=SUITES)
    grid["all"] = [idx.loc[x, "success_rate"] for x in methods]
    fig, ax = plt.subplots(figsize=(5.6, 0.27 * len(methods) + 1.0))
    im = ax.imshow(100 * grid.to_numpy(float), cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for (yy, xx), v in np.ndenumerate(100 * grid.to_numpy(float)):
        ax.text(xx, yy, f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 60 else INK)
    ax.set_xticks(range(5), [metrics.SUITE_LABELS[s] for s in SUITES] + ["All"])
    ax.set_yticks(range(len(methods)), [LABEL[x] for x in methods], fontsize=7.5)
    ax.grid(visible=False)
    ax.set_title("Success rate by suite (%, action budget; 100 episodes per suite)", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    finish(fig, "fig11_suite_success", grid.reset_index())

    # fig12 paired transitions of the required comparisons
    pr = d["paired"]
    pr = pr[pr["family"].isin(["execution", "guidance", "combined", "hard_mask"])] if len(pr) else pr
    if len(pr):
        fig, ax = plt.subplots(figsize=(8.4, 0.25 * len(pr) + 1.3))
        yp = np.arange(len(pr))[::-1]
        ax.barh(yp, pr["improved"], color=METHOD_COLORS[0], zorder=2, label="only the second condition succeeds")
        ax.barh(yp, -pr["regressed"], color="#b0b0b0", zorder=2, label="only the first condition succeeds")
        lim = max(pr["improved"].max(), pr["regressed"].max()) * 1.18 + 4
        for yy, r in zip(yp, pr.itertuples(), strict=True):
            ax.annotate(f"{r.improved}", (r.improved, yy), xytext=(3, 0), textcoords="offset points", va="center", fontsize=6.5)
            ax.annotate(f"{r.regressed}", (-r.regressed, yy), xytext=(-3, 0), textcoords="offset points", va="center", ha="right", fontsize=6.5)
            ax.annotate(f"{100 * r.sr_change:+.1f} pts, p {_p(r.mcnemar_p)}", (1.02, yy), xycoords=("axes fraction", "data"), va="center", fontsize=6.5, color=INK_2, annotation_clip=False)
        ax.set_yticks(yp, [f"{LABEL[r['from']]}  →  {LABEL[r['to']]}" for _, r in pr.iterrows()], fontsize=7)
        ax.set_xlim(-lim, lim)
        ax.axvline(0, color=INK_2, linewidth=0.8)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(f"Discordant episode pairs of {int(pr['pairs'].iloc[0])} (same task, init state and seeds)")
        ax.set_title("Paired outcome changes (action budget; exact McNemar p, unadjusted)", fontsize=9)
        ax.legend(loc="lower left", fontsize=7)
        finish(fig, "fig12_paired_transitions", pr)

    # fig13 RTC + value guidance: simple sum vs hard-mask variants (success, guidance utilization)
    vt = d.get("variants")
    if vt is not None and len(vt) and (vt["variant"] != "RTC").any() and vt["variant"].isin(list(VARIANTS.values())).any():
        names = ["RTC", "simple sum", *VARIANTS.values()]
        shade = {"RTC": EXEC_COLOR["rtc"], "simple sum": "#b0b0b0", "mask only": "#7f9fc4", "delay-aligned": METHOD_COLORS[0]}
        mi = m.set_index("method")
        fig, axes = plt.subplots(2, len(HORIZONS), figsize=(9.6, 5.6), sharey="row")
        for col, s in enumerate(HORIZONS):
            x = vt[vt["horizon"] == s]
            groups = [g for g in (GUIDE_LABEL[k] for k in GUIDES[1:]) if g in set(x["guidance"])]
            for row, (col_name, scale, ylabel, fmt) in enumerate((("sr", 100, "Success rate (%)", "{:.1f}"),
                                                                   ("later_guided_actions_executed_share", 100, "Guided actions executed, later chunks (%)", "{:.0f}"))):  # fmt: skip
                ax = axes[row][col]
                present = [n for n in names if n in set(x["variant"]) and (row == 0 or n != "RTC")]  # RTC alone has no guided action
                w = 0.8 / max(len(present), 1)
                for j, n in enumerate(present):
                    r = x[x["variant"] == n].set_index("guidance").reindex(groups)
                    xs = np.arange(len(groups)) + (j - (len(present) - 1) / 2) * w
                    ys = scale * r[col_name].to_numpy(float)
                    ok = np.isfinite(ys)
                    ax.bar(xs[ok], ys[ok], width=w * 0.92, color=shade[n], label=n, zorder=2)
                    tops = ys.copy()
                    if row == 0:
                        los = np.array([100 * mi.loc[mm, "sr_ci_low"] if isinstance(mm, str) else np.nan for mm in r["method"]])
                        his = np.array([100 * mi.loc[mm, "sr_ci_high"] if isinstance(mm, str) else np.nan for mm in r["method"]])
                        errbar(ax, xs[ok], ys[ok], los[ok], his[ok])
                        tops = his
                    for xx, yy, top in zip(xs[ok], ys[ok], tops[ok], strict=True):
                        ax.annotate(fmt.format(yy), (xx, top), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=6.5, color=INK)
                ax.set_xticks(range(len(groups)), groups)
                ax.set_ylim(0, 70 if row == 0 else 112)
                if col == 0:
                    ax.set_ylabel(ylabel, fontsize=8)
                if row == 0:
                    ax.set_title(f"Execution horizon s = {s}", fontsize=9)
        fig.suptitle("RTC-Identity + value guidance: simple sum vs hard mask on the frozen indices (RTC bar: no guidance; 95% Wilson CI)", fontsize=9, y=0.98)
        finish(fig, "fig13_rtc_value_guidance_variants", vt, axes[0][0], ncol=4, y=0.0)

    # fig14 delay estimate error and guidance utilization (delay-aligned window)
    eb = d.get("delay_error_bins")
    if eb is not None and len(eb) and eb["guide"].str.endswith("_da").any():
        eb = eb[eb["guide"].str.endswith("_da")]
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 3.4), gridspec_kw={"wspace": 0.28})
        xs = np.arange(len(ERROR_BINS))
        for mm, x in eb.groupby("method", sort=False):
            i = INFO[mm]
            x = x.set_index("error_bin").reindex([b[2] for b in ERROR_BINS])
            kw = {"color": GUIDE_COLOR[BASE_GUIDE[i["guide"]]], "linestyle": "-" if i["horizon"] == 10 else "--", "marker": "o", "markersize": 3.5, "linewidth": 1.6}
            a1.plot(xs, 100 * x["chunks_share"].to_numpy(float), label=LABEL[mm], **kw)
            a2.plot(xs, 100 * x["guided_actions_executed_share_started"].to_numpy(float), label=LABEL[mm], **kw)
        for ax, ylabel in ((a1, "Later chunks (%)"), (a2, "Guided actions executed, started chunks (%)")):
            ax.set_xticks(xs, [b[2] for b in ERROR_BINS], fontsize=7.5)
            ax.set_xlabel("d_actual - d_est (control steps; > 0: the chunk arrived later than RTC assumed)", fontsize=8)
            ax.set_ylabel(ylabel, fontsize=8)
        a2.set_ylim(0, 105)
        fig.suptitle("Delay-aligned window [d_est, d_est + 10): error of the delay estimate and what it costs in executed guided actions", fontsize=9, y=1.0)
        finish(fig, "fig14_delay_estimate_utilization", eb, a1, ncol=2, y=-0.14)
    return out


# ---------------------------------------------------------------------------------------------- report
def _p(v: float) -> str:
    return "< 0.001" if v < 1e-3 else f"{v:.3f}"


def _pair_md(df: pd.DataFrame) -> str:
    return _md_table(["Family", "Comparison", "SR % from → to", "Δ pts [95% CI, task bootstrap]", "Only-to / only-from succeeds", "McNemar p", "Holm p",
                      "Tasks better / worse / tied"],
                     [[r["family"], f"{LABEL[r['from']]} → {LABEL[r['to']]}", f"{100 * r['sr_from']:.1f} → {100 * r['sr_to']:.1f}",
                       f"{100 * r['sr_change']:+.1f} [{100 * r['bootstrap_ci95_low']:+.1f}, {100 * r['bootstrap_ci95_high']:+.1f}]",
                       f"{r['improved']} / {r['regressed']}", _p(r["mcnemar_p"]), _p(r["mcnemar_p_holm"]),
                       f"{r['tasks_improved']} / {r['tasks_regressed']} / {r['tasks_tied']}"] for _, r in df.iterrows()], ["l", "l"] + ["r"] * 6)  # fmt: skip


def analyse(source: str, reports_dir: Path) -> None:
    data = load_conditions(SOURCES[source])
    ep, tk, methods, integrity = data["ep"], data["tk"], data["methods"], data["integrity"]
    suffix = "" if source == "main" else f"_{source}"
    tables, figs = reports_dir / "tables", reports_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    tp, fp = tables / f"EXP010{suffix}", figs / f"EXP010{suffix}"
    print(f"[analysis] {source}: {len(methods)} conditions, {len(ep)} episodes; integrity {integrity['passed']} (pairing {integrity['pairing_passed']})")
    if not integrity["passed"]:
        Path(f"{tp}_joint_integrity.json").write_text(json.dumps(integrity, indent=2, default=str))
        raise SystemExit("[analysis] joint integrity / pairing gate failed")
    label, proto = {m: LABEL[m] for m in methods}, {m: PROTO[m] for m in methods}
    chunks = chunk_table(ep)
    held = chunks[chunks["exec"] != "sync"].rename(columns={"d_actual": "delay_steps"})  # ideal sync: the delay is implied, not simulated
    master = B.master(ep, tk, held, methods, label, proto)
    master["sr_time_constrained"] = [float(ep[ep["method"] == m]["success_tc"].mean()) for m in methods]
    master["gpu_peak_mem_gb"] = [float(tk[tk["method"] == m]["gpu_peak_mem_allocated_gb"].max()) for m in methods]
    suite, suite_md = B.suite_table(ep, methods, label)
    families = comparisons(methods)
    pr, pr_tc, pr_suite = paired(ep, families, "success"), paired(ep, families, "success_tc"), paired_suites(ep, families)
    listed = [x for fam in ("execution", "guidance", "combined", "hard_mask") for x in families[fam]]
    completion = paired_completion(ep, listed) if listed else pd.DataFrame()
    inter, inter_tc = interaction(ep, methods), interaction(ep, methods, "success_tc")
    rt, lat = realtime_table(ep, chunks, methods), latency_rollout(chunks, tk, methods)
    bench, bench_meta = latency_benchmark()
    guide, align, shadow = guidance_table(chunks, methods), alignment_table(chunks, ep, methods), shadow_table(chunks)
    err, err_bins = delay_estimate_tables(chunks, methods)
    qt, variants = q_table(ep, chunks, methods), variant_table(ep, chunks, rt, align, methods)
    first = first_chunk_table(ep, methods, data["sources"]["runs"])
    not_run = {stem: list(cfg(stem)["sweep"].get("not_run") or []) for stem in SOURCES[source] if stem.startswith("exp010")}
    t_max = float(np.ceil(ep["n_steps"].max() / CONTROL_HZ))
    curve = B.time_budget_curve(ep, t_max, 0.25, methods, label, proto)
    points = [t for t in (10, 15, 20, 30, 45, 60, 90) if t <= t_max]
    sr_t = curve[curve["t_s"].isin(points)].pivot_table(index="method", columns="t_s", values="success_rate").reindex(methods)
    task = ep.pivot_table(index=["suite", "task_id"], columns="method", values="success", aggfunc="sum").reindex(columns=methods).reset_index()
    for name, df in (("master_metrics", master), ("suite_success", suite), ("task_success", task), ("paired", pr), ("paired_time_constrained", pr_tc),
                     ("paired_by_suite", pr_suite), ("paired_completion", completion), ("rtc_value_interaction", inter),
                     ("rtc_value_interaction_time_constrained", inter_tc), ("realtime", rt), ("latency_rollout", lat), ("latency_benchmark", bench),
                     ("guidance", guide), ("guidance_execution_alignment", align), ("shadow_probe", shadow),
                     ("delay_estimate_error", err), ("delay_estimate_error_bins", err_bins), ("q_critic_window", qt),
                     ("rtc_value_guidance_variants", variants), ("first_chunk_across_conditions", first),
                     ("success_within_time", sr_t.reset_index())):  # fmt: skip
        if df is not None and len(df):
            df.to_csv(f"{tp}_{name}.csv", index=False, na_rep="N/A")
    ep.drop(columns=[c for c in ("init_obs_fingerprint", "first_chunk_fingerprint") if c in ep]).to_csv(f"{tp}_episodes.csv.gz", index=False, compression="gzip")
    chunks.to_csv(f"{tp}_chunks.csv.gz", index=False, compression="gzip")

    mi = master.set_index("method")
    sr_md = _md_table(["Condition", *[metrics.SUITE_LABELS[s] for s in SUITES], "All: action budget [95% CI]", "All: time-constrained", *[f"SR({t} s)" for t in points]],
                      [[LABEL[m], *[f"{int(suite[(suite['method'] == m) & (suite['suite'] == s)]['successes'].iloc[0])}" for s in SUITES],
                        f"{100 * mi.loc[m, 'success_rate']:.1f} [{100 * mi.loc[m, 'sr_ci_low']:.1f}, {100 * mi.loc[m, 'sr_ci_high']:.1f}]",
                        f"{100 * mi.loc[m, 'sr_time_constrained']:.1f}", *[f"{100 * sr_t.loc[m, t]:.1f}" for t in points]] for m in methods],
                      ["l"] + ["r"] * (6 + len(points)))  # fmt: skip
    rt_md = _md_table(["Condition", "Delay d mean / p95", "Re-plan interval", "Obs→action age", "Late chunks d > s %", "d > rest of chunk %",
                       "Deadline miss %: all / first guided / later", "d_est capped by prefix %", "Underflow steps / ep (episodes %)", "Hold steps / ep (ratio %)",
                       "Boundary jump 7-D / arm", "Within-chunk step", "Frozen-prefix / overlap error"],
                      [[r["label"], f"{F(r['delay_steps_mean'], '.1f')} / {F(r['delay_steps_p95'], '.0f')}", F(r["replan_interval_steps"], ".1f"), F(r["action_age_steps"], ".1f"),
                        F(100 * r["late_chunk_rate"], ".1f"), F(100 * r["delay_over_rest_rate"], ".1f"),
                        f"{F(100 * r['deadline_miss_rate'], '.1f')} / {F(100 * r['deadline_miss_rate_first_guided'], '.1f')} / {F(100 * r['deadline_miss_rate_later'], '.1f')}",
                        F(100 * r["estimate_capped_rate"], ".1f"), f"{F(r['underflow_steps_per_episode'], '.2f')} ({F(100 * r['underflow_episode_share'], '.0f')})",
                        f"{r['hold_steps_per_episode']:.1f} ({100 * r['hold_time_ratio']:.1f})", f"{F(r['boundary_jump'], '.3f')} / {F(r['boundary_jump_arm'], '.3f')}",
                        F(r["within_chunk_jump"], ".3f"), f"{F(r['frozen_prefix_error'], '.3f')} / {F(r['overlap_error'], '.3f')}"] for _, r in rt.iterrows()],
                      ["l"] + ["r"] * 12)  # fmt: skip
    lat_md = _md_table(["Condition", "Chunk mean / median / p95 ms", "d = ceil(mean x 20 Hz)", "vs the mode's Vanilla ms", "One guidance step mean / median / p95 ms",
                        "Guidance per chunk ms", "GPU peak GB", "Chunks"],
                       [[r["label"], f"{r['chunk_mean_ms']:.1f} / {r['chunk_median_ms']:.1f} / {r['chunk_p95_ms']:.1f}", str(r["delay_steps_at_20hz"]),
                         "–" if not r["guide"] else F(r["overhead_vs_vanilla_ms"], "+.1f"),
                         f"{F(r['guidance_step_mean_ms'], '.2f')} / {F(r['guidance_step_median_ms'], '.2f')} / {F(r['guidance_step_p95_ms'], '.2f')}" if r["guide"] else "–",
                         F(r["guidance_per_chunk_mean_ms"], ".1f") if r["guide"] else "–", F(r["gpu_peak_mem_gb"], ".3f"), str(r["chunks"])] for _, r in lat.iterrows()],
                       ["l"] + ["r"] * 7)  # fmt: skip
    bench_md = "TBD (microbenchmark not run)\n" if bench is None else "\n".join(
        f"Run `{meta['run']}`: {meta['gpu']}, {meta['n_inputs']} inputs ({', '.join(meta['inputs'])}), {meta['n_timed_per_input']} timed chunks per input and variant "
        f"after {meta['n_warmup']} warm-up chunks, the same noise for every variant; RTC variants: prefix = previous chunk[{meta['execution_horizon_s']}:], "
        f"d = {meta['inference_delay_d']}.\n\n"
        + _md_table(["Variant", "Chunk mean / median / p95 ms", "d mean / p95", "vs plain inference mode ms", "Added component (to)", "One guidance step ms",
                     "Guidance per chunk ms", "Peak GPU GB (weights)"],
                    [[r["variant"], f"{r['chunk_mean_ms']:.1f} / {r['chunk_median_ms']:.1f} / {r['chunk_p95_ms']:.1f}", f"{int(r['delay_steps_at_20hz'])} / {int(r['delay_steps_p95'])}",
                      f"{r['overhead_vs_inference_mode_ms']:+.1f}", "–" if not r["added_to"] else f"{r['added_ms']:+.1f} ({r['added_to']})",
                      F(r["guidance_step_mean_ms"], ".2f"), F(r["guidance_per_chunk_mean_ms"], ".1f"),
                      f"{r['peak_mem_allocated_gb']:.3f} ({F(r['allocated_before_gb'], '.3f')})"] for _, r in bench[bench["run"] == meta["run"]].iterrows()],
                    ["l"] + ["r"] * 7) for meta in bench_meta)  # fmt: skip
    guide_md = _md_table(["Condition", "Chunks", "Part", "|g| / |v| mean / median / p95 %", "w|g| norm", "RTC corr. norm: chunk / region", "RTC corr. / |v| %: chunk / region",
                          "cos(RTC, value): mean / median (negative %)", "Displacement cos", "Net / value displacement", "Clip-active steps"],
                         [[r["label"], str(r["chunks"]), r["part"],
                           f"{F(100 * r['value_velocity_ratio_mean'], '.2f')} / {F(100 * r['value_velocity_ratio_median'], '.2f')} / {F(100 * r['value_velocity_ratio_p95'], '.2f')}",
                           F(r["value_corr_norm_mean"], ".3f"), f"{F(r['rtc_corr_norm_mean'], '.2f')} / {F(r['rtc_corr_norm_region_mean'], '.2f')}",
                           f"{F(100 * r['rtc_velocity_ratio_mean'], '.1f')} / {F(100 * r['rtc_velocity_ratio_region_mean'], '.1f')}",
                           f"{F(r['rtc_value_cosine_mean'], '+.3f')} / {F(r['rtc_value_cosine_median'], '+.3f')} ({F(100 * r['rtc_value_cosine_negative_share'], '.0f')})",
                           F(r["disp_cosine_mean"], "+.3f"), F(r["net_over_value_disp"], ".1f"), F(r["clip_active_steps"], ".0f")] for _, r in guide.iterrows()],
                         ["l", "r", "l"] + ["r"] * 8) if len(guide) else "no guided condition\n"  # fmt: skip
    pc = lambda v, spec=".1f": F(100 * v, spec) if pd.notna(v) else "–"  # noqa: E731
    align_md = _md_table(["Condition", "Part", "Chunks", "Chunks without guidance %", "Window start mean", "Start index mean (min)",
                          "GUR: guided actions executed / generated (%)", "GUR of started chunks %", "Windows fully skipped % (never-started chunks %)",
                          "… fully executed %", "Guidance displacement executed / skipped %", "Executed actions that were directly guided %"],
                         [[r["label"], r["part"], str(r["chunks"]), pc(r["chunks_without_guidance_share"]), F(r["window_start_mean"], ".1f"),
                           f"{r['start_index_mean']:.1f} ({r['start_index_min']:.0f})",
                           f"{r['guided_actions_executed']} / {r['guided_actions_generated']} ({pc(r['guided_actions_executed_share'])})",
                           pc(r["guided_actions_executed_share_started"]), f"{pc(r['chunks_fully_skipped_share'])} ({pc(r['chunks_never_started_share'])})",
                           pc(r["chunks_fully_executed_share"]), f"{pc(r['value_disp_executed_share'])} / {pc(r['value_disp_skipped_share'])}",
                           pc(r["executed_actions_directly_guided_share"])] for _, r in align.iterrows()],
                         ["l", "l"] + ["r"] * 10) if len(align) else "no guided condition\n"  # fmt: skip
    variant_md = _md_table(["s", "Guidance", "Variant", "Successes / episodes (SR %)", "Δ vs RTC pts", "Latency ms", "Delay d", "Deadline miss %",
                            "Underflow steps / ep", "Boundary jump", "Value norm: before mask / applied", "Later chunks without guidance %",
                            "GUR later % (started chunks %)", "Displacement executed %", "Executed actions guided %"],
                           [[str(r["horizon"]), r["guidance"], r["variant"], f"{r['successes']} / {r['episodes']} ({100 * r['sr']:.1f})",
                             F(100 * r["sr_change_vs_rtc_same_episodes"], "+.1f") if pd.notna(r["sr_change_vs_rtc_same_episodes"]) else "–",
                             f"{r['latency_ms']:.0f}", f"{r['delay_steps']:.1f}", pc(r["deadline_miss_rate"]), F(r["underflow_steps_per_episode"], ".2f"), F(r["boundary_jump"], ".3f"),
                             "–" if r["variant"] == "RTC" else f"{F(r['value_norm_premask'] if pd.notna(r['value_norm_premask']) else r['value_norm'], '.3f')} / "
                             f"{F(r['value_norm_applied'] if pd.notna(r['value_norm_applied']) else r['value_norm'], '.3f')}",
                             pc(r["later_chunks_without_guidance_share"]), f"{pc(r['later_guided_actions_executed_share'])} ({pc(r['later_guided_actions_executed_share_started'])})",
                             pc(r["later_value_disp_executed_share"]), pc(r["later_executed_actions_directly_guided_share"])] for _, r in variants.iterrows()],
                           ["r", "l", "l"] + ["r"] * 12) if len(variants) else "no RTC condition\n"  # fmt: skip
    err_md = _md_table(["Condition", "Later chunks", "d_actual / d_est mean", "Error mean / median / p95", "Late / exact / early %", "d_est capped by prefix %",
                        "corr(error, GUR of started chunks)"],
                       [[r["label"], str(r["chunks"]), f"{r['d_actual_mean']:.2f} / {r['d_est_mean']:.2f}", f"{r['error_mean']:+.2f} / {r['error_median']:+.0f} / {r['error_p95']:+.0f}",
                         f"{pc(r['late_share'])} / {pc(r['exact_share'])} / {pc(r['early_share'])}", pc(r["estimate_capped_share"]), F(r["corr_error_gur_started"], "+.2f")]
                        for _, r in err.iterrows()], ["l"] + ["r"] * 6) if len(err) else "no RTC + guidance condition\n"  # fmt: skip
    wide = err_bins.pivot_table(index="method", columns="error_bin", values=["chunks_share", "guided_actions_executed_share", "guided_actions_executed_share_started"],
                                aggfunc="first", dropna=False) if len(err_bins) else None  # fmt: skip
    bins = [b[2] for b in ERROR_BINS]
    err_bins_md = _md_table(["Condition", "Quantity", *[f"error {b}" for b in bins]],
                            [[LABEL[m], name, *[pc(wide.loc[m, (col, b)]) for b in bins]] for m in dict.fromkeys(err_bins["method"])
                             for name, col in (("chunks %", "chunks_share"), ("GUR %", "guided_actions_executed_share"),
                                               ("GUR of started chunks %", "guided_actions_executed_share_started"))],
                            ["l", "l"] + ["r"] * len(bins)) if len(err_bins) else "no RTC + guidance condition\n"  # fmt: skip
    q_md = _md_table(["Condition", "Part", "Chunks", "Q at the first guided step", "Q at the last guided step", "Change over the flow steps",
                      "Q (last step), successful episodes", "… failed episodes"],
                     [[r["label"], r["part"], str(r["chunks"]), f"{r['q_first_step_mean']:.4f}", f"{r['q_last_step_mean']:.4f}", f"{r['q_change_over_flow_mean']:+.4f}",
                       F(r["q_last_step_success_episodes"], ".4f"), F(r["q_last_step_failure_episodes"], ".4f")] for _, r in qt.iterrows()],
                     ["l", "l"] + ["r"] * 6) if len(qt) else "no condition with a critic call recorded Q\n"  # fmt: skip
    first_md = _md_table(["Guidance", "Reference", "Condition", "Episodes", "Initial observation identical", "First chunk identical",
                          "First chunk differs, same observation", "Commits: reference / condition"],
                         [[r["guidance"], r["reference_label"], r["label"], str(r["episodes"]), str(r["initial_observation_identical"]), str(r["first_chunk_identical"]),
                           str(r["first_chunk_differs_same_observation"]), f"{r['commits_reference']} / {r['commits']}"] for _, r in first.iterrows()],
                         ["l", "l", "l"] + ["r"] * 4 + ["l"]) if len(first) else "fewer than two conditions per guidance\n"  # fmt: skip
    dropped_md = "; ".join(f"`{stem}`: {', '.join(a)}" for stem, a in not_run.items() if a)
    shadow_md = "not recorded in this source (the shadow probe runs in exp010_verify_measured only)\n" if shadow is None else _md_table(
        ["Condition", "Part", "Chunks", "|Δ| on guided indices 0-9", "|Δ| on the executed indices", "|Δ| on the other indices", "Guided actions executed %"],
        [[r["label"], r["part"], str(r["chunks"]), f"{r['delta_guided_indices_mean']:.4f}", F(r["delta_executed_indices_mean"], ".4f"),
          F(r["delta_other_indices_mean"], ".4f"), f"{100 * r['executed_region_share']:.0f}"] for _, r in shadow.iterrows()], ["l", "l"] + ["r"] * 5)  # fmt: skip
    ci = lambda r, k: f"{r[k + '_pts']:+.1f} [{r[k + '_ci_low']:+.1f}, {r[k + '_ci_high']:+.1f}]"  # noqa: E731
    inter_md = _md_table(["s", "Guidance", "RTC alone (RTC − naive)", "Value alone (naive + g − naive)", "Both (RTC + g − naive)", "Value under RTC (RTC + g − RTC)",
                          "Interaction = both − RTC − value"],
                         [[str(r["horizon"]), GUIDE_LABEL[r["guide"]], ci(r, "rtc_effect"), ci(r, "value_effect"), ci(r, "combined_effect"), ci(r, "value_effect_under_rtc"),
                           ci(r, "interaction")] for _, r in inter.iterrows()], ["r", "l"] + ["r"] * 5) if len(inter) else "conditions missing\n"  # fmt: skip
    comp_md = _md_table(["Comparison", "Both succeed", "Completion s from → to", "Δ s mean / median", "Δ action steps", "Faster / slower", "Wilcoxon p"],
                        [[f"{LABEL[r['from']]} → {LABEL[r['to']]}", str(r["both_succeed"]), f"{r['completion_s_from']:.2f} → {r['completion_s_to']:.2f}",
                          f"{r['completion_s_diff_mean']:+.2f} / {r['completion_s_diff_median']:+.2f}", f"{r['action_steps_diff_mean']:+.1f}",
                          f"{r['faster']} / {r['slower']}", _p(r["wilcoxon_p"]) if pd.notna(r["wilcoxon_p"]) else "N/A"] for _, r in completion.iterrows()],
                        ["l"] + ["r"] * 6) if len(completion) else "no pairs\n"  # fmt: skip
    pairing = integrity["pairing"]
    md = (f"# EXP010 — real-time execution with value-guided flow policies: tables ({source})\n\n"
          "Generated by `python -m qguided_rtc.analysis.guided_realtime_evaluation`. Base policy `HuggingFaceVLA/smolvla_libero`, official critics and AGF M=4 "
          "networks (frozen), our LeRobot v0.7.0 pipeline, 10 episodes per task (init states 0-9), seed 42. Delay = measured chunk latency, d = ceil(latency x 20 Hz). "
          "One action-budget rollout per episode (suite limits 280 / 280 / 300 / 520 count non-hold actions); the time-constrained outcome is the same rollout cut at "
          "the limit in env steps. Ideal sync (Sync-*) pauses the simulator during inference: its success contains no effect of latency. Latency differs between "
          "conditions, so a difference between a guided and an unguided condition is the effect of the guidance together with its extra delay, not of the guidance alone.\n"
          + (f"\nConditions of the plan that were not run (dropped by the project lead, `sweep.not_run`): {dropped_md}. Tables and figures hold the conditions that exist.\n"
             if dropped_md else "")
          + f"\n## 1. Joint gate\n\n{len(methods)} conditions, {len(ep)} episodes; integrity {integrity['passed']}, pairing {integrity['pairing_passed']} ("
          + "; ".join(f"{k} {v['identical_across_methods']}/{v['of']}" for k, v in pairing.items()) + f"). Commits: {[c[:7] for c in integrity['commits_used']]}; dirty runs: "
          f"{len(integrity['dirty_runs_used'])}. Per-config gates: `EXP010_*_integrity.json`.\n"
          "\n## 2. Success: action budget, time-constrained, within a time budget\n\nSuite columns: successes of 100 (action budget).\n\n" + sr_md
          + "\n## 3. Master metrics\n\n" + B.master_md(master)
          + "\n## 4. Paired comparisons, action-budget outcome\n\n" + (_pair_md(pr) if len(pr) else "no pairs\n")
          + "\nExact McNemar test; Holm within each family; CI of ΔSR: bootstrap over tasks (10,000). `guidance_ideal_sync` repeats EXP009's three tests.\n"
          + "\n## 5. Paired comparisons, time-constrained outcome\n\n" + (_pair_md(pr_tc) if len(pr_tc) else "no pairs\n")
          + "\n## 6. Completion time of episodes that succeed under both conditions\n\n" + comp_md
          + "\n## 7. RTC x value guidance: is the combination the sum of its parts? (success-rate points, bootstrap over tasks)\n\n" + inter_md
          + "\n## 8. Real-time quantities\n\n" + rt_md
          + "\n## 9. Latency recorded in the rollouts (one job per GPU, four jobs on the machine)\n\n" + lat_md
          + "\n## 10. Latency microbenchmark (separate; same GPU, inputs and noise)\n\n" + bench_md
          + "\n## 11. Value guidance and RTC correction (first chunk vs later chunks)\n\n" + guide_md
          + "\n## 12. Guidance-execution alignment and guidance utilization rate (GUR)\n\nA guided action is a chunk index whose value term is not zero. "
          "GUR = guided actions executed / generated. The last chunk of an episode is usually generated and never started; `started chunks` leaves those out. "
          "Displacement = norm of the mean value correction over the flow steps, per index.\n\n" + align_md
          + "\n## 13. Shadow probe: what the value guidance changes per chunk index\n\n" + shadow_md
          + "\n## 14. Suite-level success (successes of 100)\n\n" + suite_md
          + "\n## 15. RTC + value guidance: RTC / simple sum / mask only / delay-aligned hard mask\n\nSimple sum: v = v_base + c_RTC + c_value, value window 0-9. "
          "Mask only: the value term set to zero on the frozen indices (the first d_est indices), window 0-9. Delay-aligned: the same mask and the window moved to "
          "[d_est, d_est + 10). The delay-aligned variant changes the window and the mask together; a difference to the simple sum is not the effect of the mask alone. "
          "Later-chunk quantities; Δ vs RTC on the episodes both conditions have.\n\n" + variant_md
          + "\n## 16. Delay estimate d_est vs actual delay, and utilization by that error (RTC + guidance, later chunks)\n\n" + err_md + "\n" + err_bins_md
          + "\n## 17. Q of the critic's window during QGF\n\nTweedie clean estimate of the window the critic was given (0-9, or [d_est, d_est + 10) when delay-aligned): "
          "not Q of the same actions across variants, and no chunk without guidance exists in these rollouts, so the change over the flow steps is not the effect of the "
          "guidance. Conditions without a critic call (Vanilla, AGF) record no Q.\n\n" + q_md
          + "\n## 18. First chunk of an episode across the conditions of one guidance\n\nThe first chunk is generated before any chunk was executed: the execution mode, "
          "the horizon and the hard-mask variant must not change it. The conditions ran at several commits; an identical first chunk on every episode with an identical "
          "initial observation shows that the policy, the guidance and the sampling noise stayed the same. A differing initial observation is LIBERO's "
          "reset / render noise (docs/known_issues.md K23, K24).\n\n" + first_md)  # fmt: skip
    Path(f"{tp}_results.md").write_text(md)
    made = figures(fp, {"master": master, "realtime": rt, "latency_rollout": lat, "latency_benchmark": bench, "methods": methods, "ep": ep, "chunks": chunks,
                        "curve": curve, "alignment": align, "guidance": guide, "suite": suite, "paired": pr, "variants": variants,
                        "delay_error_bins": err_bins})  # fmt: skip
    Path(f"{tp}_analysis.json").write_text(json.dumps({
        "source": source, "conditions": methods, "joint_integrity": integrity, "master": master.to_dict("records"), "paired": pr.to_dict("records"),
        "paired_time_constrained": pr_tc.to_dict("records"), "interaction": inter.to_dict("records"), "realtime": rt.to_dict("records"),
        "latency_rollout": lat.to_dict("records"), "latency_benchmark": None if bench is None else bench.to_dict("records"),
        "latency_benchmark_settings": bench_meta, "guidance": guide.to_dict("records"), "alignment": align.to_dict("records"),
        "shadow_probe": None if shadow is None else shadow.to_dict("records"), "not_run": not_run, "rtc_value_guidance_variants": variants.to_dict("records"),
        "delay_estimate_error": err.to_dict("records"), "delay_estimate_error_bins": err_bins.to_dict("records"), "q_critic_window": qt.to_dict("records"),
        "first_chunk_across_conditions": first.to_dict("records")},
        indent=2, default=str))  # fmt: skip
    print(f"[analysis] EXP010 tables -> {tp}_*; figures -> {made}")


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--config", help="gate of one config (exp010_verify_exp007 | exp010_verify_fixed | exp010_verify_measured | exp010_phase_a | "
                     "exp010_phase_b | exp010_verify_c_fixed | exp010_verify_c_measured | exp010_phase_c)")  # fmt: skip
    cli.add_argument("--gate-only", action="store_true")
    cli.add_argument("--arms", help="with --config: gate only these arms (comma-separated), e.g. while the other arms are still pending")
    cli.add_argument("--source", choices=sorted(SOURCES), default="main", help="conditions for the full analysis")
    cli.add_argument("--reports-dir", type=Path, default=REPO_ROOT / "reports")
    args = cli.parse_args(argv)
    tables = args.reports_dir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    stems = [args.config] if args.config else [s for s in SOURCES[args.source] if s.startswith("exp010")]
    for stem in stems:
        if not len(load_sweep(select_arms(cfg(stem), args.arms if args.config else None))[0]):
            print(f"[gate] {stem}: no runs yet")
            continue
        report, _, _, _ = gate(stem, args.arms if args.config else None)
        (tables / f"EXP010_{stem.removeprefix('exp010_')}_integrity.json").write_text(json.dumps(report, indent=2, default=str))
        print_gate(report)
        if not report["passed"]:
            raise SystemExit(f"[gate] {stem} failed")
    if not args.gate_only:
        analyse(args.source, args.reports_dir)


if __name__ == "__main__":
    main()
