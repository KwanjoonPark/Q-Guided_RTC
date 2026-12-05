"""CPU-only checks of EXP012's decision rule and tables on synthetic chunks."""

import numpy as np
import pandas as pd

from qguided_rtc.analysis.placement_check import arm_table, decide, job_table

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def _chunks(level: dict[tuple[str, str], float], jitter: dict[tuple[str, str], float]) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Chunks of both policies and settings; job (arm, suite) k of a setting sits at level * (1 + jitter * k / 3)."""
    rng = np.random.default_rng(0)
    rows, eps, runs = [], [], {}
    for policy in ("450m", "605m"):
        for setting in ("unpinned", "pinned"):
            base, spread = level[(policy, setting)], jitter[(policy, setting)]
            for arm in (f"naive_s10_{policy}", f"rtc_s10_{policy}"):
                for k, suite in enumerate(SUITES):
                    run = f"/runs/{policy}/{setting}/{arm}/{suite}"
                    runs[run] = {"gpu": k, "cpu_affinity": [k + 1, k + 21] if setting == "pinned" else list(range(40))}
                    lat = base * (1 + spread * k / 3) + rng.normal(0, base * spread / 4 + 1e-6, 50)
                    for i, ms in enumerate(lat):
                        rows.append({"policy": policy, "setting": setting, "method": arm, "suite": suite, "episode_id": f"{suite}/0/{i % 10}",
                                     "latency_ms": ms, "delay_steps": int(np.ceil(ms * 20 / 1e3)), "run_dir": run})  # fmt: skip
                    eps += [{"policy": policy, "setting": setting, "method": arm, "suite": suite, "episode_id": f"{suite}/0/{e}",
                             "success": e < 5} for e in range(10)]  # fmt: skip
    return pd.DataFrame(eps), pd.DataFrame(rows), runs


def test_pinning_adopted_only_when_spread_tail_and_level_agree_for_both_policies():
    level = {("450m", "unpinned"): 300, ("450m", "pinned"): 290, ("605m", "unpinned"): 650, ("605m", "pinned"): 600}
    jitter = {("450m", "unpinned"): 0.2, ("450m", "pinned"): 0.02, ("605m", "unpinned"): 0.25, ("605m", "pinned"): 0.02}
    ep, chunks, runs = _chunks(level, jitter)
    jobs = job_table(ep, chunks, runs)
    assert len(jobs) == 32 and set(jobs["episodes"]) == {10} and set(jobs["successes"]) == {5}
    d = decide(jobs, chunks)
    assert d["adopt_pinning"] and all(v["pinning_better"] for v in d["per_policy"].values())

    level[("605m", "pinned")] = 650 * 1.25  # steadier but ≈ 12 % slower than unpinned (whose mean is 650 x 1.125): rule 3 fails
    ep, chunks, runs = _chunks(level, jitter)
    d = decide(job_table(ep, chunks, runs), chunks)
    assert not d["per_policy"]["605m"]["checks"]["level_within_5pct"] and not d["adopt_pinning"]


def test_arm_table_reports_delay_per_arm():
    level = {k: 590.0 for k in [("450m", "unpinned"), ("450m", "pinned"), ("605m", "unpinned"), ("605m", "pinned")]}
    jitter = {k: 0.0 for k in level}
    ep, chunks, runs = _chunks(level, jitter)
    arms = arm_table(job_table(ep, chunks, runs), chunks)
    assert len(arms) == 8 and set(arms["d_median"]) == {12.0} and set(arms["d_mean_latency"]) == {12}
    assert set(arms["chunks"]) == {200} and set(arms["successes"]) == {20}
