"""CPU-only checks of the shared metric module on synthetic episodes."""

import numpy as np
import pandas as pd

from qguided_rtc.analysis import metrics


def _data():
    rows = []
    for method, h, succ_steps in (("a", 50, [100, 120, None, None]), ("b", 10, [90, None, None, None])):
        for i, st in enumerate(succ_steps):
            task = i // 2
            steps = st if st is not None else 280
            calls = -(-steps // h)
            rows.append({"method": method, "execution_horizon": h, "chunk_size": 50, "suite": "libero_spatial",
                         "task_id": task, "episode_index": i % 2, "episode_id": f"libero_spatial/{task}/{i % 2}",
                         "success": st is not None, "termination_reason": "success" if st else "timeout",
                         "n_steps": steps, "n_policy_calls": calls, "generated_actions": 50 * calls,
                         "executed_actions": steps, "unused_actions": 50 * calls - steps,
                         "inference_time_s": 0.5 * calls, "episode_wall_s": 10.0, "rendered": i % 2 == 0})  # fmt: skip
    ep = pd.DataFrame(rows)
    tk = pd.DataFrame([{"method": m, "suite": "libero_spatial", "task_id": t, "chunk_ms_steady": [480.0, 500.0],
                        "chunk_ms_warmup": [], "gpu_peak_mem_allocated_gb": 1.0} for m in "ab" for t in (0, 1)])  # fmt: skip
    return ep, tk


def test_summary_levels_na_and_nfe():
    ep, tk = _data()
    task = metrics.summarize(ep, tk, "task", control_hz=20.0, num_steps=10)
    a1 = task[(task["method"] == "a") & (task["task_id"] == 1)].iloc[0]
    assert np.isnan(a1["success_step_mean"])  # no success in this task -> N/A, not 0
    overall = metrics.summarize(ep, tk, "overall", control_hz=20.0, num_steps=10).set_index("method")
    assert overall.loc["a", "success_step_mean"] == 110 and overall.loc["a", "sim_success_time_s_mean"] == 110 / 20
    assert overall.loc["b", "nfe_per_episode"] == 10 * overall.loc["b", "policy_calls_per_episode"]
    assert np.isclose(overall.loc["a", "action_utilization"], ep[ep.method == "a"].executed_actions.sum()
                      / ep[ep.method == "a"].generated_actions.sum())  # fmt: skip


def test_paired_success_steps_uses_common_successes_only():
    ep, _ = _data()
    p = metrics.paired_success_steps(ep, ["a", "b"])
    overall = p[p["level"] == "overall"].iloc[0]
    assert overall["common_success_n"] == 1 and overall["diff_mean"] == 90 - 100  # only task 0 / episode 0 succeeds in both
