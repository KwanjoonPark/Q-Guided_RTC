"""CPU-only checks of the horizon-sweep statistics on synthetic episodes."""

import numpy as np
import pandas as pd

from qguided_rtc.analysis.horizon_sweep import check_integrity, holm, mcnemar_exact, paired_comparisons, wilson


def _episodes(successes: dict[str, list[bool]], horizon: dict[str, int]) -> pd.DataFrame:
    rows = []
    for method, flags in successes.items():
        for i, s in enumerate(flags):
            task, ep = divmod(i, 2)
            rows.append({"method": method, "execution_horizon": horizon[method], "chunk_size": 50, "suite": "libero_goal",
                         "task_id": task, "episode_index": ep, "episode_id": f"libero_goal/{task}/{ep}",
                         "init_state_index": ep, "seed": 42 + ep, "sampling_seed": 1000 * task + ep,
                         "init_obs_fingerprint": f"obs{task}{ep}", "first_chunk_fingerprint": f"c{task}{ep}",
                         "success": s, "success_check": s, "replan_steps_ok": True, "action_nonfinite": 0,
                         "termination_reason": "success" if s else "timeout"})  # fmt: skip
    return pd.DataFrame(rows)


def test_paired_counts_and_tests():
    ep = _episodes({"a": [True, False, False, True, False, False], "b": [True, True, True, False, False, True]},
                   {"a": 50, "b": 10})  # fmt: skip
    p = paired_comparisons(ep, ["a", "b"]).iloc[0]
    assert (p["both_success"], p["improved"], p["regressed"], p["both_failure"]) == (1, 3, 1, 1)
    assert p["unchanged"] == 2 and np.isclose(p["sr_change"], 4 / 6 - 2 / 6)
    assert np.isclose(p["mcnemar_p"], mcnemar_exact(3, 1)) and 0 < p["mcnemar_p"] <= 1


def test_integrity_detects_missing_and_passes_complete():
    cfg = {"sweep": {"methods": ["a", "b"]}, "eval": {"n_episodes": 2}}
    tasks = [{"suite": "libero_goal", "task_id": t} for t in range(3)]
    sources = {"duplicates": [], "runs": {}, "used": []}
    ep = _episodes({"a": [True] * 6, "b": [False] * 6}, {"a": 50, "b": 25})
    assert check_integrity(cfg, ep, sources, tasks)["passed"]
    broken = check_integrity(cfg, ep.iloc[:-1], sources, tasks)
    assert not broken["passed"] and broken["per_method"]["b"]["n_missing"] == 1


def test_holm_and_wilson():
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    low, high = wilson(8, 10)
    assert round(100 * low, 1) == 49.0 and round(100 * high, 1) == 94.3  # LeRobot's interval for 8/10


def test_pairing_tolerates_pixel_noise_but_not_scene_or_state_changes():
    cfg = {"sweep": {"methods": ["a", "b"]}, "eval": {"n_episodes": 2}}
    tasks = [{"suite": "libero_goal", "task_id": t} for t in range(3)]
    sources = {"duplicates": [], "runs": {}, "used": []}

    def with_fp(delta_img: float, state_b: str = "s") -> pd.DataFrame:
        ep = _episodes({"a": [True] * 6, "b": [True] * 6}, {"a": 50, "b": 25})
        ep["init_obs_fingerprint"] = [f"s|0|0/{1000.0:.9e}|0|0/{2000.0:.9e}|0|0" if m == "a" else
                                      f"{state_b}|0|0/{1000.0 + delta_img:.9e}|0|0/{2000.0:.9e}|0|0" for m in ep["method"]]
        return ep

    assert check_integrity(cfg, with_fp(0.0117), sources, tasks)["pairing_passed"]  # EXP002-sized pixel noise
    assert not check_integrity(cfg, with_fp(50.0), sources, tasks)["pairing_passed"]  # scene changed
    assert not check_integrity(cfg, with_fp(0.0, state_b="t"), sources, tasks)["pairing_passed"]  # state changed
