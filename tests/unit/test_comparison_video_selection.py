"""CPU-only checks of the rule-based episode selection of comparison videos (no rendering)."""

import pandas as pd

from qguided_rtc.evaluation import comparison_video as cv


def _panel(success, jump):
    ids = [f"libero_goal/0/{k}" for k in range(len(success))]
    return {"ep": pd.DataFrame({"success": success, "boundary_jump_mean": jump}, index=ids)}


def test_smoother_but_failed_needs_a_lost_success_and_the_smaller_boundary_jump(monkeypatch):
    monkeypatch.setattr(cv, "candidates", lambda panels: list(panels[0]["ep"].index))  # no videos on disk in this test
    # episode 0: both succeed; 1: the last panel fails but jumps more; 2: no jump recorded; 3: the last panel fails and is smoother
    first = _panel([True, True, True, True, False], [1.0, 1.0, 1.0, 1.0, 1.0])
    last = _panel([True, False, False, False, False], [0.4, 1.2, float("nan"), 0.4, 0.4])
    assert cv.select([first, last], "smoother_but_failed") == {"libero_goal": "libero_goal/0/3"}
    assert cv.select([first, last], "regression") == {"libero_goal": "libero_goal/0/1"}  # the plain rule ignores the jump
    assert cv.select([last, first], "smoother_but_failed") == {}  # the rule is directed: first panel = the one that succeeded
