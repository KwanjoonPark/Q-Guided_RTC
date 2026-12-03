"""EXP010 analysis: Phase C condition names, comparison families, window-aware chunk table and utilization (CPU, no model)."""

import numpy as np
import pandas as pd
import pytest

from qguided_rtc.analysis import guided_realtime_evaluation as G


def test_phase_c_conditions_are_rtc_only_and_labelled():
    assert G.INFO["rtc_qgf_da_s10"] == {"exec": "rtc", "guide": "qgf_da", "horizon": 10}
    assert G.INFO["rtc_agf_m4_hm_s25"] == {"exec": "rtc", "guide": "agf_m4_hm", "horizon": 25}
    assert G.LABEL["rtc_qgf_da_s25"] == "RTC + QGF (delay-aligned)-S25"
    assert G.LABEL["rtc_agf_m4_hm_s10"] == "RTC + AGF M=4 (mask only)-S10"
    assert G.BASE_GUIDE["agf_m4_da"] == "agf_m4" and G.BASE_GUIDE["qgf_hm"] == "qgf"
    assert not any(m.startswith(("ds_", "naive_", "sync_")) and ("_da_" in m or "_hm_" in m) for m in G.INFO)
    for g in G.VARIANT_GUIDES:  # every plotting table knows the variant keys
        assert g in G.GUIDE_COLOR and g in G.GUIDE_MARKER and g in G.GUIDE_STYLE and g in G.GUIDE_LABEL


def test_hard_mask_family_compares_rtc_and_the_simple_sum_with_each_variant():
    methods = ["rtc_s10", "rtc_qgf_s10", "rtc_agf_m4_s10", "rtc_qgf_da_s10", "rtc_agf_m4_da_s10", "rtc_s25", "rtc_qgf_da_s25"]
    fam = G.comparisons(methods)
    assert fam["hard_mask"] == [("rtc_s10", "rtc_qgf_da_s10"), ("rtc_qgf_s10", "rtc_qgf_da_s10"), ("rtc_s10", "rtc_agf_m4_da_s10"),
                                ("rtc_agf_m4_s10", "rtc_agf_m4_da_s10"), ("rtc_qgf_da_s10", "rtc_agf_m4_da_s10"), ("rtc_s25", "rtc_qgf_da_s25")]  # fmt: skip
    assert ("rtc_qgf_da_s10", "rtc_qgf_da_s25") in fam["horizon"]
    assert fam["combined"] == []  # naive + guidance does not exist: no pair is invented


def _trajectory(tmp_path, name, window_start, value_disp, executed):
    """Two chunks: the first runs from index 0; the second is executed on `executed`, guided on window_start + (value_disp > 0)."""
    n0 = 12
    src = np.r_[np.zeros(n0, int), np.ones(len(executed), int)]
    idx = np.r_[np.arange(n0), np.asarray(executed, int)]
    nan2 = np.array([np.nan, np.nan])
    path = tmp_path / name
    np.savez(path, executed_source_chunk=src, executed_chunk_index=idx, chunk_request_step=np.array([0.0, 2.0]), chunk_latency_ms=np.array([900.0, 950.0]),
             chunk_d_actual=np.array([18.0, 22.0]), chunk_d_est=np.array([np.nan, 20.0]), chunk_start_index=np.array([0.0, float(executed[0]) if len(executed) else np.nan]),
             chunk_prefix_len=np.array([np.nan, 40.0]), chunk_value_window_start=np.array([0.0, float(window_start)]),
             chunk_value_disp_by_index=np.stack([np.full(10, 0.1), np.asarray(value_disp, float)]), chunk_net_disp_by_index=np.full((2, 10), 0.2),
             chunk_rtc_disp_by_index=np.stack([np.zeros(50), np.arange(50, dtype=float)]), chunk_q_tweedie_first=nan2, chunk_q_tweedie_last=nan2)  # fmt: skip
    return path.name


def _chunks(tmp_path, method, **kw):
    ep = pd.DataFrame([{"method": method, "suite": "libero_goal", "task_id": 0, "episode_id": "libero_goal/0/0", "run_dir": str(tmp_path),
                        "trajectory_path": _trajectory(tmp_path, f"{method}.npz", **kw)}])  # fmt: skip
    return G.chunk_table(ep)


def test_chunk_table_counts_guided_actions_on_the_delay_aligned_window(tmp_path):
    c = _chunks(tmp_path, "rtc_qgf_da_s10", window_start=20, value_disp=np.arange(1, 11) / 10, executed=range(22, 45))
    first, later = c.iloc[0], c.iloc[1]
    assert (first["guided_generated"], first["guided_executed"], first["executed_region"]) == (10, 10, 10)
    assert (later["guided_generated"], later["guided_executed"], later["executed_region"]) == (10, 8, 8)  # indices 22-29 of the window 20-29
    assert later["value_disp_executed"] == pytest.approx(sum(range(3, 11)) / 10)  # window positions 2-9
    assert later["rtc_disp_region"] == pytest.approx(sum(range(20, 30)))  # RTC displacement on the window, not on indices 0-9
    assert bool(later["started"]) and not bool(later["after_last_executed"])


def test_chunk_table_fixed_window_is_skipped_by_a_late_chunk_and_a_full_mask_leaves_no_guided_action(tmp_path):
    simple = _chunks(tmp_path, "rtc_qgf_s10", window_start=0, value_disp=np.full(10, 0.3), executed=range(22, 45)).iloc[1]
    assert (simple["guided_generated"], simple["guided_executed"], simple["value_disp_executed"]) == (10, 0, 0.0)
    masked = _chunks(tmp_path, "rtc_qgf_hm_s10", window_start=0, value_disp=np.zeros(10), executed=range(22, 45)).iloc[1]
    assert (masked["guided_generated"], masked["guided_executed"]) == (0, 0)


def test_alignment_and_delay_error_tables_report_utilization(tmp_path):
    c = _chunks(tmp_path, "rtc_qgf_da_s10", window_start=20, value_disp=np.arange(1, 11) / 10, executed=range(22, 45))
    for key in ("exec", "guide", "horizon"):
        assert c[key].iloc[0] == G.INFO["rtc_qgf_da_s10"][key]
    a = G.alignment_table(c, pd.DataFrame(), ["rtc_qgf_da_s10"]).set_index("part")
    assert a.loc["first chunk", "guided_actions_executed_share"] == 1.0
    assert a.loc["later chunks", "guided_actions_executed_share"] == pytest.approx(0.8)
    assert a.loc["later chunks", "value_disp_skipped_share"] == pytest.approx(0.3 / 5.5)
    assert a.loc["later chunks", "window_start_mean"] == 20
    summary, bins = G.delay_estimate_tables(c, ["rtc_qgf_da_s10"])
    assert summary.iloc[0]["error_mean"] == 2 and summary.iloc[0]["late_share"] == 1.0
    hit = bins.set_index("error_bin")
    assert hit.loc["+2", "chunks"] == 1 and hit.loc["+2", "guided_actions_executed_share"] == pytest.approx(0.8)
    assert hit.loc["0", "chunks"] == 0


def test_phase_b_expects_all_twelve_arms_again():
    from qguided_rtc.evaluation.sweep import arm_names

    config = G.cfg("exp010_phase_b")
    assert not config["sweep"].get("not_run")  # the eight arms dropped on 2026-12-02 were restored (D57)
    assert len(arm_names(config)) == 12
    assert {G.INFO[a]["exec"] for a in arm_names(config)} == {"ds", "naive", "rtc"}


def test_first_chunk_table_separates_observation_noise_from_a_changed_first_chunk():
    def rows(method, obs, chunk, run):
        return [{"method": method, "episode_id": f"libero_goal/0/{i}", "init_obs_fingerprint": o, "first_chunk_fingerprint": c, "run_dir": run}
                for i, (o, c) in enumerate(zip(obs, chunk, strict=True))]

    # rtc_qgf_s10: one episode with another rendered observation (and therefore another chunk); rtc_qgf_da_s25: a changed chunk on an identical observation
    ep = pd.DataFrame(rows("naive_s10", "abc", "klm", "r1") + rows("ds_qgf_s10", "abc", "xyz", "r1") + rows("rtc_qgf_s10", "abC", "xyZ", "r2")
                      + rows("rtc_qgf_da_s25", "abc", "xyQ", "r3"))  # fmt: skip
    runs = {"r1": {"commit": "1111111aaaa"}, "r2": {"commit": "2222222bbbb"}, "r3": {"commit": "3333333cccc"}}
    t = G.first_chunk_table(ep, ["naive_s10", "ds_qgf_s10", "rtc_qgf_s10", "rtc_qgf_da_s25"], runs).set_index("method")
    assert list(t.index) == ["rtc_qgf_s10", "rtc_qgf_da_s25"]  # Vanilla has a single condition: nothing to compare
    assert set(t["reference"]) == {"ds_qgf_s10"}
    a, b = t.loc["rtc_qgf_s10"], t.loc["rtc_qgf_da_s25"]
    assert (a["episodes"], a["initial_observation_identical"], a["first_chunk_identical"], a["first_chunk_differs_same_observation"]) == (3, 2, 2, 0)
    assert (b["initial_observation_identical"], b["first_chunk_identical"], b["first_chunk_differs_same_observation"]) == (3, 2, 1)
    assert (a["commits_reference"], a["commits"]) == ("1111111", "2222222")


def test_p_values_below_one_in_a_thousand_are_not_printed_as_zero():
    assert G._p(0.0004) == "< 0.001"
    assert G._p(0.0314) == "0.031"
