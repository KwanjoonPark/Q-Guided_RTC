"""CPU-only checks of the EXP011 gate helpers (guidance weights and RTC term of a recorded episode)."""

import numpy as np
import pandas as pd
import pytest

from qguided_rtc.analysis import rtc_guidance_strength as R

TIMES = np.array([1.0 + k * (-1.0 / 10) for k in range(10)])


def _method(beta, probe=None):
    return {"rtc": {"enabled": True, "max_guidance_weight": beta}, "execution": {"shadow_rtc_betas": probe}}


def _episode(tmp_path, beta, n_chunks=4, corr=1.0, weights=None, probe=None, name="episode.npz"):
    w = np.full((n_chunks, 10), np.nan)
    w[1:] = R.expected_weights(beta, TIMES).astype(np.float32) if weights is None else weights
    t = np.full((n_chunks, 10), np.nan)
    t[1:] = TIMES
    chunks = np.random.default_rng(0).normal(size=(n_chunks, 50, 7)).astype(np.float32)
    arrays = {"chunk_rtc_steps": np.array([0.0] + [10.0] * (n_chunks - 1)), "chunk_rtc_weight_by_step": w, "chunk_rtc_flow_time_by_step": t,
              "chunk_rtc_corr_norm": np.array([0.0] + [corr] * (n_chunks - 1)), "chunks_norm": chunks}  # fmt: skip
    if probe is not None:
        actions = np.full((n_chunks, len(probe), 50, 7), np.nan, np.float32)
        pw, pc = np.full((n_chunks, len(probe), 10), np.nan), np.full((n_chunks, len(probe), 10), np.nan)
        for j, b in enumerate(probe):
            actions[1:, j] = chunks[1:] + (0.0 if b == beta else 0.1 * (j + 1))
            pw[1:, j], pc[1:, j] = R.expected_weights(b, TIMES).astype(np.float32), 0.0 if b == 0 else 1.0
        arrays.update(shadow_rtc_betas=np.array(probe, float), chunk_shadow_rtc_actions=actions, chunk_shadow_rtc_rtc_weight_by_step=pw,
                      chunk_shadow_rtc_rtc_corr_norm_by_step=pc)  # fmt: skip
    np.savez(tmp_path / name, **arrays)
    return pd.Series({"run_dir": str(tmp_path), "trajectory_path": name, "episode_id": "libero_goal/0/0"})


def test_flow_time_weight_and_its_bound():
    assert R.free_weight(1.0) == float("inf") and R.free_weight(0.5) == pytest.approx(2.0) and R.free_weight(0.9) == pytest.approx(82 / 9)
    for beta, at_beta in ((1.0, 10), (3.0, 5), (5.0, 3), (10.0, 1)):
        w = R.expected_weights(beta, TIMES)
        assert int((w == beta).sum()) == at_beta and w.max() == beta and w.min() == min(beta, 2.0)


@pytest.mark.parametrize("beta", [1.0, 3.0, 10.0])
def test_recorded_weights_of_an_episode_are_checked_against_the_bound(tmp_path, beta):
    ok, stats = R.check_strength(_episode(tmp_path, beta), _method(beta))
    assert all(ok.values()) and stats["later_chunks"] == 3 and stats["guided_steps"] == 30
    assert stats["steps_at_beta"] == 3 * {1.0: 10, 3.0: 5, 10.0: 1}[beta]
    scaled = R.expected_weights(5.0, TIMES) * beta / 5.0  # beta as a factor on the weights of beta = 5: not what LeRobot does
    ok, _ = R.check_strength(_episode(tmp_path, beta, weights=scaled, name="scaled.npz"), _method(beta))
    assert not ok["weights"]


def test_beta_zero_arm_must_have_no_rtc_term_and_the_probe_must_contain_the_executed_chunk(tmp_path):
    ok, _ = R.check_strength(_episode(tmp_path, 1e-30, corr=0.0), _method("1e-30"))
    assert all(ok.values())
    ok, _ = R.check_strength(_episode(tmp_path, 1e-30, corr=1e-9, name="leak.npz"), _method("1e-30"))
    assert not ok["rtc_term"]
    probe = [0.0, 1.0, 5.0]
    ok, stats = R.check_strength(_episode(tmp_path, 5.0, probe=probe, name="probe.npz"), _method(5.0, probe))
    assert all(ok.values()) and stats["probed_chunks"] == 3
    ok, _ = R.check_strength(_episode(tmp_path, 5.0, name="no_probe.npz"), _method(5.0, probe))  # the probe was asked for but is not recorded
    assert not ok["probe"]
    ok, _ = R.check_strength(_episode(tmp_path, 1.0, probe=[0.0, 3.0, 1.0], name="own.npz"), _method(1.0, [0.0, 3.0, 1.0]))
    assert ok["probe"]


# ---------------------------------------------------------------------------------------------- full analysis
def test_condition_names_reuse_exp010_for_beta_5_and_naive_async():
    assert R.cond(5.0, 10) == "rtc_s10" and R.cond(1.0, 25) == "rtc_b1_s25" and R.cond(10.0, 10) == "rtc_b10_s10" and R.cond(None, 25) == "naive_s25"
    assert len(R.ORDER) == 10 and R.LABEL["rtc_s25"] == "RTC β=5-S25" and R.LABEL["rtc_b3_s10"] == "RTC β=3-S10" and R.LABEL["naive_s10"] == "Naive-S10"
    assert R.INFO["rtc_b10_s25"] == {"exec": "rtc", "beta": 10.0, "horizon": 25} and np.isnan(R.INFO["naive_s10"]["beta"])


def test_comparison_families_and_missing_conditions():
    fam = R.comparisons(R.ORDER)
    assert fam["beta_vs_5"][:3] == [("rtc_s10", "rtc_b1_s10"), ("rtc_s10", "rtc_b3_s10"), ("rtc_s10", "rtc_b10_s10")] and len(fam["beta_vs_5"]) == 6
    assert ("rtc_b1_s25", "rtc_b10_s25") in fam["beta_other"] and len(fam["beta_other"]) == 6
    assert len(fam["naive_reference"]) == 8 and ("naive_s10", "rtc_s10") in fam["naive_reference"]
    assert fam["horizon"] == [("naive_s25", "naive_s10"), ("rtc_b1_s25", "rtc_b1_s10"), ("rtc_b3_s25", "rtc_b3_s10"), ("rtc_s25", "rtc_s10"), ("rtc_b10_s25", "rtc_b10_s10")]
    part = R.comparisons(["rtc_s10", "rtc_s25", "rtc_b1_s10"])
    assert part == {"beta_vs_5": [("rtc_s10", "rtc_b1_s10")], "beta_other": [], "naive_reference": [], "horizon": [("rtc_s25", "rtc_s10")]}


def _episodes(rates: dict[str, list[float]], n: int = 10) -> pd.DataFrame:
    """Per method a success rate per task (four tasks of one suite), as n episodes per task."""
    rows = []
    for method, per_task in rates.items():
        for task_id, rate in enumerate(per_task):
            rows += [{"method": method, "suite": "libero_goal", "task_id": task_id, "episode_index": k, "episode_id": f"libero_goal/{task_id}/{k}",
                      "success": k < round(rate * n), "boundary_jump_mean": 1.0 if "b1_" in method else 0.4} for k in range(n)]  # fmt: skip
    return pd.DataFrame(rows)


def test_horizon_effect_and_its_interaction_with_beta_5():
    ep = _episodes({"rtc_s10": [0.5, 0.5, 0.5, 0.5], "rtc_s25": [0.5, 0.5, 0.5, 0.5], "rtc_b1_s10": [1.0, 0.8, 0.6, 0.4], "rtc_b1_s25": [0.5, 0.5, 0.5, 0.5],
                    "naive_s10": [0.2, 0.2, 0.2, 0.2], "naive_s25": [0.4, 0.4, 0.4, 0.4]})  # fmt: skip
    t = R.horizon_effect(ep, sorted(set(ep["method"]))).set_index("condition")
    assert t.loc["RTC β=5", "delta_pts"] == pytest.approx(0.0) and "interaction_pts" in t and np.isnan(t.loc["RTC β=5", "interaction_pts"])
    b1 = t.loc["RTC β=1"]
    assert b1["delta_pts"] == pytest.approx(20.0) == pytest.approx(b1["interaction_pts"]) and b1["tasks"] == 4
    assert b1["delta_ci_low"] <= 20.0 <= b1["delta_ci_high"] and b1["delta_ci_low"] >= -10.0 - 1e-9 and b1["delta_ci_high"] <= 50.0 + 1e-9
    assert t.loc["Naive async", "delta_pts"] == pytest.approx(-20.0) == pytest.approx(t.loc["Naive async", "delta_ci_high"])  # every task -20: no spread


def test_transition_counts_tell_which_beta_alone_solves_an_episode():
    ep = _episodes({"rtc_b1_s10": [1.0, 1.0, 0.0, 0.0], "rtc_b10_s10": [1.0, 0.0, 1.0, 0.0]}, n=5)
    tr = R.transitions(ep, ["rtc_b1_s10", "rtc_b10_s10"])
    c = R.transition_counts(tr)
    row = c[(c["horizon"] == 10) & (c["low_beta"] == 1.0) & (c["high_beta"] == 10.0) & (c["scope"] == "all")].iloc[0]
    assert (row["both"], row["only_low_beta"], row["only_high_beta"], row["neither"]) == (5, 5, 5, 5)
    assert row["only_low_beta_and_high_beta_smoother"] == 5  # beta 10 has the smaller jump in every episode of this table
    assert len(c[c["horizon"] == 25]) == 0


def test_chunk_table_splits_a_chunk_into_the_three_rtc_regions(tmp_path):
    n_chunks, H = 3, R.H
    chunks = np.zeros((n_chunks, H, 7), np.float32)
    chunks[1, :20, 0], chunks[1, 20:40, 0] = 1.0, 2.0  # against the plan it replaces (zeros): 1 on the frozen, 2 on the intermediate indices
    source = np.array([0] * 30 + [1] * 25)  # chunk 1 runs from its index 20 (delay 20) to 44; chunk 2 is never started
    index = np.array([*range(30), *range(20, 45)])
    executed = np.zeros((55, 7), np.float32)
    executed[30:, 0] = chunks[1, 20:45, 0]
    disp = np.zeros((n_chunks, H))
    disp[1, :20], disp[1, 20:40] = 3.0, 1.0
    weights = np.full((n_chunks, 10), np.nan)
    weights[1:] = R.expected_weights(3.0, TIMES).astype(np.float32)
    nan3 = np.array([np.nan, 0.0, 0.0])
    np.savez(tmp_path / "episode.npz", executed_source_chunk=source, executed_chunk_index=index, executed_actions_norm=executed, chunks_norm=chunks,
             chunk_request_step=np.array([0.0, 10.0, 35.0]), chunk_request_index=np.array([np.nan, 10.0, 25.0]), chunk_d_actual=np.array([20.0, 20.0, 30.0]),
             chunk_d_est=np.array([np.nan, 20.0, 30.0]), chunk_prefix_len=np.array([np.nan, 40.0, 25.0]), chunk_latency_ms=np.full(3, 990.0),
             chunk_rtc_corr_norm=nan3 + 5.0, chunk_rtc_velocity_ratio=nan3 + 0.5, chunk_rtc_disp_by_index=disp, chunk_rtc_weight_by_step=weights,
             chunk_rtc_flow_time_by_step=np.tile(TIMES, (n_chunks, 1)), chunk_rtc_corr_norm_by_step=np.ones((n_chunks, 10)),
             chunk_velocity_norm_by_step=np.full((n_chunks, 10), 2.0))  # fmt: skip
    ep = pd.DataFrame([{"method": "rtc_b3_s10", "suite": "libero_goal", "task_id": 0, "episode_id": "libero_goal/0/0", "run_dir": str(tmp_path),
                        "trajectory_path": "episode.npz"}])  # fmt: skip
    table, steps = R.chunk_table(ep, {"rtc_b3_s10": 3.0})
    c1, c2 = table[table["chunk"] == 1].iloc[0], table[table["chunk"] == 2].iloc[0]
    assert (c1["frozen_len"], c1["intermediate_len"], c1["new_len"]) == (20, 20, 10)
    assert (c1["executed"], c1["executed_frozen"], c1["executed_intermediate"], c1["executed_new"]) == (25, 0, 20, 5)
    assert c1["frozen_error"] == pytest.approx(1.0) and c1["intermediate_error"] == pytest.approx(2.0) == pytest.approx(c1["executed_overlap_error"])
    assert c1["boundary_jump"] == pytest.approx(2.0) == pytest.approx(c1["boundary_jump_arm"])  # the first executed action of chunk 1 against the last of chunk 0
    assert (c1["disp_frozen"], c1["disp_intermediate"], c1["disp_new"]) == (3.0, 1.0, 0.0) and c1["disp_executed"] == pytest.approx(20 / 25)
    assert c1["steps_at_beta"] == 5 and bool(c1["started"]) and bool(c1["last_started"])
    assert (c2["frozen_len"], c2["intermediate_len"], c2["new_len"]) == (25, 0, 25) and not c2["started"]  # d_est capped by the prefix of 25
    assert steps["rtc_b3_s10"]["rtc_weight_by_step"].shape == (2, 10)


def test_job_latency_table_compares_each_job_with_the_beta_5_job_of_its_suite(tmp_path):
    def job(method, latencies, successes, stamp):
        run = tmp_path / method / f"run_{stamp}_main_abc123"
        ep = pd.DataFrame({"method": method, "suite": "libero_10", "success": [k < successes for k in range(2)], "run_dir": str(run)})
        chunks = pd.DataFrame({"method": method, "suite": "libero_10", "first": [True] + [False] * len(latencies), "latency_ms": [5000.0, *latencies],
                               "d_actual": [100.0, *np.ceil(np.asarray(latencies) / 50.0)], "d_est": 20.0})  # fmt: skip
        return ep, chunks

    parts = [job("rtc_s25", [960.0, 980.0, 1000.0, 1020.0], 1, "20261202-020240"), job("rtc_b1_s25", [1010.0, 1030.0, 1050.0, 1070.0], 0, "20261203-205409"),
             job("naive_s25", [860.0, 880.0], 2, "20261202-150222")]  # fmt: skip
    ep, chunks = (pd.concat([p[k] for p in parts], ignore_index=True) for k in (0, 1))
    t = R.job_latency_table(ep, chunks, ["naive_s25", "rtc_b1_s25", "rtc_s25"]).set_index("method")
    shares = ["delay_le19_share", "delay_20_share", "delay_21_share", "delay_ge22_share"]
    assert t.loc["rtc_s25", "latency_median_ms"] == 990.0 and t.loc["rtc_b1_s25", "latency_median_ms"] == 1040.0  # without the first chunk
    assert t.loc["rtc_b1_s25", "latency_median_vs_beta5_ms"] == 50.0 and t.loc["rtc_s25", "latency_median_vs_beta5_ms"] == 0.0
    assert t.loc["rtc_b1_s25", "delay_steps_mean_vs_beta5"] == pytest.approx(1.0)
    assert np.isnan(t.loc["naive_s25", "latency_median_vs_beta5_ms"]) and np.isnan(t.loc["naive_s25", "deadline_miss_rate"])
    assert t.loc["rtc_s25", shares].tolist() == [0.0, 0.75, 0.25, 0.0] and t.loc["rtc_b1_s25", shares].tolist() == [0.0, 0.0, 0.75, 0.25]
    assert t.loc["rtc_s25", "deadline_miss_rate"] == 0.25 and t.loc["rtc_b1_s25", "deadline_miss_rate"] == 1.0  # d_actual > d_est = 20
    assert t.loc["rtc_b1_s25", "started"] == "2026-12-03 20:54" and t.loc["rtc_b1_s25", "runs"] == 1
    assert (t.loc["naive_s25", "successes"], t.loc["rtc_s25", "successes"], t.loc["rtc_b1_s25", "successes"]) == (2, 1, 0)
    assert t.loc["rtc_b1_s25", "successes_vs_beta5"] == -1.0 and np.isnan(t.loc["naive_s25", "successes_vs_beta5"])
    assert R.job_latency_association(t.reset_index()) == {"jobs": 1}  # a correlation needs at least four jobs


def test_job_latency_association_is_the_rank_correlation_of_delay_and_success_differences():
    jobs = pd.DataFrame({"exec": "rtc", "beta": [5.0, 1.0, 1.0, 3.0, 3.0, 10.0], "latency_median_vs_beta5_ms": [0.0, 10.0, -5.0, 20.0, 30.0, -8.0],
                         "delay_steps_mean_vs_beta5": [0.0, 0.2, -0.1, 0.4, 0.6, -0.2], "successes_vs_beta5": [0.0, -1.0, 2.0, -3.0, -5.0, 4.0]})  # fmt: skip
    a = R.job_latency_association(jobs)
    assert a["jobs"] == 5 and a["slower_than_beta5_job"] == 3  # the beta = 5 job itself is left out
    assert a["spearman_rho"] == pytest.approx(-1.0) and a["delay_diff_max"] == pytest.approx(0.6)


def test_failure_end_table_measures_the_action_variation_at_the_end_of_failed_episodes(tmp_path):
    rng = np.random.default_rng(0)
    steady, moving = np.full((120, 7), 0.5), rng.normal(0.0, 1.0, (120, 7))
    source = np.r_[np.full(10, -1), np.zeros(110, dtype=int)]  # ten hold steps, left out of the window
    rows = []
    for name, actions, success in (("steady", steady, False), ("moving", moving, False), ("solved", moving, True)):
        np.savez(tmp_path / f"{name}.npz", executed_actions_norm=actions, executed_source_chunk=source)
        rows.append({"method": "rtc_b10_s10", "suite": "libero_10", "success": success, "run_dir": str(tmp_path), "trajectory_path": f"{name}.npz"})
    t = R.failure_end_table(pd.DataFrame(rows), ["rtc_b10_s10"]).set_index("scope")
    assert list(t.index) == ["all", "libero_10"] and t.loc["all", "failed_episodes"] == 2  # the solved episode is not counted
    assert t.loc["all", "low_variation_share"] == 0.5 and t.loc["all", "end_action_std_q25"] < 0.2 < t.loc["all", "end_action_std_q75"]
