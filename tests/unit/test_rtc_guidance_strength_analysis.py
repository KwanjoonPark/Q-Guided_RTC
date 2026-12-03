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
