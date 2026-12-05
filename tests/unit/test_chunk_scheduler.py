"""CPU-only checks of the chunk scheduler (action-buffer alignment, schedules, delays) with a fake policy.

The fake policy returns chunks whose dimension 0 holds the *absolute env step* each action is planned for
(request step + index). A correctly aligned asynchronous controller therefore executes value t at step t.
"""

import numpy as np
import pytest
import torch

from qguided_rtc.execution import chunk_scheduler as cs

H = 50


class FakePolicy(torch.nn.Module):
    def __init__(self, clock=None, latency_s=0.0):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))
        self.calls, self.clock, self.latency_s = [], clock, latency_s

    def predict_action_chunk(self, batch, **kwargs):
        t = batch["t"]
        self.calls.append({"t": t, **{k: (v.clone() if torch.is_tensor(v) else v) for k, v in kwargs.items()}})
        if self.clock is not None:
            self.clock["now"] += self.latency_s
        chunk = torch.zeros(1, H, 7)
        chunk[0, :, 0] = t + torch.arange(H, dtype=torch.float32)
        chunk[0, :, 6] = 0.5
        return chunk


def run(cfg, n_steps, policy=None):
    sched = cs.ChunkScheduler(cfg, chunk_size=H)
    sched.set_action_stats(torch.zeros(7), torch.ones(7))
    policy = policy or FakePolicy()
    sched.start_episode()
    out = [float(sched.select_action(policy, {"t": t})[0, 0]) for t in range(n_steps)]
    summary = sched.end_episode(n_steps, None, None)
    return np.array(out), np.array(sched.episode["source"]), policy, summary


@pytest.mark.parametrize("mode", ["naive_async", "rtc"])
@pytest.mark.parametrize("d", [0, 5, 10, 25])
def test_async_execution_is_time_aligned(mode, d):
    s = 25
    executed, source, policy, summary = run(cs.ExecutionConfig(mode=mode, horizon=s, delay=d), 200)
    assert np.array_equal(executed, np.arange(200)), "executed action must be the one planned for this step"
    assert [c["t"] for c in policy.calls] == list(range(0, 200, s)) == cs.expected_request_steps(
        cs.ExecutionConfig(mode=mode, horizon=s, delay=d), 200)  # fmt: skip
    assert summary["request_steps_ok"] and summary["hold_steps"] == 0 and summary["underflow_steps"] == 0
    assert summary["obs_to_action_latency_steps"] == d
    if mode == "rtc":
        for call in policy.calls[1:]:  # prefix = unexecuted rest of the current chunk, aligned to the new chunk
            prefix = call["prev_chunk_left_over"][0]
            assert prefix.shape == (H - s, 7)
            assert torch.equal(prefix[:, 0], call["t"] + torch.arange(H - s, dtype=torch.float32))
            assert call["inference_delay"] == d and call["execution_horizon"] == H - s
        assert "prev_chunk_left_over" not in policy.calls[0]
    else:
        assert all("prev_chunk_left_over" not in c for c in policy.calls)


def test_naive_async_with_zero_delay_equals_sync():
    a = run(cs.ExecutionConfig(mode="sync", horizon=25), 160)
    b = run(cs.ExecutionConfig(mode="naive_async", horizon=25, delay=0), 160)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_delayed_sync_holds_for_d_steps_and_restarts_chunks_at_index_0():
    s, d, n = 25, 10, 140
    cfg = cs.ExecutionConfig(mode="delayed_sync", horizon=s, delay=d)
    executed, source, policy, summary = run(cfg, n)
    requests = [c["t"] for c in policy.calls]
    assert requests == cs.expected_request_steps(cfg, n) == [0, 25, 60, 95, 130]
    for r in requests[1:]:
        assert (source[r:min(r + d, n)] == -1).all()  # holds while "inferring"
        if r + d < n:
            assert source[r + d] >= 0
            assert executed[r + d] == r  # new chunk from index 0: planned for the request step (robot did not move)
    assert summary["hold_steps"] == sum(min(d, n - r) for r in requests[1:])
    hold = executed[source == -1]
    assert np.allclose(hold, 0.0)  # zero end-effector delta (stats mean 0 / std 1 here)


def test_measured_delay_deadline_miss_and_underflow(monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(cs.time, "perf_counter", lambda: clock["now"])
    cfg = cs.ExecutionConfig(mode="rtc", horizon=25, delay=0, delay_source="measured", initial_delay=4)
    policy = FakePolicy(clock=clock, latency_s=1.4)  # 1.4 s -> d = 28 steps > H - s = 25 -> underflow
    executed, source, policy, summary = run(cfg, 120, policy)
    assert summary["delay_actual_max"] == 28 and summary["deadline_misses"] >= 1
    assert summary["underflow_steps"] > 0 and (source == -1).sum() == summary["underflow_steps"]
    assert policy.calls[1]["inference_delay"] == 4  # first guided chunk uses the initial estimate


def test_invalid_horizon_delay_combinations_are_rejected():
    with pytest.raises(ValueError):
        cs.ExecutionConfig(mode="rtc", horizon=10, delay=H).validate(H)  # a chunk starts at its index d: d < H
    with pytest.raises(ValueError):
        cs.ExecutionConfig(mode="sync", horizon=25, delay=5).validate(H)
    cs.ExecutionConfig(mode="rtc", horizon=10, delay=15).validate(H)  # d > s: late chunks (EXP010)
    cs.ExecutionConfig(mode="naive_async", horizon=40, delay=15).validate(H)  # d > H - s: underflow


@pytest.mark.parametrize("mode", ["naive_async", "rtc"])
def test_fixed_late_chunks_replan_every_d_steps_and_stay_time_aligned(mode):
    cfg = cs.ExecutionConfig(mode=mode, horizon=10, delay=18, first_chunk_delay=True)  # d > s, max(s, d) + d <= H
    executed, source, policy, summary = run(cfg, 150)
    assert [c["t"] for c in policy.calls] == [0, 28, *range(46, 150, 18)] and summary["request_steps_ok"]
    assert (source[:18] == -1).all() and summary["first_chunk_hold_steps"] == 18 and summary["underflow_steps"] == 0
    assert np.array_equal(executed[18:46], np.arange(28))  # first chunk from index 0: executed until the second arrives
    assert np.array_equal(executed[46:], np.arange(46, 150))  # later chunks from their index d: time-aligned
    assert summary["late_chunks"] == len(policy.calls) - 1 and summary["deadline_misses"] == 0
    if mode == "rtc":  # prefix = the rest of the current chunk; the estimate is the fixed delay
        assert policy.calls[1]["prev_chunk_left_over"].shape[1] == H - 10 and policy.calls[2]["prev_chunk_left_over"].shape[1] == H - 18
        assert policy.calls[2]["inference_delay"] == 18 == policy.calls[1]["inference_delay"]


def test_fixed_delay_beyond_the_rest_of_the_chunk_underflows_on_every_chunk():
    cfg = cs.ExecutionConfig(mode="rtc", horizon=25, delay=27, first_chunk_delay=True)  # s + d = 52 > H
    executed, source, policy, summary = run(cfg, 27 + 52 + 54)
    assert [c["t"] for c in policy.calls] == [0, 52, 79, 106]  # request at index 25, then at every release (d > s)
    assert (source[77:79] == -1).all() and (source[102:106] == -1).all()  # chunk 0 ends 2 steps early, later chunks 4 (23 actions left)
    assert summary["underflow_steps"] == 2 + 4 + 4
    assert executed[79] == 79 and policy.calls[2]["inference_delay"] == H - 27  # d_est is capped by the prefix that is left


class FakeProcessor:
    """Stands in for GuidedRTCProcessor: one unit of value displacement on each of the 10 guided chunk indices.

    `aligned`: the window of a later chunk starts at the delay the scheduler passed as estimate (delay-aligned window)."""

    denoiser_calls = vjp_calls = 0

    def __init__(self, aligned: bool = False):
        self.aligned, self.policy = aligned, None

    def begin_chunk(self):
        pass

    def end_chunk(self):
        start = int(self.policy.calls[-1].get("inference_delay", 0)) if self.aligned else 0
        return {"steps": 10, "rtc_steps": 0, "rtc_corr_norm": 0.0, "rtc_corr_norm_region": 0.0, "value_corr_norm": 1.0,
                "value_corr_outside_max": 0.0, "rtc_velocity_ratio": 0.0, "rtc_velocity_ratio_region": 0.0,
                "value_velocity_ratio_region": 0.1, "rtc_value_cosine": np.nan, "rtc_value_cosine_min": np.nan, "disp_cosine": np.nan,
                "value_window_start": start, "frozen_indices": start, "value_skipped_steps": 0, "value_corr_norm_premask": 1.0,
                "value_corr_norm_applied": 1.0, "value_frozen_max": 0.0,
                "rtc_disp_by_index": np.zeros(H), "value_disp_by_index": np.arange(1.0, 11.0), "net_disp_by_index": np.arange(1.0, 11.0),
                "rtc_corr_norm_by_step": np.zeros(10), "velocity_norm_by_step": np.ones(10), "rtc_flow_time_by_step": np.array([]),
                "rtc_weight_by_step": np.array([])}


def _run_with_processor(cfg, n_steps, tmp_path=None, aligned=False):
    sched = cs.ChunkScheduler(cfg, chunk_size=H)
    sched.set_action_stats(torch.zeros(7), torch.ones(7))
    sched.rtc_processor = FakeProcessor(aligned)
    policy = sched.rtc_processor.policy = FakePolicy()
    sched.start_episode()
    for t in range(n_steps):
        sched.select_action(policy, {"t": t})
    path = None if tmp_path is None else tmp_path / "episode.npz"
    return sched.end_episode(n_steps, None, path), path


def test_guided_region_is_fully_executed_by_synchronous_chunks(tmp_path):
    summary, path = _run_with_processor(cs.ExecutionConfig(mode="delayed_sync", horizon=10, delay=18, first_chunk_delay=True), 28 * 4, tmp_path)
    assert summary["guided_region_generated"] == 40 and summary["guided_region_executed"] == 40
    assert summary["value_disp_executed_fraction"] == 1.0 == summary["value_disp_executed_fraction_later"]
    z = np.load(path, allow_pickle=True)
    assert z["chunk_value_disp_by_index"].shape == (4, 10) and z["chunk_rtc_disp_by_index"].shape == (4, H)
    assert np.isnan(z["chunk_prefix_len"]).all()


def test_guided_region_of_late_asynchronous_chunks_is_skipped():
    cfg = cs.ExecutionConfig(mode="naive_async", horizon=10, delay=18, first_chunk_delay=True)
    summary, _ = _run_with_processor(cfg, 18 + 28 + 18 * 3)  # chunks requested at 0, 28, 46, 64, 82: the last one never starts
    assert summary["guided_region_generated"] == 50 and summary["guided_region_executed"] == 10  # only the first chunk's indices 0-9
    assert summary["guided_region_generated_later"] == 40 and summary["guided_region_executed_later"] == 0
    assert summary["value_disp_executed_fraction"] == pytest.approx(1 / 5) and summary["value_disp_executed_fraction_later"] == 0.0


def test_partly_executed_guided_region_counts_the_displacement_on_executed_indices():
    cfg = cs.ExecutionConfig(mode="naive_async", horizon=25, delay=6, first_chunk_delay=True)  # later chunks start at index 6
    summary, _ = _run_with_processor(cfg, 6 + 25 + 6 + 19)  # two chunks: indices 0-30, then 6-24 of the second
    assert summary["guided_region_executed_later"] == 4 and summary["guided_region_generated_later"] == 10
    assert summary["value_disp_executed_fraction_later"] == pytest.approx((7 + 8 + 9 + 10) / 55)


class NoisyPolicy(FakePolicy):
    """Chunk = global-RNG noise + the guidance weight (so a guidance at weight 0 returns the noise alone)."""

    def __init__(self, guidance):
        super().__init__()
        self.guidance = guidance

    def predict_action_chunk(self, batch, **kwargs):
        self.calls.append({"t": batch["t"]})
        return torch.randn(1, H, 7) + self.guidance.weight


def test_shadow_sample_uses_the_same_noise_and_leaves_rng_and_counters_untouched():
    def rollout(shadow):
        torch.manual_seed(7)
        sched = cs.ChunkScheduler(cs.ExecutionConfig(mode="sync", horizon=10, shadow_unguided=shadow), chunk_size=H)
        sched.set_action_stats(torch.zeros(7), torch.ones(7))
        sched.guidance = FakeGuidance()
        sched.guidance.critic_calls = 0
        policy = NoisyPolicy(sched.guidance)
        sched.start_episode()
        actions = torch.cat([sched.select_action(policy, {"t": t}) for t in range(30)])
        return actions, sched, policy

    plain, _, policy_plain = rollout(False)
    probed, sched, policy = rollout(True)
    assert torch.equal(plain, probed) and sched.guidance.weight == 1.0  # executed actions and the weight are unchanged
    assert len(policy.calls) == 2 * len(policy_plain.calls) == 6
    for chunk in sched.episode["chunks"]:
        np.testing.assert_allclose(chunk["actions"] - chunk["shadow"], 1.0, atol=1e-6)  # same noise, guidance weight 0


class FakeGuidance:
    weight, nonfinite_grads, h = 1.0, 0, 25

    def __init__(self):
        self.modes = []

    def begin_chunk(self, batch):
        self.modes.append(torch.is_inference_mode_enabled())

    def end_chunk(self):
        return {"guided_steps": 10, "critic_ms": 1.0, "q_grad_norm": 1.0, "base_velocity_norm": 2.0,
                "guidance_norm": 2.0, "q_tweedie_first": 0.1, "q_tweedie_last": 0.3, "committed_grad_fraction": 0.0}

    def score(self, batch, actions, starts=(0,)):
        return {f"q{s}": float(actions[s, 0]) for s in starts} | {f"q{s}_std": 0.0 for s in starts}


def test_first_chunk_noise_seed_recording_and_guidance_context(tmp_path):
    cfg = cs.ExecutionConfig(mode="sync", horizon=25, first_chunk_noise_seed=7)
    sched = cs.ChunkScheduler(cfg, chunk_size=H)
    sched.set_action_stats(torch.zeros(7), torch.ones(7))
    sched.record_observations = True
    sched.guidance = sched.scorer = FakeGuidance()
    policy = FakePolicy()
    policy.config = type("C", (), {"max_action_dim": 32})()
    sched.start_episode()
    with torch.inference_mode():  # like LeRobot's rollout: guidance must leave inference mode
        for t in range(60):
            batch = {"t": t, "observation.images.camera1": torch.full((1, 3, 4, 4), 0.5),
                     "observation.images.camera2": torch.zeros(1, 3, 4, 4), "observation.state": torch.ones(1, 8)}
            sched.select_action(policy, batch)
    summary = sched.end_episode(60, None, tmp_path / "ep.npz")
    assert "noise" in policy.calls[0] and all("noise" not in c for c in policy.calls[1:])
    assert sched.guidance.modes == [False, False, False]
    z = np.load(tmp_path / "ep.npz")
    assert z["obs_images"].shape == (3, 2, 4, 4, 3) and z["obs_images"].dtype == np.uint8
    assert int(z["obs_images"][0, 0, 0, 0, 0]) == 128 and float(z["obs_state"][0, 0]) == 1.0
    assert summary["critic_calls"] == 30 and summary["q_first_chunk"] == 0.0 and summary["q_tweedie_gain_mean"] > 0
    assert z["chunk_q"].tolist() == [0.0, 25.0, 50.0]


def test_measured_delayed_sync_holds_for_every_chunk_including_the_first(monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(cs.time, "perf_counter", lambda: clock["now"])
    cfg = cs.ExecutionConfig(mode="delayed_sync", horizon=25, delay=0, delay_source="measured", first_chunk_delay=True)
    policy = FakePolicy(clock=clock, latency_s=0.512)  # 512 ms -> ceil(10.24) = 11 hold steps per chunk
    executed, source, policy, summary = run(cfg, 120, policy)
    requests = [c["t"] for c in policy.calls]
    assert requests == [0, 36, 72, 108]  # request -> 11 holds -> 25 actions -> next request
    holds = np.flatnonzero(source == -1).tolist()
    assert holds[:11] == list(range(11)) and (source[11:36] >= 0).all()  # the first inference wait is held too
    assert summary["hold_steps"] == 11 + 11 + 11 + min(11, 120 - 108) and summary["underflow_steps"] == 0
    for r, rel in ((0, 11), (36, 47), (72, 83)):  # new chunk from index 0 = planned for its request step
        assert executed[rel] == r
    assert np.allclose(executed[source == -1], 0.0)


def test_delayed_sync_without_delay_equals_sync_and_warmup_keeps_rng():
    torch.manual_seed(123)
    expected_next = torch.rand(1)
    a = run(cs.ExecutionConfig(mode="sync", horizon=10), 90)
    pol = FakePolicy()
    pol.config = type("C", (), {"max_action_dim": 32})()
    torch.manual_seed(123)
    b = run(cs.ExecutionConfig(mode="delayed_sync", horizon=10, delay=0, warmup_calls=2), 90, pol)
    assert torch.equal(torch.rand(1), expected_next)  # warm-up used its own generator
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    warm = [c for c in pol.calls if "noise" in c]
    assert len(warm) == 2 and [c["t"] for c in pol.calls if "noise" not in c] == list(range(0, 90, 10))


def test_first_chunk_delay_needs_an_inference_delay():
    with pytest.raises(ValueError):
        cs.ExecutionConfig(mode="sync", horizon=25, first_chunk_delay=True).validate(H)
    for mode in ("delayed_sync", "naive_async", "rtc"):
        cs.ExecutionConfig(mode=mode, horizon=25, delay=5, first_chunk_delay=True).validate(H)


@pytest.mark.parametrize("mode", ["naive_async", "rtc"])
def test_async_first_chunk_delay_holds_then_starts_at_index_0(mode):
    s, d, n = 25, 10, 200
    cfg = cs.ExecutionConfig(mode=mode, horizon=s, delay=d, first_chunk_delay=True)
    executed, source, policy, summary = run(cfg, n)
    assert (source[:d] == -1).all() and source[d] == 0  # held while the first chunk is computed
    assert np.array_equal(executed[d:d + s], np.arange(s))  # then the first chunk from index 0 (planned at t = 0)
    assert [c["t"] for c in policy.calls] == cs.expected_request_steps(cfg, n) == [0, *range(d + s, n, s)]
    assert np.array_equal(executed[d + s + d:], np.arange(d + s + d, n))  # later chunks time-aligned (index d)
    assert summary["first_chunk_hold_steps"] == summary["hold_steps"] == d and summary["underflow_steps"] == 0
    assert summary["request_steps_ok"] and summary["late_chunks"] == 0 and summary["replan_interval_mean"] == pytest.approx(
        np.mean(np.diff([0, *range(d + s, n, s)])))  # fmt: skip
    if mode == "rtc":  # the first guided chunk sees the unexecuted rest of the first chunk
        prefix = policy.calls[1]["prev_chunk_left_over"][0]
        assert prefix.shape == (H - s, 7) and torch.equal(prefix[:, 0], torch.arange(s, H, dtype=torch.float32))


@pytest.mark.parametrize("mode", ["naive_async", "rtc"])
def test_measured_late_chunks_are_requested_at_release(monkeypatch, mode):
    clock = {"now": 0.0}
    monkeypatch.setattr(cs.time, "perf_counter", lambda: clock["now"])
    cfg = cs.ExecutionConfig(mode=mode, horizon=10, delay=0, delay_source="measured", initial_delay=10)
    policy = FakePolicy(clock=clock, latency_s=0.6)  # d = 12 > s = 10 (but <= H - s = 40: no underflow)
    executed, source, policy, summary = run(cfg, 120, policy)
    requests = [c["t"] for c in policy.calls]
    assert requests == [0, 10, *range(22, 120, 12)]  # each late chunk starts at index 12 >= s: next request at release
    assert np.array_equal(executed, np.arange(120)) and summary["underflow_steps"] == 0  # still time-aligned
    assert summary["late_chunks"] == len(requests) - 1 and summary["replan_interval_mean"] == pytest.approx(np.mean(np.diff(requests)))
    assert summary["action_age_mean"] > 10
    if mode == "rtc":
        assert policy.calls[2]["prev_chunk_left_over"].shape[1] == H - 12 == policy.calls[2]["execution_horizon"]
        assert policy.calls[2]["inference_delay"] == 12  # d_est = max of measured delays so far


def test_naive_async_at_s_equal_h_underflows_and_stays_time_aligned(monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(cs.time, "perf_counter", lambda: clock["now"])
    cfg = cs.ExecutionConfig(mode="naive_async", horizon=H, delay=0, delay_source="measured", initial_delay=10)
    policy = FakePolicy(clock=clock, latency_s=0.5)  # d = 10, no overlap at s = H
    executed, source, policy, summary = run(cfg, 160, policy)
    assert [c["t"] for c in policy.calls] == [0, 50, 100, 150]  # request when the chunk is used up
    assert (source[50:60] == -1).all() and (source[100:110] == -1).all()  # underflow: hold while computing
    assert executed[60] == 60 and executed[99] == 99  # new chunk from index d = 10: 40 actions per later chunk
    assert summary["underflow_steps"] == 10 + 10 + 10 and summary["first_chunk_hold_steps"] == 0


def test_expected_request_steps_with_first_chunk_delay_for_delayed_sync():
    cfg = cs.ExecutionConfig(mode="delayed_sync", horizon=25, delay=10, first_chunk_delay=True)
    _, source, policy, summary = run(cfg, 150)
    assert [c["t"] for c in policy.calls] == cs.expected_request_steps(cfg, 150) == [0, 35, 70, 105, 140]
    assert summary["request_steps_ok"] and summary["first_chunk_hold_steps"] == 10


def test_action_budget_counters_and_exhaustion():
    cfg = cs.ExecutionConfig(mode="delayed_sync", horizon=10, delay=10, timeout_protocol="action_steps")
    sched = cs.ChunkScheduler(cfg, chunk_size=H)
    sched.set_action_stats(torch.zeros(7), torch.ones(7))
    sched.start_episode(action_budget=25, env_step_cap=100)
    policy, t = FakePolicy(), 0
    while not sched.budget_exhausted():
        sched.select_action(policy, {"t": t})
        t += 1
        ep = sched.episode
        assert ep["action_steps"] + ep["hold_steps"] == ep["t"] == t  # env steps = actions + holds at every step
    src = np.array(sched.episode["source"])
    assert sched.episode["action_steps"] == 25 == int((src >= 0).sum())  # holds never consume the budget
    assert t == 25 + 2 * 10  # first chunk at t = 0 (no first-chunk delay), then 10 holds before chunks 2 and 3
    summary = sched.end_episode(t, None, None)
    assert (summary["timeout_protocol"], summary["action_budget"], summary["env_step_cap"]) == ("action_steps", 25, 100)
    assert summary["executed_chunk_actions"] == 25 and summary["hold_steps"] == 20
    sched.start_episode()  # time-constrained default: no budget, never exhausted
    assert not sched.budget_exhausted()


def test_timeout_protocol_is_validated():
    with pytest.raises(ValueError):
        cs.ExecutionConfig(mode="delayed_sync", horizon=10, timeout_protocol="wall_clock").validate(H)
    with pytest.raises(ValueError):
        cs.ExecutionConfig(mode="delayed_sync", horizon=10, timeout_protocol="action_steps", env_step_cap_factor=0.5).validate(H)


def test_delay_aligned_window_of_late_chunks_is_executed():
    cfg = cs.ExecutionConfig(mode="rtc", horizon=10, delay=18, first_chunk_delay=True)  # every later chunk starts at index 18
    summary, _ = _run_with_processor(cfg, 18 + 28 + 18 * 3, aligned=True)  # as the skipped case above, window = [18, 28)
    assert summary["guided_region_generated_later"] == 40 and summary["guided_region_executed_later"] == 30  # the last chunk never starts
    assert summary["value_window_start_mean"] == 18 and summary["value_skipped_chunks"] == 0
    assert summary["value_disp_executed_fraction_later"] == pytest.approx(3 / 4)


def test_window_ahead_of_the_actual_start_loses_its_first_actions(monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(cs.time, "perf_counter", lambda: clock["now"])
    cfg = cs.ExecutionConfig(mode="rtc", horizon=25, delay=0, delay_source="measured", initial_delay=15, first_chunk_delay=True)
    sched = cs.ChunkScheduler(cfg, chunk_size=H)
    sched.set_action_stats(torch.zeros(7), torch.ones(7))
    sched.rtc_processor = FakeProcessor(aligned=True)
    policy = sched.rtc_processor.policy = FakePolicy(clock=clock, latency_s=0.9)  # d = 18 for every chunk, the first estimate is 15
    sched.start_episode()
    for t in range(18 + 25 + 18 + 7):
        sched.select_action(policy, {"t": t})
    summary = sched.end_episode(18 + 25 + 18 + 7, None, None)
    # second chunk: window [15, 25) from the estimate, executed from index 18 -> 7 of its 10 guided actions (deadline miss by 3);
    # the episode ends before the third chunk is requested (at its index 25)
    assert summary["deadline_misses"] == 1 and summary["guided_region_executed_later"] == 7 and summary["guided_region_generated_later"] == 10
    assert summary["value_disp_executed_fraction_later"] == pytest.approx(sum(range(4, 11)) / 55)


class BetaPolicy(FakePolicy):
    """Chunk = global-RNG noise + the processor's max guidance weight where a prefix is given (10 denoiser calls per chunk)."""

    def __init__(self, proc):
        super().__init__()
        self.proc = proc

    def predict_action_chunk(self, batch, **kwargs):
        guided = "prev_chunk_left_over" in kwargs
        self.calls.append({"t": batch["t"], "guided": guided})
        self.proc.denoiser_calls += 10
        return torch.randn(1, H, 7) + (self.proc.rtc_config.max_guidance_weight if guided else 0.0)


def test_rtc_weight_probe_resamples_every_chunk_with_a_prefix_from_the_same_noise(tmp_path):
    from types import SimpleNamespace

    def rollout(betas):
        torch.manual_seed(3)
        cfg = cs.ExecutionConfig(mode="rtc", horizon=10, delay=20, first_chunk_delay=True, shadow_rtc_betas=betas)
        sched = cs.ChunkScheduler(cfg, chunk_size=H)
        sched.set_action_stats(torch.zeros(7), torch.ones(7))
        proc = sched.rtc_processor = FakeProcessor()
        proc.rtc_config = SimpleNamespace(max_guidance_weight=5.0)
        policy = proc.policy = BetaPolicy(proc)
        sched.start_episode()
        actions = torch.cat([sched.select_action(policy, {"t": t}) for t in range(90)])
        path = tmp_path / f"probe_{betas is not None}.npz"
        return actions, sched, policy, sched.end_episode(90, None, path), np.load(path)

    plain, _, policy_plain, summary_plain, z_plain = rollout(None)
    probed, sched, policy, summary, z = rollout([0.0, 1.0, 5.0])
    assert torch.equal(plain, probed)  # the rollout itself is unchanged: same noise, same executed actions
    assert sched.rtc_processor.rtc_config.max_guidance_weight == 5.0 and summary["denoiser_calls_rtc"] == summary_plain["denoiser_calls_rtc"]
    guided = sum(c["guided"] for c in policy_plain.calls)
    assert guided >= 2 and len(policy.calls) == len(policy_plain.calls) + 3 * guided
    assert "chunk_shadow_rtc_actions" not in z_plain.files and list(z["shadow_rtc_betas"]) == [0.0, 1.0, 5.0]
    shadow, chunks = z["chunk_shadow_rtc_actions"], z["chunks_norm"]
    assert shadow.shape == (len(chunks), 3, H, 7) and np.isnan(shadow[0]).all()  # the first chunk has no prefix
    for c in range(1, len(chunks)):
        assert np.array_equal(shadow[c, 2], chunks[c])  # at the rollout's own weight the probe is the executed chunk
        np.testing.assert_allclose(shadow[c, 1] - shadow[c, 0], 1.0, atol=1e-6)  # same noise, weight 1 vs 0
    assert z["chunk_shadow_rtc_velocity_norm_by_step"].shape == (len(chunks), 3, 10) and z["chunk_velocity_norm_by_step"].shape == (len(chunks), 10)
    assert np.isnan(z["chunk_rtc_weight_by_step"]).all()  # the fake processor reports no guided step


def test_rtc_weight_probe_is_for_rtc_execution_only():
    with pytest.raises(ValueError, match="shadow_rtc_betas"):
        cs.ExecutionConfig(mode="naive_async", horizon=10, delay=5, shadow_rtc_betas=[1.0]).validate(H)
    with pytest.raises(ValueError, match="shadow_rtc_betas"):
        cs.ExecutionConfig(mode="rtc", horizon=10, delay=5, shadow_rtc_betas=[-1.0]).validate(H)


def test_step_observations_are_the_official_critic_images_as_exact_integers(tmp_path):
    """EXP014: every env step keeps the two camera images at critic resolution; a 256 x 256 uint8 render resized by the
    official rule is a mean of 2 x 2 pixels, so round(x * 1020) stores it without loss."""
    from qguided_rtc.guidance.agf_official import critic_images

    rng = np.random.default_rng(0)
    frames = [{k: torch.from_numpy(rng.integers(0, 256, (1, 3, 256, 256), dtype=np.uint8)).float() / 255.0
               for k in ("observation.images.image", "observation.images.image2")} for _ in range(30)]  # fmt: skip
    sched = cs.ChunkScheduler(cs.ExecutionConfig(mode="rtc", horizon=25, delay=5, first_chunk_delay=True), chunk_size=H)
    sched.set_action_stats(torch.zeros(7), torch.ones(7))
    sched.record_step_observations = True
    sched.start_episode()
    for frame in frames:
        sched.select_action(FakePolicy(), {**frame, "t": 0})
    sched.end_episode(len(frames), None, tmp_path / "ep.npz")
    z = np.load(tmp_path / "ep.npz")
    stored = z["step_images"]
    assert stored.shape == (30, 2, 64, 64, 3) and stored.dtype == np.uint16 and int(z["step_image_scale"]) == 1020
    for t in (0, 7, 29):  # index t is the observation of env step t, holds included (steps 0-4 here)
        for view, key in enumerate(("observation.images.image", "observation.images.image2")):
            official = critic_images(frames[t])[view][0].permute(1, 2, 0).numpy()
            assert np.abs(stored[t, view].astype(np.float32) / 1020.0 - official).max() < 1e-6
    assert "step_images" not in np.load(_plain_episode(tmp_path)).files  # off by default


def _plain_episode(tmp_path):
    sched = cs.ChunkScheduler(cs.ExecutionConfig(mode="sync", horizon=25), chunk_size=H)
    sched.set_action_stats(torch.zeros(7), torch.ones(7))
    sched.start_episode()
    sched.select_action(FakePolicy(), {"t": 0})
    sched.end_episode(1, None, tmp_path / "plain.npz")
    return tmp_path / "plain.npz"
