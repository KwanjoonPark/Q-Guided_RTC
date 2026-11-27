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
        cs.ExecutionConfig(mode="rtc", horizon=10, delay=15).validate(H)  # d > s
    with pytest.raises(ValueError):
        cs.ExecutionConfig(mode="naive_async", horizon=40, delay=15).validate(H)  # d > H - s
    with pytest.raises(ValueError):
        cs.ExecutionConfig(mode="sync", horizon=25, delay=5).validate(H)
