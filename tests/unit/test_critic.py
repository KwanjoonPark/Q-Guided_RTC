"""CPU checks of the chunk critic: ensemble independence, aggregation, transition building, splits, TD targets."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from qguided_rtc.critics.data import build_transitions, split_by_init_state
from qguided_rtc.critics.model import ChunkCritic, CriticConfig, preprocess_images
from qguided_rtc.critics.train import td_targets
from qguided_rtc.critics.validate import auroc, finite_difference_check

SMALL = dict(n_members=4, image_size=16, channels=4, feature_dim=8, hidden=(16, 16), action_horizon=5)


def test_members_are_independent_and_aggregation_is_pessimistic():
    torch.manual_seed(0)
    c = ChunkCritic(CriticConfig(**SMALL))
    img, st, a = torch.randn(3, 6, 16, 16), torch.randn(3, 8), torch.randn(3, 5, 7)
    qs = c(img, st, a)
    with torch.no_grad():  # perturbing member 2's first conv filters changes only member 2
        c.convs[0].weight[2 * 4:3 * 4] += 1.0
    qs2 = c(img, st, a)
    changed = (qs2 - qs).abs().amax(dim=1) > 0
    assert changed.tolist() == [False, False, True, False]
    torch.testing.assert_close(c.aggregate(qs), qs.mean(0) - 0.5 * qs.std(0, correction=0))


def test_preprocess_matches_uint8_and_float_inputs():
    x = torch.randint(0, 256, (2, 2, 3, 40, 40), dtype=torch.uint8)
    torch.testing.assert_close(preprocess_images(x, 16), preprocess_images(x.float() / 255.0, 16))


def fake_episode(tmp: Path, k: int, n_chunks: int, n_steps: int, success: bool, init: int, horizon=5) -> dict:
    rel = f"trajectories/t_0/episode_{k}.npz"
    (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
    req = np.arange(n_chunks) * horizon
    chunks = np.random.randn(n_chunks, 50, 7).astype(np.float32)
    np.savez_compressed(tmp / rel, chunk_request_step=req.astype(float), chunks_norm=chunks,
                        obs_images=np.random.randint(0, 255, (n_chunks, 2, 20, 20, 3), dtype=np.uint8),
                        obs_state=np.random.randn(n_chunks, 8).astype(np.float32))  # fmt: skip
    return {"trajectory_path": rel, "n_steps": n_steps, "max_steps": 40, "success": success, "action_nonfinite": 0,
            "termination_reason": "success" if success else "timeout", "init_state_index": init, "episode_id": f"t/0/{k}"}  # fmt: skip


def test_transitions_rewards_discounts_and_splits(tmp_path):
    gamma = 0.9
    eps = [(tmp_path, fake_episode(tmp_path, 0, 3, 12, True, 10)), (tmp_path, fake_episode(tmp_path, 1, 8, 40, False, 11)),
           (tmp_path, fake_episode(tmp_path, 2, 2, 7, True, 42))]  # fmt: skip
    bad = fake_episode(tmp_path, 3, 2, 7, True, 12)
    bad["action_nonfinite"] = 3
    eps.append((tmp_path, bad))
    data, stats = build_transitions(eps, horizon=5, action_dim=7, gamma=gamma, image_size=16)
    assert stats["episodes"] == 3 and len(stats["excluded_system_errors"]) == 1 and len(data) == 13
    # episode 0: requests 0, 5, 10; success at step 12 -> n_exec 5, 5, 2; reward only on the last chunk
    torch.testing.assert_close(data.reward[:3], torch.tensor([0.0, 0.0, 1.0]))
    torch.testing.assert_close(data.done[:3], torch.tensor([0.0, 0.0, 1.0]))
    torch.testing.assert_close(data.discount[:3], torch.tensor([gamma**5, gamma**5, gamma**2]))
    torch.testing.assert_close(data.mc_return[:3], torch.tensor([gamma**10, gamma**5, 1.0]))
    assert data.next_index[:3].tolist() == [1, 2, 2]
    # timeout episode: terminal at the step cap with reward 0 (no bootstrap past a timeout), MC return 0
    assert float(data.reward[3:11].sum()) == 0 and float(data.done[10]) == 1 and float(data.mc_return[3:11].abs().sum()) == 0
    train, val = split_by_init_state(data, [10, 11], [42])
    assert len(train) == 11 and len(val) == 2 and val.next_index.tolist() == [1, 1]
    with pytest.raises(ValueError):
        split_by_init_state(data, [10, 11, 42], [42])
    # a TD target with a zero critic is the reward; with done it never bootstraps
    c = ChunkCritic(CriticConfig(**SMALL))
    with torch.no_grad():
        c.head.weight.zero_()
        c.head.bias.fill_(2.0)
    y = td_targets(c, data, torch.arange(len(data)), False, 0)
    expected = data.reward + data.discount * (1 - data.done) * 2.0
    torch.testing.assert_close(y, expected)


def test_test_init_states_are_rejected(tmp_path):
    data, _ = build_transitions([(tmp_path, fake_episode(tmp_path, 0, 2, 7, True, 3))], horizon=5, action_dim=7,
                                gamma=0.99, image_size=16)  # fmt: skip
    with pytest.raises(ValueError):
        split_by_init_state(data, [3], [])


def test_auroc_and_finite_difference(tmp_path):
    assert auroc(np.array([0.1, 0.4, 0.35, 0.8]), np.array([0, 0, 1, 1])) == 0.75
    eps = [(tmp_path, fake_episode(tmp_path, k, 4, 18, k % 2 == 0, 10 + k)) for k in range(6)]
    data, _ = build_transitions(eps, horizon=5, action_dim=7, gamma=0.99, image_size=16)
    c = ChunkCritic(CriticConfig(**SMALL)).eval()
    fd = finite_difference_check(c, data, n=8, eps=1e-5)
    assert fd["max_rel_err"] < 1e-5, json.dumps(fd)
