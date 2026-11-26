"""Test B (deterministic part) -- execution horizon semantics of LeRobot's SmolVLA select_action.

For s in {50, 25, 10}, with a fixed observation and fixed noise:
  * every chunk still has the full prediction horizon (1, chunk_size=50, 7);
  * the first s select_action calls return exactly chunk[:, :s] (the rest of the chunk is never executed);
  * a new chunk is generated at calls 0 and s (re-planning after s executed actions);
  * reset() empties the queue, so every episode starts with a fresh chunk.
n_action_steps is changed on the loaded config + reset(), which is what --policy.n_action_steps does before
construction (the queue is built in reset() from config.n_action_steps).
"""

from unittest import mock

import pytest
import torch

from .conftest import to_policy_batch


@pytest.mark.parametrize("horizon", [50, 25, 10])
def test_select_action_executes_first_s_actions(bundle, vec_env, lerobot_cfg, horizon):
    from lerobot.utils.constants import ACTION

    policy, pre, _, env_pre, _ = bundle
    cfg = policy.config
    obs, _ = vec_env.reset(seed=[lerobot_cfg.seed])
    batch = to_policy_batch(obs, vec_env, env_pre, pre)
    noise = torch.randn(1, cfg.chunk_size, cfg.max_action_dim, generator=torch.Generator().manual_seed(0))
    original = cfg.n_action_steps
    try:
        cfg.n_action_steps = horizon
        policy.reset()
        with torch.inference_mode():
            chunk = policy.predict_action_chunk(dict(batch), noise=noise)
            policy.reset()
            with mock.patch.object(policy, "_get_action_chunk", wraps=policy._get_action_chunk) as spy:
                executed = []
                for step in range(horizon + 1):
                    executed.append(policy.select_action(dict(batch), noise=noise))
                    if step == horizon - 1:
                        queue_left = len(policy._queues[ACTION])
                replans = spy.call_count
            policy.reset()
            queue_after_reset = len(policy._queues[ACTION])
        assert tuple(chunk.shape) == (1, cfg.chunk_size, 7)
        assert policy._queues[ACTION].maxlen == horizon
        torch.testing.assert_close(torch.stack(executed[:horizon], dim=1), chunk[:, :horizon], rtol=0, atol=1e-5)
        assert queue_left == 0, "queue must be empty after s executed actions"
        assert replans == 2, f"expected re-plans at calls 0 and {horizon}, got {replans} chunk generations"
        assert queue_after_reset == 0
        print(f"\n[testB] s={horizon}: chunk {tuple(chunk.shape)}, executed chunk[:, :{horizon}] exactly, "
              f"re-plan at calls 0 and {horizon}, discarded {cfg.chunk_size - horizon} actions per chunk")
    finally:
        cfg.n_action_steps = original
        policy.reset()


def test_execution_horizon_cannot_exceed_prediction_horizon():
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    with pytest.raises(ValueError, match="chunk size"):
        SmolVLAConfig(chunk_size=50, n_action_steps=51)
