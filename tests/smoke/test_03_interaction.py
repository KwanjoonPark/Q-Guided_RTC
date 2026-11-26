"""Test 3 -- environment interaction: reset -> observation -> SmolVLA action -> env.step, across a chunk boundary."""

import numpy as np
import torch

from .conftest import to_policy_batch


def test_closed_loop_steps(bundle, vec_env, lerobot_cfg):
    policy, pre, post, env_pre, env_post = bundle
    from lerobot.processor import PolicyAction  # noqa: F401  (type only)
    from lerobot.utils.constants import ACTION

    policy.reset()
    obs, info = vec_env.reset(seed=[lerobot_cfg.seed])
    n_steps = policy.config.n_action_steps + 5  # crosses one re-planning boundary
    queue_lengths = []
    for step in range(n_steps):
        batch = to_policy_batch(obs, vec_env, env_pre, pre)
        with torch.inference_mode():
            action = policy.select_action(batch)
        queue_lengths.append(len(policy._queues[ACTION]))
        action = env_post({ACTION: post(action)})[ACTION].cpu().numpy()
        assert action.shape == (1, 7) and np.isfinite(action).all()
        obs, reward, terminated, truncated, info = vec_env.step(action)
        assert isinstance(bool(terminated[0]), bool) and reward.shape == (1,)
        assert "is_success" in info or "final_info" in info
        if terminated[0] or truncated[0]:
            break
    # Queue semantics of the official select_action: a new chunk is generated whenever the queue is empty,
    # i.e. at steps 0 and n_action_steps for n_action_steps == chunk_size.
    refills = [i for i in range(1, len(queue_lengths)) if queue_lengths[i] > queue_lengths[i - 1]]
    assert queue_lengths[0] == policy.config.n_action_steps - 1
    assert refills == [policy.config.n_action_steps], refills
    success = bool(info.get("is_success", [False])[0]) if "is_success" in info else None
    print(f"\n[test3] {step + 1} steps, re-plan at steps {[0, *refills]}, terminated={bool(terminated[0])} "
          f"is_success={success} state={obs['observation.state'][0].round(3)}")
