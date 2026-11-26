"""Shared fixtures for the GPU smoke tests (Phase-0 Tests 1-3).

The policy is built from the same parsed ``lerobot-eval`` config that the evaluation runner uses
(configs/experiment/smoke_test.yaml) and through the same LeRobot factory functions as ``eval_main``.
"""

from pathlib import Path

import pytest
import torch

from qguided_rtc.evaluation.libero_eval import _parse_lerobot_config, build_lerobot_eval_args
from qguided_rtc.utils.config import load_experiment_config

REPO = Path(__file__).resolve().parents[2]

if not torch.cuda.is_available():
    pytest.skip("smoke tests need a CUDA GPU", allow_module_level=True)


@pytest.fixture(scope="session")
def cfg():
    return load_experiment_config(REPO / "configs/experiment/smoke_test.yaml")


@pytest.fixture(scope="session")
def lerobot_cfg(cfg, tmp_path_factory):
    return _parse_lerobot_config(build_lerobot_eval_args(cfg, tmp_path_factory.mktemp("smoke_eval")))


@pytest.fixture(scope="session")
def vec_env(lerobot_cfg):
    from lerobot.envs.factory import make_env

    envs = make_env(lerobot_cfg.env, n_envs=1, use_async_envs=False)
    suite = next(iter(envs))
    env = envs[suite][next(iter(envs[suite]))]
    yield env
    env.close()


@pytest.fixture(scope="session")
def bundle(lerobot_cfg):
    """(policy, preprocessor, postprocessor, env_preprocessor, env_postprocessor), built like eval_main."""
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.policies.factory import make_policy, make_pre_post_processors

    torch.manual_seed(lerobot_cfg.seed)
    env_pre, env_post = make_env_pre_post_processors(env_cfg=lerobot_cfg.env, policy_cfg=lerobot_cfg.policy)
    torch.cuda.reset_peak_memory_stats()
    policy = make_policy(cfg=lerobot_cfg.policy, env_cfg=lerobot_cfg.env, rename_map=lerobot_cfg.rename_map)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy_cfg=lerobot_cfg.policy,
        pretrained_path=lerobot_cfg.policy.pretrained_path,
        pretrained_revision=lerobot_cfg.policy.pretrained_revision,
        preprocessor_overrides={
            "device_processor": {"device": str(policy.config.device)},
            "rename_observations_processor": {"rename_map": lerobot_cfg.rename_map},
        },
    )
    return policy, pre, post, env_pre, env_post


def to_policy_batch(observation, env, env_pre, pre):
    """Same observation path as lerobot_eval.rollout()."""
    from lerobot.envs.utils import prepare_canonical_observation, preprocess_observation

    prepare = prepare_canonical_observation if env.metadata.get("canonical_observations", False) else preprocess_observation
    obs = prepare(observation)
    obs["task"] = list(env.call("task_description"))
    return pre(env_pre(obs))
