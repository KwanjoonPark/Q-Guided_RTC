"""Shared fixtures for the GPU smoke tests (Phase-0 Tests 1-3).

The policy is built from the same parsed ``lerobot-eval`` config that the evaluation runner uses
(configs/experiment/smoke_test.yaml) and through the same LeRobot factory functions as ``eval_main``.
"""

from pathlib import Path

import pytest
import torch

from qguided_rtc.evaluation.latency_benchmark import build_policy, to_policy_batch  # noqa: F401 (tests import it from here)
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
    torch.cuda.reset_peak_memory_stats()
    return build_policy(lerobot_cfg)
