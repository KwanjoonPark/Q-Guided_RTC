"""CPU-only checks of config composition and the lerobot-eval argument translation."""

import json
import types
from pathlib import Path

import pytest

from qguided_rtc.evaluation.libero_eval import _stats, build_lerobot_eval_args, check_policy_expectations
from qguided_rtc.utils.config import load_experiment_config

REPO = Path(__file__).resolve().parents[2]
EXPERIMENTS = sorted((REPO / "configs/experiment").glob("*.yaml"))


@pytest.fixture(autouse=True)
def _output_root(monkeypatch, tmp_path):
    monkeypatch.setenv("QRTC_OUTPUT_ROOT", str(tmp_path))


@pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: p.stem)
def test_experiment_configs_compose(path, tmp_path):
    cfg = load_experiment_config(path)
    assert cfg["experiment_id"].startswith("EXP")
    assert cfg["output"]["root"] == str(tmp_path)  # ${QRTC_OUTPUT_ROOT} expanded
    assert cfg["method"]["name"] == "base" and not cfg["method"]["rtc"]["enabled"]
    args = build_lerobot_eval_args(cfg, tmp_path / "run")
    assert f"--policy.pretrained_revision={cfg['policy']['checkpoint']['revision']}" in args
    assert f"--seed={cfg['seed']}" in args
    rename = json.loads(next(a for a in args if a.startswith("--rename_map=")).split("=", 1)[1])
    assert rename == {"observation.images.image": "observation.images.camera1",
                      "observation.images.image2": "observation.images.camera2"}
    assert not any(a.startswith("--policy.n_action_steps") for a in args)  # base method: no overrides


def test_overrides_and_unknown_keys():
    cfg = load_experiment_config(REPO / "configs/experiment/smoke_test.yaml", ["eval.n_episodes=2", "seed=7"])
    assert cfg["eval"]["n_episodes"] == 2 and cfg["seed"] == 7
    with pytest.raises(KeyError):
        load_experiment_config(REPO / "configs/experiment/smoke_test.yaml", ["eval.not_a_key=1"])


def test_policy_expectations_detect_changes():
    cfg = load_experiment_config(REPO / "configs/experiment/smoke_test.yaml")
    policy = types.SimpleNamespace(**cfg["policy"]["expected"])
    policy.resize_imgs_with_padding = tuple(policy.resize_imgs_with_padding)  # list vs tuple is not a change
    check_policy_expectations(cfg, types.SimpleNamespace(policy=policy))
    policy.num_steps = 5
    with pytest.raises(ValueError, match="num_steps"):
        check_policy_expectations(cfg, types.SimpleNamespace(policy=policy))


def test_stats():
    s = _stats([1.0, 2.0, 3.0, 4.0])
    assert s["n"] == 4 and s["mean"] == 2.5 and s["median"] == 2.5 and s["min"] == 1.0 and s["max"] == 4.0
    assert _stats([])["mean"] is None
