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
    execution = cfg["method"].get("execution")
    assert cfg["method"]["rtc"]["enabled"] == bool(execution and execution["mode"] == "rtc")  # RTC only with its scheduler
    if execution:  # EXP003+: chunk scheduler; checked against H like the runner does
        from qguided_rtc.execution.chunk_scheduler import ExecutionConfig

        ExecutionConfig(**execution).validate(cfg["policy"]["expected"]["chunk_size"])
    args = build_lerobot_eval_args(cfg, tmp_path / "run")
    assert f"--policy.pretrained_revision={cfg['policy']['checkpoint']['revision']}" in args
    assert f"--seed={cfg['seed']}" in args
    rename = json.loads(next(a for a in args if a.startswith("--rename_map=")).split("=", 1)[1])
    camera_map = {"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}
    # lerobot/smolvla_libero was trained on camera1 / camera2; the official AGF base policy on the env's own names
    assert rename == ({} if cfg["policy"]["name"] == "smolvla_hf_libero" else camera_map)
    if cfg["policy"]["name"] == "smolvla_hf_libero":  # that checkpoint's input size, not LeRobot v0.7.0's 360 default
        assert "--env.observation_height=256" in args and "--env.observation_width=256" in args
    overrides = cfg["method"].get("policy_overrides") or {}
    assert [a for a in args if a.startswith("--policy.") and "path" not in a and "revision" not in a
            and "device" not in a] == [f"--policy.{k}={v}" for k, v in overrides.items()]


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


@pytest.mark.parametrize("horizon", [50, 25, 10])
def test_horizon_sweep_arms_change_only_n_action_steps(horizon, tmp_path):
    cfg = load_experiment_config(REPO / "configs/experiment/exp002_baseline_horizon_sweep.yaml",
                                 groups={"method": f"base_s{horizon}"})
    assert cfg["method"]["name"] == f"base_s{horizon}" and cfg["method"]["execution_horizon"] == horizon
    assert cfg["method"]["policy_overrides"] == {"n_action_steps": horizon}
    args = build_lerobot_eval_args(cfg, tmp_path)
    assert f"--policy.n_action_steps={horizon}" in args
    assert not any(a.startswith(("--policy.chunk_size", "--policy.num_steps")) for a in args)
    assert cfg["policy"]["expected"]["chunk_size"] == 50 and cfg["policy"]["expected"]["num_steps"] == 10


def test_episode_sampling_seed_is_stable_and_distinct():
    from qguided_rtc.evaluation.instrumentation import episode_sampling_seed

    assert episode_sampling_seed(42, "libero_10", 0, 3) == episode_sampling_seed(42, "libero_10", 0, 3)
    seeds = {episode_sampling_seed(42, s, t, e) for s in ("libero_spatial", "libero_10") for t in range(10)
             for e in range(10)}
    assert len(seeds) == 200 and all(0 <= x < 2**31 for x in seeds)


def test_sweep_can_be_restricted_to_some_arms():
    from qguided_rtc.evaluation import sweep

    cfg = {"sweep": {"gpus": [0], "arms": [{"name": "a", "method": "sync", "set": {}}, {"name": "b", "method": "sync", "set": {"x": 1}},
                                           {"name": "c", "method": "rtc_identity"}]}}  # fmt: skip
    assert sweep.select_arms(cfg, None) is cfg
    picked = sweep.select_arms(cfg, "c,a")
    assert sweep.arm_names(picked) == ["a", "c"] and sweep.arm_names(cfg) == ["a", "b", "c"]  # config order, original untouched
    assert picked["sweep"]["gpus"] == [0]
    with pytest.raises(ValueError):
        sweep.select_arms(cfg, "a,missing")
