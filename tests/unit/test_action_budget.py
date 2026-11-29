"""CPU checks of the action-budget timeout protocol around LeRobot's vector env (fake env, no simulator)."""

import numpy as np

from qguided_rtc.evaluation.demo_video import action_budget
from qguided_rtc.evaluation.instrumentation import extend_episode_limit
from qguided_rtc.evaluation.libero_eval import termination_reason


class _Robosuite:
    horizon = 1000


class _OffScreen:
    def __init__(self):
        self.env = _Robosuite()


class _LiberoEnv:
    num_steps_wait = 10

    def __init__(self):
        self._env = _OffScreen()


class _VectorEnv:
    use_async_envs, num_envs = False, 1

    def __init__(self):
        self._envs, self._max_steps, self.steps = [], [280], 0

    def _build(self):
        if not self._envs:
            self._envs.append(_LiberoEnv())

    def step(self, actions):
        self.steps += 1
        return {}, np.zeros(1), np.zeros(1, bool), np.zeros(1, bool), {"is_success": np.zeros(1, bool)}


def test_extend_episode_limit_raises_every_limit_and_restores_them():
    env, state = _VectorEnv(), {"exhausted": False}
    restore = extend_episode_limit(env, 1120, lambda: state["exhausted"])
    assert env._max_steps == [1120]  # read by LeRobot's rollout loop and by LocalVectorEnv's truncation
    _, _, terminated, truncated, _ = env.step(np.zeros((1, 7)))
    sim = env._envs[0]._env.env
    assert sim.horizon == 1120 + 10 + 1 and not truncated.any()  # robosuite horizon above cap + settle steps
    state["exhausted"] = True
    _, _, terminated, truncated, _ = env.step(np.zeros((1, 7)))
    assert truncated.all() and not terminated.any() and env.steps == 2  # the budgeted step itself still ran
    restore()
    assert env._max_steps == [280] and sim.horizon == 1000 and "step" not in vars(env)


def test_termination_reason_under_both_protocols():
    assert termination_reason(False, 280, 280) == "timeout"  # time-constrained (EXP005)
    assert termination_reason(True, 280, 280) == "success"
    assert termination_reason(False, 574, 1120, action_steps=280, action_budget=280) == "timeout"  # budget used up
    assert termination_reason(True, 574, 1120, action_steps=280, action_budget=280) == "success"  # success checked first
    assert termination_reason(False, 1120, 1120, action_steps=200, action_budget=280) == "safety_cap"
    assert termination_reason(False, 300, 1120, action_steps=150, action_budget=280) == "terminated_without_success"


def test_action_budget_column_parsing():
    assert action_budget({"action_budget": "520"}) == 520 and action_budget({"action_budget": "520.0"}) == 520
    assert action_budget({"action_budget": ""}) is None and action_budget({}) is None and action_budget({"action_budget": "nan"}) is None
