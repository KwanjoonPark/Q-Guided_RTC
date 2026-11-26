"""Test 1 -- environment: imports, CUDA, LIBERO initialisation, headless rendering."""

import os

import numpy as np
import torch


def test_imports_and_cuda():
    import lerobot
    import libero  # noqa: F401  (hf-libero)
    import mujoco

    assert torch.cuda.is_available()
    major, minor = torch.cuda.get_device_capability(0)
    assert f"sm_{major}{minor}" in torch.cuda.get_arch_list(), "torch build has no kernels for this GPU"
    print(f"\n[test1] lerobot {lerobot.__version__} torch {torch.__version__} mujoco {mujoco.__version__} "
          f"gpu {torch.cuda.get_device_name(0)}")


def test_headless_rendering_env():
    assert os.environ.get("MUJOCO_GL") == "egl", "source scripts/setup/env.sh"


def test_libero_env_reset_and_render(vec_env):
    obs, info = vec_env.reset(seed=[0])
    # LeRobot's LocalVectorEnv returns canonical keys (images already rotated 180 deg like the dataset).
    assert set(obs) == {"observation.images.image", "observation.images.image2", "observation.state"}
    for key in ("observation.images.image", "observation.images.image2"):
        image = obs[key]
        assert image.shape == (1, 360, 360, 3) and image.dtype == np.uint8 and image.std() > 0
    assert obs["observation.state"].shape == (1, 8) and np.isfinite(obs["observation.state"]).all()
    frame = vec_env.call("render")[0]
    assert frame.ndim == 3 and frame.std() > 0
    assert vec_env.single_action_space.shape == (7,)
    # LocalVectorEnv's descriptor reports an unbounded Box; the bounds live on the underlying LiberoEnv.
    from lerobot.sim.integrations import libero as lib

    sub_env = lib.env_fns("libero_spatial", n_envs=1, gym_kwargs={"task_ids": [0]})["libero_spatial"][0][0]()
    assert sub_env.action_space.shape == (7,)
    assert np.allclose(sub_env.action_space.low, -1) and np.allclose(sub_env.action_space.high, 1)
    print(f"[test1] task='{vec_env.call('task_description')[0]}' max_steps={vec_env.call('_max_episode_steps')[0]}")
