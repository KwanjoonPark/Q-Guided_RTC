"""Timing and bookkeeping hooks around the official LeRobot evaluation loop.

The hooks wrap functions at runtime (class / module attributes) and restore them afterwards; LeRobot's
source is not modified. Unless an option below is enabled, the wrapped functions are called with unchanged
arguments and nothing touches the RNG, so the rollouts are exactly the official ones.

Timing: every measured region is bracketed by ``torch.cuda.synchronize()`` + ``time.perf_counter()``, so a
latency is the wall-clock time until the GPU results exist (CUDA kernels launch asynchronously; timing
without a sync would only measure launch overhead). Measured regions, outermost first:

* ``select_action_ms``     -- ``SmolVLAPolicy.select_action``: one call per env step; either pops the
  action queue (milliseconds) or generates a new chunk.
* ``chunk_ms``             -- ``SmolVLAPolicy._get_action_chunk``: image resize/pad + state padding +
  ``sample_actions``. This is the *inference latency* of one action chunk.
* ``sample_actions_ms``    -- ``VLAFlowMatching.sample_actions``: VLM prefix pass (KV cache) + the Euler
  denoising loop. This is the *policy forward time*.

The policy pre/post-processors (tokenisation, normalisation, device moves) run outside these regions.

Options (all off by default):

* ``rng_mode="per_episode"`` -- before each rollout, reseed torch (CPU + CUDA) with a seed derived from
  (base seed, suite, task, episode index). Every episode then draws the same flow-matching noise no matter
  which tasks ran before it in the process, so job splits / ordering cannot change results, and different
  execution horizons start each episode with the same noise (their first chunks are identical). LeRobot's
  default (``"global"``) seeds once per process and lets the stream run across tasks.
* ``videos_per_task=k`` -- pass ``max_episodes_rendered=k`` to ``eval_policy_all`` (LeRobot hard-codes 10):
  episodes 0..k-1 of every task are rendered, pre-specified and independent of the outcome.
* ``on_task_done(suite, task_id)`` -- called after every task so results can be persisted incrementally.
* scheduler ``timeout_protocol="action_steps"`` -- the suite's step limit becomes a non-hold *action* budget; the
  episode's env-step limits are raised to a safety cap for that rollout only (``extend_episode_limit``).
"""

from __future__ import annotations

import functools
import math
import time
import zlib
from pathlib import Path
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _now_ms() -> float:
    return time.perf_counter() * 1e3


def episode_sampling_seed(base_seed: int, suite: str, task_id: int, episode_index: int) -> int:
    """Stable 31-bit seed for one episode, independent of process, job split and evaluation order."""
    return zlib.crc32(f"{base_seed}:{suite}:{task_id}:{episode_index}".encode()) & 0x7FFFFFFF


def _fingerprint(tensor: torch.Tensor) -> str:
    """Compact, order-sensitive summary of a tensor for cross-run identity checks (not a cryptographic hash)."""
    t = tensor.detach().double()
    weights = torch.arange(1, t.numel() + 1, device=t.device, dtype=torch.float64).reshape(t.shape)
    return f"{float(t.sum()):.9e}|{float(t.abs().sum()):.9e}|{float((t * weights).sum()):.9e}"


def set_init_state_id(env, value: int) -> None:
    """Point the (single, in-process) LiberoEnv of a LeRobot vector env at init state `value` for its next reset."""
    if getattr(env, "use_async_envs", False):
        raise ValueError("eval.init_state_ids needs eval.use_async_envs=false")
    if hasattr(env, "_build"):  # lerobot.sim.local_vector_env.LocalVectorEnv builds its envs lazily
        env._build()
    inner = env._envs[0] if hasattr(env, "_envs") else env.envs[0]
    getattr(inner, "unwrapped", inner).init_state_id = int(value)  # read by LiberoEnv.reset (called next)


def extend_episode_limit(env, cap: int, budget_exhausted: Callable[[], bool]) -> Callable[[], None]:
    """Run one rollout under an action budget: env-step limit -> `cap`, end the episode once `budget_exhausted()`.

    Three limits would otherwise end a long held episode (LeRobot v0.7.0, LIBERO, robosuite; none is edited):
      * LeRobot ``rollout`` loops while ``step < env.call("_max_episode_steps")`` and forces ``done`` at the last step;
      * ``LocalVectorEnv`` truncates at ``elapsed >= _max_steps`` (copied from ``LiberoEnv._max_episode_steps``);
      * robosuite's ``horizon`` (LIBERO default 1000, counting LeRobot's settle steps): LIBERO overwrites the
        returned ``done`` with its success check, but robosuite keeps ``self.done`` and raises on the next step.
    The vector env's ``_max_steps`` (read by both LeRobot limits) is set to `cap` and robosuite's horizon above
    `cap` + settle steps; ``env.step`` is wrapped so that the step that executes the last budgeted action returns
    ``truncated`` (after the env's own success check, so a success on that step stays a success). Success
    detection, dynamics and task conditions are untouched. Returns a function that restores everything.
    """
    if getattr(env, "use_async_envs", False) or getattr(env, "num_envs", 1) != 1:
        raise ValueError("timeout_protocol action_steps needs eval.batch_size=1 and eval.use_async_envs=false")
    env._build()
    inner = env._envs[0]
    inner = getattr(inner, "unwrapped", inner)
    old_max = list(env._max_steps)
    env._max_steps = [int(cap)] * len(old_max)
    original_step = env.step
    raised: dict[str, int] = {}

    def step(actions):
        sim = inner._env.env  # the robosuite env (LIBERO creates it on the first reset)
        need = int(cap) + int(getattr(inner, "num_steps_wait", 0)) + 1
        if sim.horizon < need:
            raised.setdefault("horizon", sim.horizon)
            sim.horizon = need
        obs, reward, terminated, truncated, info = original_step(actions)
        if budget_exhausted():
            truncated = np.ones_like(np.asarray(truncated), dtype=bool)
        return obs, reward, terminated, truncated, info

    env.step = step  # instance attribute: shadows LocalVectorEnv.step for this rollout only

    def restore() -> None:
        del env.step
        env._max_steps = old_max
        if "horizon" in raised and inner._env is not None:
            inner._env.env.horizon = raised["horizon"]

    return restore


@dataclass
class EvalRecorder:
    warmup_chunks: int = 1
    rng_mode: str = "global"  # "global" (LeRobot default) | "per_episode"
    base_seed: int | None = None
    videos_per_task: int | None = None
    on_task_done: Callable[[str, int], None] | None = None
    scheduler: Any = None  # qguided_rtc.execution.chunk_scheduler.ChunkScheduler: replaces select_action's queue
    rtc_settings: dict[str, Any] | None = None  # install RTC guidance on the policy (method.rtc block)
    trajectory_dir: Any = None  # Path: per-episode executed actions and every chunk (.npz)
    init_state_ids: list[int] | None = None  # episode k of every task uses init state ids[k % len] (default: k)
    critic_settings: dict[str, Any] | None = None  # task-specific critic: scoring, and QGF guidance if weight given
    official_guidance: dict[str, Any] | None = None  # official QGF / AGF (guidance.agf_official): mode, m, weights per suite
    calls: list[dict[str, Any]] = field(default_factory=list)  # one row per select_action call
    episodes: list[dict[str, Any]] = field(default_factory=list)  # one row per (rollout, sub-env)
    tasks: list[dict[str, Any]] = field(default_factory=list)  # one row per evaluated task
    official: dict[tuple[str, int], dict[str, Any]] = field(default_factory=dict)  # LeRobot task metrics
    model_load: dict[str, Any] = field(default_factory=dict)
    policy_config: dict[str, Any] = field(default_factory=dict)
    chunk_shapes: set[tuple[int, ...]] = field(default_factory=set)
    _ctx: dict[str, Any] = field(default_factory=dict)
    _patches: list[tuple[Any, str, Any]] = field(default_factory=list)
    _n_chunks: int = 0
    _processor: Any = None
    critic_info: dict[tuple[str, int], dict[str, Any]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.rng_mode not in ("global", "per_episode"):
            raise ValueError(f"rng_mode must be 'global' or 'per_episode', got {self.rng_mode!r}")
        if self.rng_mode == "per_episode" and self.base_seed is None:
            raise ValueError("rng_mode='per_episode' needs base_seed")

    # ------------------------------------------------------------------ install / uninstall
    def _patch(self, owner: Any, name: str, make_wrapper) -> None:
        original = getattr(owner, name)
        setattr(owner, name, functools.wraps(original)(make_wrapper(original)))
        self._patches.append((owner, name, original))

    def install(self) -> None:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, VLAFlowMatching
        from lerobot.scripts import lerobot_eval

        self._patch(lerobot_eval, "make_policy", self._wrap_make_policy)
        if self.scheduler is not None:
            self._patch(lerobot_eval, "make_pre_post_processors", self._wrap_make_pre_post_processors)
        if self.videos_per_task is not None:
            self._patch(lerobot_eval, "eval_policy_all", self._wrap_eval_policy_all)
        self._patch(lerobot_eval, "run_one", self._wrap_run_one)
        self._patch(lerobot_eval, "rollout", self._wrap_rollout)
        if self.scheduler is not None:  # timing wrapper around the scheduler instead of LeRobot's queue
            scheduler = self.scheduler
            original = SmolVLAPolicy.select_action

            def scheduled_select_action(policy, batch, *args, **kwargs):
                return scheduler.select_action(policy, batch)

            SmolVLAPolicy.select_action = functools.wraps(original)(self._wrap_select_action(scheduled_select_action))
            self._patches.append((SmolVLAPolicy, "select_action", original))
        else:
            self._patch(SmolVLAPolicy, "select_action", self._wrap_select_action)
        self._patch(SmolVLAPolicy, "_get_action_chunk", self._wrap_get_action_chunk)
        self._patch(VLAFlowMatching, "sample_actions", self._wrap_sample_actions)

    def uninstall(self) -> None:
        while self._patches:
            owner, name, original = self._patches.pop()
            setattr(owner, name, original)

    # ------------------------------------------------------------------ wrappers
    def _wrap_make_policy(self, original):
        def make_policy(*args, **kwargs):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            _sync()
            start = _now_ms()
            policy = original(*args, **kwargs)
            _sync()
            self.model_load = {
                "load_s": (_now_ms() - start) / 1e3,
                "gpu_mem_allocated_after_load_gb": torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else None,
                "n_parameters": sum(p.numel() for p in policy.parameters()),
                "parameter_dtypes": {str(k): v for k, v in _dtype_counts(policy).items()},
            }
            self.policy_config = {
                "chunk_size": policy.config.chunk_size,
                "n_action_steps": policy.config.n_action_steps,
                "num_steps": policy.config.num_steps,
            }
            hook_only = self.rtc_settings is None and ((self.critic_settings or {}).get("guidance") is not None
                                                       or self.official_guidance is not None)  # fmt: skip
            if self.rtc_settings is not None or hook_only:
                from qguided_rtc.guidance.rtc import install_rtc

                policy.requires_grad_(False)  # eval only: autograd w.r.t. x_t needs no parameter graph
                # Guidance without RTC still needs LeRobot's Euler-loop hook (rtc_config.enabled); no prefix is ever
                # passed outside execution mode 'rtc', so the RTC terms never act (only extra_guidance does).
                settings = self.rtc_settings or {"enabled": True, "jacobian": "identity", "max_guidance_weight": 5.0,
                                                 "schedule": "exp", "execution_horizon": policy.config.chunk_size}  # fmt: skip
                processor = install_rtc(policy, **settings)
                self._processor = processor
                if self.scheduler is not None:
                    self.scheduler.rtc_processor = processor
                    processor.collect = True  # per-chunk norms of the RTC / value corrections (does not change the chunk)
                    if self.official_guidance is not None:
                        processor.region = (int(self.official_guidance["horizon"]), 7)
                        processor.hard_mask = bool(self.official_guidance.get("hard_mask", False))
                        processor.value_window = self.official_guidance.get("window", "fixed")
            return policy

        return make_policy

    def _wrap_make_pre_post_processors(self, original):
        def make_pre_post_processors(*args, **kwargs):
            pre, post = original(*args, **kwargs)
            from lerobot.processor.normalize_processor import UnnormalizerProcessorStep

            step = next(s for s in post.steps if isinstance(s, UnnormalizerProcessorStep))
            stats = step._tensor_stats["action"]
            self.scheduler.set_action_stats(stats["mean"], stats["std"])
            return pre, post

        return make_pre_post_processors

    def _wrap_eval_policy_all(self, original):
        def eval_policy_all(*args, **kwargs):
            if kwargs.get("max_episodes_rendered", 0) > 0:  # 0 means LeRobot is recording datasets instead
                kwargs["max_episodes_rendered"] = self.videos_per_task
            return original(*args, **kwargs)

        return eval_policy_all

    def _wrap_run_one(self, original):
        def run_one(task_group, task_id, env, **kwargs):
            self._ctx.update(suite=task_group, task_id=task_id, rollout_index=0)
            if self.critic_settings is not None:
                self._load_task_critic(task_group, task_id)
            if self.official_guidance is not None:
                self._load_task_official_guidance(task_group, task_id)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            start = _now_ms()
            result = original(task_group, task_id, env, **kwargs)
            try:
                description = list(env.call("task_description"))[0]  # env exists now (created on first reset)
            except Exception:  # noqa: BLE001 - informational only
                description = None
            self.tasks.append(
                {
                    "suite": task_group,
                    "task_id": task_id,
                    "task_description": description,
                    "task_wall_s": (_now_ms() - start) / 1e3,
                    "gpu_peak_mem_allocated_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None,
                    "gpu_peak_mem_reserved_gb": torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else None,
                }
            )
            self.official[(task_group, task_id)] = result[2]
            if self.on_task_done is not None:
                self.on_task_done(task_group, task_id)
            return result

        return run_one

    def _load_task_critic(self, suite: str, task_id: int) -> None:
        """Load `<critic dir>/<suite>_<task>/critic.pt`; attach it as scorer and (if configured) as QGF guidance."""
        from qguided_rtc.critics.model import load_critic
        from qguided_rtc.guidance.qgf import CriticScorer, QGFGuidance

        cs = self.critic_settings
        device = "cuda" if torch.cuda.is_available() else "cpu"
        critic = load_critic(Path(cs["checkpoint_dir"]) / f"{suite}_{task_id}" / "critic.pt", device=device,
                             which=cs.get("which", "target"))  # fmt: skip
        guidance = cs.get("guidance")
        if guidance is not None:
            obj = QGFGuidance(critic, **guidance)
            self._processor.extra_guidance = obj
            self.scheduler.guidance = obj
            self.scheduler.scorer = obj
        else:
            self.scheduler.scorer = CriticScorer(critic)
        self.critic_info[(suite, task_id)] = {"path": str(Path(cs["checkpoint_dir"]) / f"{suite}_{task_id}" / "critic.pt"),
                                              "which": cs.get("which", "target"), "guidance": guidance}  # fmt: skip

    def _load_task_official_guidance(self, suite: str, task_id: int) -> None:
        """Official critic (+ AGF guidance network) of this task with the official loaders, as guidance in the Euler loop."""
        import hashlib

        from qguided_rtc.guidance import agf_official as official

        og = self.official_guidance
        m = og.get("m") if og["mode"] == "agf" else None
        device = "cuda" if torch.cuda.is_available() else "cpu"
        critic, net = official.load_official(suite, task_id, m=m, device=device)
        obj = official.OfficialAGFGuidance(og["mode"], og["weights"][suite], critic, net, horizon=og["horizon"],
                                           qgf_max_norm=og["qgf_max_norm"])  # fmt: skip
        self._processor.extra_guidance = obj
        self.scheduler.guidance = obj
        critic_path, net_path = official.checkpoint_paths(suite, task_id, m)
        md5 = lambda p: hashlib.md5(Path(p).read_bytes()).hexdigest()  # noqa: E731
        self.critic_info[(suite, task_id)] = {
            "path": str(critic_path), "critic_md5": md5(critic_path), "which": "target",
            "guidance_net": None if net_path is None else str(net_path), "guidance_net_md5": None if net_path is None else md5(net_path),
            "guidance": {"type": f"official_{og['mode']}", "m": m, "weight": og["weights"][suite], "qgf_max_norm": og["qgf_max_norm"],
                         "horizon": og["horizon"], "hard_mask": og.get("hard_mask", False), "window": og.get("window", "fixed")}}  # fmt: skip

    def _wrap_rollout(self, original):
        def rollout(*args, **kwargs):
            env = kwargs.get("env", args[0] if args else None)
            seeds = kwargs.get("seeds")
            rollout_index = self._ctx.get("rollout_index", 0)
            n_envs = env.num_envs
            self._ctx.update(step=0, init_obs_fp=None, first_chunk_fp=None)
            sampling_seed = None
            if self.rng_mode == "per_episode":
                # One seed per rollout; with batch_size=1 that is one seed per episode.
                sampling_seed = episode_sampling_seed(
                    self.base_seed, self._ctx["suite"], self._ctx["task_id"], rollout_index * n_envs
                )
                torch.manual_seed(sampling_seed)  # seeds the CPU and every CUDA generator
            max_steps = env.call("_max_episode_steps")[0]
            if kwargs.get("max_episode_steps") is not None:
                max_steps = min(max_steps, kwargs["max_episode_steps"])
            init_state_id = rollout_index * n_envs  # LiberoEnv default: init_state_id = env_index + rollout * n_envs
            if self.init_state_ids is not None:
                if n_envs != 1:
                    raise ValueError("eval.init_state_ids needs eval.batch_size=1")
                init_state_id = int(self.init_state_ids[rollout_index % len(self.init_state_ids)])
                set_init_state_id(env, init_state_id)
            budget = cap = restore = None
            if self.scheduler is not None:
                if n_envs != 1:
                    raise ValueError("chunk scheduling needs eval.batch_size=1")
                if self.scheduler.cfg.timeout_protocol == "action_steps":
                    budget = int(max_steps)  # the suite's step limit, now counted in non-hold actions
                    cap = int(math.ceil(self.scheduler.cfg.env_step_cap_factor * budget))
                    restore = extend_episode_limit(env, cap, self.scheduler.budget_exhausted)
                    max_steps = cap
                self.scheduler.start_episode(action_budget=budget, env_step_cap=cap)
            start = _now_ms()
            try:
                out = original(*args, **kwargs)
            finally:
                if restore is not None:
                    restore()
            wall_s = (_now_ms() - start) / 1e3
            done = out["done"].to(torch.int64)
            done_index = torch.argmax(done, dim=1)  # first done step (forced at max_steps)
            for env_index in range(n_envs):
                n_steps = int(done_index[env_index]) + 1
                actions = out["action"][env_index, :n_steps].float()
                schedule = {}
                if self.scheduler is not None:
                    path = None
                    if self.trajectory_dir is not None:
                        path = Path(self.trajectory_dir) / f"{self._ctx['suite']}_{self._ctx['task_id']}" / f"episode_{rollout_index}.npz"
                    schedule = self.scheduler.end_episode(n_steps, actions.numpy(), path)
                self.episodes.append(
                    {
                        "suite": self._ctx.get("suite"),
                        "task_id": self._ctx.get("task_id"),
                        "rollout_index": rollout_index,
                        "env_index": env_index,
                        "episode_index": rollout_index * n_envs + env_index,
                        "init_state_index": init_state_id + env_index,
                        "seed": None if seeds is None else int(seeds[env_index]),
                        "sampling_seed": sampling_seed,
                        "n_steps": n_steps,
                        "max_steps": int(max_steps),
                        "success_check": bool(out["success"][env_index, :n_steps].any()),
                        "rollout_wall_s": wall_s,
                        "action_min": float(actions.min()),
                        "action_max": float(actions.max()),
                        "action_nonfinite": int((~torch.isfinite(actions)).sum()),
                        # Batch-level fingerprints (exact per episode when batch_size == 1).
                        "init_obs_fingerprint": self._ctx.get("init_obs_fp"),
                        "first_chunk_fingerprint": self._ctx.get("first_chunk_fp"),
                        **schedule,
                    }
                )
            self._ctx["rollout_index"] = rollout_index + 1
            return out

        return rollout

    def _wrap_select_action(self, original):
        def select_action(policy, batch, *args, **kwargs):
            step = self._ctx.get("step", 0)
            if step == 0:
                images = sorted(k for k in batch if k.startswith("observation.images."))
                parts = [_fingerprint(batch["observation.state"])] + [_fingerprint(batch[k]) for k in images]
                self._ctx["init_obs_fp"] = "/".join(parts)
            self._ctx["chunk_ms"] = None
            self._ctx["sample_actions_ms"] = None
            _sync()
            start = _now_ms()
            action = original(policy, batch, *args, **kwargs)
            _sync()
            elapsed = _now_ms() - start
            generated = self._ctx["chunk_ms"] is not None
            row = {
                "call_index": len(self.calls),
                "suite": self._ctx.get("suite"),
                "task_id": self._ctx.get("task_id"),
                "rollout_index": self._ctx.get("rollout_index"),
                "step": step,
                "chunk_generated": generated,
                "chunk_index": self._n_chunks if generated else None,
                "is_warmup": generated and self._n_chunks < self.warmup_chunks,
                "select_action_ms": elapsed,
                "chunk_ms": self._ctx["chunk_ms"],
                "sample_actions_ms": self._ctx["sample_actions_ms"],
            }
            if generated:
                self._n_chunks += 1
            self.calls.append(row)
            self._ctx["step"] = step + 1
            return action

        return select_action

    def _wrap_get_action_chunk(self, original):
        def _get_action_chunk(policy, batch, *args, **kwargs):
            _sync()
            start = _now_ms()
            actions = original(policy, batch, *args, **kwargs)
            _sync()
            self._ctx["chunk_ms"] = _now_ms() - start
            self.chunk_shapes.add(tuple(actions.shape))
            if self._ctx.get("step", 0) == 0:
                self._ctx["first_chunk_fp"] = _fingerprint(actions)
            if not torch.isfinite(actions).all():
                self._ctx.setdefault("nonfinite_chunks", 0)
                self._ctx["nonfinite_chunks"] += 1
            return actions

        return _get_action_chunk

    def _wrap_sample_actions(self, original):
        def sample_actions(model, *args, **kwargs):
            _sync()
            start = _now_ms()
            actions = original(model, *args, **kwargs)
            _sync()
            self._ctx["sample_actions_ms"] = _now_ms() - start
            return actions

        return sample_actions

    @property
    def nonfinite_chunks(self) -> int:
        return self._ctx.get("nonfinite_chunks", 0)


def _dtype_counts(module: torch.nn.Module) -> dict[torch.dtype, int]:
    counts: dict[torch.dtype, int] = {}
    for param in module.parameters():
        counts[param.dtype] = counts.get(param.dtype, 0) + param.numel()
    return counts
