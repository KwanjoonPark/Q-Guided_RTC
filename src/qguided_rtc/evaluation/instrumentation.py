"""Timing and bookkeeping hooks around the official LeRobot evaluation loop.

The hooks wrap functions at runtime (class / module attributes) and restore them afterwards; LeRobot's
source is not modified and the wrapped functions are called with unchanged arguments, so the rollouts are
the official ones. Nothing here touches the RNG.

Timing: every measured region is bracketed by ``torch.cuda.synchronize()`` + ``time.perf_counter()``, so a
latency is the wall-clock time until the GPU results exist (CUDA kernels launch asynchronously; timing
without a sync would only measure launch overhead). Measured regions, outermost first:

* ``select_action_ms``     -- ``SmolVLAPolicy.select_action``: one call per env step; either pops the
  action queue (sub-millisecond) or generates a new chunk.
* ``chunk_ms``             -- ``SmolVLAPolicy._get_action_chunk``: image resize/pad + state padding +
  ``sample_actions``. This is the *inference latency* of one action chunk.
* ``sample_actions_ms``    -- ``VLAFlowMatching.sample_actions``: VLM prefix pass (KV cache) + the Euler
  denoising loop. This is the *policy forward time*.

The policy pre/post-processors (tokenisation, normalisation, device moves) run outside these regions.
"""

from __future__ import annotations

import functools
import time
from dataclasses import dataclass, field
from typing import Any

import torch


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _now_ms() -> float:
    return time.perf_counter() * 1e3


@dataclass
class EvalRecorder:
    warmup_chunks: int = 1
    calls: list[dict[str, Any]] = field(default_factory=list)  # one row per select_action call
    episodes: list[dict[str, Any]] = field(default_factory=list)  # one row per (rollout, sub-env)
    tasks: list[dict[str, Any]] = field(default_factory=list)  # one row per evaluated task
    model_load: dict[str, Any] = field(default_factory=dict)
    chunk_shapes: set[tuple[int, ...]] = field(default_factory=set)
    _ctx: dict[str, Any] = field(default_factory=dict)
    _patches: list[tuple[Any, str, Any]] = field(default_factory=list)
    _n_chunks: int = 0

    # ------------------------------------------------------------------ install / uninstall
    def _patch(self, owner: Any, name: str, make_wrapper) -> None:
        original = getattr(owner, name)
        setattr(owner, name, functools.wraps(original)(make_wrapper(original)))
        self._patches.append((owner, name, original))

    def install(self) -> None:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, VLAFlowMatching
        from lerobot.scripts import lerobot_eval

        self._patch(lerobot_eval, "make_policy", self._wrap_make_policy)
        self._patch(lerobot_eval, "run_one", self._wrap_run_one)
        self._patch(lerobot_eval, "rollout", self._wrap_rollout)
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
            return policy

        return make_policy

    def _wrap_run_one(self, original):
        def run_one(task_group, task_id, env, **kwargs):
            self._ctx.update(suite=task_group, task_id=task_id, rollout_index=0)
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            start = _now_ms()
            result = original(task_group, task_id, env, **kwargs)
            self.tasks.append(
                {
                    "suite": task_group,
                    "task_id": task_id,
                    "task_wall_s": (_now_ms() - start) / 1e3,
                    "gpu_peak_mem_allocated_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None,
                    "gpu_peak_mem_reserved_gb": torch.cuda.max_memory_reserved() / 1e9 if torch.cuda.is_available() else None,
                }
            )
            return result

        return run_one

    def _wrap_rollout(self, original):
        def rollout(*args, **kwargs):
            env = kwargs.get("env", args[0] if args else None)
            seeds = kwargs.get("seeds")
            rollout_index = self._ctx.get("rollout_index", 0)
            self._ctx["step"] = 0
            max_steps = env.call("_max_episode_steps")[0]
            if kwargs.get("max_episode_steps") is not None:
                max_steps = min(max_steps, kwargs["max_episode_steps"])
            start = _now_ms()
            out = original(*args, **kwargs)
            wall_s = (_now_ms() - start) / 1e3
            done = out["done"].to(torch.int64)
            done_index = torch.argmax(done, dim=1)  # first done step (forced at max_steps)
            n_envs = done.shape[0]
            for env_index in range(n_envs):
                n_steps = int(done_index[env_index]) + 1
                actions = out["action"][env_index, :n_steps].float()
                self.episodes.append(
                    {
                        "suite": self._ctx.get("suite"),
                        "task_id": self._ctx.get("task_id"),
                        "rollout_index": rollout_index,
                        "env_index": env_index,
                        "episode_index": rollout_index * n_envs + env_index,
                        "seed": None if seeds is None else int(seeds[env_index]),
                        "n_steps": n_steps,
                        "max_steps": int(max_steps),
                        "success_check": bool(out["success"][env_index, :n_steps].any()),
                        "rollout_wall_s": wall_s,
                        "action_min": float(actions.min()),
                        "action_max": float(actions.max()),
                        "action_nonfinite": int((~torch.isfinite(actions)).sum()),
                    }
                )
            self._ctx["rollout_index"] = rollout_index + 1
            return out

        return rollout

    def _wrap_select_action(self, original):
        def select_action(policy, batch, *args, **kwargs):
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
                "step": self._ctx.get("step", 0),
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
            self._ctx["step"] = self._ctx.get("step", 0) + 1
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
