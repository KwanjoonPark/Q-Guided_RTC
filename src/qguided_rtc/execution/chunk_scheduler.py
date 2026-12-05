"""Chunk execution with a simulated inference delay, as a drop-in for `SmolVLAPolicy.select_action`.

The simulator stays synchronous (LeRobot's official rollout loop, unchanged); there is no sleeping. A chunk requested
with the observation of env step t is computed at once but only *released* to the controller at step t + d, and the
controller keeps executing whatever it would execute on a real robot in between. Steps are 20 Hz controller steps.

Modes (s = execution horizon, d = delay, H = chunk size; the first chunk of an episode is ready at t = 0 for every
mode, like the paper's A_init):
  sync          request when s actions of the current chunk were executed, use the new chunk at once from index 0
                (d must be 0) — identical to LeRobot select_action with n_action_steps = s (EXP002).
  delayed_sync  request after s actions, the robot *holds* (zero end-effector delta, last gripper command) for d steps,
                then executes the new chunk from index 0. Holds are real env steps; whether they count against the
                step limit is the timeout protocol (below). A hold is the cost of synchronous inference.
  naive_async   request at index s of the current chunk (RTC paper Algorithm 1 with s_min = s); for d steps the
                controller keeps executing the current chunk (indices s .. s+d-1); the new chunk is released at
                t_request + d and executed from its index d (time-aligned); no guidance. The regular regime is d <= s
                and d <= H - s; outside it the late-chunk and underflow rules below apply (measured or fixed delay).
  rtc           as naive_async, and the new chunk is sampled with RTC guidance towards the unexecuted rest of the
                current chunk A_cur[s:] (prefix, length H - s; LeRobot RTCConfig.execution_horizon = H - s is the end
                of the guided region, i.e. the paper's H - s, NOT the paper's execution horizon s).
  first_chunk_delay: the first chunk is not ready at t = 0; the robot holds while it is computed and then executes it
                from index 0 in every mode (the paper's A_init, computed before the robot starts moving). Later chunks
                follow the mode (delayed_sync: hold, index 0; naive_async / rtc: index d, holds only on underflow).
  Late chunks (async): if d > s, the new chunk starts at index d >= s, so the next request is made at once; the
                effective re-planning interval is then d, not s. Underflow (async): the current chunk runs out before
                the new one is released (always at s = H): the controller holds and the new chunk still starts at
                index d (time alignment as in EXP003; the robot did not execute those d steps).
Timeout protocol (what the suite's step limit L counts):
  env_steps     every env step, holds included: the episode ends at L env steps (time-constrained; EXP002-EXP005).
  action_steps  only non-hold steps (chunk actions; a policy action that happens to be zero still counts): the episode
                ends when L actions were executed, holds come on top (action-budget-matched; EXP006). The env-step
                limit becomes a safety cap ceil(env_step_cap_factor x L); the rollout loop enforces both
                (evaluation.instrumentation.extend_episode_limit). Hold / action is the scheduler's state, not the
                size of the command.
Delay source:
  fixed         d is a constant number of steps: no deadline miss; an identical delay schedule for every run, which
                is what equality checks between methods need. d > s gives late chunks (re-plan every d steps) and
                max(s, d) + d > H gives a buffer underflow on every chunk, exactly as with a measured delay.
  measured      d = ceil(measured chunk latency x control_hz) for every chunk; RTC guides with the estimate
                max(last b delays) (paper Algorithm 1); a deadline miss is d_actual > d_estimate; if the current chunk
                runs out before the new one is released the controller holds (buffer underflow).
"""

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

MODES = ("sync", "delayed_sync", "naive_async", "rtc")


def _rng_state() -> tuple:
    return torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None


def _set_rng_state(state: tuple) -> None:
    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state_all(state[1])


def _padded(values, width: int) -> np.ndarray:
    """`values` as a float array of length `width`, NaN where there is no value (e.g. no guided flow step without a prefix)."""
    out = np.full(width, np.nan)
    out[: len(values)] = values
    return out


STEP_IMAGE_SCALE = 1020  # 4 x 255: the official 64 x 64 bilinear resize of a 256 x 256 uint8 render averages 2 x 2 pixels


def step_images(batch: dict, image_size: int = 64) -> np.ndarray:
    """The official critic's image input for one observation, as integers: (V, size, size, 3) uint16 = round(x * 1020) of
    the two camera images after the official resize (`guidance.agf_official.critic_images`: float in [0, 1], bilinear,
    no antialias). From a 256 x 256 uint8 render every resized pixel is the mean of 2 x 2 source pixels, a multiple of
    1 / 1020, so the stored integers lose nothing; `x = stored / 1020` gives the critic input back to float rounding."""
    from qguided_rtc.guidance.agf_official import critic_images

    views = critic_images(batch, image_size)
    return np.stack([(v[0].permute(1, 2, 0).float() * STEP_IMAGE_SCALE).round().clamp(0, 65535).cpu().numpy().astype(np.uint16) for v in views])


def delay_steps(latency_ms: float, control_hz: float) -> int:
    """Controller steps that elapse while a chunk of this latency is computed (d = ceil(latency x control_hz))."""
    return math.ceil(latency_ms * control_hz / 1e3 - 1e-9)  # guard float noise at exact multiples


@dataclass
class ExecutionConfig:
    mode: str
    horizon: int  # s
    delay: int = 0  # fixed d (controller steps)
    delay_source: str = "fixed"  # fixed | measured
    control_hz: float = 20.0
    delay_buffer: int = 10  # b in RTC Algorithm 1
    initial_delay: int | None = None  # measured mode: initial delay estimate (default: `delay`)
    first_chunk_noise_seed: int | None = None  # critic validation: the episode's first chunk from this noise seed
    first_chunk_delay: bool = False  # delayed_sync: the robot also holds while the episode's first chunk is computed
    warmup_calls: int = 0  # untimed predictions (fixed noise, own generator) before the process's first timed chunk
    timeout_protocol: str = "env_steps"  # env_steps | action_steps (see module docstring)
    env_step_cap_factor: float = 4.0  # action_steps: safety cap on env steps = ceil(factor x action budget)
    shadow_unguided: bool = False  # probe: re-sample every guided chunk from the same noise at guidance weight 0 (untimed)
    shadow_rtc_betas: list[float] | None = None  # probe (rtc): re-sample every chunk that has a prefix at these max guidance weights

    def validate(self, chunk_size: int) -> None:
        if self.mode not in MODES:
            raise ValueError(f"execution.mode must be one of {MODES}, got {self.mode!r}")
        if self.delay_source not in ("fixed", "measured"):
            raise ValueError(f"execution.delay_source must be fixed or measured, got {self.delay_source!r}")
        if not 1 <= self.horizon <= chunk_size:
            raise ValueError(f"execution horizon s={self.horizon} must be in [1, H={chunk_size}]")
        if self.mode == "sync" and (self.delay != 0 or self.delay_source != "fixed"):
            raise ValueError("sync mode has no inference delay (use delayed_sync)")
        if self.timeout_protocol not in ("env_steps", "action_steps"):
            raise ValueError(f"execution.timeout_protocol must be env_steps or action_steps, got {self.timeout_protocol!r}")
        if self.env_step_cap_factor < 1:
            raise ValueError(f"execution.env_step_cap_factor must be >= 1, got {self.env_step_cap_factor}")
        if self.first_chunk_delay and self.mode == "sync":
            raise ValueError("first_chunk_delay needs an inference delay (delayed_sync, naive_async or rtc), not sync")
        if self.shadow_rtc_betas and (self.mode != "rtc" or min(self.shadow_rtc_betas) < 0):
            raise ValueError("execution.shadow_rtc_betas is a probe of execution mode 'rtc' and takes non-negative weights")
        if self.mode in ("naive_async", "rtc") and self.delay_source == "fixed" and not 0 <= self.delay < chunk_size:
            raise ValueError(f"asynchronous execution needs 0 <= d < H: a chunk starts at its index d (got d={self.delay}, H={chunk_size})")


def expected_request_steps(cfg: ExecutionConfig, n_steps: int) -> list[int] | None:
    """Analytic chunk-request schedule for fixed delays (None for measured delays)."""
    if cfg.delay_source != "fixed":
        return None
    first = cfg.delay if (cfg.first_chunk_delay and cfg.mode != "sync") else 0  # the first chunk is held, then index 0
    if cfg.mode == "delayed_sync":
        steps, t = [0], first + cfg.horizon
        while t < n_steps:
            steps.append(t)
            t += cfg.horizon + cfg.delay
        return steps
    if cfg.mode in ("naive_async", "rtc") and cfg.delay > cfg.horizon:  # late chunks: the next request is made at release
        return [0, *range(first + cfg.horizon, n_steps, cfg.delay)]
    return [0, *range(first + cfg.horizon, n_steps, cfg.horizon)] if first else list(range(0, n_steps, cfg.horizon))


class ChunkScheduler:
    def __init__(self, cfg: ExecutionConfig, chunk_size: int):
        cfg.validate(chunk_size)
        self.cfg, self.H = cfg, chunk_size
        self.rtc_processor = None  # set when RTC is installed on the policy
        self.guidance = None  # guidance.qgf.QGFGuidance / agf_official.OfficialAGFGuidance: guidance inside the Euler loop
        self.scorer = None  # guidance.qgf.CriticScorer: Q̄ of every generated chunk (logging only)
        self.record_observations = False  # keep the policy's image / state input of every chunk (critic data)
        self.record_step_observations = False  # keep the critic-resolution images of every env step (EXP014: o_t and o_{t+d})
        self.warmed_up = False  # warm-up predictions done (once per process)
        self.action_mean = self.action_std = None  # set from the policy postprocessor (for hold actions)
        self.episode: dict[str, Any] | None = None

    # ------------------------------------------------------------------ setup
    def set_action_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.action_mean, self.action_std = mean.detach().float().cpu(), std.detach().float().cpu()

    def _hold(self) -> np.ndarray:
        """Normalized action whose unnormalized value is a zero end-effector delta with the last gripper command."""
        env = np.zeros(7, dtype=np.float32)
        env[6] = self.episode["last_gripper_env"]
        return ((torch.from_numpy(env) - self.action_mean) / self.action_std).numpy()

    # ------------------------------------------------------------------ episode lifecycle
    def start_episode(self, action_budget: int | None = None, env_step_cap: int | None = None) -> None:
        """`action_budget` / `env_step_cap`: set by the rollout under timeout_protocol action_steps (recorded only)."""
        if self.action_mean is None:
            raise RuntimeError("action statistics not set (needed for hold actions)")
        self.episode = {"t": 0, "chunks": [], "current": None, "cur_index": 0, "pending": None,
                        "action_steps": 0, "hold_steps": 0, "action_budget": action_budget, "env_step_cap": env_step_cap,
                        "first_hold_steps": 0,
                        "executed": [], "source": [], "index": [], "last_gripper_env": -1.0,  # LIBERO no-op: open
                        "step_images": [],
                        "delays": [], "underflow_steps": 0,
                        "proc0": (self.rtc_processor.denoiser_calls, self.rtc_processor.vjp_calls) if self.rtc_processor else (0, 0),
                        "nonfinite0": self.guidance.nonfinite_grads if self.guidance is not None else 0}  # fmt: skip

    def _generate(self, policy, batch, prefix: np.ndarray | None, d_est: int) -> tuple[np.ndarray, float, dict]:
        """(chunk, latency in ms, extras). extras: `corr` = the processor's correction statistics of this chunk, `qgf` =
        the guidance log, `shadow` = the chunk sampled again from the same noise at guidance weight 0 (probe only)."""
        device = next(policy.parameters()).device
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        kwargs = {}
        if self.cfg.warmup_calls and not self.warmed_up:  # CUDA / cuDNN start-up outside the measured latency
            g = torch.Generator().manual_seed(0)
            noise = torch.randn(1, self.H, policy.config.max_action_dim, generator=g)  # global RNG untouched
            ctx = torch.inference_mode(False) if (self.cfg.mode == "rtc" or self.guidance is not None) else torch.inference_mode()
            with ctx, torch.no_grad():
                for _ in range(int(self.cfg.warmup_calls)):
                    if self.guidance is not None:
                        self.guidance.begin_chunk(batch)  # the hook is active in warm-up calls too
                    policy.predict_action_chunk(batch, noise=noise.clone())
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.warmed_up = True
        if self.cfg.first_chunk_noise_seed is not None and self.episode["current"] is None:
            g = torch.Generator().manual_seed(int(self.cfg.first_chunk_noise_seed))
            kwargs["noise"] = torch.randn(1, self.H, policy.config.max_action_dim, generator=g)  # global RNG untouched
        shadow = self.cfg.shadow_unguided and self.guidance is not None
        shadow_rtc = bool(self.cfg.shadow_rtc_betas) and prefix is not None
        if shadow_rtc and self.guidance is not None:
            raise RuntimeError("execution.shadow_rtc_betas probes RTC alone (no value guidance)")
        rng_before = _rng_state() if (shadow or shadow_rtc) else None
        if self.rtc_processor is not None:
            self.rtc_processor.begin_chunk()
        start = time.perf_counter()
        if self.cfg.mode == "rtc" or self.guidance is not None:
            # Guided sampling needs autograd: leave the rollout's inference_mode (LeRobot's own RTC path does the same,
            # inference/prediction.py:chunk_inference_context); the guidance enables grad locally.
            with torch.inference_mode(False), torch.no_grad():
                if prefix is not None:
                    kwargs.update({"inference_delay": d_est, "execution_horizon": len(prefix),
                                   "prev_chunk_left_over": torch.from_numpy(prefix).to(device)[None]})  # fmt: skip
                if self.guidance is not None:
                    self.guidance.begin_chunk(batch)  # critic image encoding counts as guidance cost
                actions = policy.predict_action_chunk(batch, **kwargs)
        else:
            actions = policy.predict_action_chunk(batch, **kwargs)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - start) * 1e3
        if actions.shape[0] != 1:
            raise ValueError("ChunkScheduler supports batch_size=1 only")
        extras: dict[str, Any] = {}
        if self.rtc_processor is not None and (corr := self.rtc_processor.end_chunk()) is not None:
            extras["corr"] = corr
        if self.guidance is not None:
            extras["qgf"] = self.guidance.end_chunk()
        if shadow:  # same observation, noise and RTC prefix, value guidance at weight 0; counters and RNG are restored
            rng_after, weight, calls = _rng_state(), self.guidance.weight, self.guidance.critic_calls
            proc = self.rtc_processor
            proc_calls = (proc.denoiser_calls, proc.vjp_calls) if proc is not None else None
            _set_rng_state(rng_before)
            self.guidance.weight = 0.0
            with torch.inference_mode(False), torch.no_grad():
                self.guidance.begin_chunk(batch)
                plain = policy.predict_action_chunk(batch, **kwargs)
            self.guidance.end_chunk()
            self.guidance.weight, self.guidance.critic_calls = weight, calls
            if proc is not None:
                proc.denoiser_calls, proc.vjp_calls = proc_calls
            _set_rng_state(rng_after)
            extras["shadow"] = plain[0].detach().float().cpu().numpy()
        if shadow_rtc:
            extras["shadow_rtc"] = self._shadow_rtc(policy, batch, kwargs, rng_before)
        return actions[0].detach().float().cpu().numpy(), latency_ms, extras

    def _shadow_rtc(self, policy, batch, kwargs: dict, rng_before: tuple) -> dict:
        """Probe: the chunk just sampled, sampled again at each of cfg.shadow_rtc_betas from the same observation, noise,
        prefix and delay estimate; only the processor's max guidance weight changes (0 is exact: the correction is
        multiplied by 0). Untimed; the RNG, the processor's counters and its weight are restored."""
        proc = self.rtc_processor
        rng_after, beta, calls = _rng_state(), proc.rtc_config.max_guidance_weight, (proc.denoiser_calls, proc.vjp_calls)
        out: dict[str, list] = {"actions": [], "corr": []}
        for b in self.cfg.shadow_rtc_betas:
            _set_rng_state(rng_before)
            proc.rtc_config.max_guidance_weight = float(b)
            proc.begin_chunk()
            with torch.inference_mode(False), torch.no_grad():
                chunk = policy.predict_action_chunk(batch, **kwargs)
            out["actions"].append(chunk[0].detach().float().cpu().numpy())
            out["corr"].append(proc.end_chunk())
        proc.rtc_config.max_guidance_weight = beta
        proc.denoiser_calls, proc.vjp_calls = calls
        _set_rng_state(rng_after)
        return out

    def _request(self, policy, batch) -> None:
        ep, cfg = self.episode, self.cfg
        cur = ep["chunks"][ep["current"]] if ep["current"] is not None else None
        prefix = cur["actions"][ep["cur_index"]:].copy() if (cur is not None and cfg.mode == "rtc") else None
        if cfg.delay_source == "fixed":
            d_est = cfg.delay
        else:
            init = cfg.delay if cfg.initial_delay is None else cfg.initial_delay
            d_est = max(ep["delays"][-cfg.delay_buffer:] or [init])
        if prefix is not None:
            d_est = min(d_est, len(prefix))
        actions, latency_ms, extras = self._generate(policy, batch, prefix, d_est)
        first = cur is None
        if cfg.mode == "sync" or (first and not cfg.first_chunk_delay):
            d_actual = 0
        elif cfg.delay_source == "fixed":
            d_actual = cfg.delay
        else:
            d_actual = delay_steps(latency_ms, cfg.control_hz)
        if not first:
            ep["delays"].append(d_actual)
        start_index = 0 if cfg.mode in ("sync", "delayed_sync") else d_actual
        chunk = {"id": len(ep["chunks"]), "actions": actions, "request_step": ep["t"], "release_step": ep["t"] + d_actual,
                 "request_index": None if first else ep["cur_index"], "start_index": start_index if not first else 0,
                 "d_est": None if first else d_est, "d_actual": d_actual, "latency_ms": latency_ms,
                 "guided": prefix is not None, "prefix_len": None if prefix is None else len(prefix), **extras}  # fmt: skip
        if self.scorer is not None:  # after timing: scoring is logging, not part of the policy's latency
            h = self.scorer.h
            starts = (0,) if (chunk["start_index"] == 0 or chunk["start_index"] + h > self.H) else (0, chunk["start_index"])
            chunk["q"] = self.scorer.score(batch, actions, starts)
        if self.record_observations:
            from qguided_rtc.guidance.qgf import IMAGE_KEYS, STATE_KEY

            # lerobot/smolvla_libero: camera1 / camera2 (EXP004); other policies: their own camera keys, sorted
            keys = IMAGE_KEYS if all(k in batch for k in IMAGE_KEYS) else tuple(sorted(k for k in batch if k.startswith("observation.images.")))
            chunk["obs_images"] = np.stack([(batch[k][0].permute(1, 2, 0).float().cpu().numpy() * 255.0).round().astype(np.uint8)
                                            for k in keys])  # (V, H, W, 3), exactly the policy input x 255  # fmt: skip
            chunk["obs_state"] = batch[STATE_KEY][0].float().cpu().numpy()
        ep["chunks"].append(chunk)
        if d_actual == 0:
            ep["current"], ep["cur_index"] = chunk["id"], chunk["start_index"]
        else:
            ep["pending"] = chunk["id"]

    def select_action(self, policy, batch) -> torch.Tensor:
        ep, cfg = self.episode, self.cfg
        t = ep["t"]
        if self.record_step_observations:  # o_t: the observation the action of env step t is chosen under
            ep["step_images"].append(step_images(batch))
        if ep["pending"] is not None and t >= ep["chunks"][ep["pending"]]["release_step"]:
            new = ep["chunks"][ep["pending"]]
            ep["current"], ep["cur_index"], ep["pending"] = new["id"], new["start_index"], None
        if ep["pending"] is None and (ep["current"] is None or ep["cur_index"] >= cfg.horizon):
            self._request(policy, batch)
        hold = False
        if ep["pending"] is not None and (cfg.mode == "delayed_sync" or ep["current"] is None):
            action, source, index, hold = self._hold(), -1, -1, True  # delayed sync, or the first chunk is computed
            ep["first_hold_steps"] += ep["current"] is None
        else:
            cur = ep["chunks"][ep["current"]]
            if ep["cur_index"] < self.H:
                action, source, index = cur["actions"][ep["cur_index"]], cur["id"], ep["cur_index"]
                ep["cur_index"] += 1
            else:  # buffer underflow: the current chunk is exhausted before the next one arrived
                action, source, index, hold = self._hold(), -1, -1, True
                ep["underflow_steps"] += 1
        if not hold and self.action_std is not None:
            ep["last_gripper_env"] = float(action[6] * self.action_std[6] + self.action_mean[6])
        ep["hold_steps" if hold else "action_steps"] += 1
        ep["executed"].append(np.asarray(action, dtype=np.float32))
        ep["source"].append(source)
        ep["index"].append(index)
        ep["t"] = t + 1
        device = next(policy.parameters()).device
        return torch.from_numpy(np.asarray(action, dtype=np.float32)).to(device)[None]

    def budget_exhausted(self) -> bool:
        """action_steps protocol: the episode's non-hold action budget has been executed."""
        ep = self.episode
        return ep is not None and ep["action_budget"] is not None and ep["action_steps"] >= ep["action_budget"]

    # ------------------------------------------------------------------ records and metrics
    def end_episode(self, n_steps: int, env_actions: np.ndarray | None, save_path: Path | None) -> dict[str, Any]:
        ep, cfg, H = self.episode, self.cfg, self.H
        executed = np.stack(ep["executed"][:n_steps]) if ep["executed"] else np.zeros((0, 7), np.float32)
        source = np.asarray(ep["source"][:n_steps])
        index = np.asarray(ep["index"][:n_steps])
        chunks = ep["chunks"]
        boundary7, boundary6, overlap, frozen = [], [], [], []
        for k in range(1, len(chunks)):
            c, p = chunks[k], chunks[k - 1]
            r = c["request_index"]
            if r is not None:
                end = H - r
                diff = np.linalg.norm(c["actions"][:end] - p["actions"][r:r + end], axis=1) if end > 0 else np.array([])
                s0 = min(c["start_index"], end)
                if s0 > 0:
                    frozen.append(float(diff[:s0].mean()))
                if end > s0:
                    overlap.append(float(diff[s0:end].mean()))
            pos = np.flatnonzero(source == c["id"])
            if pos.size:
                prev = np.flatnonzero((source != c["id"]) & (source >= 0) & (np.arange(len(source)) < pos[0]))
                if prev.size:
                    jump = executed[pos[0]] - executed[prev[-1]]
                    boundary7.append(float(np.linalg.norm(jump)))
                    boundary6.append(float(np.linalg.norm(jump[:6])))
        same = (source[1:] == source[:-1]) & (source[1:] >= 0)
        within = np.linalg.norm(np.diff(executed, axis=0), axis=1)[same] if len(executed) > 1 else np.array([])
        later = chunks[1:]
        expected = expected_request_steps(cfg, n_steps)
        holds = int((source < 0).sum())
        requested = [c["request_step"] for c in chunks if c["request_step"] < n_steps]
        act = np.flatnonzero(source >= 0)
        req_of = np.array([c["request_step"] for c in chunks], dtype=float)
        proc_now = (self.rtc_processor.denoiser_calls, self.rtc_processor.vjp_calls) if self.rtc_processor else (0, 0)
        guided = [c for c in later if c["guided"]]
        summary = {
            "execution_mode": cfg.mode, "delay_source": cfg.delay_source, "fixed_delay": cfg.delay if cfg.delay_source == "fixed" else None,
            "n_chunks": len(chunks), "hold_steps": holds, "underflow_steps": int(ep["underflow_steps"]),
            "waiting_time_ratio": holds / n_steps if n_steps else np.nan,
            "executed_chunk_actions": int((source >= 0).sum()),
            "boundary_jump_mean": float(np.mean(boundary7)) if boundary7 else np.nan,
            "boundary_jump_max": float(np.max(boundary7)) if boundary7 else np.nan,
            "boundary_jump_arm_mean": float(np.mean(boundary6)) if boundary6 else np.nan,
            "within_chunk_jump_mean": float(within.mean()) if within.size else np.nan,
            "overlap_error_mean": float(np.mean(overlap)) if overlap else np.nan,
            "frozen_prefix_error_mean": float(np.mean(frozen)) if frozen else np.nan,
            "obs_to_action_latency_steps": float(np.mean([c["release_step"] - c["request_step"] for c in later])) if later else np.nan,
            "delay_actual_mean": float(np.mean([c["d_actual"] for c in later])) if later else np.nan,
            "delay_actual_max": int(max(c["d_actual"] for c in later)) if later else None,
            "deadline_misses": int(sum(c["d_actual"] > c["d_est"] for c in guided)) if cfg.delay_source == "measured" else 0,
            "guided_chunks": len(guided),
            "denoiser_calls_rtc": proc_now[0] - ep["proc0"][0], "vjp_calls": proc_now[1] - ep["proc0"][1],
            "request_steps_ok": None if expected is None else [c["request_step"] for c in chunks] == expected,
            "timeout_protocol": cfg.timeout_protocol, "action_budget": ep["action_budget"], "env_step_cap": ep["env_step_cap"],
            "first_chunk_hold_steps": int(ep["first_hold_steps"]),
            "late_chunks": int(sum(c["d_actual"] > cfg.horizon for c in later)),  # d > s (async: re-plan every d steps)
            "replan_interval_mean": float(np.mean(np.diff(requested))) if len(requested) > 1 else np.nan,
            "action_age_mean": float(np.mean(act - req_of[source[act]])) if act.size else np.nan,  # steps since the chunk's obs
            **self._critic_summary(chunks), **self._correction_summary(chunks, source, index),
        }  # fmt: skip
        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            pad = lambda key: np.array([np.nan if c[key] is None else c[key] for c in chunks], dtype=float)  # noqa: E731
            np.savez_compressed(
                save_path, executed_actions_norm=executed, executed_source_chunk=source, executed_chunk_index=index,
                executed_actions_env=np.zeros((0, 7)) if env_actions is None else env_actions,
                chunks_norm=np.stack([c["actions"] for c in chunks]) if chunks else np.zeros((0, H, 7)),
                chunk_request_step=pad("request_step"), chunk_release_step=pad("release_step"),
                chunk_request_index=pad("request_index"), chunk_start_index=pad("start_index"),
                chunk_d_est=pad("d_est"), chunk_d_actual=pad("d_actual"), chunk_latency_ms=pad("latency_ms"),
                chunk_guided=np.array([c["guided"] for c in chunks]), chunk_prefix_len=pad("prefix_len"),
                action_mean=self.action_mean.numpy(), action_std=self.action_std.numpy(),
                config=np.array([cfg.mode, cfg.horizon, cfg.delay, cfg.delay_source, cfg.control_hz], dtype=object),
                timeout_protocol=np.array(cfg.timeout_protocol),
                action_budget=np.array(-1 if ep["action_budget"] is None else ep["action_budget"]),
                env_step_cap=np.array(-1 if ep["env_step_cap"] is None else ep["env_step_cap"]),
                **self._critic_arrays(chunks), **self._correction_arrays(chunks),
            )  # fmt: skip
        return summary

    def _correction_summary(self, chunks: list[dict], source: np.ndarray, index: np.ndarray) -> dict[str, Any]:
        """RTC / value correction norms, and how much of the value-guided window was executed.

        The window is chunk indices [o, o + h) with o = the chunk's `value_window_start` (0, or the frozen boundary with a
        delay-aligned window). `value_disp_executed_fraction`: share of the direct value-guidance displacement (norm per
        chunk index, summed over the chunks) that lies on actions the robot executed; `_later` excludes the first chunk.
        """
        corr = [(c, c["corr"]) for c in chunks if "corr" in c]
        if not corr:
            return {}
        mean = lambda key, rows: float(np.nanmean([x[key] for _, x in rows])) if rows else np.nan  # noqa: E731
        with_rtc = [(c, x) for c, x in corr if x["rtc_steps"]]
        valued = [(c, x) for c, x in corr if x["value_disp_by_index"].sum() > 0]
        both = [(c, x) for c, x in valued if x["rtc_steps"] and np.isfinite(x["rtc_value_cosine"])]
        out = {"rtc_corr_norm_mean": mean("rtc_corr_norm", with_rtc), "rtc_corr_norm_region_mean": mean("rtc_corr_norm_region", with_rtc),
               "rtc_velocity_ratio_mean": mean("rtc_velocity_ratio", with_rtc), "value_corr_norm_mean": mean("value_corr_norm", valued),
               "rtc_value_cosine_mean": mean("rtc_value_cosine", both), "rtc_value_disp_cosine_mean": mean("disp_cosine", both),
               "value_corr_outside_max": float(max(x["value_corr_outside_max"] for _, x in corr)),
               # hard mask / delay-aligned window (EXP010 Phase C): what the mask removed, and windows that did not fit
               "value_corr_norm_premask_mean": mean("value_corr_norm_premask", corr), "value_corr_norm_applied_mean": mean("value_corr_norm_applied", corr),
               "value_frozen_max": float(max(x["value_frozen_max"] for _, x in corr)),
               "value_skipped_chunks": int(sum(x["value_skipped_steps"] > 0 for _, x in corr)),
               "value_window_start_mean": mean("value_window_start", [(c, x) for c, x in valued if c["id"] > 0])}  # fmt: skip
        for suffix, rows in (("", valued), ("_later", [(c, x) for c, x in valued if c["id"] > 0])):
            generated = executed = 0
            disp_all = disp_exec = 0.0
            for c, x in rows:
                disp = x["value_disp_by_index"]
                done = np.zeros(len(disp), bool)
                rel = index[source == c["id"]] - x["value_window_start"]  # position inside the value-guided window
                done[rel[(rel >= 0) & (rel < len(disp))]] = True
                generated, executed = generated + len(disp), executed + int(done.sum())
                disp_all, disp_exec = disp_all + float(disp.sum()), disp_exec + float(disp[done].sum())
            out.update({f"guided_region_generated{suffix}": generated, f"guided_region_executed{suffix}": executed,
                        f"value_disp_executed_fraction{suffix}": disp_exec / disp_all if disp_all > 0 else np.nan})  # fmt: skip
        return out

    def _correction_arrays(self, chunks: list[dict]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        if any("corr" in c for c in chunks):
            h = next(len(c["corr"]["value_disp_by_index"]) for c in chunks if "corr" in c)
            for key in ("rtc_steps", "rtc_corr_norm", "rtc_corr_norm_region", "value_corr_norm", "value_corr_outside_max",
                        "rtc_velocity_ratio", "rtc_velocity_ratio_region", "value_velocity_ratio_region", "rtc_value_cosine",
                        "rtc_value_cosine_min", "disp_cosine", "value_window_start", "frozen_indices", "value_skipped_steps",
                        "value_corr_norm_premask", "value_corr_norm_applied", "value_frozen_max"):  # fmt: skip
                out[f"chunk_{key}"] = np.array([c.get("corr", {}).get(key, np.nan) for c in chunks], dtype=float)
            for key, width in (("rtc_disp_by_index", self.H), ("value_disp_by_index", h), ("net_disp_by_index", h)):
                out[f"chunk_{key}"] = np.stack([c["corr"][key] if "corr" in c else np.full(width, np.nan) for c in chunks])
            steps = max(len(c["corr"]["velocity_norm_by_step"]) for c in chunks if "corr" in c)
            for key in ("rtc_corr_norm_by_step", "velocity_norm_by_step", "rtc_flow_time_by_step", "rtc_weight_by_step"):  # NaN: no such step
                out[f"chunk_{key}"] = np.stack([_padded(c["corr"][key] if "corr" in c else (), steps) for c in chunks])
        if any("shadow_rtc" in c for c in chunks):  # probe: the same chunk at other max guidance weights, (chunk, weight, ...)
            probe = next(c["shadow_rtc"] for c in chunks if "shadow_rtc" in c)
            steps, betas = len(probe["corr"][0]["velocity_norm_by_step"]), self.cfg.shadow_rtc_betas
            out["shadow_rtc_betas"] = np.array(betas, dtype=float)
            out["chunk_shadow_rtc_actions"] = np.stack([np.stack(c["shadow_rtc"]["actions"]) if "shadow_rtc" in c
                                                        else np.full((len(betas), *probe["actions"][0].shape), np.nan, np.float32) for c in chunks])  # fmt: skip
            for key, width in (("rtc_corr_norm_by_step", steps), ("velocity_norm_by_step", steps), ("rtc_weight_by_step", steps),
                               ("rtc_disp_by_index", self.H)):  # fmt: skip
                out[f"chunk_shadow_rtc_{key}"] = np.stack([
                    np.stack([_padded(x[key], width) for x in c["shadow_rtc"]["corr"]]) if "shadow_rtc" in c
                    else np.full((len(betas), width), np.nan) for c in chunks])  # fmt: skip
        if any("shadow" in c for c in chunks):  # probe: |guided chunk - chunk at guidance weight 0| per chunk index
            out["chunk_shadow_delta_by_index"] = np.stack([
                np.linalg.norm(c["actions"] - c["shadow"], axis=1) if "shadow" in c else np.full(self.H, np.nan) for c in chunks])  # fmt: skip
        return out

    def _critic_summary(self, chunks: list[dict]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.scorer is not None and chunks:
            q0 = [c["q"].get("q0", np.nan) for c in chunks]
            qx = [c["q"][f"q{c['start_index']}"] for c in chunks if c["start_index"] > 0 and f"q{c['start_index']}" in c["q"]]
            out.update(q_first_chunk=q0[0], q_chunk_mean=float(np.nanmean(q0)),
                       q_executed_window_mean=float(np.mean(qx)) if qx else np.nan)  # fmt: skip
        if self.guidance is not None and chunks:
            g = [c["qgf"] for c in chunks if c.get("qgf", {}).get("guided_steps")]
            mean = lambda k: float(np.mean([x.get(k, np.nan) for x in g])) if g else np.nan  # noqa: E731
            out.update(qgf_weight=self.guidance.weight, critic_calls=int(sum(x["guided_steps"] for x in g)),
                       critic_ms_total=float(sum(c["qgf"]["critic_ms"] for c in chunks)),
                       guidance_norm_mean=mean("guidance_norm"), base_velocity_norm_mean=mean("base_velocity_norm"),
                       q_grad_norm_mean=mean("q_grad_norm"),
                       q_tweedie_gain_mean=float(np.mean([x["q_tweedie_last"] - x["q_tweedie_first"] for x in g])) if g else np.nan,
                       committed_grad_fraction_mean=mean("committed_grad_fraction"),
                       qgf_nonfinite_steps=int(self.guidance.nonfinite_grads - self.episode["nonfinite0"]))  # fmt: skip
            if g and "guidance_velocity_ratio" in g[0]:  # official QGF / AGF adapter: guided-region norms and its clip / clamp
                out.update(guidance_velocity_ratio_mean=mean("guidance_velocity_ratio"),
                           guidance_velocity_ratio_max=float(np.max([x["guidance_velocity_ratio_max"] for x in g])),
                           clip_active_steps=int(sum(x["clip_active_steps"] for x in g)))  # fmt: skip
        return out

    def _critic_arrays(self, chunks: list[dict]) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        if self.scorer is not None and chunks:
            out["chunk_q"] = np.array([c["q"].get("q0", np.nan) for c in chunks], dtype=float)
            out["chunk_q_std"] = np.array([c["q"].get("q0_std", np.nan) for c in chunks], dtype=float)
            out["chunk_q_executed_window"] = np.array([c["q"].get(f"q{c['start_index']}", np.nan) for c in chunks], dtype=float)
        if self.guidance is not None and chunks:
            for key in ("guidance_norm", "base_velocity_norm", "q_grad_norm", "q_tweedie_first", "q_tweedie_last",
                        "critic_ms", "committed_grad_fraction", "guided_steps", "guidance_velocity_ratio",
                        "guidance_velocity_ratio_max", "clip_active_steps", "region_guidance_norm", "region_velocity_norm"):  # fmt: skip
                out[f"chunk_{key}"] = np.array([c.get("qgf", {}).get(key, np.nan) for c in chunks], dtype=float)
        if self.record_step_observations and self.episode["step_images"]:
            # (env steps, V, 64, 64, 3) uint16: the critic's input images x STEP_IMAGE_SCALE; one entry per select_action call,
            # which can be one more than the episode's env steps (the call after the last step); index t = observation o_t
            out["step_images"] = np.stack(self.episode["step_images"])
            out["step_image_scale"] = np.array(STEP_IMAGE_SCALE)
        if self.record_observations and chunks:
            out["obs_images"] = np.stack([c["obs_images"] for c in chunks])  # (n_chunks, V, H, W, 3) uint8
            out["obs_state"] = np.stack([c["obs_state"] for c in chunks])  # (n_chunks, state_dim), normalised
        return out
