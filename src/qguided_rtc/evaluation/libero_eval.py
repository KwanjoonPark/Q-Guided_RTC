"""Run the official LeRobot LIBERO evaluation (``lerobot-eval``) from a project YAML config.

What this adds on top of ``lerobot-eval`` -- and nothing else:
  * a unique, never-overwritten run directory  $QRTC_OUTPUT_ROOT/<EXP>/<benchmark>/<method>/seed_<s>/run_<id>/
  * config_resolved.yaml, metadata.json (git / versions / hardware / checkpoint), stdout.log, stderr.log
  * CUDA-synchronised latency and GPU-memory measurements (see instrumentation.py)
  * episodes.csv, latency.csv and summary.json derived from the run

The evaluation itself is ``lerobot.scripts.lerobot_eval.eval_main`` called with a config parsed from the
exact CLI arguments that are logged in config_resolved.yaml, so the run can be repeated with plain
``lerobot-eval`` as well (videos and eval_info.json are written by LeRobot into the same directory).

Usage:  python -m qguided_rtc.evaluation.libero_eval --config configs/experiment/smoke_test.yaml
"""

# No `from __future__ import annotations`: LeRobot's parser.wrap() reads the runtime annotation of the
# wrapped function's first argument to pick the config class.
import argparse
import contextlib
import csv
import dataclasses
import datetime as dt
import json
import os
import sys
import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from qguided_rtc.evaluation.instrumentation import EvalRecorder
from qguided_rtc.utils.config import load_experiment_config
from qguided_rtc.utils.provenance import git_state, package_versions, system_info

REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------------------------- logging
class _FdTee:
    """Duplicate everything written to an OS file descriptor (incl. C extensions) into a log file."""

    def __init__(self, fd: int, path: Path):
        self.fd = fd
        self.saved = os.dup(fd)
        read_end, write_end = os.pipe()
        os.dup2(write_end, fd)
        os.close(write_end)
        self.read_end = read_end
        self.file = open(path, "wb")  # noqa: SIM115 - closed in close()
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()

    def _pump(self) -> None:
        while chunk := os.read(self.read_end, 1 << 16):
            os.write(self.saved, chunk)
            self.file.write(chunk)
            self.file.flush()

    def close(self) -> None:
        os.dup2(self.saved, self.fd)  # drops the pipe's last write end -> reader sees EOF
        self.thread.join(timeout=10)
        os.close(self.read_end)
        os.close(self.saved)
        self.file.close()


@contextlib.contextmanager
def tee_std_streams(run_dir: Path):
    sys.stdout.flush()
    sys.stderr.flush()
    tees = [_FdTee(1, run_dir / "stdout.log"), _FdTee(2, run_dir / "stderr.log")]
    try:
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        for tee in tees:
            tee.close()


# ---------------------------------------------------------------------------------------------- config
def build_lerobot_eval_args(cfg: dict[str, Any], run_dir: Path) -> list[str]:
    """Translate the project config into ``lerobot-eval`` CLI arguments."""
    policy, benchmark, method, scope = cfg["policy"], cfg["benchmark"], cfg["method"], cfg["eval"]
    args = [
        f"--policy.path={policy['checkpoint']['repo_id']}",
        f"--policy.pretrained_revision={policy['checkpoint']['revision']}",
        f"--policy.device={policy['device']}",
    ]
    args += [f"--policy.{key}={value}" for key, value in (method.get("policy_overrides") or {}).items()]
    env = dict(benchmark["env"])
    args += [f"--env.type={env.pop('type')}", f"--env.task={','.join(scope['suites'])}"]
    if scope.get("task_ids") is not None:
        args.append(f"--env.task_ids={json.dumps(scope['task_ids'])}")
    args += [f"--env.{key}={_cli_value(value)}" for key, value in env.items() if value is not None]
    args += [
        f"--eval.n_episodes={scope['n_episodes']}",
        f"--eval.batch_size={scope['batch_size']}",
        f"--eval.use_async_envs={_cli_value(scope['use_async_envs'])}",
        f"--seed={cfg['seed']}",
        f"--rename_map={json.dumps(policy['rename_map'])}",
        f"--output_dir={run_dir}",
    ]
    return args


def _cli_value(value: Any) -> str:
    return str(value).lower() if isinstance(value, bool) else str(value)


def _parse_lerobot_config(args: list[str]):
    """Parse ``lerobot-eval`` arguments exactly like the CLI does (LeRobot reads some from sys.argv)."""
    from lerobot.configs import parser
    from lerobot.configs.eval import EvalPipelineConfig

    sys.argv = ["lerobot-eval", *args]

    @parser.wrap()
    def _parse(cfg: EvalPipelineConfig) -> EvalPipelineConfig:
        return cfg

    return _parse()


def check_policy_expectations(cfg: dict[str, Any], lerobot_cfg) -> dict[str, Any]:
    """Fail fast if the loaded checkpoint config differs from what configs/policy/*.yaml documents."""
    expected = dict(cfg["policy"].get("expected") or {})
    expected.update(cfg["method"].get("policy_overrides") or {})
    actual = {key: getattr(lerobot_cfg.policy, key) for key in expected}
    mismatches = {k: (expected[k], actual[k]) for k in expected if _to_plain(actual[k]) != _to_plain(expected[k])}
    if mismatches:
        raise ValueError(f"Checkpoint config differs from configs/policy expectations: {mismatches}")
    return actual


def _to_plain(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=str))


# ---------------------------------------------------------------------------------------------- results
def _stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "p95": None, "std": None, "min": None, "max": None}
    arr = np.asarray(values, dtype=float)
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def _latency_block(calls: list[dict[str, Any]]) -> dict[str, Any]:
    chunk_calls = [c for c in calls if c["chunk_generated"]]
    steady = [c for c in chunk_calls if not c["is_warmup"]]
    return {
        "inference_latency_ms": _stats([c["chunk_ms"] for c in steady]),
        "policy_forward_ms": _stats([c["sample_actions_ms"] for c in steady]),
        "select_action_chunk_step_ms": _stats([c["select_action_ms"] for c in steady]),
        "select_action_queue_pop_ms": _stats([c["select_action_ms"] for c in calls if not c["chunk_generated"]]),
        "select_action_all_steps_ms": _stats([c["select_action_ms"] for c in calls if not c["is_warmup"]]),
        "warmup_chunk_ms": [c["chunk_ms"] for c in chunk_calls if c["is_warmup"]],
    }


def videos_per_task(cfg: dict[str, Any]) -> int:
    """Episodes rendered per task. Project default (2026-11-27): every episode ('all'); LeRobot alone renders 10."""
    value = cfg["output"].get("videos_per_task", "all")
    return cfg["eval"]["n_episodes"] if value in (None, "all") else int(value)


def termination_reason(success: bool, n_steps: int, max_steps: int, action_steps: int | None = None,
                       action_budget: int | None = None) -> str:
    """`max_steps` is the env-step limit in force; under timeout_protocol action_steps the timeout is the action budget
    and reaching `max_steps` (the safety cap) is recorded separately."""
    if success:
        return "success"  # LIBERO check_success() became true; LeRobot terminates the episode
    if action_budget is not None:
        if action_steps is not None and action_steps >= action_budget:
            return "timeout"  # executed the suite's non-hold action budget
        if n_steps >= max_steps:
            return "safety_cap"  # env-step safety cap before the action budget was used up
        return "terminated_without_success"
    if n_steps >= max_steps:
        return "timeout"  # reached the suite's step cap
    return "terminated_without_success"


def task_episode_rows(run_dir: Path, recorder: EvalRecorder, cfg: dict[str, Any], key: tuple[str, int]) -> list[dict]:
    """episodes.csv rows of one finished task: LeRobot's official success + our per-episode measurements."""
    suite, task_id = key
    official = recorder.official[key]
    successes = official["successes"]
    videos = official.get("video_paths") or []
    description = next((t["task_description"] for t in recorder.tasks if (t["suite"], t["task_id"]) == key), None)
    execution = cfg["method"].get("execution")
    horizon = execution["horizon"] if execution else recorder.policy_config["n_action_steps"]
    chunk_size = recorder.policy_config["chunk_size"]
    rendered_limit = videos_per_task(cfg)
    calls_by_rollout: dict[int, list[dict]] = {}
    for call in recorder.calls:
        if (call["suite"], call["task_id"]) == key and call["chunk_generated"]:
            calls_by_rollout.setdefault(call["rollout_index"], []).append(call)
    rows = []
    for ep in recorder.episodes:
        if (ep["suite"], ep["task_id"]) != key or ep["episode_index"] >= len(successes):
            continue  # other task, or padding env of a partially filled last batch (not counted by LeRobot)
        index = ep["episode_index"]
        chunk_calls = calls_by_rollout.get(ep["rollout_index"], [])
        success = bool(successes[index])
        generated = len(chunk_calls) * chunk_size
        executed = ep.get("executed_chunk_actions", ep["n_steps"])  # scheduler: hold steps are not policy actions
        if "request_steps_ok" in ep:  # chunk scheduler: analytic request schedule (None for measured delays)
            replan_ok = ep["request_steps_ok"]
        else:
            replan_ok = [c["step"] for c in chunk_calls] == list(range(0, ep["n_steps"], horizon))
        rows.append(
            {
                "experiment_id": cfg["experiment_id"],
                "method": cfg["method"]["name"],
                "execution_horizon": horizon,
                "chunk_size": chunk_size,
                "suite": suite,
                "task_id": task_id,
                "task_description": description,
                "episode_index": index,
                "episode_id": f"{suite}/{task_id}/{index}",
                "init_state_index": ep.get("init_state_index", index),  # default LiberoEnv order: = episode index
                "seed": ep["seed"],
                "sampling_seed": ep["sampling_seed"],
                "success": success,
                "success_check": ep["success_check"],
                "termination_reason": termination_reason(success, ep["n_steps"], ep["max_steps"], ep.get("executed_chunk_actions"),
                                                         ep.get("action_budget")),
                "n_steps": ep["n_steps"],
                "max_steps": ep["max_steps"],
                "n_policy_calls": len(chunk_calls),
                "generated_actions": generated,
                "executed_actions": executed,
                "unused_actions": generated - executed,
                "action_utilization": executed / generated if generated else None,
                "inference_time_s": sum(c["chunk_ms"] for c in chunk_calls) / 1e3,
                "includes_warmup_chunk": any(c["is_warmup"] for c in chunk_calls),
                "replan_steps_ok": replan_ok,
                "episode_wall_s": ep["rollout_wall_s"],
                "rendered": index < rendered_limit,
                "action_min": ep["action_min"],
                "action_max": ep["action_max"],
                "action_nonfinite": ep["action_nonfinite"],
                "init_obs_fingerprint": ep["init_obs_fingerprint"],
                "first_chunk_fingerprint": ep["first_chunk_fingerprint"],
                **_video_columns(run_dir, cfg, videos[index] if index < len(videos) else None),
                **{k: ep[k] for k in SCHEDULER_FIELDS if k in ep},
                "trajectory_path": f"trajectories/{suite}_{task_id}/episode_{ep['rollout_index']}.npz" if execution else "",
            }
        )
    return rows


SCHEDULER_FIELDS = (
    "execution_mode", "delay_source", "fixed_delay", "n_chunks", "hold_steps", "underflow_steps", "waiting_time_ratio",
    "boundary_jump_mean", "boundary_jump_max", "boundary_jump_arm_mean", "within_chunk_jump_mean", "overlap_error_mean",
    "frozen_prefix_error_mean", "obs_to_action_latency_steps", "delay_actual_mean", "delay_actual_max",
    "deadline_misses", "guided_chunks", "denoiser_calls_rtc", "vjp_calls", "request_steps_ok",
    "timeout_protocol", "action_budget", "env_step_cap", "first_chunk_hold_steps", "late_chunks", "replan_interval_mean",
    "action_age_mean",
    "q_first_chunk", "q_chunk_mean", "q_executed_window_mean", "qgf_weight", "critic_calls", "critic_ms_total",
    "guidance_norm_mean", "base_velocity_norm_mean", "q_grad_norm_mean", "q_tweedie_gain_mean",
    "committed_grad_fraction_mean", "qgf_nonfinite_steps",
    "guidance_velocity_ratio_mean", "guidance_velocity_ratio_max", "clip_active_steps",
    "rtc_corr_norm_mean", "rtc_corr_norm_region_mean", "rtc_velocity_ratio_mean", "value_corr_norm_mean",
    "rtc_value_cosine_mean", "rtc_value_disp_cosine_mean", "value_corr_outside_max",
    "guided_region_generated", "guided_region_executed", "value_disp_executed_fraction",
    "guided_region_generated_later", "guided_region_executed_later", "value_disp_executed_fraction_later",
    "value_corr_norm_premask_mean", "value_corr_norm_applied_mean", "value_frozen_max", "value_skipped_chunks", "value_window_start_mean",
)  # fmt: skip
OFFICIAL_GUIDANCE = {"official_qgf": "qgf", "official_agf": "agf"}  # guidance.type -> mode of guidance.agf_official


def _video_columns(run_dir: Path, cfg: dict[str, Any], lerobot_path: str | None) -> dict[str, str]:
    """With demo videos on, the annotated demo lives at LeRobot's path (videos/...) and the raw render is moved to
    videos_raw/... after the evaluation, so the file people open first is the annotated one."""
    if lerobot_path is None:
        return {"video_path": "", "raw_video_path": ""}
    rel = os.path.relpath(lerobot_path, run_dir)
    if not cfg["output"].get("demo_videos", True):
        return {"video_path": rel, "raw_video_path": rel}
    return {"video_path": rel, "raw_video_path": "videos_raw" + rel[len("videos"):] if rel.startswith("videos") else rel}


def move_raw_videos(run_dir: Path, cfg: dict[str, Any]) -> None:
    if cfg["output"].get("demo_videos", True) and (run_dir / "videos").is_dir():
        (run_dir / "videos").rename(run_dir / "videos_raw")  # eval_info.json keeps LeRobot's original paths


def make_task_logger(run_dir: Path, recorder: EvalRecorder, cfg: dict[str, Any]):
    """Append each finished task to tasks_completed.jsonl (fsync'd), so an interrupted job can be resumed."""
    path = run_dir / "tasks_completed.jsonl"

    def on_task_done(suite: str, task_id: int) -> None:
        key = (suite, task_id)
        official = recorder.official[key]
        calls = [c for c in recorder.calls if (c["suite"], c["task_id"]) == key and c["chunk_generated"]]
        record = {
            "suite": suite,
            "task_id": task_id,
            "method": cfg["method"]["name"],
            "official": {"successes": official["successes"], "n_episodes": len(official["successes"]),
                         "n_success": int(sum(official["successes"]))},  # fmt: skip
            "task": next(t for t in reversed(recorder.tasks) if (t["suite"], t["task_id"]) == key),
            "episodes": task_episode_rows(run_dir, recorder, cfg, key),
            "chunk_ms_steady": [c["chunk_ms"] for c in calls if not c["is_warmup"]],
            "sample_actions_ms_steady": [c["sample_actions_ms"] for c in calls if not c["is_warmup"]],
            "chunk_ms_warmup": [c["chunk_ms"] for c in calls if c["is_warmup"]],
        }
        with open(path, "a") as handle:
            handle.write(json.dumps(_to_plain(record)) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    return on_task_done


def _horizon_block(rows: list[dict[str, Any]]) -> dict[str, Any]:
    generated = sum(r["generated_actions"] for r in rows)
    executed = sum(r["executed_actions"] for r in rows)
    calls = sum(r["n_policy_calls"] for r in rows)
    return {
        "policy_calls_per_episode": _stats([r["n_policy_calls"] for r in rows]),
        "inference_time_per_episode_s": _stats([r["inference_time_s"] for r in rows]),
        "generated_actions": generated,
        "executed_actions": executed,
        "unused_actions": generated - executed,
        "action_utilization": executed / generated if generated else None,
        "policy_calls_per_100_env_steps": 100 * calls / executed if executed else None,
        "replan_steps_ok_all": all(r["replan_steps_ok"] is not False for r in rows),
        "termination_reasons": {k: sum(r["termination_reason"] == k for r in rows)
                                for k in sorted({r["termination_reason"] for r in rows})},  # fmt: skip
    }


def write_results(run_dir: Path, recorder: EvalRecorder, lerobot_cfg, cfg: dict[str, Any]) -> dict[str, Any]:
    eval_info = json.loads((run_dir / "eval_info.json").read_text())
    official = {(t["task_group"], t["task_id"]): t for t in eval_info["per_task"]}
    keys = [(t["suite"], t["task_id"]) for t in recorder.tasks]
    rows = [row for key in keys for row in task_episode_rows(run_dir, recorder, cfg, key)]
    _write_csv(run_dir / "episodes.csv", rows)
    _write_csv(run_dir / "latency.csv", recorder.calls)

    per_task = []
    for task in recorder.tasks:
        key = (task["suite"], task["task_id"])
        task_rows = [r for r in rows if (r["suite"], r["task_id"]) == key]
        task_calls = [c for c in recorder.calls if (c["suite"], c["task_id"]) == key]
        per_task.append(
            {
                **task,
                "n_episodes": official[key]["n_episodes"],
                "n_success": official[key]["n_success"],
                "success_rate": official[key]["n_success"] / official[key]["n_episodes"],
                "success_rate_ci95_pct": official[key]["pc_success_ci95"],
                "episode_wall_s": _stats([r["episode_wall_s"] for r in task_rows]),
                "episode_steps": _stats([r["n_steps"] for r in task_rows]),
                **_latency_block(task_calls),
                **_horizon_block(task_rows),
            }
        )
    overall = eval_info["overall"]
    policy_cfg = lerobot_cfg.policy
    summary = {
        "overall": {
            "n_episodes": overall["n_episodes"],
            "n_success": overall["n_success"],
            "success_rate": overall["n_success"] / overall["n_episodes"],
            "success_rate_ci95_pct": overall["pc_success_ci95"],
            "eval_wall_s": overall["eval_s"],
            "episode_wall_s": _stats([r["episode_wall_s"] for r in rows]),
            "episode_steps": _stats([r["n_steps"] for r in rows]),
            "gpu_peak_mem_allocated_gb": max((t["gpu_peak_mem_allocated_gb"] or 0) for t in recorder.tasks),
            "gpu_peak_mem_reserved_gb": max((t["gpu_peak_mem_reserved_gb"] or 0) for t in recorder.tasks),
            **_latency_block(recorder.calls),
            **_horizon_block(rows),
        },
        "per_task": per_task,
        "policy": {
            "chunk_size": policy_cfg.chunk_size,
            "n_action_steps": policy_cfg.n_action_steps,
            "num_sampling_steps": policy_cfg.num_steps,
            "action_chunk_shapes_observed": sorted(list(s) for s in recorder.chunk_shapes),
            "nonfinite_chunks": recorder.nonfinite_chunks,
            "warmup_chunks_excluded": recorder.warmup_chunks,
        },
        "evaluation": {"rng_mode": recorder.rng_mode, "videos_per_task": videos_per_task(cfg),
                       "execution": cfg["method"].get("execution"), "rtc": recorder.rtc_settings,
                       "init_state_ids": recorder.init_state_ids,
                       "critic": {f"{k[0]}/{k[1]}": v for k, v in recorder.critic_info.items()}},
        "model_load": recorder.model_load,
        "consistency": {
            "success_matches_rollout_check": all(r["success"] == r["success_check"] for r in rows),
            "episodes_rows": len(rows),
        },
    }
    (run_dir / "summary.json").write_text(json.dumps(_to_plain(summary), indent=2))
    return summary


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("")
        return
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------------------------- main
def make_run_dir(cfg: dict[str, Any]) -> tuple[str, Path]:
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    tag = f"_{cfg['run_tag']}" if cfg.get("run_tag") else ""
    run_id = f"run_{stamp}{tag}_{uuid.uuid4().hex[:6]}"
    run_dir = (
        Path(cfg["output"]["root"]) / cfg["experiment_id"] / cfg["benchmark"]["name"] / cfg["method"]["name"]
        / f"seed_{cfg['seed']}" / run_id
    )  # fmt: skip
    run_dir.mkdir(parents=True, exist_ok=False)  # never reuse / overwrite a run directory
    return run_id, run_dir


def collect_metadata(cfg: dict[str, Any], run_id: str, start: str) -> dict[str, Any]:
    workspace = Path(os.environ.get("QRTC_WORKSPACE", REPO_ROOT.parent))
    lock = yaml.safe_load((REPO_ROOT / "dependencies.lock.yaml").read_text())
    libero_lock = next(r for r in lock["repositories"] if r["name"] == "hf-libero")
    system = system_info()
    from qguided_rtc.utils.egl import describe_current_process

    system["devices"] = describe_current_process()  # physical compute GPU vs physical EGL render GPU
    return {
        "experiment_id": cfg["experiment_id"],
        "run_id": run_id,
        "status": "running",
        "start_time": start,
        "end_time": None,
        "command": [sys.executable, "-m", "qguided_rtc.evaluation.libero_eval", *sys.argv[1:]],
        "main_repo": git_state(REPO_ROOT),
        "lerobot": git_state(workspace / "third_party" / "dependencies" / "lerobot"),
        "libero": {"package": "hf-libero", "version": package_versions(("hf-libero",))["hf-libero"],
                   "git_commit": libero_lock["git_commit"], "source": libero_lock["official_url"]},  # fmt: skip
        "checkpoint": {**cfg["policy"]["checkpoint"]},
        "python": system["python"],
        "torch": system["torch"],
        "cuda": system["torch_cuda"],
        "cudnn": system["cudnn"],
        "gpu": system["gpus"],
        "nvidia_driver": system["nvidia_driver"],
        "system": system,
        "packages": package_versions(),
        "seed": cfg["seed"],
        "benchmark": cfg["benchmark"]["name"],
        "suites": cfg["eval"]["suites"],
        "task_ids": cfg["eval"]["task_ids"],
        "method": cfg["method"]["name"],
    }


def main(argv: list[str] | None = None) -> Path:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--config", required=True, help="configs/experiment/<name>.yaml")
    cli.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override, e.g. eval.n_episodes=3")
    cli.add_argument("--method", help="configs/method/<name>.yaml to use instead of the experiment's default")
    args = cli.parse_args(argv)

    cfg = load_experiment_config(args.config, args.set, groups={"method": args.method} if args.method else None)
    guidance, critic = cfg["method"]["guidance"], cfg["method"].get("critic")
    if guidance["type"] not in ("none", "qgf", *OFFICIAL_GUIDANCE):
        raise NotImplementedError(f"guidance type {guidance['type']!r} is not implemented (none | qgf | official_qgf | official_agf)")
    execution = cfg["method"].get("execution")
    if guidance["type"] in OFFICIAL_GUIDANCE and (not execution or (critic or {}).get("checkpoint_dir")):
        raise ValueError("official QGF / AGF guidance needs method.execution and no critic.checkpoint_dir (it loads the official checkpoints)")
    if guidance["type"] in OFFICIAL_GUIDANCE and cfg["method"]["rtc"]["enabled"] and cfg["method"]["rtc"]["jacobian"] != "identity":
        raise NotImplementedError("official QGF / AGF with RTC is evaluated with the identity RTC variant only (EXP010)")
    if guidance.get("window", "fixed") not in ("fixed", "delay_aligned"):
        raise ValueError(f"guidance.window must be fixed or delay_aligned, got {guidance.get('window')!r}")
    if (guidance.get("hard_mask") or guidance.get("window", "fixed") != "fixed") and not (guidance["type"] in OFFICIAL_GUIDANCE and cfg["method"]["rtc"]["enabled"]):
        raise ValueError("guidance.hard_mask / guidance.window delay_aligned need official QGF / AGF together with RTC (they refer to RTC's frozen indices)")
    if (guidance["type"] == "qgf" or (critic or {}).get("checkpoint_dir")) and not execution:
        raise ValueError("critic scoring / QGF need method.execution (chunk scheduler)")
    if guidance["type"] == "qgf" and not (critic or {}).get("checkpoint_dir"):
        raise ValueError("guidance.type qgf needs method.critic.checkpoint_dir")
    if cfg["method"]["rtc"]["enabled"] and (not execution or execution["mode"] != "rtc"):
        raise ValueError("method.rtc.enabled needs method.execution.mode == 'rtc'")
    run_id, run_dir = make_run_dir(cfg)
    start = dt.datetime.now().astimezone().isoformat()
    metadata = collect_metadata(cfg, run_id, start)
    (run_dir / "metadata.json").write_text(json.dumps(_to_plain(metadata), indent=2))

    recorder = EvalRecorder(
        warmup_chunks=cfg["latency"]["warmup_chunks"],
        rng_mode=cfg["eval"].get("rng", "global"),
        base_seed=cfg["seed"],
        videos_per_task=videos_per_task(cfg),
    )
    recorder.on_task_done = make_task_logger(run_dir, recorder, cfg)
    if cfg["eval"].get("init_state_ids") is not None:
        recorder.init_state_ids = [int(i) for i in cfg["eval"]["init_state_ids"]]
    if execution:
        from qguided_rtc.execution.chunk_scheduler import ChunkScheduler, ExecutionConfig

        exec_cfg = ExecutionConfig(**{k: v for k, v in execution.items()})
        recorder.scheduler = ChunkScheduler(exec_cfg, chunk_size=cfg["policy"]["expected"]["chunk_size"])
        recorder.trajectory_dir = run_dir / "trajectories"
        recorder.scheduler.record_observations = bool(cfg["output"].get("record_observations", False))
        recorder.scheduler.record_step_observations = bool(cfg["output"].get("record_step_observations", False))
        if (critic or {}).get("checkpoint_dir"):
            recorder.critic_settings = {"checkpoint_dir": critic["checkpoint_dir"], "which": critic.get("which", "target"),
                                        "guidance": None if guidance["type"] != "qgf" else {
                                            "weight": float(guidance["weight"]), "normalize": bool(guidance.get("normalize", True)),
                                            "skip_first_step": bool(guidance.get("skip_first_step", False)),
                                            "committed": int(execution["delay"]) if execution["mode"] == "naive_async" else 0}}  # fmt: skip
        if guidance["type"] in OFFICIAL_GUIDANCE:
            recorder.official_guidance = {"mode": OFFICIAL_GUIDANCE[guidance["type"]], "m": guidance.get("m"),
                                          "weights": {k: float(v) for k, v in guidance["weights"].items()},
                                          "qgf_max_norm": guidance.get("qgf_max_norm", 1.0), "horizon": int(guidance.get("horizon", 10)),
                                          "hard_mask": bool(guidance.get("hard_mask", False)), "window": guidance.get("window", "fixed")}  # fmt: skip
        if execution["mode"] == "rtc":
            rtc = cfg["method"]["rtc"]
            recorder.rtc_settings = {
                "enabled": bool(rtc["enabled"]), "jacobian": rtc["jacobian"], "max_guidance_weight": float(rtc["max_guidance_weight"]),
                "schedule": rtc["schedule"], "execution_horizon": cfg["policy"]["expected"]["chunk_size"] - execution["horizon"],
            }  # fmt: skip
    try:
        with tee_std_streams(run_dir):
            print(f"[qguided_rtc] run_dir={run_dir}", flush=True)
            from lerobot.scripts.lerobot_eval import eval_main
            from lerobot.utils.import_utils import register_third_party_plugins
            from lerobot.utils.utils import init_logging

            init_logging()
            register_third_party_plugins()
            lerobot_args = build_lerobot_eval_args(cfg, run_dir)
            lerobot_cfg = _parse_lerobot_config(lerobot_args)
            checked = check_policy_expectations(cfg, lerobot_cfg)
            resolved = {
                "experiment": cfg,
                "lerobot_eval_command": ["lerobot-eval", *lerobot_args],
                "lerobot_eval_config": {
                    "env_type": lerobot_cfg.env.type,
                    "policy_type": lerobot_cfg.policy.type,
                    **dataclasses.asdict(lerobot_cfg),
                },
                "checked_policy_fields": checked,
            }
            (run_dir / "config_resolved.yaml").write_text(yaml.safe_dump(_to_plain(resolved), sort_keys=False))

            recorder.install()
            try:
                eval_main(lerobot_cfg)
            finally:
                recorder.uninstall()
            move_raw_videos(run_dir, cfg)
            summary = write_results(run_dir, recorder, lerobot_cfg, cfg)
            if cfg["output"].get("demo_videos", True):
                from qguided_rtc.evaluation.demo_video import collect, make_demo_videos

                demos = make_demo_videos(run_dir)
                collect(run_dir.parents[3])
                print(f"[qguided_rtc] {len(demos)} annotated demo videos -> {run_dir / 'videos'} (raw renders: "
                      f"{run_dir / 'videos_raw'}; collection: {run_dir.parents[3] / 'demo_videos'})", flush=True)
            metadata["status"] = "completed"
            o = summary["overall"]
            print(
                f"[qguided_rtc] success {o['n_success']}/{o['n_episodes']} | inference latency mean "
                f"{o['inference_latency_ms']['mean']:.1f} ms p95 {o['inference_latency_ms']['p95']:.1f} ms | {run_dir}",
                flush=True,
            )
    except BaseException as exc:
        metadata["status"] = "failed"
        metadata["error"] = repr(exc)
        raise
    finally:
        metadata["end_time"] = dt.datetime.now().astimezone().isoformat()
        (run_dir / "metadata.json").write_text(json.dumps(_to_plain(metadata), indent=2))
    return run_dir


if __name__ == "__main__":
    main()
