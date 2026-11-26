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


def write_results(run_dir: Path, recorder: EvalRecorder, lerobot_cfg) -> dict[str, Any]:
    eval_info = json.loads((run_dir / "eval_info.json").read_text())
    official = {(t["task_group"], t["task_id"]): t for t in eval_info["per_task"]}

    # episodes.csv: official success per episode + our per-episode measurements.
    chunks_per_rollout: dict[tuple, int] = {}
    for call in recorder.calls:
        if call["chunk_generated"]:
            key = (call["suite"], call["task_id"], call["rollout_index"])
            chunks_per_rollout[key] = chunks_per_rollout.get(key, 0) + 1
    # Written by eval_main as {"<suite>_<task_id>": instruction}.
    descriptions_file = run_dir / "task_descriptions.json"
    descriptions = json.loads(descriptions_file.read_text()) if descriptions_file.exists() else {}
    task_desc = {(t["suite"], t["task_id"]): descriptions.get(f"{t['suite']}_{t['task_id']}") for t in recorder.tasks}
    rows = []
    for ep in recorder.episodes:
        task = official[(ep["suite"], ep["task_id"])]
        index = ep["episode_index"]
        if index >= len(task["metrics"]["successes"]):
            continue  # padding env of a partially filled last batch (not counted by LeRobot either)
        videos = task["metrics"].get("video_paths") or []
        rows.append(
            {
                "suite": ep["suite"],
                "task_id": ep["task_id"],
                "task_description": task_desc.get((ep["suite"], ep["task_id"])),
                "episode_index": index,
                "init_state_index": index,  # LiberoEnv: init_state_id = env_index + rollout * n_envs
                "seed": ep["seed"],
                "success": bool(task["metrics"]["successes"][index]),
                "success_check": ep["success_check"],
                "n_steps": ep["n_steps"],
                "max_steps": ep["max_steps"],
                "n_chunks": chunks_per_rollout.get((ep["suite"], ep["task_id"], ep["rollout_index"]), 0),
                "episode_wall_s": ep["rollout_wall_s"],
                "action_min": ep["action_min"],
                "action_max": ep["action_max"],
                "action_nonfinite": ep["action_nonfinite"],
                "video_path": os.path.relpath(videos[index], run_dir) if index < len(videos) else "",
            }
        )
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
                "task_description": task_desc.get(key),
                "n_episodes": official[key]["n_episodes"],
                "n_success": official[key]["n_success"],
                "success_rate": official[key]["n_success"] / official[key]["n_episodes"],
                "success_rate_ci95_pct": official[key]["pc_success_ci95"],
                "episode_wall_s": _stats([r["episode_wall_s"] for r in task_rows]),
                "episode_steps": _stats([r["n_steps"] for r in task_rows]),
                **_latency_block(task_calls),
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
    args = cli.parse_args(argv)

    cfg = load_experiment_config(args.config, args.set)
    if cfg["method"]["rtc"]["enabled"] or cfg["method"]["guidance"]["type"] != "none":
        raise NotImplementedError("Phase 0 runner evaluates the base policy only (no RTC / guidance).")
    run_id, run_dir = make_run_dir(cfg)
    start = dt.datetime.now().astimezone().isoformat()
    metadata = collect_metadata(cfg, run_id, start)
    (run_dir / "metadata.json").write_text(json.dumps(_to_plain(metadata), indent=2))

    recorder = EvalRecorder(warmup_chunks=cfg["latency"]["warmup_chunks"])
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
            summary = write_results(run_dir, recorder, lerobot_cfg)
            if cfg["output"].get("demo_videos", True):
                from qguided_rtc.evaluation.demo_video import make_demo_videos

                demos = make_demo_videos(run_dir)
                print(f"[qguided_rtc] {len(demos)} annotated demo videos -> {run_dir / 'demo_videos'}", flush=True)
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
