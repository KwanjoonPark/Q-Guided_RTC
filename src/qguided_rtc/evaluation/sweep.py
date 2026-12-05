"""Run a multi-arm LIBERO evaluation as independent jobs on a pool of GPUs (resumable, never overwrites).

One job = one ``libero_eval`` process for (method, suite) [, subset of task ids]. Jobs are queued and handed to
one worker per GPU (one process per GPU). A GPU that runs another user's compute process is not used until it is
free again. Every finished task of a job is persisted by the runner in ``tasks_completed.jsonl``; on start (and
after a failed job) the scheduler re-plans and launches only the tasks that have no complete record yet, so an
interrupted sweep resumes without duplicating episodes.

Usage:
  python -m qguided_rtc.evaluation.sweep --config configs/experiment/exp002_baseline_horizon_sweep.yaml
  python -m qguided_rtc.evaluation.sweep --config ... --dry-run          # print the plan only
  python -m qguided_rtc.evaluation.sweep --config ... --list-tasks       # Test C: task table per suite
  python -m qguided_rtc.evaluation.sweep --config ... --gpus 1,2         # restrict / reduce workers

GPUs: `--gpus`, or `sweep.gpus` of the config. A config may list the GPUs of the machine it was written on; GPUs of
`sweep.gpus` that this machine does not have are left out with a notice (fewer jobs at a time), so one config runs on
servers with different GPU counts. GPUs named with `--gpus` must all exist. The manifest records the GPUs used.

CPU placement (`sweep.cpu_pinning`): absent or `none` leaves every job to the OS scheduler (all runs before EXP012).
`physical_core_per_gpu` starts the job of each GPU under `taskset` on one physical core (all its hardware threads) of
that GPU's NUMA node, a different core for every GPU of the sweep, read from sysfs (K65: on the A6000 server the
batch-1 chunk latency is host-bound and changes with the placement). The core of CPU 0 is used last. The cores are
recorded in the manifest and, by the job itself, in `metadata.json: system.cpu_affinity`.
"""

import argparse
import csv
import datetime as dt
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from qguided_rtc.utils.config import load_experiment_config

REPO_ROOT = Path(__file__).resolve().parents[3]
RUN_DIR_LINE = re.compile(r"\[qguided_rtc\] run_dir=(\S+)")


# ---------------------------------------------------------------------------------------------- tasks
def list_suite_tasks(suites: list[str]) -> list[dict[str, Any]]:
    """Task id, name and language instruction of every task, read from the installed LIBERO benchmark."""
    from libero.libero import benchmark

    rows = []
    bench = benchmark.get_benchmark_dict()
    for suite_name in suites:
        suite = bench[suite_name]()
        for task_id in range(suite.n_tasks):
            task = suite.get_task(task_id)
            rows.append({"suite": suite_name, "task_id": task_id, "name": task.name, "instruction": task.language,
                         "problem_folder": task.problem_folder, "init_states_file": task.init_states_file})  # fmt: skip
    return rows


def write_task_table(cfg: dict[str, Any], tasks: list[dict[str, Any]]) -> Path:
    out = REPO_ROOT / "reports" / "tables" / f"{cfg['experiment_id']}_libero_tasks"
    with open(out.with_suffix(".csv"), "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(tasks[0]))
        writer.writeheader()
        writer.writerows(tasks)
    lines = ["| Suite | Task ID | Instruction |", "|---|---:|---|"]
    lines += [f"| {t['suite']} | {t['task_id']} | {t['instruction']} |" for t in tasks]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    return out


# ---------------------------------------------------------------------------------------------- resume
def method_runs(cfg: dict[str, Any], method: str) -> list[Path]:
    """Run directories of this experiment/method/seed that belong to the sweep (run_tag), oldest first."""
    base = Path(cfg["output"]["root"]) / cfg["experiment_id"] / cfg["benchmark"]["name"] / method / f"seed_{cfg['seed']}"
    return sorted(p for p in base.glob(f"run_*_{cfg['run_tag']}_*") if p.is_dir()) if base.exists() else []


def completed_task_records(cfg: dict[str, Any], method: str) -> dict[tuple[str, int], list[tuple[Path, dict]]]:
    """(suite, task_id) -> [(run_dir, record)] for every task recorded as complete by any sweep run."""
    found: dict[tuple[str, int], list[tuple[Path, dict]]] = {}
    for run_dir in method_runs(cfg, method):
        path = run_dir / "tasks_completed.jsonl"
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record["official"]["n_episodes"] == cfg["eval"]["n_episodes"] and len(record["episodes"]) == cfg["eval"]["n_episodes"]:
                found.setdefault((record["suite"], record["task_id"]), []).append((run_dir, record))
    return found


# Pilot fit (EXP002, 4 concurrent jobs on V100): episode wall ~= 2.5 s + 36 ms * steps + 0.48 s * policy calls.
SUITE_STEP_CAP = {"libero_spatial": 280, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}


def sweep_arms(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Arms of a sweep: `sweep.arms` ([{name, method, set: {dotted.key: value}}]) or one arm per `sweep.methods` entry.

    An arm's name is also its output directory (`method.name`), e.g. outputs/EXP003/libero/rtc_s25_d10/seed_42/.
    """
    if "arms" in cfg["sweep"]:
        return [{"name": a["name"], "method": a["method"], "set": dict(a.get("set") or {})} for a in cfg["sweep"]["arms"]]
    return [{"name": m, "method": m, "set": {}} for m in cfg["sweep"]["methods"]]


def arm_names(cfg: dict[str, Any]) -> list[str]:
    return [a["name"] for a in sweep_arms(cfg)]


def select_arms(cfg: dict[str, Any], names: str | None) -> dict[str, Any]:
    """The config restricted to the comma-separated arm names (None: all arms); the other arms stay pending for a later call."""
    if not names:
        return cfg
    wanted = [n for n in names.split(",") if n]
    unknown = [n for n in wanted if n not in arm_names(cfg)]
    if unknown:
        raise ValueError(f"unknown arms {unknown}; the config has {arm_names(cfg)}")
    arms = [a for a in sweep_arms(cfg) if a["name"] in wanted]
    return {**cfg, "sweep": {**{k: v for k, v in cfg["sweep"].items() if k != "methods"}, "arms": arms}}


def arm_overrides(arm: dict[str, Any]) -> list[str]:
    values = {"method.name": arm["name"], **arm["set"]}
    return [f"{k}={json.dumps(v) if isinstance(v, (list, dict)) else v}" for k, v in values.items()]


def estimated_job_seconds(cfg: dict[str, Any], job: dict[str, Any]) -> float:
    """Upper-bound runtime estimate (every episode runs to the step cap); used only to order the queue."""
    from math import ceil

    arm = job["arm_spec"]
    method = load_experiment_config(cfg["config_files"]["experiment"], arm_overrides(arm), groups={"method": arm["method"]})["method"]
    execution = method.get("execution") or {}
    horizon = execution.get("horizon") or method["execution_horizon"]
    latency = 1.2 if (execution.get("mode") == "rtc" and method["rtc"].get("jacobian") == "full") else 0.5
    steps = SUITE_STEP_CAP.get(job["suite"], 500)
    n_tasks = len(job["task_ids"]) if job["task_ids"] is not None else 10
    return n_tasks * cfg["eval"]["n_episodes"] * (2.5 + 0.06 * steps + latency * ceil(steps / horizon))


def plan_jobs(cfg: dict[str, Any], tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Jobs for every (method, suite) with missing tasks, longest first (LPT keeps the GPU pool's makespan short)."""
    jobs = []
    for arm in sweep_arms(cfg):
        done = completed_task_records(cfg, arm["name"])
        for suite in cfg["eval"]["suites"]:
            all_ids = [t["task_id"] for t in tasks if t["suite"] == suite]
            wanted = all_ids if cfg["eval"]["task_ids"] is None else [i for i in all_ids if i in cfg["eval"]["task_ids"]]
            missing = [i for i in wanted if (suite, i) not in done]
            if missing:
                job = {"job_id": f"{arm['name']}/{suite}", "method": arm["name"], "arm_spec": arm, "suite": suite,
                       "task_ids": None if missing == all_ids else missing}  # fmt: skip
                job["estimated_s_upper"] = estimated_job_seconds(cfg, job)
                jobs.append(job)
    return sorted(jobs, key=lambda j: -j["estimated_s_upper"])


# ---------------------------------------------------------------------------------------------- gpus
def _gpu_bus_ids() -> dict[int, str]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout  # fmt: skip
    return {int(i): bus.strip().lower() for i, bus in (line.split(",") for line in out.strip().splitlines())}


def usable_gpus(requested: list[int], present: list[int], from_cli: bool) -> list[int]:
    """The GPUs a sweep runs on. `requested`: --gpus (`from_cli`) or `sweep.gpus` of the config; `present`: the GPUs of this
    machine. Config GPUs that do not exist here are left out with a notice; --gpus must name existing GPUs."""
    missing = [g for g in requested if g not in present]
    if not missing:
        return list(requested)
    if from_cli:
        raise SystemExit(f"[sweep] --gpus names GPU {missing}, but this machine has GPUs {present}")
    usable = [g for g in requested if g in present]
    if not usable:
        raise SystemExit(f"[sweep] sweep.gpus of the config is {requested}; none of them exists on this machine (GPUs {present}). Pass --gpus.")
    print(f"[sweep] sweep.gpus of the config lists GPU {missing}, which this machine does not have (GPUs {present}): "
          f"running on GPUs {usable}, {len(usable)} jobs at a time instead of {len(requested)}", flush=True)  # fmt: skip
    return usable


def parse_cpulist(text: str) -> list[int]:
    """Linux CPU list syntax ('0-9,20-29', '4,24', '') -> sorted CPU ids."""
    cpus: set[int] = set()
    for part in text.strip().split(","):
        if part:
            first, _, last = part.partition("-")
            cpus.update(range(int(first), int(last or first) + 1))
    return sorted(cpus)


def cpu_topology(gpus: list[int]) -> tuple[dict[int, int], dict[int, list[tuple[int, ...]]]]:
    """(GPU -> NUMA node, NUMA node -> its physical cores as tuples of logical CPUs), read from sysfs."""
    bus_ids = _gpu_bus_ids()
    gpu_node = {}
    for gpu in gpus:
        # nvidia-smi '00000000:1b:00.0' -> sysfs '0000:1b:00.0'; numa_node -1 means one node without NUMA information
        node = int((Path("/sys/bus/pci/devices") / bus_ids[gpu][-12:] / "numa_node").read_text())
        gpu_node[gpu] = max(node, 0)
    node_cores = {}
    for node_dir in Path("/sys/devices/system/node").glob("node[0-9]*"):
        cores = {tuple(parse_cpulist(Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text()))
                 for cpu in parse_cpulist((node_dir / "cpulist").read_text())}  # fmt: skip
        node_cores[int(node_dir.name.removeprefix("node"))] = sorted(cores)
    return gpu_node, node_cores


def pinned_cpus(gpus: list[int], gpu_node: dict[int, int], node_cores: dict[int, list[tuple[int, ...]]]) -> dict[int, list[int]]:
    """One physical core per GPU on the GPU's NUMA node, never shared; the core holding CPU 0 last (interrupts, daemons)."""
    used: set[tuple[int, ...]] = set()
    assignment = {}
    for gpu in sorted(gpus):
        node = gpu_node[gpu]
        free = [c for c in sorted(node_cores[node], key=lambda c: (0 in c, c)) if c not in used]
        if not free:
            raise ValueError(f"NUMA node {node} has {len(node_cores[node])} physical cores, fewer than the GPUs placed on it")
        used.add(free[0])
        assignment[gpu] = list(free[0])
    return assignment


def cpu_placement(cfg: dict[str, Any], gpus: list[int]) -> dict[int, list[int]] | None:
    """CPUs of each GPU's job under `sweep.cpu_pinning`, or None (no pinning)."""
    mode = cfg["sweep"].get("cpu_pinning") or "none"
    if mode == "none":
        return None
    if mode != "physical_core_per_gpu":
        raise ValueError(f"sweep.cpu_pinning must be none or physical_core_per_gpu, got {mode!r}")
    return pinned_cpus(gpus, *cpu_topology(gpus))


def foreign_compute_pids(gpu: int, own_pids: set[int]) -> list[int]:
    """Compute processes on physical GPU `gpu` that were not started by this sweep."""
    bus = _gpu_bus_ids()[gpu]
    out = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_bus_id,pid", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout  # fmt: skip
    pids = []
    for line in out.strip().splitlines():
        if not line.strip():
            continue
        app_bus, pid = (x.strip() for x in line.split(","))
        if app_bus.lower() == bus and int(pid) not in own_pids:
            pids.append(int(pid))
    return pids


# ---------------------------------------------------------------------------------------------- scheduler
class Sweep:
    def __init__(self, config_path: Path, cfg: dict[str, Any], gpus: list[int], sweep_dir: Path):
        self.config_path, self.cfg, self.gpus, self.dir = config_path, cfg, gpus, sweep_dir
        self.lock = threading.Lock()
        self.own_pids: set[int] = set()
        self.cpus = cpu_placement(cfg, gpus)  # GPU -> CPUs of its jobs, or None
        self.manifest: dict[str, Any] = {
            "experiment_id": cfg["experiment_id"], "config": str(config_path), "run_tag": cfg["run_tag"],
            "methods": arm_names(cfg), "suites": cfg["eval"]["suites"], "gpus": gpus,
            "cpu_pinning": cfg["sweep"].get("cpu_pinning") or "none",
            "cpus_per_gpu": {str(g): c for g, c in self.cpus.items()} if self.cpus else None,
            "cpu_threads_per_job": self.cfg["sweep"].get("cpu_threads_per_job", 8),
            "started": dt.datetime.now().astimezone().isoformat(), "finished": None, "status": "running", "jobs": [],
        }  # fmt: skip
        (self.dir / "jobs").mkdir(parents=True, exist_ok=False)
        self._save()

    def _save(self) -> None:
        with self.lock:
            (self.dir / "manifest.json").write_text(json.dumps(self.manifest, indent=2))

    def _job_env(self, gpu: int) -> dict[str, str]:
        env = dict(os.environ)
        threads = str(self.cfg["sweep"].get("cpu_threads_per_job", 8))
        env.update(OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, PYTHONUNBUFFERED="1")
        if self.cfg["sweep"].get("colocate_rendering", True):
            from qguided_rtc.utils.egl import colocated_env

            env.update(colocated_env(gpu))
        else:
            env.update(CUDA_VISIBLE_DEVICES=str(gpu))
            env.pop("MUJOCO_EGL_DEVICE_ID", None)
        return env

    def _run_job(self, job: dict[str, Any], gpu: int, attempt: int) -> dict[str, Any]:
        while pids := foreign_compute_pids(gpu, self.own_pids):
            print(f"[sweep] GPU {gpu} busy with other users' processes {pids}; waiting 60 s", flush=True)
            time.sleep(60)
        cmd = [sys.executable, "-m", "qguided_rtc.evaluation.libero_eval", "--config", str(self.config_path),
               "--method", job["arm_spec"]["method"], "--set", f"eval.suites=[{job['suite']}]",
               *arm_overrides(job["arm_spec"])]  # fmt: skip
        if job["task_ids"] is not None:
            cmd.append(f"eval.task_ids={json.dumps(job['task_ids'])}")
        cpus = self.cpus[gpu] if self.cpus else None
        if cpus:
            cmd = ["taskset", "-c", ",".join(map(str, cpus)), *cmd]
        env = self._job_env(gpu)
        log = self.dir / "jobs" / f"{job['method']}_{job['suite']}_attempt{attempt}.log"
        entry = {**job, "attempt": attempt, "gpu": gpu, "cuda_visible_devices": env["CUDA_VISIBLE_DEVICES"],
                 "mujoco_egl_device_id": env.get("MUJOCO_EGL_DEVICE_ID"), "cpus": cpus, "cmd": cmd, "log": str(log),
                 "start": dt.datetime.now().astimezone().isoformat(), "end": None, "duration_s": None,
                 "exit_code": None, "run_dir": None}  # fmt: skip
        with self.lock:
            self.manifest["jobs"].append(entry)
        self._save()
        print(f"[sweep] start {job['job_id']} tasks={job['task_ids'] or 'all'} on GPU {gpu} (attempt {attempt})", flush=True)
        start = time.time()
        with open(log, "w") as handle:
            proc = subprocess.Popen(cmd, cwd=REPO_ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT)
            with self.lock:
                self.own_pids.add(proc.pid)
            code = proc.wait()
        match = RUN_DIR_LINE.search(log.read_text(errors="replace"))
        entry.update(end=dt.datetime.now().astimezone().isoformat(), duration_s=time.time() - start, exit_code=code,
                     run_dir=match.group(1) if match else None)  # fmt: skip
        self._save()
        print(f"[sweep] end   {job['job_id']} on GPU {gpu}: exit {code}, {entry['duration_s'] / 60:.1f} min", flush=True)
        return entry

    def run(self, tasks: list[dict[str, Any]], max_attempts: int = 2) -> None:
        for attempt in range(1, max_attempts + 1):
            jobs = plan_jobs(self.cfg, tasks)
            if not jobs:
                break
            print(f"[sweep] attempt {attempt}: {len(jobs)} jobs on GPUs {self.gpus}", flush=True)
            pending: queue.Queue = queue.Queue()
            for job in jobs:
                pending.put(job)

            def worker(gpu: int) -> None:
                while True:
                    try:
                        job = pending.get_nowait()
                    except queue.Empty:
                        return
                    self._run_job(job, gpu, attempt)

            threads = [threading.Thread(target=worker, args=(g,), daemon=False) for g in self.gpus]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join()
        remaining = plan_jobs(self.cfg, tasks)
        self.manifest.update(finished=dt.datetime.now().astimezone().isoformat(),
                             status="completed" if not remaining else "incomplete",
                             remaining_jobs=remaining)  # fmt: skip
        self._save()
        print(f"[sweep] {self.manifest['status']}; remaining jobs: {len(remaining)}", flush=True)


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--config", required=True, type=Path)
    cli.add_argument("--gpus", help="comma-separated physical GPU ids (default: sweep.gpus of the config)")
    cli.add_argument("--dry-run", action="store_true")
    cli.add_argument("--list-tasks", action="store_true", help="write reports/tables/<EXP>_libero_tasks.{csv,md}")
    cli.add_argument("--max-attempts", type=int, default=2)
    cli.add_argument("--arms", help="comma-separated arm names: run only these arms now (the others stay pending)")
    args = cli.parse_args(argv)

    cfg = select_arms(load_experiment_config(args.config), args.arms)
    tasks = list_suite_tasks(cfg["eval"]["suites"])
    if args.list_tasks:
        out = write_task_table(cfg, tasks)
        counts = {s: sum(t["suite"] == s for t in tasks) for s in cfg["eval"]["suites"]}
        print(f"tasks per suite: {counts} -> {out}.csv / .md")
        return
    requested = [int(g) for g in args.gpus.split(",")] if args.gpus else list(cfg["sweep"]["gpus"])
    gpus = usable_gpus(requested, sorted(_gpu_bus_ids()), from_cli=bool(args.gpus))
    busy = {g: foreign_compute_pids(g, set()) for g in gpus}
    print(f"[sweep] foreign compute processes per GPU at start: {busy}", flush=True)
    jobs = plan_jobs(cfg, tasks)
    for job in jobs:
        print(f"[sweep] plan {job['job_id']} tasks={job['task_ids'] or 'all'} est<= {job['estimated_s_upper'] / 60:.0f} min")
    total = sum(j["estimated_s_upper"] for j in jobs)
    print(f"[sweep] upper-bound estimate: {total / 3600:.1f} GPU-h, >= {total / 3600 / len(gpus):.1f} h wall on {len(gpus)} GPUs")
    cpus = cpu_placement(cfg, gpus)
    print(f"[sweep] cpu placement: {'OS scheduler (no pinning)' if cpus is None else cpus}, "
          f"{cfg['sweep'].get('cpu_threads_per_job', 8)} OpenMP threads per job", flush=True)
    if args.dry_run or not jobs:
        return
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    sweep_dir = Path(cfg["output"]["root"]) / cfg["experiment_id"] / "sweeps" / f"sweep_{stamp}"
    Sweep(args.config.resolve(), cfg, gpus, sweep_dir).run(tasks, max_attempts=args.max_attempts)


if __name__ == "__main__":
    main()
