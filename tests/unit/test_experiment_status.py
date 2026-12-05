"""CPU-only checks of the progress parsing of scripts/analysis/experiment_status.py."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "analysis" / "experiment_status.py"
spec = importlib.util.spec_from_file_location("experiment_status", SCRIPT)
status = importlib.util.module_from_spec(spec)
spec.loader.exec_module(status)


def test_tqdm_line_of_a_running_task():
    log = ("Stepping through eval batches:  20%|██        | 2/10 [01:58<07:51, 58.88s/it, running_success_rate=0.0%]\r"
           "Running rollout with at most 520 steps:  76%|███████▌  | 393/520 [00:40<00:16,  7.53it/s]\r"
           "Stepping through eval batches:  30%|███       | 3/10 [02:55<06:45, 57.99s/it, running_success_rate=33.3%]\n")  # fmt: skip
    assert status.TQDM.findall(log)[-1] == ("3", "10", "33.3")
    assert status.TQDM.findall("Stepping through eval batches:   0%|          | 0/10 [00:00<?, ?it/s]") == []


def test_ago():
    assert status._ago(59) == "0m" and status._ago(61 * 60) == "1h01m"


def test_full_benchmark_configs_are_told_from_runs_of_another_size():
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    full = {"eval": {"suites": suites, "task_ids": list(range(10)), "n_episodes": 10}}  # 40 tasks x 10 episodes per arm
    verify = {"eval": {"suites": suites, "task_ids": [0], "n_episodes": 2}}  # a verification run: 8 episodes per arm
    assert status.episodes_per_arm(full) == status.MAIN_EPISODES == 400 and status.is_main(full)
    assert status.episodes_per_arm(verify) == 8 and not status.is_main(verify)
    assert not status.is_main({"eval": {"suites": suites[:1], "task_ids": list(range(10)), "n_episodes": 10}})  # one suite: 100


def test_configs_are_selected_by_the_owner_of_their_checkpoint():
    old = {"policy": {"checkpoint": {"repo_id": "lerobot/smolvla_libero", "revision": "a24f1f38" + "0" * 32}}}
    official = {"policy": {"checkpoint": {"repo_id": "HuggingFaceVLA/smolvla_libero", "revision": "6721902b" + "0" * 32}}}
    assert status.checkpoint(old) == "lerobot/smolvla_libero @ a24f1f3" and status.checkpoint(official) == "HuggingFaceVLA/smolvla_libero @ 6721902"
    assert status.selected(old, []) and status.selected(official, [])  # no option: both
    assert status.selected(old, ["lerobot"]) and not status.selected(official, ["lerobot"])
    assert status.selected(official, ["huggingface"]) and not status.selected(old, ["huggingface"])
    assert status.selected(old, ["lerobot", "huggingface"]) and status.selected(official, ["lerobot", "huggingface"])
