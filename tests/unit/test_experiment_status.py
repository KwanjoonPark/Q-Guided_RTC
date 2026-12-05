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
