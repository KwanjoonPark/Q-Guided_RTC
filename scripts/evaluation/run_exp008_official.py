"""EXP008: queue the official AGF evaluations (scripts/evaluation/run_agf_official.sh) over GPUs, one job per GPU.

GPU i runs methods[i] over all tasks in order; already finished (results.json present) jobs are skipped (resumable).
Usage: python scripts/evaluation/run_exp008_official.py --config configs/experiment/exp008_agf_official.yaml [--n-episodes N --tag T]
"""

import argparse
import os
import subprocess
import sys
import threading
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("--config", required=True)
    cli.add_argument("--n-episodes", type=int, default=None, help="override (smoke runs)")
    cli.add_argument("--tag", default=None, help="override run_tag (output subfolder)")
    a = cli.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    root = Path(os.path.expandvars(cfg["output_root"]))
    if a.tag:
        root = root.parent / a.tag
    n = a.n_episodes or cfg["n_episodes"]
    if len(cfg["gpus"]) != len(cfg["methods"]):
        sys.exit("one GPU per method expected")

    def queue(gpu: int, method: str) -> None:
        for suite, task in cfg["tasks"]:
            out = root / method / f"{suite}_{task}"
            if (out / "results.json").exists():
                print(f"[exp008] skip {method} {suite}_{task} (done)", flush=True)
                continue
            w = "" if method == "none" else str(cfg["weights"][method][suite])
            log = out.parent / f"{suite}_{task}.log"
            out.parent.mkdir(parents=True, exist_ok=True)
            print(f"[exp008] start {method} {suite}_{task} w={w or '-'} on GPU {gpu}", flush=True)
            with open(log, "w") as f:
                rc = subprocess.call([str(REPO / "scripts/evaluation/run_agf_official.sh"), str(gpu), method, suite, str(task), str(n), str(out), w],
                                     stdout=f, stderr=subprocess.STDOUT)
            print(f"[exp008] end   {method} {suite}_{task} on GPU {gpu}: exit {rc}", flush=True)

    threads = [threading.Thread(target=queue, args=(g, m)) for g, m in zip(cfg["gpus"], cfg["methods"], strict=True)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print("[exp008] all done", flush=True)


if __name__ == "__main__":
    main()
