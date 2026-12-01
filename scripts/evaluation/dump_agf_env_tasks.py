"""EXP009 pre-flight (AGF environment): task table and init-state hashes of the LIBERO install the official AGF code uses.

For every task of the four suites: index, name, language instruction, BDDL file name, and shape / md5 of its init-state
array, read exactly as the official LeRobot 0.5.2 `LiberoEnv` reads them. Compared with our environment's LIBERO by
scripts/evaluation/verify_exp009_integration.py (same task behind every (suite, task id), same init states).
Usage (AGF environment): LIBERO_CONFIG_PATH=$QRTC_WORKSPACE/envs/agf_libero_config PYTHONDONTWRITEBYTECODE=1 \
  $QRTC_WORKSPACE/envs/agf_lerobot/bin/python scripts/evaluation/dump_agf_env_tasks.py --out <json>
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def main():
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--out", required=True, type=Path)
    a = cli.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    import lerobot
    from lerobot.envs.libero import _get_suite, get_task_init_states

    rows = []
    for name in SUITES:
        suite = _get_suite(name)
        for i, task in enumerate(suite.tasks):
            states = np.asarray(get_task_init_states(suite, i))
            rows.append({"suite": name, "task_id": i, "name": task.name, "language": task.language, "bddl_file": task.bddl_file,
                         "init_states_shape": list(states.shape), "init_states_md5": hashlib.md5(np.ascontiguousarray(states).tobytes()).hexdigest()})  # fmt: skip
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"lerobot": getattr(lerobot, "__version__", None), "tasks": rows}, indent=2))
    print("saved", a.out, len(rows), "tasks")


if __name__ == "__main__":
    main()
