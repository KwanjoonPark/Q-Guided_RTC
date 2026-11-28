"""Train a task-specific chunk critic on rollouts of the frozen policy (SARSA-style TD, AGF §2.2 / QPILOTS App. C).

    y   = r + γ_k (1 − done) · Q̄_target(s', a'),  Q̄ = mean_j − ρ std_j over the target ensemble (QPILOTS Alg. 2)
    L   = mean_j mean_batch (Q_j(s, a) − sg[y])²
Adam (lr 3e-4), global grad-norm clip 1.0, Polyak target (τ = 0.005, i.e. EMA 0.995), 10k updates per task (AGF);
batch size, image augmentation and evaluation cadence are our choices (configs/training/*.yaml). The policy is never
loaded here: the data already holds its inputs and chunks.

Usage:  python -m qguided_rtc.critics.train --config configs/training/critic_exp004.yaml \
            --tasks libero_spatial/0 libero_object/0 [--run-dir <dir>] [--set train.updates=2000]
Output: <run dir>/<suite>_<task>/{critic.pt, metrics.json, curves.csv, validation_arrays.npz}
        default run dir $QRTC_CHECKPOINT_ROOT/<EXP>/critics/run_<ts>_<tag>_<hex>/
"""

import argparse
import copy
import csv
import datetime as dt
import json
import sys
import time
import uuid
from pathlib import Path

import numpy as np
import torch

from qguided_rtc.critics.data import build_transitions, collection_episodes, split_by_init_state
from qguided_rtc.critics.model import ChunkCritic, CriticConfig, random_shift
from qguided_rtc.critics.validate import validate
from qguided_rtc.utils.config import load_config, load_experiment_config
from qguided_rtc.utils.provenance import git_state, package_versions

REPO_ROOT = Path(__file__).resolve().parents[3]


def td_targets(target: ChunkCritic, data, idx: torch.Tensor, augment: bool, pad: int) -> torch.Tensor:
    nxt = data.next_index[idx]
    img = data.images[nxt]
    if augment:
        img = random_shift(img, pad)
    with torch.no_grad():
        q_next = target.aggregate(target(img, data.state[nxt], data.actions[nxt]))
    return data.reward[idx] + data.discount[idx] * (1.0 - data.done[idx]) * q_next


def td_loss(online: ChunkCritic, target: ChunkCritic, data, idx: torch.Tensor, augment: bool, pad: int) -> torch.Tensor:
    y = td_targets(target, data, idx, augment, pad)
    img = data.images[idx]
    if augment:
        img = random_shift(img, pad)
    qs = online(img, data.state[idx], data.actions[idx])
    return ((qs - y[None]) ** 2).mean()


@torch.no_grad()
def eval_td(online, target, data, batch: int = 1024) -> float:
    total, n = 0.0, len(data)
    for i in range(0, n, batch):
        idx = torch.arange(i, min(i + batch, n), device=data.reward.device)
        total += float(td_loss(online, target, data, idx, False, 0)) * len(idx)
    return total / n


def polyak(target: ChunkCritic, online: ChunkCritic, tau: float) -> None:
    with torch.no_grad():
        for pt, po in zip(target.parameters(), online.parameters(), strict=True):
            pt.lerp_(po, tau)


def train_task(cfg: dict, suite: str, task_id: int, out_dir: Path, device: str) -> dict:
    tc, cc = cfg["train"], cfg["critic"]
    torch.manual_seed(int(tc["seed"]))
    np.random.seed(int(tc["seed"]))
    col_cfg = load_experiment_config(REPO_ROOT / cfg["data"]["collection_config"])
    episodes = collection_episodes(col_cfg, cfg["data"]["arm"], suite, task_id)
    ccfg = CriticConfig(**{**cc, "hidden": tuple(cc["hidden"])})
    t0 = time.time()
    data, stats = build_transitions(episodes, horizon=ccfg.action_horizon, action_dim=ccfg.action_dim,
                                    gamma=float(tc["gamma"]), image_size=ccfg.image_size, device=device)  # fmt: skip
    train, val = split_by_init_state(data, cfg["splits"]["train_init_states"], cfg["splits"]["val_init_states"])
    split_stats = {name: {"transitions": len(d), "episodes": int(len(np.unique(d.info["episode"]))),
                          "success_episodes": int(len(np.unique(d.info["episode"][d.info["success"]]))),
                          "init_states": sorted(set(d.info["init_state"].tolist()))}
                   for name, d in (("train", train), ("val", val))}  # fmt: skip
    online = ChunkCritic(ccfg).to(device)
    target = copy.deepcopy(online).requires_grad_(False)
    opt = torch.optim.Adam(online.parameters(), lr=float(tc["lr"]))
    augment, pad = tc["augment"] == "random_shift", int(tc.get("shift_pad", 4))
    curves, n_train = [], len(train)
    for step in range(1, int(tc["updates"]) + 1):
        idx = torch.randint(0, n_train, (int(tc["batch_size"]),), device=device)
        loss = td_loss(online, target, train, idx, augment, pad)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(online.parameters(), float(tc["grad_clip"]))
        opt.step()
        polyak(target, online, float(tc["polyak"]))
        if step % int(tc["eval_every"]) == 0 or step == int(tc["updates"]):
            curves.append({"update": step, "train_loss_batch": float(loss.detach()), "grad_norm": float(gnorm),
                           "train_td": eval_td(online, target, train), "val_td": eval_td(online, target, val),
                           "elapsed_s": time.time() - t0})  # fmt: skip
            print(f"[critic] {suite}/{task_id} update {step}: train TD {curves[-1]['train_td']:.4f} "
                  f"val TD {curves[-1]['val_td']:.4f} ({curves[-1]['elapsed_s']:.0f} s)", flush=True)
    out_dir.mkdir(parents=True, exist_ok=False)
    torch.save({"critic_config": ccfg.to_dict(), "online_state_dict": online.state_dict(),
                "target_state_dict": target.state_dict(), "train_config": cfg, "task": f"{suite}/{task_id}",
                "data_stats": stats, "split_stats": split_stats}, out_dir / "critic.pt")  # fmt: skip
    with open(out_dir / "curves.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curves[0]))
        w.writeheader()
        w.writerows(curves)
    report = validate(target, train, val, cfg.get("validation", {}), out_dir)
    metrics = {"task": f"{suite}/{task_id}", "data": stats, "splits": split_stats, "curves_last": curves[-1],
               "validation": report, "train_wall_s": time.time() - t0}  # fmt: skip
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    return metrics


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--config", required=True)
    cli.add_argument("--tasks", nargs="+", required=True, help="suite/task_id, e.g. libero_spatial/0")
    cli.add_argument("--run-dir", type=Path, help="existing or new run directory shared by several tasks")
    cli.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    args = cli.parse_args(argv)
    cfg = load_config(args.config, args.set)
    if args.run_dir is None:
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        args.run_dir = Path(cfg["output"]["root"]) / cfg["experiment_id"] / "critics" / f"run_{stamp}_{cfg['run_tag']}_{uuid.uuid4().hex[:6]}"
    args.run_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for task in args.tasks:
        suite, task_id = task.split("/")
        out = args.run_dir / f"{suite}_{task_id}"
        meta = {"command": [sys.executable, "-m", "qguided_rtc.critics.train", *sys.argv[1:]], "task": task,
                "start": dt.datetime.now().astimezone().isoformat(), "main_repo": git_state(REPO_ROOT),
                "packages": package_versions(), "device": torch.cuda.get_device_name() if device == "cuda" else "cpu"}  # fmt: skip
        m = train_task(cfg, suite, int(task_id), out, device)
        meta["end"] = dt.datetime.now().astimezone().isoformat()
        (out / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
        v = m["validation"]["val"]
        print(f"[critic] {task}: val TD {m['curves_last']['val_td']:.4f} | AUROC first chunk "
              f"{v['auroc_first_chunk']} | Spearman(Q, MC) {v['spearman_q_mc']} -> {out}", flush=True)



if __name__ == "__main__":
    main()
