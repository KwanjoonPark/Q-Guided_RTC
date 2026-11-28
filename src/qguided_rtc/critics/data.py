"""Chunk-level SARSA transitions from chunk-scheduler rollouts of the frozen policy (critic training data).

One transition per generated chunk k of an episode (synchronous s-step execution):
  s_k   the policy's input at the request step r_k: both camera views (uint8, = policy input x 255) + normalised state
  a_k   chunk_k[:h] in the policy's normalised action space (h = s: the prefix that is executed; for the last chunk the
        planned actions after the episode end are kept, which is exactly what the critic sees at inference)
  r_k   1 if the episode succeeded and k is its last chunk, else 0 (terminal-only reward, AGF §2.2)
  done  1 for the last chunk of every episode (success or step-cap timeout: no bootstrap past a timeout)
  γ_k   γ^{n_k}, n_k = env steps executed from chunk k (γ per env step, see the reading notes)
  (s', a') = transition k + 1 of the same episode (SARSA: the policy's own next chunk)
Monte-Carlo target: G_k = success · γ^{r_last − r_k}, which the TD target above converges to.
Episodes with non-finite actions or a termination other than success / timeout are treated as system errors and
excluded (counted separately). Splits are by initial-state id, so one init state never lands in two splits.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from qguided_rtc.critics.model import preprocess_images

TEST_INIT_STATES = tuple(range(10))  # evaluation episodes 0..9 (EXP002 / EXP003 protocol): never used for training


@dataclass
class Transitions:
    images: torch.Tensor  # (N, 3V, S, S) preprocessed for the critic
    state: torch.Tensor  # (N, state_dim)
    actions: torch.Tensor  # (N, h, A)
    reward: torch.Tensor  # (N,)
    discount: torch.Tensor  # (N,) γ^{n_k}
    done: torch.Tensor  # (N,)
    next_index: torch.Tensor  # (N,) index of (s', a'); itself where done
    mc_return: torch.Tensor  # (N,)
    info: dict[str, np.ndarray] = field(default_factory=dict)  # per transition: episode, chunk, init state, success ...

    def __len__(self) -> int:
        return int(self.reward.shape[0])

    def subset(self, mask: np.ndarray) -> "Transitions":
        """Rows where `mask`; whole episodes must be selected together (next_index is remapped)."""
        idx = np.flatnonzero(mask)
        remap = -np.ones(len(self), dtype=np.int64)
        remap[idx] = np.arange(len(idx))
        nxt = remap[self.next_index.cpu().numpy()[idx]]
        if (nxt < 0).any():
            raise ValueError("subset splits an episode")
        t = torch.as_tensor(idx, device=self.reward.device)
        return Transitions(self.images[t], self.state[t], self.actions[t], self.reward[t], self.discount[t], self.done[t],
                           torch.as_tensor(nxt, device=self.reward.device), self.mc_return[t],
                           {k: v[idx] for k, v in self.info.items()})  # fmt: skip


def episode_transitions(run_dir: Path, row: dict[str, Any], *, horizon: int, action_dim: int, gamma: float) -> dict | None:
    """Arrays for one episode (numpy, images at full resolution), or None if the episode is a system error."""
    if int(row.get("action_nonfinite", 0)) or row["termination_reason"] not in ("success", "timeout"):
        return None
    z = np.load(Path(run_dir) / row["trajectory_path"], allow_pickle=True)
    if "obs_images" not in z.files:
        raise ValueError(f"{row['trajectory_path']}: no recorded observations (output.record_observations: false?)")
    req = z["chunk_request_step"].astype(int)
    n_steps, n = int(row["n_steps"]), len(req)
    ends = np.append(req[1:], n_steps)
    n_exec = np.minimum(ends, n_steps) - req
    success = bool(row["success"]) if not isinstance(row["success"], str) else row["success"] == "True"
    reward = np.zeros(n, np.float32)
    reward[-1] = float(success)
    done = np.zeros(n, np.float32)
    done[-1] = 1.0
    return {
        "obs_images": z["obs_images"], "state": z["obs_state"].astype(np.float32),
        "actions": z["chunks_norm"][:, :horizon, :action_dim].astype(np.float32),
        "reward": reward, "done": done, "discount": (gamma ** n_exec).astype(np.float32),
        "mc_return": (float(success) * gamma ** (req[-1] - req)).astype(np.float32),
        "n_exec": n_exec, "request_step": req, "remaining_budget": int(row["max_steps"]) - req,
        "success": np.full(n, success), "timeout": np.full(n, row["termination_reason"] == "timeout"),
        "chunk_index": np.arange(n), "init_state": np.full(n, int(row["init_state_index"])),
    }  # fmt: skip


def build_transitions(episodes: list[tuple[Path, dict]], *, horizon: int, action_dim: int, gamma: float,
                      image_size: int, device: str = "cpu") -> tuple[Transitions, dict[str, Any]]:  # fmt: skip
    """Concatenate episodes into one transition table; images are resized once, with the critic's own preprocessing."""
    parts, excluded = [], []
    for ep_id, (run_dir, row) in enumerate(episodes):
        tr = episode_transitions(run_dir, row, horizon=horizon, action_dim=action_dim, gamma=gamma)
        if tr is None:
            excluded.append({"run_dir": str(run_dir), "episode_id": row["episode_id"], "reason": row["termination_reason"]})
            continue
        tr["episode"] = np.full(len(tr["reward"]), ep_id)
        parts.append(tr)
    if not parts:
        raise ValueError("no usable episodes")
    cat = lambda k: np.concatenate([p[k] for p in parts])  # noqa: E731
    offsets = np.cumsum([0] + [len(p["reward"]) for p in parts[:-1]])
    nxt = np.concatenate([o + np.minimum(np.arange(len(p["reward"])) + 1, len(p["reward"]) - 1) for o, p in zip(offsets, parts, strict=True)])
    done = cat("done")
    nxt = np.where(done > 0, np.arange(len(done)), nxt)
    images = []
    for p in parts:  # (n, V, H, W, 3) uint8 -> (n, 3V, S, S); the same function the critic applies at inference
        x = torch.as_tensor(p["obs_images"], device=device).permute(0, 1, 4, 2, 3)
        images.append(preprocess_images(x, image_size))
    t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=device)  # noqa: E731
    data = Transitions(torch.cat(images), t(cat("state")), t(cat("actions")), t(cat("reward")), t(cat("discount")),
                       t(done), t(nxt, torch.int64), t(cat("mc_return")),
                       {k: cat(k) for k in ("episode", "chunk_index", "init_state", "success", "timeout", "n_exec",
                                            "request_step", "remaining_budget")})  # fmt: skip
    n_eps = len(parts)
    success_eps = sum(bool(p["success"][0]) for p in parts)
    stats = {"episodes": n_eps, "excluded_system_errors": excluded, "transitions": len(data),
             "success_episodes": success_eps, "failure_episodes": n_eps - success_eps,
             "timeout_episodes": sum(bool(p["timeout"][0]) for p in parts),
             "success_transitions": int(data.info["success"].sum()), "terminal_success_transitions": int((data.reward > 0).sum())}  # fmt: skip
    return data, stats


def split_by_init_state(data: Transitions, train_ids, val_ids) -> tuple[Transitions, Transitions]:
    train_ids, val_ids = set(int(i) for i in train_ids), set(int(i) for i in val_ids)
    if train_ids & val_ids:
        raise ValueError(f"init states in both splits: {sorted(train_ids & val_ids)}")
    used = set(data.info["init_state"].tolist())
    if used & set(TEST_INIT_STATES):
        raise ValueError(f"test init states {sorted(used & set(TEST_INIT_STATES))} found in critic data")
    if used - train_ids - val_ids:
        raise ValueError(f"init states in no split: {sorted(used - train_ids - val_ids)}")
    init = data.info["init_state"]
    return data.subset(np.isin(init, list(train_ids))), data.subset(np.isin(init, list(val_ids)))


def collection_episodes(collection_cfg: dict, arm: str, suite: str, task_id: int) -> list[tuple[Path, dict]]:
    """(run_dir, episode row) of one task from the collection sweep (exactly one complete record per task)."""
    from qguided_rtc.evaluation.sweep import completed_task_records

    records = completed_task_records(collection_cfg, arm).get((suite, task_id))
    if not records:
        raise ValueError(f"no complete collection record for {arm} {suite}/{task_id}")
    run_dir, record = records[0]
    return [(run_dir, row) for row in record["episodes"]]
