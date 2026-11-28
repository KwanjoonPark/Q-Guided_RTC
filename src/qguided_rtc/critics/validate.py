"""Validation of a trained chunk critic on held-out initial states (protocol: docs/experiment_protocol.md §9).

For a split: TD residual of the deployed (target) critic; Q̄ vs Monte-Carlo return (Pearson / Spearman / MAE,
quantile calibration); AUROC of Q̄ for episode success (first chunk, all chunks); Q̄ by outcome; ensemble spread;
action-gradient norms, non-finite counts and a float64 finite-difference check of ∇_a Q̄; action sensitivity
(Q̄ with the true chunk vs chunks of other states, vs Gaussian-perturbed chunks), i.e. whether Q̄ depends on the
action at all or only predicts the outcome from the observation (compare with the V(s) control model).
"""

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import pearsonr, rankdata, spearmanr

from qguided_rtc.critics.model import ChunkCritic


def auroc(score: np.ndarray, label: np.ndarray) -> float | None:
    label = label.astype(bool)
    n_pos, n_neg = int(label.sum()), int((~label).sum())
    if not n_pos or not n_neg:
        return None
    ranks = rankdata(score)
    return float((ranks[label].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


@torch.no_grad()
def predict(critic: ChunkCritic, data, actions: torch.Tensor | None = None, batch: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    qbar, qstd = [], []
    acts = data.actions if actions is None else actions
    for i in range(0, len(data), batch):
        s = slice(i, i + batch)
        qs = critic(data.images[s], data.state[s], acts[s])
        qbar.append(critic.aggregate(qs))
        qstd.append(qs.std(0, correction=0))
    return torch.cat(qbar).cpu().numpy(), torch.cat(qstd).cpu().numpy()


def action_gradients(critic: ChunkCritic, data, batch: int = 512) -> np.ndarray:
    out = []
    for i in range(0, len(data), batch):
        s = slice(i, i + batch)
        with torch.no_grad():
            feats = critic.encode(data.images[s], data.state[s])
        a = data.actions[s].clone().requires_grad_(True)
        with torch.enable_grad():
            q = critic.aggregate(critic.q_from_features(feats, a))
            (g,) = torch.autograd.grad(q.sum(), a)
        out.append(g.reshape(g.shape[0], -1))
    return torch.cat(out).cpu().numpy()


def finite_difference_check(critic: ChunkCritic, data, n: int = 32, eps: float = 1e-4, seed: int = 0) -> dict[str, float]:
    """Directional derivative of Q̄ w.r.t. the action: autograd vs central differences, both in float64."""
    c64 = copy.deepcopy(critic).double()
    n = min(n, len(data))
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randperm(len(data), generator=g)[:n].to(data.reward.device)
    img, st, a = data.images[idx].double(), data.state[idx].double(), data.actions[idx].double()
    u = torch.randn(a.shape, generator=g, dtype=torch.float64).to(a.device)
    u = u / u.reshape(n, -1).norm(dim=1)[:, None, None]
    with torch.no_grad():
        feats = c64.encode(img, st)
    a_req = a.clone().requires_grad_(True)
    with torch.enable_grad():
        q = c64.aggregate(c64.q_from_features(feats, a_req))
        (grad,) = torch.autograd.grad(q.sum(), a_req)
    auto = (grad * u).reshape(n, -1).sum(1)
    with torch.no_grad():
        fd = (c64.aggregate(c64.q_from_features(feats, a + eps * u)) - c64.aggregate(c64.q_from_features(feats, a - eps * u))) / (2 * eps)
    rel = (auto - fd).abs() / (fd.abs() + auto.abs()).clamp_min(1e-12) * 2
    return {"n": n, "eps": eps, "max_abs_err": float((auto - fd).abs().max()), "max_rel_err": float(rel.max()),
            "median_rel_err": float(rel.median()), "mean_abs_directional_derivative": float(auto.abs().mean())}  # fmt: skip


def action_sensitivity(critic: ChunkCritic, data, qbar: np.ndarray, n_shuffles: int = 8, sigmas=(0.1, 0.3, 1.0),
                       seed: int = 0) -> dict[str, Any]:  # fmt: skip
    rng = np.random.default_rng(seed)
    n = len(data)
    shuffled = []
    for _ in range(n_shuffles):
        perm = torch.as_tensor(rng.permutation(n), device=data.reward.device)
        q, _ = predict(critic, data, data.actions[perm])
        shuffled.append(q)
    shuffled = np.stack(shuffled)  # (K, N): same state, actions of other states
    delta = shuffled - qbar[None]
    gauss = {}
    for sigma in sigmas:
        noise = torch.randn(data.actions.shape, generator=torch.Generator(device="cpu").manual_seed(seed)).to(data.actions.device)
        q, _ = predict(critic, data, data.actions + sigma * noise)
        gauss[str(sigma)] = {"mean_delta": float((q - qbar).mean()), "mean_abs_delta": float(np.abs(q - qbar).mean()),
                             "frac_lower": float((q < qbar).mean())}  # fmt: skip
    across_states = float(qbar.std())
    within_state = float(shuffled.std(0).mean())
    return {"shuffled_actions": {"mean_delta": float(delta.mean()), "mean_abs_delta": float(np.abs(delta).mean()),
                                 "frac_lower_than_true": float((delta < 0).mean()),
                                 "within_state_std": within_state, "across_state_std": across_states,
                                 "within_to_across_ratio": within_state / across_states if across_states else None},
            "gaussian_perturbation": gauss}  # fmt: skip


def split_report(critic: ChunkCritic, data, vcfg: dict) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    qbar, qstd = predict(critic, data)
    nxt = data.next_index.cpu().numpy()
    r, disc, done = (x.cpu().numpy() for x in (data.reward, data.discount, data.done))
    target = r + disc * (1 - done) * qbar[nxt]
    mc = data.mc_return.cpu().numpy()
    success, chunk, episode = data.info["success"].astype(bool), data.info["chunk_index"], data.info["episode"]
    first = chunk == 0
    grads = action_gradients(critic, data) if critic.cfg.use_action else np.zeros((len(data), 1))  # V(s): no action input
    gnorm = np.linalg.norm(grads, axis=1)
    edges = np.unique(np.quantile(qbar, np.linspace(0, 1, int(vcfg.get("calibration_bins", 10)) + 1)))
    bins = np.clip(np.searchsorted(edges, qbar, side="right") - 1, 0, len(edges) - 2)
    calib = [{"q_mean": float(qbar[bins == b].mean()), "mc_mean": float(mc[bins == b].mean()), "n": int((bins == b).sum())}
             for b in range(len(edges) - 1) if (bins == b).any()]  # fmt: skip
    ece = sum(c["n"] * abs(c["q_mean"] - c["mc_mean"]) for c in calib) / len(qbar)
    desc = lambda x: {"n": int(x.size), "mean": float(x.mean()), "median": float(np.median(x)),  # noqa: E731
                      "p10": float(np.percentile(x, 10)), "p90": float(np.percentile(x, 90))} if x.size else None
    report = {
        "transitions": len(data), "episodes": int(len(np.unique(episode))),
        "success_episodes": int(len(np.unique(episode[success]))),
        "td_residual_mse": float(((qbar - target) ** 2).mean()),
        "pearson_q_mc": float(pearsonr(qbar, mc)[0]) if mc.std() > 0 else None,
        "spearman_q_mc": float(spearmanr(qbar, mc)[0]) if mc.std() > 0 else None,
        "mae_q_mc": float(np.abs(qbar - mc).mean()),
        "calibration": calib, "calibration_error": float(ece),
        "auroc_first_chunk": auroc(qbar[first], success[first]), "auroc_all_chunks": auroc(qbar, success),
        "q_first_chunk_success": desc(qbar[first & success]), "q_first_chunk_failure": desc(qbar[first & ~success]),
        "q_all_success": desc(qbar[success]), "q_all_failure": desc(qbar[~success]),
        "ensemble_std": desc(qstd),
        "action_grad_norm": desc(gnorm),
        "nonfinite_q": int((~np.isfinite(qbar)).sum()), "nonfinite_grad": int((~np.isfinite(grads)).sum()),
    }  # fmt: skip
    if critic.cfg.use_action:
        report["finite_difference"] = finite_difference_check(critic, data, n=int(vcfg.get("fd_samples", 32)))
        report["action_sensitivity"] = action_sensitivity(critic, data, qbar)
    arrays = {"q": qbar, "q_std": qstd, "mc": mc, "success": success, "chunk_index": chunk, "episode": episode,
              "init_state": data.info["init_state"], "grad_norm": gnorm, "remaining_budget": data.info["remaining_budget"]}  # fmt: skip
    return report, arrays


def validate(critic: ChunkCritic, train, val, vcfg: dict, out_dir: Path | None = None) -> dict[str, Any]:
    critic.eval()
    out, arrays = {}, {}
    for name, data in (("train", train), ("val", val)):
        out[name], arr = split_report(critic, data, vcfg)
        arrays.update({f"{name}_{k}": v for k, v in arr.items()})
    if out_dir is not None:
        np.savez_compressed(Path(out_dir) / "validation_arrays.npz", **arrays)
    return out


def main(argv: list[str] | None = None) -> None:
    """Re-run validation for a saved checkpoint (e.g. after a crash in validation); never overwrites metrics.json."""
    import argparse
    import json

    import torch

    from qguided_rtc.critics.data import build_transitions, collection_episodes, split_by_init_state
    from qguided_rtc.critics.model import load_critic
    from qguided_rtc.critics.train import REPO_ROOT
    from qguided_rtc.utils.config import load_experiment_config

    cli = argparse.ArgumentParser(description=main.__doc__)
    cli.add_argument("--checkpoint", type=Path, required=True, help="<run dir>/<suite>_<task>/critic.pt")
    args = cli.parse_args(argv)
    out = args.checkpoint.parent
    if (out / "metrics.json").exists():
        raise SystemExit(f"{out / 'metrics.json'} exists")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg, (suite, task_id) = ckpt["train_config"], ckpt["task"].split("/")
    critic = load_critic(args.checkpoint, device=device, which="target")
    episodes = collection_episodes(load_experiment_config(REPO_ROOT / cfg["data"]["collection_config"]), cfg["data"]["arm"], suite, int(task_id))
    data, _ = build_transitions(episodes, horizon=critic.cfg.action_horizon, action_dim=critic.cfg.action_dim,
                                gamma=float(cfg["train"]["gamma"]), image_size=critic.cfg.image_size, device=device)  # fmt: skip
    train, val = split_by_init_state(data, cfg["splits"]["train_init_states"], cfg["splits"]["val_init_states"])
    report = validate(critic, train, val, cfg.get("validation", {}), out)
    import csv

    with open(out / "curves.csv") as f:
        curves = list(csv.DictReader(f))
    metrics = {"task": ckpt["task"], "data": ckpt["data_stats"], "splits": ckpt["split_stats"],
               "curves_last": {k: float(v) for k, v in curves[-1].items()}, "validation": report,
               "train_wall_s": float(curves[-1]["elapsed_s"]), "validated_separately": True}  # fmt: skip
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    print(f"[validate] {ckpt['task']}: val AUROC first chunk {report['val']['auroc_first_chunk']} -> {out / 'metrics.json'}")


if __name__ == "__main__":
    main()

