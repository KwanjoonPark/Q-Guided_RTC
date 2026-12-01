"""EXP008 latency of the official AGF sampler (AGF environment, one idle GPU, batch size 1, CUDA-synchronised).

Same GPU, same policy batch and same initial noise (`set_seed(seed)` before every call, outside the timed region) for
every mode: Vanilla (none), QGF (released code: Python loop over the 10 critic members), AGF M=1 and AGF M=4, each at the
Table 10 weight of the batch's suite, plus `qgf_vmap`: the same critic evaluated with torch.func.vmap over the ensemble
(a wrapper around the official critic that exists only in this script; the paper times a "vectorized (vmap)" QGF, which
the released code does not contain).

Three quantities per (suite, mode), reported separately and never mixed:
  chunk      end-to-end `sample_action_chunk` (VLM prefix + 10 flow steps including guidance), uninstrumented
  guidance   one guidance step = one call of the official `qgf_velocity` / `guidance_net_velocity` (critic forward +
             backward + clip, or guidance-network forward + rescale), timed inside the sampling loop in a separate
             instrumented pass (CUDA-synchronised around every call), together with the prefix and denoise-step times
  overhead   chunk latency minus the Vanilla chunk latency of the same batch (per chunk, and per flow step = / 10)
Peak GPU memory = torch.cuda.max_memory_allocated over the timed chunk calls with the models loaded as evaluate.py loads
them (policy; + critic for QGF; + critic and guidance network for AGF); `allocated_before_mb` is the weights alone.

Input: the policy batches recorded by scripts/evaluation/record_agf_official_reference.py (first observation of task 0
of each suite). Usage (AGF environment):
  CUDA_VISIBLE_DEVICES=<gpu> PYTHONDONTWRITEBYTECODE=1 $QRTC_WORKSPACE/envs/agf_lerobot/bin/python \
    scripts/evaluation/benchmark_agf_official_latency.py --ref <reference.pt> --out <latency.json>
"""

import argparse
import copy
import gc
import json
import math
import os
import subprocess
import sys
import time
from argparse import Namespace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
WS = Path(os.environ.get("QRTC_WORKSPACE") or REPO.parent)
AGF = WS / "third_party/reference_impl/agf"
sys.path.insert(0, str(AGF))

import guidance.sampling_smolvla as S  # noqa: E402
from critics.libero import load_critic  # noqa: E402
from guidance.networks_libero import image_encoders_from_critic, load_guidance_checkpoint  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402

CK = WS / "checkpoints/agf_official"
MODES = ["none", "qgf", "qgf_vmap", "agf_m1", "agf_m4"]
CONTROL_HZ = 20


class VmapCritic:
    """`reward()` of the official critic's target ensemble through torch.func.vmap (same parameters and pessimistic rule)."""

    def __init__(self, critic):
        from torch.func import functional_call, stack_module_state

        members = list(critic.q_target.qs)
        self.cfg = critic.cfg
        self.params, self.buffers = stack_module_state(members)
        base = copy.deepcopy(members[0]).to("meta")
        self.fn = torch.vmap(lambda p, b, image, image2, action: functional_call(base, (p, b), (image, image2, action)),
                             in_dims=(0, 0, None, None, None))  # fmt: skip

    def reward(self, image, image2, action, use_target=True):
        q = self.fn(self.params, self.buffers, image, image2, action).transpose(0, 1)  # (batch, ensemble)
        return q.mean(dim=-1) - self.cfg.rho * q.std(dim=-1, unbiased=False)


def stats(ms: list[float]) -> dict:
    x = np.asarray(ms, dtype=np.float64)
    return {"n": len(x), "mean_ms": float(x.mean()), "median_ms": float(np.median(x)), "p95_ms": float(np.percentile(x, 95)),
            "std_ms": float(x.std()), "min_ms": float(x.min()), "max_ms": float(x.max())}  # fmt: skip


def git_state(path: Path) -> dict:
    head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    return {"commit": head, "dirty": bool(subprocess.check_output(["git", "-C", str(path), "status", "--porcelain"], text=True).strip())}


def count(module) -> int:
    return sum(p.numel() for p in module.parameters())


def load_models(suite: str, mode: str, dev: str):
    critic = net = None
    if mode != "none":
        critic = load_critic(str(CK / f"critics/smolvla_libero/{suite}_0/qpilots_libero_q_step010000.pt"), device=dev).eval()
        for p in critic.parameters():
            p.requires_grad_(False)
    if mode.startswith("agf"):
        net, _, _ = load_guidance_checkpoint(str(CK / f"agf/smolvla_libero/{suite}_0/{mode[-2:]}/ckpt_step_5000.pt"),
                                             image_encoders_from_critic(critic, ensemble_size=1), device=dev)  # fmt: skip
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
    return critic, net


def main():
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--ref", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--rounds", type=int, default=2, help="the whole (suite x mode) grid is repeated; samples are pooled")
    cli.add_argument("--n-warmup", type=int, default=5)
    cli.add_argument("--n-timed", type=int, default=50, help="timed end-to-end chunk calls per round")
    cli.add_argument("--n-instrumented", type=int, default=20, help="instrumented chunk calls per round (after 3 warm-up calls)")
    a = cli.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    dev = "cuda"
    ref = torch.load(a.ref, map_location="cpu", weights_only=False)
    cases = {(c["suite"], c["mode"]): c for c in ref["cases"]}
    suites = list(dict.fromkeys(c["suite"] for c in ref["cases"]))
    meta = {"started": datetime.now().astimezone().isoformat(timespec="seconds"), "gpu": torch.cuda.get_device_name(0),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "torch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn_benchmark": torch.backends.cudnn.benchmark, "agf_repo": git_state(AGF), "main_repo": git_state(REPO),
            "reference": str(a.ref), "rounds": a.rounds, "n_warmup": a.n_warmup, "n_timed_per_round": a.n_timed,
            "n_instrumented_per_round": a.n_instrumented, "batch_size": 1, "control_hz": CONTROL_HZ, "loadavg_start": os.getloadavg(),
            "gpu_memory_used_before_mb": torch.cuda.mem_get_info()[1] / 2**20 - torch.cuda.mem_get_info()[0] / 2**20}  # fmt: skip
    policy = SmolVLAPolicy.from_pretrained("HuggingFaceVLA/smolvla_libero").to(dev).eval()
    for p in policy.parameters():
        p.requires_grad_(False)
    meta["policy_params"] = count(policy)
    orig = {"prefix": S.build_policy_prefix, "qgf": S.qgf_velocity, "agf": S.guidance_net_velocity, "denoise": policy.model.denoise_step}
    timers: dict[str, list[float]] = {}

    def timed(name, fn):
        def wrapper(*args, **kwargs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = fn(*args, **kwargs)
            torch.cuda.synchronize()
            timers.setdefault(name, []).append((time.perf_counter() - t0) * 1e3)
            return out

        return wrapper

    def instrument(on: bool):
        S.build_policy_prefix = timed("prefix", orig["prefix"]) if on else orig["prefix"]
        S.qgf_velocity = timed("guidance", orig["qgf"]) if on else orig["qgf"]
        S.guidance_net_velocity = timed("guidance", orig["agf"]) if on else orig["agf"]
        policy.model.denoise_step = timed("denoise", orig["denoise"]) if on else orig["denoise"]

    acc: dict = {}
    vmap_check = {}
    for rnd in range(a.rounds):
        for suite in suites:
            for mode in MODES:
                case = cases[(suite, "qgf" if mode == "qgf_vmap" else mode)]
                batch = {k: v.to(dev) for k, v in case["batch"].items()}
                seed, w = case["seed"], case["weight"]
                critic, net = load_models(suite, mode, dev)
                sampler_critic = critic
                if mode == "qgf_vmap":
                    sampler_critic = VmapCritic(critic)
                    if rnd == 0:  # the vectorised critic must reproduce the official loop (value and action gradient)
                        image, image2 = S.qpilots_images(batch)
                        act = case["steps"][0]["x_t"][:, :10, :7].to(dev).float().requires_grad_(True)
                        q_loop, q_vmap = critic.reward(image, image2, act), sampler_critic.reward(image, image2, act)
                        g_loop, g_vmap = torch.autograd.grad(q_loop.sum(), act)[0], torch.autograd.grad(q_vmap.sum(), act)[0]
                        vmap_check[suite] = {"q_loop": float(q_loop), "q_abs_diff": float((q_loop - q_vmap).abs().max()),
                                             "grad_max_abs_diff": float((g_loop - g_vmap).abs().max()), "grad_abs_max": float(g_loop.abs().max())}  # fmt: skip
                args = Namespace(mode="agf" if mode.startswith("agf") else "qgf" if mode.startswith("qgf") else mode, qpilots_image_size=64,
                                 critic_horizon=10, qgf_weight=w, qgf_max_norm=1.0, agf_weight=w, agf_weight_schedule="constant",
                                 agf_weight_schedule_max=8.0, qrerank_k=8)  # fmt: skip
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
                instrument(False)
                chunk_ms, chunks = [], []
                for i in range(a.n_warmup + a.n_timed):
                    S.set_seed(seed)  # same initial noise for every call and every mode (untimed)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    raw, _ = S.sample_action_chunk(policy, sampler_critic, net, batch, args)
                    torch.cuda.synchronize()
                    if i >= a.n_warmup:
                        chunk_ms.append((time.perf_counter() - t0) * 1e3)
                        chunks.append(raw.float().cpu())
                peak, peak_reserved = torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()
                instrument(True)
                inst_ms = []
                for i in range(3 + a.n_instrumented):
                    timers.clear()
                    S.set_seed(seed)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    S.sample_action_chunk(policy, sampler_critic, net, batch, args)
                    torch.cuda.synchronize()
                    if i >= 3:
                        inst_ms.append((time.perf_counter() - t0) * 1e3)
                        r = acc.setdefault((suite, mode), {"chunk": [], "round_mean": [], "inst": [], "prefix": [], "denoise": [], "guidance": [], "mem": []})
                        for name in ("prefix", "denoise", "guidance"):
                            r[name] += timers.get(name, [])
                instrument(False)
                r = acc.setdefault((suite, mode), {"chunk": [], "round_mean": [], "inst": [], "prefix": [], "denoise": [], "guidance": [], "mem": []})
                r["chunk"] += chunk_ms
                r["round_mean"].append(float(np.mean(chunk_ms)))
                r["inst"] += inst_ms
                r["mem"].append({"allocated_before_mb": before / 2**20, "peak_allocated_mb": peak / 2**20, "peak_reserved_mb": peak_reserved / 2**20})
                r["weight"] = w
                r["repeat_diff"] = max(r.get("repeat_diff", 0.0), max(float((c - chunks[0]).abs().max()) for c in chunks))
                r["reference_diff"] = max(r.get("reference_diff", 0.0), float((chunks[0] - case["raw_action"].float()).abs().max()))
                r["params"] = {"critic_target_ensemble": count(critic.q_target) if critic is not None else 0,
                               "guidance_net_total": count(net) if net is not None else 0,
                               "guidance_net_excl_encoder": sum(p.numel() for n, p in net.named_parameters() if "encoder" not in n) if net is not None else 0}  # fmt: skip
                step = f" | guidance step {np.mean(timers['guidance']):.3f} ms" if timers.get("guidance") else ""
                print(f"[round {rnd}] {suite} {mode}: chunk {np.mean(chunk_ms):.1f} ms (median {np.median(chunk_ms):.1f}, "
                      f"p95 {np.percentile(chunk_ms, 95):.1f}){step} | peak {peak / 2**20:.0f} MB", flush=True)  # fmt: skip
                del critic, net, sampler_critic
    rows = []
    for (suite, mode), r in acc.items():
        base = acc[(suite, "none")]
        c = stats(r["chunk"])
        row = {"suite": suite, "mode": mode, "weight": r["weight"], **c, "round_mean_ms": r["round_mean"],
               "d_steps_mean_latency": math.ceil(c["mean_ms"] * CONTROL_HZ / 1e3 - 1e-9), "d_steps_p95_latency": math.ceil(c["p95_ms"] * CONTROL_HZ / 1e3 - 1e-9),
               "overhead_ms": c["mean_ms"] - float(np.mean(base["chunk"])), "overhead_median_ms": c["median_ms"] - float(np.median(base["chunk"])),
               "guidance_step": stats(r["guidance"]) if r["guidance"] else None, "denoise_step": stats(r["denoise"]), "prefix": stats(r["prefix"]),
               "instrumented_chunk": stats(r["inst"]),
               "allocated_before_mb": max(m["allocated_before_mb"] for m in r["mem"]), "peak_allocated_mb": max(m["peak_allocated_mb"] for m in r["mem"]),
               "peak_reserved_mb": max(m["peak_reserved_mb"] for m in r["mem"]), "chunk_repeat_max_abs_diff": r["repeat_diff"],
               "chunk_vs_reference_max_abs_diff": r["reference_diff"], "params": r["params"]}  # fmt: skip
        row["overhead_per_flow_step_ms"] = row["overhead_ms"] / 10
        row["overhead_relative"] = row["overhead_ms"] / float(np.mean(base["chunk"]))
        row["peak_minus_before_mb"] = row["peak_allocated_mb"] - row["allocated_before_mb"]
        rows.append(row)
    meta.update(finished=datetime.now().astimezone().isoformat(timespec="seconds"), loadavg_end=os.getloadavg())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"meta": meta, "vmap_check": vmap_check, "rows": rows}, indent=2))
    print("saved", a.out)


if __name__ == "__main__":
    main()
