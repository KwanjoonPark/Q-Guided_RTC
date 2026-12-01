"""EXP008 asset check: load every official AGF SmolVLA-LIBERO checkpoint with the official loaders (read-only).

Per task (40): critic (q, q_target strict load, cfg, parameter count, finite forward on random inputs), AGF M=1 and M=4
(cfg, step, strict load, parameter counts total / trainable, the checkpoint's frozen image encoder equal to the task
critic's q_target member-0 encoder, guidance output only in chunk indices 0-9 / action dims 0-6).
Versioned copy of the script that wrote outputs/EXP008/asset_check/official_checkpoints.json (same checks; only the
workspace path resolution and the refusal to overwrite differ).
Usage (AGF environment, one GPU):
  LIBERO_CONFIG_PATH=$QRTC_WORKSPACE/envs/agf_libero_config PYTHONDONTWRITEBYTECODE=1 \
    $QRTC_WORKSPACE/envs/agf_lerobot/bin/python scripts/evaluation/verify_agf_official_assets.py --out <json>
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch

WS = Path(os.environ.get("QRTC_WORKSPACE") or Path(__file__).resolve().parents[3])
AGF = WS / "third_party/reference_impl/agf"
CK = WS / "checkpoints/agf_official"
sys.path.insert(0, str(AGF))

from critics.libero import load_critic  # noqa: E402
from guidance.networks_libero import image_encoders_from_critic, load_guidance_checkpoint  # noqa: E402

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def count(m, trainable_only=False):
    return sum(p.numel() for p in m.parameters() if (p.requires_grad or not trainable_only))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", required=True)
    cli.add_argument("--device", default="cuda")
    a = cli.parse_args()
    if Path(a.out).exists():
        raise FileExistsError(a.out)
    torch.manual_seed(0)
    dev = a.device
    img = torch.rand(2, 3, 64, 64, device=dev)
    img2 = torch.rand(2, 3, 64, 64, device=dev)
    act = torch.randn(2, 10, 7, device=dev)
    xt = torch.randn(2, 50, 32, device=dev)
    rows, problems = [], []
    for s in SUITES:
        for t in range(10):
            key = f"{s}_{t}"
            cpath = next((CK / f"critics/smolvla_libero/{key}").glob("qpilots_*_q_step010000.pt"))
            raw = torch.load(cpath, map_location="cpu", weights_only=False)
            critic = load_critic(str(cpath), device=dev)  # strict load_state_dict of q and q_target
            with torch.no_grad():
                q = critic.q_target.pessimistic(img, img2, act)
                q_online = critic.q.pessimistic(img, img2, act)
            row = {"task": key, "critic_file": cpath.name, "critic_step": raw.get("step"), "critic_has_optimizer": "optimizer" in raw,
                   "critic_cfg": {k: raw["cfg"][k] for k in ("action_horizon", "action_dim", "ensemble_size", "cnn_channels", "feature_dim",
                                                              "hidden_dims", "rho", "gamma", "tau", "batch_size", "lr")},
                   "critic_params": count(critic), "critic_q_finite": bool(torch.isfinite(q).all()),
                   "critic_q_random_mean": float(q.mean()), "critic_target_differs_from_online": bool((q - q_online).abs().max() > 0)}
            enc0 = image_encoders_from_critic(critic, ensemble_size=1)[0]
            enc_ref = {k: v.detach().clone() for k, v in enc0.state_dict().items()}
            for m in ("m1", "m4"):
                gpath = CK / f"agf/smolvla_libero/{key}/{m}/ckpt_step_5000.pt"
                g_raw = torch.load(gpath, map_location="cpu", weights_only=False)
                enc_keys = [k for k in g_raw["model_state"] if "encoder" in k]
                enc_ck = {k.split("encoders.0.", 1)[-1] if "encoders.0." in k else k: v for k, v in g_raw["model_state"].items() if "encoder" in k}
                same_enc = all(torch.equal(enc_ref[k].cpu(), v.cpu()) for k, v in enc_ck.items() if k in enc_ref) and len(enc_ck) == len(enc_ref)
                fresh = load_critic(str(cpath), device=dev)  # fresh critic: load_guidance_checkpoint overwrites the shared encoder
                model, cfg, extra = load_guidance_checkpoint(str(gpath), image_encoders_from_critic(fresh, ensemble_size=1), device=dev)
                with torch.no_grad():
                    g = model(img, img2, xt, torch.full((2,), 0.5, device=dev))
                outside = g.clone()
                outside[:, :10, :7] = 0
                row[m] = {"step": extra["step"], "cfg": cfg.to_dict(), "params_total": count(model),
                          "params_trainable_excl_encoder": sum(p.numel() for n, p in model.named_parameters() if "encoder" not in n),
                          "encoder_tensors": len(enc_keys), "encoder_equals_critic_target0": bool(same_enc),
                          "output_shape": list(g.shape), "output_finite": bool(torch.isfinite(g).all()),
                          "output_outside_region_max": float(outside.abs().max()), "output_region_norm": float(g[:, :10, :7].norm()),
                          "has_optimizer": "optimizer_state" in g_raw}
                if not same_enc or float(outside.abs().max()) != 0.0 or not bool(torch.isfinite(g).all()):
                    problems.append((key, m))
            rows.append(row)
            print(key, "critic", row["critic_params"], "q", round(row["critic_q_random_mean"], 3), "| m1 enc==critic", row["m1"]["encoder_equals_critic_target0"],
                  "| m4 enc==critic", row["m4"]["encoder_equals_critic_target0"], flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"rows": rows, "problems": problems}, indent=2, default=str))
    print("problems:", problems)


if __name__ == "__main__":
    main()
