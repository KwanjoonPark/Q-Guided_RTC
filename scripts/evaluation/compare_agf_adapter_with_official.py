"""EXP008 integration check, part 2 (our environment: LeRobot v0.7.0): our adapter vs the official sampler, same inputs.

Input: the reference recorded by scripts/evaluation/record_agf_official_reference.py in the AGF environment (policy
batch, initial noise, every guided step's x_t / v_t / guided velocity / info, final raw chunk).
  component  each official step input (x_t, v_t, t) through `qguided_rtc.guidance.agf_official.OfficialAGFGuidance`:
             Q value (QGF), guidance vector g (official g = (v_t - v_guided) / w on chunk indices 0-9 x action dims
             0-6), guided velocity; plus the norms that decide whether the official clip / clamp is active
  chunk      HuggingFaceVLA/smolvla_libero loaded by LeRobot v0.7.0, the official batch and initial noise, sampled
             through our pipeline (vanilla: predict_action_chunk; guided: GuidedRTCProcessor hook with the adapter as
             extra_guidance), compared with the official raw chunk (model space, 50 x 7)
Usage: source scripts/setup/env.sh; CUDA_VISIBLE_DEVICES=<gpu> python scripts/evaluation/compare_agf_adapter_with_official.py \
         --ref <reference.pt> --out <json>
"""

import argparse
import json
from pathlib import Path

import torch
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

from qguided_rtc.guidance import agf_official as A
from qguided_rtc.guidance.rtc import install_rtc

REVISION = "6721902bc4d61e50a3bfdb11dfb4cb626f05d102"


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0))


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--ref", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    a = cli.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    dev = "cuda"
    ref = torch.load(a.ref, map_location="cpu", weights_only=False)
    policy = SmolVLAPolicy.from_pretrained("HuggingFaceVLA/smolvla_libero", revision=REVISION).to(dev).eval()
    for p in policy.parameters():
        p.requires_grad_(False)
    proc = install_rtc(policy, enabled=True, jacobian="identity", max_guidance_weight=5.0, schedule="exp", execution_horizon=50)
    out = {"reference": str(a.ref), "official_params_dtype": ref["params_dtype"], "ours_params_dtype": str(next(policy.parameters()).dtype),
           "ours_torch": torch.__version__, "cases": []}  # fmt: skip
    vanilla = {}  # suite -> (ours, official) unguided chunks: the guidance effect is compared as guided - vanilla
    for case in ref["cases"]:
        batch = {k: v.to(dev) for k, v in case["batch"].items()}
        noise = case["noise"].to(dev)
        mode, suite, w = case["mode"], case["suite"], case["weight"]
        rec = {"suite": suite, "mode": mode, "weight": w}
        guidance = None
        if mode != "none":
            critic, net = A.load_official(suite, 0, m=int(mode[-1]) if mode.startswith("agf") else None, device=dev)
            guidance = A.OfficialAGFGuidance("agf" if mode.startswith("agf") else "qgf", w, critic, net, record=True)
            guidance.begin_chunk(batch)
            dv, dq, dg, rel_g, cos_g, v_norm, g_norm, raw_norm, active = [], [], [], [], [], [], [], [], 0
            for st in case["steps"]:  # component check on the official step inputs
                x_t, v_t = st["x_t"].to(dev), st["v_t"].to(dev)
                v_ours = v_t + guidance(x_t, v_t, st["t"])
                mine = guidance.steps[-1]
                g_off = ((st["v_t"] - st["v_out"]) / w)[:, :10, :7].float()
                g_ours = mine["g"].float()
                dv.append(float((v_ours.cpu() - st["v_out"]).abs().max()))
                dg.append(float((g_ours - g_off).abs().max()))
                rel_g.append(float((g_ours - g_off).norm() / g_off.norm().clamp_min(1e-12)))
                cos_g.append(cosine(g_ours, g_off))
                v_norm.append(float(st["v_t"][:, :10, :7].float().norm()))
                g_norm.append(float(g_off.norm()))
                raw = mine["grad"] if mode == "qgf" else mine["g_raw"]
                raw_norm.append(float(raw.float().norm()))
                active += int(raw_norm[-1] > (1.0 if mode == "qgf" else v_norm[-1]))  # QGF: clip to 1.0; AGF: clamp to ||v||
                if mode == "qgf":
                    dq.append(abs(mine["q"] - st["info"]["q"]))
            n = len(case["steps"])
            rec.update(component_steps=n, component_max_abs_dv=max(dv), component_max_abs_dq=max(dq) if dq else None,
                       component_q_official=[st["info"]["q"] for st in case["steps"]] if dq else None,
                       component_max_abs_dg=max(dg), component_max_rel_dg=max(rel_g), component_min_cosine_g=min(cos_g),
                       official_velocity_region_norm_mean=sum(v_norm) / n, official_guidance_region_norm_mean=sum(g_norm) / n,
                       official_guidance_region_norm_max=max(g_norm), raw_guidance_region_norm_max=max(raw_norm),
                       guidance_over_velocity_norm_mean=sum(g / v for g, v in zip(g_norm, v_norm, strict=True)) / n,
                       weighted_guidance_over_velocity_norm_mean=w * sum(g / v for g, v in zip(g_norm, v_norm, strict=True)) / n,
                       clip_active_steps=active)  # fmt: skip
            rec["guided_term_norm_mean"] = float(torch.stack([(s["v_out"] - s["v_t"])[:, :10, :7].float().norm() for s in case["steps"]]).mean())
            guidance.begin_chunk(batch)  # fresh logs for the full-chunk run
        proc.extra_guidance = guidance
        with torch.inference_mode(False), torch.no_grad():
            chunk = policy.predict_action_chunk(batch, noise=noise.clone()).float().cpu()
        off = case["raw_action"].float()
        d = (chunk[:, :, :7] - off).abs()
        if mode == "none":
            vanilla[suite] = (chunk[:, :, :7], off)
        else:
            eo, ef = chunk[:, :, :7] - vanilla[suite][0], off - vanilla[suite][1]
            rec.update(effect_official_max=float(ef.abs().max()), effect_diff_max=float((eo - ef).abs().max()),
                       effect_cosine=cosine(eo, ef), effect_first10_cosine=cosine(eo[:, :10], ef[:, :10]))  # fmt: skip
        rec.update(chunk_max_abs_diff=float(d.max()), chunk_max_abs_diff_first10=float(d[:, :10].max()), chunk_mean_abs_diff=float(d.mean()),
                   chunk_official_abs_mean=float(off.abs().mean()), ours_guided_steps=len(guidance.steps) if guidance is not None else 0)  # fmt: skip
        print({k: v for k, v in rec.items() if k != "component_q_official"}, flush=True)
        out["cases"].append(rec)
    proc.extra_guidance = None
    a.out.write_text(json.dumps(out, indent=2))
    print("saved", a.out)


if __name__ == "__main__":
    main()
