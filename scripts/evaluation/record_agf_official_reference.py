"""EXP008 integration check, part 1 (AGF environment): record the official sampler's inputs and outputs.

For the first observation of task 0 of each suite (official LiberoEnv reset with the official episode seed; no env step
is taken) and each mode (none, QGF, AGF M=1, AGF M=4 at the Table 10 weights), call the official `sample_action_chunk`
after `set_seed(seed)` and record, without modifying the official code (runtime wrappers only): the policy batch, the
initial noise, every guided step's (x_t, v_t, t, guided velocity) and info, and the final raw (model-space) chunk.
Usage (AGF environment, one GPU):
  LIBERO_CONFIG_PATH=$QRTC_WORKSPACE/envs/agf_libero_config MUJOCO_GL=egl PYTHONDONTWRITEBYTECODE=1 \
    $QRTC_WORKSPACE/envs/agf_lerobot/bin/python scripts/evaluation/record_agf_official_reference.py --out <file.pt>
"""

import argparse
import os
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import torch

WS = Path(os.environ.get("QRTC_WORKSPACE") or Path(__file__).resolve().parents[3])
AGF = WS / "third_party/reference_impl/agf"
sys.path.insert(0, str(AGF))

import guidance.sampling_smolvla as S  # noqa: E402
from critics.libero import load_critic  # noqa: E402
from guidance.networks_libero import image_encoders_from_critic, load_guidance_checkpoint  # noqa: E402
from lerobot.envs.libero import LiberoEnv, _get_suite  # noqa: E402
from lerobot.policies import make_pre_post_processors  # noqa: E402
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy  # noqa: E402
from lerobot.processor import LiberoProcessorStep, PolicyProcessorPipeline  # noqa: E402

WEIGHTS = {"qgf": {"libero_goal": 4.0, "libero_object": 1.0, "libero_spatial": 2.0, "libero_10": 1.0},  # AGF paper Table 10
           "agf_m1": {"libero_goal": 4.0, "libero_object": 2.0, "libero_spatial": 2.0, "libero_10": 2.0},
           "agf_m4": {"libero_goal": 4.0, "libero_object": 2.0, "libero_spatial": 4.0, "libero_10": 4.0}}  # fmt: skip
CK = WS / "checkpoints/agf_official"


def main():
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--suites", nargs="+", default=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    a = cli.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    dev = "cuda"
    policy = SmolVLAPolicy.from_pretrained("HuggingFaceVLA/smolvla_libero").to(dev).eval()
    for p in policy.parameters():
        p.requires_grad_(False)
    pre, post = make_pre_post_processors(policy.config, pretrained_path="HuggingFaceVLA/smolvla_libero")
    env_pre = PolicyProcessorPipeline(steps=[LiberoProcessorStep()])
    records = {"params_dtype": str(next(policy.parameters()).dtype), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
               "agf_commit": subprocess.check_output(["git", "-C", str(AGF), "rev-parse", "HEAD"], text=True).strip(), "cases": []}  # fmt: skip
    calls = []
    orig_qgf, orig_agf = S.qgf_velocity, S.guidance_net_velocity

    def qgf_wrap(**kw):
        out, info = orig_qgf(**kw)
        calls.append({"t": kw["t"], "x_t": kw["x_t"].detach().cpu(), "v_t": kw["v_t"].detach().cpu(), "v_out": out.detach().cpu(), "info": info})
        return out, info

    def agf_wrap(**kw):
        out, info = orig_agf(**kw)
        calls.append({"t": float(kw["t_tensor"][0]), "x_t": kw["x"].detach().cpu(), "v_t": kw["v_psi"].detach().cpu(), "v_out": out.detach().cpu(), "info": info})
        return out, info

    S.qgf_velocity, S.guidance_net_velocity = qgf_wrap, agf_wrap
    for suite in a.suites:
        task_id, seed = 0, S.episode_seed(0, 0, 0)
        env = LiberoEnv(_get_suite(suite), task_id, suite, obs_type="pixels_agent_pos", episode_length=300)
        S.set_seed(seed)
        obs, _ = env.reset(seed=seed)
        batch = S.obs_to_batch(obs, env.task_description, env_pre, pre)
        task = env.task_description
        env.close()
        crit_path = CK / f"critics/smolvla_libero/{suite}_{task_id}/qpilots_libero_q_step010000.pt"
        for mode in ("none", "qgf", "agf_m1", "agf_m4"):
            critic = guidance_model = None
            if mode != "none":
                critic = load_critic(str(crit_path), device=dev).eval()
                for p in critic.parameters():
                    p.requires_grad_(False)
            if mode.startswith("agf"):
                gpath = CK / f"agf/smolvla_libero/{suite}_{task_id}/{mode[-2:]}/ckpt_step_5000.pt"
                guidance_model, _, _ = load_guidance_checkpoint(str(gpath), image_encoders_from_critic(critic, ensemble_size=1), device=dev)
                guidance_model.eval()
            w = WEIGHTS.get(mode, {}).get(suite, 0.0)
            args = Namespace(mode="agf" if mode.startswith("agf") else mode, qpilots_image_size=64, critic_horizon=10, qgf_weight=w,
                             qgf_max_norm=1.0, agf_weight=w, agf_weight_schedule="constant", agf_weight_schedule_max=8.0, qrerank_k=8)  # fmt: skip
            noise_box = {}
            orig_noise = policy.model.sample_noise

            def noise_wrap(shape, device, _o=orig_noise, _box=noise_box):
                n = _o(shape, device)
                _box["noise"] = n.detach().cpu()
                return n

            policy.model.sample_noise = noise_wrap
            calls.clear()
            S.set_seed(seed)
            raw, info = S.sample_action_chunk(policy, critic, guidance_model, batch, args)
            policy.model.sample_noise = orig_noise
            records["cases"].append({"suite": suite, "task_id": task_id, "seed": seed, "mode": mode, "weight": w,
                                     "batch": {k: v.detach().cpu() for k, v in batch.items() if torch.is_tensor(v)},
                                     "task": task, "noise": noise_box["noise"], "raw_action": raw.detach().cpu(),
                                     "info": info, "steps": [dict(c) for c in calls]})  # fmt: skip
            print(suite, mode, "w", w, "steps", len(calls), "chunk[0,:2]", raw[0, :2].float().cpu().numpy().round(4).tolist(), "info", info, flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(records, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
