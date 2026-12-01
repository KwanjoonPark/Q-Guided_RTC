"""EXP009 pre-flight (our environment, LeRobot v0.7.0): the official AGF base policy, critics and guidance networks in
our evaluation pipeline, checked before any benchmark rollout.

  tasks        every (suite, task id) names the same task, BDDL file and init-state array as in the AGF environment
  checkpoints  critic and AGF M=4 checkpoint of all 40 tasks load through the adapter; md5 = the release manifest
  observation  our env + preprocessing (as lerobot_eval.rollout builds the policy batch) at seed 0 / init state 0 against
               the batch the official pipeline built for the same reset (EXP008 reference): tokens, state, images
  actions      our postprocessor's un-normalisation statistics against the checkpoint's own file
  component    the official step inputs through the guidance objects our runner builds: Q, guidance vector, guided velocity
  convention   flow times seen by the hook = the official ones; guidance term = -w * (dQ/dx) for QGF; guided chunks score a
               higher official Q than the unguided chunk from the same noise
  weight 0     plain sampling (no hook, inference mode: the Vanilla arm) = hook without guidance = QGF at w 0 = AGF at w 0
  chunk        our end-to-end chunk (our batch, official noise) against the official chunk (informative: the pipelines
               differ at the 1e-2 level already without guidance, EXP008 K42)
Usage: source scripts/setup/env.sh; eval "$(python -m qguided_rtc.utils.egl --env-for-gpu <gpu>)"
       python scripts/evaluation/verify_exp009_integration.py --config configs/experiment/exp009_verify.yaml \
         --ref <official_reference_4suites.pt> --official-tasks <dump_agf_env_tasks json> --out <json>
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from qguided_rtc.evaluation.latency_benchmark import build_policy, to_policy_batch
from qguided_rtc.evaluation.libero_eval import _parse_lerobot_config, build_lerobot_eval_args, check_policy_expectations
from qguided_rtc.guidance import agf_official as A
from qguided_rtc.guidance.rtc import install_rtc
from qguided_rtc.utils.config import load_experiment_config

SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a.flatten().float(), b.flatten().float(), dim=0))


def check_tasks(official_path: Path) -> dict:
    from lerobot.sim.integrations.libero import _get_suite, get_task_init_states  # LeRobot v0.7.0 location

    official = {(t["suite"], t["task_id"]): t for t in json.loads(official_path.read_text())["tasks"]}
    mismatches, n = [], 0
    for name in SUITES:
        suite = _get_suite(name)
        for i, task in enumerate(suite.tasks):
            states = np.asarray(get_task_init_states(suite, i))
            ours = {"name": task.name, "language": task.language, "bddl_file": task.bddl_file, "init_states_shape": list(states.shape),
                    "init_states_md5": hashlib.md5(np.ascontiguousarray(states).tobytes()).hexdigest()}  # fmt: skip
            diff = [k for k, v in ours.items() if official[(name, i)][k] != v]
            mismatches += [{"suite": name, "task_id": i, "fields": diff}] if diff else []
            n += 1
    return {"tasks_compared": n, "official_tasks": len(official), "mismatches": mismatches, "passed": n == len(official) == 40 and not mismatches}


def check_checkpoints(guidance_cfgs: dict) -> dict:
    root = Path(os.environ["QRTC_CHECKPOINT_ROOT"]) / "agf_official"
    manifest = pd.read_csv(root / "metadata/MANIFEST.tsv", sep="\t").set_index("dest")["md5"].to_dict()
    problems, loaded = [], 0
    for suite in SUITES:
        for task in range(10):
            critic_path, net_path = A.checkpoint_paths(suite, task, guidance_cfgs["agf"]["m"])
            for path in (critic_path, net_path):
                if md5(path) != manifest[str(path.relative_to(root))]:
                    problems.append(f"md5 {path}")
            try:
                critic, net = A.load_official(suite, task, m=guidance_cfgs["agf"]["m"], device="cpu")
                loaded += 1
                if critic.cfg.action_horizon != 10 or critic.cfg.action_dim != 7 or net is None:
                    problems.append(f"shape {suite}_{task}")
            except Exception as error:  # noqa: BLE001 - reported, the check fails
                problems.append(f"load {suite}_{task}: {error}")
    return {"tasks_loaded": loaded, "problems": problems, "passed": loaded == 40 and not problems}


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--config", required=True)
    cli.add_argument("--ref", required=True, type=Path)
    cli.add_argument("--official-tasks", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    from lerobot.envs.factory import make_env
    from lerobot.utils.import_utils import register_third_party_plugins

    register_third_party_plugins()
    cfg = load_experiment_config(args.config)
    guidance_cfgs = {name: load_experiment_config(args.config, groups={"method": f"official_{name}"})["method"]["guidance"] for name in ("qgf", "agf")}
    out: dict = {"config": args.config, "reference": str(args.ref), "torch": torch.__version__}
    out["tasks"] = check_tasks(args.official_tasks)
    out["checkpoints"] = check_checkpoints(guidance_cfgs)
    print("tasks", out["tasks"]["passed"], "| checkpoints", out["checkpoints"]["passed"], flush=True)

    lerobot_cfg = _parse_lerobot_config(build_lerobot_eval_args(cfg, args.out.parent / "unused"))
    out["policy_fields"] = check_policy_expectations(cfg, lerobot_cfg)
    policy, pre, post, env_pre, _ = build_policy(lerobot_cfg)
    policy.requires_grad_(False)
    dev = next(policy.parameters()).device
    ref = torch.load(args.ref, map_location="cpu", weights_only=False)
    cases = {(c["suite"], c["mode"]): c for c in ref["cases"]}

    # ---- action un-normalisation: our postprocessor against the checkpoint's own statistics file
    from huggingface_hub import snapshot_download
    from lerobot.processor.normalize_processor import UnnormalizerProcessorStep
    from safetensors.torch import load_file

    snap = Path(snapshot_download(cfg["policy"]["checkpoint"]["repo_id"], revision=cfg["policy"]["checkpoint"]["revision"], local_files_only=True))
    stats_file = load_file(str(snap / json.loads((snap / "policy_postprocessor.json").read_text())["steps"][-1]["state_file"]))
    step = next(s for s in post.steps if isinstance(s, UnnormalizerProcessorStep))
    mean, std = step._tensor_stats["action"]["mean"].float().cpu(), step._tensor_stats["action"]["std"].float().cpu()
    raw = cases[("libero_goal", "none")]["raw_action"].float()
    env_action = post(raw.to(dev)).float().cpu()
    out["actions"] = {"mean_max_abs_diff": float((mean - stats_file["action.mean"]).abs().max()), "std_max_abs_diff": float((std - stats_file["action.std"]).abs().max()),
                      "postprocess_vs_formula_max_abs_diff": float((env_action - (raw * std + mean)).abs().max()), "action_dim": int(env_action.shape[-1])}  # fmt: skip
    out["actions"]["passed"] = max(out["actions"]["mean_max_abs_diff"], out["actions"]["std_max_abs_diff"]) == 0.0 and out["actions"]["postprocess_vs_formula_max_abs_diff"] < 1e-5

    # ---- observation: our env + preprocessing at the official reset (seed 0, init state 0)
    batches, obs_rows = {}, []
    for suite, tasks in make_env(lerobot_cfg.env, n_envs=1, use_async_envs=False).items():
        for task_id, env in tasks.items():
            observation, _ = env.reset(seed=[cases[(suite, "none")]["seed"]])
            batch = to_policy_batch(observation, env, env_pre, pre)
            description = list(env.call("task_description"))[0]
            env.close()
            official = cases[(suite, "none")]["batch"]
            row = {"suite": suite, "task_id": int(task_id), "task_equal": description == cases[(suite, "none")]["task"]}
            for key, value in official.items():
                mine = batch[key].detach().cpu()
                row[f"{key}.shape_equal"] = tuple(mine.shape) == tuple(value.shape)
                if value.dtype in (torch.int64, torch.bool):
                    row[f"{key}.equal"] = bool(row[f"{key}.shape_equal"] and torch.equal(mine, value))
                elif row[f"{key}.shape_equal"]:
                    d = (mine.float() - value.float()).abs()
                    row[f"{key}.max_abs_diff"], row[f"{key}.mean_abs_diff"] = float(d.max()), float(d.mean())
            obs_rows.append(row)
            batches[suite] = {k: v for k, v in batch.items()}
            print("observation", json.dumps(row), flush=True)
    img = [r[f"observation.images.{k}.mean_abs_diff"] for r in obs_rows for k in ("image", "image2")]
    out["observation"] = {"rows": obs_rows, "state_max_abs_diff": max(r["observation.state.max_abs_diff"] for r in obs_rows),
                          "image_mean_abs_diff_max": max(img), "image_max_abs_diff_max": max(r[f"observation.images.{k}.max_abs_diff"] for r in obs_rows for k in ("image", "image2"))}  # fmt: skip
    out["observation"]["passed"] = (all(r["task_equal"] and r["observation.language.tokens.equal"] and r["observation.language.attention_mask.equal"]
                                        and all(r[f"{k}.shape_equal"] for k in cases[(r["suite"], "none")]["batch"]) for r in obs_rows)
                                    and out["observation"]["state_max_abs_diff"] < 1e-4 and out["observation"]["image_mean_abs_diff_max"] < 2 / 255)  # fmt: skip

    # ---- sampling: plain (Vanilla arm) -> hook -> weight 0 -> guided, same noise; component checks on official steps
    def sample(batch, noise, plain=False):
        ctx = torch.inference_mode() if plain else torch.inference_mode(False)
        with ctx, torch.no_grad():
            return policy.predict_action_chunk(dict(batch), noise=noise.clone()).float().cpu()

    plain = {s: {"ours": sample(batches[s], cases[(s, "none")]["noise"].to(dev), plain=True),
                 "official_batch": sample({k: v.to(dev) for k, v in cases[(s, "none")]["batch"].items()}, cases[(s, "none")]["noise"].to(dev), plain=True)}
             for s in batches}  # before the hook is installed: exactly what the Vanilla arm runs
    proc = install_rtc(policy, enabled=True, jacobian="identity", max_guidance_weight=5.0, schedule="exp", execution_horizon=policy.config.chunk_size)
    rows = []
    for suite in batches:
        batch, noise = batches[suite], cases[(suite, "none")]["noise"].to(dev)
        official_batch = {k: v.to(dev) for k, v in cases[(suite, "none")]["batch"].items()}
        proc.extra_guidance = None
        hook = sample(batch, noise)
        row = {"suite": suite, "hook_vs_plain_max_abs_diff": float((hook - plain[suite]["ours"]).abs().max()),
               "repeat_max_abs_diff": float((sample(batch, noise) - hook).abs().max()),
               "plain_vs_official_chunk_max_abs_diff": float((plain[suite]["ours"][:, :, :7] - cases[(suite, "none")]["raw_action"].float()).abs().max()),
               "plain_official_batch_vs_official_chunk_max_abs_diff": float((plain[suite]["official_batch"][:, :, :7] - cases[(suite, "none")]["raw_action"].float()).abs().max())}  # fmt: skip
        scorer_critic, _ = A.load_official(suite, 0, device=str(dev))
        scorer = A.OfficialAGFGuidance("qgf", 1.0, scorer_critic)
        scorer.begin_chunk(batch)
        q_plain = float(scorer.q_value(plain[suite]["ours"].to(dev)))
        for name, mode in (("qgf", "official_qgf"), ("agf", "agf_m4")):
            g = guidance_cfgs[name]
            critic, net = A.load_official(suite, 0, m=g["m"] if name == "agf" else None, device=str(dev))
            make = lambda w, record=False: A.OfficialAGFGuidance(name, w, critic, net, horizon=int(g["horizon"]), qgf_max_norm=g["qgf_max_norm"], record=record)  # noqa: E731,B023
            w = float(g["weights"][suite])
            case = cases[(suite, "qgf" if name == "qgf" else "agf_m4")]
            comp = make(w, record=True)  # component: the official step inputs (official batch images) through our guidance object
            comp.begin_chunk(official_batch)
            dv, dq, dg, sign = [], [], [], []
            for st in case["steps"]:
                term = comp(st["x_t"].to(dev), st["v_t"].to(dev), st["t"])
                mine = comp.steps[-1]
                g_off = ((st["v_t"] - st["v_out"]) / w)[:, :10, :7].float()
                dv.append(float(((st["v_t"].to(dev) + term).cpu() - st["v_out"]).abs().max()))
                dg.append(float((mine["g"].float() - g_off).abs().max()))
                if name == "qgf":
                    dq.append(abs(mine["q"] - st["info"]["q"]))
                    sign.append(cosine(-term[:, :10, :7].cpu(), mine["grad"]))  # v' = v - w * dQ/dx: the term opposes the gradient
            zero = make(0.0)
            zero.begin_chunk(batch)
            proc.extra_guidance = zero
            w0 = sample(batch, noise)
            live = make(w, record=True)
            live.begin_chunk(batch)
            proc.extra_guidance = live
            guided = sample(batch, noise)
            log = live.end_chunk()
            times = [s["t"] for s in live.steps]
            scorer.begin_chunk(batch)
            row.update({f"{name}_weight": w, f"{name}_component_max_abs_dv": max(dv), f"{name}_component_max_abs_dg": max(dg),
                        f"{name}_component_max_abs_dq": max(dq) if dq else None, f"{name}_term_vs_gradient_min_cosine": min(sign) if sign else None,
                        f"{name}_w0_vs_plain_max_abs_diff": float((w0 - plain[suite]["ours"]).abs().max()),
                        f"{name}_flow_times": times,  # the official AGF record holds float32 times: compare with a tolerance
                        f"{name}_flow_times_max_abs_diff": max(abs(a - float(st["t"])) for a, st in zip(times, case["steps"], strict=True)),
                        f"{name}_guided_steps": log["guided_steps"], f"{name}_guidance_velocity_ratio": log["guidance_velocity_ratio"],
                        f"{name}_clip_active_steps": log["clip_active_steps"],
                        f"{name}_q_guided_minus_plain": float(scorer.q_value(guided.to(dev))) - q_plain,
                        f"{name}_guided_vs_plain_max_abs_diff": float((guided - plain[suite]["ours"]).abs().max()),
                        f"{name}_guided_vs_official_chunk_max_abs_diff": float((guided[:, :, :7] - case["raw_action"].float()).abs().max())})  # fmt: skip
        row["q_plain"] = q_plain
        rows.append(row)
        print("sampling", json.dumps({k: v for k, v in row.items() if not k.endswith("flow_times")}), flush=True)
    proc.extra_guidance = None
    out["sampling"] = {"rows": rows}
    names = ("qgf", "agf")
    out["sampling"]["checks"] = {
        "weight_zero_equals_vanilla_bitwise": all(r["hook_vs_plain_max_abs_diff"] == 0.0 and r[f"{n}_w0_vs_plain_max_abs_diff"] == 0.0 for r in rows for n in names),
        "deterministic_repeat": all(r["repeat_max_abs_diff"] == 0.0 for r in rows),
        "component_matches_official": all(r[f"{n}_component_max_abs_dv"] < 1e-5 and r[f"{n}_component_max_abs_dg"] < 1e-5 for r in rows for n in names)
                                      and all(r["qgf_component_max_abs_dq"] < 1e-6 for r in rows),
        "flow_times_match_official": all(r[f"{n}_flow_times_max_abs_diff"] < 1e-6 and r[f"{n}_guided_steps"] == 10 for r in rows for n in names),
        "qgf_term_opposes_gradient": all(r["qgf_term_vs_gradient_min_cosine"] > 0.999999 for r in rows),
        "guidance_changes_the_chunk": all(r[f"{n}_guided_vs_plain_max_abs_diff"] > 0 for r in rows for n in names),
    }  # fmt: skip
    out["sampling"]["q_gain_positive"] = {n: [r["suite"] for r in rows if r[f"{n}_q_guided_minus_plain"] > 0] for n in names}  # reported, not gated
    out["passed"] = bool(out["tasks"]["passed"] and out["checkpoints"]["passed"] and out["actions"]["passed"] and out["observation"]["passed"]
                         and all(out["sampling"]["checks"].values()))  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=float))
    print("checks:", {"tasks": out["tasks"]["passed"], "checkpoints": out["checkpoints"]["passed"], "actions": out["actions"]["passed"],
                      "observation": out["observation"]["passed"], **out["sampling"]["checks"]})
    print("PASSED" if out["passed"] else "FAILED", "->", args.out)


if __name__ == "__main__":
    main()
