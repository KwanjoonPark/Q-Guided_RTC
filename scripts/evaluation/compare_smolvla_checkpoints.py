"""EXP008 checkpoint compatibility: compare two SmolVLA LIBERO checkpoints file by file (CPU, Hugging Face cache only).

  A  HuggingFaceVLA/smolvla_libero   base policy of the official AGF code, critics and guidance networks
  B  lerobot/smolvla_libero          base policy of EXP000-EXP007
Compared: policy config (config.json), pre / post-processor pipelines, normalisation statistics (state / action mean and
std), and the weights (tensor names, shapes, dtypes, parameter counts, values of same-shape tensors).
Usage: python scripts/evaluation/compare_smolvla_checkpoints.py --out <json> [--a <repo>@<rev>] [--b <repo>@<rev>]
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import load_file

A_DEFAULT = "HuggingFaceVLA/smolvla_libero@6721902bc4d61e50a3bfdb11dfb4cb626f05d102"
B_DEFAULT = "lerobot/smolvla_libero@a24f1f380461b665158d52acd140152c79e8b36d"


def snapshot(spec: str) -> Path:
    repo, rev = spec.split("@")
    return Path(snapshot_download(repo, revision=rev, local_files_only=True))


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def tensor_meta(path: Path) -> dict:
    with safe_open(str(path), "pt") as f:
        return {k: (tuple(f.get_slice(k).get_shape()), f.get_slice(k).get_dtype()) for k in f.keys()}


def numel(shape: tuple) -> int:
    n = 1
    for s in shape:
        n *= s
    return n


def group(key: str) -> str:
    for name in ("vlm_with_expert.vlm.model.vision_model", "vlm_with_expert.vlm.model.connector", "vlm_with_expert.vlm.model.text_model",
                 "vlm_with_expert.vlm.lm_head", "vlm_with_expert.lm_expert"):  # fmt: skip
        if name in key:
            return name.replace("vlm_with_expert.", "")
    return "action / state projections"


def flat_diff(a: dict, b: dict, prefix: str = "") -> dict:
    out = {}
    for k in sorted(set(a) | set(b)):
        x, y = a.get(k, "<absent>"), b.get(k, "<absent>")
        if isinstance(x, dict) and isinstance(y, dict):
            out.update(flat_diff(x, y, f"{prefix}{k}."))
        elif x != y:
            out[f"{prefix}{k}"] = {"a": x, "b": y}
    return out


def normaliser(snap: Path, pipeline: str) -> dict:
    cfg = json.loads((snap / f"policy_{pipeline}.json").read_text())
    step = next(s for s in cfg["steps"] if "normalizer" in s["registry_name"])
    state = load_file(str(snap / step["state_file"]))
    return {"steps": [s["registry_name"] for s in cfg["steps"]], "norm_map": step["config"].get("norm_map"),
            "features": sorted(step["config"].get("features", {})), "state_file": step["state_file"], "state_file_md5": md5(snap / step["state_file"]),
            "stats": {k: [round(float(x), 6) for x in v.flatten().tolist()] for k, v in sorted(state.items()) if v.numel() <= 64}}  # fmt: skip


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--a", default=A_DEFAULT)
    cli.add_argument("--b", default=B_DEFAULT)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    sa, sb = snapshot(args.a), snapshot(args.b)
    ma, mb = tensor_meta(sa / "model.safetensors"), tensor_meta(sb / "model.safetensors")
    common = sorted(set(ma) & set(mb))
    same_shape = [k for k in common if ma[k][0] == mb[k][0]]
    groups: dict = {}
    for name, meta in (("a", ma), ("b", mb)):
        for k, (shape, _) in meta.items():
            g = groups.setdefault(group(k), {"a_tensors": 0, "a_params": 0, "b_tensors": 0, "b_params": 0, "same_shape": 0, "bit_equal": 0, "max_abs_diff": 0.0})
            g[f"{name}_tensors"] += 1
            g[f"{name}_params"] += numel(shape)
    equal, equal_params, max_diff = 0, 0, 0.0
    with safe_open(str(sa / "model.safetensors"), "pt") as fa, safe_open(str(sb / "model.safetensors"), "pt") as fb:
        for k in same_shape:
            x, y = fa.get_tensor(k).float(), fb.get_tensor(k).float()
            g = groups[group(k)]
            g["same_shape"] += 1
            if torch.equal(x, y):
                equal, equal_params = equal + 1, equal_params + x.numel()
                g["bit_equal"] += 1
            else:
                d = float((x - y).abs().max())
                max_diff, g["max_abs_diff"] = max(max_diff, d), max(g["max_abs_diff"], d)
    ca, cb = json.loads((sa / "config.json").read_text()), json.loads((sb / "config.json").read_text())
    norm = {p: {"a": normaliser(sa, p), "b": normaliser(sb, p)} for p in ("preprocessor", "postprocessor")}
    stats_a, stats_b = norm["preprocessor"]["a"]["stats"], norm["preprocessor"]["b"]["stats"]
    stat_diff = {k: max(abs(x - y) for x, y in zip(stats_a[k], stats_b[k], strict=True)) for k in sorted(set(stats_a) & set(stats_b))
                 if len(stats_a[k]) == len(stats_b[k])}  # fmt: skip
    out = {
        "a": {"spec": args.a, "model_md5": md5(sa / "model.safetensors"), "tensors": len(ma), "params": sum(numel(s) for s, _ in ma.values()),
              "dtypes": sorted({d for _, d in ma.values()})},
        "b": {"spec": args.b, "model_md5": md5(sb / "model.safetensors"), "tensors": len(mb), "params": sum(numel(s) for s, _ in mb.values()),
              "dtypes": sorted({d for _, d in mb.values()})},
        "weights": {"only_in_a": len(set(ma) - set(mb)), "only_in_b": len(set(mb) - set(ma)), "common": len(common), "common_same_shape": len(same_shape),
                    "common_different_shape": len(common) - len(same_shape), "same_shape_bit_equal": equal, "same_shape_bit_equal_params": equal_params,
                    "same_shape_max_abs_diff": max_diff, "by_group": groups,
                    "different_shape_examples": [{"tensor": k, "a": list(ma[k][0]), "b": list(mb[k][0])} for k in common if ma[k][0] != mb[k][0]][:8]},
        "config_differences": flat_diff(ca, cb),
        "normalisation": norm,
        "normalisation_stat_max_abs_diff": stat_diff,
        "identical": {"weights": len(ma) == len(mb) == equal, "config": ca == cb, "normalisation_stats": bool(stat_diff) and max(stat_diff.values()) == 0.0
                      and set(stats_a) == set(stats_b)},
    }  # fmt: skip
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.write_text(json.dumps(out, indent=2))
    w = out["weights"]
    print(f"A {args.a}: {out['a']['tensors']} tensors, {out['a']['params']:,} params | B {args.b}: {out['b']['tensors']} tensors, {out['b']['params']:,} params")
    print(f"common {w['common']} (same shape {w['common_same_shape']}, bit-equal {w['same_shape_bit_equal']}), only A {w['only_in_a']}, only B {w['only_in_b']}")
    for name, g in groups.items():
        print(f"  {name}: A {g['a_tensors']} / {g['a_params']:,}  B {g['b_tensors']} / {g['b_params']:,}  same shape {g['same_shape']}  bit-equal {g['bit_equal']}  max |d| {g['max_abs_diff']:.4g}")
    print("config differences:", list(out["config_differences"]))
    print("normalisation stat max |d|:", stat_diff)
    print("identical:", out["identical"], "->", args.out)


if __name__ == "__main__":
    main()
