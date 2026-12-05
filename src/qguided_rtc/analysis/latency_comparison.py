"""Chunk-latency benchmark of this machine next to the V100's record of the same benchmark (docs/handoff.md §9, §14.2).

Input: latency-benchmark run directories (``qguided_rtc.evaluation.latency_benchmark``: summary.json, metadata.json),
each given with a readable label, and the V100's tables of the same benchmark in reports/tables:
  lerobot/smolvla_libero (450 M)          EXP003_latency.csv            EXP003 Experiment E (s = 25, d = 10)
  HuggingFaceVLA/smolvla_libero (605 M)   EXP010_latency_benchmark.csv  the Phase B run (s = 10, d = 18)
A run is matched to the V100 table of its policy checkpoint (metadata.json); every variant measured on this machine is
listed, with the V100's numbers where the V100 measured that variant. d = ceil(latency x control_hz), from the mean and
from the p95, as in the V100 tables. Aggregate numbers of two machines side by side, not a paired comparison
(docs/handoff.md §14.3).

Outputs (regenerated from the run files; nothing is typed in by hand):
  <reports-dir>/tables/latency_benchmark_machines.{csv,md}

Usage:  python -m qguided_rtc.analysis.latency_comparison --reports-dir reports/a6000 \
          --run "<label>=<run dir>" [--run "<label>=<run dir>" ...]
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from qguided_rtc.execution.chunk_scheduler import delay_steps

REPO_ROOT = Path(__file__).resolve().parents[3]
V100_TABLES = REPO_ROOT / "reports" / "tables"
POLICY_LABELS = {"lerobot/smolvla_libero": "lerobot/smolvla_libero (450 M)",
                 "HuggingFaceVLA/smolvla_libero": "HuggingFaceVLA/smolvla_libero (605 M)"}  # fmt: skip


def v100_reference(repo_id: str) -> tuple[pd.DataFrame, str]:
    """The V100's benchmark of this policy: variant, mean / median / p95 ms, d from mean and p95; and its source."""
    if repo_id == "lerobot/smolvla_libero":
        df = pd.read_csv(V100_TABLES / "EXP003_latency.csv")
        cols = {"latency_mean_ms": "mean", "latency_median_ms": "median", "latency_p95_ms": "p95",
                "implied_delay_steps_mean": "d_mean", "implied_delay_steps_p95": "d_p95"}  # fmt: skip
        return df.rename(columns=cols)[["variant", *cols.values()]], "reports/tables/EXP003_latency.csv"
    if repo_id == "HuggingFaceVLA/smolvla_libero":
        df = pd.read_csv(V100_TABLES / "EXP010_latency_benchmark.csv")
        df = df[df["run"].str.contains("_phase_b_")]
        run = df["run"].iloc[0]
        cols = {"chunk_mean_ms": "mean", "chunk_median_ms": "median", "chunk_p95_ms": "p95",
                "delay_steps_at_20hz": "d_mean", "delay_steps_p95": "d_p95"}  # fmt: skip
        return df.rename(columns=cols)[["variant", *cols.values()]], f"reports/tables/EXP010_latency_benchmark.csv ({run})"
    raise ValueError(f"no V100 latency benchmark recorded for {repo_id}")


def cpu_placement(system: dict) -> str:
    cpus = system.get("cpu_affinity")
    if cpus is None:
        return "not recorded (run before the field existed)"
    if len(cpus) == system.get("cpu_count"):
        return f"all {len(cpus)} CPUs"
    return "CPUs " + ",".join(str(c) for c in cpus)


def load_run(label: str, run_dir: Path) -> tuple[dict, pd.DataFrame]:
    meta = json.loads((run_dir / "metadata.json").read_text())
    summary = json.loads((run_dir / "summary.json").read_text())
    if meta.get("status") != "completed":
        raise ValueError(f"{run_dir}: status {meta.get('status')}, expected completed")
    settings = summary["settings"]
    info = {
        "label": label, "run": run_dir.name, "experiment_id": meta["experiment_id"],
        "policy": meta["checkpoint"]["repo_id"], "revision": meta["checkpoint"]["revision"],
        "gpu": settings["gpu"], "cpu_placement": cpu_placement(meta["system"]),
        "commit": meta["main_repo"]["commit"][:7], "dirty": meta["main_repo"]["dirty"], "start": meta["start_time"],
        "s": settings["execution_horizon_s"], "d": settings["inference_delay_d"], "control_hz": settings["control_hz"],
        "inputs": len(settings["inputs"]), "timed_per_input": settings["n_timed_per_input"], "dtype": settings["dtype"],
    }  # fmt: skip
    rows = []
    for variant, r in summary["variants"].items():
        lat = r["chunk_latency_ms"]
        rows.append({"variant": variant, "n": lat["n"], "mean": lat["mean"], "median": lat["median"], "p95": lat["p95"],
                     "min": lat["min"], "max": lat["max"], "d_mean": delay_steps(lat["mean"], info["control_hz"]),
                     "d_p95": delay_steps(lat["p95"], info["control_hz"])})  # fmt: skip
    return info, pd.DataFrame(rows)


def build_table(runs: list[tuple[str, Path]]) -> tuple[pd.DataFrame, list[dict], dict[str, str]]:
    infos, parts, sources = [], [], {}
    for label, run_dir in runs:
        info, df = load_run(label, run_dir)
        ref, sources[info["policy"]] = v100_reference(info["policy"])
        merged = df.merge(ref.add_prefix("v100_").rename(columns={"v100_variant": "variant"}), on="variant", how="left")
        merged.insert(0, "run_label", label)
        merged.insert(0, "policy", info["policy"])
        merged["ratio_to_v100_mean"] = merged["mean"] / merged["v100_mean"]
        parts.append(merged)
        infos.append(info)
    return pd.concat(parts, ignore_index=True), infos, sources


def fmt_ms(row: pd.Series, prefix: str = "") -> str:
    if pd.isna(row[f"{prefix}mean"]):
        return "not measured"
    return f"{row[f'{prefix}mean']:.0f} / {row[f'{prefix}median']:.0f} / {row[f'{prefix}p95']:.0f}"


def fmt_d(row: pd.Series, prefix: str = "") -> str:
    return "–" if pd.isna(row[f"{prefix}d_mean"]) else f"{int(row[f'{prefix}d_mean'])} / {int(row[f'{prefix}d_p95'])}"


def write_markdown(path: Path, table: pd.DataFrame, infos: list[dict], sources: dict[str, str]) -> None:
    lines = ["# Chunk-latency benchmark: this machine next to the V100", "",
             "Generated by `python -m qguided_rtc.analysis.latency_comparison` from the run directories below and the V100's",
             "tables in `reports/tables`. Batch 1, bf16, CUDA-synchronised `predict_action_chunk`, the first observation of",
             "task 0 of each suite, the same noise and previous chunk for every variant, variant order rotated per input.",
             "d = ceil(latency × 20 Hz) from the mean / from the p95. Two machines side by side, not a paired comparison.", "",
             "## Runs", "",
             "| Label | Policy | Run | GPU | CPU placement | Commit (tree) | s / d | Inputs × timed calls |",
             "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for i in infos:
        lines.append(f"| {i['label']} | `{i['policy']}` | `{i['experiment_id']}/.../{i['run']}` | {i['gpu']} | {i['cpu_placement']} | "
                     f"`{i['commit']}` ({'dirty' if i['dirty'] else 'clean'}) | {i['s']} / {i['d']} | {i['inputs']} × {i['timed_per_input']} |")  # fmt: skip
    for policy, part in table.groupby("policy", sort=False):
        lines += ["", f"## {POLICY_LABELS.get(policy, policy)}", "", f"V100 reference: `{sources[policy]}` (one idle V100).", ""]
        labels = list(dict.fromkeys(part["run_label"]))
        head = "| Variant | V100 mean / median / p95 ms | V100 d | " + " | ".join(f"{l} mean / median / p95 ms | {l} d | {l} ÷ V100" for l in labels) + " |"
        lines += [head, "|---|---:|---:|" + "---:|---:|---:|" * len(labels)]
        for variant in dict.fromkeys(part["variant"]):
            rows = part[part["variant"] == variant].set_index("run_label")
            first = rows.iloc[0]
            cells = [variant, fmt_ms(first, "v100_"), fmt_d(first, "v100_")]
            for l in labels:
                if l in rows.index:
                    r = rows.loc[l]
                    ratio = "–" if pd.isna(r["ratio_to_v100_mean"]) else f"{r['ratio_to_v100_mean']:.2f}"
                    cells += [fmt_ms(r), fmt_d(r), ratio]
                else:
                    cells += ["not measured", "–", "–"]
            lines.append("| " + " | ".join(cells) + " |")
    path.write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--run", action="append", required=True, metavar="LABEL=RUN_DIR", help="a latency-benchmark run of this machine")
    cli.add_argument("--reports-dir", type=Path, required=True, help="e.g. reports/a6000 (never reports/, the V100's record)")
    args = cli.parse_args(argv)
    runs = []
    for item in args.run:
        label, sep, path = item.partition("=")
        if not sep:
            raise ValueError(f"--run must look like LABEL=RUN_DIR, got '{item}'")
        runs.append((label, Path(path)))
    if args.reports_dir.resolve() == (REPO_ROOT / "reports").resolve():
        raise ValueError("reports/ is the V100's record; write this machine's tables to their own directory")
    table, infos, sources = build_table(runs)
    out = args.reports_dir / "tables"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "latency_benchmark_machines.csv", index=False)
    write_markdown(out / "latency_benchmark_machines.md", table, infos, sources)
    print(f"wrote {out / 'latency_benchmark_machines.md'} and .csv")


if __name__ == "__main__":
    main()
