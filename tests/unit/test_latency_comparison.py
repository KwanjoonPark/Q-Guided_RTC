"""CPU-only checks of the cross-machine latency table on a synthetic latency-benchmark run."""

import json

import pytest

from qguided_rtc.analysis import latency_comparison as lc


def _run(tmp_path, repo_id: str, variants: dict[str, float], affinity=None):
    run = tmp_path / "run_20990101-000000_phase_b_abcdef"
    run.mkdir()
    system = {"cpu_count": 40, **({"cpu_affinity": affinity} if affinity is not None else {})}
    (run / "metadata.json").write_text(json.dumps({
        "experiment_id": "EXP010", "status": "completed", "start_time": "2099-01-01T00:00:00",
        "checkpoint": {"repo_id": repo_id, "revision": "r"}, "main_repo": {"commit": "0123456789", "dirty": False},
        "system": system}))  # fmt: skip
    stats = {v: {"n": 4, "mean": ms, "median": ms, "p95": ms + 30.0, "min": ms - 5, "max": ms + 40} for v, ms in variants.items()}
    (run / "summary.json").write_text(json.dumps({
        "settings": {"gpu": "GPU", "execution_horizon_s": 10, "inference_delay_d": 18, "control_hz": 20, "dtype": "bf16",
                     "inputs": ["libero_spatial/0"], "n_timed_per_input": 4},
        "variants": {v: {"chunk_latency_ms": s} for v, s in stats.items()}}))  # fmt: skip
    return run


def test_table_joins_the_v100_record_of_the_same_policy(tmp_path):
    run = _run(tmp_path, "HuggingFaceVLA/smolvla_libero", {"base_inference_mode": 550.0, "rtc_identity": 620.0}, affinity=[4])
    table, infos, sources = lc.build_table([("pinned", run)])
    base = table.set_index("variant").loc["base_inference_mode"]
    assert (base["d_mean"], base["d_p95"]) == (11, 12)  # ceil(0.55 * 20), ceil(0.58 * 20)
    assert base["v100_mean"] == pytest.approx(838.78, abs=0.01) and base["v100_d_mean"] == 17  # EXP010 Phase B run
    assert base["ratio_to_v100_mean"] == pytest.approx(550.0 / base["v100_mean"])
    assert infos[0]["cpu_placement"] == "CPUs 4" and "phase_b" in sources["HuggingFaceVLA/smolvla_libero"]


def test_unrecorded_affinity_and_unmeasured_variants(tmp_path):
    run = _run(tmp_path, "lerobot/smolvla_libero", {"base_inference_mode": 280.0, "hook_no_guidance": 300.0})
    table, infos, _ = lc.build_table([("unpinned", run)])
    assert infos[0]["cpu_placement"].startswith("not recorded")
    hook = table.set_index("variant").loc["hook_no_guidance"]  # not in the V100's EXP003 benchmark
    assert hook["v100_mean"] != hook["v100_mean"]  # NaN


def test_refuses_the_v100_reports_directory(tmp_path):
    run = _run(tmp_path, "lerobot/smolvla_libero", {"base_inference_mode": 280.0})
    with pytest.raises(ValueError, match="V100"):
        lc.main(["--run", f"x={run}", "--reports-dir", str(lc.REPO_ROOT / "reports")])
    lc.main(["--run", f"x={run}", "--reports-dir", str(tmp_path / "out")])
    md = (tmp_path / "out/tables/latency_benchmark_machines.md").read_text()
    assert "| base_inference_mode | 481 / 470 / 537 | 10 / 11 | 280 / 280 / 310 | 6 / 7 | 0.58 |" in md  # EXP003 E on the V100
