"""Stop-and-go re-timing of synchronous rollout videos: frame counts, statuses, no drift."""

from qguided_rtc.evaluation.stop_and_go_video import FPS, timeline


def test_timeline_inserts_recorded_latency_and_plays_every_step_once():
    rec = {"n_steps": 60, "horizon": 25, "request_steps": [0, 25, 50], "latency_ms": [512.0, 470.0, 433.0]}
    tl = timeline(rec)
    assert len(tl) == round(sum(rec["latency_ms"]) / 1e3 * FPS) + rec["n_steps"]  # exact total, no rounding drift
    executing = [f for f in tl if f["status"] == "EXECUTING"]
    assert [f["raw"] for f in executing] == list(range(60))  # every raw frame exactly once, in order
    inferring = [f for f in tl if f["status"] == "INFERENCING"]
    assert {f["raw"] for f in inferring} == {0, 25, 50}  # frozen on the frame of the request step
    first_exec = next(i for i, f in enumerate(tl) if f["status"] == "EXECUTING")
    assert first_exec == round(0.512 * FPS) and all(f["calls"] == 1 for f in tl[:first_exec])
    assert tl[-1]["step"] == 60 and tl[-1]["calls"] == 3 and abs(tl[-1]["infer_s"] - 1.415) < 1e-9
    assert abs(tl[-1]["t"] - len(tl) / FPS) < 1e-12
