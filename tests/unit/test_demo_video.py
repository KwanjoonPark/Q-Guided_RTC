"""CPU-only checks of the demo-video frame layout (no video files needed)."""

from PIL import Image

from qguided_rtc.evaluation.demo_video import WIDTH, EpisodeCard, _outcome_overlay


def test_card_and_outcome_overlay():
    card = EpisodeCard(
        "put both the alphabet soup and the tomato sauce in the basket",
        ["SmolVLA · 450M params", "lerobot/smolvla_libero @ a24f1f3", "method: base", "chunk 50", "chunk inference 472 ms"],
        ["LIBERO-Long (libero_10) · task 0", "episode 1/10 · seed 42 · init state 0", "EXP000 · run_x"],
    )
    header = card.render("step 0 / 520")
    assert header.size == (WIDTH, card.height) and card.height % 2 == 0
    frame = Image.new("RGB", (WIDTH, WIDTH), (90, 90, 90))
    for success in (True, False):
        out = _outcome_overlay(frame, success, "detail")
        assert out.size == frame.size and out.getpixel((0, 0)) != (90, 90, 90)  # coloured border drawn


def test_demo_paths_for_current_and_old_layouts(tmp_path):
    from qguided_rtc.evaluation.demo_video import demo_paths

    new = {"suite": "libero_goal", "task_id": "3", "episode_index": "0",
           "video_path": "videos/libero_goal_3/eval_episode_0.mp4", "raw_video_path": "videos_raw/libero_goal_3/eval_episode_0.mp4"}
    src, out = demo_paths(tmp_path, new)
    assert src == tmp_path / "videos_raw/libero_goal_3/eval_episode_0.mp4" and out == tmp_path / "videos/libero_goal_3/eval_episode_0.mp4"
    old = {"suite": "libero_goal", "task_id": "3", "episode_index": "0", "video_path": "videos/libero_goal_3/eval_episode_0.mp4"}
    src, out = demo_paths(tmp_path, old)
    assert src == tmp_path / "videos/libero_goal_3/eval_episode_0.mp4" and out == tmp_path / "demo_videos/libero_goal_3/demo_episode_0.mp4"
    assert demo_paths(tmp_path, {**new, "video_path": "", "raw_video_path": ""})[0] is None  # not rendered


def test_async_live_states_show_execution_and_inference_independently(tmp_path, monkeypatch):
    import torch

    from qguided_rtc.evaluation.demo_video import live_states
    from qguided_rtc.execution import chunk_scheduler as cs

    clock = {"now": 0.0}
    monkeypatch.setattr(cs.time, "perf_counter", lambda: clock["now"])

    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

        def predict_action_chunk(self, batch, **kwargs):
            clock["now"] += 0.6  # d = 12 > s = 10
            return torch.zeros(1, 50, 7)

    cfg = cs.ExecutionConfig(mode="rtc", horizon=10, delay=0, delay_source="measured", initial_delay=10, first_chunk_delay=True)
    sched = cs.ChunkScheduler(cfg, chunk_size=50)
    sched.set_action_stats(torch.zeros(7), torch.ones(7))
    sched.start_episode()
    for t in range(60):
        sched.select_action(Policy(), {"t": t})
    sched.end_episode(60, None, tmp_path / "traj.npz")
    live = live_states(tmp_path, {"trajectory_path": "traj.npz"}, fps=20.0)
    assert [x["status"] for x in live[:12]] == ["HOLD"] * 12  # the first chunk is computed: hold, inferring
    assert all(x["badges"][0] == "INFERENCING" for x in live[:12])
    assert live[12]["status"] == "EXECUTING" and live[12]["badges"][0] == "IDLE"  # first chunk from index 0
    assert live[22]["status"] == "EXECUTING" and live[22]["badges"][0] == "INFERENCING"  # executes while inferring
    assert "index 10" in live[22]["text2"] and "buffer left 39" in live[22]["text2"]
    assert any("DEADLINE MISS" in x["badges"] for x in live[:60])  # d = 12 > initial estimate 10
    assert len(live) == 61 and live[-1]["actions"] + live[-1]["holds"] == 60
