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
