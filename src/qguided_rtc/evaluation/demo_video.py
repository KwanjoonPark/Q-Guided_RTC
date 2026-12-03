"""Annotated demo videos from a finished evaluation run.

Layout of every frame (project convention for demo videos):
  * very top, centred: the task's language instruction
  * top-left: VLA information (policy, checkpoint, method, chunking/sampling, measured chunk latency)
  * top-right: task information (suite, task, episode, seed, init state, live step counter, run)
  * end of the episode: the last frame is held with a SUCCESS / FAILURE banner

Input is what the run already stored: LeRobot's raw rollout videos, ``episodes.csv``, ``summary.json``,
``metadata.json`` and ``config_resolved.yaml``. The raw videos are never modified.

File layout (runs from 2026-11-27 on, ``episodes.csv`` has ``raw_video_path``):
  videos/<suite>_<task>/eval_episode_<k>.mp4       annotated demo video  <- the file people open first
  videos_raw/<suite>_<task>/eval_episode_<k>.mp4   LeRobot's raw render (moved there by libero_eval)
Older runs keep LeRobot's raw videos in ``videos/`` and get the demo in ``demo_videos/<suite>_<task>/demo_episode_<k>.mp4``.
Every demo is also hard-linked into the experiment-level collection (readable names; unique run ids in index.csv)
  $QRTC_OUTPUT_ROOT/<EXP>/demo_videos/<run label>/<method>/<suite>/task<t>_ep<k>_<SUCCESS|FAILURE>.mp4

Usage:  python -m qguided_rtc.evaluation.demo_video <run_dir> [<run_dir> ...] [--overwrite]
        python -m qguided_rtc.evaluation.demo_video --collect $QRTC_OUTPUT_ROOT/EXP002   # (re)build collection
"""

import argparse
import csv
import json
import os
import shutil
import textwrap
from pathlib import Path

import av
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
SUITE_NAMES = {
    "libero_spatial": "LIBERO-Spatial",
    "libero_object": "LIBERO-Object",
    "libero_goal": "LIBERO-Goal",
    "libero_10": "LIBERO-Long (libero_10)",
    "libero_90": "LIBERO-90",
}
WIDTH = 720  # LeRobot renders 360x360; upscaled 2x so the text stays readable
BG, FG, DIM = (18, 18, 22), (240, 240, 240), (150, 155, 165)
VLA_COLOR, TASK_COLOR = (120, 200, 255), (255, 200, 110)
SUCCESS_COLOR, FAILURE_COLOR = (40, 190, 90), (220, 60, 60)
STATUS_COLORS = {"INFERENCING": (245, 170, 40), "EXECUTING": (70, 150, 255), "SUCCESS": SUCCESS_COLOR, "FAILURE": FAILURE_COLOR,
                 "HOLD": (235, 110, 70), "IDLE": (120, 120, 130), "DEADLINE MISS": (220, 60, 60)}
LIVE_H = 34
LIVE_H_ASYNC = 60  # asynchronous runs: execution and inference badges + a second line (buffer, deadline)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_DIR / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")), size)


def _fit(draw: ImageDraw.ImageDraw, text: str, max_width: int, size: int, bold: bool = False):
    """Largest font <= size for which `text` fits into max_width."""
    while size > 9 and draw.textlength(text, font=_font(size, bold)) > max_width:
        size -= 1
    return _font(size, bold)


def _read_frames(path: Path) -> tuple[list[np.ndarray], int]:
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        fps = int(round(float(stream.average_rate))) if stream.average_rate else 20
        frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(stream)]
    return frames, fps


def _write_video(path: Path, frames: list[np.ndarray], fps: int) -> None:
    from lerobot.utils.io_utils import write_video  # same encoder settings as LeRobot's own videos

    path.parent.mkdir(parents=True, exist_ok=True)
    write_video(path, frames, fps)


class EpisodeCard:
    """Static header for one episode; only the step counter changes per frame."""

    def __init__(self, instruction: str, vla_lines: list[str], task_lines: list[str], live: bool = False, live_async: bool = False):
        probe = ImageDraw.Draw(Image.new("RGB", (WIDTH, 10)))
        wrapped = textwrap.wrap(f'"{instruction}"', width=56) or [""]
        self.title = [(line, _fit(probe, line, WIDTH - 24, 24, bold=True)) for line in wrapped]
        self.info_font = _font(16)
        self.label_font = _font(15, bold=True)
        self.title_h = 14 + 30 * len(wrapped)
        self.line_h = 21
        self.vla_lines, self.task_lines = vla_lines, task_lines
        self.info_h = self.title_h + 10 + 24 + self.line_h * max(len(vla_lines), len(task_lines) + 1) + 10
        self.live = live
        self.height = self.info_h + ((LIVE_H_ASYNC if live_async else LIVE_H) if live else 0)
        self.height += self.height % 2  # yuv420p needs even dimensions

    def render(self, step_text: str, live: dict | None = None) -> Image.Image:
        img = Image.new("RGB", (WIDTH, self.height), BG)
        draw = ImageDraw.Draw(img)
        y = 12
        for line, font in self.title:  # very top: instruction, centred
            draw.text(((WIDTH - draw.textlength(line, font=font)) / 2, y), line, fill=FG, font=font)
            y += 30
        y = self.title_h + 4
        draw.line([(12, y), (WIDTH - 12, y)], fill=(60, 60, 70), width=1)
        y += 8
        half = WIDTH // 2 - 18
        draw.text((14, y), "VLA", fill=VLA_COLOR, font=self.label_font)  # top-left: VLA info
        label = "TASK"
        draw.text((WIDTH - 14 - draw.textlength(label, font=self.label_font), y), label, fill=TASK_COLOR, font=self.label_font)
        y += 24
        for i, line in enumerate(self.vla_lines):
            draw.text((14, y + i * self.line_h), line, fill=FG if i == 0 else DIM, font=_fit(draw, line, half, 16))
        task_lines = [*self.task_lines, step_text]
        for i, line in enumerate(task_lines):  # top-right: task info, right-aligned; last line = step counter
            is_step = i == len(task_lines) - 1
            font = _fit(draw, line, half, 16, bold=is_step)
            x = WIDTH - 14 - draw.textlength(line, font=font)
            draw.text((x, y + i * self.line_h), line, fill=FG if i == 0 or is_step else DIM, font=font)
        if self.live and live is not None:  # live scheduler state: status badge(s) + current inference / hold numbers
            y0 = self.info_h - 4
            badge = _font(17, bold=True)
            x = 14
            for name in [live["status"], *live.get("badges", [])]:  # async: execution, inference, deadline miss
                bw = draw.textlength(name, font=badge) + 18
                draw.rounded_rectangle([x, y0, x + bw, y0 + 26], radius=6, fill=STATUS_COLORS[name])
                draw.text((x + 9, y0 + 3), name, fill=(15, 15, 18), font=badge)
                x += bw + 8
            draw.text((x + 4, y0 + 4), live["text"], fill=FG, font=_fit(draw, live["text"], WIDTH - 20 - x, 15))
            if live.get("text2"):
                draw.text((14, y0 + 31), live["text2"], fill=FG, font=_fit(draw, live["text2"], WIDTH - 28, 15))
        return img


def _outcome_overlay(frame: Image.Image, success: bool, detail: str) -> Image.Image:
    color = SUCCESS_COLOR if success else FAILURE_COLOR
    out = frame.convert("RGBA")
    layer = Image.new("RGBA", out.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    w, h = out.size
    band_top, band_bottom = int(h * 0.38), int(h * 0.62)
    draw.rectangle([0, band_top, w, band_bottom], fill=(*color, 185))
    draw.rectangle([0, 0, w - 1, h - 1], outline=(*color, 255), width=8)
    title = "SUCCESS" if success else "FAILURE"
    tf, df = _font(64, bold=True), _font(22)
    draw.text(((w - draw.textlength(title, font=tf)) / 2, band_top + 18), title, fill=(255, 255, 255, 255), font=tf)
    draw.text(((w - draw.textlength(detail, font=df)) / 2, band_bottom - 40), detail, fill=(255, 255, 255, 255), font=df)
    return Image.alpha_composite(out, layer).convert("RGB")


RTC_VARIANT = {"full": "RTC on (full VJP)", "identity": "RTC on (LeRobot, no Jacobian)"}


OFFICIAL_GUIDANCE = {"official_qgf": "QGF (official)", "official_agf": "AGF M={m} (official)"}
VALUE_WINDOW = {(False, "fixed"): "", (True, "fixed"): " · hard mask", (True, "delay_aligned"): " · delay-aligned hard mask",
                (False, "delay_aligned"): " · delay-aligned"}  # EXP010 Phase C (with RTC)


def guidance_text(method: dict, suite: str | None = None) -> str:
    """Guidance of a method; official QGF / AGF with the weight of `suite` (Table 10 weights are per suite)."""
    g = method["guidance"]
    if g["type"] in OFFICIAL_GUIDANCE:
        w = (g.get("weights") or {}).get(suite)
        variant = VALUE_WINDOW[(bool(g.get("hard_mask", False)), g.get("window", "fixed"))]
        return OFFICIAL_GUIDANCE[g["type"]].format(m=g.get("m")) + (f" · w {w:g}" if w is not None else "") + variant
    return f"guidance {g['type']}"


def _method_lines(method: dict, checked: dict, suite: str | None = None) -> dict[str, str]:
    """Method and horizon lines; with a chunk scheduler (EXP003+) s / d come from method.execution, not n_action_steps."""
    execution = method.get("execution")
    rtc = method["rtc"]
    rtc_text = (RTC_VARIANT.get(rtc.get("jacobian"), "RTC on") + f" · beta {float(rtc['max_guidance_weight']):g}") if rtc["enabled"] else "RTC off"
    if not execution:
        return {"method_line": f"method: {method['name']} · {rtc_text} · {guidance_text(method, suite)}",
                "chunk_line": f"chunk {checked.get('chunk_size', '?')} · execute {checked.get('n_action_steps', '?')} · "
                              f"{checked.get('num_steps', '?')} flow steps"}  # fmt: skip
    delay = ("delay measured" if execution["delay_source"] == "measured" else f"delay {execution['delay']}") \
        if execution["mode"] != "sync" else "no delay"  # fmt: skip
    return {"method_line": f"{method['name']} · {execution['mode']} · {rtc_text} · {guidance_text(method, suite)}",
            "chunk_line": f"chunk {checked.get('chunk_size', '?')} · execute {execution['horizon']} · {delay} · "
                          f"{checked.get('num_steps', '?')} flow steps"}  # fmt: skip


def _run_context(run_dir: Path) -> dict:
    resolved = yaml.safe_load((run_dir / "config_resolved.yaml").read_text())
    metadata = json.loads((run_dir / "metadata.json").read_text())
    summary = json.loads((run_dir / "summary.json").read_text())
    exp = resolved["experiment"]
    checked = resolved.get("checked_policy_fields", {})
    method = exp["method"]
    gpu = (metadata.get("gpu") or [{}])[0].get("name", "GPU")
    return {
        "exp": exp,
        "checked": checked,
        "metadata": metadata,
        "summary": summary,
        "policy_line": f"SmolVLA · {summary['model_load']['n_parameters'] / 1e6:.0f}M params",
        "ckpt_line": f"{exp['policy']['checkpoint']['repo_id']} @ {exp['policy']['checkpoint']['revision'][:7]}",
        **_method_lines(method, checked),
        "gpu_short": gpu.replace("Tesla ", "").split("-")[0],
    }


def make_demo_videos(run_dir: str | Path, overwrite: bool = False, hold_s: float = 2.0) -> list[Path]:
    """Write one annotated demo video per episode that has a raw LeRobot video. Returns written paths."""
    run_dir = Path(run_dir)
    ctx = _run_context(run_dir)
    per_task = {(t["suite"], t["task_id"]): t for t in ctx["summary"]["per_task"]}
    descriptions_file = run_dir / "task_descriptions.json"  # written by LeRobot's eval_main
    descriptions = json.loads(descriptions_file.read_text()) if descriptions_file.exists() else {}
    label = run_tag(run_dir)
    written = []
    with open(run_dir / "episodes.csv") as handle:
        episodes = list(csv.DictReader(handle))
    for ep in episodes:
        source, out = demo_paths(run_dir, ep)
        if source is None:
            continue
        suite, task_id, index = ep["suite"], int(ep["task_id"]), int(ep["episode_index"])
        if out.exists() and not overwrite:
            continue
        task = per_task[(suite, task_id)]
        latency = task["inference_latency_ms"]["mean"]
        vla_lines = [
            ctx["policy_line"],
            ctx["ckpt_line"],
            _method_lines(ctx["exp"]["method"], ctx["checked"], suite)["method_line"],  # with the suite's guidance weight
            ctx["chunk_line"],
            f"chunk inference {latency:.0f} ms ({ctx['gpu_short']})" if latency else "chunk inference n/a",
        ]
        task_lines = [
            f"{SUITE_NAMES.get(suite, suite)} · task {task_id}",
            f"episode {index + 1}/{task['n_episodes']} · seed {ep['seed']} · init state {ep['init_state_index']}",
            f"{ctx['exp']['experiment_id']} · {label}",
        ]
        instruction = ep["task_description"] or descriptions.get(f"{suite}_{task_id}") or ""
        live = live_states(run_dir, ep, fps=20.0)
        card = EpisodeCard(instruction, vla_lines, task_lines, live=live is not None,
                           live_async=bool(live and ("badges" in live[0] or "text2" in live[0])))  # second live line
        frames, fps = _read_frames(source)
        max_steps, n_steps = int(ep["max_steps"]), int(ep["n_steps"])
        budget = action_budget(ep)
        if budget is not None and live:  # action-budget runs: env steps, non-hold actions / budget, holds
            step_text = lambda k: f"env step {k} · action {live[k]['actions']} / {budget} · hold {live[k]['holds']}"  # noqa: E731
        else:
            step_text = lambda k: f"step {k} / {max_steps}"  # noqa: E731
        composed = []
        for k, frame in enumerate(frames):
            video = Image.fromarray(frame).resize((WIDTH, WIDTH), Image.Resampling.BICUBIC)
            canvas = Image.new("RGB", (WIDTH, card.height + WIDTH), BG)
            canvas.paste(card.render(step_text(k), live[k] if live and k < len(live) - 1 else None), (0, 0))
            canvas.paste(video, (0, card.height))
            composed.append(canvas)
        success = ep["success"] == "True"
        if budget is not None and live:
            a = live[-1]["actions"]
            detail = (f"goal reached at env step {n_steps} (action {a})" if success
                      else f"action budget used ({a}/{budget} actions, {n_steps} env steps)" if a >= budget
                      else f"safety cap reached ({n_steps} env steps)" if n_steps >= max_steps
                      else f"episode ended at env step {n_steps}")  # fmt: skip
        else:
            detail = (f"goal reached at step {n_steps}" if success
                      else f"time limit reached ({n_steps}/{max_steps} steps)" if n_steps >= max_steps
                      else f"episode ended at step {n_steps}")  # fmt: skip
        final_video = Image.fromarray(frames[-1]).resize((WIDTH, WIDTH), Image.Resampling.BICUBIC)
        final = Image.new("RGB", (WIDTH, card.height + WIDTH), BG)
        if live:
            live[-1]["status"] = "SUCCESS" if success else "FAILURE"
            live[-1].pop("badges", None)  # the episode is over: no execution / inference state any more
        final.paste(card.render(step_text(n_steps), live[-1] if live else None), (0, 0))
        final.paste(_outcome_overlay(final_video, success, detail), (0, card.height))
        composed += [final] * max(1, int(round(hold_s * fps)))
        _write_video(out, [np.asarray(img) for img in composed], fps)
        written.append(out)
    return written


def action_budget(ep: dict) -> int | None:
    """The episode's non-hold action budget (timeout_protocol action_steps), None for time-constrained runs."""
    value = ep.get("action_budget")
    try:
        return None if value in (None, "") or float(value) != float(value) else int(float(value))
    except (TypeError, ValueError):
        return None


def live_states(run_dir: Path, ep: dict, fps: float) -> list[dict] | None:
    """Per-frame scheduler state from the episode's trajectory (chunk-scheduler runs only; None otherwise).

    Frame k is the observation at env step k; its status is what the controller sends at step k: a hold while the
    requested chunk is still being computed (INFERENCING) or a chunk action (EXECUTING). The last entry describes the
    end of the episode (held under the SUCCESS / FAILURE banner).
    """
    path = ep.get("trajectory_path")
    if not path or not (run_dir / path).exists():
        return None
    with np.load(run_dir / path, allow_pickle=True) as z:
        if "executed_source_chunk" not in z.files:
            return None
        src, req = z["executed_source_chunk"], z["chunk_request_step"].astype(int)
        lat, dly = z["chunk_latency_ms"], z["chunk_d_actual"]
        mode, horizon = str(z["config"][0]), int(z["config"][1])
        if mode in ("naive_async", "rtc"):
            return _live_states_async(z, fps, mode, horizon)
        guide, region = guidance_per_chunk(z), guided_region(z)
    n = len(src)
    out = []
    for k in range(n + 1):
        j = int(np.searchsorted(req, min(k, n - 1), side="right")) - 1
        holds = int((src[: min(k, n)] < 0).sum())  # hold steps completed before this frame's step (<= elapsed t)
        status = "INFERENCING" if k < n and src[k] < 0 else "EXECUTING"
        extra = {}
        if guide is not None and mode == "sync":  # ideal sync: no delay, no hold (EXP009)
            text = f"t {min(k, n) / fps:5.2f} s · chunk {j + 1} · latency {lat[j]:.0f} ms · {guide[j]}"
        else:
            text = (f"t {min(k, n) / fps:5.2f} s · calls {j + 1} · latency {lat[j]:.0f} ms · delay {int(dly[j])} steps · "
                    f"hold {holds / fps:.2f} s")
            if guide is not None:  # delayed sync + value guidance: every chunk runs from index 0, so the guided actions are executed
                extra["text2"] = f"value guidance on chunk indices 0-{region - 1} (executed) · {guide[j]}"
        out.append({"status": status, "text": text, "actions": min(k, n) - holds, "holds": holds, **extra})
    return out


def guidance_per_chunk(z) -> list[str] | None:
    """Per-chunk text of the official QGF / AGF guidance log (None when the trajectory has none)."""
    if "chunk_guidance_velocity_ratio" not in z.files or not np.isfinite(z["chunk_guidance_velocity_ratio"]).any():
        return None
    ratio, q = z["chunk_guidance_velocity_ratio"], z["chunk_q_tweedie_last"]
    return [f"|g|/|v| {100 * r:.2f} %" + (f" · critic Q {v:.3f}" if np.isfinite(v) else "") if np.isfinite(r) else "no guidance"
            for r, v in zip(ratio, q, strict=True)]  # fmt: skip


def guided_region(z) -> int:
    """Number of leading chunk indices the value guidance acts on (the official critic horizon; 10 when not recorded)."""
    return int(z["chunk_value_disp_by_index"].shape[1]) if "chunk_value_disp_by_index" in z.files else 10


def _live_states_async(z, fps: float, mode: str, s: int) -> list[dict]:
    """Asynchronous runs: execution (EXECUTING / HOLD) and inference (INFERENCING / IDLE) shown independently, the
    current chunk, index and remaining buffer, the chunk's measured delay vs the estimate RTC guided with, and a
    DEADLINE MISS badge while a guided chunk that arrived later than estimated (d > d_est) is executing. With value
    guidance (EXP010): the guidance-to-velocity ratio of the latest chunk, and whether the executing chunk's value-guided
    indices are executed or were skipped (an asynchronous chunk starts at its index d)."""
    src, idx = z["executed_source_chunk"], z["executed_chunk_index"]
    req, rel = z["chunk_request_step"].astype(int), z["chunk_release_step"].astype(int)
    lat, dly, dest = z["chunk_latency_ms"], z["chunk_d_actual"].astype(int), z["chunk_d_est"]
    guided, H = z["chunk_guided"].astype(bool), int(z["chunks_norm"].shape[1])
    guide, region, first_index = guidance_per_chunk(z), guided_region(z), z["chunk_start_index"]
    window = z["chunk_value_window_start"] if "chunk_value_window_start" in z.files else np.zeros(len(req))  # delay-aligned: d_est
    applied = z["chunk_value_corr_norm_applied"] if "chunk_value_corr_norm_applied" in z.files else None  # 0: all of it masked
    n, out, last = len(src), [], -1
    for k in range(n + 1):
        kk = min(k, n - 1)
        j = int(np.searchsorted(req, kk, side="right")) - 1  # latest chunk requested so far
        holds = int((src[: min(k, n)] < 0).sum())
        executing = k < n and src[k] >= 0
        c = int(src[k]) if executing else last
        last = c if executing else last
        inferring = bool(((req <= kk) & (kk < rel)).any())
        miss = c >= 0 and bool(guided[c]) and dly[c] > dest[c]
        est = "–" if np.isnan(dest[j]) else f"{int(dest[j])}"
        text = f"t {min(k, n) / fps:5.2f} s · calls {j + 1} · latency {lat[j]:.0f} ms · d {int(dly[j])} (est {est})"
        if guide is not None:
            text += " · " + guide[j].split(" · critic")[0]
        if c >= 0:
            buf = H - int(idx[k]) - 1 if executing else 0
            text2 = (f"executing chunk #{c} index {int(idx[k]) if executing else '–'} · buffer left {buf} · "
                     f"switched in at d {int(dly[c])}" + (f" > s {s} (late)" if c > 0 and dly[c] > s else "") +
                     f" · hold {holds / fps:.2f} s" + ("" if executing or k >= n else " · buffer empty" if c >= 0 else ""))  # fmt: skip
            if guide is not None and guide[c] != "no guidance":
                start, lo = int(first_index[c]), int(window[c]) if np.isfinite(window[c]) else 0
                hi = lo + region - 1  # the value guidance acts on chunk indices lo .. hi
                if applied is not None and np.isfinite(applied[c]) and applied[c] == 0:
                    text2 += " · value guidance: none left (hard mask / no window)"
                elif start > hi:
                    text2 += f" · value-guided {lo}-{hi}: SKIPPED"
                else:
                    text2 += f" · value-guided {max(start, lo)}-{hi}: executed" + (f" ({start - lo} skipped)" if start > lo else "")
        else:
            text2 = f"waiting for the first chunk · hold {holds / fps:.2f} s"
        badges = ["INFERENCING" if inferring else "IDLE"] + (["DEADLINE MISS"] if miss and k < n else [])
        out.append({"status": "EXECUTING" if executing else "HOLD", "badges": badges, "text": text, "text2": text2,
                    "actions": min(k, n) - holds, "holds": holds})  # fmt: skip
    return out


def demo_paths(run_dir: Path, ep: dict) -> tuple[Path | None, Path]:
    """(raw source video, annotated output) for one episodes.csv row; source is None if nothing was rendered."""
    suite, task_id, index = ep["suite"], ep["task_id"], ep["episode_index"]
    if ep.get("raw_video_path"):  # current layout: demo at videos/, raw at videos_raw/
        return run_dir / ep["raw_video_path"], run_dir / ep["video_path"]
    if ep.get("video_path") and "raw_video_path" not in ep:  # older runs: raw at videos/, demo at demo_videos/
        return run_dir / ep["video_path"], run_dir / "demo_videos" / f"{suite}_{task_id}" / f"demo_episode_{index}.mp4"
    return None, Path()


def run_tag(run_dir: Path) -> str:
    """Readable run label from the run's config (e.g. 'sweep', 'pilot', 'smoke'); unique ids stay in index.csv."""
    path = run_dir / "config_resolved.yaml"
    tag = (yaml.safe_load(path.read_text()).get("experiment") or {}).get("run_tag") if path.exists() else None
    return tag or "run"


def _same_file(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def collect(exp_dir: Path) -> Path:
    """Link every demo video of an experiment into readable folders and write index.csv.

    <EXP>/demo_videos/<run label>/<method>/<suite>/task<t>_ep<k>_<SUCCESS|FAILURE>.mp4
    run label = the run's tag ('sweep', 'pilot', ...); a later run whose episodes would collide with an earlier run of
    the same tag gets '<tag>_2', '<tag>_3', ... (runs are processed oldest first, so labels are stable). Files are hard
    links into the run directories (no extra disk). Idempotent.
    """
    base = exp_dir / "demo_videos"
    rows = []
    for episodes_csv in sorted(exp_dir.glob("*/*/seed_*/run_*/episodes.csv"), key=lambda p: p.parent.name):
        run_dir = episodes_csv.parent
        method = run_dir.parents[1].name  # <root>/<EXP>/<benchmark>/<method>/seed_<s>/<run>
        with open(episodes_csv) as handle:
            items = [(ep, demo) for ep in csv.DictReader(handle) for demo in [demo_paths(run_dir, ep)[1]]
                     if demo != Path() and demo.exists()]  # fmt: skip
        if not items:
            continue
        tag, k = run_tag(run_dir), 1
        while True:  # smallest label in which none of this run's episodes collides with another run's file
            label = tag if k == 1 else f"{tag}_{k}"
            clash = any(not _same_file(other, demo)
                        for ep, demo in items
                        for other in (base / label / method / ep["suite"]).glob(f"task{ep['task_id']}_ep{ep['episode_index']}_*.mp4"))  # fmt: skip
            if not clash:
                break
            k += 1
        for ep, demo in items:
            result = "SUCCESS" if ep["success"] == "True" else "FAILURE"
            path = base / label / method / ep["suite"] / f"task{ep['task_id']}_ep{ep['episode_index']}_{result}.mp4"
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                try:
                    os.link(demo, path)
                except OSError:  # different filesystem: fall back to a copy
                    shutil.copy2(demo, path)
            rows.append({"run_label": label, "method": method, "suite": ep["suite"], "task_id": ep["task_id"],
                         "episode_index": ep["episode_index"], "result": result, "n_steps": ep["n_steps"],
                         "instruction": ep.get("task_description", ""), "video": str(path.relative_to(base)),
                         "run_id": run_dir.name})  # fmt: skip
    index = base / "index.csv"
    base.mkdir(parents=True, exist_ok=True)
    tmp = index.with_name(f".index.{os.getpid()}.tmp")  # concurrent jobs: write then rename atomically
    with open(tmp, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["video"])
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, index)
    return index


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("run_dirs", nargs="*", type=Path)
    cli.add_argument("--overwrite", action="store_true", help="regenerate existing demo videos (derived files only)")
    cli.add_argument("--hold-s", type=float, default=2.0, help="seconds the final SUCCESS/FAILURE frame is held")
    cli.add_argument("--collect", type=Path, nargs="*", default=[], metavar="EXP_DIR",
                     help="link all demo videos of an experiment into <EXP_DIR>/demo_videos/ + index.csv")  # fmt: skip
    args = cli.parse_args(argv)
    for run_dir in args.run_dirs:
        paths = make_demo_videos(run_dir, overwrite=args.overwrite, hold_s=args.hold_s)
        print(f"{run_dir}: wrote {len(paths)} demo videos")
    args.collect = list(args.collect) + sorted({Path(r).resolve().parents[3] for r in args.run_dirs})
    for exp_dir in args.collect:
        index = collect(exp_dir)
        n = sum(1 for _ in open(index)) - 1
        print(f"{exp_dir}: {n} demo videos collected -> {index.parent}")


if __name__ == "__main__":
    main()
