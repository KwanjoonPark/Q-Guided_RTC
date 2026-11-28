"""Stop-and-go comparison videos of synchronous rollouts: the recorded inference wait made visible.

LeRobot's rollout videos (and our annotated demos) hold one frame per env step at 20 fps: frame k is the observation the
policy acts on at step k (rendered after reset and after every step; `lerobot_eval.py` keeps frames[: done + 1]). The
synchronous simulator pauses during chunk inference, so the inference latency never appears in the video timeline.

This module re-times the existing raw videos on a 20 Hz robot clock without any new rollout:
  * at every chunk request (env step r = 0, s, 2s, …, from `latency.csv`), frame r is shown unchanged for the latency
    recorded for that chunk (`chunk_ms`, CUDA-synchronised); only the status badge says INFERENCING,
  * the next min(s, remaining) env steps play one frame per 50 ms (status EXECUTING),
  * a finished condition keeps its last frame with the SUCCESS banner until the slowest one ends (+ 2 s).
It is a visualisation of the recorded synchronous rollout with its recorded inference waits inserted — NOT a rollout in
which the robot physically held still (no hold action was executed). Frozen frames come from the frame at the request
step; the simulator state during the wait is not simulated.

Episode selection (default): for each suite, the lowest task id whose episode 0 succeeded under every arm, has the same
initial proprioceptive state in every arm, a complete latency record whose request steps are exactly 0, s, 2s, …, and
no warm-up chunk (the first chunk of every evaluation job includes CUDA start-up and is not a steady-state latency).

Usage:  python -m qguided_rtc.evaluation.stop_and_go_video --config configs/experiment/exp002_baseline_horizon_sweep.yaml \
            [--episodes libero_spatial/1/0 ...] [--out-dir <dir>]
Output: <out dir>/<suite>_task<t>_ep<k>_<arms>.mp4, .json (timeline), index.csv, README.md
        default <out dir> = $QRTC_OUTPUT_ROOT/<EXP>/stop_and_go/   (never overwrites; existing videos are only read)
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

import av

from qguided_rtc.evaluation.demo_video import (BG, DIM, FG, SUCCESS_COLOR, SUITE_NAMES, TASK_COLOR, VLA_COLOR, _fit, _font,
                                               _read_frames, _run_context, demo_paths)  # fmt: skip

FPS = 20  # LIBERO control frequency (robosuite control_timestep 0.05 s) = output video frame rate
PANEL = 480  # each raw 360x360 render is shown at 480x480
GAP = 12
INFER_COLOR, EXEC_COLOR = (245, 170, 40), (70, 150, 255)
NOTE = ("Stop-and-go visualisation of the recorded synchronous rollouts: each chunk's recorded inference latency is inserted "
        "as frozen frames on a 20 Hz clock. Not a physical hold-action rollout.")  # fmt: skip


# ---------------------------------------------------------------------------------------------- data
def load_arm(cfg: dict, arm: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    from qguided_rtc.evaluation.sweep import completed_task_records, method_runs

    eps, lat = [], []
    used = {(s, t): run_dir for (s, t), recs in completed_task_records(cfg, arm).items() for run_dir, _ in recs[:1]}
    for run_dir in method_runs(cfg, arm):
        if not (run_dir / "episodes.csv").exists():
            continue
        e = pd.read_csv(run_dir / "episodes.csv")
        e = e[[used.get((s, t)) == run_dir for s, t in zip(e["suite"], e["task_id"], strict=True)]]  # the record the analysis uses
        eps.append(e.assign(run_dir=str(run_dir)))
        lat.append(pd.read_csv(run_dir / "latency.csv").assign(run_dir=str(run_dir)))
    return pd.concat(eps, ignore_index=True), pd.concat(lat, ignore_index=True)


def episode_record(arm_data, arm: str, horizon: int, suite: str, task: int, k: int) -> dict | None:
    eps, lat = arm_data
    e = eps[(eps["suite"] == suite) & (eps["task_id"] == task) & (eps["episode_index"] == k)]
    if len(e) != 1:
        return None
    e = e.iloc[0]
    chunks = lat[(lat["run_dir"] == e["run_dir"]) & (lat["suite"] == suite) & (lat["task_id"] == task)
                 & (lat["rollout_index"] == k) & lat["chunk_generated"].astype(bool)].sort_values("step")  # fmt: skip
    source, _ = demo_paths(Path(e["run_dir"]), e.to_dict())
    return {"arm": arm, "horizon": horizon, "row": e, "run_dir": Path(e["run_dir"]), "raw_video": source,
            "request_steps": chunks["step"].astype(int).tolist(), "latency_ms": chunks["chunk_ms"].astype(float).tolist(),
            "warmup": bool(chunks["is_warmup"].astype(bool).any()), "success": bool(e["success"]), "n_steps": int(e["n_steps"]),
            "max_steps": int(e["max_steps"]), "n_calls": int(e["n_policy_calls"]),
            "init_state": str(e["init_obs_fingerprint"]).split("/")[0]}  # fmt: skip


def eligible(recs: list[dict | None]) -> bool:
    if any(r is None for r in recs):
        return False
    return (all(r["success"] and not r["warmup"] and r["raw_video"] is not None and r["raw_video"].exists()
                and r["request_steps"] == list(range(0, r["n_steps"], r["horizon"])) and len(r["latency_ms"]) == r["n_calls"]
                for r in recs) and len({r["init_state"] for r in recs}) == 1)  # fmt: skip


# ---------------------------------------------------------------------------------------------- timeline
def timeline(rec: dict) -> list[dict]:
    """One entry per 50 ms output frame: raw frame index, status, counters; exact-time rounding (no drift)."""
    frames, t_exact, calls, infer_s = [], 0.0, 0, 0.0
    n, s = rec["n_steps"], rec["horizon"]
    for r, lat_ms in zip(rec["request_steps"], rec["latency_ms"], strict=True):
        calls += 1
        n_frames = round((t_exact + lat_ms / 1e3) * FPS) - round(t_exact * FPS)
        for i in range(n_frames):
            frames.append({"raw": r, "status": "INFERENCING", "step": r, "calls": calls, "infer_s": infer_s + (i + 1) / n_frames * lat_ms / 1e3})
        t_exact += lat_ms / 1e3
        infer_s += lat_ms / 1e3
        for k in range(r, min(r + s, n)):
            n_frames = round((t_exact + 1 / FPS) * FPS) - round(t_exact * FPS)
            frames += [{"raw": k, "status": "EXECUTING", "step": k + 1, "calls": calls, "infer_s": infer_s}] * n_frames
            t_exact += 1 / FPS
    for i, fr in enumerate(frames):
        fr["t"] = (i + 1) / FPS
    return frames


# ---------------------------------------------------------------------------------------------- drawing
def header(width: int, instruction: str, vla: list[str], task: list[str]) -> Image.Image:
    img = Image.new("RGB", (width, 80 + 21 * max(len(vla), len(task)) + 10), BG)
    d = ImageDraw.Draw(img)
    line = f'"{instruction}"'
    font = _fit(d, line, width - 40, 26, bold=True)
    d.text(((width - d.textlength(line, font=font)) / 2, 12), line, fill=FG, font=font)  # very top: instruction
    d.line([(14, 50), (width - 14, 50)], fill=(60, 60, 70), width=1)
    lab = _font(15, bold=True)
    d.text((16, 58), "VLA", fill=VLA_COLOR, font=lab)
    d.text((width - 16 - d.textlength("TASK", font=lab), 58), "TASK", fill=TASK_COLOR, font=lab)
    half = width // 2 - 30
    for i, txt in enumerate(vla):  # top-left: VLA information
        d.text((16, 80 + 21 * i), txt, fill=FG if i == 0 else DIM, font=_fit(d, txt, half, 16))
    for i, txt in enumerate(task):  # top-right: task information
        f = _fit(d, txt, half, 16)
        d.text((width - 16 - d.textlength(txt, font=f), 80 + 21 * i), txt, fill=FG if i == 0 else DIM, font=f)
    return img


def panel(raw: np.ndarray, arm_label: str, fr: dict | None, rec: dict, done_at: float | None, now: float) -> Image.Image:
    """Label strip + video; fr is None once this condition has finished (SUCCESS held)."""
    strip_h = 104
    img = Image.new("RGB", (PANEL, strip_h + PANEL), BG)
    d = ImageDraw.Draw(img)
    d.text((10, 6), arm_label, fill=FG, font=_font(20, bold=True))
    if fr is None:
        status, color = "SUCCESS", SUCCESS_COLOR
    else:
        status, color = fr["status"], INFER_COLOR if fr["status"] == "INFERENCING" else EXEC_COLOR
    bf = _font(18, bold=True)
    bw = d.textlength(status, font=bf) + 20
    d.rounded_rectangle([PANEL - 10 - bw, 6, PANEL - 10, 34], radius=6, fill=color)
    d.text((PANEL - bw, 9), status, fill=(15, 15, 18), font=bf)
    step = rec["n_steps"] if fr is None else fr["step"]
    calls = rec["n_calls"] if fr is None else fr["calls"]
    infer = sum(rec["latency_ms"]) / 1e3 if fr is None else fr["infer_s"]
    elapsed = done_at if fr is None else now
    f = _font(15)
    lines = [f"execution horizon s = {rec['horizon']}   ·   env step {step} / {rec['max_steps']}",
             f"policy calls {calls}   ·   inference waited {infer:5.2f} s",
             f"completed at {done_at:.2f} s" if fr is None else f"elapsed {elapsed:6.2f} s"]  # fmt: skip
    for i, txt in enumerate(lines):
        d.text((10, 42 + 20 * i), txt, fill=FG if i == 2 else DIM, font=_font(15, bold=i == 2) if i == 2 else f)
    video = Image.fromarray(raw).resize((PANEL, PANEL), Image.Resampling.BICUBIC)
    if fr is None:
        video = success_banner(video, f"goal reached at step {rec['n_steps']}")
    img.paste(video, (0, strip_h))
    return img


def success_banner(frame: Image.Image, detail: str) -> Image.Image:
    """The demo-video SUCCESS banner, scaled to a 480 px panel."""
    out = frame.convert("RGBA")
    layer = Image.new("RGBA", out.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    w, h = out.size
    top, bottom = int(h * 0.38), int(h * 0.62)
    d.rectangle([0, top, w, bottom], fill=(*SUCCESS_COLOR, 185))
    d.rectangle([0, 0, w - 1, h - 1], outline=(*SUCCESS_COLOR, 255), width=6)
    tf, df = _font(44, bold=True), _font(17)
    d.text(((w - d.textlength("SUCCESS", font=tf)) / 2, top + 14), "SUCCESS", fill=(255, 255, 255, 255), font=tf)
    d.text(((w - d.textlength(detail, font=df)) / 2, bottom - 30), detail, fill=(255, 255, 255, 255), font=df)
    return Image.alpha_composite(out, layer).convert("RGB")


def footer(width: int) -> Image.Image:
    img = Image.new("RGB", (width, 30), BG)
    d = ImageDraw.Draw(img)
    f = _fit(d, NOTE, width - 30, 14)
    d.text(((width - d.textlength(NOTE, font=f)) / 2, 7), NOTE, fill=DIM, font=f)
    return img


class StreamWriter:
    """libx264 / yuv420p like LeRobot's write_video, but frame by frame (a 3-panel episode does not fit in RAM)."""

    def __init__(self, path: Path, width: int, height: int, fps: int):
        self.container = av.open(str(path), mode="w", options={"movflags": "faststart"})
        self.stream = self.container.add_stream("libx264", rate=fps)
        self.stream.width, self.stream.height, self.stream.pix_fmt = width, height, "yuv420p"

    def write(self, frame: np.ndarray) -> None:
        for packet in self.stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
            self.container.mux(packet)

    def close(self) -> None:
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


# ---------------------------------------------------------------------------------------------- main
def render(recs: list[dict], labels: list[str], out: Path, hold_s: float = 2.0, overwrite: bool = False) -> dict:
    ctx = _run_context(recs[0]["run_dir"])
    raws = [_read_frames(r["raw_video"]) for r in recs]
    for (frames, fps), r in zip(raws, recs, strict=True):
        if fps != FPS or len(frames) != r["n_steps"]:
            raise ValueError(f"{r['raw_video']}: {len(frames)} frames at {fps} fps, expected {r['n_steps']} at {FPS}")
    lines = [timeline(r) for r in recs]
    done = [len(tl) / FPS for tl in lines]
    total = max(len(tl) for tl in lines) + int(hold_s * FPS)
    e = recs[0]["row"]
    width = 3 * PANEL + 2 * GAP
    gpu = ctx["gpu_short"]
    head = header(width, e["task_description"],
                  [ctx["policy_line"], ctx["ckpt_line"], f"method: base (no RTC, no guidance) · chunk 50 · 10 flow steps",
                   f"synchronous: the simulator waits for each chunk; recorded latency ({gpu}, EXP002)"],
                  [f"{SUITE_NAMES.get(e['suite'], e['suite'])} · task {e['task_id']}",
                   f"episode {int(e['episode_index']) + 1} · seed {e['seed']} · init state {e['init_state_index']}",
                   f"{ctx['exp']['experiment_id']} · paired: same init state and seeds in every panel",
                   f"{FPS} Hz control clock; 1 frame = {1000 // FPS} ms"])  # fmt: skip
    foot = footer(width)
    height = head.height + PANEL + 104 + foot.height
    height += height % 2
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} (pass --overwrite to regenerate this derived video)")
    writer = StreamWriter(out, width, height, FPS)
    for i in range(total):
        canvas = Image.new("RGB", (width, height), BG)
        canvas.paste(head, (0, 0))
        for j, (r, tl, (frames, _)) in enumerate(zip(recs, lines, raws, strict=True)):
            fr = tl[i] if i < len(tl) else None
            raw = frames[fr["raw"]] if fr is not None else frames[-1]
            canvas.paste(panel(raw, labels[j], fr, r, done[j], (i + 1) / FPS), (j * (PANEL + GAP), head.height))
        canvas.paste(foot, (0, head.height + PANEL + 104))
        writer.write(np.asarray(canvas))
    writer.close()
    meta = {"note": NOTE, "fps": FPS, "video": str(out), "frames": total, "duration_s": total / FPS,
            "episode_id": e["episode_id"], "task_description": e["task_description"],
            "arms": [{"label": lab, "arm": r["arm"], "execution_horizon": r["horizon"], "run_dir": str(r["run_dir"]),
                      "raw_video": str(r["raw_video"]), "success": r["success"], "n_steps": r["n_steps"],
                      "policy_calls": r["n_calls"], "request_steps": r["request_steps"], "latency_ms": r["latency_ms"],
                      "inference_total_s": sum(r["latency_ms"]) / 1e3, "execution_s": r["n_steps"] / FPS,
                      "stop_and_go_completion_s": d, "original_video_s": r["n_steps"] / FPS,
                      "episode_wall_s_recorded": float(r["row"]["episode_wall_s"])}
                     for lab, r, d in zip(labels, recs, done, strict=True)]}  # fmt: skip
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=float))
    return meta


def main(argv: list[str] | None = None) -> None:
    from qguided_rtc.utils.config import load_experiment_config

    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--config", required=True, type=Path)
    cli.add_argument("--episodes", nargs="*", help="suite/task/episode (default: first eligible task per suite)")
    cli.add_argument("--out-dir", type=Path)
    cli.add_argument("--overwrite", action="store_true", help="regenerate existing stop-and-go videos (derived files only)")
    args = cli.parse_args(argv)
    cfg = load_experiment_config(args.config)
    arms = list(cfg["sweep"]["methods"])  # EXP002: base_s50, base_s25, base_s10
    horizons = {a: int(load_experiment_config(args.config, groups={"method": a})["method"]["execution_horizon"]) for a in arms}
    data = {a: load_arm(cfg, a) for a in arms}
    out_dir = args.out_dir or Path(cfg["output"]["root"]) / cfg["experiment_id"] / "stop_and_go"
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.episodes:
        wanted = [tuple(int(x) if i else x for i, x in enumerate(e.split("/"))) for e in args.episodes]
    else:
        wanted = []
        for suite in cfg["eval"]["suites"]:
            for task in range(10):
                if eligible([episode_record(data[a], a, horizons[a], suite, task, 0) for a in arms]):
                    wanted.append((suite, task, 0))
                    break
    index = []
    for suite, task, k in wanted:
        recs = [episode_record(data[a], a, horizons[a], suite, task, k) for a in arms]
        if not eligible(recs):
            raise SystemExit(f"{suite}/{task}/{k} is not eligible (success in all arms, same init state, complete latency, no warm-up)")
        labels = [f"Base-S{horizons[a]}" for a in arms]
        out = out_dir / f"{suite}_task{task}_ep{k}_{'-'.join(l.split('-')[1] for l in labels)}.mp4"
        meta = render(recs, labels, out, overwrite=args.overwrite)
        print(f"[stop-and-go] {suite}/{task}/{k}: " + " | ".join(f"{a['label']} done at {a['stop_and_go_completion_s']:.2f} s "
              f"(video {a['original_video_s']:.2f} s + inference {a['inference_total_s']:.2f} s)" for a in meta["arms"]) + f" -> {out}", flush=True)
        index += [{"video": out.name, "episode_id": meta["episode_id"], **{k2: a[k2] for k2 in ("label", "execution_horizon", "n_steps",
                   "policy_calls", "inference_total_s", "stop_and_go_completion_s", "original_video_s")}} for a in meta["arms"]]  # fmt: skip
    path = out_dir / "index.csv"
    new_videos = {r["video"] for r in index}
    old = [r for r in csv.DictReader(open(path)) if r["video"] not in new_videos] if path.exists() else []
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(index[0]))
        w.writeheader()
        w.writerows([*old, *index])
    (out_dir / "README.md").write_text(__doc__ + f"\n{NOTE}\n")


if __name__ == "__main__":
    main()
