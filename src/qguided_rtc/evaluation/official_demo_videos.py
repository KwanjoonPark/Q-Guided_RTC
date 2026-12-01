"""Annotated demo videos for runs of the official AGF evaluate.py (EXP008), in the project's demo-video format.

Input: a run directory written by scripts/evaluation/run_agf_official.sh: results.json and metadata.json (ours), and the
official raw agentview videos videos/task<TT>_seed<S>_<success|fail>.mp4 (initial observation + one frame per env
step, 20 fps, rendered upside down like every LIBERO camera; shown rotated by 180 degrees here, as LeRobot renders).
The raw videos are not modified. Output per episode: <run>/demo_videos/task<T>_ep<K>_<SUCCESS|FAILURE>.mp4, hard-linked
into $QRTC_OUTPUT_ROOT/EXP008/demo_videos/<run label>/<method>/<suite>/ with an index.csv.

The official LiberoEnv advances its init-state index on every reset, including the one it performs after a success, so
episode k starts from init state (k + successes before k) mod 50; the card shows that index.

Usage: python -m qguided_rtc.evaluation.official_demo_videos <run_dir> [<run_dir> ...] [--label official]
"""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from qguided_rtc.evaluation.demo_video import BG, SUITE_NAMES, WIDTH, EpisodeCard, _outcome_overlay, _read_frames, _write_video

METHOD_LINE = {"none": "base policy (no guidance)", "qgf": "QGF (official) · w {w}", "agf_m1": "AGF M=1 (official) · w {w}",
               "agf_m4": "AGF M=4 (official) · w {w}"}


def annotate_run(run_dir: Path, label: str, hold_s: float = 2.0) -> list[dict]:
    res = json.loads((run_dir / "results.json").read_text())
    meta = json.loads((run_dir / "metadata.json").read_text())
    mode, suite, task = meta["mode"], meta["suite"], int(meta["task_id"])
    rec = res["tasks"][str(task)]
    instruction = rec["task"]
    w = meta.get("guidance_weight")
    vla = ["SmolVLA · HuggingFaceVLA/smolvla_libero @ " + meta["pretrained"]["snapshot"][:7],
           f"official AGF code @ {meta['agf_repo']['commit'][:7]} (lerobot {meta['environment']['lerobot']})",
           METHOD_LINE[mode].format(w=w) + (" · critic horizon 10" if mode != "none" else ""),
           f"chunk 50 · execute {res['n_action_steps']} · 10 flow steps · ideal sync",
           f"official eval: --env libero, {res['max_steps']} steps"]  # fmt: skip
    out_dir = run_dir / "demo_videos"
    out_dir.mkdir(exist_ok=True)
    collection = Path(os.environ.get("QRTC_OUTPUT_ROOT", run_dir.parents[3])) / "EXP008" / "demo_videos" / label / mode / suite
    collection.mkdir(parents=True, exist_ok=True)
    rows, successes = [], 0
    for k, ep in enumerate(rec["episodes"]):
        result = "SUCCESS" if ep["success"] else "FAILURE"
        raw = run_dir / "videos" / f"task{task:02d}_seed{ep['seed']}_{'success' if ep['success'] else 'fail'}.mp4"
        init_state = (k + successes) % 50
        successes += bool(ep["success"])
        out = out_dir / f"task{task}_ep{k}_{result}.mp4"
        if not out.exists():
            frames, fps = _read_frames(raw)
            card = EpisodeCard(instruction, vla, [f"{SUITE_NAMES.get(suite, suite)} · task {task}",
                                                  f"episode {k + 1}/{res['n_episodes']} · seed {ep['seed']} · init state {init_state}",
                                                  f"EXP008 · {label} · {mode}"])  # fmt: skip
            composed = []
            for i, fr in enumerate(frames):
                img = Image.fromarray(np.ascontiguousarray(fr[::-1, ::-1])).resize((WIDTH, WIDTH), Image.Resampling.BICUBIC)
                canvas = Image.new("RGB", (WIDTH, card.height + WIDTH), BG)
                canvas.paste(card.render(f"step {i} / {res['max_steps']}"), (0, 0))
                canvas.paste(img, (0, card.height))
                composed.append(canvas)
            detail = f"goal reached at step {ep['steps']}" if ep["success"] else f"time limit reached ({ep['steps']}/{res['max_steps']} steps)"
            final = composed[-1].copy()
            final.paste(card.render(f"step {ep['steps']} / {res['max_steps']}"), (0, 0))
            final.paste(_outcome_overlay(composed[-1].crop((0, card.height, WIDTH, card.height + WIDTH)), ep["success"], detail), (0, card.height))
            composed += [final] * max(1, int(round(hold_s * fps)))
            _write_video(out, [np.asarray(c) for c in composed], fps)
        link = collection / f"task{task}_ep{k}_{result}.mp4"
        if not link.exists():
            os.link(out, link)
        rows.append({"label": label, "method": mode, "suite": suite, "task_id": task, "episode_index": k, "seed": ep["seed"],
                     "init_state": init_state, "result": result, "n_steps": ep["steps"], "instruction": instruction,
                     "video": str(link.relative_to(collection.parents[2])), "run_dir": str(run_dir)})  # fmt: skip
    return rows


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("runs", nargs="+", type=Path)
    cli.add_argument("--label", default="official")
    a = cli.parse_args(argv)
    rows = []
    for run in a.runs:
        rows += annotate_run(run, a.label)
        print(f"[demo] {run}: {sum(r['run_dir'] == str(run) for r in rows)} videos", flush=True)
    if rows:
        idx = Path(os.environ.get("QRTC_OUTPUT_ROOT", a.runs[0].parents[3])) / "EXP008" / "demo_videos" / f"index_{a.label}.csv"
        old = list(csv.DictReader(open(idx))) if idx.exists() else []
        keep = [r for r in old if r["run_dir"] not in {str(x) for x in a.runs}]
        with open(idx, "w", newline="") as f:
            wri = csv.DictWriter(f, fieldnames=list(rows[0]))
            wri.writeheader()
            wri.writerows(keep + rows)


if __name__ == "__main__":
    main()
