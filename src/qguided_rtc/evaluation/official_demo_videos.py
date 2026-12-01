"""Annotated demo and comparison videos for runs of the official AGF evaluate.py (EXP008), in the project's video format.

Input: run directories written by scripts/evaluation/run_agf_official.sh: results.json and metadata.json (ours), and the
official raw agentview videos videos/task<TT>_seed<S>_<success|fail>.mp4 (initial observation + one frame per env
step, 20 fps, rendered upside down like every LIBERO camera; shown rotated by 180 degrees here, as LeRobot renders).
Nothing is re-rolled and the raw videos are not modified.

Demo videos    one per episode: <run>/demo_videos/task<T>_ep<K>_<SUCCESS|FAILURE>.mp4, hard-linked into
               $QRTC_OUTPUT_ROOT/EXP008/demo_videos/<label>/<method>/<suite>/ with index_<label>.csv.
Comparison     Vanilla | QGF | AGF M=1 | AGF M=4 side by side for one episode of a suite, chosen by rule (never by hand)
               among the episodes in which all four runs share the episode seed *and* the init state:
               $QRTC_OUTPUT_ROOT/EXP008/comparison_videos/<label>/<suite>_task<T>_ep<K>_<rule>.mp4 with index.csv.

What the official evaluation recorded, and therefore what the videos can show:
  shown      instruction, method and weight, episode seed, outcome and step count, and per chunk (results.json
             `q_logs`): QGF mean / last-flow-step Q and clipped-gradient norm, AGF guidance norm
  derived    the init-state index: the official LiberoEnv advances it on every reset, including the reset it performs
             itself after a success, so episode k starts from init state (k + successes before k) mod 50 (checked
             against the first video frames in qguided_rtc.analysis.agf_official_evaluation)
  not recorded (cannot be shown): per-chunk inference latency (ideal sync: the simulator waits for the policy),
             actions and robot states, the wrist camera, critic values of Vanilla and AGF episodes

Usage: python -m qguided_rtc.evaluation.official_demo_videos <run_dir> [<run_dir> ...] [--label official]
       python -m qguided_rtc.evaluation.official_demo_videos --compare <dir with <method>/<suite>_<task>/ runs> [--label official]
"""

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from qguided_rtc.evaluation.comparison_video import outcome_banner
from qguided_rtc.evaluation.demo_video import BG, DIM, FG, SUITE_NAMES, WIDTH, EpisodeCard, _fit, _font, _outcome_overlay, _read_frames, _write_video
from qguided_rtc.evaluation.stop_and_go_video import GAP, PANEL, StreamWriter, header

METHODS = ["none", "qgf", "agf_m1", "agf_m4"]
METHOD_LINE = {"none": "base policy (no guidance)", "qgf": "QGF (official) · w {w}", "agf_m1": "AGF M=1 (official) · w {w}",
               "agf_m4": "AGF M=4 (official) · w {w}"}  # fmt: skip
PANEL_LABEL = {"none": "Vanilla", "qgf": "QGF · w {w:g}", "agf_m1": "AGF M=1 · w {w:g}", "agf_m4": "AGF M=4 · w {w:g}"}
RULES = {"all_success": "every method succeeds", "guidance_helps": "Vanilla fails, a guided method succeeds",
         "guidance_hurts": "Vanilla succeeds, a guided method fails", "all_failure": "every method fails"}  # fmt: skip
STRIP_H = 96


def load_run(run_dir: Path) -> dict:
    """Episodes of one official run with the derived init-state index and the raw video path."""
    res = json.loads((run_dir / "results.json").read_text())
    meta = json.loads((run_dir / "metadata.json").read_text())
    task = int(meta["task_id"])
    rec = res["tasks"][str(task)]
    episodes, successes = [], 0
    for k, ep in enumerate(rec["episodes"]):
        raw = run_dir / "videos" / f"task{task:02d}_seed{ep['seed']}_{'success' if ep['success'] else 'fail'}.mp4"
        episodes.append({"index": k, "seed": ep["seed"], "success": bool(ep["success"]), "steps": int(ep["steps"]),
                         "init_state": (k + successes) % 50, "raw": raw, "chunks": {int(q["env_step"]): q for q in ep.get("q_logs", [])}})  # fmt: skip
        successes += bool(ep["success"])
    return {"run_dir": run_dir, "res": res, "meta": meta, "mode": meta["mode"], "suite": meta["suite"], "task": task,
            "instruction": rec["task"], "weight": meta.get("guidance_weight"), "episodes": episodes}  # fmt: skip


def chunk_text(run: dict, ep: dict, frame: int, short: bool = False) -> str:
    """Live line for video frame `frame` (frame 0 = initial observation, frame i = after env step i - 1)."""
    s = run["res"]["n_action_steps"]
    c = max(frame - 1, 0) // s
    head = f"chunk {c + 1}" if short else f"chunk {c + 1} · env steps {c * s}–{min(c * s + s, ep['steps']) - 1}"
    q = ep["chunks"].get(c * s)
    if run["mode"] == "none":
        return f"{head} · no guidance"
    if q is None:
        return f"{head} · guidance not logged"
    if run["mode"] == "qgf":
        return (f"{head} · Q {q['q_mean']:.3f} · |g| {q['qgf_norm_mean']:.3f}" if short
                else f"{head} · critic Q {q['q_mean']:.3f} (last flow step {q['q_last']:.3f}) · |g| {q['qgf_norm_mean']:.3f}")  # fmt: skip
    return f"{head} · |g| {q['agf_norm_mean']:.3f}" + ("" if short else " · critic Q not logged")


def vla_lines(run: dict) -> list[str]:
    meta, res = run["meta"], run["res"]
    return ["SmolVLA · HuggingFaceVLA/smolvla_libero @ " + meta["pretrained"]["snapshot"][:7],
            f"official AGF code @ {meta['agf_repo']['commit'][:7]} (lerobot {meta['environment']['lerobot']})",
            METHOD_LINE[run["mode"]].format(w=run["weight"]) + (" · critic horizon 10" if run["mode"] != "none" else ""),
            f"chunk 50 · execute {res['n_action_steps']} · 10 flow steps",
            f"ideal sync, chunk latency not recorded · --env libero, {res['max_steps']} steps"]  # fmt: skip


def annotate_run(run_dir: Path, label: str, hold_s: float = 2.0) -> list[dict]:
    run = load_run(run_dir)
    res, mode, suite, task = run["res"], run["mode"], run["suite"], run["task"]
    out_dir = run_dir / "demo_videos"
    out_dir.mkdir(exist_ok=True)
    collection = Path(os.environ.get("QRTC_OUTPUT_ROOT", run_dir.parents[3])) / "EXP008" / "demo_videos" / label / mode / suite
    collection.mkdir(parents=True, exist_ok=True)
    rows = []
    for ep in run["episodes"]:
        k, result = ep["index"], "SUCCESS" if ep["success"] else "FAILURE"
        out = out_dir / f"task{task}_ep{k}_{result}.mp4"
        if not out.exists():
            frames, fps = _read_frames(ep["raw"])
            card = EpisodeCard(run["instruction"], vla_lines(run),
                               [f"{SUITE_NAMES.get(suite, suite)} · task {task}",
                                f"episode {k + 1}/{res['n_episodes']} · seed {ep['seed']} · init state {ep['init_state']}",
                                f"EXP008 · {label} · {mode}"], live=True)  # fmt: skip
            composed = []
            for i, fr in enumerate(frames):
                img = Image.fromarray(np.ascontiguousarray(fr[::-1, ::-1])).resize((WIDTH, WIDTH), Image.Resampling.BICUBIC)
                canvas = Image.new("RGB", (WIDTH, card.height + WIDTH), BG)
                canvas.paste(card.render(f"step {i} / {res['max_steps']}", {"status": "EXECUTING", "text": chunk_text(run, ep, i)}), (0, 0))
                canvas.paste(img, (0, card.height))
                composed.append(canvas)
            detail = f"goal reached at step {ep['steps']}" if ep["success"] else f"time limit reached ({ep['steps']}/{res['max_steps']} steps)"
            final = composed[-1].copy()
            final.paste(card.render(f"step {ep['steps']} / {res['max_steps']}", {"status": result, "text": chunk_text(run, ep, len(frames) - 1)}), (0, 0))
            final.paste(_outcome_overlay(composed[-1].crop((0, card.height, WIDTH, card.height + WIDTH)), ep["success"], detail), (0, card.height))
            composed += [final] * max(1, int(round(hold_s * fps)))
            _write_video(out, [np.asarray(c) for c in composed], fps)
        link = collection / f"task{task}_ep{k}_{result}.mp4"
        if not link.exists():
            os.link(out, link)
        rows.append({"label": label, "method": mode, "suite": suite, "task_id": task, "episode_index": k, "seed": ep["seed"],
                     "init_state": ep["init_state"], "result": result, "n_steps": ep["steps"], "instruction": run["instruction"],
                     "video": str(link.relative_to(collection.parents[2])), "run_dir": str(run_dir)})  # fmt: skip
    return rows


# ---------------------------------------------------------------------------------------------- comparison
def select(runs: dict[str, dict]) -> dict[str, dict]:
    """Rule -> lowest strictly paired episode (same seed and init state in all four runs) that satisfies it."""
    n = min(len(r["episodes"]) for r in runs.values())
    paired = [k for k in range(n) if len({r["episodes"][k]["init_state"] for r in runs.values()}) == 1
              and len({r["episodes"][k]["seed"] for r in runs.values()}) == 1]  # fmt: skip
    ok = {k: {m: runs[m]["episodes"][k]["success"] for m in METHODS} for k in paired}
    tests = {"all_success": lambda s: all(s.values()), "all_failure": lambda s: not any(s.values()),
             "guidance_helps": lambda s: not s["none"] and any(s[m] for m in METHODS[1:]),
             "guidance_hurts": lambda s: s["none"] and not all(s[m] for m in METHODS[1:])}  # fmt: skip
    out = {}
    for rule in RULES:
        hits = [k for k in paired if tests[rule](ok[k])]
        out[rule] = {"episode": hits[0] if hits else None, "candidates": len(hits), "strictly_paired_episodes": len(paired)}
    return out


def comparison_panel(run: dict, ep: dict, frames: list[np.ndarray], k: int) -> Image.Image:
    ended = k >= ep["steps"]
    shown = min(k, len(frames) - 1)
    img = Image.new("RGB", (PANEL, STRIP_H + PANEL), BG)
    d = ImageDraw.Draw(img)
    label = PANEL_LABEL[run["mode"]].format(w=run["weight"] or 0)
    d.text((10, 6), label, fill=FG, font=_fit(d, label, PANEL - 20, 20, bold=True))
    step = f"step {min(k, ep['steps'])} / {run['res']['max_steps']}" + ("  (ended)" if ended else "") + f"   ·   init state {ep['init_state']}"
    d.text((10, 36), step, fill=FG, font=_fit(d, step, PANEL - 20, 15, bold=True))
    live = chunk_text(run, ep, shown, short=True)
    d.text((10, 60), live, fill=DIM, font=_fit(d, live, PANEL - 20, 15))
    video = Image.fromarray(np.ascontiguousarray(frames[shown][::-1, ::-1])).resize((PANEL, PANEL), Image.Resampling.BICUBIC)
    if ended:
        detail = f"goal reached at step {ep['steps']}" if ep["success"] else f"time limit ({ep['steps']} steps)"
        video = outcome_banner(video, ep["success"], detail)
    img.paste(video, (0, STRIP_H))
    return img


def render_comparison(runs: dict[str, dict], k: int, rule: str, out: Path, hold_s: float = 2.0) -> dict:
    first = runs["none"]
    eps = {m: runs[m]["episodes"][k] for m in METHODS}
    raws = {}
    for m in METHODS:
        frames, fps = _read_frames(eps[m]["raw"])
        if fps != 20 or len(frames) != eps[m]["steps"] + 1:
            raise ValueError(f"{eps[m]['raw']}: {len(frames)} frames at {fps} fps, expected {eps[m]['steps'] + 1} at 20")
        raws[m] = frames
    width = len(METHODS) * PANEL + (len(METHODS) - 1) * GAP
    meta, res = first["meta"], first["res"]
    head = header(width, first["instruction"],
                  ["SmolVLA · HuggingFaceVLA/smolvla_libero @ " + meta["pretrained"]["snapshot"][:7],
                   f"official AGF code @ {meta['agf_repo']['commit'][:7]} · evaluate.py --env libero (lerobot {meta['environment']['lerobot']})",
                   f"chunk 50 · execute {res['n_action_steps']} · 10 flow steps · guidance on chunk indices 0-9 (critic horizon 10)",
                   "ideal sync: the simulator waits for the policy; chunk latency not recorded in these rollouts"],
                  [f"{SUITE_NAMES.get(first['suite'], first['suite'])} · task {first['task']}",
                   f"episode {k + 1}/{res['n_episodes']} · seed {eps['none']['seed']} · init state {eps['none']['init_state']}",
                   "paired: same episode seed and init state in every panel", f"rule: {RULES[rule]} · {res['max_steps']}-step limit"])  # fmt: skip
    note = "Recorded official rollouts (20 fps, one frame per env step, nothing inserted or re-timed); a finished panel holds its last frame."
    foot_h = 30
    height = head.height + STRIP_H + PANEL + foot_h
    height += height % 2
    total = max(e["steps"] for e in eps.values()) + 1 + int(hold_s * 20)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = StreamWriter(out, width, height, 20)
    for i in range(total):
        canvas = Image.new("RGB", (width, height), BG)
        canvas.paste(head, (0, 0))
        for c, m in enumerate(METHODS):
            canvas.paste(comparison_panel(runs[m], eps[m], raws[m], i), (c * (PANEL + GAP), head.height))
        d = ImageDraw.Draw(canvas)
        f = _fit(d, note, width - 30, 14)
        d.text(((width - d.textlength(note, font=f)) / 2, height - foot_h + 7), note, fill=DIM, font=f)
        writer.write(np.asarray(canvas))
    writer.close()
    return {"frames": total, **{f"{m}_success": eps[m]["success"] for m in METHODS}, **{f"{m}_steps": eps[m]["steps"] for m in METHODS}}


def compare(root: Path, label: str) -> list[dict]:
    out_root = Path(os.environ.get("QRTC_OUTPUT_ROOT", root.parents[1])) / "EXP008" / "comparison_videos" / label
    suites = sorted({p.name for p in (root / "none").iterdir() if (p / "results.json").exists()})
    rows = []
    for name in suites:
        runs = {m: load_run(root / m / name) for m in METHODS}
        suite, task = runs["none"]["suite"], runs["none"]["task"]
        for rule, sel in select(runs).items():
            row = {"label": label, "suite": suite, "task_id": task, "rule": rule, "rule_text": RULES[rule], "episode_index": sel["episode"],
                   "candidates": sel["candidates"], "strictly_paired_episodes": sel["strictly_paired_episodes"], "video": ""}  # fmt: skip
            if sel["episode"] is not None:
                out = out_root / f"{suite}_task{task}_ep{sel['episode']}_{rule}.mp4"
                info = render_comparison(runs, sel["episode"], rule, out) if not out.exists() else {}
                ep = runs["none"]["episodes"][sel["episode"]]
                row.update(video=str(out.relative_to(out_root.parent)), seed=ep["seed"], init_state=ep["init_state"], **info)
            rows.append(row)
            print(f"[compare] {suite} {rule}: episode {sel['episode']} ({sel['candidates']} candidates of {sel['strictly_paired_episodes']} strictly paired)", flush=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out_root / "index.csv", "w", newline="") as f:
        wri = csv.DictWriter(f, fieldnames=fields)
        wri.writeheader()
        wri.writerows(rows)
    return rows


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("runs", nargs="*", type=Path)
    cli.add_argument("--label", default="official")
    cli.add_argument("--compare", type=Path, help="directory holding <method>/<suite>_<task>/ runs: write the comparison videos")
    a = cli.parse_args(argv)
    if a.compare:
        compare(a.compare, a.label)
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
