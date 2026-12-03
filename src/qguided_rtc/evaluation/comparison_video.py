"""Side-by-side comparison videos of *recorded* rollouts (same task, initial state and seeds; real time at 20 fps).

Every panel plays its own raw rollout video frame by frame (one frame per env step, 20 fps, nothing inserted, removed
or re-timed). Holds of a delayed-sync / measured-delay run are real env steps and appear as recorded frames. A panel
whose episode has ended keeps its last frame under the SUCCESS / FAILURE banner until every panel has ended (+ 2 s).
Live per-panel information comes from the run's trajectory (chunk-scheduler runs) or `latency.csv` (EXP002 sync, where
the simulator was paused during inference, so no hold is visible).

Panels are given as `<experiment config>:<arm>` (rows separated by `|` for a grid). Episodes are chosen by rule from the
paired episodes available to every panel (see `select`), never by hand:
  success   lowest episode index (task order, then episode) in which every panel succeeded
  failure   lowest episode index in which at least one panel failed
  recovery  lowest episode index in which the first panel failed and the last panel succeeded
  regression  lowest episode index in which the first panel succeeded and the last panel failed
  recovery_after_limit  as recovery, and the last panel succeeded only after the first panel's episode had ended
            (more env steps than the first panel was given: a success the first panel's time limit cut off)
  deadline_miss  lowest episode index in which some panel executed a guided chunk later than estimated (d > d_est)
  underflow lowest episode index in which some panel held because its chunk ran out (buffer underflow)
  guidance_skip  lowest episode index in which some panel generated value-guided chunks after the first one and executed
            none of their guided actions (asynchronous chunks start at their index d; EXP010)
  smoother_but_failed  lowest episode index in which the first panel succeeded and the last panel failed although the
            last panel's mean action jump at chunk switches was the smaller one (EXP011: a stronger RTC guidance)
  episode0  episode 0 of each task (EXP002 rendered episode 0 only)

Usage:  python -m qguided_rtc.evaluation.comparison_video --name <name> --panels "<cfg>:<arm>,<cfg>:<arm>[|...]" \
            --labels "<l1>,<l2>[|...]" --select success failure [--out-dir <dir>] [--overwrite]
Output: <out dir>/<name>/<suite>_task<t>_ep<k>_<case>.mp4 (+ .json), <out dir>/<name>/index.csv
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from qguided_rtc.evaluation.demo_video import (BG, DIM, FAILURE_COLOR, FG, STATUS_COLORS, SUCCESS_COLOR, SUITE_NAMES, _fit, _font,
                                               _live_states_async, _read_frames, _run_context, demo_paths, guidance_per_chunk,
                                               guidance_text)  # fmt: skip
from qguided_rtc.evaluation.stop_and_go_video import EXEC_COLOR, GAP, INFER_COLOR, PANEL, StreamWriter, header

FPS = 20
# Strip above each panel: label row, badge row, up to seven text lines. The badges have their own row because a long
# condition name does not fit next to three of them; the scheduler line of a guided asynchronous panel (EXP010) is split
# before its value-guidance part because it does not fit in one line of a panel.
STRIP_H, BADGE_Y, TEXT_Y = 210, 34, 64
import qguided_rtc

REPO_ROOT = Path(qguided_rtc.__file__).resolve().parents[2]


# ---------------------------------------------------------------------------------------------- data
def load_panel(spec: str) -> dict:
    """`<config stem>:<arm>` -> its episodes (the records the analyses use) and latency tables."""
    from qguided_rtc.evaluation.sweep import completed_task_records
    from qguided_rtc.utils.config import load_experiment_config

    stem, arm = spec.split(":")
    cfg = load_experiment_config(REPO_ROOT / "configs/experiment" / f"{stem}.yaml")
    rows = []
    for (suite, task), recs in completed_task_records(cfg, arm).items():
        run_dir, rec = recs[0]
        rows += [{**r, "run_dir": str(run_dir)} for r in rec["episodes"]]
    ep = pd.DataFrame(rows)
    lat = {}
    for run_dir in ep["run_dir"].unique():
        p = Path(run_dir) / "latency.csv"
        lat[run_dir] = pd.read_csv(p) if p.exists() else None
    return {"spec": spec, "cfg": cfg, "arm": arm, "ep": ep.set_index("episode_id"), "latency": lat}


def per_step(panel: dict, eid: str) -> dict:
    """Per-step live state of one episode: status, calls, current latency / delay, cumulative hold."""
    row = panel["ep"].loc[eid]
    run_dir = Path(row["run_dir"])
    n = int(row["n_steps"])
    traj = row.get("trajectory_path")
    if isinstance(traj, str) and traj and (run_dir / traj).exists():
        with np.load(run_dir / traj, allow_pickle=True) as z:
            src, req = z["executed_source_chunk"], z["chunk_request_step"].astype(int)
            lat, dly = z["chunk_latency_ms"], z["chunk_d_actual"].astype(int)
            mode, horizon, delay, source = (z["config"][i] for i in range(4))  # what this run actually executed
            budget = int(z["action_budget"]) if "action_budget" in z.files and int(z["action_budget"]) > 0 else None
            async_states = _live_states_async(z, FPS, str(mode), int(horizon)) if str(mode) in ("naive_async", "rtc") else None
            guide = guidance_per_chunk(z)
        cfg_exec = {"mode": f"{mode} ({'measured delay' if source == 'measured' else f'fixed delay {delay}'})", "horizon": int(horizon),
                    "delay_source": str(source)}  # fmt: skip
    else:  # EXP002: LeRobot's queue; requests at 0, s, 2s, ... from latency.csv; the simulator waited (no holds)
        lt = panel["latency"][row["run_dir"]]
        k = row["episode_index"]
        c = lt[(lt["suite"] == row["suite"]) & (lt["task_id"] == row["task_id"]) & (lt["rollout_index"] == k) & lt["chunk_generated"]]
        req, lat = c["step"].astype(int).to_numpy(), c["chunk_ms"].to_numpy(float)
        dly, src = np.zeros(len(req), int), np.zeros(n, int)
        budget = async_states = guide = None
        cfg_exec = {"mode": "sync (simulator paused during inference)", "horizon": int(row["execution_horizon"])}
    method = _run_context(run_dir)["exp"]["method"]
    label = guidance_text(method, row["suite"]) if (guide is not None or str(method["guidance"]["type"]).startswith("official")) else (
        "no guidance" if panel.get("show_guidance") else None)
    states = []
    for k in range(n + 1):
        j = int(np.searchsorted(req, min(k, n - 1), side="right")) - 1
        holds = int((src[: min(k, n)] < 0).sum())
        states.append({"step": min(k, n), "status": "INFERENCING" if k < n and src[k] < 0 else "EXECUTING", "calls": j + 1,
                       "latency": float(lat[j]), "delay": int(dly[j]), "hold": holds / FPS, "holds": holds,
                       "actions": min(k, n) - holds})  # fmt: skip
        if async_states is not None:  # asynchronous: execution and inference state shown separately
            a = async_states[k]
            states[-1].update(status=a["status"], badges=a["badges"], text2=a["text2"])
            if label is not None and label != "no guidance":  # value guidance of the latest chunk (EXP010)
                states[-1]["text3"] = label + ("" if guide is None else f" · {guide[j].split(' · critic')[0]}")
        elif label is not None:  # official QGF / AGF (or its unguided baseline): method, weight and the chunk's guidance log
            states[-1]["text2"] = label + ("" if guide is None else f" · {guide[j]}")
    return {"row": row, "run_dir": run_dir, "states": states, "n": n, "success": bool(row["success"]),
            "max_steps": int(row["max_steps"]), "mode": cfg_exec.get("mode"), "horizon": int(cfg_exec.get("horizon", row["execution_horizon"])),
            "delay_source": cfg_exec.get("delay_source", "–"), "total_hold": int((src < 0).sum()) / FPS, "calls": len(req),
            "action_budget": budget, "guidance_label": label}  # fmt: skip


def candidates(panels: list[dict]) -> list[str]:
    common = set.intersection(*(set(p["ep"].index) for p in panels))
    rendered = [e for e in common if all(demo_paths(Path(p["ep"].loc[e, "run_dir"]), p["ep"].loc[e].to_dict())[0] is not None
                                         and demo_paths(Path(p["ep"].loc[e, "run_dir"]), p["ep"].loc[e].to_dict())[0].exists() for p in panels)]  # fmt: skip
    key = lambda e: (e.split("/")[0], int(e.split("/")[1]), int(e.split("/")[2]))  # noqa: E731
    return sorted(rendered, key=key)


RULE_COLUMN = {"deadline_miss": "deadline_misses", "underflow": "underflow_steps"}


def _count(row, col: str) -> float:
    v = pd.to_numeric(pd.Series([row.get(col)]), errors="coerce").iloc[0]
    return 0.0 if pd.isna(v) else float(v)


def _smoother(last, first) -> bool:
    """The last panel's mean boundary jump is recorded for both panels and is the smaller one."""
    a, b = (pd.to_numeric(pd.Series([r.get("boundary_jump_mean")]), errors="coerce").iloc[0] for r in (last, first))
    return bool(pd.notna(a) and pd.notna(b) and a < b)


def select(panels: list[dict], rule: str) -> dict[str, str]:
    """suite -> episode id chosen by `rule` among the episodes every panel has (rendered)."""
    out = {}
    for e in candidates(panels):
        suite = e.split("/")[0]
        if suite in out:
            continue
        ok = [bool(p["ep"].loc[e, "success"]) for p in panels]
        if ((rule == "success" and all(ok)) or (rule == "failure" and not all(ok)) or (rule == "episode0" and e.endswith("/0"))
                or (rule == "recovery" and not ok[0] and ok[-1]) or (rule == "regression" and ok[0] and not ok[-1])
                or (rule == "recovery_after_limit" and not ok[0] and ok[-1]
                    and int(panels[-1]["ep"].loc[e, "n_steps"]) > int(panels[0]["ep"].loc[e, "n_steps"]))
                or (rule == "smoother_but_failed" and ok[0] and not ok[-1] and _smoother(panels[-1]["ep"].loc[e], panels[0]["ep"].loc[e]))
                or (rule in ("deadline_miss", "underflow") and any(_count(p["ep"].loc[e], RULE_COLUMN[rule]) > 0 for p in panels))
                or (rule == "guidance_skip" and any(_count(p["ep"].loc[e], "guided_region_generated_later") > 0
                                                    and _count(p["ep"].loc[e], "guided_region_executed_later") == 0 for p in panels))):  # fmt: skip
            out[suite] = e
    return out


# ---------------------------------------------------------------------------------------------- drawing
def outcome_banner(frame: Image.Image, success: bool, detail: str) -> Image.Image:
    color = SUCCESS_COLOR if success else FAILURE_COLOR
    out = frame.convert("RGBA")
    layer = Image.new("RGBA", out.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    w, h = out.size
    top, bottom = int(h * 0.38), int(h * 0.62)
    d.rectangle([0, top, w, bottom], fill=(*color, 185))
    d.rectangle([0, 0, w - 1, h - 1], outline=(*color, 255), width=6)
    title = "SUCCESS" if success else "FAILURE"
    tf, df = _font(44, bold=True), _font(17)
    d.text(((w - d.textlength(title, font=tf)) / 2, top + 14), title, fill=(255, 255, 255, 255), font=tf)
    d.text(((w - d.textlength(detail, font=df)) / 2, bottom - 30), detail, fill=(255, 255, 255, 255), font=df)
    return Image.alpha_composite(out, layer).convert("RGB")


def panel_image(raw: np.ndarray, label: str, info: dict, k: int) -> Image.Image:
    ended = k >= info["n"]
    st = info["states"][min(k, info["n"])]
    img = Image.new("RGB", (PANEL, STRIP_H + PANEL), BG)
    d = ImageDraw.Draw(img)
    status = ("SUCCESS" if info["success"] else "FAILURE") if ended else st["status"]
    colors = {**STATUS_COLORS, "INFERENCING": INFER_COLOR, "EXECUTING": EXEC_COLOR}
    bf = _font(15, bold=True)
    x = PANEL - 10
    for name in [status, *([] if ended else st.get("badges", []))]:  # right to left: execution, inference, miss
        bw = d.textlength(name, font=bf) + 14
        d.rounded_rectangle([x - bw, BADGE_Y, x, BADGE_Y + 24], radius=6, fill=colors[name])
        d.text((x - bw + 7, BADGE_Y + 3), name, fill=(15, 15, 18), font=bf)
        x -= bw + 6
    d.text((10, 6), label, fill=FG, font=_fit(d, label, PANEL - 20, 19, bold=True))
    t = info["n"] / FPS if ended else k / FPS
    budget = info.get("action_budget")
    step_line = (f"env step {st['step']} · action {st['actions']} / {budget} · hold {st['holds']}   ·   {t:6.2f} s" if budget
                 else f"env step {st['step']} / {info['max_steps']}   ·   elapsed {t:6.2f} s")  # fmt: skip
    lines = [f"{info['mode']} · execution horizon s = {info['horizon']}",
             step_line + ("  (ended)" if ended else ""),
             f"policy calls {st['calls']}   ·   current latency {st['latency']:.0f} ms   ·   delay {st['delay']} steps",
             f"cumulative hold {info['total_hold'] if ended else st['hold']:.2f} s"]  # fmt: skip
    if not ended:
        for key in ("text2", "text3"):
            head, sep, tail = (st.get(key) or "").partition(" · value")
            lines += [x for x in (head, "value" + tail if sep else "") if x]
    for i, txt in enumerate(lines):
        d.text((10, TEXT_Y + 20 * i), txt, fill=FG if i == 1 else DIM, font=_fit(d, txt, PANEL - 20, 15, bold=i == 1))
    video = Image.fromarray(raw).resize((PANEL, PANEL), Image.Resampling.BICUBIC)
    if ended:
        a = info["states"][-1]["actions"]
        if budget:
            detail = (f"goal reached at env step {info['n']}" if info["success"] else f"action budget used ({a} / {budget})" if a >= budget
                      else f"safety cap ({info['n']} env steps)" if info["n"] >= info["max_steps"] else f"ended at env step {info['n']}")  # fmt: skip
        else:
            detail = f"goal reached at step {info['n']}" if info["success"] else f"time limit ({info['n']} steps)" if info["n"] >= info["max_steps"] else f"ended at step {info['n']}"
        video = outcome_banner(video, info["success"], detail)
    img.paste(video, (0, STRIP_H))
    return img


def render(rows: list[list[dict]], labels: list[list[str]], eid: str, out: Path, note: str, overwrite: bool, hold_s: float = 2.0) -> dict:
    infos = [[per_step(p, eid) for p in row] for row in rows]
    raws = [[_read_frames(demo_paths(i["run_dir"], i["row"].to_dict())[0]) for i in row] for row in infos]
    for row_i, row_r in zip(infos, raws, strict=True):
        for i, (frames, fps) in zip(row_i, row_r, strict=True):
            if fps != FPS or len(frames) != i["n"]:
                raise ValueError(f"{eid}: {len(frames)} frames at {fps} fps, expected {i['n']} at {FPS}")
    first = infos[0][0]
    ctx = _run_context(first["run_dir"])
    r0 = first["row"]
    cols = max(len(r) for r in rows)
    width = cols * PANEL + (cols - 1) * GAP
    head = header(width, r0["task_description"],
                  [ctx["policy_line"], ctx["ckpt_line"],
                   "chunk 50 · 10 flow steps · guidance: see each panel" if any(i["guidance_label"] for row in infos for i in row)
                   else "chunk 50 · 10 flow steps · base policy (no guidance)",
                   "real rollouts: 1 frame per env step, 20 fps, nothing inserted or re-timed"],
                  [f"{SUITE_NAMES.get(r0['suite'], r0['suite'])} · task {r0['task_id']}",
                   f"episode {int(r0['episode_index']) + 1} · seed {r0['seed']} · init state {r0['init_state_index']}",
                   "paired: same init state, env seed and sampling seed in every panel", f"20 Hz control clock"])  # fmt: skip
    foot_h = 30
    height = head.height + len(rows) * (STRIP_H + PANEL) + (len(rows) - 1) * GAP + foot_h
    height += height % 2
    total = max(i["n"] for row in infos for i in row) + int(hold_s * FPS)
    if out.exists() and not overwrite:
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = StreamWriter(out, width, height, FPS)
    for k in range(total):
        canvas = Image.new("RGB", (width, height), BG)
        canvas.paste(head, (0, 0))
        for r, (row_i, row_r, row_l) in enumerate(zip(infos, raws, labels, strict=True)):
            y = head.height + r * (STRIP_H + PANEL + GAP)
            for c, (info, (frames, _), lab) in enumerate(zip(row_i, row_r, row_l, strict=True)):
                canvas.paste(panel_image(frames[min(k, info["n"] - 1)], lab, info, k), (c * (PANEL + GAP), y))
        d = ImageDraw.Draw(canvas)
        f = _fit(d, note, width - 30, 14)
        d.text(((width - d.textlength(note, font=f)) / 2, height - foot_h + 7), note, fill=DIM, font=f)
        writer.write(np.asarray(canvas))
    writer.close()
    meta = {"episode_id": eid, "video": str(out), "fps": FPS, "frames": total, "note": note,
            "panels": [{"label": lab, "spec": p["spec"], "run_dir": str(i["run_dir"]), "success": i["success"], "n_steps": i["n"],
                        "policy_calls": i["calls"], "hold_s": i["total_hold"], "completion_s": i["n"] / FPS}
                       for row_p, row_i, row_l in zip(rows, infos, labels, strict=True) for p, i, lab in zip(row_p, row_i, row_l, strict=True)]}  # fmt: skip
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=float))
    return meta


def main(argv: list[str] | None = None) -> None:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--name", required=True)
    cli.add_argument("--panels", required=True, help='"<cfg>:<arm>,<cfg>:<arm>|<cfg>:<arm>,..." (| separates grid rows)')
    cli.add_argument("--labels", required=True)
    cli.add_argument("--select", nargs="+", default=["success", "failure"], choices=["success", "failure", "episode0", "recovery", "regression", "recovery_after_limit", "deadline_miss", "underflow", "guidance_skip", "smoother_but_failed"])
    cli.add_argument("--note", default="Recorded rollouts at 20 fps; delayed-sync holds are real env steps with a zero end-effector "
                                        "delta. EXP002 sync panels: the simulator was paused during inference.")
    cli.add_argument("--out-dir", type=Path)
    cli.add_argument("--overwrite", action="store_true")
    args = cli.parse_args(argv)
    rows = [[load_panel(s) for s in row.split(",")] for row in args.panels.split("|")]
    labels = [row.split(",") for row in args.labels.split("|")]
    flat = [p for row in rows for p in row]
    guided = any(str(_run_context(Path(p["ep"]["run_dir"].iloc[0]))["exp"]["method"]["guidance"]["type"]).startswith("official") for p in flat)
    for p in flat:  # official QGF / AGF comparisons: every panel names its guidance (the baseline says "no guidance")
        p["show_guidance"] = guided
    out_dir = (args.out_dir or Path(flat[0]["cfg"]["output"]["root"]) / flat[0]["cfg"]["experiment_id"] / "comparison_videos") / args.name
    index = []
    for rule in args.select:
        chosen = select(flat, rule)
        for suite in [s for s in ("libero_spatial", "libero_object", "libero_goal", "libero_10") if s in chosen]:
            eid = chosen[suite]
            suite_, task, k = eid.split("/")
            out = out_dir / f"{suite_}_task{task}_ep{k}_{rule}.mp4"
            meta = render(rows, labels, eid, out, args.note, args.overwrite)
            print(f"[compare] {args.name} {rule}: {eid} -> {out} (" + ", ".join(f"{p['label']} {'S' if p['success'] else 'F'} "
                  f"{p['completion_s']:.2f} s" for p in meta["panels"]) + ")", flush=True)
            index += [{"video": out.name, "rule": rule, "episode_id": eid, **p} for p in meta["panels"]]
        missing = [s for s in ("libero_spatial", "libero_object", "libero_goal", "libero_10") if s not in chosen]
        if missing:
            print(f"[compare] {args.name} {rule}: no episode matches in {missing}", flush=True)
    if index:
        with open(out_dir / "index.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(index[0]))
            w.writeheader()
            w.writerows(index)


if __name__ == "__main__":
    main()
