"""Double-check the attempts log: list anything suspicious, with pictures to check it fast.

    python -m boulder.review.check_metadata                # all clips in the log
    python -m boulder.review.check_metadata --clip 2026-12-12_MainRec_Yellow-V1-2_att01_send_tripod

Run python -m boulder.ingest.autofill first: its guesses are compared with the log.

What counts as suspicious:
    blank          climb times, wall style or climber missing; a fall with no fall_move
    disagree       log and autofill differ by more than `time_tol_s` (start, end) or by
                   `move_tol` or more (fall_move)
    no guess       autofill found no climb (the pose may have lost the climber)
    odd            climb shorter than `min_climb_s` or longer than `max_climb_s`;
                   a send with fewer than `min_send_moves` hand moves
    unconfirmed    a guess (Claude or autofill) nobody has checked yet: its note says so

For every issue tied to a moment it writes, under data/output/checks/<clip>/:
    <field>.jpg    a sheet of frames around the moment, each stamped with its time;
                   the log's time and the guess are marked LOG / AUTO
    <field>.mp4    the same few seconds as a short video
and a report: data/output/checks/report.md (read it) and report.csv (one row per issue).
To look at the full clip at that moment: open data/raw/<clip>.mov in QuickTime and
go to the time shown (QuickTime shows m:ss.s).

Nothing here changes the log. Fix it in metadata/attempts.csv, then delete the words
"Claude estimate" or "autofill guess" from the note to mark it checked.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from boulder.ingest.attempts import LOG_PATH, parse_fall_move, parse_seconds, read_log
from boulder.ingest.autofill import SUGGESTED_PATH
from boulder.ingest.clip_name import parse_clip_name
from boulder.review.flags import fmt_time

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/output/checks")
GUESS_WORDS = ("claude estimate", "autofill guess")


@dataclass
class CheckConfig:
    time_tol_s: float = 1.0
    move_tol: int = 2
    min_climb_s: float = 3.0
    max_climb_s: float = 120.0
    min_send_moves: int = 3
    pad_s: float = 2.0       # seconds shown before and after a moment
    sheet_fps: float = 4.0   # frames per second on a sheet
    thumb_h: int = 320       # px height of one frame on a sheet


def _num(value) -> float | None:
    return None if value is None or pd.isna(value) or value == "" else float(value)


def find_issues(log: pd.DataFrame, suggested: pd.DataFrame,
                cfg: CheckConfig) -> list[dict]:
    """One dict per issue: clip_id, field, kind, logged, auto, times (moments to show), why."""
    auto = {r["clip_id"]: r for r in suggested.to_dict("records")}
    issues = []

    def add(clip_id, field, kind, why, logged=None, guess=None, times=()):
        issues.append({"clip_id": clip_id, "field": field, "kind": kind, "logged": logged,
                       "auto": guess, "times": [t for t in times if t is not None], "why": why})

    for rec in log.to_dict("records"):
        info = parse_clip_name(rec["file_name"])
        clip = info.canonical_id
        if clip is None:
            continue
        start, end = parse_seconds(rec["climb_start_s"]), parse_seconds(rec["climb_end_s"])
        fall = parse_fall_move(rec["fall_move"]) if rec["fall_move"] else None
        a = auto.get(clip)
        a_start = _num(a["climb_start_s"]) if a else None
        a_end = _num(a["climb_end_s"]) if a else None
        a_fall = _num(a["fall_move"]) if a else None
        a_moves = _num(a["hand_moves"]) if a else None

        for field, value in (("climb_start_s", start), ("climb_end_s", end)):
            if value is None:
                add(clip, field, "blank", "no time in the log",
                    guess=a_start if field == "climb_start_s" else a_end,
                    times=[a_start if field == "climb_start_s" else a_end])
        for field in ("wall_style", "climber"):
            if not rec.get(field):
                add(clip, field, "blank", f"no {field.replace('_', ' ')} in the log")
        if info.outcome == "fell" and fall is None:
            add(clip, "fall_move", "blank", "a fall with no fall_move", guess=a_fall,
                times=[end])

        if info.camera == "tripod" and a is not None and a_start is None:
            add(clip, "climb_start_s", "no guess",
                "autofill found no climb: the pose may have lost the climber",
                logged=start, times=[start, end])
        for field, logged, guess in (("climb_start_s", start, a_start),
                                     ("climb_end_s", end, a_end)):
            if logged is not None and guess is not None and abs(logged - guess) > cfg.time_tol_s:
                add(clip, field, "disagree",
                    f"log and autofill differ by {abs(logged - guess):.1f} s",
                    logged=logged, guess=guess, times=[logged, guess])
        if fall is not None and a_fall is not None and abs(fall - a_fall) >= cfg.move_tol:
            add(clip, "fall_move", "disagree", f"log says move {fall}, autofill {int(a_fall)}",
                logged=fall, guess=int(a_fall), times=[end])

        if start is not None and end is not None:
            length = end - start
            if length < cfg.min_climb_s or length > cfg.max_climb_s:
                add(clip, "climb_end_s", "odd", f"climb lasts {length:.1f} s",
                    logged=end, times=[start, end])
        if info.outcome == "send" and a_moves is not None and a_moves < cfg.min_send_moves:
            add(clip, "outcome", "odd",
                f"a send with only {int(a_moves)} hand moves: check the name or the pose",
                times=[start, end])

        note = rec.get("notes", "").lower()
        if any(w in note for w in GUESS_WORDS):
            add(clip, "notes", "unconfirmed", "a guess nobody has checked yet")
    return issues


# ---------------------------------------------------------------- pictures

def _frame_at(cap: cv2.VideoCapture, t_s: float):
    cap.set(cv2.CAP_PROP_POS_MSEC, max(t_s, 0) * 1000)
    ok, frame = cap.read()
    return frame if ok else None


def _label(img, text: str, org, colour, size: float = 0.8) -> None:
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, size, colour, 2, cv2.LINE_AA)


def _marks(t: float, issue: dict, step: float) -> list[tuple[str, tuple]]:
    out = []
    for name, value, colour in (("LOG", issue["logged"], (0, 200, 255)),
                                ("AUTO", issue["auto"], (255, 200, 0))):
        if isinstance(value, float) and issue["field"].endswith("_s") and abs(t - value) < step / 2:
            out.append((name, colour))
    return out


def make_media(video: Path, issue: dict, out_dir: Path, cfg: CheckConfig) -> tuple[str, str]:
    """Write <field>.jpg (frame sheet) and <field>.mp4 (short video) around the issue."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        return "", ""
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    t0 = max(min(issue["times"]) - cfg.pad_s, 0)
    t1 = min(max(issue["times"]) + cfg.pad_s, duration)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{issue['field']}_{issue['kind'].replace(' ', '_')}"

    step = 1 / cfg.sheet_fps
    thumbs = []
    for t in np.arange(t0, t1 + 1e-6, step):
        frame = _frame_at(cap, t)
        if frame is None:
            continue
        h, w = frame.shape[:2]
        thumb = cv2.resize(frame, (int(w * cfg.thumb_h / h), cfg.thumb_h),
                           interpolation=cv2.INTER_AREA)
        _label(thumb, fmt_time(t), (6, 26), (255, 255, 255), 0.7)
        for i, (name, colour) in enumerate(_marks(t, issue, step)):
            cv2.rectangle(thumb, (0, 0), (thumb.shape[1] - 1, thumb.shape[0] - 1), colour, 6)
            _label(thumb, name, (6, 56 + 30 * i), colour, 0.8)
        thumbs.append(thumb)
    sheet_path = out_dir / f"{stem}.jpg"
    if thumbs:
        cols = 8
        blank = np.zeros_like(thumbs[0])
        thumbs += [blank] * (-len(thumbs) % cols)
        rows = [np.hstack(thumbs[i:i + cols]) for i in range(0, len(thumbs), cols)]
        cv2.imwrite(str(sheet_path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])

    clip_path = out_dir / f"{stem}.mp4"
    cap.set(cv2.CAP_PROP_POS_MSEC, t0 * 1000)
    writer = None
    while True:
        ok, frame = cap.read()
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if not ok or t > t1:
            break
        h, w = frame.shape[:2]
        scale = 720 / h
        frame = cv2.resize(frame, (int(w * scale) // 2 * 2, 720), interpolation=cv2.INTER_AREA)
        _label(frame, f"{fmt_time(t)}  {issue['field']}: {issue['why']}", (10, 34),
               (255, 255, 255), 0.7)
        if writer is None:
            writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     (frame.shape[1], frame.shape[0]))
        writer.write(frame)
    if writer is not None:
        writer.release()
    cap.release()
    return (str(sheet_path) if thumbs else "", str(clip_path) if writer is not None else "")


def _raw_video(clip_id: str) -> Path | None:
    for ext in (".mov", ".MOV", ".mp4", ".MP4"):
        path = RAW_DIR / f"{clip_id}{ext}"
        if path.exists():
            return path
    return None


def _fmt(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "-"
    return fmt_time(value) if isinstance(value, float) else str(value)


def write_report(issues: list[dict], out_dir: Path) -> Path:
    order = {"no guess": 0, "disagree": 1, "odd": 2, "blank": 3, "unconfirmed": 4}
    issues = sorted(issues, key=lambda i: (order.get(i["kind"], 9), i["clip_id"]))
    lines = ["# Metadata check", "",
             f"{len(issues)} issues. Most serious first. Times are m:ss.s, as QuickTime shows.", ""]
    for i in issues:
        lines.append(f"## {i['clip_id']} · {i['field']} · {i['kind']}")
        lines.append(f"- {i['why']}. Log: {_fmt(i['logged'])}. Autofill: {_fmt(i['auto'])}.")
        if i.get("sheet"):
            lines.append(f"- Frames: `{i['sheet']}`")
        if i.get("video"):
            lines.append(f"- Video: `open {i['video']}`")
        if i["times"]:
            raw = _raw_video(i["clip_id"])
            where = ", ".join(fmt_time(t) for t in i["times"])
            lines.append(f"- Full clip: `open {raw}` and go to {where}")
        lines.append("")
    path = out_dir / "report.md"
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    with open(out_dir / "report.csv", "w", newline="") as f:
        fields = ["clip_id", "field", "kind", "logged", "auto", "why", "times", "sheet", "video"]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for i in issues:
            writer.writerow({**i, "times": " ".join(f"{t:.1f}" for t in i["times"])})
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log", type=Path, default=LOG_PATH)
    parser.add_argument("--suggested", type=Path, default=SUGGESTED_PATH)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--clip", help="check one clip (its id, no extension)")
    parser.add_argument("--no-media", action="store_true", help="report only, no pictures")
    args = parser.parse_args()

    cfg = CheckConfig()
    log = read_log(args.log)
    suggested = (pd.read_csv(args.suggested) if args.suggested.exists()
                 else pd.DataFrame(columns=["clip_id", "climb_start_s", "climb_end_s",
                                            "hand_moves", "fall_move"]))
    if suggested.empty:
        print(f"no {args.suggested}: run python -m boulder.ingest.autofill for comparisons")
    issues = find_issues(log, suggested, cfg)
    if args.clip:
        issues = [i for i in issues if i["clip_id"] == args.clip]
    if not args.no_media:
        for issue in issues:
            video = _raw_video(issue["clip_id"])
            if issue["times"] and video is not None:
                issue["sheet"], issue["video"] = make_media(
                    video, issue, args.out / issue["clip_id"], cfg)
    report = write_report(issues, args.out)
    kinds = pd.Series([i["kind"] for i in issues]).value_counts().to_dict()
    print(f"{len(issues)} issues {kinds} -> {report}")


if __name__ == "__main__":
    main()
