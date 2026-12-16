"""Suggest climb start, climb end and the fall move from pose keypoints.

Filling metadata/attempts.csv by hand means scrubbing every clip. This step
guesses the times from the pose instead, so you only check and fix them.

    python -m boulder.ingest.autofill                 # write metadata/attempts_suggested.csv
    python -m boulder.ingest.autofill --fill          # also fill BLANK cells in attempts.csv

How it guesses (tripod clips only: a moving camera moves the "floor"):
    floor        where the lower foot sits in the first seconds the climber is seen
    off ground   both feet more than `off_ground_tl` torso lengths above the floor
    climb        the longest off-ground stretch (short drops under `bridge_s` are bridged)
                 -> climb_start_s, climb_end_s
    hand move    wrist positions are smoothed (rolling median over `smooth_s`, since raw
                 pose points jitter); a wrist that settles (slower than `still_speed`
                 for `still_s`) at least `new_hold_tl` away from where that hand last
                 settled = one move
    fall_move    on a fall: moves completed during the climb + 1 (the move that failed)

--fill never overwrites a cell you typed; it only fills blanks, and adds a row for
clips that have none. Guessed rows say so in `notes`.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from boulder.ingest.attempts import LOG_PATH
from boulder.ingest.clip_name import parse_clip_name
from boulder.transforms.metrics import FOOT_POINT, _runs, _speed, _xy, to_wide

KEYPOINT_ROOT = Path("data/processed/keypoints")
SUGGESTED_PATH = Path("metadata/attempts_suggested.csv")
GUESS_NOTE = "autofill guess, check it"


@dataclass
class AutofillConfig:
    min_confidence: float = 0.5
    floor_window_s: float = 2.0    # floor = lower foot's median over the first seconds seen
    off_ground_tl: float = 0.3     # both feet this far above the floor = climbing
    bridge_s: float = 0.5          # off-ground gaps shorter than this are bridged
    min_climb_s: float = 2.0       # shorter off-ground stretches are not a climb
    still_speed: float = 0.5       # TL/s; a wrist slower than this is holding still
    still_s: float = 0.3           # it must stay still this long to count as on a hold
    new_hold_tl: float = 0.4       # a settle this far from the last one = a new hold
    smooth_s: float = 0.3          # wrist smoothing; without it jitter hides every settle
                                   # (6 tripod clips, 2026-12-16: falls gave 7 and 9 moves
                                   # vs 7 and 8 counted by eye; unsmoothed gave 0 to 5)


def _foot_y(wide: pd.DataFrame, side: str) -> np.ndarray:
    """Image y of a foot: the first foot point the model gave (toe, then ankle)."""
    for name in FOOT_POINT[side]:
        col = f"{name}_y"
        if col in wide.columns and wide[col].notna().any():
            return wide[col].to_numpy(dtype=float)
    return np.full(len(wide), np.nan)


def torso_length(wide: pd.DataFrame) -> float:
    """Median shoulder-midpoint to hip-midpoint distance, in pixels."""
    shoulders = (_xy(wide, "left_shoulder") + _xy(wide, "right_shoulder")) / 2
    hips = (_xy(wide, "left_hip") + _xy(wide, "right_hip")) / 2
    return float(np.nanmedian(np.linalg.norm(shoulders - hips, axis=1)))


def climb_window(wide: pd.DataFrame, cfg: AutofillConfig) -> tuple[float, float] | None:
    """(start_s, end_s) of the longest off-ground stretch, or None if there is none."""
    t_s = wide["timestamp_ms"].to_numpy(dtype=float) / 1000
    tl = torso_length(wide)
    lower_foot = np.fmax(_foot_y(wide, "left"), _foot_y(wide, "right"))  # y points down
    seen = np.flatnonzero(~np.isnan(lower_foot))
    if not np.isfinite(tl) or tl <= 0 or len(seen) == 0:
        return None
    first = t_s[seen[0]]
    early = seen[t_s[seen] <= first + cfg.floor_window_s]
    floor_y = float(np.nanmedian(lower_foot[early]))

    off = (floor_y - lower_foot) > cfg.off_ground_tl * tl  # NaN compares False
    runs = _runs(off)
    if not runs:
        return None
    merged = [list(runs[0])]
    for start, end in runs[1:]:
        if t_s[start] - t_s[merged[-1][1] - 1] < cfg.bridge_s:
            merged[-1][1] = end
        else:
            merged.append([start, end])
    start, end = max(merged, key=lambda r: t_s[r[1] - 1] - t_s[r[0]])
    if t_s[end - 1] - t_s[start] < cfg.min_climb_s:
        return None
    return round(float(t_s[start]), 1), round(float(t_s[end - 1]), 1)


def count_hand_moves(wide: pd.DataFrame, window: tuple[float, float],
                     cfg: AutofillConfig) -> int:
    """Hand moves inside the climb: each wrist settling on a new spot counts once.

    The first settle of each hand is its start hold and is not a move.
    """
    t_s = wide["timestamp_ms"].to_numpy(dtype=float) / 1000
    tl = torso_length(wide)
    inside = (t_s >= window[0]) & (t_s <= window[1])
    fps = (len(t_s) - 1) / (t_s[-1] - t_s[0]) if len(t_s) > 1 and t_s[-1] > t_s[0] else 30.0
    span = max(int(round(cfg.smooth_s * fps)), 1)
    moves = 0
    for side in ("left", "right"):
        raw = pd.DataFrame(_xy(wide, f"{side}_wrist"))
        xy = (raw.interpolate(limit=span, limit_area="inside")
                 .rolling(span, center=True, min_periods=1).median().to_numpy())
        speed = _speed(xy, t_s) / tl
        still = inside & (speed < cfg.still_speed)
        last = None
        for start, end in _runs(still):
            if t_s[end - 1] - t_s[start] < cfg.still_s:
                continue
            spot = np.nanmedian(xy[start:end], axis=0)
            if np.isnan(spot).any():
                continue
            if last is not None and np.linalg.norm(spot - last) / tl >= cfg.new_hold_tl:
                moves += 1
            last = spot
    return moves


def suggest(kp_path: Path, cfg: AutofillConfig) -> dict:
    """One suggestion row for one keypoint file."""
    keypoints = pd.read_parquet(kp_path)
    wide = to_wide(keypoints, cfg.min_confidence)
    info = parse_clip_name(kp_path.stem)
    row = {"clip_id": kp_path.stem, "climb_start_s": None, "climb_end_s": None,
           "hand_moves": None, "fall_move": None, "outcome": info.outcome}
    window = climb_window(wide, cfg)
    if window is None:
        return row
    moves = count_hand_moves(wide, window, cfg)
    row.update(climb_start_s=window[0], climb_end_s=window[1], hand_moves=moves)
    if info.outcome == "fell":
        row["fall_move"] = moves + 1
    return row


def fill_log(log_path: Path, suggestions: pd.DataFrame) -> list[str]:
    """Write guesses into blank cells of the log; add rows for clips missing from it."""
    with open(log_path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = list(reader.fieldnames or [])
    by_id = {parse_clip_name(r["file_name"]).canonical_id: r for r in rows}
    changes = []
    for s in suggestions.to_dict("records"):
        if s["climb_start_s"] is None or pd.isna(s["climb_start_s"]):
            continue
        row = by_id.get(s["clip_id"])
        if row is None:
            row = {c: "" for c in fields} | {"file_name": f"{s['clip_id']}.mov"}
            rows.append(row)
            by_id[s["clip_id"]] = row
        filled = []
        for col in ("climb_start_s", "climb_end_s", "fall_move"):
            value = s[col]
            if col in row and not row[col] and value is not None and not pd.isna(value):
                row[col] = str(int(value)) if col == "fall_move" else f"{value:g}"
                filled.append(col)
        if filled:
            note = row.get("notes", "")
            if GUESS_NOTE not in note:
                row["notes"] = f"{note}. {GUESS_NOTE}" if note else GUESS_NOTE
            changes.append(f"{s['clip_id']}: filled {', '.join(filled)}")
    with open(log_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return changes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="rtmpose-feet", help="keypoint model folder name")
    parser.add_argument("--camera", default="tripod",
                        help="camera folder; handheld guesses are unreliable")
    parser.add_argument("--keypoints", type=Path, default=KEYPOINT_ROOT)
    parser.add_argument("--out", type=Path, default=SUGGESTED_PATH)
    parser.add_argument("--log", type=Path, default=LOG_PATH)
    parser.add_argument("--fill", action="store_true",
                        help="also write guesses into blank cells of the attempts log")
    args = parser.parse_args()

    files = sorted(args.keypoints.glob(f"camera={args.camera}/model={args.model}/*.parquet"))
    if not files:
        parser.error(f"no keypoints for model={args.model}, camera={args.camera}: "
                     f"run python -m boulder.pose.run first")
    cfg = AutofillConfig()
    suggestions = pd.DataFrame([suggest(f, cfg) for f in files])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    suggestions.to_csv(args.out, index=False)
    print(suggestions.to_string(index=False))
    print(f"\nwrote {args.out}")
    if args.fill:
        for change in fill_log(args.log, suggestions):
            print("filled:", change)


if __name__ == "__main__":
    main()
