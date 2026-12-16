"""Tests for guessing climb times and moves from pose keypoints."""

import csv

import numpy as np
import pandas as pd

from boulder.ingest.autofill import (
    GUESS_NOTE,
    AutofillConfig,
    climb_window,
    count_hand_moves,
    fill_log,
)

FPS = 30
TL = 100.0  # torso length in pixels


def _wide(n_s: float, feet_y, left_wrist, right_wrist) -> pd.DataFrame:
    """A fake one-row-per-frame table: hips + shoulders fixed TL apart, feet and wrists given."""
    n = int(n_s * FPS)
    t = np.arange(n) / FPS
    df = pd.DataFrame({"frame_idx": np.arange(n), "timestamp_ms": (t * 1000).astype(int)})
    for side in ("left", "right"):
        df[f"{side}_shoulder_x"], df[f"{side}_shoulder_y"] = 500.0, 300.0
        df[f"{side}_hip_x"], df[f"{side}_hip_y"] = 500.0, 300.0 + TL
        df[f"{side}_ankle_x"] = 500.0
        df[f"{side}_ankle_y"] = [feet_y(x) for x in t]
    for side, path in (("left", left_wrist), ("right", right_wrist)):
        xy = np.array([path(x) for x in t])
        df[f"{side}_wrist_x"], df[f"{side}_wrist_y"] = xy[:, 0], xy[:, 1]
    return df


def _floor_then_climb(start: float, end: float):
    """Feet on the floor (y=1000), lifted 2 TL between start and end."""
    return lambda t: 1000.0 - 2 * TL if start <= t < end else 1000.0


def _hops(times, step=60.0):
    """A wrist that jumps up `step` px at each time in `times` and holds still between."""
    return lambda t: (400.0, 500.0 - step * sum(t >= h for h in times))


def test_climb_window_finds_leaving_and_returning_to_the_floor():
    wide = _wide(20, _floor_then_climb(5, 15), _hops([]), _hops([]))
    start, end = climb_window(wide, AutofillConfig())
    assert abs(start - 5) < 0.1 and abs(end - 15) < 0.1


def test_short_hop_is_not_a_climb():
    wide = _wide(10, _floor_then_climb(4, 5), _hops([]), _hops([]))
    assert climb_window(wide, AutofillConfig()) is None


def test_brief_foot_touch_is_bridged():
    feet = lambda t: 1000.0 if 9.0 <= t < 9.2 else _floor_then_climb(5, 15)(t)
    wide = _wide(20, feet, _hops([]), _hops([]))
    start, end = climb_window(wide, AutofillConfig())
    assert abs(start - 5) < 0.1 and abs(end - 15) < 0.1


def test_each_new_hold_counts_once():
    wide = _wide(20, _floor_then_climb(5, 15), _hops([7, 11]), _hops([9, 13]))
    assert count_hand_moves(wide, (5, 15), AutofillConfig()) == 4


def test_small_hand_shuffle_is_not_a_move():
    wide = _wide(20, _floor_then_climb(5, 15), _hops([8], step=10.0), _hops([]))
    assert count_hand_moves(wide, (5, 15), AutofillConfig()) == 0


def _write_log(path, rows):
    fields = ["file_name", "climb_start_s", "climb_end_s", "wall_style", "wall_sections",
              "fall_move", "notes", "climber"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows([{c: r.get(c, "") for c in fields} for r in rows])


def test_fill_keeps_typed_cells_and_fills_blanks(tmp_path):
    log = tmp_path / "attempts.csv"
    clip = "2026-12-12_MainRec_Orange-V5-6_att01_fell_tripod"
    _write_log(log, [{"file_name": f"{clip}.MOV", "climb_start_s": "5", "notes": "mine"}])
    s = pd.DataFrame([{"clip_id": clip, "climb_start_s": 4.2, "climb_end_s": 30.1,
                       "hand_moves": 8, "fall_move": 9, "outcome": "fell"}])
    fill_log(log, s)
    row = list(csv.DictReader(open(log)))[0]
    assert row["climb_start_s"] == "5"          # typed value kept
    assert row["climb_end_s"] == "30.1" and row["fall_move"] == "9"
    assert row["notes"] == f"mine. {GUESS_NOTE}"


def test_fill_adds_missing_clip(tmp_path):
    log = tmp_path / "attempts.csv"
    _write_log(log, [])
    clip = "2026-12-12_MainRec_Yellow-V1-2_att01_send_tripod"
    s = pd.DataFrame([{"clip_id": clip, "climb_start_s": 2.0, "climb_end_s": 12.0,
                       "hand_moves": 5, "fall_move": None, "outcome": "send"}])
    fill_log(log, s)
    rows = list(csv.DictReader(open(log)))
    assert rows[0]["file_name"] == f"{clip}.mov" and rows[0]["fall_move"] == ""
