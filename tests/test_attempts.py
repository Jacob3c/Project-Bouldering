"""Tests for joining the hand-written attempts log onto the manifest."""

import pandas as pd
import pytest

from boulder.ingest.attempts import (
    LOG_COLUMNS,
    START_MOVE,
    build_clips,
    clean_log,
    parse_fall_move,
    parse_seconds,
    read_climbers,
    read_log,
)

SEND = "2026-01-19_ABP_Orange-V3_att01_send_handheld"
FELL = "2026-11-08_SouthSide_Orange-V5-6_att02_fell_tripod"


def _log(*rows: dict) -> pd.DataFrame:
    """Build a log table; any column not given is blank, like an empty CSV cell."""
    return pd.DataFrame([{c: r.get(c, "") for c in LOG_COLUMNS} for r in rows])


def _manifest(*clip_ids: str) -> pd.DataFrame:
    return pd.DataFrame({"clip_id": list(clip_ids), "fps": [30.0] * len(clip_ids)})


def test_styles_and_sections_are_normalized():
    clean, issues = clean_log(_log({"file_name": f"{SEND}.MOV", "wall_style": "Steep",
                                    "wall_sections": "vert > steep>SLAB"}))
    assert issues == []
    row = clean.iloc[0]
    assert row["wall_style"] == "overhang"
    assert row["wall_sections"] == "vertical>overhang>slab"


def test_messy_file_name_matches_canonical_id():
    clean, _ = clean_log(_log({"file_name": "2026-1-19_abp_orange-v3_att1_send_handheld.mov"}))
    assert clean["clip_id"].tolist() == [SEND]


def test_blank_cells_become_missing_values():
    clean, issues = clean_log(_log({"file_name": f"{SEND}.MOV"}))
    assert issues == []
    row = clean.iloc[0]
    assert row["wall_style"] is None and row["notes"] is None
    assert pd.isna(row["fall_move"])


def test_unknown_style_is_kept_and_reported():
    clean, issues = clean_log(_log({"file_name": f"{SEND}.MOV", "wall_style": "cave-ish"}))
    assert clean.iloc[0]["wall_style"] == "cave-ish"
    assert any("unknown wall style 'cave-ish'" in i for i in issues)


def test_fall_move_rules():
    clean, issues = clean_log(_log({"file_name": f"{FELL}.mp4", "fall_move": "4"}))
    assert issues == [] and clean.iloc[0]["fall_move"] == 4

    _, issues = clean_log(_log({"file_name": f"{FELL}.mp4", "fall_move": "four"}))
    assert any("whole number" in i for i in issues)

    _, issues = clean_log(_log({"file_name": f"{SEND}.MOV", "fall_move": "3"}))
    assert any("is a send" in i for i in issues)


def test_bad_file_name_and_duplicates_are_reported():
    clean, issues = clean_log(_log({"file_name": "random.mp4"},
                                   {"file_name": f"{SEND}.MOV", "notes": "first"},
                                   {"file_name": f"{SEND}.MOV", "notes": "second"}))
    assert any("line 2: cannot read file name" in i for i in issues)
    assert any("more than once" in i for i in issues)
    assert clean["notes"].tolist() == ["first"]


def test_left_join_keeps_every_clip_and_flags_unmatched_rows():
    other = "2026-09-12_Stone_CO_Purple-V3_att01_send_handheld"
    clips, issues = build_clips(
        _manifest(SEND, other),
        _log({"file_name": f"{SEND}.MOV", "wall_style": "slab"},
             {"file_name": f"{FELL}.mp4", "wall_style": "roof"}),
    )
    assert clips["clip_id"].tolist() == [SEND, other]          # every ingested clip, in order
    assert clips["wall_style"].tolist()[0] == "slab"
    assert pd.isna(clips["wall_style"].tolist()[1])            # no log row -> blank
    assert any(f"{FELL} is in the log but was never ingested" in i for i in issues)


def test_read_log_requires_all_columns(tmp_path):
    path = tmp_path / "attempts.csv"
    path.write_text("file_name,wall_style\nx.mp4,slab\n")
    with pytest.raises(ValueError, match="missing columns"):
        read_log(path)


def test_read_log_keeps_blank_cells_as_text(tmp_path):
    path = tmp_path / "attempts.csv"
    path.write_text(",".join(LOG_COLUMNS) + "\n" + f" {SEND}.MOV " + "," * 6 + " \n")
    log = read_log(path)
    assert log.iloc[0].tolist() == [f"{SEND}.MOV"] + [""] * 7  # 6 log columns + the optional climber column


def test_real_log_file_parses_cleanly():
    """metadata/attempts.csv in the repo must always be readable and issue-free."""
    _, issues = clean_log(read_log())
    assert issues == []


def test_parse_fall_move_accepts_start():
    for raw in ["start", "Start", " START ", "0"]:
        assert parse_fall_move(raw) == START_MOVE == 0
    assert parse_fall_move("4") == 4
    assert parse_fall_move("four") is None
    assert parse_fall_move("-1") is None


def test_fall_on_start_is_stored_as_zero():
    clean, issues = clean_log(_log({"file_name": f"{FELL}.mp4", "fall_move": "start"}))
    assert issues == []
    assert clean.iloc[0]["fall_move"] == 0
    assert str(clean["fall_move"].dtype) == "Int64"  # column stays numeric


def test_start_on_a_send_is_still_reported():
    _, issues = clean_log(_log({"file_name": f"{SEND}.MOV", "fall_move": "start"}))
    assert any("is a send" in i for i in issues)


# --- climb window ---

def test_parse_seconds_formats():
    assert parse_seconds("4.2") == 4.2
    assert parse_seconds("0:38") == 38.0
    assert parse_seconds("1:05.5") == 65.5
    for bad in ["abc", "-3", "1:75", "1:2:3", "nan", "inf", ""]:
        assert parse_seconds(bad) is None, bad


def test_climb_window_is_parsed_and_stored_as_seconds():
    clean, issues = clean_log(_log({"file_name": f"{SEND}.MOV",
                                    "climb_start_s": "4.2", "climb_end_s": "0:36.8"}))
    assert issues == []
    row = clean.iloc[0]
    assert (row["climb_start_s"], row["climb_end_s"]) == (4.2, 36.8)
    assert str(clean["climb_end_s"].dtype) == "float64"


def test_blank_climb_window_is_allowed():
    clean, issues = clean_log(_log({"file_name": f"{SEND}.MOV"}))
    assert issues == [] and clean["climb_start_s"].isna().all()


def test_bad_climb_times_are_reported():
    _, issues = clean_log(_log({"file_name": f"{SEND}.MOV", "climb_start_s": "soon"}))
    assert any("climb_start_s must be seconds" in i for i in issues)

    _, issues = clean_log(_log({"file_name": f"{SEND}.MOV",
                                "climb_start_s": "30", "climb_end_s": "0:10"}))
    assert any("must be before climb_end_s" in i for i in issues)


def test_climb_end_after_clip_end_is_reported():
    manifest = _manifest(SEND).assign(duration_s=40.0)
    ok, issues = build_clips(manifest, _log({"file_name": f"{SEND}.MOV", "climb_end_s": "40.3"}))
    assert issues == []                                   # within the 0.5 s slack
    _, issues = build_clips(manifest, _log({"file_name": f"{SEND}.MOV", "climb_end_s": "0:45"}))
    assert any("after the end of the clip (40.0 s)" in i for i in issues)


def test_climber_column_is_optional_and_lower_cased(tmp_path):
    path = tmp_path / "attempts.csv"
    path.write_text("file_name,climb_start_s,climb_end_s,wall_style,wall_sections,fall_move,notes\n"
                    f"{SEND}.MOV,,,,,,\n")
    log = read_log(path)
    assert log["climber"].tolist() == [""]
    clean, _ = clean_log(pd.DataFrame([{**{c: "" for c in LOG_COLUMNS},
                                        "file_name": f"{SEND}.MOV", "climber": " Jacob "}]))
    assert clean.iloc[0]["climber"] == "jacob"


def test_climbers_are_joined_with_ape_index(tmp_path):
    path = tmp_path / "climbers.csv"
    path.write_text("climber,height_cm,arm_span_cm,weight_kg,level,notes\n"
                    "Jacob,175,180,70,V5,\n")
    climbers = read_climbers(path)
    log = pd.DataFrame([{**{c: "" for c in LOG_COLUMNS}, "file_name": f"{SEND}.MOV",
                         "climber": "jacob"},
                        {**{c: "" for c in LOG_COLUMNS}, "file_name": f"{FELL}.mp4",
                         "climber": "c9"}])
    clips, issues = build_clips(_manifest(SEND, FELL), log, climbers)
    row = clips.set_index("clip_id").loc[SEND]
    assert row["height_cm"] == 175 and row["ape_index_cm"] == 5
    assert any("climber 'c9'" in i for i in issues)


def test_missing_climbers_file_is_empty(tmp_path):
    assert read_climbers(tmp_path / "nope.csv").empty
