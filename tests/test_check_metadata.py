"""Tests for the metadata double-check."""

import pandas as pd

from boulder.ingest.attempts import LOG_COLUMNS
from boulder.review.check_metadata import CheckConfig, find_issues, write_report

FELL = "2026-12-12_MainRec_Orange-V5-6_att01_fell_tripod"
SEND = "2026-12-12_MainRec_Yellow-V1-2_att01_send_tripod"


def _log(*rows: dict) -> pd.DataFrame:
    cols = LOG_COLUMNS + ["climber"]
    return pd.DataFrame([{c: r.get(c, "") for c in cols} for r in rows])


def _auto(*rows: dict) -> pd.DataFrame:
    base = {"climb_start_s": None, "climb_end_s": None, "hand_moves": None, "fall_move": None}
    return pd.DataFrame([{**base, **r} for r in rows])


def _kinds(issues):
    return {(i["clip_id"], i["field"], i["kind"]) for i in issues}


GOOD = {"wall_style": "vertical", "climber": "jacob"}


def test_clean_row_that_matches_autofill_has_no_issues():
    log = _log({"file_name": f"{SEND}.MOV", "climb_start_s": "2", "climb_end_s": "12", **GOOD})
    auto = _auto({"clip_id": SEND, "climb_start_s": 2.4, "climb_end_s": 11.5, "hand_moves": 6})
    assert find_issues(log, auto, CheckConfig()) == []


def test_times_far_from_autofill_are_flagged_with_both_moments():
    log = _log({"file_name": f"{SEND}.MOV", "climb_start_s": "2", "climb_end_s": "12", **GOOD})
    auto = _auto({"clip_id": SEND, "climb_start_s": 4.0, "climb_end_s": 12.2, "hand_moves": 6})
    issues = find_issues(log, auto, CheckConfig())
    assert _kinds(issues) == {(SEND, "climb_start_s", "disagree")}
    assert issues[0]["times"] == [2.0, 4.0]


def test_blanks_and_fall_move_are_flagged():
    log = _log({"file_name": f"{FELL}.MOV", "climb_start_s": "5", "climb_end_s": "30"})
    auto = _auto({"clip_id": FELL, "climb_start_s": 5, "climb_end_s": 30, "hand_moves": 8,
                  "fall_move": 9})
    kinds = _kinds(find_issues(log, auto, CheckConfig()))
    assert {(FELL, "wall_style", "blank"), (FELL, "climber", "blank"),
            (FELL, "fall_move", "blank")} <= kinds


def test_fall_move_disagreement_and_missing_guess():
    log = _log({"file_name": f"{FELL}.MOV", "climb_start_s": "5", "climb_end_s": "30",
                "fall_move": "9", **GOOD})
    kinds = _kinds(find_issues(log, _auto({"clip_id": FELL, "climb_start_s": 5,
                                           "climb_end_s": 30, "fall_move": 4}), CheckConfig()))
    assert (FELL, "fall_move", "disagree") in kinds
    kinds = _kinds(find_issues(log, _auto({"clip_id": FELL}), CheckConfig()))
    assert (FELL, "climb_start_s", "no guess") in kinds


def test_short_send_and_unchecked_guess_are_flagged():
    log = _log({"file_name": f"{SEND}.MOV", "climb_start_s": "2", "climb_end_s": "3.5",
                "notes": "Claude estimate from frames", **GOOD})
    auto = _auto({"clip_id": SEND, "climb_start_s": 2, "climb_end_s": 3.5, "hand_moves": 1})
    kinds = _kinds(find_issues(log, auto, CheckConfig()))
    assert {(SEND, "climb_end_s", "odd"), (SEND, "outcome", "odd"),
            (SEND, "notes", "unconfirmed")} <= kinds


def test_report_lists_most_serious_first(tmp_path):
    issues = [{"clip_id": SEND, "field": "notes", "kind": "unconfirmed", "logged": None,
               "auto": None, "times": [], "why": "a guess"},
              {"clip_id": FELL, "field": "climb_end_s", "kind": "disagree", "logged": 30.0,
               "auto": 27.5, "times": [30.0, 27.5], "why": "differ"}]
    text = write_report(issues, tmp_path).read_text()
    assert text.index("disagree") < text.index("unconfirmed")
    assert "0:30.0" in text and (tmp_path / "report.csv").exists()
