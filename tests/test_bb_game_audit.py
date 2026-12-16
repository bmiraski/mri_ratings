"""The month-end game audit must catch a game that goes missing, and stay quiet when none does."""
import datetime as dt

import pandas as pd

from mri.ratings import bb_game_audit as audit


def feed(*rows) -> pd.DataFrame:
    cols = ["game_id", "start_date", "status", "away", "home", "away_pts", "home_pts", "final"]
    return pd.DataFrame(rows, columns=cols)


A = (1, "2026-12-01T00:00:00Z", "final", "Duke", "Kansas", 70, 75, True)
B = (2, "2026-12-02T00:00:00Z", "final", "Ohio State", "Purdue", 60, 61, True)


def test_a_game_in_the_feed_but_not_the_fit_is_an_error() -> None:
    found = audit.fit_vs_feed(feed(A, B), {1})
    assert [f["level"] for f in found] == ["error"] and "1 final game" in found[0]["text"]


def test_a_matching_fit_is_clean() -> None:
    assert audit.fit_vs_feed(feed(A, B), {1, 2}) == []


def test_a_game_the_cache_never_saw_is_an_error() -> None:
    found = audit.compare_to_live(feed(A), feed(A, B))
    assert found and found[0]["level"] == "error"


def test_a_game_that_became_final_is_an_error() -> None:
    unplayed = (2, B[1], "scheduled", "Ohio State", "Purdue", 0, 0, False)
    found = audit.compare_to_live(feed(A, unplayed), feed(A, B))
    assert any(f["level"] == "error" and "unplayed in the cache" in f["text"] for f in found)


def test_identical_feeds_compare_clean() -> None:
    assert audit.compare_to_live(feed(A, B), feed(A, B)) == []


def test_the_same_matchup_twice_in_a_day_is_an_error() -> None:
    twin = (3, A[1], "final", "Kansas", "Duke", 75, 70, True)
    assert audit.duplicates(feed(A, twin))[0]["level"] == "error"
    assert audit.duplicates(feed(A, B)) == []


def test_an_overdue_game_between_d1_teams_is_an_error_and_a_postponement_is_not() -> None:
    late = (4, "2026-12-01T00:00:00Z", "scheduled", "Duke", "Kansas", 0, 0, False)
    postponed = (5, "2026-12-01T00:00:00Z", "postponed", "Ohio State", "Purdue", 0, 0, False)
    today = dt.date(2026, 12, 16)
    assert [f["level"] for f in audit.overdue(feed(late), today, 2027)] == ["error"]
    assert [f["level"] for f in audit.overdue(feed(postponed), today, 2027)] == ["warn"]
    recent = (6, "2026-12-15T00:00:00Z", "scheduled", "Duke", "Kansas", 0, 0, False)
    assert audit.overdue(feed(recent), today, 2027) == []


def test_published_count_must_match_the_fit() -> None:
    fitted = pd.DataFrame({"team1": ["Duke", "Ohio State"], "team2": ["Kansas", "Purdue"]})
    teams = [{"team": t, "wins": w, "losses": l} for t, w, l in
             [("Duke", 0, 1), ("Kansas", 1, 0), ("Ohio State", 0, 1), ("Purdue", 1, 0)]]
    assert audit.published_vs_fit({"gamesRated": 2, "teams": teams}, fitted, 2027) == []
    assert audit.published_vs_fit({"gamesRated": 3, "teams": teams}, fitted, 2027)[0]["level"] == "error"
