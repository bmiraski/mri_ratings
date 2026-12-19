"""In December the next slate is Army-Navy, then the bowls - never "week 1".

The feed numbers the postseason from week 1 again, so every page that picks the
upcoming week as the lowest unplayed ``week`` skipped Army-Navy (regular week 16)
for the bowls and called them week 1. They pick on ``cfbd.sequence`` blocks now,
the same numbering the weekly ratings use, and label the postseason block "Bowls".
"""

from __future__ import annotations

import datetime as dt
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from mri.betting import board, tracker
from mri.export import gamedaydata, site, sitedata, slate, slatearchive
from mri.ingest import cfbd

POWER = {"Alabama": 20.0, "Georgia": 18.0, "Ohio State": 25.0, "Michigan": 10.0, "Army": -2.0, "Navy": 1.0}
BOWLS = cfbd.POSTSEASON_LABEL


def december(*, army_navy_played: bool = False, bowl_played: bool = False) -> pd.DataFrame:
    """Title week played; Army-Navy (week 16) and two bowls (the feed's week 1) to come.

    Game 1 is a genuine week-1 game with the same home and away as the first bowl,
    so anything matching on teams and raw week alone would find the wrong one.
    """
    rows = [
        (1, 1, "regular", "Ohio State", "Alabama", True, "2026-09-05T19:30:00.000Z"),
        (1501, 15, "regular", "Georgia", "Alabama", True, "2026-12-05T21:00:00.000Z"),
        (1502, 15, "regular", "Michigan", "Ohio State", True, "2026-12-05T17:00:00.000Z"),
        (1601, 16, "regular", "Army", "Navy", army_navy_played, "2026-12-12T20:00:00.000Z"),
        (9001, 1, "postseason", "Ohio State", "Alabama", bowl_played, "2026-12-19T20:00:00.000Z"),
        (9002, 1, "postseason", "Michigan", "Georgia", False, "2026-12-31T17:00:00.000Z"),
    ]
    return pd.DataFrame([
        {"game_id": gid, "season": 2026, "week": week, "season_type": kind, "team1": away, "team2": home,
         "played": played, "pts1": 17.0 if played else None, "pts2": 24.0 if played else None,
         "win1": 0.0, "win2": 1.0 if played else 0.0, "neutral": kind == "postseason",
         "start_date": start, "start_time_tbd": False, "venue": None,
         "conf1": None, "conf2": None, "conference_game": False, "class1": "fbs", "class2": "fbs"}
        for gid, week, kind, away, home, played, start in rows
    ])


@pytest.fixture
def feed(monkeypatch):
    state = {"schedule": december()}

    def games(year, *, completed_only=True, **_):
        frame = state["schedule"].copy()
        return frame[frame["played"]].reset_index(drop=True) if completed_only else frame

    for module in (board, tracker, slate, sitedata, gamedaydata):
        monkeypatch.setattr(module.cfbd, "games", games)
    monkeypatch.setattr(board.lines_module, "preferred_lines", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(board, "_previous_season", lambda year: pd.Series(POWER))
    return state


RATINGS = SimpleNamespace(power=pd.Series(POWER), home_field=2.5)


# ---- the betting board and the forward log

def test_the_board_takes_army_navy_before_the_bowls(feed) -> None:
    card = board.build_board(2026, RATINGS)
    assert card["week"] == 16 and "label" not in card
    assert [(g["away"], g["home"]) for g in card["games"]] == [("Army", "Navy")]


def test_the_bowls_are_the_block_after_the_last_regular_week(feed) -> None:
    feed["schedule"] = december(army_navy_played=True)
    card = board.build_board(2026, RATINGS)
    assert card["week"] == 17 and card["label"] == BOWLS
    assert {g["home"] for g in card["games"]} == {"Alabama", "Georgia"}
    assert all(g["week"] == 17 and g["label"] == BOWLS for g in card["games"])


def test_a_bowl_pick_is_logged_against_the_bowl_not_the_week_1_game(feed, tmp_path) -> None:
    feed["schedule"] = december(army_navy_played=True)
    bowl = {"week": 17, "label": BOWLS, "home": "Alabama", "away": "Ohio State", "neutral": True,
            "predicted": -5.0, "market": -1.0, "marketOpen": -1.0, "edge": -4.0}
    path = tmp_path / "picks.json"
    tracker.update_log(2026, {"flagged": [bowl]}, path, now=dt.datetime(2026, 12, 14, tzinfo=dt.timezone.utc))
    pick = json.loads(path.read_text())["picks"][0]
    assert pick["game_id"] == 9001
    assert pick["week"] == 17 and pick["label"] == BOWLS


def test_regular_season_picks_still_match_on_the_feeds_week(feed) -> None:
    # Picks logged before the board used blocks carry the feed's week; for the
    # regular season it is the same number.
    schedule = december().set_index("game_id")
    assert tracker._game_id(schedule, {"week": 1, "home": "Alabama", "away": "Ohio State"}) == 1
    assert tracker._game_id(schedule, {"week": 16, "home": "Navy", "away": "Army"}) == 1601


# ---- the slate page

def slate_payload():
    teams = [{"team": t, "power": p, "rank": i + 1} for i, (t, p) in enumerate(sorted(POWER.items(), key=lambda x: -x[1]))]
    return {"teams": teams, "homeField": 2.5}


def weekly_through(block: int, power: dict) -> pd.DataFrame:
    return pd.DataFrame({"team": list(power), "power": list(power.values()), "week": block, "home_field": 2.0})


def test_the_slate_is_army_navy_not_week_1_of_the_bowls(feed) -> None:
    page = slate.build(2026, slate_payload(), {}, None, weekly_through(15, POWER))
    assert page["week"] == 16 and "label" not in page
    ids = {g["id"] for day in page["days"] for g in day["games"]} | {g["id"] for g in page["results"]}
    assert ids == {1601}


def test_the_bowl_slate_is_labelled_and_played_bowls_use_the_last_regular_ratings(feed) -> None:
    feed["schedule"] = december(army_navy_played=True, bowl_played=True)
    entering = {**POWER, "Alabama": 0.0, "Ohio State": 30.0}
    weekly = pd.concat([weekly_through(15, POWER), weekly_through(16, entering)])
    page = slate.build(2026, slate_payload(), {}, None, weekly)
    assert page["week"] == 17 and page["label"] == BOWLS
    # Neutral site, entering-the-bowls ratings: Alabama 0 against Ohio State 30. The played bowl stays in its day.
    assert page["results"] == []
    games = [g for day in page["days"] for g in day["games"]]
    assert [g["id"] for g in games] == [9001, 9002] and games[0]["predicted"] == -30.0


def test_the_weekly_slate_keeps_played_bowls_in_place_once_it_reaches_the_bowls(feed) -> None:
    feed["schedule"] = december(army_navy_played=True, bowl_played=True)
    entering = {**POWER, "Alabama": 0.0, "Ohio State": 30.0}
    weekly = pd.concat([weekly_through(15, POWER), weekly_through(16, entering)])
    page = slate.build(2026, slate_payload(), {}, None, weekly)
    assert page["label"] == BOWLS and page["results"] == []
    assert [g["id"] for day in page["days"] for g in day["games"]] == [9001, 9002]


def test_the_bowl_slate_is_available_before_army_navy_is_played(feed) -> None:
    # Army-Navy is the only game of the week, but the bowls are already on the schedule.
    weekly = weekly_through(15, POWER)
    page = slate.build_bowls(2026, slate_payload(), {}, None, weekly)
    assert page["week"] == 17 and page["label"] == BOWLS and page["postseason"] is True
    assert [g["id"] for day in page["days"] for g in day["games"]] == [9001, 9002]
    assert page["results"] == [] and page["games"] == 2
    # The weekly slate is untouched: still Army-Navy.
    assert slate.build(2026, slate_payload(), {}, None, weekly)["week"] == 16


def test_the_bowl_slate_keeps_going_as_games_are_played(feed) -> None:
    feed["schedule"] = december(bowl_played=True)
    # Army-Navy is still unplayed, so the last rated week is 15: that is what "entering the bowls" means.
    entering = {**POWER, "Alabama": 0.0, "Ohio State": 30.0}
    page = slate.build_bowls(2026, slate_payload(), {}, None, weekly_through(15, entering))
    # Played bowls stay in the day lists, in the standard layout, rather than moving to a condensed table.
    assert page["results"] == []
    games = [g for day in page["days"] for g in day["games"]]
    assert [g["id"] for g in games] == [9001, 9002]
    assert games[0]["played"] and games[0]["predicted"] == -30.0 and "result" in games[0]


def test_no_bowl_slate_without_a_postseason_game(feed) -> None:
    feed["schedule"] = december()[lambda f: f["season_type"] == "regular"]
    assert slate.build_bowls(2026, slate_payload(), {}, None, weekly_through(15, POWER)) is None


def test_the_bowls_page_is_linked_from_the_slate_page_not_the_header(feed) -> None:
    payload = {**slate_payload(), "season": 2026, "week": 15, "periodLabel": None, "sports": ["football"],
               "generated": "2026-12-09T12:00:00", "gamesRated": 900}
    for team in payload["teams"]:
        team.update(color="#123456", logo=None, abbreviation=team["team"][:3].upper())
    payload["bowls"] = slate.build_bowls(2026, payload, {}, None, weekly_through(15, POWER))
    payload["slate"] = slate.build(2026, payload, {}, None, weekly_through(15, POWER))
    html = site.slate_page(payload, bowls=True)
    assert "Bowl games slate" in html and 'data-key="2026-w17"' in html
    assert "Alabama" in html and "Georgia" in html
    assert "slate.json" not in html and "live.json" not in html      # no live polling on the postseason page
    weekly = site.slate_page(payload)
    assert 'href="bowls.html">Bowl games</a>' in weekly              # the Slate page links to it...
    assert 'href="bowls.html"' not in site.page("t", "", payload)    # ...and the header does not
    assert "Bowl games</a>" not in html                              # no self-link


# ---- bowl names and the playoff's championship stakes

TWELVE = ["Georgia", "Utah", "Notre Dame", "Wake Forest", "Texas", "Tennessee", "Miami (FL)", "BYU",
          "Indiana", "Texas Tech", "Iowa", "Boise State"]


def playoff_schedule(*, first_round_played: bool = False) -> pd.DataFrame:
    """The four first-round games (seeds 5-12, hosted by the higher seed) and one ordinary bowl."""
    frame = december(army_navy_played=True)
    frame = frame[frame["season_type"] == "regular"]
    pairs = [(5, 12, 401), (6, 11, 402), (7, 10, 403), (8, 9, 404)]
    rows = []
    for home, away, gid in pairs:
        rows.append({"game_id": gid, "season": 2026, "week": 1, "season_type": "postseason",
                     "team1": TWELVE[away - 1], "team2": TWELVE[home - 1], "played": first_round_played,
                     "pts1": 10.0 if first_round_played else None, "pts2": 20.0 if first_round_played else None,
                     "win1": 0.0, "win2": 1.0 if first_round_played else 0.0, "neutral": False,
                     "start_date": "2026-12-19T20:00:00.000Z", "start_time_tbd": False, "venue": None,
                     "conf1": None, "conf2": None, "conference_game": False, "class1": "fbs", "class2": "fbs",
                     "notes": "College Football Playoff First Round Game", "cfp_round": "first_round",
                     "cfp_slot": f"FR{gid - 400}", "home_seed": home, "away_seed": away})
    rows.append({**rows[0], "game_id": 405, "team1": "Army", "team2": "Navy", "notes": "Duke's Mayo Bowl", "neutral": True,
                 "cfp_round": None, "cfp_slot": None, "home_seed": None, "away_seed": None})
    return pd.concat([frame, pd.DataFrame(rows)], ignore_index=True)


def twelve_teams():
    power = {t: 30.0 - 2.0 * i for i, t in enumerate(TWELVE)}
    power.update(Army=-2.0, Navy=1.0)
    teams = [{"team": t, "power": p, "rank": i + 1} for i, (t, p) in enumerate(power.items())]
    sim = {"teams": {t: {"bye": 1.0 - 0.1 * i} for i, t in enumerate(TWELVE[:4])}}
    return {"teams": teams, "homeField": 2.5}, sim, power


def test_playoff_games_carry_a_bowl_name_seeds_and_title_stakes(feed) -> None:
    feed["schedule"] = playoff_schedule()
    payload, sim, power = twelve_teams()
    weekly = pd.DataFrame({"team": list(power), "power": list(power.values()), "week": 16, "home_field": 2.0})
    page = slate.build_bowls(2026, payload, {}, sim, weekly)
    games = {g["id"]: g for d in page["days"] for g in d["games"]}
    cfp = games[401]
    assert cfp["event"]["kind"] == "cfp" and cfp["event"]["label"] == "College Football Playoff \u00b7 First Round"
    assert cfp["seeds"] == {"home": 5, "away": 12}
    assert games[405]["event"] == {"kind": "bowl", "name": "Duke's Mayo Bowl", "round": None,
                                   "label": "Duke's Mayo Bowl", "detail": "Duke's Mayo Bowl"}
    assert "stake" not in games[405] and "seeds" not in games[405]            # an ordinary bowl moves no championship odds
    assert page["stakeKind"] == "title" and page["byesProjected"] == TWELVE[:4]
    stake = cfp["stake"]
    assert stake["ifLose"] == 0.0 and stake["ifWin"] > stake["now"] > 0       # a first-round loss ends the title chase


def test_a_quarterfinal_without_playoff_metadata_still_has_title_stakes(feed) -> None:
    """The feed lists a quarterfinal by its notes alone: no round, no seeds. Its bye team is read off the bracket."""
    from mri.ingest import cfbd

    notes = "College Football Playoff Quarterfinal at the Chick-fil-A Peach Bowl"
    assert cfbd._round_from_notes(notes) == "quarterfinal"
    assert cfbd._round_from_notes("College Football Playoff First Round Game") == "first_round"
    assert cfbd._round_from_notes("Duke's Mayo Bowl") is None

    schedule = playoff_schedule(first_round_played=True)
    quarter = {**schedule[schedule["game_id"] == 404].iloc[0].to_dict(), "game_id": 501, "team2": "Georgia",
               "team1": "BYU", "played": False, "pts1": None, "pts2": None, "win2": 0.0, "neutral": True,
               "notes": notes, "cfp_round": "quarterfinal", "cfp_slot": None, "home_seed": None, "away_seed": None,
               "start_date": "2027-01-01T21:00:00.000Z"}
    feed["schedule"] = pd.concat([schedule, pd.DataFrame([quarter])], ignore_index=True)
    payload, sim, power = twelve_teams()
    sim["teams"]["Wake Forest"]["bye"] = 2.0          # the projection would put another team in Georgia's seat
    weekly = pd.DataFrame({"team": list(power), "power": list(power.values()), "week": 16, "home_field": 2.0})
    page = slate.build_bowls(2026, payload, {}, sim, weekly)
    game = {g["id"]: g for d in page["days"] for g in d["games"]}[501]
    assert game["event"]["kind"] == "cfp" and game["event"]["label"].endswith("Chick-fil-A Peach Bowl")
    assert "Georgia" not in page["byesProjected"]
    stake = game["stake"]
    assert stake["ifLose"] == 0.0 and stake["ifWin"] > stake["now"] > 0


def test_bowl_games_show_an_edge_against_the_opening_line(feed, monkeypatch) -> None:
    feed["schedule"] = december(army_navy_played=True)
    lines = pd.DataFrame([
        {"game_id": 9001, "market": -1.0, "market_open": -2.0, "total": 50.0, "source": "dk"},      # model: Ohio State by 15
        {"game_id": 9002, "market": 3.0, "market_open": None, "total": None, "source": "dk"},       # no opener: the current line
    ])
    monkeypatch.setattr(slate.lines_module, "preferred_lines", lambda *a, **k: lines)
    page = slate.build_bowls(2026, slate_payload(), {}, None, weekly_through(16, POWER))
    games = {g["id"]: g for d in page["days"] for g in d["games"]}
    # The edge is the model's line less the opener, or less the current line when there is no opener.
    assert games[9001]["edge"] == round(games[9001]["predicted"] - -2.0, 1) and games[9001]["flagged"] is True
    assert games[9002]["edge"] == round(games[9002]["predicted"] - 3.0, 1)


def test_title_odds_add_up_and_a_win_never_hurts() -> None:
    from mri.sim import cfp

    power = {t: 30.0 - 2.0 * i for i, t in enumerate(TWELVE)}
    seeds = {i + 1: t for i, t in enumerate(TWELVE)}
    games = [(TWELVE[4], TWELVE[11]), (TWELVE[7], TWELVE[8])]
    now, stakes = cfp.title_odds(seeds, power, 2.5, 16.5, {}, games, sims=20000)
    assert abs(sum(now.values()) - 1.0) < 1e-9
    assert now["Georgia"] > now["Boise State"]
    for entry in stakes.values():
        for side in entry.values():
            assert side["ifWin"] >= side["ifLose"]
    # A result already in is held fixed: with Boise State out, its first-round opponent cannot lose.
    now_done, _ = cfp.title_odds(seeds, power, 2.5, 16.5, {frozenset(games[0]): TWELVE[4]}, [], sims=5000)
    assert now_done["Boise State"] == 0.0


def test_archived_finals_are_the_blocks_not_the_feeds_week(feed) -> None:
    schedule = december(army_navy_played=True, bowl_played=True)
    assert set(slatearchive.finals(schedule, 17)) == {9001}
    assert set(slatearchive.finals(schedule, 1)) == {1}


# ---- team pages

def test_a_bowl_comes_last_on_a_team_page_and_is_labelled(feed) -> None:
    feed["schedule"] = december(army_navy_played=True, bowl_played=True)
    payload = {"teams": [{"team": t, "power": p, "rank": 1} for t, p in POWER.items()], "homeField": 2.5}
    details = sitedata.team_details(2026, payload)
    played = details["Alabama"]["played"]
    assert [g["week"] for g in played] == [1, 15, 17]
    assert played[-1]["label"] == BOWLS and "label" not in played[0]
    assert [g["week"] for g in details["Georgia"]["upcoming"]] == [17]


# ---- College GameDay

def test_gameday_forecasts_only_the_regular_season(feed, monkeypatch) -> None:
    seen = {}

    def fake_forecast(teams, schedule, *, weeks, **_):
        seen.setdefault("schedules", []).append(schedule)
        seen.setdefault("weeks", []).append(list(weeks))
        return {"sims": 1, "weeks": {}, "teams": {}}

    model = {"armyNavy": None, "features": [], "coefficients": [], "weeks": [], "fitted": None, "otherRate": 0.0}
    monkeypatch.setattr(gamedaydata.forecast, "load_model", lambda: model)
    monkeypatch.setattr(gamedaydata.forecast, "forecast", fake_forecast)
    monkeypatch.setattr(gamedaydata.history, "load", lambda: {"announced2026": [
        {"week": 15, "date": "2026-12-05", "teams": ["Alabama", "Georgia"], "host": "Georgia"}]})
    monkeypatch.setattr(gamedaydata, "_context", lambda *a: {})

    page = gamedaydata.build(2026, {"teams": [{"team": t, "power": p, "conference": "X"} for t, p in POWER.items()],
                                    "homeField": 2.5, "week": 15})
    assert page is not None
    assert all((s["season_type"] == "regular").all() for s in seen["schedules"])
    # Week 15's announcement has been played through; with the bowls taken out,
    # week 1 is not "still open" and nothing is re-checked.
    assert len(seen["weeks"]) == 1


# ---- the pages' labels

def test_labelled_weeks_read_as_their_label() -> None:
    assert site.week_name({"week": 7}) == "Week 7"
    assert site.week_name({"week": 17, "label": BOWLS}) == "Bowls"
    assert site.week_cell({"week": 7}) == "7"
    assert site.week_cell({"week": 17, "label": BOWLS}) == "Bowls"
