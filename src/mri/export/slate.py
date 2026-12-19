"""The week's slate: every game, what the model makes of it, and what rides on it.

For each game: kickoff, the model's line and win probability, the market's number
beside it, whether the disagreement is large enough for the board to flag, and
how much the result moves each team's playoff chance - the last of those comes
straight from the season simulation, which can say what a Saturday game does to
a team's December.

Games already played this week are shown with their result and the model's
pre-week call, so the page is a record as the week goes on and not just a
preview. The model's number for a played game is the one it had *entering the
week*, not the current rating, which has already learned from the result.
"""

from __future__ import annotations

import datetime as dt
import re

import numpy as np
import pandas as pd
from scipy.stats import norm

from ..betting import board as board_module
from ..betting import lines as lines_module
from ..ingest import cfbd, registry
from ..ratings import mri2, priors
from ..sim import cfp

SIGMA = board_module.SIGMA
# The slate page highlights the games with the most playoff consequence: at most
# WATCH of them, and only those that move a team's chance by KEY_SWING or more, so
# a quiet week highlights fewer games rather than padding the list with small ones.
# (The betting board keeps its own edge threshold; this page no longer shows it.)
WATCH = 10
KEY_SWING = 0.05

try:
    from zoneinfo import ZoneInfo
    EASTERN = ZoneInfo("America/New_York")
except Exception:  # noqa: BLE001 - a runner without tz data still gets a page
    EASTERN = dt.timezone(dt.timedelta(hours=-4))


def _eastern(iso: str | None) -> dt.datetime | None:
    if not iso:
        return None
    return pd.Timestamp(iso).to_pydatetime().astimezone(EASTERN)


def _canonical(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    for column in ("team1", "team2"):
        frame[column] = [registry.resolve(n, n) for n in frame[column]]
    return frame


def _swing(entry: dict | None) -> dict | None:
    """The side of the game with more to lose, as its own small record."""
    if not entry:
        return None
    best = None
    for side in ("home", "away"):
        odds = entry.get(side)
        if not odds:
            continue
        swing = odds["ifWin"] - odds["ifLose"]
        if best is None or swing > best["swing"]:
            best = {"side": side, "ifWin": odds["ifWin"], "ifLose": odds["ifLose"], "swing": swing}
    return best


def _stake(entry: dict | None, home: str, away: str, sim: dict | None) -> dict | None:
    """The team with more riding on a game: its playoff chance if it loses and if it wins, and where it stands now.

    The current chance is what makes the other two readable. "20% -> 60%" looks like a team swinging between
    two extremes; "42% now, 20% in a loss, 60% in a win" shows it is in the middle of that range.
    """
    best = _swing(entry)
    if not best:
        return None
    team = home if best["side"] == "home" else away
    out = {**{k: (round(float(v), 4) if k != "side" else v) for k, v in best.items()}, "team": team}
    now = ((sim or {}).get("teams") or {}).get(team, {}).get("playoff")
    if now is not None:
        out["now"] = round(float(now), 4)
    return out


def _event(game) -> dict | None:
    """A postseason game's name, in the shape the basketball slate gives its tournament games.

    A playoff game is named for its round ("College Football Playoff - First Round") and the bowl-named
    rounds keep their bowl's name; every other bowl is "kind": "bowl". None for a regular-season game.
    """
    if getattr(game, "season_type", "regular") == "regular":
        return None
    notes = (getattr(game, "notes", None) or "").strip()
    if pd.notna(getattr(game, "cfp_round", None)) and getattr(game, "cfp_round", None):
        rounds = {"first_round": "First Round", "quarterfinal": "Quarterfinal", "semifinal": "Semifinal",
                  "championship": "National Championship"}
        round_name = rounds.get(game.cfp_round, str(game.cfp_round).replace("_", " ").title())
        named = re.search(r"\bat the (.+)$", notes or "")           # "... Quarterfinal at the Peach Bowl"
        bowl = named.group(1) if named else (notes if notes and "Playoff" not in notes else None)
        label = " \u00b7 ".join(x for x in ("College Football Playoff", round_name, bowl) if x)
        return {"kind": "cfp", "name": notes or "College Football Playoff", "round": round_name, "label": label,
                "detail": " \u00b7 ".join(x for x in (round_name, bowl) if x)}
    if not notes:
        return None
    return {"kind": "bowl", "name": notes, "round": None, "label": notes, "detail": notes}


def _playoff_field(games: pd.DataFrame, sim: dict | None) -> tuple[dict[int, str], list[str]] | None:
    """Seeds 1-12 for the playoff bracket: what the feed has given, and where it has not, the likeliest byes.

    Games in the feed carry their teams' seeds, but the first-round byes (1-4) appear only once the
    quarterfinals are scheduled. Until then they are filled from the season simulation's bye chances, and
    the second value lists the projected ones, in seed order. None when the field cannot be completed at all.
    """
    seeds: dict[int, str] = {}
    for g in games.itertuples():
        for seed, team in ((getattr(g, "home_seed", None), g.team2), (getattr(g, "away_seed", None), g.team1)):
            if pd.notna(seed) and seed:
                seeds[int(seed)] = team
    # A quarterfinal carries no seeds, but its bracket slot gives away the bye team: 1 meets the 8/9 winner,
    # 4 the 5/12, 3 the 6/11, 2 the 7/10. The first-round winner is already seeded, so the other side is the bye.
    slots = {pair: bye for bye, pair in cfp.QUARTERS}
    for g in games.itertuples():
        if getattr(g, "cfp_round", None) != "quarterfinal":
            continue
        for winner, bye_team in ((g.team2, g.team1), (g.team1, g.team2)):
            number = next((n for n, t in seeds.items() if t == winner), None)
            bye = next((b for pair, b in slots.items() if number in pair), None)
            if bye and bye not in seeds and bye_team not in seeds.values():
                seeds[bye] = bye_team
                break
    missing = [n for n in range(1, 13) if n not in seeds]
    if not missing:
        return seeds, []
    teams = (sim or {}).get("teams") or {}
    likely = sorted((t for t in teams if t not in seeds.values()), key=lambda t: -teams[t].get("bye", 0))
    if len(likely) < len(missing):
        return None
    filled = dict(zip(missing, likely))
    return {**seeds, **filled}, [filled[n] for n in missing]


def _title_stakes(schedule: pd.DataFrame, power: dict[str, float], home_field: float, sim: dict | None):
    """``(stakes by (home, away), title chance by team, projected byes)`` for the playoff's games still to come."""
    playoff = schedule[schedule["cfp_round"].notna()] if "cfp_round" in schedule.columns else schedule.iloc[0:0]
    if playoff.empty:
        return {}, {}, []
    field = _playoff_field(playoff, sim)
    if not field or any(t not in power for t in field[0].values()):
        return {}, {}, []
    seeds, projected = field
    played = {frozenset((g.team1, g.team2)): (g.team2 if g.pts2 > g.pts1 else g.team1)
              for g in playoff.itertuples() if g.played}
    ahead = [(g.team2, g.team1) for g in playoff.itertuples() if not g.played]
    now, stakes = cfp.title_odds(seeds, power, home_field, SIGMA, played, ahead)
    return stakes, now, projected


def _title_stake(entry: dict | None, home: str, away: str, now: dict[str, float]) -> dict | None:
    best = _swing(entry)
    if not best:
        return None
    team = home if best["side"] == "home" else away
    return {**{k: (round(float(v), 4) if k != "side" else v) for k, v in best.items()}, "team": team,
            "now": round(float(now.get(team, 0.0)), 4)}


def build_bowls(year: int, payload: dict, board: dict, sim: dict | None, weekly: pd.DataFrame, *,
                now: dt.datetime | None = None) -> dict | None:
    """The whole postseason as one slate: every bowl and playoff game the feed lists, played or not.

    Unlike the weekly slate, which moves on once its games are done, this one stays put for the rest of the
    season. Rebuilt on every refresh, it picks up playoff rounds as the feed schedules them and turns each
    game into a result, with the model's pre-bowl call beside it, as it is played. None until the feed lists
    a postseason game.
    """
    return build(year, payload, board, sim, weekly, now=now, postseason=True)


def build(year: int, payload: dict, board: dict, sim: dict | None, weekly: pd.DataFrame, *,
          now: dt.datetime | None = None, postseason: bool = False) -> dict | None:
    schedule = _canonical(cfbd.games(year, completed_only=False))
    # A chronological block, the weekly ratings' numbering: the feed restarts the
    # postseason at week 1, so the lowest raw week would skip Army-Navy for the bowls.
    schedule["block"] = cfbd.sequence(schedule)
    if postseason:
        # The bowls and the playoff are one block whether or not any of it has been played.
        bowls = schedule[schedule["season_type"] != "regular"]
        if bowls.empty:
            return None
        week = int(bowls["block"].min())
    else:
        unplayed = schedule[~schedule["played"]]
        if unplayed.empty:
            return None
        week = int(unplayed["block"].min())
    games = schedule[schedule["block"] == week].copy()
    is_post = bool((games["season_type"] != "regular").any())
    label = cfbd.POSTSEASON_LABEL if is_post else None

    teams = {t["team"]: t for t in payload["teams"]}
    power = {n: float(t["power"]) for n, t in teams.items()}
    replacement = min(power.values()) - 8.0
    home_field = float(payload["homeField"])

    # What the model thought entering the week, for games that are over.
    # The postseason slate is built before the last regular week is rated (Army-Navy is still ahead), so
    # for it "entering" means the latest rating there is, not necessarily the week before.
    earlier = weekly[weekly["week"] < week]
    entering_week = int(earlier["week"].max()) if postseason and not earlier.empty else week - 1
    if week > 1 and not weekly[weekly["week"] == entering_week].empty:
        entering = weekly[weekly["week"] == entering_week]
        prior_power = entering.set_index("team")["power"].to_dict()
        prior_hf = float(entering["home_field"].iloc[0])
    else:
        previous = board_module._previous_season(year)
        every = sorted(set(schedule["team1"]) | set(schedule["team2"]))
        prior_power = priors.for_season(year, previous, every, list(teams)).to_dict()
        prior_hf = mri2.DEFAULT_HOME_FIELD_PRIOR

    book = lines_module.preferred_lines(year)
    book = book.drop_duplicates("game_id").set_index("game_id") if not book.empty else pd.DataFrame()
    flagged = {(g["home"], g["away"]) for g in board.get("flagged", [])}
    board_rows = {(g["home"], g["away"]): g for g in board.get("games", [])}
    leverage = (sim or {}).get("leverage", {})
    title_stakes, title_now, byes_projected = {}, {}, []
    if is_post:
        # The field is set: no game moves a team's playoff chance, only the playoff's own games its title chance.
        leverage = {}
        title_stakes, title_now, byes_projected = _title_stakes(schedule, power, home_field, sim)

    rows, fcs_rows = [], []
    for game in games.itertuples():
        home, away = game.team2, game.team1
        if home not in teams and away not in teams:
            continue
        both = home in teams and away in teams
        when = _eastern(game.start_date)
        tbd = bool(getattr(game, "start_time_tbd", False))

        if game.played:
            rating = lambda t: float(prior_power.get(t, replacement))          # noqa: E731
            edge_home = 0.0 if game.neutral else prior_hf
        else:
            rating = lambda t: float(power.get(t, replacement))                # noqa: E731
            edge_home = 0.0 if game.neutral else home_field
        predicted = rating(home) - rating(away) + edge_home

        entry = {
            "id": int(game.game_id), "week": week,
            "date": when.strftime("%Y-%m-%d") if when else None,
            "dateLabel": when.strftime("%a, %b %-d") if when else "Date to be set",
            "time": "TBD" if tbd or not when else when.strftime("%-I:%M %p").replace(" ", "\u202f") + " ET",
            "sort": when.strftime("%H%M") if when and not tbd else "9999",
            "home": home, "away": away, "neutral": bool(game.neutral),
            "predicted": round(predicted, 1),
            "homeWinProbability": round(float(norm.cdf(predicted / SIGMA)), 3),
            "played": bool(game.played),
        }
        bowl = _event(game)
        if bowl:
            entry["event"] = bowl
            if bowl["kind"] == "cfp" and pd.notna(getattr(game, "home_seed", None)):
                entry["seeds"] = {"home": int(game.home_seed), "away": int(game.away_seed)}
        if not both:
            fcs_rows.append(entry)
            continue

        line = book.loc[game.game_id] if isinstance(book, pd.DataFrame) and game.game_id in book.index else None
        if line is not None:
            entry["market"] = round(float(line["market"]), 1) if pd.notna(line["market"]) else None
            entry["open"] = round(float(line["market_open"]), 1) if pd.notna(line.get("market_open")) else None
            entry["total"] = float(line["total"]) if pd.notna(line.get("total")) else None
        if not game.played:
            row = board_rows.get((home, away))
            if row and row.get("edge") is not None:
                entry["edge"] = row["edge"]
                entry["flagged"] = (home, away) in flagged
            elif is_post and entry.get("market") is not None:
                # The betting board prices only the weekly slate's block, so the postseason's edge is worked out here
                # the board's way: the model's line less the opening number (the current one if there is no opener),
                # positive when the model likes the home side more.
                reference = entry["open"] if entry.get("open") is not None else entry["market"]
                entry["edge"] = round(predicted - reference, 1)
                entry["flagged"] = abs(entry["edge"]) >= board_module.MIN_EDGE_TO_SHOW
            stake = (_title_stake(title_stakes.get((home, away)), home, away, title_now) if is_post
                     else _stake(leverage.get(str(int(game.game_id))), home, away, sim))
            if stake:
                entry["stake"] = stake
        else:
            actual = float(game.pts2 - game.pts1)
            entry["result"] = {
                "homeScore": int(game.pts2), "awayScore": int(game.pts1),
                "modelCorrect": bool(np.sign(predicted) == np.sign(actual)),
                "modelError": round(abs(predicted - actual), 1),
                "marketError": round(abs(entry["market"] - actual), 1) if entry.get("market") is not None else None,
            }
        rows.append(entry)

    upcoming = [g for g in rows if not g["played"]]
    done = [g for g in rows if g["played"]]

    def order(g):
        rank = lambda t: teams[t]["rank"] if t in teams else 999            # noqa: E731
        return (g["date"] or "9999", g["sort"], min(rank(g["home"]), rank(g["away"])))

    upcoming.sort(key=order)
    done.sort(key=order)
    fcs_rows.sort(key=order)

    watch = sorted(
        (g for g in upcoming if g.get("stake") and g["stake"]["swing"] >= KEY_SWING),
        key=lambda g: -g["stake"]["swing"],
    )[:WATCH]

    # The postseason slate keeps every game in its day, played or not, so the bowls stay in the standard
    # layout all season; the weekly slate moves finished games to the condensed results table.
    # The weekly slate does the same once it has reached the bowls: it is the same block.
    listed = sorted(upcoming + done, key=order) if is_post else upcoming
    days: list[dict] = []
    for g in listed:
        if not days or days[-1]["date"] != g["date"]:
            days.append({"date": g["date"], "label": g["dateLabel"], "games": []})
        days[-1]["games"].append(g)

    return {
        "season": year,
        "week": week,
        **({"label": label} if label else {}),
        **({"postseason": True} if postseason else {}),
        **({"stakeKind": "title"} if is_post else {}),
        **({"byesProjected": byes_projected} if byes_projected else {}),
        "days": days,
        "results": [] if is_post else done,
        "fcs": fcs_rows,
        "watch": [g["id"] for g in watch],
        "flagged": sum(bool(g.get("flagged")) for g in upcoming),
        "games": len(rows) + len(fcs_rows),
    }
