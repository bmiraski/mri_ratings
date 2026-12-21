"""Championship odds while the College Football Playoff is being played.

Once the committee has set the field, the season simulation has nothing left to decide about who is in. This
plays the real 12-team bracket forward from the real seeds, holding every finished game fixed, and reports each
team's chance to reach each remaining round and to win the title. It is re-run on every refresh, so the page
keeps pace with the playoff.

Like the season simulation's history, the odds are remembered: each time another game has been played the
resulting odds are saved, and a state that is over is never recomputed. The change column therefore compares
what the page said after the last game with what it says now, not what today's ratings would have said then.
The first comparison point is the frozen pre-bracket projection, which is the only thing that was said before
the first round, and the page labels it as that.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from scipy.stats import norm

from ..betting import board as board_module
from ..ingest import cfbd
from ..sim import cfp
from . import slate

ROUND_ORDER = ["first_round", "quarterfinal", "semifinal", "championship"]
ROUND_NAME = {"first_round": "First Round", "quarterfinal": "Quarterfinal", "semifinal": "Semifinal",
              "championship": "National Championship"}
SIGMA = board_module.SIGMA


def _games(frame: pd.DataFrame, power: dict[str, float], home_field: float) -> list[dict]:
    """The playoff's games in bracket order, with the model's win chance for each unplayed one."""
    out = []
    for g in frame.itertuples():
        home, away = g.team2, g.team1
        neutral = bool(g.neutral)
        row = {"round": g.cfp_round, "roundName": ROUND_NAME.get(g.cfp_round, str(g.cfp_round)),
               "home": home, "away": away, "neutral": neutral, "played": bool(g.played)}
        if g.played:
            row.update(homeScore=int(g.pts2), awayScore=int(g.pts1),
                       winner=home if g.pts2 > g.pts1 else away, loser=away if g.pts2 > g.pts1 else home)
        elif home in power and away in power:
            margin = power[home] - power[away] + (0.0 if neutral else home_field)
            row["homeWinProbability"] = round(float(norm.cdf(margin / SIGMA)), 3)
        out.append(row)
    out.sort(key=lambda r: (ROUND_ORDER.index(r["round"]) if r["round"] in ROUND_ORDER else 9, not r["played"]))
    return out


def _status(team: str, games: list[dict]) -> dict:
    lost = next((g for g in games if g["played"] and g["loser"] == team), None)
    if lost:
        return {"state": "out", "detail": f"Lost to {lost['winner']} in the {lost['roundName'].lower()}"}
    title = next((g for g in games if g["played"] and g["round"] == "championship" and g["winner"] == team), None)
    if title:
        return {"state": "champion", "detail": "National champion"}
    nxt = next((g for g in games if not g["played"] and team in (g["home"], g["away"])), None)
    if nxt:
        other = nxt["away"] if nxt["home"] == team else nxt["home"]
        return {"state": "alive", "detail": f"Next: {nxt['roundName'].lower()} vs {other}"}
    return {"state": "alive", "detail": "Awaiting opponent"}


def compute(seeds: dict[int, str], games: list[dict], power: dict[str, float], home_field: float) -> dict:
    """Odds for each seeded team from the bracket and the finished games."""
    played = {frozenset((g["home"], g["away"])): g["winner"] for g in games if g["played"]}
    reach = cfp.reach_odds(seeds, power, home_field, SIGMA, played)
    teams = {}
    for seed, team in seeds.items():
        teams[team] = {"seed": seed, **{k: round(v, 4) for k, v in reach[team].items()}, **_status(team, games)}
    return teams


def build(year: int, payload: dict, history_path: Path, data_dir: Path) -> dict | None:
    """The playoff section's data, or None until there is a bracket and at least one playoff game on the calendar."""
    schedule = slate._canonical(cfbd.games(year, completed_only=False))
    if "cfp_round" not in schedule.columns:
        return None
    frame = schedule[schedule["cfp_round"].notna()]
    if frame.empty:
        return None

    power = {t["team"]: float(t["power"]) for t in payload["teams"]}
    home_field = float(payload["homeField"])

    actual_path = data_dir / f"cfp_{year}_actual.json"
    seeds = None
    if actual_path.exists():
        field = json.loads(actual_path.read_text())["field"]
        seeds = {int(f["seed"]): f["team"] for f in field}
    if not seeds or len(seeds) != 12:
        found = slate._playoff_field(frame, payload.get("sim"))
        seeds = found[0] if found and not found[1] else None
    if not seeds or any(t not in power for t in seeds.values()):
        return None

    games = _games(frame, power, home_field)
    done = [g for g in games if g["played"]]
    teams = compute(seeds, games, power, home_field)

    history = _load(history_path, year)
    history["states"][str(len(done))] = {
        "games": len(done), "played": [f"{g['winner']} def. {g['loser']}" for g in done],
        "teams": {t: [v["quarterfinal"], v["semifinal"], v["final"], v["title"]] for t, v in teams.items()}}
    _save(history_path, history)

    # What the page said last: the nearest earlier state, else the frozen pre-bracket projection.
    earlier = [int(k) for k in history["states"] if int(k) < len(done)]
    if earlier:
        last = history["states"][str(max(earlier))]
        before = {t: v[3] for t, v in last["teams"].items()}
        before_label = f"after {last['games']} playoff game{'s' if last['games'] != 1 else ''}"
    else:
        before, before_label = _frozen(data_dir, year), "the frozen pre-bracket projection"
    for t, v in teams.items():
        prior = before.get(t) if before else None
        v["titleChange"] = round(v["title"] - prior, 4) if prior is not None else None

    return {
        "season": year,
        "seeds": {str(k): v for k, v in sorted(seeds.items())},
        "teams": teams,
        "games": games,
        "gamesPlayed": len(done),
        "gamesLeft": len(games) - len(done),
        "complete": any(g["round"] == "championship" and g["played"] for g in games),
        "comparedTo": before_label,
        "trail": _trail(history),
        "sims": cfp.SIMS,
    }


def _trail(history: dict) -> list[dict]:
    """Title odds after each recorded game count, with the games that were new at each."""
    rows, seen = [], set()
    for key in sorted(history["states"], key=int):
        s = history["states"][key]
        rows.append({"games": s["games"], "after": [g for g in s["played"] if g not in seen],
                     "title": {t: v[3] for t, v in s["teams"].items()}})
        seen |= set(s["played"])
    return rows


def _frozen(data_dir: Path, year: int) -> dict[str, float] | None:
    path = data_dir / f"cfp_{year}_prediction.json"
    if not path.exists():
        return None
    return {t: v["title"] for t, v in json.loads(path.read_text())["teams"].items()}


def _load(path: Path, year: int) -> dict:
    if path.exists():
        data = json.loads(path.read_text())
        if data.get("season") == year:
            return data
    return {"season": year, "states": {}}


def _save(path: Path, history: dict) -> None:
    text = json.dumps(history, sort_keys=True, separators=(",", ":"))
    if not path.exists() or path.read_text() != text:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
