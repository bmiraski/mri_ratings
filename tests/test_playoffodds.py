import numpy as np

from mri.export import playoffodds
from mri.sim import cfp

SEEDS = {i: f"T{i}" for i in range(1, 13)}
POWER = {f"T{i}": 30.0 - 2 * i for i in range(1, 13)}


def test_reach_odds_are_consistent():
    r = cfp.reach_odds(SEEDS, POWER, 2.5, 15.5, {}, sims=4000)
    assert all(r[f"T{i}"]["quarterfinal"] == 1.0 for i in range(1, 5))
    assert abs(sum(v["title"] for v in r.values()) - 1.0) < 1e-9
    assert abs(sum(v["final"] for v in r.values()) - 2.0) < 1e-9
    assert abs(sum(v["semifinal"] for v in r.values()) - 4.0) < 1e-9


def test_finished_games_are_held_fixed():
    played = {frozenset(("T5", "T12")): "T12", frozenset(("T1", "T9")): "T9"}
    r = cfp.reach_odds(SEEDS, POWER, 2.5, 15.5, played, sims=2000)
    assert r["T5"]["quarterfinal"] == 0.0 and r["T12"]["quarterfinal"] == 1.0


def test_status_and_compute():
    games = [{"round": "first_round", "roundName": "First Round", "home": "T5", "away": "T12", "neutral": False,
              "played": True, "winner": "T5", "loser": "T12"},
             {"round": "quarterfinal", "roundName": "Quarterfinal", "home": "T4", "away": "T5", "neutral": True,
              "played": False}]
    teams = playoffodds.compute(SEEDS, games, POWER, 2.5)
    assert teams["T12"]["state"] == "out" and teams["T12"]["title"] == 0.0
    assert teams["T5"]["state"] == "alive" and "T4" in teams["T5"]["detail"]
