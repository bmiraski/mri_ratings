from mri.export import cfpcheck


def _pred():
    teams = {n: {"playoff": p, "bye": b, "quarterfinal": 0.5, "semifinal": 0.3, "final": 0.2, "title": 0.1}
             for n, p, b in [("A", 1.0, 0.9), ("B", 0.9, 0.5), ("C", 0.6, 0.1), ("D", 0.1, 0.0), ("E", 0.0, 0.0)]}
    return {"season": 2026, "frozen": "2026-12-06", "week": 14, "sims": 10, "fieldSize": 2, "teams": teams}


def test_field_hits_and_misses():
    actual = {"revealed": "x", "source": "s", "games": [],
              "field": [{"seed": 1, "team": "A"}, {"seed": 2, "team": "D"}]}
    g = cfpcheck.grade(_pred(), actual)
    assert g["fieldHits"] == 1
    assert [m["team"] for m in g["missed"]] == ["B"]
    assert [m["team"] for m in g["surprises"]] == ["D"]


def test_game_results_advance_teams():
    actual = {"revealed": "x", "source": "s",
              "field": [{"seed": 1, "team": "A"}, {"seed": 5, "team": "B"}, {"seed": 12, "team": "C"}],
              "games": [{"round": "first", "winner": "B", "loser": "C"},
                        {"round": "quarterfinal", "winner": "A", "loser": "B"}]}
    rows = {r["team"]: r for r in cfpcheck.grade(_pred(), actual)["rows"]}
    assert rows["A"]["stage"] == 2 and not rows["A"]["out"]
    assert rows["B"]["stage"] == 1 and rows["B"]["out"]
    assert rows["C"]["out"]
