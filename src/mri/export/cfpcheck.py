"""Playoff report card: the frozen pre-reveal projection set beside the real bracket.

The projection is a snapshot (``site/data/cfp_<year>_prediction.json``) taken from the season simulation
before the committee revealed the field, and never regenerated; the bracket is
``site/data/cfp_<year>_actual.json``. Grading is therefore against what the page said at the time, not
what today's ratings would say. As playoff games are played, add them to ``games`` in the actual
file and each team's "reached" columns resolve.
"""

from __future__ import annotations

import json
from pathlib import Path

ROUNDS = ["quarterfinal", "semifinal", "final", "title"]
# Round a team has reached by winning a game in the given round.
_REACHED = {"first": 0, "quarterfinal": 1, "semifinal": 2, "final": 3}


def load(data_dir: Path, year: int) -> dict | None:
    pred, act = data_dir / f"cfp_{year}_prediction.json", data_dir / f"cfp_{year}_actual.json"
    if not (pred.exists() and act.exists()):
        return None
    return grade(json.loads(pred.read_text()), json.loads(act.read_text()))


def _progress(actual: dict) -> dict[str, dict]:
    """How far each field team got, from the games played so far.

    ``reached`` is the number of rounds survived (a bye counts as one for the first round), and
    ``out`` is True once the team has lost. Quarterfinal presence is known from seeding alone.
    """
    state = {f["team"]: {"stage": 0 if f["seed"] > 4 else 1, "out": False} for f in actual["field"]}
    order = ["first", "quarterfinal", "semifinal", "final"]
    for g in sorted(actual.get("games", []), key=lambda g: order.index(g["round"])):
        win, lose = state.get(g["winner"]), state.get(g["loser"])
        if win is not None:
            win["stage"] = max(win["stage"], order.index(g["round"]) + 1)
        if lose is not None:
            lose["out"] = True
    return state


def grade(pred: dict, actual: dict) -> dict:
    teams = pred["teams"]
    seed = {f["team"]: f["seed"] for f in actual["field"]}
    n = pred["fieldSize"]

    # The field and the byes: our twelve likeliest, and our four likeliest byes.
    ours = sorted(teams, key=lambda t: -teams[t]["playoff"])[:n]
    ours_bye = sorted(teams, key=lambda t: -teams[t]["bye"])[:4]
    real_bye = {t for t, s in seed.items() if s <= 4}

    hit = [t for t in ours if t in seed]
    missed = [t for t in ours if t not in seed]          # we had them in, committee did not
    surprise = [t for t in seed if t not in ours]        # committee had them in, we did not

    # Brier over every team, against knowing nothing but the base rate.
    outcomes = {t: 1.0 if t in seed else 0.0 for t in teams}
    brier = sum((teams[t]["playoff"] - outcomes[t]) ** 2 for t in teams) / len(teams)
    base = n / len(teams)
    base_brier = sum((base - outcomes[t]) ** 2 for t in teams) / len(teams)
    bye_brier = sum((teams[t]["bye"] - (1.0 if t in real_bye else 0.0)) ** 2 for t in teams) / len(teams)

    progress = _progress(actual)
    rows = []
    for f in actual["field"]:
        t, p = f["team"], teams.get(f["team"], {})
        rows.append({
            "seed": f["seed"], "team": t, "bid": f.get("bid"),
            "playoff": p.get("playoff"), "bye": p.get("bye"),
            "quarterfinal": p.get("quarterfinal"), "semifinal": p.get("semifinal"),
            "final": p.get("final"), "title": p.get("title"),
            "predictedIn": t in ours, "hadBye": f["seed"] <= 4, "predictedBye": t in ours_bye,
            "stage": progress[t]["stage"], "out": progress[t]["out"],
        })
    near = sorted((t for t in teams if t not in seed), key=lambda t: -teams[t]["playoff"])[:5]
    return {
        "season": pred["season"], "frozen": pred["frozen"], "week": pred["week"], "sims": pred["sims"],
        "revealed": actual["revealed"], "source": actual["source"], "lastIn": actual.get("lastIn"),
        "fieldHits": len(hit), "fieldSize": n, "missed": [{"team": t, "playoff": teams[t]["playoff"]} for t in missed],
        "surprises": [{"team": t, "seed": seed[t], "playoff": teams[t]["playoff"]} for t in surprise],
        "byeHits": len(set(ours_bye) & real_bye), "byeMisses": sorted(set(ours_bye) - real_bye),
        "byeSurprises": sorted(real_bye - set(ours_bye)),
        "brier": round(brier, 4), "baseBrier": round(base_brier, 4), "byeBrier": round(bye_brier, 4),
        "expectedHits": round(sum(teams[t]["playoff"] for t in seed), 2),
        "rows": rows, "nearMiss": [{"team": t, "playoff": teams[t]["playoff"]} for t in near],
        "gamesPlayed": len(actual.get("games", [])),
    }
