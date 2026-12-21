"""Championship odds from the College Football Playoff bracket as it stands.

Once the field is set, a playoff game cannot change who is in the playoff; it changes who wins the title.
This plays the 12-team bracket forward from the real seeds - first-round games hosted by the higher seed,
everything after at neutral sites, results already in held fixed - and reads off each team's title chance
now, and with a win or a loss in any game still to come.

The bracket is the season simulation's: 1 meets the 8/9 winner, 4 the 5/12, 3 the 6/11, 2 the 7/10, and
semifinals pair 1's quarter with 4's and 3's with 2's.
"""

from __future__ import annotations

import numpy as np

SIMS = 40000
MIN_SIDE = 30                # a game too lopsided to say what the other result would do gets no entry

FIRST_ROUND = ((5, 12), (6, 11), (7, 10), (8, 9))
QUARTERS = ((1, (8, 9)), (4, (5, 12)), (3, (6, 11)), (2, (7, 10)))


def _bracket(seeds, power, home_field, sigma, played, sims, seed):
    """Play the whole bracket ``sims`` times.

    Returns the team index and, for each round, an array of the teams that won a game in it (one row per game):
    ``first`` (the four first-round winners), ``quarter``, ``semi`` and ``title``, then every match played.
    """
    rng = np.random.default_rng(seed)
    names = [seeds[i] for i in range(1, 13)]
    index = {name: i for i, name in enumerate(names)}
    strength = np.array([power[n] for n in names], dtype=float)
    known = {tuple(sorted((index[a], index[b]))): index[w] for pair, w in played.items()
             for a, b in [tuple(pair)] if a in index and b in index and w in index}
    matches: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def play(a, b, hosted):
        margin = strength[a] - strength[b] + (home_field if hosted else 0.0) + rng.standard_normal(sims) * sigma
        winner = np.where(margin > 0, a, b)
        for (x, y), won in known.items():
            winner = np.where(((a == x) & (b == y)) | ((a == y) & (b == x)), won, winner)
        matches.append((a, b, winner))
        return winner

    full = lambda seed_number: np.full(sims, seed_number - 1)           # noqa: E731
    first = {pair: play(full(pair[0]), full(pair[1]), True) for pair in FIRST_ROUND}
    quarter = [play(full(bye), first[pair], False) for bye, pair in QUARTERS]
    semi = [play(quarter[0], quarter[1], False), play(quarter[2], quarter[3], False)]
    title = play(semi[0], semi[1], False)
    return index, list(first.values()), quarter, semi, title, matches


def reach_odds(seeds: dict[int, str], power: dict[str, float], home_field: float, sigma: float,
               played: dict[frozenset, str], *, sims: int = SIMS, seed: int = 0) -> dict[str, dict[str, float]]:
    """Each team's chance to reach each round - quarterfinal, semifinal, title game - and to win the title.

    ``played`` maps a finished game's pair of teams to its winner; those results are held fixed.
    A bye team reaches the quarterfinal with certainty.
    """
    index, first, quarter, semi, title, _ = _bracket(seeds, power, home_field, sigma, played, sims, seed)
    reach = {}
    for name, i in index.items():
        qf = np.ones(sims, bool) if i < 4 else np.any([w == i for w in first], axis=0)
        reach[name] = {"quarterfinal": float(qf.mean()),
                       "semifinal": float(np.any([w == i for w in quarter], axis=0).mean()),
                       "final": float(np.any([w == i for w in semi], axis=0).mean()),
                       "title": float((title == i).mean())}
    return reach


def title_odds(seeds: dict[int, str], power: dict[str, float], home_field: float, sigma: float,
               played: dict[frozenset, str], games: list[tuple[str, str]], *, sims: int = SIMS, seed: int = 0):
    """``(now, stakes)``.

    ``seeds`` maps seed 1-12 to a team; ``played`` maps a finished game's pair of teams to its winner;
    ``games`` lists the (home, away) of the games still to come. ``now`` is each team's title chance and
    ``stakes`` maps each of ``games`` to ``{"home": {"ifWin", "ifLose"}, "away": {...}}`` - a side is left
    out when either result is too rare among the runs to estimate.
    """
    index, _, _, _, title, matches = _bracket(seeds, power, home_field, sigma, played, sims, seed)

    now = {n: float((title == i).mean()) for n, i in index.items()}
    stakes = {}
    for home, away in games:
        if home not in index or away not in index:
            continue
        h, a = index[home], index[away]
        entry = {}
        for a_arr, b_arr, won in matches:
            meet = ((a_arr == h) & (b_arr == a)) | ((a_arr == a) & (b_arr == h))
            home_won = meet & (won == h)
            home_lost = meet & (won == a)
            if home_won.sum() < MIN_SIDE or home_lost.sum() < MIN_SIDE:
                continue
            entry = {"home": {"ifWin": float((title[home_won] == h).mean()), "ifLose": float((title[home_lost] == h).mean())},
                     "away": {"ifWin": float((title[home_lost] == a).mean()), "ifLose": float((title[home_won] == a).mean())}}
            break
        if entry:
            stakes[(home, away)] = entry
    return now, stakes
