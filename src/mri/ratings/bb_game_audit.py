"""Month-end audit: is every basketball game of the season in the ratings?

Five things can lose a game between the schedule feed and a published rating,
and each is checked separately so a failure says which one it was:

1. *The cache is stale.* A month window is cached once it closes, so a game that
   was postponed out of one window and played inside another, or finalised late,
   is not seen until something forces a refresh. ``compare_to_live`` re-reads
   every window from the API and diffs it with what the build has been using.
2. *The feed has a hole.* A game the feed still calls "scheduled" days after its
   tip-off was never recorded as played. ``overdue`` lists them.
3. *The windows miss a date.* Games are fetched a month at a time from
   1 November; ``outside_windows`` asks the feed for the weeks around that span.
4. *The fit drops a game.* ``fit_vs_feed`` compares the game ids that went into
   the final fit with every final game in the feed.
5. *The published page disagrees with the fit.* ``published_vs_fit`` compares
   ``gamesRated`` and the sum of team records with what the fit consumed.

Each returns a list of findings (dicts with ``level`` and ``text``); ``level`` is
``"error"`` for a game that is demonstrably missing or doubled, ``"warn"`` for
something to look at. ``run`` strings them together and ``render`` writes the
report. Pure functions over frames wherever possible so the logic is testable
without the API.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

from ..ingest import bb_registry as registry, cbbd, cfbd

# A game this many days past its start date and still unplayed is overdue; postponed and cancelled
# games are expected to stay unplayed and are only counted.
OVERDUE_DAYS = 2
# How far past the season's windows to look for games the windows would never have asked for.
SPILL_DAYS = 45


def finding(level: str, text: str) -> dict:
    return {"level": level, "text": text}


def raw_games(season: int, *, refresh: bool = False) -> pd.DataFrame:
    """Every row the feed holds for the season, played or not, one per game id."""
    rows, seen = [], set()
    for start, end in cbbd._windows(season):
        for game in cbbd.request("/games", season=season, startDateRange=start, endDateRange=end, refresh=refresh):
            if game["id"] in seen:
                continue
            seen.add(game["id"])
            rows.append(
                {
                    "game_id": game["id"],
                    "start_date": game.get("startDate"),
                    "status": (game.get("status") or "").lower(),
                    "away": game["awayTeam"],
                    "home": game["homeTeam"],
                    "away_pts": game.get("awayPoints"),
                    "home_pts": game.get("homePoints"),
                    "final": cbbd._is_final(game),
                }
            )
    return pd.DataFrame(rows)


def compare_to_live(cached: pd.DataFrame, live: pd.DataFrame) -> list[dict]:
    """Games the live feed has that the cache did not, or has changed."""
    out = []
    cached_ids, live_ids = set(cached["game_id"]), set(live["game_id"])
    new = live[~live["game_id"].isin(cached_ids)]
    played = new[new["final"]]
    if len(played):
        out.append(finding("error", f"{len(played)} played game(s) in the live feed were not in the cache the ratings "
                                    f"were built from: {_sample(played)}"))
    if len(new) - len(played):
        out.append(finding("warn", f"{len(new) - len(played)} unplayed game(s) are new to the feed since the cache was read"))
    gone = cached[~cached["game_id"].isin(live_ids)]
    if len(gone):
        out.append(finding("warn", f"{len(gone)} cached game(s) no longer appear in the live feed: {_sample(gone)}"))

    both = cached.merge(live, on="game_id", suffixes=("_c", "_l"))
    flipped = both[both["final_l"] & ~both["final_c"]]
    if len(flipped):
        out.append(finding("error", f"{len(flipped)} game(s) are final in the live feed but unplayed in the cache: "
                                    f"{_sample(flipped, '_l')}"))
    rescored = both[both["final_c"] & both["final_l"]
                    & ((both["home_pts_c"] != both["home_pts_l"]) | (both["away_pts_c"] != both["away_pts_l"]))]
    if len(rescored):
        out.append(finding("warn", f"{len(rescored)} final game(s) were re-scored since the cache was read: "
                                   f"{_sample(rescored, '_l')}"))
    unplayed_now = both[both["final_c"] & ~both["final_l"]]
    if len(unplayed_now):
        out.append(finding("warn", f"{len(unplayed_now)} game(s) rated as final are no longer final in the live feed: "
                                   f"{_sample(unplayed_now, '_l')}"))
    return out


def overdue(raw: pd.DataFrame, today: dt.date, season: int) -> list[dict]:
    """Games past their start date that the feed never recorded as played."""
    cutoff = pd.Timestamp(today - dt.timedelta(days=OVERDUE_DAYS), tz="UTC")
    start = pd.to_datetime(raw["start_date"], format="ISO8601", utc=True)
    late = raw[~raw["final"] & (start < cutoff)]
    out = []
    stuck = late[late["status"].isin(["scheduled", "in progress", "live", ""])]
    # A game against a non-Division I school is one the feed often never scores, and it moves no ranking
    # much: it is listed, not failed. A game between two D1 teams that never got a result is an error.
    both_d1 = [registry.is_d1(a, season=season) and registry.is_d1(h, season=season)
               for a, h in zip(stuck["away"], stuck["home"])]
    hard, soft = stuck[both_d1], stuck[[not b for b in both_d1]]
    if len(hard):
        out.append(finding("error", f"{len(hard)} Division I game(s) are more than {OVERDUE_DAYS} days past tip-off and "
                                    f"still unplayed: {_sample(hard)}"))
    if len(soft):
        out.append(finding("warn", f"{len(soft)} game(s) against a non-Division I school are more than {OVERDUE_DAYS} "
                                   f"days past tip-off with no result in the feed: {_sample(soft)}"))
    called_off = late[late["status"].isin(["postponed", "cancelled", "canceled"])]
    if len(called_off):
        out.append(finding("warn", f"{len(called_off)} postponed or cancelled game(s) are not in the ratings, as expected "
                                   f"(check none was replayed): {_sample(called_off)}"))
    return out


def duplicates(raw: pd.DataFrame) -> list[dict]:
    """The same two teams on the same day under two ids: a game counted twice."""
    played = raw[raw["final"]].copy()
    played["day"] = pd.to_datetime(played["start_date"], format="ISO8601", utc=True).dt.strftime("%Y-%m-%d")
    played["pair"] = [" / ".join(sorted(p)) for p in zip(played["away"], played["home"])]
    dup = played[played.duplicated(["day", "pair"], keep=False)]
    if dup.empty:
        return []
    return [finding("error", f"{len(dup) // 2 or 1} matchup(s) appear twice on one day, which would count a game twice: "
                             f"{_sample(dup.drop_duplicates(['day', 'pair']))}")]


def fit_vs_feed(raw: pd.DataFrame, fitted_ids: set) -> list[dict]:
    """Every final game in the feed must be a row of the final fit, and nothing else."""
    final_ids = set(raw.loc[raw["final"], "game_id"])
    missing, extra = final_ids - fitted_ids, fitted_ids - final_ids
    out = []
    if missing:
        sample = raw[raw["game_id"].isin(missing)]
        out.append(finding("error", f"{len(missing)} final game(s) in the feed were not fitted: {_sample(sample)}"))
    if extra:
        out.append(finding("error", f"{len(extra)} fitted game id(s) are not final games in the feed: {sorted(extra)[:5]}"))
    return out


def published_vs_fit(payload: dict, fitted: pd.DataFrame, season: int) -> list[dict]:
    """The page's game count and team records against the games the fit consumed."""
    out = []
    if payload.get("gamesRated") != len(fitted):
        out.append(finding("error", f"published gamesRated is {payload.get('gamesRated')} but the fit consumed {len(fitted)}"))
    teams = {t["team"] for t in payload["teams"]}
    sides = sum(1 for col in ("team1", "team2") for t in fitted[col] if t in teams)
    decisions = sum(t["wins"] + t["losses"] for t in payload["teams"])
    if decisions != sides:
        out.append(finding("error", f"published team records add up to {decisions} results but the fitted games give "
                                    f"{sides} for the same teams"))
    return out


def team_counts(payload: dict, fitted: pd.DataFrame, today: dt.date, season: int) -> list[dict]:
    """Division I teams with no game, and opponents that are not Division I."""
    played = set(fitted["team1"]) | set(fitted["team2"])
    field = sorted(set(registry.teams(season)))
    idle = [t for t in field if t not in played]
    out = []
    # Early in the season a handful of teams have not yet tipped off; by December none should be idle.
    if idle and today >= dt.date(season - 1, 12, 1):
        out.append(finding("warn", f"{len(idle)} Division I team(s) have no rated game: {', '.join(idle[:12])}"))
    unmatched = sorted({t for col in ("team1", "team2") for t in fitted[col] if not registry.is_d1(t, season=season)})
    return out + [finding("info", f"{len(unmatched)} non-Division I opponents appear in rated games (counted, never ranked)")]


def outside_windows(season: int) -> list[dict]:
    """Games the feed holds just before the first window and just after the last."""
    windows = cbbd._windows(season)
    first = dt.date.fromisoformat(windows[0][0])
    last = dt.date.fromisoformat(windows[-1][1])
    spans = [((first - dt.timedelta(days=SPILL_DAYS)).isoformat(), first.isoformat()),
             (last.isoformat(), (last + dt.timedelta(days=SPILL_DAYS)).isoformat())]
    out = []
    for start, end in spans:
        payload = cbbd.request("/games", season=season, startDateRange=start, endDateRange=end, refresh=True)
        played = [g for g in payload if cbbd._is_final(g)]
        if played:
            out.append(finding("error", f"{len(played)} played game(s) dated {start}..{end} fall outside the fetched windows"))
    return out


def monthly_counts(raw: pd.DataFrame) -> pd.DataFrame:
    """Final and unplayed games by month, the table the report keeps from month to month."""
    month = pd.to_datetime(raw["start_date"], format="ISO8601", utc=True).dt.strftime("%Y-%m")
    return (raw.assign(month=month, played=raw["final"])
            .groupby("month")["played"].agg(played="sum", total="count")
            .assign(unplayed=lambda f: f["total"] - f["played"]).reset_index())


def have_key() -> bool:
    try:
        cfbd._api_key()
        return True
    except cfbd.CfbdError:
        return False


def run(season: int, payload_path: Path, today: dt.date | None = None, *, live: bool | None = None) -> dict:
    """Run every check for one season and return the findings and the figures behind them."""
    from ..export import bb_sitedata

    today = today or dt.date.today()
    live = have_key() if live is None else live
    findings: list[dict] = []

    cached = raw_games(season)
    raw = cached
    if live:
        raw = raw_games(season, refresh=True)
        findings += compare_to_live(cached, raw)
        findings += outside_windows(season)
    else:
        findings.append(finding("warn", "no API key: the live feed was not re-read, so a stale cache cannot be ruled out"))

    findings += overdue(raw, today, season)
    findings += duplicates(raw)

    sink: dict = {}
    bb_sitedata.weekly_ratings(season, sink=sink)
    fitted = sink["final"][1]
    findings += fit_vs_feed(raw, set(fitted["game_id"]))

    payload = json.loads(payload_path.read_text())
    if payload.get("season") == season:
        findings += published_vs_fit(payload, fitted, season)
        findings += team_counts(payload, fitted, today, season)
    else:
        findings.append(finding("warn", f"published ratings are for season {payload.get('season')}, not {season}; "
                                        f"the page comparison was skipped"))

    return {
        "season": season, "today": today, "live": live, "findings": findings,
        "feed_final": int(raw["final"].sum()), "feed_total": len(raw), "fitted": len(fitted),
        "published": payload.get("gamesRated"), "months": monthly_counts(raw),
    }


def render(result: dict) -> str:
    errors = [f for f in result["findings"] if f["level"] == "error"]
    warns = [f for f in result["findings"] if f["level"] == "warn"]
    infos = [f for f in result["findings"] if f["level"] == "info"]
    verdict = "FAIL" if errors else ("PASS with warnings" if warns else "PASS")
    lines = [
        f"# Basketball game audit: {cbbd_label(result['season'])}, as of {result['today']}",
        "",
        f"**{verdict}.** {result['feed_final']} played games in the feed, {result['fitted']} in the final fit, "
        f"{result['published']} published as rated. Live feed re-read: {'yes' if result['live'] else 'no'}.",
        "",
    ]
    for title, items in (("Errors: games missing or doubled", errors), ("Warnings", warns), ("Notes", infos)):
        if items:
            lines += [f"## {title}", ""] + [f"- {f['text']}" for f in items] + [""]
    lines += ["## Games by month", "", "| Month | Played | Unplayed | Total |", "|---|---:|---:|---:|"]
    lines += [f"| {r.month} | {int(r.played)} | {int(r.unplayed)} | {int(r.total)} |" for r in result["months"].itertuples()]
    return "\n".join(lines) + "\n"


def cbbd_label(season: int) -> str:
    return f"{season - 1}-{str(season)[2:]}"


def _sample(frame: pd.DataFrame, suffix: str = "", limit: int = 5) -> str:
    def col(name: str):
        return frame[name + suffix] if name + suffix in frame else frame[name]

    parts = [f"{d[:10]} {a} at {h}" for d, a, h in zip(col("start_date"), col("away"), col("home"))][:limit]
    more = f" (+{len(frame) - limit} more)" if len(frame) > limit else ""
    return "; ".join(parts) + more
