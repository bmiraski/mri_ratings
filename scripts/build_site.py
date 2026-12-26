"""Refresh the data and regenerate the site.

One entry point for the weekly run: pull whatever games are new, recompute both
ratings week by week, and write the static site.

Output goes to docs/, which is committed to the repo. GitHub Pages serves that
folder directly, so the host never needs to run a build or hold the API key -
whatever produces the files (this script, or the weekly Action) is the only
thing that needs credentials.

Run:  PYTHONPATH=src python3 scripts/build_site.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import json  # noqa: E402

from mri.betting import board, tracker  # noqa: E402
from mri.export import chaosdata, coachesdata, gamedaydata, heismandata, logos, simdata, site, sitedata, slate, slatearchive  # noqa: E402
from mri.ratings import priors  # noqa: E402

SEASON = 2026


def main() -> None:
    data_dir = ROOT / "site" / "data"
    public = ROOT / "docs"

    print(f"building {SEASON}...")
    payload = sitedata.build_full(SEASON, data_dir)

    # The betting page only appears once there is a backtest to be honest about.
    betting_path = data_dir / "betting.json"
    if betting_path.exists():
        payload["betting"] = json.loads(betting_path.read_text())
        payload["board"] = board.build_board(SEASON)
        print(f"  board: week {payload['board']['week']}, "
              f"{len(payload['board']['flagged'])} flagged")
    print(f"  week {payload['week']}, {payload['gamesRated']} games, {len(payload['teams'])} teams")

    coaches_data = add_football_extras(payload, data_dir)

    summary = logos.cache_logos(payload, public)
    print(f"  logos: {summary['fetched']} fetched, {summary['cached']} cached, "
          f"{summary['failed']} failed")

    from mri.export import seasons as season_archive

    payload["seasons"] = season_archive.football_seasons(current=SEASON)
    payload["history"] = season_archive.team_history(payload["seasons"])
    from mri.export import gamelogs
    payload["gamelogs"] = gamelogs.prune(gamelogs.football(SEASON), payload["history"])
    print(f"  archive: {len(payload['seasons'])} past seasons, "
          f"history for {len(payload['history'])} teams")

    basketball = basketball_payload(data_dir)

    # Both payloads are prepared before either renders, because the sport switch
    # in the header must only offer a sport that this build actually published.
    # Rendering football first would mean its 158 pages carry a link to a
    # basketball directory that the next step might fail to create.
    sports = ["football"] + (["basketball"] if basketball else [])
    payload["sports"] = sports

    files = site.build(payload, public)
    print(f"  wrote {len(files)} files to {public.relative_to(ROOT)}")
    top = payload["teams"][0]
    print(f"  #1 {top['team']} ({top['power']:+.1f})")

    if coaches_data:
        try:
            write_coaches_pages(coaches_data, payload, public)
        except Exception as exc:  # noqa: BLE001
            print(f"  coaches pages skipped: {exc}")

    if basketball:
        basketball["sports"] = sports
        basketball["seasons"] = season_archive.basketball_seasons(
            current=basketball["season"] if not basketball.get("finished") else None
        )
        basketball["history"] = season_archive.team_history(basketball["seasons"])
        basketball["gamelogs"] = gamelogs.prune(
            gamelogs.basketball(
                basketball["season"] if not basketball.get("finished") else None
            ),
            basketball["history"],
        )
        print(f"  archive: {len(basketball['seasons'])} past basketball seasons, "
              f"history for {len(basketball['history'])} teams")
        # The basketball page appears only once there is a backtest to be honest
        # about, the same condition football's uses.
        bb_betting = data_dir / "bb_betting.json"
        if bb_betting.exists():
            from mri.betting import bb_board
            basketball["betting"] = json.loads(bb_betting.read_text())
            basketball["board"] = bb_board.build_board(basketball["season"])
            # While last season is still the latest with games played, its board is empty. The coming season's
            # first games are on the schedule, and the slate should show them before one has been played.
            from mri.ingest import bb_registry
            if basketball.get("finished") and bb_registry.CURRENT_SEASON > basketball["season"]:
                coming = bb_board.build_board(bb_registry.CURRENT_SEASON)
                if coming["games"]:
                    basketball["board"] = coming
            print(f"  board: {basketball['board']['priced']} priced, "
                  f"{len(basketball['board']['disagreements'])} disagreements")
        print(f"building basketball {basketball['seasonLabel']} "
              f"({basketball['periodLabel']})...")
        # Cached into the basketball subtree rather than shared with football's.
        # The stored path is relative to the sport's own root, which is what
        # every page's depth is counted from - one shared directory would need
        # each mark to know which sport it was being drawn for.
        summary = logos.cache_logos(basketball, public / "basketball")
        print(f"  logos: {summary['fetched']} fetched, {summary['cached']} cached, "
              f"{summary['failed']} failed")
        print(f"  {basketball['gamesRated']} games, {len(basketball['teams'])} teams, "
              f"home court {basketball['homeField']:.2f}")
        add_bracketology(basketball, data_dir)
        add_basketball_slate(basketball, data_dir, public / "basketball")
        # The per-team detail is 4MB and is already rendered into every team page.
        files = site.build(basketball, public, publish_details=False)
        top = basketball["teams"][0]
        print(f"  wrote {len(files)} files - #1 {top['team']} ({top['power']:+.1f})")


def add_football_extras(payload: dict, data_dir: Path) -> dict | None:
    """The season simulation, this week's slate, the public record, and the coaches data.

    Each is isolated the way basketball is, and for the same reason: they sit on
    top of the rankings, and a failure in one must not stop the rankings being
    published. What fails is left off - its nav link and page disappear - rather
    than rendered from stale numbers.

    Returns the coaches data (or None on failure/absence), since - unlike
    everything else here - it isn't rendered through ``site.build()``'s own
    page-writing loop; ``main()`` writes its unlisted pages itself, after
    ``site.build()`` returns.
    """
    weekly = sitedata.weekly_ratings(SEASON)

    # The Home field page: written by scripts/backtest_hfa.py, a one-off. Absent, the page, the team
    # pages' line and the method section are simply left off.
    homefield = data_dir / "homefield.json"
    if homefield.exists():
        payload["homefield"] = json.loads(homefield.read_text())

    model = priors.load_model()
    if model:
        payload["priorModel"] = model
        backtest = data_dir / "prior_backtest.json"
        if backtest.exists():
            payload["priorBacktest"] = json.loads(backtest.read_text())

    sim = None
    try:
        sim = simdata.build(SEASON, payload, weekly, data_dir / "sim_history.json")
        payload["sim"] = sim
        top = max(sim["teams"].items(), key=lambda kv: kv[1]["title"])
        print(f"  simulation: {sim['sims']:,} runs, most likely champion {top[0]} "
              f"({top[1]['title']:.1%})")
        backtest = data_dir / "sim_backtest.json"
        if backtest.exists():
            payload["simBacktest"] = json.loads(backtest.read_text())
    except Exception as exc:  # noqa: BLE001
        print(f"  simulation skipped: {exc}")

    try:
        from mri.export import cfpcheck
        payload["cfpCheck"] = cfpcheck.load(data_dir, SEASON)
        if payload["cfpCheck"]:
            c = payload["cfpCheck"]
            print(f"  cfp check: {c['fieldHits']}/{c['fieldSize']} field, {c['byeHits']}/4 byes")
    except Exception as exc:  # noqa: BLE001
        print(f"  cfp check skipped: {exc}")

    # The playoff itself: championship odds from the real bracket, re-run as each game is played.
    try:
        from mri.export import playoffodds
        payload["playoff"] = playoffodds.build(SEASON, payload, data_dir / "playoff_history.json", data_dir)
        if payload["playoff"]:
            p = payload["playoff"]
            top = max(p["teams"].items(), key=lambda kv: kv[1]["title"])
            print(f"  playoff odds: {p['gamesPlayed']} games played, {top[0]} leads at {top[1]['title']:.1%}")
    except Exception as exc:  # noqa: BLE001
        print(f"  playoff odds skipped: {exc}")

    try:
        payload["slate"] = slate.build(SEASON, payload, payload.get("board") or {}, sim, weekly)
        if payload["slate"]:
            print(f"  slate: week {payload['slate']['week']}, {payload['slate']['games']} games")
    except Exception as exc:  # noqa: BLE001
        print(f"  slate skipped: {exc}")

    # The whole postseason on one page, kept up all the way through the playoff. Independent of the weekly slate.
    try:
        payload["bowls"] = slate.build_bowls(SEASON, payload, payload.get("board") or {}, sim, weekly)
        if payload["bowls"]:
            print(f"  bowls: {payload['bowls']['games']} games, {len(payload['bowls']['results'])} played")
    except Exception as exc:  # noqa: BLE001
        print(f"  bowls skipped: {exc}")

    # Before this build overwrites docs/slate.json, keep the outgoing week if the slate has moved on.
    try:
        saved = slatearchive.snapshot(ROOT / "docs", payload.get("slate"), SEASON, _finals)
        if saved:
            print(f"  slate archive: saved {saved.relative_to(ROOT)}")
    except Exception as exc:  # noqa: BLE001
        print(f"  slate archive skipped: {exc}")

    # Other teams' games that move each team's playoff odds: two forced simulations per game, about a minute.
    try:
        from mri.export import rooting
        payload["rooting"] = rooting.build(SEASON, payload, data_dir / "rooting.json", data_dir / "rooting_history.json")
        if payload["rooting"]:
            r = payload["rooting"]
            print(f"  rooting: week {r['week']}, {r['games']} games forced both ways in {r['seconds']:.0f}s")
    except Exception as exc:  # noqa: BLE001
        print(f"  rooting skipped: {exc}")

    try:
        payload["gameday"] = gamedaydata.build(SEASON, payload)
        if payload["gameday"]:
            bt = {}
            for key, name in (("choice", "gameday_backtest.json"), ("forecast", "gameday_forecast_backtest.json")):
                path = data_dir / name
                if path.exists():
                    bt[key] = json.loads(path.read_text())
            payload["gamedayBacktest"] = bt
            print(f"  gameday: {len(payload['gameday']['weeks'])} weeks forecast")
    except Exception as exc:  # noqa: BLE001
        print(f"  gameday skipped: {exc}")

    try:
        payload["heisman"] = heismandata.build(SEASON, payload, data_dir / "heisman_history.json")
        if payload["heisman"]:
            payload["heismanBacktest"] = {
                key: json.loads((data_dir / name).read_text())
                for key, name in (("final", "heisman_backtest.json"), ("forecast", "heisman_forecast_backtest.json"))
                if (data_dir / name).exists()}
            top = payload["heisman"]["players"][0]
            print(f"  heisman: week {payload['heisman']['week']}, {top['player']} ({top['team']}) leads at {top['win']:.1%}"
                  f"{' [voting closed]' if payload['heisman']['closed'] else ''}")
    except Exception as exc:  # noqa: BLE001
        print(f"  heisman skipped: {exc}")

    if not payload.get("heisman"):
        # A failed or empty build (a 503 from the stats API, say) must not take the page out of the header on
        # every other page. Keep the last published page and its nav link; its own "updated" date says how old it is.
        kept = ROOT / "docs" / "heisman.json"
        if kept.exists():
            saved = json.loads(kept.read_text())
            if saved.get("season") == SEASON:
                payload["heisman"] = saved
                payload["heismanBacktest"] = {
                    key: json.loads((data_dir / name).read_text())
                    for key, name in (("final", "heisman_backtest.json"), ("forecast", "heisman_forecast_backtest.json"))
                    if (data_dir / name).exists()}
                print(f"  heisman: kept the published page from {saved.get('updated')}")

    # After the odds, which it needs: anyone the model gives more than 5% is not hidden.
    try:
        from mri.export import hidden_heisman
        payload["hiddenHeisman"] = hidden_heisman.build(SEASON, payload, weekly, data_dir / "hidden_heisman.json", ROOT)
        latest = payload["hiddenHeisman"]["latest"]
        if latest:
            print(f"  hidden heisman: week {latest['week']}, {latest['player']} ({latest['team']})")
    except Exception as exc:  # noqa: BLE001
        print(f"  hidden heisman skipped: {exc}")

    if payload.get("board"):
        try:
            payload["record"] = tracker.build(
                SEASON, payload, weekly, payload["board"], data_dir / "picks.json")
            fwd = payload["record"]["forward"]
            print(f"  record: {payload['record']['reconstructed'].get('summary', {}).get('games', 0)} "
                  f"games reconstructed, {fwd['logged']} picks logged")
        except Exception as exc:  # noqa: BLE001
            print(f"  record skipped: {exc}")

    # Absent until the one-off historical backfill (scripts/build_chaos_history.py) has run once;
    # freezes this week's pregame odds either way, so nothing is lost while that's still pending.
    try:
        payload["chaos"] = chaosdata.build(SEASON, payload.get("slate"), weekly, data_dir, docs_dir=ROOT / "docs")
        if payload["chaos"]:
            weeks = payload["chaos"]["archive"]["seasons"].get(str(SEASON), {}).get("weeks", {})
            print(f"  chaos: {len(weeks)} week(s) frozen this season, "
                  f"{sum(len(s['weeks']) for s in payload['chaos']['archive']['seasons'].values())} in the archive")
    except Exception as exc:  # noqa: BLE001
        print(f"  chaos skipped: {exc}")

    # Unlisted for now (see write_coaches_pages) - some of the hand-labeled
    # departure data behind the hot-seat model is still being monitored before
    # anything here gets linked from a page a visitor would find.
    coaches_data = None
    try:
        import pandas as pd

        parquet_dir = ROOT / "data" / "parquet"
        coach_season = pd.read_parquet(parquet_dir / "coach_season.parquet")
        coach_tenure = pd.read_parquet(parquet_dir / "coach_tenure.parquet")
        coaches_data = coachesdata.build(
            SEASON, payload, coach_season, coach_tenure, history_path=data_dir / "hotseat_history.json"
        )
        payload["coaches"] = coaches_data["byTeam"]
        payload["coachesModel"] = coaches_data["model"]
        active = [r for r in coaches_data["index"] if r["hotSeat"] is not None]
        print(f"  coaches: {len(coaches_data['index'])} active, {len(active)} with hot-seat odds this week")
    except Exception as exc:  # noqa: BLE001
        print(f"  coaches skipped: {exc}")

    return coaches_data


def write_coaches_pages(coaches_data: dict, payload: dict, public: Path) -> None:
    """Written to disk, reachable by direct URL once pushed - but never linked from
    the nav, the footer, or any other page (unlike everything site.build() writes),
    so it stays unlisted until it's deliberately wired in. See coachesdata.py.
    """
    (public / "coaches.html").write_text(site.coaches_index_page(coaches_data, payload))
    coach_dir = public / "coach"
    coach_dir.mkdir(exist_ok=True)
    for coach_id, coach in coaches_data["detail"].items():
        (coach_dir / f"{coach_id}.html").write_text(site.coach_detail_page(coach, payload))
    print(f"  coaches pages: wrote coaches.html + {len(coaches_data['detail'])} coach pages (unlisted)")


def _finals(week: int) -> dict[int, tuple[int, int]]:
    """Final scores for a week of this season, keyed by game id: (home points, away points)."""
    from mri.ingest import cfbd

    return slatearchive.finals(cfbd.games(SEASON, completed_only=False), week)


def add_basketball_slate(basketball: dict, data_dir: Path, root: Path) -> None:
    """Today's slate, the two tracked betting habits, and yesterday's slate saved with its finals.

    After bracketology, whose leverage is the slate's bid stakes from Christmas on. Isolated like the
    rest: a failure here leaves the slate and the tracker off rather than the basketball site.
    """
    from mri.betting import bb_board, bb_tracker
    from mri.export import bb_slate

    board = basketball.get("board") or {}
    season = board.get("season") or basketball["season"]
    strategies = data_dir / "bb_strategies.json"
    if strategies.exists():
        basketball["bbStrategies"] = json.loads(strategies.read_text())
    try:
        picks = data_dir / "bb_picks.json"
        if board.get("games") or picks.exists():
            basketball["bbTracker"] = bb_tracker.build(season, board, picks)
            record = basketball["bbTracker"]["record"]
            print(f"  tracker: {len(basketball['bbTracker']['fades'])} on the fade list; "
                  f"dog picks {record['dog']['wins']}-{record['dog']['losses']}, "
                  f"fades {record['fade']['wins']}-{record['fade']['losses']}")
    except Exception as exc:  # noqa: BLE001
        print(f"  tracker skipped: {exc}")
    try:
        # Before the first game of the coming season is final the site's ratings are last season's; rate by the prior.
        preseason = bb_board.preseason_power(season) if season != basketball["season"] else None
        slate_data = bb_slate.build(season, basketball, board, basketball.get("bbTracker"), preseason=preseason)
        if slate_data is None and preseason is None:
            # A break longer than the board looks ahead: find the next game day, for the slate only.
            slate_data = bb_slate.build(season, basketball, bb_board.build_board(season, horizon=bb_board.BREAK_DAYS),
                                        basketball.get("bbTracker"))
        try:
            saved = bb_slate.snapshot(root, slate_data, lambda day: _bb_finals(season, day))
            if saved:
                print(f"  slate archive: saved {saved.relative_to(ROOT)}")
        except Exception as exc:  # noqa: BLE001 - a failed archive must not take today's slate with it
            print(f"  slate archive skipped: {exc}")
        basketball["slate"] = slate_data
        if slate_data:
            print(f"  slate: {slate_data['date']}, {slate_data['games']} games, key games by {slate_data['watchKind']}")
    except Exception as exc:  # noqa: BLE001
        print(f"  slate skipped: {exc}")


def _bb_finals(season: int, day: str) -> dict[int, tuple[int, int]]:
    """Final scores for one Eastern-time day of basketball: game id -> (home points, away points)."""
    import pandas as pd

    from mri.export.live import EASTERN
    from mri.ingest import cbbd

    played = cbbd.games(season)
    if played.empty:                  # before the first final of a season the frame has no columns at all
        return {}
    when = pd.to_datetime(played["start_date"], utc=True).dt.tz_convert(EASTERN).dt.date.astype(str)
    played = played[when == day]
    return {int(g.game_id): (int(g.pts2), int(g.pts1)) for g in played.itertuples()}


def add_bracketology(basketball: dict, data_dir: Path) -> None:
    """The NCAA Tournament projection, Christmas to the following July.

    Isolated like everything else on top of the rankings: if it fails, the pages and nav link are
    left off rather than the basketball site. Outside its calendar window it returns nothing and
    there is nothing to show.
    """
    from mri.export import bracketdata

    try:
        data = bracketdata.build(basketball, data_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"  bracketology skipped: {exc}")
        return
    if not data:
        return
    basketball["bracketology"] = data
    backtest = ROOT / "data" / "bracketology_backtest.json"
    if backtest.exists():
        basketball["bracketologyBacktest"] = json.loads(backtest.read_text())
    field = data["projected"]["field"]
    ones = ", ".join(f["team"] for f in field if f["seedLine"] == 1)
    print(f"  bracketology: {'frozen' if data.get('frozen') else 'live'}, No. 1 seeds {ones}"
          + (f"; format warnings: {len(data.get('formatWarnings') or [])}" if data.get("formatWarnings") else ""))


def basketball_payload(data_dir):
    """The basketball data, or None.

    Kept in the same entry point so one weekly run refreshes both sports and they
    cannot drift apart, but isolated: basketball is out of season for half the
    football year, and a failure there must not take the football site down with
    it. Returning None rather than raising is what lets the switch disappear
    instead of pointing at nothing.
    """
    from mri.export import bb_sitedata

    try:
        payload = bb_sitedata.build_full(None, data_dir)
    except Exception as exc:  # noqa: BLE001 - one sport never blocks the other
        print(f"  basketball skipped: {exc}")
        return None

    # The method page explains the preseason prior; it is not published data.
    try:
        from mri.ingest import bb_registry
        from mri.ratings import bb_priors

        model = bb_priors.load_model()
        if model:
            payload["priorModel"] = model
            backtest = data_dir / "bb_prior_backtest.json"
            if backtest.exists():
                payload["priorBacktest"] = json.loads(backtest.read_text())
            payload["priorState"] = bb_priors.status(bb_registry.CURRENT_SEASON, list(bb_registry.teams()))
            print(f"  basketball prior: {payload['priorState']['mode']} "
                  f"({payload['priorState']['teamsWithRosters']} of {payload['priorState']['teams']} rosters)")
    except Exception as exc:  # noqa: BLE001
        print(f"  basketball prior note skipped: {exc}")

    # The coming season's preseason rankings: computed while it has not started, then kept as the saved snapshot.
    try:
        from mri.export import bb_preseason
        from mri.ingest import bb_registry

        coming = bb_registry.CURRENT_SEASON
        if payload.get("finished") and coming > payload["season"]:
            payload["preseason"] = bb_preseason.build(coming, payload)
            print(f"  preseason: {len(payload['preseason']['teams'])} teams, {payload['preseason']['mode']}")
        else:
            payload["preseason"] = bb_preseason.saved(ROOT / "docs" / "basketball", payload["season"])
    except Exception as exc:  # noqa: BLE001 - the page is extra; the basketball site goes on without it
        print(f"  preseason skipped: {exc}")
    return payload


if __name__ == "__main__":
    main()
