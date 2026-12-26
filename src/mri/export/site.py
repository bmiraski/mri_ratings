"""Static site generator for mri.mira.ski.

Renders the whole site from site.json: rankings, a page per team, a page per
conference, methodology, and a weekly archive. No framework and no build step -
the output is plain HTML and one stylesheet, which is all a rankings site needs
and which will still work in five years.

Design follows the "Console" direction: dark by default, card-led rows, and the
disagreement between MRI 2.0 and MRI Classic surfaced rather than buried, since
that gap is the most interesting thing the system produces.

Team color is identity, never encoding. 138 brand colors were not chosen to be
told apart from each other and several pairs are indistinguishable under common
colorblindness, so every value is carried by position and text; color is a rule
beside the name.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import html
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from ..betting.board import MIN_EDGE_TO_SHOW as MIN_EDGE
from ..ratings import history
from ..sim import season as sim_season
from . import common

# The brand crimson, from the logo. It is the site's accent in both themes at
# Ben's direction. Worth knowing what that costs: against the dark background it
# measures 2.3:1, where 3:1 is the floor for a graphic element and 4.5:1 for
# text, so the sparklines and conference bars are dimmer in dark mode than the
# blue they replaced. It reads as one brand with the logo, which is the trade.
BRAND = "#AB011B"
SERIES = BRAND
SERIES_LIGHT = BRAND

# The row sparklines are the exception. Every ranking row already carries its
# team's colour as a stripe down its left edge, and a crimson trace beside 138
# of those is one more colour competing rather than a brand doing brand work.
# The ink colour steps out of the way and follows the theme, so it is white on
# dark and near-black on light rather than literally white in both.
TREND = "var(--primary)"

# The custom domain. Written into the output as a CNAME file on every build:
# GitHub Pages puts that file in the repo when you set the domain in Settings,
# and since this generator rewrites the whole output directory it would
# otherwise be deleted on the next build and quietly take the domain down.
CUSTOM_DOMAIN = "mri.mira.ski"

# Absolute, because a link preview is fetched by a scraper that has no page to
# resolve a relative path against.
SITE_URL = f"https://{CUSTOM_DOMAIN}/"


# --------------------------------------------------------------------------
# per-sport chrome
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Chrome:
    """What differs between the two sports' sites.

    The pages themselves are shared. Keeping a second set of templates for
    basketball would mean every fix to a table or a chart had to be made twice,
    and within a month one of them would be stale. So the sports differ in this
    object and in their payloads, and nowhere else.

    ``home`` is the sport's directory under docs/. Football keeps the root so
    that every URL published so far still resolves; basketball is a subtree.
    """

    sport: str
    title: str          # the switch label
    home: str           # "" for football, "basketball/" for basketball
    noun: str           # "college football"
    field: str          # what "average" means: FBS, Division I
    venue: str          # home field / home court
    outsider: str       # tag for an opponent outside the rated field
    source_name: str
    source_url: str
    with_classic: bool
    history: str        # the era line in the footer


CHROME = {
    "football": Chrome(
        sport="football", title="Football", home="", noun="college football",
        field="FBS", venue="home field", outsider="FCS",
        source_name="CollegeFootballData", source_url="https://collegefootballdata.com",
        with_classic=True, history="run 2000&ndash;2019 and rebuilt for {season}",
    ),
    "basketball": Chrome(
        sport="basketball", title="Basketball", home="basketball/",
        noun="college basketball", field="Division I", venue="home court",
        outsider="non-D1",
        source_name="CollegeBasketballData", source_url="https://collegebasketballdata.com",
        # Fixed, not {season}: the chain starts at 2020-21 whatever season the
        # page happens to be showing.
        with_classic=False,
        history="run through 2019&ndash;20 and rebuilt from 2020&ndash;21",
    ),
}


def chrome_for(payload: dict) -> Chrome:
    return CHROME[payload.get("sport", "football")]


def season_text(payload: dict) -> str:
    """'2026' for football, '2025-26' for basketball."""
    return str(payload.get("seasonLabel") or payload["season"])


def period_text(payload: dict) -> str:
    """'Week 7', or 'Final' once a basketball season has finished."""
    return payload.get("periodLabel") or f"Week {payload['week']}"


def week_cell(item: dict) -> str:
    """A game's or a slate's week for a table cell: its number, or its label when it has one ("Bowls")."""
    return esc(item.get("label") or item["week"])


def week_name(item: dict) -> str:
    """'Week 7', or the label of a week that has one ("Bowls")."""
    return esc(item["label"]) if item.get("label") else f"Week {item['week']}"


def week_heading(label) -> str:
    """'Wk 7' for a numbered week, the label itself for one that has a name."""
    return f"Wk {label}" if isinstance(label, int) else esc(str(label))


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def esc(value) -> str:
    return html.escape(str(value), quote=True)


# --------------------------------------------------------------------------
# small chart primitives
# --------------------------------------------------------------------------

def sparkline(values, width=58, height=22, color=TREND) -> str:
    """2px trajectory with a ringed end marker, per the mark specs.

    Suppressed below three points. With only two, every sparkline is a
    full-slope diagonal whatever the underlying change, because each is
    normalized to its own range - a team that slipped a tenth of a point looks
    identical to one that moved five. The movement chip already carries
    direction honestly; a shape earns its place once there is a shape.
    """
    values = [v for v in (values or []) if v is not None]
    if len(values) < 3:
        return f'<svg width="{width}" height="{height}" aria-hidden="true"></svg>'
    low, high = min(values), max(values)
    span = (high - low) or 1.0
    step = width / (len(values) - 1)
    points = [(i * step, height - 3 - ((v - low) / span) * (height - 6)) for i, v in enumerate(values)]
    path = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(points))
    ex, ey = points[-1]
    return (
        f'<svg class="spark" width="{width}" height="{height}" viewBox="0 0 {width} {height}" aria-hidden="true">'
        f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
        f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="3" fill="{color}" stroke="var(--surface)" stroke-width="2"/></svg>'
    )


def movement_chip(value) -> str:
    if not value:
        return '<span class="mv flat" title="No change">–</span>'
    arrow = "▲" if value > 0 else "▼"
    kind = "up" if value > 0 else "down"
    label = f"Up {value}" if value > 0 else f"Down {abs(value)}"
    return f'<span class="mv {kind}" title="{label}">{arrow}{abs(value)}</span>'


def conference_record(team: dict) -> str | None:
    """'3–1', or None when there is no conference record to show.

    No conference (an independent) and no conference game played yet are both
    "nothing to show" - a 0-0 beside every team in September says nothing.
    """
    wins, losses = team.get("confWins"), team.get("confLosses")
    if wins is None or losses is None or wins + losses == 0:
        return None
    return f"{wins}&ndash;{losses}"


def identity_mark(team: dict, size: int = 20, depth: int = 0) -> str:
    """Logo when we have one, a color chip when we don't. Never color alone -
    the team name is always beside it.

    ``depth`` prefixes the cached logo path for pages in a subdirectory. Cached
    paths are site-relative rather than absolute so the output also works when
    opened straight off disk.
    """
    if team.get("logo"):
        source = team["logo"]
        if not source.startswith(("http://", "https://")):
            source = "../" * depth + source
        fallback = (
            "this.replaceWith(Object.assign(document.createElement('span'),"
            f"{{className:'chip',style:'background:{esc(team['color'])}'}}))"
        )
        return (
            f'<img class="logo" src="{esc(source)}" alt="" width="{size}" height="{size}"'
            f' loading="lazy" onerror="{esc(fallback)}">'
        )
    # The chip takes the same size as the logo it stands in for. Football rarely
    # reaches this branch, so the fixed 20px went unnoticed; basketball uses it
    # for all 365 teams, where a 20px mark beside a 46px heading reads as a bug.
    return (
        f'<span class="chip" style="background:{esc(team["color"])};'
        f'width:{size}px;height:{size}px;border-radius:{max(3, size // 7)}px"></span>'
    )


# --------------------------------------------------------------------------
# page chrome
# --------------------------------------------------------------------------

def page(title: str, body: str, payload: dict, *, depth: int = 0, description: str = "") -> str:
    chrome = chrome_for(payload)
    up = "../" * depth
    # Two levels of relative path, because there are now two roots. ``up`` walks
    # back to the sport's own index; ``docs`` walks back one further to the site
    # root, which is where the other sport lives.
    docs = up + ("../" if chrome.home else "")

    # The betting page exists only once a backtest has been run, so the nav must
    # not promise it unconditionally - a dead link in the header on every page
    # is a worse failure than a missing section.
    betting_link = (
        f'\n      <a href="{up}betting.html">Betting</a>'
        if payload.get("betting") and payload.get("board") else ""
    )
    seasons_link = f'\n      <a href="{up}seasons.html">Seasons</a>' if payload.get("seasons") else ""
    # Football only, and only when the build produced them: the same rule as the
    # betting link, for the same reason.
    slate_link = f'\n      <a href="{up}slate.html">Slate</a>' if payload.get("slate") else ""
    if payload.get("chaos"):
        slate_link += f'\n      <a href="{up}chaos.html">Chaos</a>'
    sim_link = f'\n      <a href="{up}simulation.html">Simulation</a>' if payload.get("sim") else ""
    if payload.get("gameday"):
        sim_link += f'\n      <a href="{up}gameday.html">GameDay</a>'
    if payload.get("heisman"):
        sim_link += f'\n      <a href="{up}heisman.html">Heisman</a>'
    if payload.get("preseason"):
        sim_link += f'\n      <a href="{up}preseason.html">Preseason</a>'
    # Basketball, Christmas to the following July: the data exists only inside that window.
    if payload.get("bracketology"):
        sim_link += f'\n      <a href="{up}bracketology.html">Bracketology</a>'
    # The switch offers only sports this build actually published. The same rule
    # as the betting link above: a header link to a directory that does not exist
    # is a dead link on every page of the site, which is worse than no switch.
    published = payload.get("sports") or [chrome.sport]
    current = ' aria-current="page" class="on"'
    switch = "" if len(published) < 2 else '<div class="sports">{}</div>'.format("".join(
        '<a href="{}{}index.html"{}>{}</a>'.format(
            docs, CHROME[name].home,
            current if name == chrome.sport else "", CHROME[name].title
        )
        for name in published if name in CHROME
    ))
    venue_text = (f'<a href="{up}homefield.html">{chrome.venue}</a>' if payload.get("homefield")
                  else chrome.venue)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)}</title>
<meta name="description" content="{esc(description or f'A computer rating system for {chrome.noun}.')}">
<link rel="stylesheet" href="{docs}styles.css">
<link rel="icon" href="{docs}favicon.ico" sizes="any">
<link rel="icon" type="image/png" href="{docs}assets/icon-192.png" sizes="192x192">
<link rel="apple-touch-icon" href="{docs}assets/apple-touch-icon.png">
<meta name="theme-color" content="{BRAND}">
<meta property="og:title" content="{esc(title)}">
<meta property="og:description" content="{esc(description or f'A computer rating system for {chrome.noun}.')}">
<meta property="og:type" content="website">
<meta property="og:image" content="{SITE_URL}assets/mri-card.png">
<meta name="twitter:card" content="summary_large_image">
</head>
<body>
<header class="site">
  <div class="wrap bar">
    <a class="mark" href="{up}index.html" aria-label="The MRI, home">
      <picture>
        <source media="(prefers-color-scheme: light)" srcset="{docs}assets/mri-lockup-ink.png">
        <img src="{docs}assets/mri-lockup.png" alt="The MRI" width="129" height="38">
      </picture>
    </a>
    {switch}
    <nav>
      <a href="{up}index.html">Rankings</a>
      <a href="{up}conferences.html">Conferences</a>{slate_link}{sim_link}
{betting_link}
      <a href="{up}archive.html">Archive</a>{seasons_link}
    </nav>
    <div class="stamp">{esc(season_text(payload))} &middot; {esc(period_text(payload))}</div>
  </div>
</header>
<main class="wrap">{body}</main>
<footer class="site">
  <div class="wrap">
    <p>MRI &mdash; a computer rating system for {chrome.noun},
    {chrome.history.format(season=season_text(payload))}. Game data from
    <a href="{chrome.source_url}">{chrome.source_name}</a>.
    <a href="{up}method.html">Method: how the ratings work</a>.</p>
    <p class="muted">Ratings last changed {esc(payload['generated'][:16].replace('T', ' '))} UTC
    &middot; {payload['gamesRated']} games rated &middot; {venue_text} {payload['homeField']:.1f} pts</p>
  </div>
</footer>
</body>
</html>"""


# --------------------------------------------------------------------------
# rankings
# --------------------------------------------------------------------------

def rankings_page(payload: dict) -> str:
    chrome = chrome_for(payload)
    teams = payload["teams"]
    top = teams[0]

    rows = []
    for team in teams:
        gap = (team["classicRank"] - team["rank"]) if team.get("classicRank") else None
        classic_note = (
            f'<span class="sub-item" title="MRI Classic rank">C #{team["classicRank"]}</span>'
            if team.get("classicRank") else ""
        )
        rows.append(f"""
      <li class="row" style="--team:{esc(team['color'])}"
          data-conf="{esc(team['conference'])}"
          data-power="{team['power']}" data-resume="{team['resume'] or 0}"
          data-classic="{team.get('classicRank') or 999}" data-rank="{team['rank']}">
        <span class="rk">{team['rank']}</span>
        <span class="mid">
          <span class="top">{identity_mark(team)}<a class="nm" href="team/{slug(team['team'])}.html">{esc(team['team'])}</a>{movement_chip(team['movement'])}</span>
          <span class="sub">{esc(team['conference'])} <span class="sub-item">{team['wins']}&ndash;{team['losses']}</span> {classic_note}{_title_chip(team, payload)}</span>
        </span>
        <span class="sp">{sparkline(team['trajectory'])}</span>
        <span class="vals"><span class="pw">{team['power']:+.1f}</span><span class="rs">r&eacute;s {team['resume']:+.2f}</span></span>
      </li>""")

    disagreements = sorted(
        [t for t in teams if t.get("classicRank")],
        key=lambda t: -abs(t["classicRank"] - t["rank"]),
    )[:5]
    gap_rows = "".join(
        f"""<li><a class="gnm" href="team/{slug(t['team'])}.html">{esc(t['team'])}</a>
        <span class="gv">#{t['rank']} <em>vs</em> #{t['classicRank']}</span></li>"""
        for t in disagreements
    )
    # Basketball publishes one rating, so the comparison panel and the sort that
    # depends on it are dropped rather than rendered empty.
    classic_panel = f"""
      <section class="panel">
        <p class="ptitle">Where Classic disagrees</p>
        <ul class="list">{gap_rows}</ul>
        <p class="note">MRI 2.0 rank versus the frozen 2018 formula. Classic has no
        preseason prior and weights raw win percentage heavily, so in September an
        unbeaten team that has played nobody rides high.</p>
      </section>
""" if chrome.with_classic and gap_rows else ""
    classic_option = (
        '\n            <option value="classic">By MRI Classic</option>'
        if chrome.with_classic else ""
    )

    # Where the panel Classic would have filled goes to the argument the two
    # published numbers are having with each other: who the model rates far above
    # what their record has earned, and who has earned more than they look.
    gap_panel = "" if chrome.with_classic else _resume_gap_panel(teams)

    movers = sorted(teams, key=lambda t: -abs(t["movement"]))[:5]
    mover_rows = "".join(
        f"""<li><a class="gnm" href="team/{slug(t['team'])}.html">{esc(t['team'])}</a>
        <span class="gv">{movement_chip(t['movement'])} to #{t['rank']}</span></li>"""
        for t in movers if t["movement"]
    ) or '<li class="empty">No movement &mdash; the ranking is unchanged from last week.</li>'
    # In a finished season the last week's movement is a ±1 shuffle at the bottom
    # of the table. Presenting that as news would be filling a box for its own
    # sake, so the panel goes away once the season is over.
    movers_panel = "" if payload.get("finished") else f"""
      <section class="panel">
        <p class="ptitle">Biggest movers</p>
        <ul class="list">{mover_rows}</ul>
      </section>
"""

    ranked = [c for c in payload["conferences"] if c.get("ranked", True)]
    conferences = "".join(_conference_bar(c, ranked) for c in ranked)
    options = "".join(
        f'<option value="{esc(c["conference"])}">{esc(c["conference"])}</option>'
        for c in payload["conferences"]
    )

    coming = payload.get("preseason") or {}
    preseason_note = (
        f'''<p class="hint"><strong>{esc(coming["seasonLabel"])} starts soon.</strong> These are the final {esc(season_text(payload))}
      ratings. <a href="preseason.html">See the {esc(coming["seasonLabel"])} preseason rankings &rarr;</a></p>
      ''' if coming and coming.get("season", 0) > payload["season"] else "")

    body = f"""
  <div class="grid">
    <section class="panel">
      <div class="panelhead">
        <h1 class="ptitle">Power rating</h1>
        <div class="controls">
          <label class="sr">Conference<select id="conf"><option value="">All conferences</option>{options}</select></label>
          <label class="sr">Sort<select id="sort">
            <option value="rank">By power</option>
            <option value="resume">By r&eacute;sum&eacute;</option>{classic_option}
          </select></label>
        </div>
      </div>
      {preseason_note}<p class="hint">Points against an average {chrome.field} team &mdash; the gap between two
      rows is a predicted spread. <strong>R&eacute;sum&eacute;</strong> is wins above what an
      average team would manage against the same schedule.</p>
      <ul id="list">{''.join(rows)}</ul>
      <p class="empty" id="none" hidden>No teams match that filter.</p>
    </section>

    <aside>
      <section class="panel">
        <p class="ptitle">Number one</p>
        <div class="hero">
          <div class="heronum">{top['power']:+.0f}</div>
          <div>
            <div class="heronm"><a href="team/{slug(top['team'])}.html">{esc(top['team'])}</a></div>
            <div class="herosub">{top['wins']}&ndash;{top['losses']} &middot; r&eacute;sum&eacute; #{top['resumeRank']}</div>
          </div>
          <a class="herologo" href="team/{slug(top['team'])}.html" tabindex="-1" aria-hidden="true">{identity_mark(top, 72)}</a>
        </div>
      </section>

{classic_panel}{gap_panel}{movers_panel}
      <section class="panel">
        <p class="ptitle">Conference strength</p>
        <ul class="conf">{conferences}</ul>
        <p class="note">A top-weighted average of member ratings &mdash; each
        next-best team counts 10% less than the one above it, so the measure is
        about quality at the top without ignoring what is underneath, and does
        not reward a conference merely for being small.</p>
      </section>
    </aside>
  </div>
<script>
(function () {{
  var list = document.getElementById('list');
  var items = Array.prototype.slice.call(list.children);
  var conf = document.getElementById('conf');
  var sort = document.getElementById('sort');
  var none = document.getElementById('none');
  function apply() {{
    var want = conf.value, key = sort.value, shown = 0;
    var ordered = items.slice().sort(function (a, b) {{
      if (key === 'resume') return b.dataset.resume - a.dataset.resume;
      if (key === 'classic') return a.dataset.classic - b.dataset.classic;
      return a.dataset.rank - b.dataset.rank;
    }});
    ordered.forEach(function (el) {{
      var ok = !want || el.dataset.conf === want;
      el.hidden = !ok;
      if (ok) shown++;
      list.appendChild(el);
    }});
    none.hidden = shown > 0;
  }}
  conf.addEventListener('change', apply);
  sort.addEventListener('change', apply);
}})();
</script>"""
    return page(f"MRI — {season_text(payload)} {chrome.noun} rankings", body, payload,
                description=f"Opponent-adjusted {chrome.noun} ratings, updated weekly.")


def _resume_gap_panel(teams: list[dict]) -> str:
    """The widest disagreements between what a team is and what it has earned.

    Power and Résumé are published as separate numbers precisely because they
    answer different questions, and the places they disagree most are the whole
    reason for keeping them apart: a team the model rates twenty spots above its
    record, or one whose record flatters it. Only teams inside the top hundred
    are eligible - a rank gap of forty means nothing at #300, where the ratings
    are a tenth of a point apart.
    """
    # One direction only. A list headed "better than their record" that also
    # contains teams whose record flatters them is a heading that lies about half
    # its own rows, so this keeps only the teams the model rates above what they
    # have earned, and the note explains which way to read it.
    eligible = [
        t for t in teams
        if t.get("resumeRank") and t["rank"] <= 100 and t["resumeRank"] > t["rank"]
    ]
    ranked = sorted(eligible, key=lambda t: -(t["resumeRank"] - t["rank"]))[:5]
    if not ranked:
        return ""
    rows = "".join(
        f"""<li><a class="gnm" href="team/{slug(t['team'])}.html">{esc(t['team'])}</a>
        <span class="gv">#{t['rank']} <em>vs</em> #{t['resumeRank']}</span></li>"""
        for t in ranked
    )
    return f"""
      <section class="panel">
        <p class="ptitle">Better than their record</p>
        <ul class="list">{rows}</ul>
        <p class="note">Power rank, then r&eacute;sum&eacute; rank. These teams have played
        better than their wins show &mdash; close losses to good teams, or a schedule
        that gave them nothing to bank. It is the gap the two published numbers exist
        to make visible.</p>
      </section>
"""


def _conference_bar(conference: dict, among: list[dict]) -> str:
    value = conference.get("strength", conference["mean"])
    widest = max(abs(c.get("strength", c["mean"])) for c in among) or 1
    width = abs(value) / widest * 100
    negative = value < 0
    return (
        f'<li><a class="confnm" href="conference/{slug(conference["conference"])}.html">'
        f'{esc(conference["conference"])}</a>'
        f'<span class="track"><span class="confbar{" neg" if negative else ""}" '
        f'style="width:{width:.0f}%"></span></span>'
        f'<span class="confv">{value:+.1f}</span></li>'
    )


# --------------------------------------------------------------------------
# team pages
# --------------------------------------------------------------------------

def _postseason_stat(team: dict, payload: dict) -> str:
    """The team's chance at the postseason: the College Football Playoff from the season
    simulation, or the NCAA Tournament from bracketology. Nothing until that is computed."""
    if payload.get("bracketology"):
        from .bracketpages import team_status

        status = team_status(team["team"], payload)
        if status is None:
            return ""
        p_field, where = status
        frozen = " as frozen on Selection Sunday" if payload["bracketology"].get("frozen") else ""
        return (f'<div class="stat" title="Chance to make the NCAA Tournament, from the bracketology page{frozen}.">'
                '<span class="statl">NCAA Tournament</span>'
                f'<span class="statv"><a href="../bracketology.html">{_pct(p_field)}</a></span>'
                f'<span class="statn">{where}</span></div>')
    sim = payload.get("sim")
    odds = (sim or {}).get("teams", {}).get(team["team"])
    if not odds:
        return ""
    ahead = sum(1 for o in sim["teams"].values() if o["playoff"] > odds["playoff"])
    note = f'#{ahead + 1} most likely' if odds["playoff"] >= 0.0005 else "out of the picture"
    change = odds.get("playoffChange")
    if change is not None and abs(change) >= 0.0005:
        note += f' &middot; {_pct(change, signed=True)} pts this week'
    return (f'<div class="stat" title="Chance to make the {sim.get("fieldSize", 12)}-team College Football Playoff, from the season simulation.">'
            '<span class="statl">Playoff chance</span>'
            f'<span class="statv"><a href="../simulation.html">{_pct(odds["playoff"])}</a></span>'
            f'<span class="statn">{note}</span></div>')


def _trend_stat(team: dict) -> str:
    """A trend tile once there is a trend; until then, say where the team moved.

    An empty box that promises a chart and shows nothing is worse than a
    different fact, and in the season's first weeks there is no shape to plot.
    """
    points = [v for v in (team.get("trajectory") or []) if v is not None]
    if len(points) >= 3:
        return (
            '<div class="stat"><span class="statl">Trend</span>'
            f'<span class="statv sparkbig">{sparkline(points, 90, 34)}</span>'
            '<span class="statn">rating by week</span></div>'
        )
    previous = team.get("previousRank")
    if previous:
        change = previous - team["rank"]
        word = "up" if change > 0 else ("down" if change < 0 else "unchanged")
        value = f"{'+' if change > 0 else ''}{change}" if change else "&mdash;"
        return (
            '<div class="stat"><span class="statl">Movement</span>'
            f'<span class="statv">{value}</span>'
            f'<span class="statn">{word} from #{previous} last week</span></div>'
        )
    return (
        '<div class="stat"><span class="statl">Trend</span>'
        '<span class="statv">&mdash;</span>'
        '<span class="statn">available from week 3</span></div>'
    )


def team_season_page(team: dict, entry: dict, rows: list[dict], payload: dict) -> str:
    """One team, one past season, every game.

    Linkable on its own, which is the reason it is a page rather than an
    accordion on the team page: a single season is a thing people send each
    other.
    """
    chrome = chrome_for(payload)
    lookup = {t["team"] for t in payload["teams"]}
    historical = historical_team_names(payload)
    has_expected = any(r["expected"] is not None for r in rows)
    dated = any(r["when"] for r in rows)

    def opponent(row: dict) -> str:
        if row["pooled"]:
            return f'<span class="fcs">non-{chrome.field} opponent</span>'
        name = row["opponent"]
        if name in lookup or name in historical:
            return f'<a href="../{slug(name)}.html">{esc(name)}</a>'
        return esc(name)

    body_rows = "".join(f"""
      <tr>
        {f'<td class="wk">{esc(r["when"][5:]) if r["when"] else "&ndash;"}</td>' if dated else ''}
        <td class="site">{'at' if r['site'] == 'at' else ('vs' if r['site'] == 'vs' else 'N')}</td>
        <td class="opp">{opponent(r)}</td>
        <td class="res"><span class="{'w' if r['won'] else 'l'}">{'W' if r['won'] else 'L'}</span> {r['scored']}&ndash;{r['allowed']}</td>
        {f'<td class="num">{r["expected"]:+.1f}</td><td class="num perf {"over" if r["performance"] > 0 else "under"}">{r["performance"]:+.1f}</td>' if has_expected and r["expected"] is not None else ('<td class="num muted">&ndash;</td><td class="num muted">&ndash;</td>' if has_expected else '')}
      </tr>""" for r in rows)

    wins = sum(1 for r in rows if r["won"])
    note = ""
    if not has_expected:
        note = (f"""<p class="note">No expected-margin column for this season:
        MRI 2.0 rates {chrome.noun} from 2020 onward, and these games were rated by
        the original formula, which scores a result rather than predicting one.</p>""")
    if not dated:
        note += ("""<p class="note">The workbook for this season carries no dates, so
        games are listed in the order it recorded them rather than chronologically.</p>""")
    elif any(r["when"] is None for r in rows):
        missing = sum(1 for r in rows if r["when"] is None)
        note += (f"""<p class="note">{missing} of these games carry no date in the
        source workbook; they sort to the top rather than into the season.</p>""")

    header = (('<th>Date</th>' if dated else '') + '<th></th><th>Opponent</th><th>Result</th>'
              + ('<th class="num">Expected</th><th class="num">Perf</th>' if has_expected else ''))

    body = f"""
  <h1>{esc(team['team'])} &middot; {esc(entry['label'])}</h1>
  <p class="teamsub">{wins}&ndash;{len(rows) - wins} &middot; #{entry['rank']} of {entry['of']}
  &middot; {esc(entry['ratingName'])} {entry['rating']:,.2f} &middot; {esc(entry['system'])}</p>
  <div class="tablewrap"><table>
    <thead><tr>{header}</tr></thead>
    <tbody>{body_rows}</tbody>
  </table></div>
  {note}
  <p class="hint"><a href="../{slug(team['team'])}.html">{esc(team['team'])}</a>
  &middot; <a href="../../season/{entry['season']}.html">{esc(entry['label'])} rankings</a></p>"""
    return page(f"{team['team']} {entry['label']} — MRI {chrome.noun}", body, payload, depth=2,
                description=f"Every {entry['label']} game for {team['team']}, "
                            "with the margin the ratings implied.")


def titles_of(team: str, payload: dict) -> list[dict]:
    """The seasons a team finished the year rated first.

    Finished, not led: the archive only ever holds completed seasons, so a team
    sitting top in week three of a live season is nowhere near this list. That
    is the whole point of a banner - it has to be earned all the way through.

    A retroactive #1 counts, except where it would be a second opinion on a
    season that already has a real one. 2003-2019 carries both a Classic #1
    and a retroactive MRI 2.0 #1 for the same season, which can disagree, and
    crediting both would let one real season buy two banner titles - so the
    retroactive answer loses to Classic there. 1978-2002 has no such rival:
    MRI 2.0 is the only rating those seasons ever get, computed after the
    fact rather than live, and a #1 finish there is exactly as real as a
    live one - there is nothing for it to double up with.
    """
    from ..ratings.history import ARCHIVE_SEASONS

    rows = (payload.get("history") or {}).get(team) or []
    return [
        r for r in rows if r["rank"] == 1
        and not (r.get("retroactive") and r["season"] in ARCHIVE_SEASONS)
    ]


def historical_team_names(payload: dict) -> set[str]:
    """Teams the archive remembers that aren't on the current field.

    Every name in ``payload["history"]`` minus every name in
    ``payload["teams"]`` - a program that dropped to FCS, stopped fielding a
    team, or (the Ivy League and a dozen others) left Division I-A in 1982.
    ``historical_team_page`` writes one of these for each, so anywhere a team
    name would otherwise sit unlinked because it isn't in ``payload["teams"]``
    can link here instead.
    """
    current = {t["team"] for t in payload["teams"]}
    return set(payload.get("history") or {}) - current


TROPHY = (
    '<svg class="trophy" viewBox="0 0 24 24" width="{size}" height="{size}" aria-hidden="true">'
    '<path fill="currentColor" d="M18 4V2H6v2H2v3a5 5 0 0 0 4.1 4.9A6 6 0 0 0 11 16.9V19H7v3h10v-3h-4'
    'v-2.1a6 6 0 0 0 4.9-5A5 5 0 0 0 22 7V4h-4zM4 7V6h2v3.8A3 3 0 0 1 4 7zm16 0a3 3 0 0 1-2 2.8V6h2v1z"/>'
    "</svg>"
)


def _title_chip(team: dict, payload: dict) -> str:
    """A quiet marker in the rankings list. Sparse by nature - fourteen teams in
    football, nine in basketball - so it marks a row rather than decorating it."""
    won = titles_of(team["team"], payload)
    if not won:
        return ""
    label = f"{len(won)} MRI title{'' if len(won) == 1 else 's'}"
    return (f'<span class="sub-item wonchip" title="{esc(label)}">'
            f'{TROPHY.format(size=11)}{len(won)}</span>')


def _titles_banner(team: dict, payload: dict) -> str:
    """Flags fly forever."""
    won = titles_of(team["team"], payload)
    if not won:
        return ""
    chrome = chrome_for(payload)
    years = ", ".join(
        f'<a href="{_season_reference(team["team"], r, payload)}">{esc(r["label"])}</a>'
        for r in sorted(won, key=lambda r: r["season"])
    )
    plural = "" if len(won) == 1 else "s"
    return f"""
    <div class="titles">
      {TROPHY.format(size=26)}
      <div>
        <span class="titlesl">MRI Champion &middot; {len(won)} {chrome.noun.split()[-1]} title{plural}</span>
        <span class="titlesy">{years}</span>
      </div>
    </div>"""


def _rank_chart(rows: list[dict]) -> str:
    """Rank by season, drawn on the one axis the two ratings share.

    The ratings themselves cannot be plotted together and this is the reason
    this chart exists at all: Classic counts cumulative points where a great
    season is 150, MRI 2.0 counts points against an average team where a great
    season is +35, and a line joining them would be a lie with a trend in it.
    Rank is different - both formulas rank within the same field - so a line
    is honest for either one.

    Two lines, not one: the historical backfill gives 2003-2019 both a
    Classic rank and a retroactive MRI 2.0 rank, so a single line sorted by
    season would visit two points at the same x-position and read as a
    zigzag. One line per system instead - MRI 2.0 continuous from 1978
    (retroactive) through the present (live), Classic only where it ran,
    2003-2019 - joined only across seasons that system actually rated, with
    a legend replacing the old single seam-crossing.

    Inverted, because first belongs at the top. The axis runs to the largest
    field the team ever played in, so the field growing from 117 teams to 138
    is visible rather than silently rescaling every year.
    """
    if len(rows) < 3:
        return ""

    points = sorted(rows, key=lambda r: r["season"])
    seasons = [r["season"] for r in points]
    # The axis runs to this team's own worst finish, rounded up, not to the size
    # of the field. Against 365 basketball teams a full-field axis makes every
    # line a flat squiggle in the top eighth of an empty box; against 138 it
    # still wastes half the plot for anyone decent. The floor of 25 stops a
    # permanently-elite team's one-place wobbles from being drawn as drama - the
    # same reason the sparklines refuse to draw two points.
    deepest = max(r["rank"] for r in points)
    worst = next((step for step in (25, 50, 75, 100, 150, 200, 250, 300, 400)
                  if step >= deepest), deepest)
    lo, hi = min(seasons), max(seasons)
    span = (hi - lo) or 1

    W, H = 720, 190
    L, R, T, B = 34, 12, 14, 26
    px = lambda s: L + (s - lo) / span * (W - L - R)
    py = lambda rank: T + (rank - 1) / max(worst - 1, 1) * (H - T - B)

    # A top-25 reference line, which is the threshold anyone reading this cares
    # about, drawn only when the team's axis actually reaches it.
    top25 = ""
    if worst > 30:
        y = py(25)
        top25 = (f'<line x1="{L}" y1="{y:.1f}" x2="{W - R}" y2="{y:.1f}" stroke="var(--grid)" '
                 f'stroke-width="1"/><text x="{L - 5}" y="{y + 3:.1f}" text-anchor="end" class="ct">25</text>')

    def series(system: str, color: str, dot_class: str) -> tuple[str, str, list[dict]]:
        pts = [r for r in points if r["system"] == system]
        path = " ".join(
            f"{'M' if i == 0 else 'L'}{px(r['season']):.1f},{py(r['rank']):.1f}"
            for i, r in enumerate(pts)
        )
        line = (f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2" '
                f'stroke-linejoin="round" stroke-linecap="round"/>' if len(pts) > 1 else "")
        dots = "".join(
            f'<circle cx="{px(r["season"]):.1f}" cy="{py(r["rank"]):.1f}" '
            f'r="{4 if r["rank"] == 1 else 2.6}" '
            f'class="{"champ" if r["rank"] == 1 else dot_class}">'
            f'<title>{esc(r["label"])} ({system}): #{r["rank"]} of {r["of"]} ({r["wins"]}-{r["losses"]})</title>'
            f"</circle>"
            for r in pts
        )
        return line, dots, pts

    classic_line, classic_dots, classic_pts = series("MRI Classic", "var(--muted)", "pt2")
    modern_line, modern_dots, modern_pts = series("MRI 2.0", "var(--series)", "pt")

    legend = "" if not (classic_pts and modern_pts) else (
        f'<text x="{W - R}" y="{T + 4}" text-anchor="end" class="ct series">MRI 2.0</text>'
        f'<text x="{W - R}" y="{T + 17}" text-anchor="end" class="ct">Classic</text>'
    )

    first, last = points[0], points[-1]
    return f"""
      <div class="rankchart">
        <svg viewBox="0 0 {W} {H}" role="img"
             aria-label="Finishing rank by season, best at the top.">
          {top25}
          <line x1="{L}" y1="{T}" x2="{L}" y2="{H - B}" stroke="var(--axis)" stroke-width="1"/>
          <text x="{L - 5}" y="{T + 4}" text-anchor="end" class="ct">1</text>
          <text x="{L - 5}" y="{H - B}" text-anchor="end" class="ct">{worst}</text>
          {classic_line}{modern_line}
          {classic_dots}{modern_dots}
          {legend}
          <text x="{px(first['season']):.1f}" y="{H - 8}" text-anchor="start" class="ct">{esc(first['label'])}</text>
          <text x="{px(last['season']):.1f}" y="{H - 8}" text-anchor="end" class="ct">{esc(last['label'])}</text>
        </svg>
        <p class="note">Finishing rank, best at the top, on an axis running to
        {worst} &mdash; this team's own range, not the size of the field.
        {"Two lines where both ratings cover a season - MRI 2.0 in red, Classic in grey." if classic_pts and modern_pts else ""}
        Hover a point for the season.</p>
      </div>"""


def _season_reference(team_name: str, r: dict, payload: dict) -> str:
    """The relative href for one of a team's own season rows.

    That season's own game log if one exists, otherwise the season's own
    page - used from anywhere on a team page (or historical_team_page) that
    links out to one of that team's past seasons, so every such link shares
    one fallback rule rather than each caller reimplementing it (and, once,
    a title-banner year quietly not implementing it at all - retroactive
    years, which never have a game log, fell through to plain unlinked text
    instead of the season page). Retroactive rows never have a log - that's
    a much bigger backfill than the season-level one this track is.
    """
    has_log = not r.get("retroactive") and (payload.get("gamelogs") or {}).get(r["season"], {}).get(team_name)
    return f'{slug(team_name)}/{r["season"]}.html' if has_log else f'../season/{season_slug(r)}.html'


def _history_section(team: dict, payload: dict) -> str:
    """Every season this team has been rated, newest first - one row per season.

    Rank is the column that travels. Both formulas rank within the same field,
    so #4 in 2011 and #4 in 2023 mean approximately the same thing, while 143.50
    and +34.60 do not - one counts cumulative points and the other counts points
    against an average team. So the two never share a column: 2003-2019, where
    the historical backfill gives a season both a Classic answer and a
    retroactive MRI 2.0 one, gets one row with two side-by-side cells rather
    than two separate rows for the same year - a year is a year.

    The field grew too, from 117 teams to 138, which is why each cell says
    what it was a rank of.
    """
    rows = (payload.get("history") or {}).get(team["team"]) or []
    if len(rows) < 2:
        return ""

    chrome = chrome_for(payload)
    logs = payload.get("gamelogs") or {}
    # Retroactive rows never have a per-game log (that's a much bigger backfill
    # than the season-level one this track is) - gated out explicitly rather
    # than trusting logs.get(season), which is keyed by season alone and would
    # otherwise credit a retroactive row with a log a same-numbered Classic
    # row actually has.
    have_log = {r["season"] for r in rows
                if not r.get("retroactive") and (logs.get(r["season"]) or {}).get(team["team"])}

    def season_link(r: dict) -> str:
        return f'<a href="{_season_reference(team["team"], r, payload)}">#{r["rank"]}</a>'

    def cell(r: dict | None) -> str:
        if r is None:
            return '<td class="num muted">&ndash;</td>'
        trophy = TROPHY.format(size=13) if r["rank"] == 1 else ""
        return (f'<td class="num">{trophy}{season_link(r)}<span class="of"> of {r["of"]}</span>'
                f'<span class="muted"> &middot; {r["rating"]:,.2f}</span></td>')

    by_season: dict[int, dict[str, dict]] = {}
    for r in rows:
        by_season.setdefault(r["season"], {})[r["system"]] = r

    body = ""
    for season in sorted(by_season, reverse=True):
        modern = by_season[season].get("MRI 2.0")
        classic = by_season[season].get("MRI Classic")
        label = (modern or classic)["label"]
        record_source = classic or modern
        won_it = bool((modern and modern["rank"] == 1) or (classic and classic["rank"] == 1))
        body += f"""
      <tr{' class="wonit"' if won_it else ''}>
        <td class="rk">{esc(label)}</td>
        <td class="rec">{record_source['wins']}&ndash;{record_source['losses']}</td>
        {cell(modern)}
        {cell(classic)}
      </tr>"""

    best = min(rows, key=lambda r: r["rank"])
    systems = {r["system"] for r in rows}
    caveat = (
        " The two columns' numbers are not comparable; the rank within each is."
        if len(systems) > 1 else ""
    )
    return f"""
    <section>
      <h2>Season by season</h2>
      <p class="hint">Best finish: <strong>#{best['rank']}</strong> in {esc(best['label'])}.
      {len(by_season)} seasons rated.{caveat}
      {"Season links open that year's game log." if have_log else ""}</p>
      {_rank_chart(rows)}
      <div class="tablewrap"><table>
        <thead><tr><th>Season</th><th>Rec</th>
        <th class="num">MRI 2.0</th><th class="num">MRI Classic</th></tr></thead>
        <tbody>{body}</tbody>
      </table></div>
    </section>"""


def _rooting_section(team: dict, payload: dict) -> str:
    """Who to root for this week: other teams' games that move this team's playoff odds most.

    Hidden when there is no guide, or when it is for a different week than the slate (stale), so a page never
    offers last week's advice. See ``rooting.py`` for how the numbers are made.
    """
    guide = payload.get("rooting")
    slate = payload.get("slate") or {}
    if not guide or not slate or guide.get("week") != slate.get("week"):
        return ""
    mine = (guide.get("teams") or {}).get(team["team"])
    if not mine:
        return ""
    lookup = {t["team"]: t for t in payload["teams"]}

    def side(name, size=18, link=True):
        t = lookup.get(name)
        mark = identity_mark(t, size, 1) if t else ""
        label = f'<a href="{slug(name)}.html">{esc(name)}</a>' if t and link else esc(name)
        return f'<span class="nmcell">{mark}{label}</span>'

    # Closed until opened: the page is about the team, and this is about everyone else. The summary says enough
    # - the top game, or that there is none - to decide whether to open it.
    def head(teaser):
        return f"""
    <details class="rooting">
      <summary><h2>Who to root for this week</h2><span class="rtteaser">{teaser}</span></summary>"""
    if not mine.get("games"):
        message = esc(mine.get("message") or "Nothing this weekend moves the needle.")
        return head(message) + f"""
      <p class="rtone">{message}</p>
    </details>
"""
    by_title = mine.get("basis") == "conferenceTitle"
    what = "Conference title odds" if by_title else "Playoff odds"
    def pair(a, b):
        """The two chances either way, with a decimal when whole numbers would print them the same."""
        if _pct(a) != _pct(b) or not (0.10 <= a < 0.995 and 0.10 <= b < 0.995):
            return _pct(a), _pct(b)
        return f"{a:.1%}", f"{b:.1%}"

    rows = []
    for g in mine["games"]:
        joiner = "vs" if g.get("neutral") else "at"
        good, bad = pair(g["ifRoot"], g["ifNot"])
        tag = '<span class="rttag">upset needed</span>' if g.get("upsetNeeded") else ""
        rows.append(f"""
        <li class="rtrow">
          <a class="rtgame" href="../slate.html#g{g['gameId']}" title="This game on the slate">{side(g['away'], link=False)}<span class="muted">{joiner}</span>{side(g['home'], link=False)}</a>
          <div class="rtroot"><span class="rtl">Root for</span>{side(g['rootFor'], 20)}<span class="muted small">{_pct(g['rootForWinProb'])} to win</span>{tag}</div>
          <div class="rtodds"><span class="rtl">{what}</span><b>{good}</b> if they win &middot; {bad} if not
            <span class="rtdelta">{_pct(g['delta'], signed=True)} pts</span></div>
        </li>""")
    note = ("Nothing else this week moves the playoff odds by half a point, so these are the games for the conference race."
            if by_title else "Other teams&rsquo; games only; its own game is in the schedule below.")
    first = mine["games"][0]
    beaten = first["home"] if first["rootFor"] == first["away"] else first["away"]
    count = len(mine["games"])
    teaser = (f'{count} game{"s" if count != 1 else ""} &middot; top: {esc(first["rootFor"])} over {esc(beaten)}, '
              f'{_pct(first["delta"], signed=True)} pts {"conference title" if by_title else "playoff"} odds')
    return head(teaser) + f"""
      <p class="hint">The games this week that {'move its conference title odds' if by_title else 'move its playoff odds'} most, and the side to cheer.
      {note} <a href="../method.html#rooting">How these are worked out</a>.</p>
      <ul class="rtlist">{''.join(rows)}
      </ul>
    </details>
"""


def _hidden_winners(team: dict, payload: dict) -> list[dict]:
    hh = payload.get("hiddenHeisman") or {}
    every = (hh.get("winners") or []) + (hh.get("past") or [])
    return sorted((w for w in every if w["team"] == team["team"]), key=lambda w: (-w["season"], -w["week"]))


def _hidden_awards(team: dict, payload: dict) -> list[dict]:
    hh = payload.get("hiddenHeisman") or {}
    return sorted((a for a in hh.get("awards") or [] if a["team"] == team["team"]), key=lambda a: -a["season"])


def _hidden_highlight(team: dict, payload: dict) -> list[str]:
    awards = _hidden_awards(team, payload)
    if awards:
        a = awards[0]
        return [f'<div class="hl hlhh"><span class="hll">{_hidden_icon("../", 14)} Hidden Heisman</span>'
                f'<span class="hlv">{esc(a["player"])} &middot; {a["season"]} season winner</span></div>']
    wins = _hidden_winners(team, payload)
    if not wins:
        return []
    w = wins[0]
    label = f"{esc(w['player'])} &middot; {'Week ' + str(w['week']) if w['season'] == payload.get('season') else str(w['season'])}"
    more = f" &middot; {len(wins)} in all" if len(wins) > 1 else ""
    return [f'<div class="hl hlhh"><span class="hll">{_hidden_icon("../", 14)} Hidden Heisman</span>'
            f'<span class="hlv">{label}{more}</span></div>']


def _hidden_team_section(team: dict, payload: dict) -> str:
    wins = _hidden_winners(team, payload)
    awards = _hidden_awards(team, payload)
    if not wins and not awards:
        return ""
    rows = "".join(
        f'<tr class="hhaward"><td class="wk">{a["season"]}</td><td class="wk">Season</td><td class="opp"><strong>{esc(a["player"])}</strong></td>'
        f'<td class="opp muted">{a["games"]} games</td>'
        f'<td>{" &middot; ".join(f"{y:,} {k.lower()[:4]}, {t} TD" for k, y, t in _hidden_line(a["line"]))}</td></tr>'
        for a in awards) + "".join(
        f'<tr><td class="wk">{w["season"]}</td><td class="wk">{w["week"]}</td><td class="opp">{esc(w["player"])}</td>'
        f'<td class="opp">vs {esc(w.get("opponent") or "")}</td>'
        f'<td>{" &middot; ".join(f"{y:,} {k.lower()[:4]}, {t} TD" for k, y, t in _hidden_line(w["line"]))}</td></tr>'
        for w in wins)
    return f"""
    <section>
      <h2 class="hhteam">{_hidden_icon("../", 22)} Hidden Heisman</h2>
      <p class="hint">The week&rsquo;s biggest game from outside the power conferences, from a player the Heisman odds were
      not talking about. <a href="../heisman.html">How it is picked</a>.</p>
      <div class="tablewrap"><table><thead><tr><th>Season</th><th>Wk</th><th>Player</th><th>Opponent</th><th>Line</th></tr></thead>
        <tbody>{rows}</tbody></table></div>
    </section>
"""


def _coaches_section(team: dict, payload: dict) -> str:
    """Every coach this team has had since 1978, mean performance only - no hot-seat
    number here. Names are plain text, not links: the per-coach pages exist but are
    unlisted for now (see build_site.py), and this is a page real visitors reach."""
    coaches = (payload.get("coaches") or {}).get(team["team"])
    if not coaches:
        return ""
    rows = "".join(
        f'<tr><td class="opp">{esc(c["name"])}</td><td class="wk">{esc(c["years"])}</td>'
        f'<td class="res">{esc(c["record"])}</td>'
        f'<td class="num">{c["meanAdded"]:+.1f}</td></tr>' if c["meanAdded"] is not None else
        f'<tr><td class="opp">{esc(c["name"])}</td><td class="wk">{esc(c["years"])}</td>'
        f'<td class="res">{esc(c["record"])}</td><td class="num">&ndash;</td></tr>'
        for c in coaches
    )
    early = any(int(c["years"][:4]) <= max(history.BURN_IN_SEASONS) for c in coaches)
    note = (f'\n      <p class="hint">Mean added leaves out {min(history.BURN_IN_SEASONS)}&ndash;{max(history.BURN_IN_SEASONS)}, '
            f'the first seasons rated, which have no preseason prior to measure against.</p>' if early else "")
    return f"""
    <section>
      <h2>Coaches</h2>{note}
      <div class="tablewrap"><table>
        <thead><tr><th>Coach</th><th>Years</th><th>Record</th><th class="num">Mean added</th></tr></thead>
        <tbody>{rows}</tbody>
      </table></div>
    </section>
"""


def _round_to_total(values: list[float], total: float, places: int = 1) -> list[float]:
    """Round ``values`` to ``places`` decimals so that they sum to ``total`` rounded.

    Largest remainder: round everything down, then hand the leftover units to the
    values that lost the most. The parts of a rating are printed next to the rating
    itself, and a column that is a tenth off its own total reads as an error.
    """
    unit = 10 ** places
    scaled = [v * unit for v in values]
    floors = [math.floor(x) for x in scaled]
    target = round(total * unit)
    leftover = target - sum(floors)
    order = sorted(range(len(values)), key=lambda i: scaled[i] - floors[i], reverse=True)
    if leftover < 0:
        order = order[::-1]
    step = 1 if leftover > 0 else -1
    for k in range(abs(leftover)):
        floors[order[k % len(order)]] += step if order else 0
    return [f / unit for f in floors]


def _minus_signed(value: float, places: int = 1) -> str:
    """+3.2 / \u22123.2 with a real minus sign, for text a reader will do arithmetic on."""
    return f"{value:+.{places}f}".replace("-", "\u2212")


def _displayed_power(team: dict) -> float:
    """The Power the page prints, to the tenth, exactly as the stat tile formats it."""
    return float(f"{team['power']:+.1f}")


def build_parts(team: dict, detail: dict) -> dict | None:
    """The displayed (rounded) pieces of a team's rating, summing to its displayed Power.

    ``margin``, ``opponents`` and ``prior`` sum to the Power tile. ``adds`` is one
    value per played game, and with ``prior`` they sum to it as well.
    """
    block = detail.get("decomposition")
    if not block:
        return None
    power = _displayed_power(team)
    margin, opponents, prior = _round_to_total(
        [block["marginTerm"], block["opponentTerm"], block["priorTerm"]], power
    )
    played = detail["played"]
    adds = _round_to_total([g["adds"] for g in played], power - prior) if played else []
    return {"margin": margin, "opponents": opponents, "prior": prior, "adds": adds, "power": power}


def _decomposition_section(team: dict, detail: dict, chrome: Chrome) -> str:
    """How the rating is built: games and the preseason prior, in the SRS article's form.

    Dropped, like every section here, when there is nothing to show it from.
    """
    block = detail.get("decomposition")
    parts = build_parts(team, detail)
    if not block or not parts:
        return ""
    n, w, ridge = block["n"], block["w"], block["ridge"]
    games = f"{n} game{'' if n == 1 else 's'}"
    ridge_text = f"{ridge:g}"
    prior_share = 1 - w

    if n == 0:
        intro = (f'<p class="hint">{esc(team["team"])} has played no games yet, so this rating is the '
                 f'preseason prior alone.</p>')
        rows = (f'<tr><td>Preseason prior</td><td class="num">&nbsp;</td><td class="num">&times; 100%</td>'
                f'<td class="num">{parts["prior"]:+.1f}</td></tr>')
    else:
        intro = (
            '<p class="hint"><strong>Power</strong> = <em>w</em> &times; (average margin counted + '
            'average opponent rating) + (1 &minus; <em>w</em>) &times; preseason prior, where '
            f'<em>w</em> = games &divide; (games + {ridge_text}). After {games}, <em>w</em> is {w:.0%}, '
            f'so the preseason prior is <strong>{prior_share:.0%}</strong> of this rating'
            f'{" &mdash; mostly preseason, for now" if prior_share >= 0.5 else ""}. '
            'Every game played shrinks that share.</p>'
        )
        tip_margin = ("A margin is counted after three adjustments: blowouts are compressed (a 56-point win "
                      "is not worth 56), the result is put on the rating scale, and the home-field edge the "
                      "model fitted is taken out. Hover a game's Adds below to see its numbers.")
        tip_opp = ("The plain average of the ratings of the opponents played &mdash; the same figure as "
                   "Schedule faced above, including opponents outside the rated field.")
        tip_prior = ("What the model expected before a game was played, put on the same scale as the "
                     "ratings. It counts for less with every game.")
        rows = (
            f'<tr><td title="{tip_margin}">Margin counted</td><td class="num">{block["avgMargin"]:+.1f} avg</td>'
            f'<td class="num">&times; {w:.0%}</td><td class="num">{parts["margin"]:+.1f}</td></tr>'
            f'<tr><td title="{tip_opp}">Opponents faced</td><td class="num">{block["avgOpponent"]:+.1f} avg</td>'
            f'<td class="num">&times; {w:.0%}</td><td class="num">{parts["opponents"]:+.1f}</td></tr>'
            f'<tr><td title="{tip_prior}">Preseason prior</td><td class="num">{block["prior"]:+.1f}</td>'
            f'<td class="num">&times; {prior_share:.0%}</td><td class="num">{parts["prior"]:+.1f}</td></tr>'
        )
    return f"""
    <section class="build">
      <h2>How this rating is built</h2>
      {intro}
      <div class="tablewrap"><table class="buildtable">
        <thead><tr><th>Part</th><th class="num">Value</th><th class="num">Weight</th><th class="num">Adds</th></tr></thead>
        <tbody>{rows}</tbody>
        <tfoot><tr><td colspan="3">Power</td><td class="num">{parts["power"]:+.1f}</td></tr></tfoot>
      </table></div>
      <p class="note">This explains how the model reached the number. The opponent ratings come out of
      the same fitted model, so it is not independent proof that the rating is right.</p>
    </section>
"""


def team_page(team: dict, payload: dict) -> str:
    chrome = chrome_for(payload)
    detail = payload["details"].get(team["team"], {"played": [], "upcoming": []})
    lookup = {t["team"]: t for t in payload["teams"]}

    def opponent_link(name: str) -> str:
        if name in lookup:
            return f'<a href="{slug(name)}.html">{esc(name)}</a>'
        return f'{esc(name)} <span class="fcs">{chrome.outsider}</span>'

    parts = build_parts(team, detail)
    block = detail.get("decomposition")

    def adds_cell(g: dict, shown: float) -> str:
        if not block:
            return ""
        denominator = f"{block['n']} + {block['ridge']:g}"
        tip = (f"Margin {_minus_signed(g['margin'], 0)} counts as {_minus_signed(g['counted'])}. "
               f"Opponent rated {_minus_signed(g['oppRating'])}. "
               f"({_minus_signed(g['counted'])} {_minus_signed(g['oppRating'])}) \u00f7 ({denominator}) "
               f"\u2248 {_minus_signed(g['adds'], 2)}")
        return f'<td class="num adds" title="{esc(tip)}">{shown:+.1f}</td>'

    shown_adds = parts["adds"] if parts else [None] * len(detail["played"])
    columns = 7 if block else 6
    played = "".join(f"""
      <tr>
        <td class="wk">{week_cell(g)}</td>
        <td class="site">{'at' if g['site'] == 'at' else ('vs' if g['site'] == 'vs' else 'N')}</td>
        <td class="opp">{opponent_link(g['opponent'])}</td>
        <td class="res"><span class="{'w' if g['won'] else 'l'}">{'W' if g['won'] else 'L'}</span> {g['scored']}&ndash;{g['allowed']}</td>
        <td class="num">{g['expected']:+.1f}</td>
        <td class="num perf {'over' if g['performance'] > 0 else 'under'}">{g['performance']:+.1f}</td>
        {adds_cell(g, shown)}
      </tr>""" for g, shown in zip(detail["played"], shown_adds)) or f'<tr><td colspan="{columns}" class="empty">No games played yet.</td></tr>'
    results_head = (
        '<th class="num">Expected</th><th class="num">Perf</th>'
        + ('<th class="num">Adds</th>' if block else "")
    )
    results_foot = (
        f'<tfoot><tr><td colspan="6">Preseason prior ({1 - block["w"]:.0%} of the rating)</td>'
        f'<td class="num">{parts["prior"]:+.1f}</td></tr>'
        f'<tr><td colspan="6">Power</td><td class="num">{parts["power"]:+.1f}</td></tr></tfoot>'
        if block and parts and detail["played"] else ""
    )
    results_hint = (
        '<strong>Expected</strong> is the margin the model\'s ratings imply for that matchup and site. '
        '<strong>Perf</strong> is how far the actual margin beat it &mdash; the result against '
        'expectation. <strong>Adds</strong> is a different question: how many points of Power the game '
        'contributes, counting its margin and the strength of the opponent together. A game can beat '
        'expectation and still add little, or the reverse. Adds, plus the preseason prior, sum to '
        'Power (figures are rounded so the column adds up). Hover an Adds figure for its arithmetic.'
        if block else
        '<strong>Expected</strong> is the margin the model\'s ratings imply for that matchup and site. '
        '<strong>Perf</strong> is how far the actual margin beat it &mdash; the '
        'number that moves a rating, rather than the win or loss alone.'
    )

    upcoming = "".join(f"""
      <tr>
        <td class="wk">{week_cell(g)}</td>
        <td class="site">{'at' if g['site'] == 'at' else ('vs' if g['site'] == 'vs' else 'N')}</td>
        <td class="opp">{opponent_link(g['opponent'])}</td>
        <td class="num">{g['expected']:+.1f}</td>
        <td class="num">{g['winProbability']:.0%}</td>
      </tr>""" for g in detail["upcoming"][:8]) or '<tr><td colspan="5" class="empty">Season complete.</td></tr>'

    best = detail.get("bestWin")
    worst = detail.get("worstLoss")
    highlights = []
    if best:
        highlights.append(f'<div class="hl"><span class="hll">Best win</span><span class="hlv">{esc(best["opponent"])} ({best["scored"]}&ndash;{best["allowed"]})</span></div>')
    if worst:
        highlights.append(f'<div class="hl"><span class="hll">Worst loss</span><span class="hlv">{esc(worst["opponent"])} ({worst["scored"]}&ndash;{worst["allowed"]})</span></div>')
    if detail.get("playedDifficulty") is not None:
        highlights.append(f'<div class="hl"><span class="hll">Schedule faced</span><span class="hlv">{detail["playedDifficulty"]:+.1f} avg opponent</span></div>')
    if detail.get("remainingDifficulty") is not None:
        highlights.append(f'<div class="hl"><span class="hll">Schedule ahead</span><span class="hlv">{detail["remainingDifficulty"]:+.1f} avg opponent</span></div>')

    candidate = ((payload.get("heisman") or {}).get("byTeam") or {}).get(team["team"])
    if candidate:
        highlights.append(f'<div class="hl" title="From the Heisman odds page: this team\'s most likely candidate."><span class="hll">Heisman</span>'
                          f'<span class="hlv"><a href="../heisman.html">{esc(candidate["player"])}</a> &middot; {_pct(candidate["win"])} to win</span></div>')

    roster = team.get("roster") or {}
    if roster.get("mode"):
        # Basketball: what is known about the roster, and how the preseason rating used it.
        if roster["mode"] == "roster" and roster.get("returning") is not None:
            text = f'{roster["returning"]:.0%} of last season\'s win shares &middot; #{roster["returningRank"]} of {roster["returningOf"]}'
            if roster["returning"] < 0.30:
                text += " &middot; counted against its preseason rating"
            highlights.append(f'<div class="hl" title="The share of last season\'s win shares produced by players still on the roster."><span class="hll">Returning production</span><span class="hlv">{text}</span></div>')
            newcomers = roster["incoming"]
            highlights.append(f'<div class="hl" title="What this roster\'s newcomers produced last season at other schools: the transfer portal."><span class="hll">Incoming production</span><span class="hlv">{newcomers:.1f} win shares from other schools\' players</span></div>')
        elif roster.get("veteranMinutes") is not None:
            highlights.append(f'<div class="hl" title="Rosters for this season are not posted yet, so the preseason rating leans on who was likely to leave: players in a fourth season or later, and players who were drafted."><span class="hll">Last season\'s minutes</span><span class="hlv">{roster["veteranMinutes"]:.0%} from fourth-year-plus players &middot; {roster["draftMinutes"]:.0%} from players drafted</span></div>')
        if roster.get("freshman"):
            highlights.append(f'<div class="hl" title="How highly the incoming recruits were rated, summed over the class."><span class="hll">Recruiting class</span><span class="hlv">#{roster["freshmanRank"]} in the country</span></div>')
    elif roster.get("talent") is not None:
        text = f'#{roster["talentRank"]} of {roster["talentOf"]}'
        if "talentGap" in roster:
            gap = roster["talentGap"]
            verdict = ("in line with it" if abs(gap) < 5
                       else "beating it" if gap > 0 else "short of it")
            text += (f' &middot; worth {roster["talentImplied"]:+.1f}, rated {team["power"]:+.1f}: {verdict}')
        highlights.append(f'<div class="hl" title="The 247Sports talent composite: roster quality built up over recruiting classes. It explains about a third of the variation in ratings, so a gap of a few points means little."><span class="hll">Roster talent</span><span class="hlv">{text}</span></div>')
    elif roster.get("talentNote"):
        highlights.append('<div class="hl"><span class="hll">Roster talent</span><span class="hlv">not comparable &mdash; recruiting rankings do not measure the service academies</span></div>')
    if not roster.get("mode") and roster.get("returning") is not None:
        text = f'{roster["returning"]:.0%} of last year\'s &middot; #{roster["returningRank"]} of {roster["returningOf"]}'
        if roster["returning"] < 0.25:
            text += ' &middot; counted against its preseason rating'
        highlights.append(f'<div class="hl" title="The share of last season\'s production, by predicted points added, still on the roster."><span class="hll">Returning production</span><span class="hlv">{text}</span></div>')

    body = f"""
  <article class="teampage" style="--team:{esc(team['color'])}">
    {_titles_banner(team, payload)}
    <div class="teamhead">
      {identity_mark(team, 46, depth=1)}
      <div>
        <h1>{esc(team['team'])}</h1>
        <p class="teamsub">{esc(team['conference'])} &middot; {team['wins']}&ndash;{team['losses']}
        {f"&middot; {conference_record(team)} in conference" if conference_record(team) else ""}
        {f"&middot; MRI Classic #{team['classicRank']}" if team.get('classicRank') else ""}</p>
      </div>
    </div>

    <div class="stats">
      <div class="stat"><span class="statl">Power</span><span class="statv">{team['power']:+.1f}</span><span class="statn">#{team['rank']} of {len(payload['teams'])}</span></div>
      <div class="stat"><span class="statl">R&eacute;sum&eacute;</span><span class="statv">{team['resume']:+.2f}</span><span class="statn">#{team['resumeRank']} &middot; wins above average</span></div>
      {_postseason_stat(team, payload)}
      {_trend_stat(team)}
    </div>

{_rooting_section(team, payload)}
    <div class="highlights">{''.join(highlights + _homefield_highlight(team, payload) + _hidden_highlight(team, payload))}</div>

{_decomposition_section(team, detail, chrome)}
    <section>
      <h2>Results</h2>
      <p class="hint">{results_hint}</p>
      <div class="tablewrap"><table class="results">
        <thead><tr><th>Wk</th><th></th><th>Opponent</th><th>Result</th>
        {results_head}</tr></thead>
        <tbody>{played}</tbody>{results_foot}
      </table></div>
    </section>

    <section>
      <h2>Remaining schedule</h2>
      <div class="tablewrap"><table>
        <thead><tr><th>Wk</th><th></th><th>Opponent</th>
        <th class="num">Projected</th><th class="num">Win prob</th></tr></thead>
        <tbody>{upcoming}</tbody>
      </table></div>
    </section>
{_hidden_team_section(team, payload)}{_coaches_section(team, payload)}{_history_section(team, payload)}
  </article>"""
    return page(f"{team['team']} — MRI {season_text(payload)}", body, payload, depth=1,
                description=f"{team['team']} MRI rating, schedule and game-by-game performance.")


def historical_team_page(name: str, payload: dict) -> str:
    """A team the archive remembers that isn't on the current field.

    Not team_page(): almost everything that function shows - live power,
    roster, this week's schedule, betting, coaches - assumes a team playing
    right now, which is exactly what this team isn't. What survives for a
    program that dropped to FCS, stopped fielding one, or left Division I-A
    outright is precisely what _history_section already builds, so this
    wraps that rather than building a second, thinner version of it.
    """
    chrome = chrome_for(payload)
    rows = (payload.get("history") or {}).get(name) or []
    last = max(rows, key=lambda r: r["season"])
    span = f"{min(r['season'] for r in rows)}–{last['season']}" if len(rows) > 1 else last["label"]

    body = f"""
  <article class="teampage">
    {_titles_banner({"team": name}, payload)}
    <div class="teamhead">
      <div>
        <h1>{esc(name)}</h1>
        <p class="teamsub">Not on the current {chrome.field} field &middot; last rated {esc(last['label'])}</p>
      </div>
    </div>
    <p class="hint">{esc(name)} was rated {len(rows)} season{'' if len(rows) == 1 else 's'} ({span}) and
    hasn't appeared in the {chrome.field} field since. Nothing here updates going forward &mdash;
    what follows is the complete record.</p>
    {_history_section({"team": name}, payload)}
  </article>"""
    return page(f"{name} — MRI {chrome.noun}", body, payload, depth=1,
                description=f"{name}'s MRI rating history: every season it was rated.")


# --------------------------------------------------------------------------
# coach pages - unlisted for now, see build_site.py. Never linked from any
# page above (no nav entry, no cross-link), so nothing here assumes it will
# be found except by the direct URL a build prints.
# --------------------------------------------------------------------------

def _coach_power_chart(seasons: list[dict]) -> str:
    """This coach's own career, Power by season, with a shaded band per school -
    "multiple stops sit on one timeline," per the plan. Same hand-built-SVG
    technique as ``_rank_chart``, not a shared function with it: this plots Power
    across possibly several teams, not one team's rank across its whole history.
    """
    points = [s for s in seasons if s["powerEnd"] is not None]
    if len(points) < 2:
        return ""
    seasons_x = [p["season"] for p in points]
    lo, hi = min(seasons_x), max(seasons_x)
    span = (hi - lo) or 1
    values = [p["powerEnd"] for p in points]
    vlo, vhi = min(values + [0.0]), max(values + [0.0])
    vspan = (vhi - vlo) or 1.0

    W, H = 720, 160
    L, R, T, B = 8, 8, 14, 22
    px = lambda s: L + (s - lo) / span * (W - L - R)
    py = lambda v: T + (1 - (v - vlo) / vspan) * (H - T - B)

    bands, seen_schools = [], []
    start = points[0]
    for earlier, later in zip(points, points[1:] + [None]):
        if later is None or earlier["school"] != later["school"]:
            x1, x2 = px(start["season"]) - 4, px(earlier["season"]) + 4
            shade = "var(--grid)" if len(seen_schools) % 2 == 0 else "transparent"
            bands.append(f'<rect x="{x1:.1f}" y="{T}" width="{x2 - x1:.1f}" height="{H - T - B}" fill="{shade}">'
                         f'<title>{esc(earlier["school"])}</title></rect>')
            seen_schools.append(earlier["school"])
            start = later if later is not None else start

    path = " ".join(f"{'M' if i == 0 else 'L'}{px(p['season']):.1f},{py(p['powerEnd']):.1f}" for i, p in enumerate(points))
    dots = "".join(
        f'<circle cx="{px(p["season"]):.1f}" cy="{py(p["powerEnd"]):.1f}" r="2.6" class="pt">'
        f'<title>{p["season"]} {esc(p["school"])}: {p["powerEnd"]:+.1f}</title></circle>'
        for p in points
    )
    return f"""
      <div class="rankchart">
        <svg viewBox="0 0 {W} {H}" role="img" aria-label="Power rating by season, shaded by school.">
          {"".join(bands)}
          <path d="{path}" fill="none" stroke="var(--series)" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>
          {dots}
        </svg>
        <p class="note">Power by season. Each shaded band is one school - hover it, or a point, for details.</p>
      </div>"""


def coaches_index_page(data: dict, payload: dict) -> str:
    """The coaches index - every active coach, sorted by hot seat, plus the two
    highlighted panels. Unlisted: see the module-level note above."""
    ranked = sorted(
        [r for r in data["index"] if r["hotSeat"] is not None], key=lambda r: -r["hotSeat"]
    )
    unranked = [r for r in data["index"] if r["hotSeat"] is None]

    def row(r: dict) -> str:
        change = ""
        if r["hotSeatChange"] is not None and abs(r["hotSeatChange"]) >= 0.005:
            change = f' <span class="muted">({r["hotSeatChange"]:+.0%})</span>'
        seat = f'{r["hotSeat"]:.0%}{change}' if r["hotSeat"] is not None else "&ndash;"
        added = f'{r["added"]:+.1f}' if r["added"] is not None else "&ndash;"
        vs_par = f'{r["vsPar"]:+.1f}' if r["vsPar"] is not None else "&ndash;"
        return (f'<tr><td class="opp">{esc(r["name"])}</td><td class="opp">{esc(r["school"])}</td>'
                f'<td class="wk">{r["tenureYear"]}</td><td class="res">{esc(r["record"])}</td>'
                f'<td class="num">{added}</td><td class="num">{vs_par}</td><td class="num">{seat}</td></tr>')

    def panel(title: str, rows: list[dict]) -> str:
        if not rows:
            return ""
        return f"""
    <section>
      <h2>{esc(title)}</h2>
      <div class="tablewrap"><table>
        <thead><tr><th>Coach</th><th>School</th><th>Yr</th><th>Record</th><th class="num">Added</th>
        <th class="num">vs. par</th><th class="num">Hot seat</th></tr></thead>
        <tbody>{"".join(row(r) for r in rows)}</tbody>
      </table></div>
    </section>"""

    warmest = ranked[:10]
    secure_pool = [r for r in ranked if r["tenureYear"] > 1]
    most_secure = secure_pool[-10:][::-1] if len(secure_pool) >= 10 else []

    body = f"""
  <article>
    <h1>Coaches</h1>
    <p class="hint">A model estimate of a coaching change, from what's known at this point in the
    season - not advocacy, and not a claim about what should happen. <a href="method.html">How it works</a>.</p>
    {panel("Warmest seats", warmest)}
    {panel("Most secure", most_secure)}
    <section>
      <h2>Every active coach</h2>
      <div class="tablewrap"><table>
        <thead><tr><th>Coach</th><th>School</th><th>Yr</th><th>Record</th><th class="num">Added</th>
        <th class="num">vs. par</th><th class="num">Hot seat</th></tr></thead>
        <tbody>{"".join(row(r) for r in ranked + unranked)}</tbody>
      </table></div>
    </section>
  </article>"""
    return page("Coaches — MRI", body, payload, description="Every active FBS head coach's hot-seat odds.")


def coach_detail_page(coach: dict, payload: dict) -> str:
    """One coach's career: table by season, the Power-by-season chart shaded by
    school, and (if they're currently coaching) this week's hot-seat number.
    Unlisted: see the module-level note above."""

    def num(v, fmt: str = "{:+.1f}") -> str:
        return fmt.format(v) if v is not None else "&ndash;"

    def season_row(s: dict) -> str:
        interim = ' <span class="muted">(interim)</span>' if s["interim"] else ""
        return (f'<tr><td class="wk">{s["season"]}</td>'
                f'<td class="opp">{esc(s["school"])}{interim}</td>'
                f'<td class="res">{esc(s["record"])}</td>'
                f'<td class="num">{num(s["powerEnd"])}</td><td class="num">{num(s["prior"])}</td>'
                f'<td class="num">{num(s["added"])}</td><td class="num">{num(s["vsPar"])}</td>'
                f'<td class="num">{num(s["resume"], "{:+.2f}")}</td></tr>')

    seat = (f'<div class="stat"><span class="statl">Hot seat</span><span class="statv">{coach["hotSeat"]:.0%}</span></div>'
            if coach.get("hotSeat") is not None else "")

    body = f"""
  <article>
    <h1>{esc(coach["name"])}</h1>
    <div class="stats">
      <div class="stat"><span class="statl">Career mean added</span><span class="statv">{num(coach["meanAdded"])}</span></div>
      <div class="stat"><span class="statl">Career mean vs. par</span><span class="statv">{num(coach["meanVsPar"])}</span></div>
      {seat}
    </div>
    {_coach_power_chart(coach["seasons"])}
    <section>
      <h2>By season</h2>
      <div class="tablewrap"><table>
        <thead><tr><th>Season</th><th>School</th><th>Record</th><th class="num">Power</th>
        <th class="num">Prior</th><th class="num">Added</th><th class="num">vs. par</th><th class="num">R&eacute;sum&eacute;</th></tr></thead>
        <tbody>{"".join(season_row(s) for s in coach["seasons"])}</tbody>
      </table></div>
      <p class="hint">Added is partly measured against the coach's own earlier work, since the prior is
      built from last season - vs. par compares against the program's normal level instead, to cover that.</p>
    </section>
  </article>"""
    return page(f"{coach['name']} — MRI Coaches", body, payload, depth=1,
                description=f"{coach['name']}'s career by season: Power, added, and vs. par.")


# --------------------------------------------------------------------------
# conference pages
# --------------------------------------------------------------------------

def conference_page(name: str, payload: dict) -> str:
    chrome = chrome_for(payload)
    members = [t for t in payload["teams"] if t["conference"] == name]
    classic_cell = (
        lambda t: f"""
        <td class="num muted">{t.get('classicRank') or '&ndash;'}</td>"""
    ) if chrome.with_classic else (lambda t: "")
    classic_head = '<th class="num">Classic</th>' if chrome.with_classic else ""
    rows = "".join(f"""
      <tr style="--team:{esc(t['color'])}">
        <td class="rk">{t['rank']}</td>
        <td class="tm"><span class="rule"></span>{identity_mark(t, 18, depth=1)}<a href="../team/{slug(t['team'])}.html">{esc(t['team'])}</a></td>
        <td class="rec">{t['wins']}&ndash;{t['losses']}</td>
        <td class="rec">{conference_record(t) or '<span class="muted">&ndash;</span>'}</td>
        <td class="num">{t['power']:+.1f}</td>
        <td class="num">{t['resume']:+.2f}</td>{classic_cell(t)}
      </tr>""" for t in members)

    entry = next((c for c in payload["conferences"] if c["conference"] == name), {})
    mean = sum(t["power"] for t in members) / len(members) if members else 0
    strength = entry.get("strength", mean)
    rank = next(
        (i + 1 for i, c in enumerate(payload["conferences"]) if c["conference"] == name), None
    )
    body = f"""
  <h1>{esc(name)}</h1>
  <p class="teamsub">{len(members)} teams &middot; strength {strength:+.1f}
  {f"&middot; #{rank} of {len(payload['conferences'])}" if rank else ""}
  &middot; mean power {mean:+.1f}</p>
  <div class="tablewrap"><table class="conftable">
    <thead><tr><th>#</th><th>Team</th><th>Rec</th><th title="Record in conference games">Conf.</th><th class="num">Power</th>
    <th class="num">R&eacute;sum&eacute;</th>{classic_head}</tr></thead>
    <tbody>{rows}</tbody>
  </table></div>"""
    return page(f"{name} — MRI {season_text(payload)}", body, payload, depth=1,
                description=f"{name} teams ranked by MRI power rating.")


def conferences_index(payload: dict) -> str:
    def card(c):
        return f"""
    <a class="confcard" href="conference/{slug(c['conference'])}.html">
      <span class="ccname">{esc(c['conference'])}</span>
      <span class="ccmean">{c.get('strength', c['mean']):+.1f}</span>
      <span class="ccmeta">{int(c['count'])} teams &middot; best {c['max']:+.1f}
      &middot; mean {c['mean']:+.1f}</span>
    </a>"""

    ranked = [c for c in payload["conferences"] if c.get("ranked", True)]
    unranked = [c for c in payload["conferences"] if not c.get("ranked", True)]
    cards = "".join(card(c) for c in ranked)
    loose = f"""
  <h2>Not conferences</h2>
  <p class="hint">Fewer than {common.MIN_RANKED} teams, so these are listed rather than
  ranked. Independents are the absence of a conference, and a two-team average of them
  is not a statement about any league.</p>
  <div class="confgrid">{''.join(card(c) for c in unranked)}</div>""" if unranked else ""
    body = f"""
  <h1>Conferences</h1>
  <p class="hint">Ranked by a top-weighted average of member ratings: each next-best
  team in a conference counts 10% less than the one above it. That measures quality
  at the top while still counting depth, and unlike a plain mean it does not punish
  an eighteen-team league for its tail. The plain mean is shown beside it.</p>
  <div class="confgrid">{cards}</div>{loose}"""
    return page(f"Conferences — MRI {season_text(payload)}", body, payload)


# --------------------------------------------------------------------------
# archive & methodology
# --------------------------------------------------------------------------

def archive_page(payload: dict) -> str:
    weeks = max(len(t["rankHistory"]) for t in payload["teams"])
    # Basketball's first rated week is not week one - a ranking of 365 teams off
    # three days of November play is noise, so those weeks are never published
    # and the column headings have to say which weeks these actually are.
    labels = payload.get("weeks") or list(range(1, weeks + 1))
    # Football's last column, once the bowls are played, is labelled rather than numbered.
    header = "".join(f"<th>{week_heading(labels[w] if w < len(labels) else w + 1)}</th>" for w in range(weeks))
    rows = []
    for spot in range(min(25, len(payload["teams"]))):
        cells = []
        for week in range(weeks):
            at_rank = [t for t in payload["teams"] if len(t["rankHistory"]) > week
                       and t["rankHistory"][week] == spot + 1]
            name = at_rank[0]["team"] if at_rank else "—"
            link = (f'<a href="team/{slug(name)}.html">{esc(name)}</a>'
                    if at_rank else '<span class="muted">—</span>')
            cells.append(f"<td>{link}</td>")
        rows.append(f'<tr><td class="rk">{spot + 1}</td>{"".join(cells)}</tr>')

    body = f"""
  <h1>Archive</h1>
  <p class="hint">What the ranking said at the end of each week. Ratings are recomputed
  from scratch each week rather than nudged, but the record of what they said is kept
  &mdash; a ranking that quietly rewrites its own history is not a record.</p>
  <div class="tablewrap"><table class="archive">
    <thead><tr><th>#</th>{header}</tr></thead>
    <tbody>{''.join(rows)}</tbody>
  </table></div>"""
    return page(f"Archive — MRI {season_text(payload)}", body, payload)


def season_slug(entry: dict) -> str:
    """The season page's filename, distinct for the retroactive MRI 2.0 track.

    2003-2019 has two ratings for the same season number - Classic (what
    published at the time) and, since the historical backfill, a retroactive
    MRI 2.0 calculation - so both cannot write ``season/<year>.html``. Every
    retroactive entry gets the suffix, including 1978-2002 where there is no
    Classic entry to collide with, so the rule stays one rule rather than
    "only when it would collide".
    """
    return f"{entry['season']}-mri2" if entry.get("retroactive") else str(entry["season"])


def seasons_index(payload: dict) -> str:
    """Every season the system has, newest first.

    Three tables, not one. The archive spans two ratings on two scales -
    Classic counts cumulative points where 150 is a great season, MRI 2.0
    counts points against an average team where +35 is - and a single sorted
    column would invite a comparison that is not available. The seam is shown
    rather than smoothed. The historical backfill adds a third: MRI 2.0
    computed retroactively for 1978-2019, seasons it never actually ran in -
    same scale as real-time MRI 2.0, so it shares that table's column
    headings, but kept in its own table rather than merged into either,
    because a retroactive number and a real-time one answer different
    questions even when the formula is identical.
    """
    chrome = chrome_for(payload)
    entries = payload.get("seasons") or []
    if not entries:
        return ""

    def table(rows, note, heading=None):
        if not rows:
            return ""
        second = rows[0].get("secondaryName")
        body = "".join(f"""
      <tr>
        <td class="rk"><a href="season/{season_slug(s)}.html">{esc(s['label'])}</a></td>
        <td class="opp">{esc(s['teams'][0]['team'])}{'*' if s['teams'][0].get('flagged') else ''}</td>
        <td class="rec">{s['teams'][0]['wins']}&ndash;{s['teams'][0]['losses']}</td>
        <td class="num">{s['teams'][0]['rating']:,.2f}</td>
        {f'<td class="num muted">{s["teams"][0]["secondary"]:,.2f}</td>' if second and s["teams"][0].get("secondary") is not None else ('<td class="num muted">&ndash;</td>' if second else '')}
        <td class="num muted">{s['rated']}</td>
      </tr>""" for s in rows if s["teams"])
        return f"""
  <h2>{esc(heading or rows[0]['system'])}</h2>
  <p class="hint">{note}</p>
  <div class="tablewrap"><table>
    <thead><tr><th>Season</th><th>Number one</th><th>Rec</th>
    <th class="num">{esc(rows[0]['ratingName'])}</th>
    {f'<th class="num">{esc(second)}</th>' if second else ''}
    <th class="num">Teams rated</th></tr></thead>
    <tbody>{body}</tbody>
  </table></div>"""

    modern = [s for s in entries if s["system"] == "MRI 2.0" and not s.get("retroactive")]
    retroactive = [s for s in entries if s["system"] == "MRI 2.0" and s.get("retroactive")]
    classic = [s for s in entries if s["system"] == "MRI Classic"]
    verified = [s for s in classic if s.get("matchesPublished")]
    # The cumulative caveat applies to both sports; the 2017 example does not,
    # and a note explaining a football workbook on the basketball page is just a
    # wrong sentence in an archive that exists to be trusted.
    published = [s for s in classic if s.get("source") == "published"]
    computed = [s for s in classic if s.get("source") == "computed"]
    if verified:
        provenance = ("recomputed from the game logs in Ben's own workbooks; "
                      f"{len(verified)} of these reproduce the published top 25 exactly")
    elif published and computed:
        provenance = (
            f"{len(published)} of these seasons are exactly as Ben published them; "
            f"the other {len(computed)} are years he never ran, with the same formula "
            "applied to them here"
        )
    elif computed:
        provenance = "seasons Ben never ran, with his formula applied to them here"
    else:
        provenance = "exactly as Ben published it at the time"
    example = (
        " 2017's workbook stops before the bowls, which is most of why its number "
        "looks small."
        if chrome.sport == "football" else ""
    )
    classic_note = (
        f"The original formula, {provenance}. Classic totals are cumulative, so a "
        f"season with more games scores higher for that reason alone.{example}"
        + (" The per-game column is the comparable one."
           if any(s.get("secondaryName") for s in classic) else "")
    )
    retro_flagged = any(t.get("flagged") for s in retroactive for t in s["teams"])
    retro_note = (
        "MRI 2.0 did not exist for these seasons - this is the same formula, computed "
        "after the fact from the same game logs (Classic's own workbooks for 2003-2019, "
        "the play-by-play feed for 1978-2002, before either existed). The first three "
        "seasons (1978-1980) start the rating chain cold, with no real prior behind them "
        "yet, so treat those as less settled than the rest."
        + (" An asterisk marks a team whose season was several games shorter than that "
           "year's typical schedule, for a reason not yet confirmed." if retro_flagged else "")
    )

    body = f"""
  <h1>Seasons</h1>
  <p class="hint">Every season MRI has rated, and what it said when the season was
  over. Two ratings, two scales, kept apart on purpose: Classic counts cumulative
  points, where a great season is around 150; MRI 2.0 counts points against an
  average {chrome.field} team, where a great season is around +35. A number from one
  cannot be read against a number from the other.</p>
  {table(modern, "Points against an average team &mdash; the current rating.")}
  {table(retroactive, retro_note, heading="MRI 2.0 — Retroactive")}
  {table(classic, classic_note)}"""
    return page(f"Seasons — MRI {chrome.noun}", body, payload,
                description=f"Every season of MRI {chrome.noun} ratings, back to the beginning.")


def season_page(entry: dict, payload: dict) -> str:
    """One season's final ranking."""
    chrome = chrome_for(payload)
    lookup = {t["team"]: t for t in payload["teams"]}
    historical = historical_team_names(payload)

    def name(team: str) -> str:
        # Every team on this page has a page of its own now: the current
        # field's own team page, or historical_team_page for a program that
        # has since moved or folded.
        if team in lookup or team in historical:
            return f'<a href="../team/{slug(team)}.html">{esc(team)}</a>'
        return esc(team)

    secondary = entry.get("secondaryName")
    rows = "".join(f"""
      <tr>
        <td class="rk">{t['rank']}</td>
        <td class="opp">{name(t['team'])}{'*' if t.get('flagged') else ''}</td>
        <td class="rec">{t['wins']}&ndash;{t['losses']}</td>
        <td class="num">{t['rating']:,.2f}</td>
        {f'<td class="num muted">{t["secondary"]:,.2f}</td>' if secondary and t.get("secondary") is not None else ('<td class="num muted">&ndash;</td>' if secondary else '')}
      </tr>""" for t in entry["teams"])

    checked = ""
    if entry.get("retroactive"):
        checked = ("""
  <p class="note">MRI 2.0 did not exist for this season - this is the same formula that
  rates the current one, computed after the fact from the season's game log.</p>""")
        if entry.get("burnIn"):
            checked += ("""
  <p class="note">One of the rating chain's first three seasons, with no real prior
  behind it yet - treat this one as less settled than the rest of the archive.</p>""")
    elif entry.get("matchesPublished"):
        checked = ("""
  <p class="note">This table was recomputed from the season's game log rather than
  copied from the workbook, and it reproduces the published top 25 exactly.</p>""")
    elif entry.get("source") == "published":
        checked = ("""
  <p class="note">Taken directly from the workbook Ben published at the time, not
  recomputed.</p>""")
    elif entry.get("source") == "computed" and entry["system"] == "MRI Classic":
        checked = ("""
  <p class="note">Ben never ran this season. These are his original formula's
  ratings computed here from the season's box scores, so they are what MRI Classic
  says about the year rather than a record of what it said at the time.</p>""")

    flagged_note = (
        """<p class="hint">* season was several games shorter than that year's typical
  schedule, for a reason not yet confirmed.</p>"""
        if any(t.get("flagged") for t in entry["teams"]) else ""
    )

    body = f"""
  <h1>{esc(entry['label'])}</h1>
  <p class="teamsub">{esc(entry['system'])} &middot; {entry['rated']} teams rated
  &middot; showing the top {len(entry['teams'])}</p>
  <div class="tablewrap"><table>
    <thead><tr><th>#</th><th>Team</th><th>Rec</th>
    <th class="num">{esc(entry['ratingName'])}</th>
    {f'<th class="num">{esc(secondary)}</th>' if secondary else ''}</tr></thead>
    <tbody>{rows}</tbody>
  </table></div>
  {checked}
  {flagged_note}
  <p class="hint"><a href="../seasons.html">All seasons</a></p>"""
    return page(f"{entry['label']} — MRI {chrome.noun}", body, payload, depth=1,
                description=f"Final MRI {chrome.noun} ratings for {entry['label']}.")


def betting_page(payload: dict, betting: dict, board: dict) -> str:
    """The betting page, led by the verdict rather than the card.

    A betting page that opens with picks and hides its record is a tout sheet.
    This one opens with the finding that the model loses against closing lines,
    because that is the most important true thing about it.
    """
    closing, opening = betting["closing"], betting["opening"]
    record_html = _record_section(payload["record"]) if payload.get("record") else ""

    def bucket_rows(rows, clv=False):
        out = []
        for r in rows:
            highlight = ' class="total"' if r["edge"] == "ALL" else ""
            beat = float(r["ats"]) >= betting["breakEven"]
            out.append(f"""<tr{highlight}>
              <td>{esc(r['edge'])}</td>
              <td class="num">{int(r['bets'])}</td>
              <td class="num {'over' if beat else 'under'}">{float(r['ats']):.1%}</td>
              <td class="num {'over' if float(r['units']) > 0 else 'under'}">{float(r['units']):+.1f}</td>
              {f'<td class="num">{float(r["clv"]):+.2f}</td>' if clv and r.get('clv') == r.get('clv') else ('<td class="num muted">&ndash;</td>' if clv else '')}
            </tr>""")
        return "".join(out)

    gradient = "".join(f"""<tr>
        <td>{esc(r['edge'])} pts</td><td class="num">{r['bets']}</td>
        <td class="num {'over' if r['clv'] > 0 else 'under'}">{r['clv']:+.2f}</td>
        <td class="num">{r['ats']:.1%}</td></tr>""" for r in opening["clvGradient"])

    seasons = "".join(f"""<tr><td>{r['season']}</td><td class="num">{r['bets']}</td>
        <td class="num">{r['ats']:.1%}</td>
        <td class="num {'over' if r['units'] > 0 else 'under'}">{r['units']:+.1f}</td>
        <td class="num {'over' if r['clv'] > 0 else 'under'}">{r['clv']:+.2f}</td></tr>"""
        for r in opening["bySeason"])

    flagged = board.get("flagged", [])
    card = "".join(f"""<tr>
        <td class="wk">{week_cell(g)}</td>
        <td class="opp">{esc(g['away'])} {'vs' if g['neutral'] else 'at'} {esc(g['home'])}</td>
        <td class="num">{g['predicted']:+.1f}</td>
        <td class="num">{(g['marketOpen'] if g['marketOpen'] is not None else g['market']):+.1f}</td>
        <td class="num perf {'over' if g['edge'] > 0 else 'under'}">{g['edge']:+.1f}</td>
        <td>{esc(g['side'])}</td></tr>""" for g in flagged[:15]) or \
        '<tr><td colspan="6" class="empty">No games on the current card.</td></tr>'

    set_aside = [g for g in board.get("games", []) if not g.get("confident")]
    aside_note = ""
    if set_aside:
        names = ", ".join(sorted({t for g in set_aside for t in g["unknownTeams"]}))
        aside_note = (f'<p class="note">{len(set_aside)} game(s) set aside because the model has '
                      f'no prior season for one side: {esc(names)}. An early-season "edge" against '
                      f'a team the model has never rated is ignorance, not an opinion.</p>')

    body = f"""
  <article class="prose">
  <h1>Betting</h1>

  <div class="verdict">
    <p class="vlead">This model does not beat closing lines.</p>
    <p>Across <strong>{closing['bets']:,} walk-forward bets</strong> from
    {betting['seasons'][0]}&ndash;{betting['seasons'][1]}, it went
    <strong>{closing['ats']:.1%}</strong> against the market's number. Break-even at
    &minus;110 is {betting['breakEven']:.2%}. That is <strong>{closing['units']:+.0f} units</strong>
    &mdash; not a near miss, a verdict.</p>
  </div>

  <p>That is the expected result and worth stating first. A closing spread is the
  sharpest number in sports, and a rating built from final scores is not going to
  out-argue thousands of people with money at stake. Anyone whose model beats closing
  lines by a point and a half is either wrong about their backtest or should not be
  publishing it.</p>

  <h2>Against the number the market opens at</h2>
  <p>Openers are a different question, because they are posted before the market has
  digested anything. Here the picture is better but not conclusive:
  <strong>{opening['ats']:.1%}</strong> over {opening['bets']:,} bets
  ({opening['units']:+.0f} units) across {opening['seasons'][0]}&ndash;{opening['seasons'][-1]},
  the only seasons for which opening lines exist.</p>
  <p>That carries <strong>p = {opening['pValue']}</strong>. It is not significant, and the
  best individual bucket does not survive correction for the number of buckets examined.
  Treat it as a hint.</p>

  <table class="compare wide">
    <thead><tr><th>Disagreement</th><th class="num">Bets</th><th class="num">ATS</th>
    <th class="num">Units</th><th class="num">CLV</th></tr></thead>
    <tbody>{bucket_rows(opening['buckets'], clv=True)}</tbody>
  </table>

  <h2>The one clean signal</h2>
  <p>Closing line value &mdash; whether the market moves toward your side after you bet
  &mdash; is the honest early indicator, because it converges in hundreds of bets where
  win-loss records need thousands. It rises steadily with the size of the disagreement:</p>

  <table class="compare wide">
    <thead><tr><th>Disagreement</th><th class="num">Bets</th><th class="num">Mean CLV</th>
    <th class="num">ATS</th></tr></thead>
    <tbody>{gradient}</tbody>
  </table>

  <p>A dose-response pattern across ordered bins is much harder to produce by chance than
  one good bucket, and it is positive in all three seasons. It says the market tends to
  drift toward this model's side after the opener &mdash; which is what genuine information
  looks like, and is the reason to keep measuring rather than to start betting.</p>

  <table class="compare wide">
    <thead><tr><th>Season</th><th class="num">Bets</th><th class="num">ATS</th>
    <th class="num">Units</th><th class="num">CLV</th></tr></thead>
    <tbody>{seasons}</tbody>
  </table>

  <h2>How much more would it take to know</h2>
  <p>To confirm a true 53.5% edge at conventional power would take roughly
  <strong>12,000 bets</strong> &mdash; about seventeen seasons of betting every game. Even a
  56% edge would need close to two full seasons. The honest conclusion is that this
  question cannot be settled from history. It can only be settled forward, which is what
  the card below is for.</p>

{record_html}
  <h2>This week</h2>
  <p class="note"><strong>Tracked, not recommended.</strong> These are the largest
  disagreements with the opening number. They are published so the record accumulates in
  public, including the losing weeks.</p>
  {aside_note}
  <div class="tablewrap"><table>
    <thead><tr><th>Wk</th><th>Game</th><th class="num">Model</th><th class="num">Open</th>
    <th class="num">Edge</th><th>Side</th></tr></thead>
    <tbody>{card}</tbody>
  </table></div>
  </article>"""
    return page(f"Betting — MRI {payload['season']}", body, payload,
                description="What the model says about the market, and how badly it has done.")



# --------------------------------------------------------------------------
# home field, stadium by stadium
# --------------------------------------------------------------------------

def _signed(value: float) -> str:
    return f"{value:+.1f}".replace("-", "&minus;")


def homefield_row(team: str, payload: dict) -> dict | None:
    """This team's stadium on the Home field page, with its total added up."""
    for row in (payload.get("homefield") or {}).get("stadiums", []):
        if row["team"] == team:
            return {**row, "total": payload["homeField"] + row["adjustment"]}
    return None


def _homefield_highlight(team: dict, payload: dict) -> list[str]:
    row = homefield_row(team["team"], payload)
    if not row:
        return []
    count = len(payload["homefield"]["stadiums"])
    return [f'<div class="hl" title="What a typical visit to {esc(row["venue"])} is worth to the home side: the '
            f'league\'s home field plus the trip and the crowd there. Describes the past; the model\'s lines use '
            f'the league number."><span class="hll">Home field</span><span class="hlv">'
            f'<a href="../homefield.html">{_signed(row["total"])} pts</a> &middot; {row["rank"]}{_ordinal(row["rank"])} '
            f'of {count}</span></div>']


def _ordinal(n: int) -> str:
    return "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


def homefield_page(payload: dict) -> str:
    """Toughest places to play, sorted by what a visit there costs.

    Led by the null result, the way the betting page is led by its verdict: no
    single stadium's crowd can be told apart from average, and none of this moved
    the model's lines. What does travel - altitude and distance - is why the list
    looks the way it does.
    """
    data = payload["homefield"]
    base = payload["homeField"]
    lookup = {t["team"] for t in payload["teams"]}
    t = data["travels"]

    def interval(pair):
        return f"{_signed(pair[0])} to {_signed(pair[1])}"

    rows = []
    for r in data["stadiums"]:
        name = (f'<a href="team/{slug(r["team"])}.html">{esc(r["team"])}</a>' if r["team"] in lookup
                else esc(r["team"]))
        facts = f'{r["elevation"]:,} ft' + (" &middot; dome" if r["dome"] else "")
        capacity = f'{r["capacity"]:,}' if r["capacity"] else "&ndash;"
        edge = (f'<span title="80% interval {interval(r["stadiumInterval"])}">{_signed(r["stadium"])}</span>'
                + (" *" if r["excludesZero"] else ""))
        rows.append(f"""<tr>
        <td class="wk">{r['rank']}</td>
        <td class="opp">{name}<br><span class="muted" title="{esc(r['city'])}, {esc(r['state'])}">{esc(r['venue'])}</span></td>
        <td class="num"><strong>{_signed(base + r['adjustment'])}</strong></td>
        <td class="num">{_signed(r['conditions'])}</td>
        <td class="num">{edge}</td>
        <td class="num">{facts}</td>
        <td class="num">{capacity}</td>
        <td class="num">{r['homeWins']}&ndash;{r['homeLosses']}</td></tr>""")

    top = data["stadiums"][:3]
    lead = ("No stadium's own home field can be told apart from average." if not data["anyExcludesZero"]
            else "A few stadiums stand out from average; they are starred below.")
    shipped = data["shipped"]
    body = f"""
  <article class="prose">
  <h1>Home field</h1>

  <div class="verdict">
    <p class="vlead">{lead}</p>
    <p>What differs from one place to the next is the trip. The toughest visits are
    {", ".join(esc(r["team"]) for r in top)}: a long way from anywhere, or a mile up, or both.
    The model's home field this season is <strong>{base:.1f} points</strong>; the list below
    is what a typical visit to each stadium has been worth on top of that.</p>
  </div>

  <p>This is a description of {data['seasons'][0]}&ndash;{data['seasons'][1]}, built from
  {data['games']:,} games between FBS teams. {"It was tested as a change to the model and passed, so the model's lines now use it." if shipped else
  "It was also tested as a change to the model &mdash; a different home field for every stadium and every trip &mdash; and did not predict games any better than one number for everyone, so the lines on this site still use one number."}</p>

  <h2>What travels</h2>
  <table class="compare wide">
    <thead><tr><th>Worth to the home side</th><th class="num">Points</th><th class="num">80% range</th></tr></thead>
    <tbody>
      <tr><td>Per 1,000 feet of climb</td><td class="num">{_signed(t['altitude']['points'])}</td>
        <td class="num">{interval(t['altitude']['interval80'])}</td></tr>
      <tr><td>Per 1,000 extra miles</td><td class="num">{_signed(t['travel']['points'])}</td>
        <td class="num">{interval(t['travel']['interval80'])}</td></tr>
      <tr><td>Kickoff before 11am on the visitor's clock</td><td class="num">{_signed(t['bodyClock']['points'])}</td>
        <td class="num">{interval(t['bodyClock']['interval80'])}</td></tr>
      <tr><td>Empty stands (2020, against every other season)</td><td class="num">{_signed(t['crowd2020']['points'])}</td>
        <td class="num">{interval(t['crowd2020']['interval80'])}</td></tr>
    </tbody>
  </table>
  <p>Altitude and distance are clear. The early kickoff that is supposed to catch a West
  Coast team asleep is not: its range runs well either side of zero. The empty stands of
  2020 are the one clean measure of what a crowd is worth &mdash; home teams gave up about
  {abs(t['crowd2020']['points']):.0f} points of their edge that year. Outside 2020 home field has
  held steady, {_signed(data['trendPerDecade'])} points a decade.</p>

  <h2>Every stadium</h2>
  <p class="hint"><strong>Home field</strong> is the total a visitor faces: the model's
  {base:.1f} points, plus <strong>trip &amp; crowd</strong> (how far and how high visitors
  have come, and how full the stands usually are, against the average stadium), plus the
  <strong>stadium</strong>'s own edge &mdash; how much better its team has played there than
  on the road, beyond all that. That last number is shrunk hard toward zero: a stadium sees
  about six FBS visitors a year, and games vary by sixteen points, so eighty games pin a
  stadium down to within two points at best while real stadiums differ by about
  {data['stadiumSpread']:.1f}. Hover it for the 80% range.
  {"Starred rows are the ones whose range clears zero." if data["anyExcludesZero"] else "No range clears zero."}</p>
  </article>

  <div class="tablewrap hftable"><table>
    <thead><tr><th>#</th><th>Team &middot; stadium</th><th class="num">Home field</th>
    <th class="num">Trip &amp; crowd</th><th class="num">Stadium</th><th class="num">Elevation</th>
    <th class="num">Capacity</th><th class="num">Home since {data['seasons'][0]}</th></tr></thead>
    <tbody>{"".join(rows)}</tbody>
  </table></div>
  <p class="note">Teams with fewer than ten home games against FBS opponents since
  {data['seasons'][0]} are left off. Home records count every opponent, FCS included, and run
  through this season's games so far.</p>"""
    return page(f"Home field — MRI {payload['season']}", body, payload,
                description="Toughest places to play in college football: what a trip to each stadium costs.")



# --------------------------------------------------------------------------
# season simulation, weekly slate, and the public record
# --------------------------------------------------------------------------

def _pct(value, *, signed: bool = False) -> str:
    """A probability as people read it: no false precision at either end."""
    if value is None:
        return "&ndash;"
    v = float(value)
    if signed:
        points = v * 100
        if abs(points) < 0.05:
            return "0"
        return f"{points:+.0f}" if abs(points) >= 10 else f"{points:+.1f}"
    if v < 0.0005:
        return "&lt;0.1%"
    if v < 0.10:
        return f"{v:.1%}"
    if v >= 0.995:                       # would print as "100%", which it is not
        return "&gt;99%"
    return f"{v:.0%}"


def _record_text(wins, losses) -> str:
    return f"{int(wins)}&ndash;{int(losses)}"


_SIM_SCRIPT = '''
<script>
(function () {
  var body = document.querySelector('#simtable tbody');
  var items = Array.prototype.slice.call(body.children);
  var conf = document.getElementById('conf'), sort = document.getElementById('sort');
  var live = document.getElementById('live'), none = document.getElementById('none');
  function apply() {
    var key = sort.value, want = conf.value, shown = 0;
    var ordered = items.slice().sort(function (a, b) {
      if (key === 'rank') return a.dataset.rank - b.dataset.rank;
      return b.dataset[key] - a.dataset[key];
    });
    ordered.forEach(function (row, i) {
      var chance = parseFloat(row.dataset.field) > 0.0005 || parseFloat(row.dataset.champ) > 0.005;
      var ok = (!want || row.dataset.conf === want) && (!live.checked || chance);
      row.hidden = !ok;
      if (ok) { shown++; row.firstElementChild.textContent = shown; }
      body.appendChild(row);
    });
    none.hidden = shown > 0;
  }
  conf.addEventListener('change', apply);
  sort.addEventListener('change', apply);
  live.addEventListener('change', apply);
  apply();
})();
</script>'''


def _cfp_check_section(check: dict, teams: dict) -> str:
    """The frozen pre-reveal projection beside the committee's real bracket."""
    def link(name):
        return f'<a href="team/{slug(name)}.html">{esc(name)}</a>' if name in teams else esc(name)

    def reach(row, key, index):
        """A probability, marked once the team's fate for that round is known."""
        value = row[key]
        text = _pct(value)
        if row["stage"] > index:
            return f'<span class="over">{text} &#10003;</span>'
        if row["out"]:
            return f'<span class="under">{text} &#10007;</span>'
        return text

    rows = []
    for r in check["rows"]:
        inn = ('<span class="over">in</span>' if r["predictedIn"] else '<span class="under">not in our 12</span>')
        seed_note = "bye" if r["hadBye"] else "hosts" if r["seed"] <= 8 else "road"
        if r["hadBye"] != r["predictedBye"]:
            seed_note += " (we missed it)" if r["hadBye"] else " (we had a bye)"
        rows.append(f"""<tr>
          <td class="rk">{r['seed']}</td>
          <td class="opp"><span class="nmcell">{link(r['team'])}</span>
            <span class="muted sub">{esc(r['bid'] or '')}</span></td>
          <td class="num prob"><span class="pbar" style="width:{(r['playoff'] or 0) * 64:.0f}px"></span>{_pct(r['playoff'])}</td>
          <td class="num">{inn}</td>
          <td class="num">{_pct(r['bye'])}</td>
          <td class="num">{esc(seed_note)}</td>
          <td class="num">{reach(r, 'quarterfinal', 1)}</td>
          <td class="num">{reach(r, 'semifinal', 2)}</td>
          <td class="num">{reach(r, 'final', 3)}</td>
          <td class="num">{reach(r, 'title', 4)}</td>
        </tr>""")

    missed = "".join(f"<li>{link(m['team'])} <span class=\"gv\">we gave {_pct(m['playoff'])}; left out</span></li>"
                     for m in check["missed"]) or '<li class="empty">None.</li>'
    surprise = "".join(f"<li>{link(m['team'])} <span class=\"gv\">we gave {_pct(m['playoff'])}; seeded {m['seed']}</span></li>"
                       for m in check["surprises"]) or '<li class="empty">None.</li>'
    games = (f"{check['gamesPlayed']} playoff game{'s' if check['gamesPlayed'] != 1 else ''} played so far."
             if check["gamesPlayed"] else "No playoff games played yet: the round columns fill in as they are.")
    return f"""
  <h2 id="check">{check['season']} playoff field: what we said, what the committee did</h2>
  <p class="lead">The simulation below was frozen on {esc(check['frozen'])}, before the committee revealed the bracket,
  and is kept exactly as published. It named <strong>{check['fieldHits']} of the {check['fieldSize']}</strong> teams
  (it expected {check['expectedHits']:.1f} of its own picks to land, counting every chance as a chance) and
  <strong>{check['byeHits']} of the 4</strong> byes. Scored over every FBS team, its field odds had a Brier of
  {check['brier']:.3f} against {check['baseBrier']:.3f} for knowing nothing but the base rate.</p>
  <div class="grid two">
    <section class="panel"><p class="ptitle">We had them in; the committee did not</p><ul class="list">{missed}</ul></section>
    <section class="panel"><p class="ptitle">The committee had them in; we did not</p><ul class="list">{surprise}</ul></section>
  </div>
  <p class="hint">Byes: we expected {', '.join(esc(t) for t in check['byeMisses']) or 'no one wrongly'} to get one and did not
  see {', '.join(esc(t) for t in check['byeSurprises']) or 'any surprise'} getting one.
  Last team in, per the committee: {esc(check['lastIn'] or 'n/a')}. {games}</p>
  <section class="panel">
    <div class="tablewrap"><table class="simtable">
      <thead><tr><th class="rk">Seed</th><th>Team</th><th class="num">Our field odds</th><th class="num">Our 12?</th>
      <th class="num">Our bye odds</th><th class="num">Actual</th>
      <th class="num" title="Chance to reach the quarterfinals, as we had it">QF</th>
      <th class="num" title="Chance to reach the semifinals">SF</th>
      <th class="num" title="Chance to reach the title game">Final</th>
      <th class="num" title="Chance to win the title">Title</th></tr></thead>
      <tbody>{''.join(rows)}</tbody>
    </table></div>
  </section>
  <p class="muted">Bracket as reported by <a href="{esc(check['source'])}">CBS Sports</a>. Our numbers are
  pre-reveal and are not recomputed after it. A &#10003; or &#10007; marks a round once it is decided.</p>
"""


def _playoff_section(playoff: dict, teams: dict) -> str:
    """Championship odds from the real bracket: every seed's chance to reach each round, and the games still ahead."""
    def link(name):
        return f'<a href="team/{slug(name)}.html">{esc(name)}</a>' if name in teams else esc(name)

    ordered = sorted(playoff["teams"].items(), key=lambda kv: (-kv[1]["title"], kv[1]["seed"]))
    rows = []
    for name, o in ordered:
        change = o.get("titleChange")
        chip = ""
        if change is not None and abs(change) >= 0.0005:
            chip = f'<span class="{"over" if change > 0 else "under"}">{_pct(change, signed=True)}</span>'
        elif change is not None:
            chip = '<span class="muted">0</span>'
        out = o["state"] == "out"
        cells = "".join(
            f'<td class="num">{"&ndash;" if out else _pct(o[k])}</td>' for k in ("semifinal", "final"))
        rows.append(f"""<tr{' class="muted"' if out else ''}>
          <td class="rk">{o['seed']}</td>
          <td class="opp"><span class="nmcell">{link(name)}</span> <span class="muted sub">{esc(o['detail'])}</span></td>
          {cells}
          <td class="num prob"><span class="pbar alt" style="width:{min(o['title'] * 2, 1) * 64:.0f}px"></span>{'&ndash;' if out else _pct(o['title'])}</td>
          <td class="num">{chip}</td>
        </tr>""")

    ahead = [g for g in playoff["games"] if not g["played"]]
    done = [g for g in playoff["games"] if g["played"]]

    def matchup(g):
        site = "neutral site" if g["neutral"] else f"at {esc(g['home'])}"
        p = g.get("homeWinProbability")
        odds = (f'<span class="gv">{link(g["home"])} {_pct(p)}</span>' if p is not None else "")
        return f'<li><span class="gnm">{esc(g["roundName"])}: {link(g["away"])} vs {link(g["home"])}</span> <span class="muted sub">{site}</span> {odds}</li>'

    def result(g):
        return (f'<li><span class="gnm">{link(g["winner"])} {g["homeScore"] if g["winner"] == g["home"] else g["awayScore"]}'
                f'&ndash;{g["awayScore"] if g["winner"] == g["home"] else g["homeScore"]} {link(g["loser"])}</span>'
                f' <span class="muted sub">{esc(g["roundName"])}</span></li>')

    ahead_html = "".join(matchup(g) for g in ahead) or '<li class="empty">No games left.</li>'
    done_html = "".join(result(g) for g in done) or '<li class="empty">No playoff games played yet.</li>'
    if playoff["complete"]:
        champ = next((n for n, o in playoff["teams"].items() if o["state"] == "champion"), None)
        lead = (f"The playoff is over and <strong>{link(champ)}</strong> won it." if champ
                else "The playoff is over.")
    else:
        leader, lo = ordered[0]
        lead = (f"The 12-team bracket played out from the committee's real seeds, with every finished game held as it "
                f"happened. <strong>{link(leader)}</strong> is the favorite at {_pct(lo['title'])}.")
    return f"""
  <h2 id="playoff">Championship odds</h2>
  <p class="lead">{lead} {playoff['gamesPlayed']} of {playoff['gamesPlayed'] + playoff['gamesLeft']} games played so far;
  re-run after every one. The change column compares with {esc(playoff['comparedTo'])}.</p>
  <section class="panel">
    <div class="tablewrap"><table class="simtable">
      <thead><tr><th class="rk">Seed</th><th>Team</th>
      <th class="num" title="Chance to win the quarterfinal and reach the semifinals">Semifinal</th>
      <th class="num" title="Chance to reach the national championship game">Final</th>
      <th class="num" title="Chance to win the national championship">Title</th>
      <th class="num" title="Change in title chance since the last comparison point, in points">&Delta;</th></tr></thead>
      <tbody>{''.join(rows)}</tbody>
    </table></div>
  </section>
  <div class="grid two">
    <section class="panel"><p class="ptitle">Still to play</p><ul class="list">{ahead_html}</ul></section>
    <section class="panel"><p class="ptitle">Played</p><ul class="list">{done_html}</ul></section>
  </div>
  <p class="muted">{playoff['sims']:,} runs of the bracket from each team's current power rating. Game noise as in the
  season simulation; first-round games were hosted by the higher seed, everything after is at a neutral site.
  The season simulation's earlier numbers stay on this page below.</p>
"""


def simulation_page(payload: dict) -> str:
    sim = payload["sim"]
    odds = sim["teams"]
    teams = {t["team"]: t for t in payload["teams"]}
    details = payload.get("details") or {}
    n = sim["sims"]

    # Where each team's remaining schedule sits: the average power of the
    # opponents still to play, ranked hardest first.
    remaining = {t: d.get("remainingDifficulty") for t, d in details.items()
                 if d.get("remainingDifficulty") is not None}
    hardest = {t: i + 1 for i, t in enumerate(sorted(remaining, key=lambda t: -remaining[t]))}

    ordered = sorted(odds, key=lambda t: (-odds[t]["playoff"], -odds[t]["title"], teams[t]["rank"]))
    rows = []
    for position, name in enumerate(ordered, 1):
        o, team = odds[name], teams[name]
        change = o.get("playoffChange")
        chip = ""
        if change is not None and abs(change) >= 0.0005:
            kind = "over" if change > 0 else "under"
            chip = f'<span class="{kind}">{_pct(change, signed=True)}</span>'
        elif change is not None:
            chip = '<span class="muted">0</span>'
        difficulty = remaining.get(name)
        rows.append(f"""<tr data-conf="{esc(team['conference'])}" data-field="{o['playoff']}"
            data-title="{o['title']}" data-champ="{o['conferenceTitle']}" data-wins="{o['projectedWins']}"
            data-rank="{team['rank']}" data-left="{difficulty if difficulty is not None else -99}">
          <td class="rk">{position}</td>
          <td class="opp"><span class="nmcell">{identity_mark(team, 18)}<a href="team/{slug(name)}.html">{esc(name)}</a></span>
            <span class="muted sub">{esc(team['conference'])}</span></td>
          <td class="num">{_record_text(team['wins'], team['losses'])}</td>
          <td class="num">{o['projectedWins']:.1f}&ndash;{o['projectedLosses']:.1f}</td>
          <td class="num">{o['gamesLeft']}</td>
          <td class="num" title="{('Hardest remaining schedule: #%d of %d' % (hardest[name], len(hardest))) if name in hardest else ''}">{f'{difficulty:+.1f}' if difficulty is not None else '&ndash;'}</td>
          <td class="num">{_pct(o['conferenceTitle']) if team['conference'] not in ('FBS Independent', 'Independent') else '&ndash;'}</td>
          <td class="num prob"><span class="pbar" style="width:{o['playoff'] * 64:.0f}px"></span>{_pct(o['playoff'])}</td>
          <td class="num">{_pct(o['bye'])}</td>
          <td class="num prob"><span class="pbar alt" style="width:{min(o['title'] * 4, 1) * 64:.0f}px"></span>{_pct(o['title'])}</td>
          <td class="num">{chip}</td>
        </tr>""")

    conferences = []
    for c in sorted({t["conference"] for t in teams.values()}):
        members = sorted((t for t in teams.values() if t["conference"] == c),
                         key=lambda t: -odds[t["team"]]["conferenceTitle"])
        if c in ("FBS Independent", "Independent"):
            continue
        top = members[:3]
        line = " &middot; ".join(
            f'<a href="team/{slug(t["team"])}.html">{esc(t["team"])}</a> {_pct(odds[t["team"]]["conferenceTitle"])}'
            for t in top)
        conferences.append(f"""
    <div class="confcard">
      <span class="ccname">{esc(c)}</span>
      <span class="ccmeta">{line}</span>
    </div>""")

    movers = ""
    if sim.get("hasHistory"):
        changed = [t for t in ordered if odds[t].get("playoffChange") is not None]
        up = sorted(changed, key=lambda t: -odds[t]["playoffChange"])[:5]
        down = sorted(changed, key=lambda t: odds[t]["playoffChange"])[:5]

        def mover_rows(names):
            return "".join(
                f"""<li><a class="gnm" href="team/{slug(t)}.html">{esc(t)}</a>
                <span class="gv">{_pct(odds[t]['playoff'])} <em>{_pct(odds[t]['playoffChange'], signed=True)}</em></span></li>"""
                for t in names if abs(odds[t]["playoffChange"]) >= 0.0005
            ) or '<li class="empty">No movement yet.</li>'

        movers = f"""
  <div class="grid two">
    <section class="panel"><p class="ptitle">Gaining since last week</p><ul class="list">{mover_rows(up)}</ul></section>
    <section class="panel"><p class="ptitle">Losing since last week</p><ul class="list">{mover_rows(down)}</ul></section>
  </div>"""

    options = "".join(f'<option value="{esc(c["conference"])}">{esc(c["conference"])}</option>'
                      for c in payload["conferences"])
    backtest = payload.get("simBacktest")
    check = ""
    if backtest:
        model = backtest["variants"]["model"]
        check = (f"""<p class="note">Checked against history: run as of weeks {', '.join(str(w) for w in backtest['weeks'][:-1])}
        and {backtest['weeks'][-1]} of {backtest['seasons'][0]}&ndash;{backtest['seasons'][1]}, its chance of a
        top-12 finish scored a Brier of {model['brier']:.3f} against {backtest['baseBrier']:.3f} for
        knowing nothing but the base rate. <a href="method.html#simulation">How it is built and how it did.</a></p>""")

    cfp_check = _cfp_check_section(payload["cfpCheck"], teams) if payload.get("cfpCheck") else ""
    playoff = _playoff_section(payload["playoff"], teams) if payload.get("playoff") else ""
    body = f"""
  <article class="prose wide">
  <h1>Season simulation</h1>
  <p class="lead">The rest of the {payload['season']} schedule played out {n:,} times from the ratings
  as of {esc(period_text(payload))}: standings settled, the ten conference championship games played, a
  committee ranking produced, the 12-team field picked under this year's rules, and the bracket
  played through. The columns are how often each thing happened.</p>
  <p class="hint"><strong>Playoff</strong> is making the field &mdash; the four power-conference
  champions, the best team from the other six conferences, Notre Dame if it is ranked in the top 12,
  and the highest-ranked rest. <strong>Bye</strong> is a top-four seed. <strong>Title</strong> is winning
  the whole thing. Ratings are treated as estimates, not facts, so early in the season the range is wide.</p>
  {playoff}
  {check}
  {cfp_check}

  <section class="panel">
    <div class="panelhead">
      <p class="ptitle">Every team</p>
      <div class="controls">
        <label class="sr">Conference<select id="conf"><option value="">All conferences</option>{options}</select></label>
        <label class="sr">Sort<select id="sort">
          <option value="field">By playoff chance</option>
          <option value="title">By title chance</option>
          <option value="champ">By conference title</option>
          <option value="wins">By projected wins</option>
          <option value="left">By hardest schedule left</option>
          <option value="rank">By power</option>
        </select></label>
        <label class="chk"><input type="checkbox" id="live" checked> Only teams with a chance</label>
      </div>
    </div>
    <div class="tablewrap"><table id="simtable" class="simtable">
      <thead><tr><th class="rk">#</th><th>Team</th><th class="num">Rec.</th><th class="num" title="Projected final regular-season record">Proj.</th>
      <th class="num" title="Games remaining">Left</th><th class="num" title="Average power of the opponents still to play">Sched. left</th>
      <th class="num">Conf. title</th><th class="num">Playoff</th><th class="num">Bye</th><th class="num">Title</th>
      <th class="num" title="Change in playoff chance since last week, in points">&Delta;</th></tr></thead>
      <tbody>{''.join(rows)}</tbody>
    </table></div>
    <p class="empty" id="none" hidden>No teams match that filter.</p>
  </section>
{movers}
  <h2>Conference races</h2>
  <div class="confgrid">{''.join(conferences)}</div>

  <h2>What this does not know</h2>
  <p>It knows scores, not injuries: a starting quarterback lost next week changes a team's
  chances and this page will not see it until the results show it. Conference tiebreakers are
  simplified to a coin flip after conference wins, so a two-way tie's odds are slightly off. And
  the committee is modelled from what it has valued in past years &mdash; résumé far more than
  strength &mdash; not asked.</p>
  <p class="muted">Deterministic for a given set of results and ratings: the same inputs give the
  same page, so it changes when something happened and not otherwise.</p>
  </article>"""
    body += _SIM_SCRIPT
    return page(f"Season simulation — MRI {season_text(payload)}", body, payload,
                description="Playoff, bye and title odds from simulating the rest of the season.")


def _favorite(predicted: float | None, home: str, away: str) -> str:
    """'Texas Tech −8.1' from a home-perspective margin."""
    if predicted is None:
        return "&ndash;"
    if abs(predicted) < 0.05:
        return "Pick'em"
    team = home if predicted > 0 else away
    return f"{esc(team)}&nbsp;&minus;{abs(predicted):.1f}"


def _matchup(g: dict, teams: dict, up: str = "") -> str:
    def side(name):
        team = teams.get(name)
        rank = f'<span class="rkchip">#{team["rank"]}</span> ' if team and team["rank"] <= 25 else ""
        mark = identity_mark(team, 16, up.count("../")) if team else ""
        label = (f'<a href="{up}team/{slug(name)}.html">{esc(name)}</a>' if team else esc(name))
        return f'<span class="nmcell">{mark}{rank}{label}</span>'
    joiner = "vs" if g["neutral"] else "at"
    return f'<span class="mu">{side(g["away"])} <span class="muted">{joiner}</span> {side(g["home"])}</span>'


_SLATE_SLOTS = (("Early", 1500), ("Afternoon", 1900), ("Prime time", 2200), ("Late night", 9999))


def _slate_slot(g: dict) -> str:
    """Kickoff window for grouping a day's games: the ledger's section headers."""
    if g["sort"] == "9999":
        return "Time TBD"
    when = int(g["sort"])
    return next(name for name, before in _SLATE_SLOTS if when < before)


def _short_favorite(value: float | None, g: dict, teams: dict) -> str:
    """'OSU −30.3': the favourite by abbreviation, so a line fits on one line."""
    if value is None:
        return '<span class="muted">&ndash;</span>'
    if abs(value) < 0.05:
        return "PK"
    name = g["home"] if value > 0 else g["away"]
    abbr = (teams.get(name) or {}).get("abbreviation") or name
    return f'<span title="{esc(name)}">{esc(abbr)}</span>&nbsp;&minus;{abs(value):.1f}'


def _lab(hex_colour: str) -> tuple[float, float, float] | None:
    """CIE L*a*b* for a '#rrggbb' colour, the space in which distance matches what the eye sees."""
    h = (hex_colour or "").lstrip("#")
    if len(h) != 6:
        return None
    try:
        rgb = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    except ValueError:
        return None
    r, g, b = (((c + 0.055) / 1.055) ** 2.4 if c > 0.04045 else c / 12.92 for c in rgb)
    x = (r * 0.4124 + g * 0.3576 + b * 0.1805) / 0.95047
    y = r * 0.2126 + g * 0.7152 + b * 0.0722
    z = (r * 0.0193 + g * 0.1192 + b * 0.9505) / 1.08883
    f = lambda t: t ** (1 / 3) if t > 0.008856 else 7.787 * t + 16 / 116          # noqa: E731
    return 116 * f(y) - 16, 500 * (f(x) - f(y)), 200 * (f(y) - f(z))


def _colour_distance(a: str, b: str) -> float:
    la, lb = _lab(a), _lab(b)
    if la is None or lb is None:
        return 100.0
    return sum((i - j) ** 2 for i, j in zip(la, lb)) ** 0.5


# Two team colours closer than this read as one bar - Utah and Iowa State are both about #c00 red.
COLOUR_CLASH = 28.0


def _matchup_colours(g: dict, teams: dict) -> tuple[str, str]:
    """(away, home) bar colours. When the two clash, the underdog switches to its alternate colour -
    or to neutral grey when the alternate is also too close, or is near-white or near-black and so
    would vanish into the page in one theme or the other."""
    team = lambda n: teams.get(n) or {}                                             # noqa: E731
    away, home = team(g["away"]).get("color"), team(g["home"]).get("color")
    if not away or not home or _colour_distance(away, home) >= COLOUR_CLASH:
        return away or "var(--muted)", home or "var(--muted)"
    dog_is_home = g["homeWinProbability"] < 0.5
    favourite = away if dog_is_home else home
    alternate = team(g["home"] if dog_is_home else g["away"]).get("altColor")
    lab = _lab(alternate) if alternate else None
    usable = lab is not None and 12 <= lab[0] <= 92 and _colour_distance(alternate, favourite) >= COLOUR_CLASH
    swapped = alternate if usable else "var(--muted)"
    return (away, swapped) if dog_is_home else (swapped, home)


def _win_bar(g: dict, teams: dict) -> str:
    """Each side's win chance as one bar in the two teams' colours, away on the left."""
    away_p = 1 - g["homeWinProbability"]
    away_colour, home_colour = (esc(c) for c in _matchup_colours(g, teams))
    return (f'<div class="slwin" title="{esc(g["away"])} {_pct(away_p)} &middot; {esc(g["home"])} '
            f'{_pct(g["homeWinProbability"])}"><i style="width:{away_p * 100:.1f}%;background:{away_colour}"></i>'
            f'<i style="flex:1;background:{home_colour}"></i></div>')


def _stake_bar(g: dict, teams: dict, *, short: bool, bids: bool = False, title: bool = False) -> str:
    """The team with the most riding on the game, drawn as the range between a loss and a win with its chance now marked.

    The current chance is what makes the other two readable: "20% -> 60%" looks like a team swinging between two
    extremes; the tick shows it is in the middle of that range. An older payload without it still gets the range.
    Football's stakes are playoff chances; basketball's (``bids``) are chances of an NCAA Tournament bid. In the
    postseason (``title``) the field is set, so a College Football Playoff game moves a championship chance and
    every other bowl moves nothing.
    """
    s = g.get("stake")
    if bids and not s:
        # No figure is not the same as no stakes: the simulation gives none for conference-tournament games
        # (where an automatic bid rides on every one), none once the NCAA field is set, none before Christmas.
        return '<span class="muted small">&ndash;</span>'
    if title and (g.get("event") or {}).get("kind") != "cfp":
        return '<span class="muted small">No title impact</span>'
    word = "bid" if bids else "title" if title else "playoff"
    if not s or s["swing"] < 0.02:
        return f'<span class="muted small">Little {word} impact</span>'
    name = s["team"]
    label = ((teams.get(name) or {}).get("abbreviation") or name) if short else name
    lose, win, now = s["ifLose"], s["ifWin"], s.get("now")
    what = "chance of an NCAA bid" if bids else "chance of winning the championship" if title else "playoff chance"
    said = (f"{name}'s {what}: {html.unescape(_pct(now))} now, {html.unescape(_pct(lose))} with a loss, "
            f"{html.unescape(_pct(win))} with a win" if now is not None else
            f"{name}'s {what}: {html.unescape(_pct(lose))} with a loss, {html.unescape(_pct(win))} with a win")
    tick = f'<span class="now" style="left:calc({now * 100:.1f}% - 1px)"></span>' if now is not None else ""
    middle = f'<span>now <b>{_pct(now)}</b></span>' if now is not None else ""
    return (f'<div class="slstake" title="{esc(said)}"><span class="who">{esc(label)} {word} odds</span>'
            f'<div class="rng"><span class="span" style="left:{lose * 100:.1f}%;width:{max(win - lose, 0.01) * 100:.1f}%"></span>{tick}</div>'
            f'<span class="nums"><span>L {_pct(lose)}</span>{middle}<span>W {_pct(win)}</span></span></div>')


_SLATE_SCRIPT = """
<script>
(function () {
  var rows = Array.prototype.slice.call(document.querySelectorAll('.slrow'));
  var buttons = Array.prototype.slice.call(document.querySelectorAll('.slfilter button'));
  var selects = Array.prototype.slice.call(document.querySelectorAll('.slfilter select[data-field]'));
  var count = document.getElementById('slcount'), none = document.getElementById('slnone');
  var want = 'all';
  function apply() {
    var shown = 0;
    rows.forEach(function (row) {
      var ok = (want === 'all' || row.dataset[want] === '1') && selects.every(function (sel) {
        return !sel.value || ('|' + (row.dataset[sel.dataset.field] || '') + '|').indexOf('|' + sel.value + '|') >= 0;
      });
      row.hidden = !ok;
      if (ok) shown++;
    });
    document.querySelectorAll('.slslot, .slday').forEach(function (group) {
      group.hidden = !group.querySelector('.slrow:not([hidden])');
    });
    buttons.forEach(function (b) { b.classList.toggle('on', b.dataset.f === want); });
    count.textContent = shown + (shown === 1 ? ' game' : ' games');
    none.hidden = shown > 0;
  }
  buttons.forEach(function (b) { b.addEventListener('click', function () { want = b.dataset.f; apply(); }); });
  selects.forEach(function (sel) { sel.addEventListener('change', apply); });
  apply();
})();
</script>"""

# Reads docs/live.json, which the live-score Action rewrites every fifteen minutes while games are on,
# and paints it into the rows the build rendered. It checks every five minutes while the page is open
# and stops once nothing on the slate is due to start or still being played.
_SLATE_LIVE_SCRIPT = """
<script>
(function () {
  var root = document.getElementById('slate');
  var key = root.dataset.key;
  var stamp = document.getElementById('slstamp'), alerts = document.getElementById('slalerts');
  var list = document.getElementById('slalertlist');
  var EVERY = 5 * 60 * 1000;
  function pct(p) { return p < 0.005 ? '&lt;1%' : p > 0.995 ? '&gt;99%' : Math.round(p * 100) + '%'; }
  function paint(row, s) {
    var pre = +row.dataset.pre, final = s.status === 'completed';
    var ball = function (side) { return !final && s.possession === side ? ' <i class="ball" title="Has the ball"></i>' : ''; };
    var lead = s.home - s.away;
    row.querySelector('.sltime').textContent = s.label;
    row.querySelector('.slscore').innerHTML =
      '<span class="' + (lead < 0 ? 'up' : '') + '">' + s.away + ball('away') + '</span><br>' +
      '<span class="' + (lead > 0 ? 'up' : '') + '">' + s.home + ball('home') + '</span>';
    var live = row.querySelector('.sllive');
    if (final) {
      var right = (pre >= 0.5) === (lead > 0);
      live.innerHTML = '<span class="' + (right ? 'hit' : 'miss') + '" title="' +
        (right ? 'The model&rsquo;s pick won' : 'The model&rsquo;s pick lost') + '">' + (right ? '&#10003;' : '&#10007;') + '</span>';
    } else {
      live.innerHTML = pct(1 - s.homeWinProbability) + '<br>' + pct(s.homeWinProbability);
    }
    row.classList.toggle('playing', !final);
    row.classList.toggle('final', final);
    row.classList.toggle('upset', !!s.upset);
    var badge = row.querySelector('.slupset');
    badge.hidden = !s.upset;
    badge.textContent = final ? 'Upset' : 'Upset alert';
    badge.title = s.upset || '';
    var day = row.closest('.slday');
    if (day) day.classList.add('live');
    var card = document.querySelector('.slcard[data-id="' + row.dataset.id + '"] .slcardlive');
    if (card) {
      card.hidden = false;
      card.innerHTML = '<b>' + s.label + '</b> ' + row.dataset.awayAbbr + ' ' + s.away + ', ' + row.dataset.homeAbbr +
        ' ' + s.home + (final ? '' : ' &middot; ' + (pre >= 0.5 ? row.dataset.homeAbbr : row.dataset.awayAbbr) + ' ' +
        pct(pre >= 0.5 ? s.homeWinProbability : 1 - s.homeWinProbability) + ' to win');
    }
  }
  function show(data) {
    if (!data || data.key !== key) return;
    var upsets = [];
    Object.keys(data.games).forEach(function (id) {
      var row = document.getElementById('g' + id), s = data.games[id];
      if (!row) return;
      paint(row, s);
      if (s.upset) upsets.push({ id: id, s: s, row: row });
    });
    stamp.hidden = false;
    stamp.textContent = 'Live scores updated ' + data.updatedLabel + '; they refresh about every 15 minutes while games are on.';
    alerts.hidden = !upsets.length;
    list.innerHTML = upsets.map(function (u) {
      var s = u.s, r = u.row.dataset;
      return '<li><a href="#g' + u.id + '">' + r.awayName + ' ' + s.away + ', ' + r.homeName + ' ' + s.home +
        '</a> <span class="muted">' + s.label + '</span><span class="why">' + s.upset + '</span></li>';
    }).join('');
  }
  function pending() {
    var now = Date.now();
    return document.querySelectorAll('.slrow').length && Array.prototype.some.call(document.querySelectorAll('.slrow:not(.final)'),
      function (row) { var k = +row.dataset.kick; return k && k - 12 * 3600e3 < now && now < k + 5 * 3600e3; });
  }
  function load() {
    fetch('live.json?t=' + Date.now(), { cache: 'no-store' })
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(show)
      .catch(function () {})
      .then(function () { if (pending()) setTimeout(load, EVERY); });
  }
  load();
})();
</script>"""


def _final_state(g: dict, finals: dict, ranks: dict, sport=None) -> dict | None:
    """An archived game's result in the shape live.json gives a finished one."""
    from . import live

    score = finals.get(str(g["id"]))
    if not score:
        return None
    home, away = int(score["home"]), int(score["away"])
    return {"status": "completed", "label": "Final", "home": home, "away": away,
            "homeWinProbability": 1.0 if home > away else 0.0,
            "upset": live.upset(g, home, away, None, True, ranks, sport=sport or live.FOOTBALL)}


# How many past slates the page links to. Every archived page is still there; basketball keeps one a day.
ARCHIVE_LINKS = 10


def slate_archives(sport_root: Path) -> list[dict]:
    """Every archived slate on disk, newest first: football's weeks, or basketball's days."""
    folder = sport_root / "slate"
    entries = []
    for path in sorted(folder.glob("*.json")) if folder.exists() else []:
        data = json.loads(path.read_text())
        if data.get("week") is not None:
            order, label = (data["season"], data["week"]), week_name(data)
        elif data.get("date"):
            day = dt.date.fromisoformat(data["date"])
            order, label = (data["season"], data["date"]), day.strftime("%a, %b %-d")
        else:
            continue
        entries.append({"season": data["season"], "order": order, "label": label, "id": path.stem, "path": path,
                        "href": f"slate/{path.stem}.html", "data": data})
    return sorted(entries, key=lambda e: e["order"], reverse=True)


def _chaos_bar(percentile: float) -> str:
    """The week's chaos score as a horizontal bar in the brand crimson - a graphic, never the
    number alone, per the spec: "wilder than 91% of weeks" is the point, a bare 91 is not."""
    return f'<div class="chaosbar"><i style="width:{max(percentile, 2):.1f}%"></i></div>'


def _chaos_shock_line(s: dict, *, label: str) -> str:
    return (f'<li><span class="rtl">{label}</span><span class="who">{esc(s["winner"])} '
            f'<span class="muted">over</span> {esc(s["loser"])}</span>'
            f'<span class="nums">{_pct(s["pregameWinProb"])} chance &middot; won {s["winnerScore"]}-{s["loserScore"]}</span></li>')


def _chaos_fallout(fallout: dict) -> str:
    def chip(item: dict, sign: str) -> str:
        return f'<span class="chaoschip {sign}">{esc(item["team"])} {item["change"] * 100:+.0f}</span>'
    moved = fallout["moved"]
    chips = "".join(chip(t, "up") for t in fallout["gained"]) + "".join(chip(t, "down") for t in fallout["lost"])
    return f"""
    <div class="chaosfallout">
      <p class="rtl">Fallout</p>
      <p>{moved:.1f} playoff spot{'s' if moved != 1 else ''}&rsquo; worth of probability changed hands.</p>
      <div class="chaoschips">{chips}</div>
    </div>""" if chips else ""


def _chaos_final_panel(entry: dict, up: str = "") -> str:
    """Once the week is final: the percentile bar and rank, upsets against expected, the biggest
    shocks, and fallout."""
    percentile = entry.get("percentile")
    if percentile is not None:
        header = (f'<p class="ptitle">{_chaos_icon(up)}Chaos {percentile:.0f}</p>'
                   f'<p class="note">Wilder than {percentile:.0f}% of weeks in the archive.</p>{_chaos_bar(percentile)}')
    elif entry.get("note") == "not_enough_games":
        header = f'<p class="ptitle">{_chaos_icon(up)}Chaos</p><p class="note">Not enough games to rate.</p>'
    else:
        header = f'<p class="ptitle">{_chaos_icon(up)}Chaos</p><p class="note">Not yet ranked against the archive.</p>'

    upsets, expected = entry.get("upsets"), entry.get("expectedUpsets")
    stats = (f'<p class="chaosstats">{upsets} upset{"s" if upsets != 1 else ""} <span class="muted">against</span> '
             f'{expected:.1f} expected</p>') if upsets is not None else ""
    shocks = entry.get("shocks") or []
    shock_list = (f'<ul class="chaosshocks">' +
                  "".join(_chaos_shock_line(s, label="Biggest shock" if i == 0 else "Runner-up")
                          for i, s in enumerate(shocks[:3])) + "</ul>") if shocks else ""
    fallout = _chaos_fallout(entry["fallout"]) if entry.get("fallout") else ""
    return f"""
  <section class="chaosmeter final">
    {header}
    {stats}
    {shock_list}
    {fallout}
  </section>"""


def _chaos_toss_ups(slate: dict, n: int = 3) -> list[dict]:
    """The ``n`` upcoming games the model is least sure about - closest to a coin flip."""
    games = [g for day in slate.get("days", []) for g in day["games"] if not g.get("played")]
    games.sort(key=lambda g: abs(g["homeWinProbability"] - 0.5))
    return games[:n]


def _chaos_before_panel(current: dict, slate: dict, up: str = "") -> str:
    """Before the week's games: expected upsets, and the games the model is least sure about."""
    lines = "".join(
        f'<li><span class="who">{esc(g["away"])} <span class="muted">at</span> {esc(g["home"])}</span>'
        f'<span class="nums">{_pct(g["homeWinProbability"])}</span></li>'
        for g in _chaos_toss_ups(slate)
    )
    return f"""
  <section class="chaosmeter">
    <p class="ptitle">{_chaos_icon(up)}Expected upsets this week: {current["expectedUpsets"]:.1f}</p>
    <p class="note">The three games the model is least sure about:</p>
    <ul class="chaostossups">{lines}</ul>
  </section>"""


def _chaos_partial_panel(current: dict, up: str = "") -> str:
    """During the week: a "so far" reading, clearly labelled partial."""
    upsets, expected = current.get("upsets"), current.get("expectedUpsets")
    body = (f'{upsets} upset{"s" if upsets != 1 else ""} <span class="muted">against</span> {expected:.1f} expected so far'
            if upsets is not None else f'Expected upsets this week: {expected:.1f}')
    return f"""
  <section class="chaosmeter partial">
    <p class="ptitle">{_chaos_icon(up)}Chaos so far <span class="chaospartial">Partial</span></p>
    <p class="note">{body}</p>
  </section>"""


def chaos_panel(chaos: dict | None, slate: dict, season: int | None = None, up: str = "") -> str:
    """The Chaos meter panel atop the Slate page (live or a frozen archive page), in whichever of
    three states the week has reached: not started, partway through, or final.

    ``season`` is the caller's already-resolved season (``slate.get("season") or
    payload.get("season")``) - the live slate dict itself carries no "season" key of its own."""
    if not chaos:
        return ""
    season, week = (season if season is not None else slate.get("season")), slate.get("week")
    season_entry = chaos.get("archive", {}).get("seasons", {}).get(str(season), {})
    week_entry = (season_entry.get("weeks") or {}).get(str(week))
    if week_entry and week_entry.get("final"):
        return _chaos_final_panel(week_entry, up)

    current = chaos.get("current")
    if not current:
        return ""
    if current.get("gamesPlayed", 0) == 0:
        return _chaos_before_panel(current, slate, up)
    return _chaos_partial_panel(current, up)


def slate_page(payload: dict, *, archive: dict | None = None, archives: list[dict] | None = None,
               archive_id: str | None = None, bowls: bool = False) -> str:
    """This week's (football) or today's (basketball) slate, or with ``archive`` a finished one with finals.

    ``bowls`` draws the postseason slate (``payload["bowls"]``) instead: the same page, kept for the whole
    postseason rather than replaced each week.
    """
    from . import live

    bb = chrome_for(payload).sport == "basketball"
    sport = live.BASKETBALL if bb else live.FOOTBALL
    start_word = "tip-off" if bb else "kickoff"
    slate = archive or payload["bowls" if bowls else "slate"]
    depth = 1 if archive else 0
    up = "../" * depth
    teams = archive["teams"] if archive else {t["team"]: t for t in payload["teams"]}
    ranks = {n: t["rank"] for n, t in teams.items()}
    ranks.update(slate.get("ranks") or {})       # a slate built before the season's first game ranks by the preseason prior
    finals = (archive or {}).get("finals") or {}
    by_id = {g["id"]: g for d in slate["days"] for g in d["games"]}
    if not archive:
        # The postseason slate (and the weekly slate once it reaches the bowls) keeps its finished games in the day
        # lists, so their scores come from the games themselves.
        finals = {str(i): {"home": g["result"]["homeScore"], "away": g["result"]["awayScore"]}
                  for i, g in by_id.items() if g.get("result")}
    has_finals = bool(archive or finals)
    key = [i for i in slate["watch"] if i in by_id]
    key_ids = set(key)
    by_stakes = not bb or slate.get("watchKind") == "stakes"
    by_title = slate.get("stakeKind") == "title"       # the postseason: stakes are championship chances
    # No week before the 2026 season simulation has stake data at all - a historical archive page
    # must drop the column entirely rather than show "Little playoff impact" on every single row.
    any_stakes = any((g.get("stake") or {}).get("swing", 0) >= 0.1 for g in by_id.values())
    has_any_stake_data = any("stake" in g for g in by_id.values())
    # Basketball drops the Bid stake column once the NCAA field is set: nothing is left to win or lose.
    show_stakes = (not bb or slate.get("bidStakes", True)) and (bb or has_any_stake_data or by_title)
    season = slate.get("season") or payload.get("season")
    # Links only to pages this build wrote, the same rule as the header.
    betting_ref = (f'<a href="{up}betting.html">betting page</a>'
                   if payload.get("betting") and payload.get("board") else "betting board")
    sim_ref = ((f'<a href="{up}bracketology.html">bracketology</a>' if payload.get("bracketology") else "bracketology")
               if bb else (f'<a href="{up}simulation.html">season simulation</a>'
                           if payload.get("sim") else "season simulation"))

    def ranked(name):
        return ranks.get(name, 999) <= 25

    def abbr(name):
        return (teams.get(name) or {}).get("abbreviation") or name

    def side(name, size=16, seed=None):
        team = teams.get(name)
        rank = f'<span class="rkchip">#{ranks[name]}</span>' if ranked(name) else ""
        mark = identity_mark(team, size, depth) if team else ""
        label = f'<a href="{up}team/{slug(name)}.html">{esc(name)}</a>' if team else esc(name)
        seeded = f'<span class="slseed" title="Seed">{int(seed)}</span>' if seed else ""
        return f'<span class="nmcell">{mark}{seeded}{rank}{label}</span>'

    def market_cell(g):
        text = _short_favorite(g.get("market"), g, teams)
        if g.get("market") is not None and g.get("open") is not None and abs(g["open"] - g["market"]) >= 0.5:
            text += f'<small title="Where the line opened">open {_short_favorite(g["open"], g, teams)}</small>'
        return text

    def edge_cell(g):
        edge = g.get("edge")
        if edge is None:
            return '<span class="muted">&ndash;</span>'
        liked = g["home"] if edge > 0 else g["away"]
        return (f'<span class="sledge" title="The model likes {esc(liked)} by {abs(edge):.1f} more than the opening line">'
                f'{abs(edge):.1f} &rarr; {esc(abbr(liked))}</span>')

    def tracked_cell(g):
        tags = g.get("tracked") or {}
        out = []
        if tags.get("dog"):
            out.append(f'<span class="sltag dog" title="The model has the market underdog, {esc(tags["dog"])}, winning outright">'
                       f'Dog pick: {esc(abbr(tags["dog"]))}</span>')
        fades = slate.get("fades") or {}
        for team in tags.get("fade", []):
            rec = fades.get(team) or {}
            said = f'{team} has covered {rec.get("covers", "?")} of {rec.get("covers", 0) + rec.get("misses", 0)} this season'
            out.append(f'<span class="sltag fade" title="{esc(said)}">Fade {esc(abbr(team))}</span>')
        return "".join(out) or '<span class="muted small">&ndash;</span>'

    def live_cells(g, state):
        """Score and live cells, filled for an archived final and left for the live script otherwise."""
        if not state:
            return '<div class="slscore"></div><div class="sllive"></div>'
        lead = state["home"] - state["away"]
        right = (g["homeWinProbability"] >= 0.5) == (lead > 0)
        mark = (f'<span class="{"hit" if right else "miss"}" title="The model&rsquo;s pick {"won" if right else "lost"}">'
                f'{"&#10003;" if right else "&#10007;"}</span>')
        return (f'<div class="slscore"><span class="{"up" if lead < 0 else ""}">{state["away"]}</span><br>'
                f'<span class="{"up" if lead > 0 else ""}">{state["home"]}</span></div><div class="sllive">{mark}</div>')

    def row(g, grouped=False):
        state = _final_state(g, finals, ranks, sport) if has_finals else None
        seeds = g.get("seeds") or {}
        what = g.get("event")
        shown = (what.get("detail") if grouped else what.get("label")) if what else None
        event_line = f'<span class="slevent">{esc(shown)}</span>' if shown else ""
        away_p = 1 - g["homeWinProbability"]
        joiner = "vs" if g["neutral"] else "@"
        tags = g.get("tracked") or {}
        flags = {
            "top25": ranked(g["home"]) or ranked(g["away"]),
            "stakes": (g.get("stake") or {}).get("swing", 0) >= 0.1,
            "key": g["id"] in key_ids,
            "close": abs(g["predicted"]) <= 5,
            "dog": bool(tags.get("dog")),
            "fade": bool(tags.get("fade")),
        }
        data = " ".join(f'data-{k}="{"1" if v else "0"}"' for k, v in flags.items())
        conf = (f' data-conf="{esc("|".join(g.get("conferences") or []))}"'
                f' data-event="{esc(what["name"] if what else "")}"') if bb else ""
        classes = ["slrow"] + (["key"] if g["id"] in key_ids else []) + (["final"] if state else []) \
            + (["upset"] if state and state["upset"] else [])
        mark = ""
        if g["id"] in key_ids:
            what = ("the day&rsquo;s biggest tournament-bid stakes" if bb
                    else "the postseason&rsquo;s biggest title stakes" if by_title else "the week&rsquo;s biggest playoff stakes") \
                if by_stakes else "the day&rsquo;s best games"
            mark = f' title="Key game: one of {what}"'
        start = live.kickoff(g)
        kick = int(start.timestamp() * 1000) if start else 0
        upset_text = state["upset"] if state and state["upset"] else ""
        badge = (f'<span class="slupset" title="{esc(upset_text)}">Upset</span>' if upset_text
                 else '<span class="slupset" hidden></span>')
        time_label = state["label"] if state else g["time"].replace(" ET", "")
        middle = (f'<div class="sltags">{tracked_cell(g)}</div>' if bb
                  else f'<div class="slnum sledgec">{edge_cell(g)}</div>')
        return f"""
      <div class="{' '.join(classes)}" id="g{g['id']}" data-id="{g['id']}" data-kick="{kick}" data-pre="{g['homeWinProbability']}"
        data-home-name="{esc(g['home'])}" data-away-name="{esc(g['away'])}" data-home-abbr="{esc(abbr(g['home']))}" data-away-abbr="{esc(abbr(g['away']))}"
        {data}{conf}{mark}>
        <span class="sltime">{esc(time_label)}</span>
        <div class="slgame">{event_line}{side(g['away'], seed=seeds.get('away'))}<span class="slhome"><span class="muted sljoin">{joiner}</span>{side(g['home'], seed=seeds.get('home'))}</span>{badge}</div>
        <div class="slwp" title="The model&rsquo;s win chance before {start_word}">{_pct(away_p)}<br>{_pct(g['homeWinProbability'])}</div>
        {live_cells(g, state)}
        <div class="slnum slmodel">{_short_favorite(g['predicted'], g, teams)}</div>
        <div class="slnum slmarket">{market_cell(g)}</div>
        {middle}
        {f'<div class="slst">{"" if state and not g.get("stake") else _stake_bar(g, teams, short=True, bids=bb, title=by_title)}</div>' if show_stakes else ''}
      </div>"""

    if bb:
        third = ('<span title="The betting habits this game falls under: the model picking the market underdog to win, '
                 'or a team on the fade list">Tracked</span>')
        stake_head = ('<span title="The team with the most riding on the game: its chance of an NCAA bid with a loss, now, '
                      'and with a win">Bid stake</span>')
    else:
        third = '<span class="r" title="Model minus the opening number, and the side it favours">Edge</span>'
        stake_head = ('<span title="The team with the most riding on the game: its chance of winning the championship '
                      'with a loss, now, and with a win">Title stake</span>') if by_title else \
                     ('<span title="The team with the most riding on the game: its playoff chance with a loss, now, '
                      'and with a win">Playoff stake</span>')
    head = f"""
      <div class="slhead"><span>Time</span><span>Game</span><span class="r" title="The model&rsquo;s win chance before {start_word}">Pre</span>
        <span class="r slx">Score</span><span class="r slx" title="The model&rsquo;s win chance now, from the score and the time left">Live</span>
        <span class="r">Model</span><span class="r">Market</span>{third}
        {stake_head if show_stakes else ''}</div>"""

    def day(d, i):
        slots: dict[str, list] = {}
        # In tournament season a day is grouped by tournament, so it is plain which one each game is in: the NCAA
        # Tournament first, then the NIT and the rest, then each conference's. Other days group by tip-off window,
        # and a game that is part of an event carries its label on the row instead.
        by_event = bb and any((g.get("event") or {}).get("kind") not in (None, "event") for g in d["games"])
        if by_event:
            from .bb_slate import EVENT_ORDER
            order = lambda g: ((EVENT_ORDER.get(g["event"]["kind"], 9), g["event"]["name"]) if g.get("event")  # noqa: E731
                               and g["event"]["kind"] != "event" else (99, "Other games"))
            for g in sorted(d["games"], key=lambda g: (order(g), g["sort"])):
                slots.setdefault(order(g)[1], []).append(g)
        else:
            for g in d["games"]:
                name = _slate_slot(g)
                slots.setdefault("Evening" if bb and name == "Prime time" else name, []).append(g)
        groups = "".join(f"""
      <div class="slslot"><p class="slslothead"><b>{esc(name)}</b> <span>{len(gs)} game{'s' if len(gs) != 1 else ''}</span></p>{''.join(row(g, grouped=by_event and name != "Other games") for g in gs)}
      </div>""" for name, gs in slots.items())
        played = has_finals and any(str(g["id"]) in finals for g in d["games"])
        label = esc(d["label"])
        if bb and not archive:
            ahead = (dt.date.fromisoformat(d["date"]) - dt.date.fromisoformat(slate["date"])).days if slate.get("date") else i
            label = {0: "Today &middot; ", 1: "Tomorrow &middot; "}.get(ahead, "Next games &middot; ") + label
        return f"""
  <section class="slday{' live' if played else ''}{' bb' if bb else ''}{'' if show_stakes else ' nostakes'}" id="day{i + 1}"><h2>{label}</h2>
    <div class="slledger">{head}{groups}
    </div>
  </section>"""

    days = "".join(day(d, i) for i, d in enumerate(slate["days"]))

    def card(g):
        stake_team = (g.get("stake") or {}).get("team")
        if stake_team:
            tint = (teams.get(stake_team) or {}).get("color") or "var(--series)"
        else:
            tint = _matchup_colours(g, teams)[1] if bb else "var(--series)"
        tint = esc(tint)
        state = _final_state(g, finals, ranks, sport) if has_finals else None
        result = (f'<p class="slcardlive"><b>Final</b> {esc(abbr(g["away"]))} {state["away"]}, {esc(abbr(g["home"]))} {state["home"]}</p>'
                  if state else '<p class="slcardlive" hidden></p>')
        stake = _stake_bar(g, teams, short=False, bids=bb, title=by_title) if show_stakes and (g.get("stake") or not bb) else ""
        return f"""
    <article class="slcard" data-id="{g['id']}" style="--tc:{tint}">
      <p class="slmeta">{esc(g['dateLabel'])} &middot; {esc(g['time'])}</p>{f'<p class="slevent">{esc(g["event"]["label"])}</p>' if g.get("event") else ""}
      <div class="slvs">{side(g['away'], 18, (g.get('seeds') or {}).get('away'))}{side(g['home'], 18, (g.get('seeds') or {}).get('home'))}</div>
      {_win_bar(g, teams)}
      {result}
      <p class="sllines"><span>Model</span><b>{_short_favorite(g['predicted'], g, teams)}</b><span>Market</span><span>{_short_favorite(g.get('market'), g, teams)}</span></p>
      {stake}
    </article>"""

    n_key = len(key)
    plural = "s" if n_key != 1 else ""
    if bb and not by_stakes:
        key_title = "Best games today" if not archive else "Best games"
        key_note = (f"Picked for quality and closeness: both teams highly rated and the model&rsquo;s line within a few points. "
                    f"From Christmas, when {sim_ref} starts, these become the games that move NCAA Tournament bids most. "
                    "They carry a red stripe in the lists below.")
    elif bb:
        key_title = "Most riding on it"
        key_note = (f"The {n_key} game{plural} {'that day' if archive else 'today'} that move{'d' if archive else ''} a team&rsquo;s "
                    f"chance of an NCAA Tournament bid most, from {sim_ref}. The bar runs from that team&rsquo;s chance with a "
                    "loss to its chance with a win; the tick is where it stood before tip-off. These games carry a red stripe in the lists below."
                    + (" Conference finals decide automatic bids and top the list on swing alone, so the at-large games that "
                       "move a bubble team most get spots of their own after the top ten." if n_key > 10 else ""))
    elif by_title:
        key_title = "Most riding on it"
        key_note = (f"The {n_key} playoff game{plural} that move{'d' if archive else ''} a team&rsquo;s chance of winning the "
                    "championship most. The bar runs from that team&rsquo;s title chance with a loss to its chance with a win; "
                    "the tick is where it stood before kickoff. These games carry a red stripe in the lists below.")
    else:
        key_title = "Most riding on it"
        key_note = (f"The {n_key} game{plural} {'that week' if archive else 'this week'} that move{'d' if archive else ''} a team&rsquo;s "
                    f"playoff chance most, from the {sim_ref}. The bar runs from that team&rsquo;s chance with a loss to its chance "
                    "with a win; the tick is where it stood before kickoff. These games carry a red stripe in the lists below.")
    key_panel = f"""
  <section class="slkey">
    <p class="ptitle">{key_title}</p>
    <div class="slcards">{''.join(card(by_id[i]) for i in key)}
    </div>
    <p class="note">{key_note}</p>
  </section>""" if key else ""

    if archive or bowls:
        upsets = [(g, s) for g in by_id.values() if (s := _final_state(g, finals, ranks, sport)) and s["upset"]]
        alert_items = "".join(
            f'<li><a href="#g{g["id"]}">{esc(g["away"])} {s["away"]}, {esc(g["home"])} {s["home"]}</a>'
            f'<span class="why">{esc(s["upset"])}</span></li>' for g, s in upsets)
        alerts = f"""
  <section class="slalerts" id="slalerts"{'' if upsets else ' hidden'}>
    <p class="ptitle">Upsets</p><ul id="slalertlist">{alert_items}</ul>
  </section>"""
    else:
        alerts = """
  <section class="slalerts" id="slalerts" hidden>
    <p class="ptitle">Upset watch</p><ul id="slalertlist"></ul>
    <p class="note">From the second half on: a team the model gave 25% or less is leading, or a Top 25 team is trailing an unranked one.</p>
  </section>"""

    if bb:
        buttons = [("all", "All games"), ("top25", "Top 25"), ("close", "Close games"), ("dog", "Dog picks"),
                   ("fade", "Fade list")] + ([("stakes", "Bid stakes")] if any_stakes else [])
        conferences = sorted({c for g in by_id.values() for c in g.get("conferences") or []})
        select = ('<select id="slconf" class="slconf" data-field="conf" aria-label="Conference"><option value="">All conferences</option>'
                  + "".join(f'<option value="{esc(c)}">{esc(c)}</option>' for c in conferences) + "</select>")
        from .bb_slate import EVENT_ORDER
        events = sorted({(EVENT_ORDER.get(g["event"]["kind"], 9), g["event"]["name"]) for g in by_id.values() if g.get("event")})
        if events:
            select += ('<select id="slevents" class="slconf" data-field="event" aria-label="Tournament or event">'
                       '<option value="">All events</option>'
                       + "".join(f'<option value="{esc(n)}">{esc(n)}</option>' for _, n in events) + "</select>")
    else:
        buttons = [("all", "All games"), ("top25", "Top 25")] + \
            ([("stakes", "Title stakes" if by_title else "Playoff stakes")] if any_stakes else []) + \
            ([("key", "Key games")] if key else [])
        select = ""
    filters = f"""
  <div class="slfilter">
    <div class="slseg">{''.join(f'<button type="button" data-f="{k}"{" class=on" if k == "all" else ""}>{v}</button>' for k, v in buttons)}</div>
    {select}<span id="slcount" class="muted small"></span>
  </div>
  <p id="slstamp" class="slstamp" hidden></p>
  <p id="slnone" class="empty" hidden>No games match.</p>"""

    def result_row(g):
        r = g["result"]
        score = (f'{esc(g["away"])} {r["awayScore"]}, {esc(g["home"])} {r["homeScore"]}')
        mark = "&#10003;" if r["modelCorrect"] else "&#10007;"
        cls = "over" if r["modelCorrect"] else "under"
        market = f'{r["marketError"]:.1f}' if r.get("marketError") is not None else "&ndash;"
        return f"""<tr><td class="wk">{esc(g['dateLabel'])}</td><td class="opp">{score}</td>
          <td class="num">{_favorite(g['predicted'], g['home'], g['away'])}</td>
          <td class="num {cls}">{mark}</td><td class="num">{r['modelError']:.1f}</td><td class="num">{market}</td></tr>"""

    results = ""
    if slate.get("results"):
        results = f"""
  <h2>{'Played before this page was saved' if archive else 'Already played' if bowls else 'Already played this week'}</h2>
  <div class="tablewrap"><table class="slate">
    <thead><tr><th>Day</th><th>Final</th><th class="num">Model (entering the week)</th><th class="num">Called it</th>
    <th class="num">Model miss</th><th class="num">Market miss</th></tr></thead>
    <tbody>{''.join(result_row(g) for g in slate['results'])}</tbody></table></div>"""

    fcs = ""
    if slate.get("fcs"):
        rows = "".join(f"""<tr><td class="wk">{esc(g['dateLabel'])} &middot; {g['time']}</td>
          <td class="opp">{_matchup(g, teams, up)}</td>
          <td class="num">{_favorite(g['predicted'], g['home'], g['away'])}</td>
          <td class="num">{_pct(g['homeWinProbability'] if g['predicted'] >= 0 else 1 - g['homeWinProbability'])}</td></tr>"""
                       for g in slate["fcs"])
        fcs = f"""
  <h2>Against FCS opponents</h2>
  <div class="tablewrap"><table class="slate"><thead><tr><th>When</th><th>Game</th>
    <th class="num">Model</th><th class="num">Win</th></tr></thead><tbody>{rows}</tbody></table></div>"""

    # Only the page's own season: the other seasons are reachable from the Seasons page and the nav, and a
    # full-history list buries the weeks a reader came for. A football season is short enough to list whole;
    # basketball's daily slates are capped to the most recent.
    past = [e for e in (archives or []) if e["id"] != archive_id and e["season"] == season]
    if bb:
        past = past[:ARCHIVE_LINKS]
    current_word = "Today" if bb else "This week"
    current = f'<a href="{up}slate.html">{current_word}</a>' if (archive or bowls) and payload.get("slate") else ""
    # Football's postseason slate is reached from here, not from the header: a link on every football slate page.
    bowl_link = f'<a href="{up}bowls.html">Bowl games</a>' if not bb and not bowls and payload.get("bowls") else ""
    past_links = ""
    if past or current or bowl_link:
        links = [x for x in (current, bowl_link) if x]
        links += [f'<a href="{up}{e["href"]}">{esc(e["label"])}</a>'
                  for e in past]
        past_links = f'\n  <p class="slpast"><span class="muted">Slates:</span> {" &middot; ".join(links)}</p>'
    day_nav = ""
    if bb and not archive:
        yesterday = next((e for e in (archives or []) if e["data"].get("date", "") < slate["date"]), None)
        prev = f'<a href="{yesterday["href"]}">&lsaquo; {esc(yesterday["label"])}</a>' if yesterday else ""
        later = next(((i, d) for i, d in enumerate(slate["days"], 1) if d["date"] > slate["date"]), None)
        nxt = f'<a href="#day{later[0]}">{esc(later[1]["label"])} &rsaquo;</a>' if later else ""
        day_nav = f'\n  <nav class="slnav">{prev}<b>Today</b>{nxt}</nav>'

    if bb:
        when = dt.date.fromisoformat(slate["date"])
        if archive:
            heading = f"Slate for {when.strftime('%A, %B %-d, %Y')}"
            lead = (f"The day&rsquo;s games as the page stood that morning, with final scores. {slate['games']} Division I games; "
                    "the model&rsquo;s line and win chance for each were set before tip-off.")
        elif not slate["games"]:
            upcoming = slate["days"][0]
            on = dt.date.fromisoformat(upcoming["date"])
            n = len(upcoming["games"])
            heading = "No games today"
            lead = (f"Next up: {'tomorrow, ' if (on - when).days == 1 else ''}{on.strftime('%A, %B %-d')}, with {n} Division I "
                    f"game{'s' if n != 1 else ''}. The model&rsquo;s line and win chance for each {'are' if n != 1 else 'is'} below, "
                    "with the market&rsquo;s number beside it (DraftKings) once it is posted.")
        else:
            heading = f"{when.strftime('%A')}&rsquo;s slate"
            lead = (f"{slate['games']} Division I games today. The model&rsquo;s line and win chance for each, the market&rsquo;s number "
                    "beside it (DraftKings), and scores with live win chances while games are on.")
        hint = (f"""<strong>Pre</strong> is the model&rsquo;s win chance before tip-off; <strong>Live</strong> is its chance now,
  from the score and the time left. <strong>Model</strong> is the favourite and the margin the ratings predict; <strong>Market</strong>
  is the current line, with the opener beneath it when it has moved. <strong>Tracked</strong> marks the games two betting habits
  would take: a <em>dog pick</em>, where the model has the market underdog winning outright, and a <em>fade</em>, against a team
  that keeps failing to cover. They come from a fixed rule, not a person: each one is a starting point for human judgement
  before any bet, never a bet on its own. The {betting_ref} keeps the rule&rsquo;s record; these are tracked, not recommended.""")
        title = (f"Slate, {when.strftime('%b %-d, %Y')} — MRI Basketball" if archive
                 else f"Today's slate — MRI Basketball {season_text(payload)}")
        description = "Every Division I game today: model line, market line, live scores, and what rides on it."
    else:
        if bowls:
            heading = "Bowl games slate"
            lead = (f"Every bowl and playoff game of the {season} season, {slate['games']} with an FBS team so far, each under its "
                    "bowl's name. The model's line and win chance for each, the market's number beside it (DraftKings), and for the "
                    "playoff games what the result does to a team's chance of winning the championship. This page stays up for the "
                    "whole postseason: playoff rounds are added as they are scheduled, and each game stays in its day, with the final "
                    "score and whether the model's pre-bowl call was right, once it is played.")
        elif archive:
            heading = f"{week_name(slate)} slate, {season}"
            lead = (f"The slate as it stood before the Sunday refresh, with final scores. {slate['games']} games with an FBS team; "
                    "the model&rsquo;s line and win chance for each were set before kickoff.")
        else:
            heading = f"{week_name(slate)} slate"
            lead = (f"{slate['games']} games with an FBS team. The model's line and win chance for each, the market's number "
                    "beside it (DraftKings), and what the result does to the playoff picture. Scores and live win chances appear "
                    "while games are on.")
        has_market = any("market" in g for g in by_id.values())
        if bowls:
            hint = (f"""<strong>Pre</strong> is the model&rsquo;s win chance before kickoff. <strong>Model</strong> is the
  favourite and the margin the ratings predict; <strong>Market</strong> is the current line, with the opener beneath it
  when it has moved. <strong>Edge</strong> is the gap between the model and the opening number and the side the model
  likes more. <strong>Title stake</strong> applies to College Football Playoff games only: the field is set, so
  no game changes who is in it, only a team&rsquo;s chance of winning the championship. Live scores appear on the
  <a href="{up}slate.html">Slate</a> page while games are on. The {betting_ref} tracks the games where the model and
  the market disagree most; these are tracked, not recommended.""" + (
                f"""<br>Until the quarterfinals are set, the four first-round byes are projected from the
  {sim_ref}: {", ".join(esc(t) for t in slate["byesProjected"])}.""" if slate.get("byesProjected") else ""))
        elif archive and not has_market:
            # A season this old has no market line at all - explaining Market/Edge columns that
            # are all dashes would be actively confusing, not just unnecessary.
            hint = (f"""<strong>Pre</strong> is the model&rsquo;s win chance before kickoff. <strong>Model</strong> is the
  favourite and the margin the ratings predict, reconstructed walk-forward from ratings as they stood
  that week - never from anything the model learned afterward.""")
        else:
            hint = (f"""<strong>Pre</strong> is the model&rsquo;s win chance before kickoff; <strong>Live</strong> is its chance now,
  from the score and the time left. <strong>Model</strong> is the favourite and the margin the ratings predict; <strong>Market</strong>
  is the current line, with the opener beneath it when it has moved. <strong>Edge</strong> is the gap between the model
  and the opening number and the side the model likes more. The {betting_ref} tracks the large ones; these are
  tracked, not recommended.""")
        title = (f"{week_name(slate)} slate, {season} — MRI" if archive
                 else f"Bowl games slate — MRI {season_text(payload)}" if bowls
                 else f"{week_name(slate)} slate — MRI {season_text(payload)}")
        description = ("Every bowl and playoff game: model line, market line, and what rides on it." if bowls
                       else "Every game this week: model line, market line, live scores, and what rides on it.")

    chaos_html = "" if bb or bowls else chaos_panel(payload.get("chaos"), slate, season, up)

    body = f"""
  <article class="prose wide" id="slate" data-key="{esc(live.slate_key({**slate, 'season': season}))}">{day_nav}
  <h1>{heading}</h1>
  <p class="lead">{lead}</p>
  <p class="hint">{hint}</p>{past_links}
{chaos_html}{alerts}{key_panel}{filters}{days}{results}{fcs}
  </article>{_SLATE_SCRIPT}{'' if archive or bowls else _SLATE_LIVE_SCRIPT}"""
    return page(title, body, payload, depth=depth, description=description)


_CHAOS_SORT_SCRIPT = """
<script>
document.querySelectorAll('table.sortable').forEach(function (table) {
  var body = table.tBodies[0];
  table.querySelectorAll('th[data-key]').forEach(function (th) {
    th.addEventListener('click', function () {
      var key = th.getAttribute('data-key');
      var dir = th.getAttribute('data-dir') === 'asc' ? -1 : 1;
      table.querySelectorAll('th[data-key]').forEach(function (other) { other.removeAttribute('data-dir'); });
      th.setAttribute('data-dir', dir === 1 ? 'asc' : 'desc');
      var rows = Array.prototype.slice.call(body.rows);
      rows.sort(function (a, b) {
        var av = a.getAttribute('data-' + key), bv = b.getAttribute('data-' + key);
        var an = parseFloat(av), bn = parseFloat(bv);
        var cmp = (!isNaN(an) && !isNaN(bn)) ? (an - bn) : String(av).localeCompare(String(bv));
        return cmp * dir;
      });
      rows.forEach(function (row) { body.appendChild(row); });
    });
  });
});
</script>"""


def _chaos_num(value, fmt: str = "{:.1f}") -> str:
    return fmt.format(value) if value is not None else '<span class="muted">&ndash;</span>'


def _chaos_week_label(week_key: str, entry: dict) -> str:
    return entry.get("label") or f"Week {week_key}"


def _chaos_row(season: int, week_key: str, entry: dict, burn_in: bool, href: str | None = None) -> str:
    label = _chaos_week_label(week_key, entry)
    week_cell = f'<a href="{href}">{esc(label)}</a>' if href else esc(label)
    pct, z = entry.get("percentile"), entry.get("z")
    if pct is not None:
        pct_cell = f"{pct:.0f}"
    elif burn_in:
        pct_cell = '<span class="muted">Burn-in</span>'
    else:
        pct_cell = '<span class="muted">Not rated</span>'
    return f"""
      <tr data-season="{season}" data-week="{int(week_key)}" data-games="{entry.get('games', 0)}"
          data-upsets="{entry.get('upsets') if entry.get('upsets') is not None else -1}"
          data-expected="{entry.get('expectedUpsets') if entry.get('expectedUpsets') is not None else -1}"
          data-z="{z if z is not None else -999}" data-percentile="{pct if pct is not None else -1}">
        <td>{season}</td><td>{week_cell}</td><td class="num">{entry.get('games', 0)}</td>
        <td class="num">{_chaos_num(entry.get('upsets'), '{:.0f}')}</td>
        <td class="num">{_chaos_num(entry.get('expectedUpsets'))}</td>
        <td class="num">{_chaos_num(z, '{:+.2f}')}</td>
        <td class="num">{pct_cell}</td>
      </tr>"""


def _chaos_strip(season: int, season_entry: dict) -> str:
    """One season's weeks as a horizontal strip: a bar per week, above or below the line by the
    sign of its z, tall by its magnitude - the whole season's rhythm of calm and chaotic weeks
    at a glance."""
    points = sorted(
        ((int(k), e) for k, e in season_entry["weeks"].items() if e.get("z") is not None),
        key=lambda t: t[0],
    )
    if not points:
        return ""
    W, H = 640, 36
    L, R = 4, 4
    lo, hi = points[0][0], points[-1][0]
    span = (hi - lo) or 1
    px = lambda w: L + (w - lo) / span * (W - L - R)
    zmax = max(abs(e["z"]) for _, e in points) or 1.0
    burn_in = season_entry.get("burnIn", False)
    color, opacity = ("var(--muted)", 0.45) if burn_in else ("var(--series)", 0.85)

    def bar(week: int, entry: dict) -> str:
        z = entry["z"]
        height = max(abs(z) / zmax * (H / 2 - 3), 1.0)
        y = H / 2 - height if z >= 0 else H / 2
        label = _chaos_week_label(str(week), entry)
        return (f'<rect x="{px(week) - 2:.1f}" y="{y:.1f}" width="4" height="{height:.1f}" '
                f'fill="{color}" opacity="{opacity}"><title>{esc(label)}: z {z:+.2f}</title></rect>')

    bars = "".join(bar(w, e) for w, e in points)
    return f"""
    <div class="chaosstrip">
      <span class="chaosstripyear">{season}</span>
      <svg viewBox="0 0 {W} {H}" role="img" aria-label="Weekly chaos, {season} season." preserveAspectRatio="none">
        <line x1="0" y1="{H / 2}" x2="{W}" y2="{H / 2}" stroke="var(--grid)" stroke-width="1"/>
        {bars}
      </svg>
    </div>"""


def chaos_page(payload: dict, *, archives: list[dict] | None = None) -> str:
    """Every archived week in a sortable table, the wildest and calmest weeks ever, the biggest
    shocks ever, and a per-season strip chart of how chaotic each week was.

    ``archives`` is the same list ``slate_archives()`` computes once per build for the Slate
    page's own archive nav - reused here rather than a second filesystem scan, to link each week
    (and each shock, straight to that game) to the real page of what happened, when one exists. A
    week with no archive - a 2026 week not yet frozen, a burn-in or not-enough-games week never
    given a page - stays plain text rather than risking a broken link.
    """
    chaos = payload["chaos"]
    seasons = chaos["archive"]["seasons"]
    hrefs = {(a["season"], a["data"]["week"]): a["href"] for a in (archives or []) if "week" in a["data"]}

    all_weeks = [
        (int(season_key), week_key, entry, season_entry.get("burnIn", False))
        for season_key, season_entry in seasons.items()
        for week_key, entry in season_entry["weeks"].items()
    ]
    all_weeks.sort(key=lambda t: (-t[0], -int(t[1])))
    rows = "".join(_chaos_row(season, week_key, entry, burn_in, hrefs.get((season, int(week_key))))
                   for season, week_key, entry, burn_in in all_weeks)

    ranked = [(s, w, e) for s, w, e, b in all_weeks if not b and e.get("percentile") is not None]

    def mini_row(season: int, week_key: str, entry: dict) -> str:
        label = _chaos_week_label(week_key, entry)
        href = hrefs.get((season, int(week_key)))
        who = f'<a href="{href}">{season} {esc(label)}</a>' if href else f'{season} {esc(label)}'
        return (f'<li><span class="who">{who}</span>'
                f'<span class="nums">{entry["percentile"]:.0f} <span class="muted">&middot; z {entry["z"]:+.2f}</span></span></li>')

    wildest_html = "".join(mini_row(*t) for t in sorted(ranked, key=lambda t: -t[2]["percentile"])[:10])
    calmest_html = "".join(mini_row(*t) for t in sorted(ranked, key=lambda t: t[2]["percentile"])[:10])

    all_shocks = [
        (season, week_key, entry, shock)
        for season, week_key, entry, _ in all_weeks
        for shock in entry.get("shocks") or []
    ]
    all_shocks.sort(key=lambda t: t[3]["pregameWinProb"])

    def shock_row(season: int, week_key: str, entry: dict, s: dict) -> str:
        href = hrefs.get((season, int(week_key)))
        game = f'{esc(s["winner"])} <span class="muted">over</span> {esc(s["loser"])}'
        who = f'<a href="{href}#g{s["gameId"]}">{game}</a>' if href else game
        return (f'<li><span class="who">{who}</span>'
                f'<span class="nums">{_pct(s["pregameWinProb"])} chance &middot; {season} {esc(_chaos_week_label(week_key, entry))} '
                f'&middot; won {s["winnerScore"]}-{s["loserScore"]}</span></li>')

    shocks_html = "".join(shock_row(season, week_key, entry, s) for season, week_key, entry, s in all_shocks[:10])

    strips = "".join(_chaos_strip(int(season_key), season_entry)
                      for season_key, season_entry in sorted(seasons.items(), key=lambda kv: -int(kv[0])))

    calibration = chaos["archive"].get("calibration") or {}
    fitted_through = calibration.get("fittedThrough") or {}
    first_season = min(int(k) for k in seasons) if seasons else None

    body = f"""
  <article class="prose wide" id="chaos">
  <h1>Chaos archive</h1>
  <p class="lead">How surprising a week's results were, scored against the model's own pregame odds rather than a
  plain upset count - a 5% underdog winning counts far more than a coin flip going the other way. Every week since
  {first_season} is ranked against every other; a "Bowls" entry is ranked only against past bowl seasons. See the
  <a href="method.html#chaos">method page</a> for the maths.</p>

  <section class="chaoslists">
    <div><p class="ptitle">Wildest weeks ever</p><ul class="chaosranked">{wildest_html}</ul></div>
    <div><p class="ptitle">Calmest weeks</p><ul class="chaosranked">{calmest_html}</ul></div>
    <div><p class="ptitle">Biggest shocks ever</p><ul class="chaosshocks">{shocks_html}</ul></div>
  </section>

  <section class="chaosstrips">
    <p class="ptitle">Every season</p>
    {strips}
  </section>

  <section>
    <p class="ptitle">Every week</p>
    <div class="tablewrap"><table class="sortable chaostable">
      <thead><tr>
        <th data-key="season">Season</th><th data-key="week">Week</th><th class="num" data-key="games">Games</th>
        <th class="num" data-key="upsets">Upsets</th><th class="num" data-key="expected">Expected</th>
        <th class="num" data-key="z">Z</th><th class="num" data-key="percentile">Percentile</th>
      </tr></thead>
      <tbody>{rows}</tbody>
    </table></div>
    <p class="note">Click a column to sort. Burn-in seasons (1978-1980, shown but not ranked) started from a flat
    prior with no real history behind them yet.{f" Recalibrated through the {fitted_through.get('season')} "
    f"season, week {fitted_through.get('week')}." if fitted_through else ""}</p>
  </section>
  </article>{_CHAOS_SORT_SCRIPT}"""
    return page("Chaos archive — MRI", body, payload,
                description="Every week since 1978, ranked by how surprising its results were against the model.")


def _record_section(record: dict) -> str:
    """The public track record, for the betting page."""
    rec, fwd, ref = record["reconstructed"], record["forward"], record["reference"]
    if not rec.get("summary"):
        return ""
    s = rec["summary"]
    b = s["bets"]

    def signed(value, digits=1):
        return f"{value:+.{digits}f}"

    gap = s.get("maeGap")
    gap_text = ""
    if gap is not None and s.get("maeGapError") is not None:
        worse = gap > 0
        gap_text = (f"That is {abs(gap):.1f} points {'worse' if worse else 'better'} than the market "
                    f"(&plusmn;{s['maeGapError']:.1f}).")

    weeks = "".join(f"""<tr><td>{esc(w.get('label') or w['week'])}</td><td class="num">{w['games']}</td>
        <td class="num">{w['accuracy']:.0%}</td><td class="num">{w['mae']:.1f}</td>
        <td class="num">{f"{w['marketMae']:.1f}" if w.get('marketMae') is not None else '&ndash;'}</td>
        <td class="num">{w['record']}</td>
        <td class="num {'over' if w['units'] > 0 else 'under' if w['units'] < 0 else ''}">{w['units']:+.1f}</td></tr>"""
                    for w in rec["weeks"])

    def edge_cell(p: dict) -> str:
        """Model minus the line the pick was logged at: the number that reconciles with the two beside it.

        Games are flagged on the edge against the *opening* line, but a pick is graded against the line
        available when it was written down, so the edge that was actually there is the second one. The
        flagging edge is in the tooltip.
        """
        at_logged = p["predicted"] - p["taken"]
        flagged = f"Flagged on {p['predicted'] - p['open']:+.1f} against the opening line." if p.get("open") is not None else ""
        return f'<td class="num" title="Model minus the logged line. {flagged}">{at_logged:+.1f}</td>'

    moved = [p for p in fwd["picks"] if p.get("open") is not None and abs(p["open"] - p["taken"]) >= 0.5]
    moved_text = (f" In {len(moved)} of the {fwd['logged']} picks the line had already moved by the time the pick was logged; "
                  f"the edge shown is against the line as it then stood." if moved else "")
    earlier = (f" {fwd['earlier']} of the picks were logged before the preseason prior began to use roster talent "
               "and returning production, so they were made by the earlier model; they stay as written."
               if fwd.get("earlier") else "")
    if fwd["logged"]:
        picks = "".join(f"""<tr><td class="wk">{week_cell(p)}</td>
          <td class="opp">{esc(p['away'])} {'vs' if p['neutral'] else 'at'} {esc(p['home'])}</td>
          <td>{esc(p['home'] if p['side'] == 'home' else p['away'])}</td>
          <td class="num">{p['predicted']:+.1f}</td>
          <td class="num muted">{f"{p['open']:+.1f}" if p.get('open') is not None else '&ndash;'}</td>
          <td class="num">{p['taken']:+.1f}</td>
          {edge_cell(p)}
          <td class="num">{esc(p['result']) if 'result' in p else '<span class="muted">pending</span>'}</td>
          <td class="num">{f"{p['clv']:+.1f}" if 'clv' in p else '<span class="muted">&ndash;</span>'}</td></tr>"""
                        for p in fwd["picks"][:40])
        more = (f'<p class="muted">Showing 40 of {fwd["logged"]}.</p>' if fwd["logged"] > 40 else "")
        forward = f"""
  <h3>The forward log</h3>
  <p>Started {esc(fwd['started'])}. Each flagged game is written down before kickoff &mdash; model line,
  the market's number at that moment, the side &mdash; and never edited afterwards. Games are flagged on the gap between the model and the
  <em>opening</em> line, but a pick is graded against the number the market was showing when it was written down, at &minus;110,
  because that is the price a bettor could actually have had. Every line is the home team's expected margin, and Edge is the model's minus the logged one.{moved_text}{earlier}</p>
  <p><strong>{fwd['wins']}&ndash;{fwd['losses']}{f"&ndash;{fwd['pushes']}" if fwd['pushes'] else ''}</strong>
  on {fwd['graded']} graded of {fwd['logged']} logged
  ({signed(fwd['units'])} units{f", mean closing line value {signed(fwd['clv'])}" if fwd['clv'] is not None else ''}).</p>
  <div class="tablewrap"><table>
    <thead><tr><th>Wk</th><th>Game</th><th>Side</th><th class="num" title="Model's expected margin for the home team">Model</th><th class="num muted" title="Where the market opened: its expected home margin. Games are flagged on the gap between this and the model">Open</th><th class="num" title="Market's expected home margin at the moment the pick was written down, which is what it is graded against">Logged</th>
    <th class="num" title="Model minus the logged line">Edge</th><th class="num">Result</th><th class="num" title="Points the line moved toward the pick between logging and kickoff">CLV</th></tr></thead>
    <tbody>{picks}</tbody></table></div>{more}"""
    else:
        forward = f"""
  <h3>The forward log</h3>
  <p>Started {esc(fwd['started'])}. Nothing logged yet: it records each flagged game before kickoff and
  never edits it afterwards.</p>"""

    slope_text = ""
    if s.get("slope") is not None and s.get("marketSlope") is not None:
        slope_text = (f"""<tr><td>Size of the lines</td><td class="num">{s['slope']:.2f}</td>
          <td class="num">{s['marketSlope']:.2f}</td></tr>""")

    return f"""
  <h2>The record so far</h2>
  <p>Two records, and only one of them is a track record.</p>

  <h3>The season, reconstructed</h3>
  <p>For every game already played, what the model would have said using only the ratings from before that
  week. Nothing from the week it is predicting leaks in, but it was computed afterwards, and a record computed
  afterwards is a backtest however carefully it is done.</p>
  <div class="tablewrap"><table>
    <thead><tr><th>{s['games']} games</th><th class="num">MRI 2.0</th><th class="num">Market</th></tr></thead>
    <tbody>
      <tr><td>Picked the winner</td><td class="num">{s['accuracy']:.1%}</td><td class="num">{f"{s['marketAccuracy']:.1%}" if s.get('marketAccuracy') is not None else '&ndash;'}</td></tr>
      <tr><td>Average miss, points</td><td class="num">{s['modelMaePriced'] if s.get('modelMaePriced') is not None else s['mae']}</td><td class="num">{s['marketMae'] if s.get('marketMae') is not None else '&ndash;'}</td></tr>{slope_text}
    </tbody>
  </table></div>
  <p>{gap_text} Over the seventeen archived seasons the model averaged {ref['mae']:.1f} points and
  picked {ref['accuracy']:.1%} winners; a September sample has far less to go on, because the ratings
  lean on last year until this year's results replace them. A size of 1.00 means the lines are the right
  size; below it, they are too extreme &mdash; a favourite laying more points than it wins by.</p>

  <p>Where the model disagreed with the opening number by {MIN_EDGE:g} points or more, the board's own rule:
  <strong>{b['wins']}&ndash;{b['losses']}{f"&ndash;{b['pushes']}" if b['pushes'] else ''}</strong> against the number
  ({f"{b['ats']:.1%}" if b['ats'] is not None else '&ndash;'}; break-even is 52.4%), {signed(b['units'])} units,
  mean closing line value {signed(b['clv']) if b['clv'] is not None else '&ndash;'}.
  That is {b['count']} bets, far too few to say whether the disagreements mean anything.</p>

  <div class="tablewrap"><table>
    <thead><tr><th>Week</th><th class="num">Games</th><th class="num">Winners</th><th class="num">Miss</th>
    <th class="num">Market miss</th><th class="num">Bets</th><th class="num">Units</th></tr></thead>
    <tbody>{weeks}</tbody>
  </table></div>
{forward}"""





def _prior_method_section(payload: dict) -> str:
    model = payload.get("priorModel")
    if not model:
        return ""
    c, fit = model["coefficients"], model.get("talentFit") or {}
    low, acad = model["lowReturning"], model["academies"]
    rmse = model.get("outOfSampleRmse") or {}
    bt = payload.get("priorBacktest")
    table = ""
    if bt:
        rows = "".join(
            f"""<tr><td>{esc(label)}</td><td class="num">{d['old']['games']:,}</td>
            <td class="num">{d['old']['mae']:.2f}</td><td class="num">{d['new']['mae']:.2f}</td>
            <td class="num">{d['maeGain']:+.2f} &plusmn;{d['maeGainError']:.2f}</td>
            <td class="num">{d['old']['marketMae']:.2f}</td></tr>"""
            for label, d in bt["spans"].items())
        table = f"""
  <p>Every game of {bt['seasons'][0]}&ndash;{bt['seasons'][1]} (2020 aside) predicted from only the earlier weeks of its own
  season, once from each prior. Both chains run properly, each season starting from the previous season's ratings under the
  same method, with the new prior's coefficients fitted leaving the predicted season out.</p>
  <div class="tablewrap"><table>
    <thead><tr><th>Games in</th><th class="num">Predicted</th><th class="num">Old prior miss</th>
    <th class="num">New prior miss</th><th class="num">Gain, points</th><th class="num">Market miss</th></tr></thead>
    <tbody>{rows}</tbody></table></div>
  <p>The gain is largest in the first three weeks, where the prior is most of what the ratings know, and fades as results
  replace it. The market still wins every row.</p>"""
    persistence = (f" The gap is not just noise: a team that beat its talent one year did so the next with a correlation of "
                   f"{fit['persistence']:.2f}.") if fit.get("persistence") is not None else ""
    return f"""
  <h2 id="priors">Preseason priors</h2>
  <p>Every season starts from a prior, and for a long time the prior was last season's rating pulled 30% toward
  average for everyone. That treats a team that returns its whole roster like one that lost it to the transfer portal.
  It is now a regression of a season's final rating on three things known before a game is played:</p>
  <p>last season's rating, counted at {c['last_season']:.2f};
  the roster's <strong>talent</strong> (the 247Sports composite, as a z-score within FBS), worth {c['talent']:+.1f} points
  per standard deviation; and <strong>returning production</strong> (the share of last year's production, by predicted points
  added, still on the roster), worth {c['returning']:+.1f} points from none to all of it.</p>
  <p>Fitted on {esc(model['fitted'])} ({model['teamSeasons']:,} team-seasons). Scored by leaving each season out in turn it misses
  by {rmse.get('model', 0):.1f} points where the old prior missed by {rmse.get('old', 0):.1f}. For the teams that returned under
  {low['share']:.0%} of their production ({low['teamSeasons']} team-seasons) the old prior over-rated them by
  {abs(low['oldBias']):.1f} points on average, because a team like that falls about that far from last season. The new prior still
  over-rates them by about {abs(low['newBias']):.0f}.</p>{table}
  <p><strong>Exceptions, on purpose.</strong> The service academies' recruits are not ranked the way everyone else's are, and
  the composite calls Army, Navy and Air Force about {abs(acad['meanZ']):.1f} standard deviations worse than average; across
  {acad['teamSeasons']} team-seasons they beat what that implied by {acad['gap']:.0f} points on average. With talent treated as
  unmeasured for them the prior is off by {abs(acad['gapWithPrior']):.1f}. Teams that were not FBS last year have
  no comparable last season and keep the old prior.</p>
  <p><strong>Talent and results.</strong> Talent alone explains about {fit.get('r2', 0):.0%} of the variation in a season's rating.
  Each team page shows what its roster's talent alone would predict next to what it is actually rated.{persistence}
  In testing, most of the improvement came from talent; returning production adds a smaller one on average, and matters most
  for the few teams that lose nearly everyone.</p>"""

def _sim_method_section(payload: dict) -> str:
    """The method page's account of the simulation, with its own report card."""
    if not payload.get("sim"):
        return ""            # no simulation page this build, so nothing to explain or link to
    weight = sim_season.COMMITTEE_POWER_WEIGHT
    backtest = payload.get("simBacktest")
    card = ""
    if backtest:
        model, exact = backtest["variants"]["model"], backtest["variants"]["exact"]
        bins = "".join(
            f"""<tr><td>{esc(b['range'])}</td><td class="num">{b['teams']:,}</td>
            <td class="num">{b['predicted']:.0%}</td><td class="num">{b['observed']:.0%}</td></tr>"""
            for b in model["calibration"] if b["teams"] >= 50)
        card = f"""
  <p>Graded the honest way: run as it would have been on the morning of weeks
  {', '.join(str(w) for w in backtest['weeks'][:-1])} and {backtest['weeks'][-1]} of every season from
  {backtest['seasons'][0]} to {backtest['seasons'][1]} (2020 excluded), using only what was known then, and
  compared with whether each team finished in the committee's top 12. Each row groups the teams the simulation
  gave that chance; the last columns are how often they did.</p>
  <div class="tablewrap"><table>
    <thead><tr><th>Predicted</th><th class="num">Team-seasons</th><th class="num">Average predicted</th>
    <th class="num">Actually did</th></tr></thead>
    <tbody>{bins}</tbody>
  </table></div>
  <p>Brier score {model['brier']:.3f}, against {backtest['baseBrier']:.3f} for a forecast that knows only that
  12 of about 130 teams make it. In Week 3 alone it was {model['byWeek'].get('3', model['byWeek'].get(3, 0)):.3f}.
  Treating the ratings as exact, with no error bars, scored {exact['brier']:.3f} overall &mdash; nearly the
  same, which is an honest finding: the uncertainty matters most in September and matters little by November.</p>"""
    return f"""
  <h2 id="simulation">Simulation and the playoff</h2>
  <p>The <a href="simulation.html">simulation page</a> plays the rest of the season {sim_season.DEFAULT_SIMS:,}
  times. Each run first draws every team's true strength around its rating, with a spread that shrinks as games
  are played, then plays the remaining games, settles conference standings, plays the ten conference
  championship games, ranks the teams the way the selection committee would, selects the 12-team field, and plays the
  bracket. Counting the runs gives each chance.</p>
  <p><strong>The committee is modelled, not asked.</strong> It ranks by r&eacute;sum&eacute; far more than by
  strength. A blend of {1 - weight:.0%} r&eacute;sum&eacute; and {weight:.0%} power recovers 10.8 of the
  committee's true top 12 and 3.7 of its top 4 across 2014&ndash;2025, with the average team landing 1.5 places
  from its real rank. A little noise is added on top, because even at its best the blend misses about one team in
  twelve. The field follows this year's rules: the ACC, Big 12, Big Ten and SEC champions are in; so is the
  highest-ranked team from the American, Conference USA, MAC, Mountain West, Pac-12 and Sun Belt; Notre Dame is in if it is
  ranked in the top 12; the remaining places go to the highest-ranked teams left.</p>
  <p><strong>Simplifications, stated.</strong> Ties in conference wins are broken by coin flip, not head-to-head.
  Injuries are invisible until they show up in results. The committee blend was chosen using the same twelve
  seasons it is reported on.</p>{card}
  <h3 id="rooting">Who to root for</h3>
  <p>Each team page lists the games this week that the team is not playing in but that move its playoff odds most,
  and the side to cheer. For every game still to kick off, the simulation is run twice more on the same random
  numbers: once with the home side forced to win, once with the visitor. The difference in a team&rsquo;s odds between
  the two is that game&rsquo;s effect on it. Using the same random numbers matters: both runs share every draw except
  that one game&rsquo;s, so what is left is the game and not simulation noise. Reading the effect off the ordinary run
  instead &mdash; comparing the runs where the underdog happened to win with the rest &mdash; would mix in something
  else, because those are also the runs in which the underdog was drawn stronger for the rest of its season. A forced
  upset is drawn the way real upsets happen, usually close, not as a blowout.</p>
  <p>The page shows at most five games, ranked by how much they move the playoff odds; anything under half a point is
  left out as noise. When nothing moves a team&rsquo;s playoff odds that much but a game moves its conference title
  odds, the guide switches to those and says so. A team with less than a half-percent playoff chance, or more than
  99.5%, gets one line instead: nothing this weekend moves the needle, or its fate is in its own hands.</p>"""


def gameday_page(payload: dict) -> str:
    g = payload["gameday"]
    teams = {t["team"]: t for t in payload["teams"]}
    bt = payload.get("gamedayBacktest") or {}
    choice, ahead = bt.get("choice"), bt.get("forecast")

    def chip(name: str) -> str:
        team = teams.get(name)
        if not team:
            return esc(name)
        return f'<span class="nmcell">{identity_mark(team, 16)}<a href="team/{slug(name)}.html">{esc(name)}</a></span>'

    def matchup(away: str, home: str, neutral: bool) -> str:
        return f'<span class="mu">{chip(away)} <span class="muted">{"vs" if neutral else "at"}</span> {chip(home)}</span>'

    confirmed = "".join(f"""<tr><td class="wk">{a['week']}</td><td class="wk">{esc(dt_label(a['date']))}</td>
          <td class="opp">{matchup(a['teams'][0] if a['teams'][1] == a['host'] else a['teams'][1], a['host'], False) if a.get('host') else ' vs '.join(chip(t) for t in a['teams'])}</td>
          <td>{esc(a['city'])}</td></tr>""" for a in g["announced"])

    def why(e: dict) -> str:
        bits = [f"usually ranked around #{e['rankAway']:.0f} and #{e['rankHome']:.0f}"]
        if e["bothTop10"] >= 0.05:
            bits.append(f"both top 10 in {e['bothTop10']:.0%} of seasons")
        if e["bothUnbeaten"] >= 0.05:
            bits.append(f"both unbeaten in {e['bothUnbeaten']:.0%}")
        return " &middot; ".join(bits)

    def forecast_block(w: dict) -> str:
        rows = []
        for e in w["games"]:
            if e["kind"] == "championship":
                game = f'<strong>{esc(e["conference"])} championship game</strong>'
                site = '<span class="muted">wherever it is played</span>'
            else:
                game = matchup(e["away"], e["home"], e["neutral"])
                site = esc(e["venue"] or e["home"])
            rows.append(f"""<tr><td class="num prob"><span class="pbar" style="width:{min(e['probability'] * 170, 170):.0f}px"></span>{_pct(e['probability'])}</td>
              <td class="opp">{game}</td><td>{site}</td><td class="muted small">{why(e)}</td></tr>""")
        left = max(0.0, 1.0 - w["other"] - w["covered"])
        rows.append(f"""<tr class="rest"><td class="num">{_pct(left)}</td><td class="opp muted">Every other game{f" ({w['omitted']} of them)" if w.get('omitted') else ""}</td><td></td><td></td></tr>
          <tr class="rest"><td class="num">{_pct(w['other'])}</td><td class="opp muted">Somewhere off the schedule &mdash; an FCS game, a surprise</td><td></td><td></td></tr>""")
        title = "Conference championship week" if w["championship"] else "Week " + str(w["week"])
        return f"""
  <section class="panel gd">
    <p class="ptitle">{title} &middot; {esc(w['date'])}</p>
    <div class="tablewrap"><table class="slate">
      <thead><tr><th class="num">Chance</th><th>Game</th><th>Site</th><th>Why</th></tr></thead>
      <tbody>{''.join(rows)}</tbody></table></div>
  </section>"""

    blocks = "".join(forecast_block(w) for w in g["weeks"])
    sim_ref = '<a href="simulation.html">season simulation</a>' if payload.get("sim") else "season simulation"

    sites = "".join(f"""<tr><td class="opp">{chip(s['team'])}</td>
          <td class="num prob"><span class="pbar" style="width:{s['hostsAtLeastOnce'] * 110:.0f}px"></span>{_pct(s['hostsAtLeastOnce'])}</td>
          <td class="num">{_pct(s['appearsAtLeastOnce'])}</td></tr>""" for s in g["sites"])

    an = g["armyNavy"]
    last_known = max((a["week"] for a in g["announced"]), default=0)
    visits: dict[str, int] = {}
    for a in g["announced"]:
        for t in a["teams"]:
            visits[t] = visits.get(t, 0) + 1
    hosts: dict[str, int] = {}
    for a in g["announced"]:
        if a.get("host"):
            hosts[a["host"]] = hosts.get(a["host"], 0) + 1
    repeats = [t for t, n in hosts.items() if n > 1]
    repeat_text = (f" This year it has already gone back to {', '.join(esc(t) for t in repeats[:-1])}{' and ' if len(repeats) > 1 else ''}{esc(repeats[-1])} as host."
                   if repeats else " This year it has not yet gone back to a host.")
    seen_twice = [t for t, n in visits.items() if n > 1 and t not in repeats]
    seen_text = (f" It has featured {', '.join(esc(t) for t in seen_twice[:-1])}{' and ' if len(seen_twice) > 1 else ''}{esc(seen_twice[-1])} more than once, but never as the host twice."
                 if seen_twice else "")
    rh = (choice or {}).get("repeatHost")
    rate_text = (f"GameDay has gone back to a host that had already hosted that season at {rh['repeats']} of {rh['stops']} regular-season stops since 2014"
                 if rh else "GameDay does sometimes go back to a host") + ", so this is a discount, not a rule."
    open_weeks = [w["week"] for w in g["weeks"]]
    if not open_weeks:
        span = "the rest of the season"
    elif len(open_weeks) == 1:
        span = "Week " + str(open_weeks[0])
    else:
        span = f"Weeks {open_weeks[0]}&ndash;{open_weeks[-1]}"
    # The live test only earns space on the page once it has something to say: a week the model
    # missed. While every announced week has been its first choice, the section stays off.
    misses = [c["week"] for c in g["check"] if c["host"] and (c["rank"] is None or c["rank"] > 1)]
    miss_text = ("Week " if len(misses) == 1 else "Weeks ") + " and ".join(str(w) for w in misses) + (
        " is the current example." if len(misses) == 1 else " are the current examples.")
    check_rows = "".join(f"""<tr><td class="wk">{c['week']}</td><td class="opp">{' at '.join(chip(t) for t in ([x for x in c['teams'] if x != c['host']] + [c['host']]))}</td>
          <td class="num">{_pct(c['probability']) if c['probability'] is not None else '&ndash;'}</td>
          <td class="num">{('#' + str(c['rank'])) if c['rank'] else '&ndash;'}</td>
          <td>{chip(c['favourite']['away'])} <span class="muted">at</span> {chip(c['favourite']['home'])} <span class="muted">({_pct(c['favourite']['probability'])})</span></td></tr>"""
                           for c in g["check"] if c["host"])

    import math

    coef = dict(zip(g["model"]["features"], g["model"]["coefficients"]))
    halving = math.exp(coef["worst_rank"] * math.log(2))
    both25 = math.exp(coef["both_top25"])
    loss_cut = 1.0 - math.exp(coef["losses"])
    repeat_factor = math.exp(coef.get("hosted_before", 0.0))
    grade = ""
    if choice and ahead:
        grade = f"""
  <p>Two tests, both on 2014&ndash;2025 (2020 aside). <strong>Given the real rankings</strong> for each week, the model picks
  the actual GameDay game out of about {choice['meanCandidates']:.0f} candidates first {choice['candidateSets'][choice['chosen']]['top1']:.0%} of the
  time and in its top three {choice['candidateSets'][choice['chosen']]['top3']:.0%} of the time, leaving each season out in turn (a coin toss
  among the games would be {choice['baseline']['uniformTop1']:.0%}). <strong>The harder test</strong> is this page's job: stand at the end of Week 3, simulate the rest of the
  season, and forecast every stop from Week 8 to the championship game. Across {ahead['stops']} stops, the real site was the model's first choice {ahead['top1']:.0%} of the time,
  in its top three {ahead['top3']:.0%}, and in its top five {ahead['top5']:.0%}.</p>"""

    wrong = f"""
  <p><strong>What we got wrong:</strong> games that are big for reasons the ratings cannot see. {miss_text}</p>
  <div class="tablewrap"><table><thead><tr><th>Wk</th><th>Announced</th><th class="num">Our chance</th><th class="num">Our rank</th><th>Our first choice</th></tr></thead>
    <tbody>{check_rows}</tbody></table></div>
  <p class="muted">Those weeks were announced before this page existed and were not used to fit anything, which makes them the one live test. Early-season stops
  lean on preseason reputation more than the model does; it was built for Week 8 on.</p>""" if misses else ""

    # Once championship week is announced there is nothing left to forecast.
    if open_weeks:
        lead = "Here is the rest, from what has won the show's attention in past seasons and what the season simulation says about who will be ranked where."
        forecast_section = f"""<h2>The forecast</h2>
  <p class="hint">Each row is a game's chance of being the one, out of every game that week, averaged over {g['sims']:,} simulated
  seasons. The rankings in those seasons come from the same résumé-heavy blend the {sim_ref}
  uses for the committee. About {g['model']['otherRate']:.0%} of the time, every week, the show goes somewhere that is not an FBS game at all.</p>
  {blocks}

  <h2>Who is likely to host from here</h2>
  <div class="tablewrap"><table><thead><tr><th>Team</th><th class="num">Hosts at least once, {span}</th>
    <th class="num">Plays in a stop at least once</th></tr></thead><tbody>{sites}</tbody></table></div>"""
    else:
        lead = "Every stop through championship week has been announced, so there is nothing left to forecast but Army&ndash;Navy."
        forecast_section = ""

    body = f"""
  <article class="prose wide">
  <h1>Where will College GameDay be?</h1>
  <p class="lead">A guess, for fun. ESPN announces each week's location the Monday before, so as of Week {g['week']} the show's stops through Week {last_known} are known.
  {lead}
  Not an official anything, and not a ranking.</p>

  <h2>Confirmed</h2>
  <div class="tablewrap"><table class="slate"><thead><tr><th>Wk</th><th>Date</th><th>Game</th><th>Site</th></tr></thead>
    <tbody>{confirmed}</tbody></table></div>

  {forecast_section}

  <h2>Army&ndash;Navy</h2>
  <p>GameDay went to Army&ndash;Navy every year from 2014 to 2021 and has not since. We give it about {_pct(an['estimate'])}
  for the December game, weighted toward the last four years, in which it went {an['lastFour']} times.</p>

  <h2>How it works, and how well</h2>
  <p>The model is a choice among the week's games. Each game gets a score from a handful of things about the two teams, and its chance is its
  share of the week's total. The big ones: how highly the <em>worse</em> of the two teams ranks, where each doubling of its rank roughly
  {'halves' if 0.4 < halving < 0.6 else 'cuts'} a game's chances (to {halving:.0%} of what they were); whether both teams are in the top 25, which makes a game about
  {both25:.1f} times as likely; and losses, each of which, between the two teams, cuts its chances by about {loss_cut:.0%}. Smaller: how the teams ranked last season, and
  how often GameDay has wanted them lately, which is a fair definition of a brand.</p>
  <p>The show does not like to return to the same campus: a host that has already hosted this season has its game's chances cut to
  {repeat_factor:.0%} of what they were. {rate_text} The discount is applied only to hosts already announced, so a school that might host twice
  before the season ends is not marked down for a stop that has not happened yet.{repeat_text}{seen_text}</p>
  <p>What did not help, once the rankings were known: whether GameDay had already visited either team this season, as host or guest, how recently the host had hosted, how
  close the game is expected to be, and whether the host is in the SEC or Big Ten.</p>{grade}
{wrong}
  <p class="muted">Past locations from NCAA.com's history of the show; announcements from ESPN.</p>
  </article>"""
    return page(f"College GameDay forecast — MRI {season_text(payload)}", body, payload,
                description="Where will ESPN's College GameDay be? Announced stops and a forecast for any still to come.")


# The award's mark is site/assets/brand/hidden-heisman.png, derived for the web by scripts/build_brand_assets.py and
# copied to docs/assets with the rest of the brand. This star half in shadow is only the fallback for a build without it.
HIDDEN_HEISMAN_SVG = (
    '<svg class="hhicon" viewBox="0 0 48 48" aria-hidden="true"><defs><clipPath id="hhl"><rect width="24" height="48"/></clipPath></defs>'
    '<circle cx="24" cy="24" r="22" fill="none" stroke="currentColor" stroke-width="2" stroke-dasharray="4 3" opacity=".55"/>'
    '<path d="M24 9l4.4 9 9.9 1.4-7.2 7 1.7 9.8L24 31.6l-8.8 4.6 1.7-9.8-7.2-7 9.9-1.4z" fill="currentColor" opacity=".28"/>'
    '<path clip-path="url(#hhl)" d="M24 9l4.4 9 9.9 1.4-7.2 7 1.7 9.8L24 31.6l-8.8 4.6 1.7-9.8-7.2-7 9.9-1.4z" fill="currentColor"/></svg>')
HIDDEN_HEISMAN_ICON_FILE = "assets/hidden-heisman.png"


def _hidden_icon(up: str = "", size: int = 28) -> str:
    """The award's mark: the artwork when it is in the build, the stand-in otherwise."""
    art = BRAND_WEB / "hidden-heisman.png"
    if art.exists():
        return f'<img class="hhicon" src="{up}{HIDDEN_HEISMAN_ICON_FILE}" alt="The Hidden Heisman" height="{size}">'
    return HIDDEN_HEISMAN_SVG


# The Chaos Meter's mark is site/assets/brand/chaos-icon.png, derived for the web by
# scripts/build_brand_assets.py and copied to docs/assets with the rest of the brand. This crimson
# disc with a bolt-shaped crack through it is only the fallback for a build without it.
CHAOS_SVG = (
    '<svg class="chicon" viewBox="0 0 48 48" aria-hidden="true">'
    '<path fill-rule="evenodd" fill="currentColor" '
    'd="M24 2a22 22 0 1 1 0 44 22 22 0 0 1 0-44Z M26 4 6 28h14v16l20-28h-14Z"/></svg>')
CHAOS_ICON_FILE = "assets/chaos-icon.png"


def _chaos_icon(up: str = "", size: int = 28) -> str:
    """The Chaos Meter's mark: the artwork when it is in the build, the stand-in otherwise."""
    art = BRAND_WEB / "chaos-icon.png"
    if art.exists():
        return f'<img class="chicon" src="{up}{CHAOS_ICON_FILE}" alt="" height="{size}">'
    return CHAOS_SVG


def _hidden_line(line: dict) -> list[tuple[str, int, int]]:
    parts = []
    for label, yds, td in (("Passing", "pass_yds", "pass_td"), ("Rushing", "rush_yds", "rush_td"),
                           ("Receiving", "rec_yds", "rec_td")):
        if line.get(yds, 0) >= 20 or line.get(td, 0):        # a two-yard catch is not part of the story
            parts.append((label, line.get(yds, 0), line.get(td, 0)))
    return parts


def _hidden_heisman_section(payload: dict, teams: dict) -> tuple[str, str]:
    """(the feature card for the latest week, the season's list) for the Heisman page."""
    hh = payload.get("hiddenHeisman") or {}
    latest = hh.get("latest")
    if not latest:
        return "", ""
    award = hh.get("award")

    def team_link(name):
        return f'<a href="team/{slug(name)}.html">{esc(name)}</a>' if name in teams else esc(name)

    w = latest
    won = w.get("points") is not None and w.get("oppPoints") is not None
    result = (f'{"W" if w["points"] > w["oppPoints"] else "L" if w["points"] < w["oppPoints"] else "T"} '
              f'{int(w["points"])}&ndash;{int(w["oppPoints"])} ' if won else "")
    opp = f'{team_link(w["opponent"])}' + (f' <span class="muted">(MRI #{w["opponentRank"]})</span>' if w.get("opponentRank") else
                                          ' <span class="muted">(FCS)</span>')
    tiles = "".join(f'<div class="hhtile"><span class="statl">{k}</span><b>{y:,} yds</b><span>{t} TD</span></div>'
                    for k, y, t in _hidden_line(w["line"]))
    facts = []
    if w.get("rarity") is not None:
        facts.append(f'<b>Top {max(w["rarity"], 0.0001):.2%}</b> of every FBS player-game since 2012 &mdash; '
                     f'#{w["rank"]:,} of {w["of"]:,}')
    facts += [esc(f) for f in w.get("facts", [])]
    heis = w.get("heismanWin")
    listed = len((payload.get("heisman") or {}).get("players") or [])
    facts.append(f'Heisman odds that week: <b>{_pct(heis)}</b>. A game like this is how a name starts climbing.' if heis is not None
                 else f'Not among the top {listed} in the Heisman odds that week. A game like this is how a name gets onto the list.'
                 if listed else "Not on the Heisman board. A game like this is how a name gets onto it.")
    mark = identity_mark(teams[w["team"]], 44) if w["team"] in teams else ""
    card = f"""
  <section class="hhfeature">
    <div class="hhhead">{_hidden_icon()}<p class="ptitle">The Hidden Heisman &middot; Week {w['week']}</p>
      <span class="hhsub">The biggest game this week from outside the power conferences</span></div>
    <div class="hhwho">{mark}<div><h3>{esc(w['player'])}</h3>
      <p class="muted">{team_link(w['team'])} &middot; {esc(w.get('conference') or '')} &middot; {result}vs {opp}</p></div></div>
    <div class="hhtiles">{tiles}</div>
    <ul class="hhfacts">{''.join(f'<li>{f}</li>' for f in facts)}</ul>
  </section>"""

    if award:
        a = award
        a_mark = identity_mark(teams[a["team"]], 44) if a["team"] in teams else ""
        a_tiles = "".join(f'<div class="hhtile"><span class="statl">{k}</span><b>{y:,} yds</b><span>{t} TD</span></div>'
                          for k, y, t in _hidden_line(a["line"]))
        won = a.get("weeksWon") or []
        a_facts = [f'{a["games"]} games' + (f' &middot; weekly winner in week{"s" if len(won) > 1 else ""} '
                                            f'{", ".join(str(w) for w in won)}' if won else "")]
        if a.get("runnersUp"):
            a_facts.append("Next in line: " + ", ".join(f'{esc(r["player"])} ({team_link(r["team"])})' for r in a["runnersUp"][:3]))
        heis_a = a.get("heismanWin")
        a_facts.append(f'Heisman odds at season&rsquo;s end: <b>{_pct(heis_a)}</b>.' if heis_a is not None
                       else "Never in the conversation the Heisman odds were having.")
        card = f"""
  <section class="hhfeature hhseason">
    <div class="hhhead">{_hidden_icon()}<p class="ptitle">The Hidden Heisman &middot; {a['season']} season</p>
      <span class="hhsub">The best player of the year from outside the power conferences, that the Heisman odds never took seriously</span></div>
    <div class="hhwho">{a_mark}<div><h3>{esc(a['player'])}</h3>
      <p class="muted">{team_link(a['team'])} &middot; {esc(a.get('conference') or '')}</p></div></div>
    <div class="hhtiles">{a_tiles}</div>
    <ul class="hhfacts">{''.join(f'<li>{f}</li>' for f in a_facts)}</ul>
  </section>""" + card

    rows = "".join(
        f'<tr><td class="wk">{r["week"]}</td><td class="opp"><span class="nmcell">'
        f'{identity_mark(teams[r["team"]], 16) if r["team"] in teams else ""}{esc(r["player"])}</span> '
        f'<span class="muted">{team_link(r["team"])}</span></td><td class="opp">vs {team_link(r["opponent"]) if r.get("opponent") else ""}</td>'
        f'<td>{" &middot; ".join(f"{y:,} {k.lower()[:4]}, {t} TD" for k, y, t in _hidden_line(r["line"]))}</td>'
        f'<td class="num">{"top " + format(max(r["rarity"], 0.0001), ".2%") if r.get("rarity") is not None else "&ndash;"}</td></tr>'
        for r in reversed(hh.get("winners", [])))
    listing = f"""
  <h2>The Hidden Heisman this season</h2>
  <div class="tablewrap"><table class="slate"><thead><tr><th>Wk</th><th>Player</th><th>Opponent</th><th>Line</th>
    <th class="num" title="Where the stat line ranks among every FBS player-game since 2012">Rarity</th></tr></thead><tbody>{rows}</tbody></table></div>
  <p class="note">One a week, from the Group of Five and the independents (not Notre Dame), leaving out anyone the
  Heisman odds already give more than {5}%. The game is scored on yards and touchdowns &mdash; passing yards count a
  little less, since there are more of them &mdash; and scaled by how good the opponent was going in: up to 30% more
  against a top team, as much as 15% less against a weak one or an FCS side. Decided once each week is final, and never revised.
  When the regular season is over, the season award goes to the player with the most of those points across all his games,
  under the same rules.</p>"""
    return card, listing


def heisman_page(payload: dict) -> str:
    h = payload["heisman"]
    teams = {t["team"]: t for t in payload["teams"]}
    bt = payload.get("heismanBacktest") or {}
    final, ahead = bt.get("final"), bt.get("forecast")
    dates = h["dates"]

    def team_link(name: str) -> str:
        return f'<a href="team/{slug(name)}.html">{esc(name)}</a>' if name in teams else esc(name)

    def mark(name: str, size: int = 22) -> str:
        return identity_mark(teams[name], size) if name in teams else ""

    def move(row: dict) -> str:
        change = row.get("change")
        if change is None or abs(change) < 0.0005:
            return '<span class="mv flat" title="No change since last week">&ndash;</span>'
        kind, arrow = ("up", "&#9650;") if change > 0 else ("down", "&#9660;")
        return f'<span class="mv {kind}" title="Change in chance to win since last week, in points">{arrow}{abs(change) * 100:.1f}</span>'

    def line(row: dict) -> str:
        s = row["line"]
        if row["group"] == "QB":
            return f"{s['passYds']:,} pass yds, {s['passTd']} TD &middot; {s['rushYds']:,} rush, {s['rushTd']} TD"
        if row["group"] == "RB":
            return f"{s['rushYds']:,} rush yds, {s['rushTd']} TD &middot; {s['recYds']:,} rec"
        return f"{s['recYds']:,} rec yds, {s['recTd']} TD" + (f" &middot; {s['rushYds']:,} rush" if s["rushYds"] >= 100 else "")

    market = h.get("market")

    def market_cell(row: dict) -> str:
        if not market:
            return ""
        m = row.get("market")
        return (f'<td class="num small" title="Sportsbook odds; the implied chance of {_pct(m["implied"])} includes the book\'s margin">{m["odds"]:+d}</td>'
                if m else '<td class="num muted">&ndash;</td>')

    def path(row: dict) -> str:
        if row["winIfTop4"] is None or row["winIfNot"] is None:
            return '<span class="muted">&ndash;</span>'
        return (f"{_pct(row['winIfTop4'])} if {esc(row['team'])} finishes top 4 "
                f"<span class=\"muted\">({_pct(row['teamTop4'])} likely)</span> &middot; {_pct(row['winIfNot'])} if not")

    body_rows = "".join(f"""<tr>
      <td class="wk">{i}</td>
      <td class="opp"><span class="nmcell">{mark(r['team'])}<strong>{esc(r['player'])}</strong></span>
        <div class="muted small">{esc(r['position'])} &middot; {team_link(r['team'])}{f' &middot; <span style="white-space:nowrap">#{r["teamRank"]}, {r["teamRecord"]}</span>' if r.get('teamRank') else ""}</div></td>
      <td class="num prob"><span class="pbar" style="width:{min(r['win'] * 240, 130):.0f}px"></span>{_pct(r['win'])}</td>
      <td>{move(r)}</td>
      <td class="num">{_pct(r['finalist'])}</td>
      <td class="muted small">{line(r)}</td>
      <td class="num">{f"{r['pace']:,}" if r.get('pace') else '&ndash;'}</td>{market_cell(r)}
      <td class="small">{path(r)}</td></tr>""" for i, r in enumerate(h["players"], 1))
    position_text = ", ".join(f"{name} {_pct(v)}" for name, v in sorted(h["byPosition"].items(), key=lambda kv: -kv[1]))

    field_section = ""
    if h.get("field"):
        first = len(h["players"]) + 1
        field_rows = "".join(f"""<tr>
      <td class="wk">{r.get('rank', first + i)}</td>
      <td class="opp"><span class="nmcell">{mark(r['team'], 18)}<strong>{esc(r['player'])}</strong></span>
        <div class="muted small">{esc(r['position'])} &middot; {team_link(r['team'])}{f' &middot; <span style="white-space:nowrap">#{r["teamRank"]}, {r["teamRecord"]}</span>' if r.get('teamRank') else ""}</div></td>
      <td class="num prob"><span class="pbar" style="width:{min(r['win'] * 240, 130):.0f}px"></span>{_pct(r['win'])}</td>
      <td>{move(r)}</td>
      <td class="num">{_pct(r['finalist'])}</td>
      <td class="muted small">{line(r)}</td>
      <td class="num">{f"{r['pace']:,}" if r.get('pace') else '&ndash;'}</td></tr>""" for i, r in enumerate(h["field"]))
        field_section = f"""
  <details class="field"><summary><h2 style="display:inline">The rest of the field</h2> <span class="muted small">&middot; ranks {first}&ndash;{first + len(h['field']) - 1}</span></summary>
    <p>Every other candidate the model scored, {len(h['field'])} more: the players on teams in the top 45 of our ratings who rank among the leading quarterbacks,
    running backs and receivers in yards and touchdowns. Their chances are small but not zero, and they are what the &ldquo;everyone else&rdquo; line above is made of.</p>
    <div class="tablewrap"><table class="slate heisman"><thead><tr><th>#</th><th>Player</th><th class="num">Win</th><th title="Change since last week">Wk</th><th class="num" title="Chance of finishing in the top four of the voting, the ceremony's finalists">Finalist</th>
      <th>So far</th><th class="num" title="Projected total yards at the end of the regular season">Proj. yds</th></tr></thead>
      <tbody>{field_rows}</tbody></table></div>
  </details>"""

    finalists = h.get("finalists")
    finalists_section = ""
    if finalists:
        def finalist_row(r: dict) -> str:
            detail = f' &middot; <span style="white-space:nowrap">#{r["teamRank"]}, {r["teamRecord"]}</span>' if r.get("teamRank") else ""
            return f"""<tr>
      <td class="opp"><span class="nmcell">{mark(r['team'])}<strong>{esc(r['player'])}</strong></span>
        <div class="muted small">{f"{esc(r['position'])} &middot; " if r.get('position') else ""}{team_link(r['team'])}{detail}</div></td>
      <td class="num">{f"#{r['rank']}" if r.get('rank') else '&ndash;'}</td>
      <td class="num">{_pct(r.get('finalist'))}</td>
      <td class="num muted">{_pct(r.get('before'))}</td>
      <td class="num prob"><span class="pbar" style="width:{min((r['win'] or 0) * 150, 130):.0f}px"></span>{_pct(r['win'])}</td>
      <td class="muted small">{line(r) if r.get('line') else 'Not scored by the model'}</td></tr>"""

        missed = "".join(f" We had {esc(m['player'])} ({esc(m['team'])}) #{m['rank']}, with a {_pct(m['finalist'])} chance of being invited. No invitation came."
                         for m in finalists["missed"])
        finalists_section = f"""
  <h2>The finalists</h2>
  <div class="tablewrap"><table class="slate heisman"><thead><tr><th>Player</th><th class="num" title="Where the last odds before the vote ranked the player">Our rank</th>
    <th class="num" title="The chance those odds gave of being a finalist">Finalist chance</th><th class="num" title="Chance to win before the finalists were named">Win, before</th>
    <th class="num" title="Chance to win now that only the finalists can">Win, now</th><th>Season</th></tr></thead>
    <tbody>{"".join(finalist_row(r) for r in finalists["players"])}</tbody></table></div>
  <p><strong>What the announcement changes.</strong> Only a finalist can win, so the {_pct(finalists['others'])} chance we had given everyone else is gone, and each finalist's
  last chance is scaled up in proportion. That is the whole adjustment: the order among them does not change, and the model reads nothing else into who was invited.{missed}</p>
  <p class="hint"><a href="{esc(finalists['source'])}">The Heisman Trust's announcement</a>.</p>
  <h2>The last odds before the vote</h2>"""

    result = h.get("result")
    if result:
        status = (f'<p class="hint"><strong>{esc(result["winner"])} ({esc(result["team"])}) won the {h["season"]} Heisman Trophy</strong>, named '
                  f'{esc(dt_label(dates["ceremony"])) if dates else ""}. The odds below are the last ones before the ballots were in, as of Week {h["week"]}, and were not updated after.</p>')
    elif finalists and dates:
        status = (f'<p class="hint"><strong>Voting closed {esc(dt_label(dates["votingDeadline"]))}.</strong> The winner is named '
                  f'{esc(dt_label(dates["ceremony"]))}. Our odds were last run through Week {h["week"]}, before the ballots were in.</p>')
    elif h.get("closed") and dates:
        status = (f'<p class="hint"><strong>Voting closed {esc(dt_label(dates["votingDeadline"]))}.</strong> These are the last odds before the ballots '
                  f'were in, as of Week {h["week"]}; they are not updated after the voters have decided. Finalists were announced '
                  f'{esc(dt_label(dates["finalistsAnnounced"]))} and the winner is named {esc(dt_label(dates["ceremony"]))}.</p>')
    elif dates:
        status = (f'<p class="hint">Updated {esc(dt_label(h["updated"]))}, through Week {h["week"]}. Ballots are due {esc(dt_label(dates["votingDeadline"]))}, '
                  f'when the finalists are announced; the winner is named {esc(dt_label(dates["ceremony"]))}. Championship games count; bowls and the playoff do not.</p>')
    else:
        status = (f'<p class="hint">Updated {esc(dt_label(h["updated"]))}, through Week {h["week"]}. Ballots are due in early December, after the conference '
                  f'championship games, which count; bowls and the playoff do not.</p>')

    market_note = ""
    if market:
        market_note = (f'<p class="hint"><strong>Market</strong> is what a sportsbook was paying on {esc(dt_label(market["asOf"]))} ({esc(market["source"])}). '
                       f'{esc(market["note"])} It is here as a benchmark, to show where the model and the betting market disagree; it is not used to make a single number above.</p>')

    reach_section = ""
    if h.get("reach"):
        rows_reach = "".join(f"""<tr><td class="opp"><span class="nmcell">{mark(r['team'], 18)}<strong>{esc(r['player'])}</strong></span>
            <span class="muted small"> {esc(r['position'])} &middot; {esc(r['team'])}</span></td>
            <td class="num prob"><span class="pbar" style="width:{min(r['finalist'] * 150, 130):.0f}px"></span>{_pct(r['finalist'])}</td>
            <td class="num muted">{_pct(r['win'])}</td></tr>""" for r in h["reach"])
        dfn = h.get("defenders") or {}
        defender_text = ""
        if dfn:
            years = ", ".join(str(y) for y in dfn["years"])
            watch = ", ".join(f"{esc(w['player'])} ({esc(w['team'])})" for w in dfn.get("watch") or [])
            defender_text = (f"<p><strong>Not in this table: defenders.</strong> A player who was mainly a defender has been invited to New York in {dfn['count']} of the last "
                             f"{dfn['seasons']} seasons ({years}), so a share of the four places usually goes to someone the model does not score."
                             + (f" The leading defensive players on top-ranked teams right now, by tackles, sacks and takeaways: {watch}." if watch else "") + "</p>")
        cal = ""
        if ahead and ahead.get("finalistBrier"):
            cal = (f" These chances were rescaled after the backtest showed the raw ones running high for everyone but the favorites (a candidate given 9% reached New York about 5% of the time); "
                   f"on held-out seasons that trimmed the error a little, from {ahead['finalistBrier']['raw']:.4f} to {ahead['finalistBrier']['calibrated']:.4f}.")
        reach_section = f"""
  <details class="reach"{' open' if h['week'] >= 9 else ''}><summary><h2 style="display:inline">Who reaches New York</h2></summary>
    <p>The Trust invites three to five players to the ceremony, usually four. This is each candidate's chance of finishing in the top four of the voting, most likely first.
    Added up, the chances come to about {h.get('expectedFinalists', 0):.1f} offensive finalists.{cal}</p>
    <div class="tablewrap"><table class="slate"><thead><tr><th>Player</th><th class="num">Finalist</th><th class="num muted">Win</th></tr></thead><tbody>{rows_reach}</tbody></table></div>
    {defender_text}
  </details>"""

    sim_ref = '<a href="simulation.html">season simulation</a>' if payload.get("sim") else "season simulation"
    wk = sorted(ahead["byWeek"], key=int) if ahead else []
    week_rows = "".join(f"""<tr><td class="wk">{w}</td>
        <td class="num">{ahead['byWeek'][w]['forecast']['top3']:.0%}</td><td class="num muted">{ahead['byWeek'][w]['current']['top3']:.0%}</td>
        <td class="num">{ahead['byWeek'][w]['forecast']['top1']:.0%}</td><td class="num muted">{ahead['byWeek'][w]['current']['top1']:.0%}</td></tr>""" for w in wk)
    result_section = ""
    if result:
        rows_r = "".join(f'<tr><td class="wk">{f["finish"]}</td><td class="opp"><span class="nmcell">{mark(f["team"])}<strong>{esc(f["player"])}</strong></span>'
                         f'<div class="muted small">{team_link(f["team"])}</div></td><td class="num">{f["points"]:,}</td></tr>' if f["points"] is not None else
                         f'<tr><td class="wk">{f["finish"]}</td><td class="opp"><strong>{esc(f["player"])}</strong></td><td class="num">&ndash;</td></tr>'
                         for f in result["finalists"])
        voters = f" {result['voters']:,} voters." if result.get("voters") else ""
        src = f' <a href="{esc(result["source"])}">Source</a>.' if result.get("source") else ""
        result_section = f"""
  <h2>The vote</h2>
  <div class="tablewrap"><table class="slate"><thead><tr><th>Finish</th><th>Player</th><th class="num">Points</th></tr></thead><tbody>{rows_r}</tbody></table></div>
  <p class="hint">Ballots are scored 3-2-1.{voters}{src}</p>"""
    past_rows = ""
    if result:
        cells = []
        for w in ("3", "7", "11", "13"):
            d = result["byWeek"].get(w)
            cells.append(f'<td class="num">#{d["rank"]} <span class="muted">({_pct(d["p"])})</span></td>' if d else '<td class="num">&ndash;</td>')
        past_rows += f'<tr><td class="wk">{h["season"]}</td><td class="opp">{esc(result["winner"])}</td>{"".join(cells)}</tr>'
    if ahead:
        detail = ahead["byWeekDetail"]
        for year in sorted(next(iter(detail.values())), reverse=True):
            cells = []
            for w in ("3", "7", "11", "13"):
                d = detail[w][year]
                if d["rank"]:
                    cells.append(f'<td class="num">#{d["rank"]} <span class="muted">({_pct(d["p"])})</span></td>')
                else:
                    cells.append('<td class="num">&ndash;</td>')
            past_rows += f'<tr><td class="wk">{year}</td><td class="opp">{esc(h["winners"].get(year, ""))}</td>{"".join(cells)}</tr>'
    tried = ""
    if ahead and ahead.get("variants"):
        rows_v = "".join(f'<tr><td class="opp">{esc(k)}</td><td class="num">{v["meanLogLoss"]:.3f}</td><td class="num">{v["earlyLogLoss"]:.3f}</td><td class="num">{v["meanTop3"]:.0%}</td></tr>'
                         for k, v in ahead["variants"].items())
        extra = ""
        for label, r in (final or {}).get("candidateSets", {}).items():
            if "late" in label or "top-25" in label:
                extra += f"<li>{esc(label)}: log loss {r['logLoss']:.2f}, against {final['candidateSets'][final['chosen']]['logLoss']:.2f} without it.</li>"
        tried = f"""<details><summary>What was tried and did not help</summary>
    <p>Each of these was tested the same way as everything else, and the plain version won or tied. Lower log loss is better; the first two columns are the average over the six weeks and over weeks 3 and 5.</p>
    <div class="tablewrap"><table class="slate"><thead><tr><th>Way of projecting</th><th class="num">Log loss</th><th class="num">Weeks 3&ndash;5</th><th class="num">Winner in top 3</th></tr></thead><tbody>{rows_v}</tbody></table></div>
    <p class="hint">"Team link" makes a player's finish move with his team's simulated results (they are correlated about {ahead.get('teamLink', 0):.2f} in the history). "Last season" pulls a player's early-season rate toward what he did last year instead of toward the average for his position.</p>
    {'<ul>' + extra + '</ul>' if extra else ''}</details>"""
    grade = ""
    if final and ahead:
        chosen = final["candidateSets"][final["chosen"]]
        best_base = max(final["baselines"][k] for k in ("mostProductive", "mostProductiveOnATopFiveTeam", "bestOnTheBestTeam"))
        grade = f"""
  <h2>How it has done</h2>
  <p>Two tests, both on past seasons, both leaving the season being predicted out of everything the model learned.
  <strong>Given a finished regular season</strong>, it names the winner first {chosen['top1']:.0%} of the time and has him in its top three
  {chosen['top3']:.0%} of the time, across {final['seasons']} seasons ({final['years'][0]}&ndash;{final['years'][1]}). Picking the most productive player on a top-five team
  manages {best_base:.0%}.</p>
  <p><strong>Standing partway through a season</strong> is this page's real job. At each of six points in each season from {ahead['seasons'][0]} to {ahead['seasons'][1]}, it saw only
  what was known then, simulated the rest, and ranked the field. The last two columns are the same model applied to the standings as they stood, with no simulated season and no projection.</p>
  <div class="tablewrap"><table class="slate"><thead><tr><th>Through week</th><th class="num">Winner in its top 3</th><th class="num muted">standings only</th>
    <th class="num">Winner first</th><th class="num muted">standings only</th></tr></thead><tbody>{week_rows}</tbody></table></div>
  <p class="hint">Thirteen seasons is a small sample: each season moves a rate by about eight points, so read the pattern, not any one week. Where it says a candidate has a
  20&ndash;30% chance, candidates like that have won about that often; the very small chances run a little high.</p>
  {tried}
  <details><summary>Every winner, and where the model had him</summary>
    <div class="tablewrap"><table class="slate"><thead><tr><th>Year</th><th>Winner</th><th class="num">Week 3</th><th class="num">Week 7</th><th class="num">Week 11</th><th class="num">Week 13</th></tr></thead>
    <tbody>{past_rows}</tbody></table></div>
    <p class="hint">Rank among about 65 candidates, and the chance it gave him. A dash means he was not among them yet.</p></details>"""

    hidden_card, hidden_list = _hidden_heisman_section(payload, teams)
    body = f"""
  <article class="prose wide">
  <h1>Heisman odds</h1>
  <p class="lead">Who is likely to win the Heisman Trophy, and who is likely to be in New York. A model's guess, built to be checked: below the table is how it has done on every season since 2013.</p>
  {status}
  {result_section}
  {finalists_section}
  <div class="tablewrap"><table class="slate heisman"><thead><tr><th>#</th><th>Player</th><th class="num">Win</th><th title="Change since last week">Wk</th><th class="num" title="Chance of finishing in the top four of the voting, the ceremony's finalists">Finalist</th>
    <th>So far</th><th class="num" title="Projected total yards at the end of the regular season">Proj. yds</th>{'<th class="num" title="What a sportsbook is paying, as a benchmark. It does not feed the model.">Market</th>' if market else ''}<th>What has to happen</th></tr></thead>
    <tbody>{body_rows}</tbody>
    <tbody><tr class="rest"><td></td><td class="opp muted">Everyone else</td><td class="num">{_pct(h['rest'])}</td><td colspan="{6 if market else 5}"></td></tr></tbody></table></div>
  <p class="hint">Where the chance sits, by position: {position_text}. {h['candidates']} candidates were scored across {h['sims']:,} simulated seasons.</p>
{field_section}
{hidden_card}

{market_note}
  {reach_section}
  {hidden_list}
  <h2>How it works</h2>
  <p>The rest of the season is played out {h['sims']:,} times with the same engine as the {sim_ref}, so a team that loses twice in November is a different
  argument from one that goes unbeaten, and each simulated season knows which it is. Each candidate's finished stat line is projected from what he has done and how many games
  his team has left, using what actually happened to candidates at this point of every past season (hot starts cool, and some players get hurt). Then a model
  that weighs what voters have rewarded &mdash; how much he produced compared with the rest of the field, how he compares within his position, and how good his team is &mdash;
  picks a winner in each simulated season. The chances are how often each player won.</p>
  <p><strong>What it cannot see.</strong> Defenders are not candidates: nobody who was mainly a defender has won since 1997, but a great one will still
  take votes, and those sit in &ldquo;everyone else.&rdquo; A player who does something remarkable on both sides of the ball, or in one famous game, is worth more to a voter
  than a stat line says (Travis Hunter in 2024 is the case the model missed worst). A player's output and his team's results are simulated separately, though in life they move together.
  And it knows nothing of injuries that have not happened yet, except in the proportions they have happened before.</p>
  {grade}
  </article>"""
    return page(f"Heisman odds — MRI {season_text(payload)}", body, payload,
                description="Who is likely to win the Heisman Trophy, from a season simulation and a model graded on every season since 2013.")


def dt_label(iso: str) -> str:
    import datetime as _dt

    return _dt.date.fromisoformat(iso).strftime("%b %-d")

def method_page(payload: dict) -> str:
    if chrome_for(payload).sport == "basketball":
        return bb_method_page(payload)
    body = f"""
  <article class="prose">
  <h1>Method</h1>

  <p>MRI is a computer rating system for college football. It ran as an Excel
  workbook from 2000 to 2019 and was rebuilt in {payload['season']}. Two ratings are
  published: the original formula, unchanged, and its replacement.</p>

  <h2>MRI Classic</h2>
  <p>The 2018 formula, frozen. Each game earns a team credit weighted by how good
  its opponent was:</p>
  <pre>win   →  min( 35, margin) × OppWin%  × OppOppWin%
loss  →  max(−35, margin) × OppLoss% × OppOppLoss%</pre>
  <p>and the season rating adds those up alongside win percentage and four
  statistical z-scores:</p>
  <pre>MRI = 25 × Win%  +  25 × OppWin%  +  10 × OppOppWin%  +  Σ game credit
    +  5 × z(RushYds/G)  +  5 × z(PassYds/G)
    +  7 × −z(YdsAllowed/G)  +  3 × z(TurnoverMargin)</pre>
  <p>The Python port reproduces every rating published across the 2003&ndash;2019
  workbooks to within 5&times;10<sup>−13</sup>, with identical top-25 ordering in all
  seventeen seasons. It is kept for continuity, and because a baseline you cannot
  beat is a baseline worth keeping.</p>

  <h2>MRI 2.0</h2>
  <p>Classic measures schedule strength as opponents' win percentage times their
  opponents' win percentage. That treats a 9&ndash;3 Sun Belt team and a 9&ndash;3 SEC team as
  equal tests, because win percentage does not know who anyone played.</p>
  <p>MRI 2.0 turns every game into one equation &mdash;</p>
  <pre>margin  =  rating(home)  −  rating(away)  +  home field</pre>
  <p>&mdash; and solves the whole season at once. A team's rating then depends on its
  opponents' ratings, which depend on theirs, all the way down. Strength of schedule
  stops being a separate statistic and becomes a property of the solution.</p>
  <p>Four further differences:</p>
  <ul>
    <li><strong>Margin is compressed, not capped.</strong> Classic truncates at ±35, so a
    34-point win and a 60-point win score the same. Here margin passes through a curve
    that is near-identity inside two touchdowns and flattens beyond it.</li>
    <li><strong>Ratings are pulled toward a prior</strong> carried from last season, so the
    first month is signal rather than noise. The pull fades on its own as games accumulate.</li>
    <li><strong>Home field is estimated</strong> from the games themselves rather than assumed,
    and neutral sites are excluded. It currently sits at {payload['homeField']:.1f} points.</li>
    <li><strong>FCS opponents are rated individually.</strong> Classic pooled every non-FBS
    team into a single 7&ndash;105 entity, so beating North Dakota State and beating Mercer
    scored identically.</li>
  </ul>

  <h2>Two numbers</h2>
  <p><strong>Power</strong> answers how good a team is, in points against an average FBS
  team, so the gap between two teams is a predicted spread. <strong>R&eacute;sum&eacute;</strong>
  answers what a team has earned, measured as wins above what an average team would have
  managed against the same schedule at the same sites. Classic conflated these, which is
  why it was hard to bet with.</p>

  <h2>Does it work</h2>
  <p>Tested by walking forward through all seventeen archived seasons: fit on the games
  played so far, score the games that come next, never on data it has seen.</p>
  <table class="compare">
    <thead><tr><th></th><th>MRI 2.0</th><th>MRI Classic</th></tr></thead>
    <tbody>
      <tr><td>Straight-up accuracy</td><td><strong>73.6%</strong></td><td>72.0%</td></tr>
      <tr><td>Margin error</td><td>13.0 pts</td><td>n/a</td></tr>
      <tr><td>Brier score</td><td>0.177</td><td>n/a</td></tr>
    </tbody>
  </table>
  <p>MRI 2.0 wins 13 of 17 seasons. Its hyperparameters were searched on 2003&ndash;2013
  and the margin is reported on 2014&ndash;2019, which took no part in the search.</p>

  <h2>The retroactive track: 1978&ndash;2019</h2>
  <p>MRI 2.0 is also computed for every season back to 1978, the first year of the
  Division I-A split &mdash; the seasons pages label these "retroactive" and keep them in
  their own table, separate from both Classic and the current, real-time rating. Nothing
  about the formula changes; only the games do. 1978 rather than further back because
  before the split there is no consistent answer to who counts as top-division, and
  because shorter old-time schedules leave the schedule-strength solver with less to
  work with connecting one region to another.</p>
  <p>1978&ndash;2002 comes straight from the game-by-game feed, the same source 2020&ndash;present
  already uses; 2003&ndash;2019 comes from the same workbooks Classic runs on. Both leave out
  the box-score offense/defense split Classic-era yardage makes possible &mdash; the Power
  and r&eacute;sum&eacute; numbers never used it anyway, so nothing about the rating itself is
  weaker for these seasons, only the extra split some seasons show and others don't. The
  chain's first three seasons, 1978&ndash;1980, start cold with no real prior behind them
  yet and are marked accordingly; by 1981 every rating carries as much real history as
  any other season's does.</p>

{_prior_method_section(payload)}
{_homefield_method_section(payload)}
{_sim_method_section(payload)}
{_coaches_method_section(payload)}
{_chaos_method_section(payload)}
  <h2>What it cannot do</h2>
  <p>A margin error near 13 points is roughly where closing betting spreads sit. That is
  the honest signal that this model should not be expected to beat a closing line. If it
  has an edge anywhere it is against opening numbers, and that claim will be backtested
  and reported here before it is acted on &mdash; including if the answer is no.</p>
  </article>"""
    return page(f"Method — MRI {season_text(payload)}", body, payload,
                description="How the MRI rating system works, and how well it does.")


def _coaches_method_section(payload: dict) -> str:
    """The hot-seat model: what it's fit on, how it validated, and what it can't see.
    Validation numbers only - no live per-coach odds, which stay on the unlisted pages."""
    model = payload.get("coachesModel")
    if not model:
        return ""
    verdict = "cleared" if model["passed"] else "did not clear"
    return f"""
  <h2>Coaches: the hot-seat model</h2>
  <p>A logistic regression for the chance a head coach is fired or pushed out at a
  season's end, from what's known at that point: how the team did against its own
  normal level and against its own preseason expectation, win percentage and
  conference win percentage, tenure year, whether it's a power-conference job, and
  (where it's measurable) how the roster's talent compares. Walked forward by
  season - fit only on seasons before the one being scored - against a baseline of
  win percentage and tenure year alone.</p>
  <table class="compare">
    <thead><tr><th></th><th>Model</th><th>Baseline</th></tr></thead>
    <tbody>
      <tr><td>AUC</td><td><strong>{model['aucFull']:.3f}</strong></td><td>{model['aucBaseline']:.3f}</td></tr>
      <tr><td>Brier score</td><td><strong>{model['brierFull']:.4f}</strong></td><td>{model['brierBaseline']:.4f}</td></tr>
    </tbody>
  </table>
  <p>The model {verdict} its own bar: beating the baseline on Brier score in
  {model['seasonsFullBetter']} of {model['seasonsTotal']} held-out seasons
  ({model['trainSeasons'][0]}&ndash;{model['trainSeasons'][1]}, {model['teamSeasons']} coach-seasons,
  {model['positives']} of them a firing).</p>
  <p><strong>What it can't see:</strong> buyouts, the biggest confounder, aren't in any data
  source here - a program that can't afford to fire a coach keeps one this model would
  otherwise flag. Athletic-director turnover and scandals aren't either. And a coach
  leaving on their own for a better job is a real, common outcome this model was never
  asked to predict - that's a separate label entirely, not a gap in this one.</p>
"""


def _chaos_method_section(payload: dict) -> str:
    chaos = payload.get("chaos")
    if not chaos:
        return ""
    calibration = (chaos.get("archive") or {}).get("calibration") or {}
    bands = calibration.get("bands") or {}

    def band_line(name: str, span: str) -> str:
        b = bands.get(name)
        if not b:
            return ""
        return f"<li><strong>{span}</strong>: a={b['a']:.2f}, b={b['b']:+.2f}, fit on {b['n']:,} games</li>"

    band_list = "".join(band_line(n, s) for n, s in
                        (("early", "Weeks 1&ndash;3"), ("mid", "Weeks 4&ndash;7"), ("late", "Week 8 on, and Bowls")))
    fitted = calibration.get("fittedThrough") or {}
    return f"""
  <h2 id="chaos">Chaos and Fallout</h2>
  <p>The <a href="chaos.html">Chaos archive</a> measures how surprising a week's results were, against the
  model's own pregame odds rather than a plain upset count. For each completed game, the winner's pregame
  win probability <em>p</em> costs a surprisal of &minus;ln(<em>p</em>): a 45% underdog winning costs little,
  a 5% underdog winning costs a great deal more. The model's own expectation for that cost &mdash; a game's
  entropy &mdash; is &minus;[<em>p</em>&nbsp;ln&nbsp;<em>p</em> + (1&minus;<em>p</em>)&nbsp;ln(1&minus;<em>p</em>)].
  A week's chaos is the total surprisal less the total entropy, standardised by the square root of its total
  variance &mdash; each game contributing <em>p</em>(1&minus;<em>p</em>)&middot;(ln(<em>p</em>/(1&minus;<em>p</em>)))&sup2;
  &mdash; into a single <em>z</em>. The published score is <em>z</em>'s percentile against every other archived
  week: "wilder than 91% of weeks since 1978."</p>
  <p><strong>Recalibrated first.</strong> The model's own lines run overconfident early in a season (see the
  <a href="method.html#priors">priors above</a>), and an overconfident line makes a week look chaotic simply
  because the model is wrong, not because the world was. Before scoring, every pregame probability is passed
  through a logistic recalibration fit separately for three bands of the season &mdash; walked forward from
  every archived season, never from the week it is scoring &mdash; and checked afterward: mean <em>z</em> within
  0.1 of 0 and its standard deviation within 0.1 of 1, both overall and within each band.</p>
  {f'<ul>{band_list}</ul>' if band_list else ''}
  {f"<p class='muted'>Currently fitted through the {fitted.get('season')} season, week {fitted.get('week')}.</p>" if fitted else ''}
  <p>1978&ndash;1980 are scored and shown in the archive like any other season, flagged rather than dropped, but
  take no part in the recalibration fit, the self-check, or the percentile ranking: the chain starts cold there
  with no real prior, so those weeks read as more surprising than the football deserves credit for &mdash; exactly
  what the recalibration guard exists to catch, not import.</p>
  <p><strong>Fallout is a different question.</strong> Chaos asks how unlikely the results were; Fallout asks how
  much they mattered, as half the sum, over every team, of the week-over-week change in its playoff odds from the
  <a href="simulation.html">season simulation</a>. A week can be wild with little at stake &mdash; blowout losses by
  teams already out of the race &mdash; or ordinary on the field but reshape the field, when the teams involved were
  exactly the ones a playoff spot rode on. Fallout only exists for the current season, since the simulation's own
  history starts with it, and is not yet percentile-ranked against anything.</p>"""


def _homefield_method_section(payload: dict) -> str:
    data = payload.get("homefield")
    if not data:
        return ""
    gate = data["gate"]
    best = max(gate.values(), key=lambda g: g["t"])
    return f"""
  <h2>Home field by stadium</h2>
  <p>The model gives every home team the same {payload['homeField']:.1f} points. Tested in
  September 2026: should that number move with the stadium, or
  with the trip? Every FBS game from {data['seasons'][0]} was predicted from ratings that had
  only seen earlier weeks, and what the scoreboard said beyond that prediction was split two
  ways &mdash; into the trip (altitude, miles, time zones, early kickoffs, how full the stands
  usually are), fitted by least squares, and into each stadium, with each stadium's average
  shrunk toward zero by empirical Bayes: <em>n</em> / (<em>n</em> + <em>k</em>) of its raw
  mean, where <em>k</em> is game-to-game noise over the real spread between stadiums.</p>
  <p>Fitted only on seasons before the one being scored, neither piece, nor both, predicted
  games better than the single number: the best variant cleared a paired
  <em>t</em> of {best['t']:+.2f} against a bar of 2, and was better in {best['seasonsBetter']} of
  {best['seasons']} seasons. {"No stadium's own effect can be told apart from average." if not data["anyExcludesZero"] else ""}
  So the lines are unchanged, and the findings are published as a
  <a href="homefield.html">description of the past</a>. The FCS games are left out of the fit:
  the model under-rates the FBS side in them by enough to swamp everything else, which is its
  own problem.</p>"""


def bb_betting_page(payload: dict, betting: dict, board: dict) -> str:
    """The basketball analysis view, led by the verdict rather than the card.

    Football's betting page opens with its finding and then shows a flagged
    list, because football's backtest found a live signal in closing line value.
    Basketball's found nothing at all, so there is no flagged list here and
    nothing on the page is filtered to resemble one. The disagreements are shown
    because they are interesting; the page says plainly that they have not made
    money, above the table rather than below it.
    """
    espn = betting.get("espn_headline") or {}
    dk = betting.get("dk_headline") or {}
    break_even = espn.get("breakEven", 0.5238)

    def bucket_rows(records, with_clv=False):
        out = []
        for row in records or []:
            if row["edge"] == "ALL":
                continue
            clv = f"{row['clv']:+.2f}" if with_clv and row.get("clv") is not None else "&ndash;"
            out.append(f"""
      <tr>
        <td>{esc(row['edge'])}</td>
        <td class="num">{row['bets']}</td>
        <td class="num {'over' if row['ats'] >= break_even else 'under'}">{row['ats']:.1%}</td>
        <td class="num">{row['units']:+.1f}</td>
        <td class="num muted">{clv}</td>
      </tr>""")
        return "".join(out)

    seasons = espn.get("atsBySeason") or {}
    season_rows = "".join(
        f"<tr><td>{esc(k)}</td><td class=\"num {'over' if v >= break_even else 'under'}\">{v:.1%}</td></tr>"
        for k, v in sorted(seasons.items())
    )

    games = board.get("disagreements") or []
    held = [g for g in board.get("games") or [] if g.get("suspectMarket") is not None]
    suspect_block = ""
    if held:
        items = "; ".join(
            f"{esc(g['away'])} vs {esc(g['home'])} ({g['suspectMarket']:+.1f} for {esc(g['home'])} in the feed)" for g in held)
        suspect_block = f"""
  <p class="note">Held back as probably reversed: {items}. On a neutral court the data feed
  sometimes quotes the spread from the other team, and a gap this large against the model
  is more likely that than a real disagreement. These games are not scored or tracked.</p>"""
    if games:
        card = "".join(f"""
      <tr>
        <td class="wk">{esc(g['day'][5:])}</td>
        <td class="opp">{esc(g['away'])} {'vs' if g['neutral'] else 'at'} {esc(g['home'])}</td>
        <td class="num">{g['predicted']:+.1f}</td>
        <td class="num">{g['market']:+.1f}</td>
        <td class="num perf {'over' if g['edge'] > 0 else 'under'}">{g['edge']:+.1f}</td>
        <td class="opp">{esc(g['side'])}</td>
      </tr>""" for g in games[:25])
        card_block = f"""
  <div class="tablewrap"><table>
    <thead><tr><th>Date</th><th>Game</th><th class="num">Model</th><th class="num">Market</th>
    <th class="num">Gap</th><th>Model's side</th></tr></thead>
    <tbody>{card}</tbody>
  </table></div>
  <p class="note">{board['priced']} of the next {len(board['games'])} games carry a DraftKings
  number. Games involving a team the model has barely seen are left out entirely, because
  the largest gaps in November are the model's ignorance rather than its opinion.</p>{suspect_block}"""
    else:
        card_block = """
  <p class="empty">No games in the next few days. This fills in during the season.</p>"""

    body = f"""
  <article class="prose">
  <h1>Model versus market</h1>

  <p class="lede"><strong>The model does not beat the market, and this page is not a
  card to bet.</strong> It is published because the comparison is interesting and
  because a system that only shows you its good weeks is not telling you anything.</p>

{_bb_tracker_section(payload)}
  <h2>The market is the better predictor</h2>
  <table class="compare">
    <thead><tr><th></th><th>MRI 2.0</th><th>Market</th></tr></thead>
    <tbody>
      <tr><td>Mean margin error, {espn.get('games', 0):,} games (ESPN Bet)</td>
        <td>{espn.get('modelMae', 0):.2f} pts</td><td><strong>{espn.get('marketMae', 0):.2f} pts</strong></td></tr>
      <tr><td>Mean margin error, {dk.get('games', 0):,} games (DraftKings)</td>
        <td>{dk.get('modelMae', 0):.2f} pts</td><td><strong>{dk.get('marketMae', 0):.2f} pts</strong></td></tr>
      <tr><td>Picks the winner outright</td>
        <td>{espn.get('modelWinner', 0):.1%}</td><td><strong>{espn.get('marketWinner', 0):.1%}</strong></td></tr>
    </tbody>
  </table>
  <p>The two numbers correlate at {espn.get('correlation', 0):.2f}, so most of the time they
  agree. Where they disagree it is usually the model that is wrong, and half a point of
  margin error is the whole reason there is nothing to bet here.</p>

  <h2>Against the closing line, by season</h2>
  <div class="tablewrap"><table>
    <thead><tr><th>Season</th><th class="num">ATS</th></tr></thead>
    <tbody>{season_rows}</tbody>
  </table></div>
  <p>Break-even at &minus;110 is {break_even:.2%}. Four seasons, never close, no trend.
  On DraftKings over 2025&ndash;26 it is {dk.get('ats', 0):.1%} across
  {dk.get('games', 0):,} games, which is worse still.</p>

  <h2>By size of disagreement</h2>
  <p class="hint">If the model knew something the market did not, the buckets where it
  disagrees most should be the ones that win. Against ESPN Bet's closing number:</p>
  <div class="tablewrap"><table>
    <thead><tr><th>Gap</th><th class="num">Bets</th><th class="num">ATS</th>
    <th class="num">Units</th><th class="num">CLV</th></tr></thead>
    <tbody>{bucket_rows(betting.get('espn_close'))}</tbody>
  </table></div>
  <p>One bucket clears significance: gaps of 15 points or more went 54&ndash;25.
  There are 79 of those in 16,954 games, 42 of them in the first season tested, and
  reading them is the end of the story &mdash; they are November mismatches against
  opponents the model has barely seen. In one, the model favoured Mississippi Valley
  State by four where the market had Hawai'i by 25.5. It won the bet while being wrong
  by 22 points. The bucket is measuring the model's own failures, and it does not
  reappear on DraftKings.</p>

  <h2>The one faint signal</h2>
  <p>Betting the opening number rather than the close, mean closing line value is
  positive and grows with the size of the disagreement &mdash; the market tends to drift
  toward this model's side after the opener. That is a reason to keep measuring, not a
  reason to bet, and it is the same shape of hint football produced.</p>
  <div class="tablewrap"><table>
    <thead><tr><th>Gap</th><th class="num">Bets</th><th class="num">ATS</th>
    <th class="num">Units</th><th class="num">CLV</th></tr></thead>
    <tbody>{bucket_rows(betting.get('dk_open'), with_clv=True)}</tbody>
  </table></div>
  <p class="note">DraftKings openers, 2025&ndash;26.</p>

  <h2>Where they disagree now</h2>
  {card_block}
  </article>"""
    return page(f"Model versus market — MRI basketball {season_text(payload)}", body, payload,
                description="Where the MRI basketball model disagrees with the market, "
                            "and why that has not made money.")



def _bb_tracker_section(payload: dict) -> str:
    """The two basketball habits: what the backtest says, this season's record, and today's picks.

    The verdict comes first and says the habits have not made money, for the same reason the rest of this
    page leads with its finding. The record is kept anyway, because a forward log is the honest test.
    """
    tracker, backtest = payload.get("bbTracker"), payload.get("bbStrategies") or {}
    if not tracker and not backtest:
        return ""
    espn, dk = backtest.get("espn") or {}, backtest.get("dk") or {}
    break_even = backtest.get("breakEven", 0.5238)
    teams = {t["team"]: t for t in payload.get("teams", [])}

    def tile(title, espn_rec, dk_rec, words):
        if not espn_rec:
            return ""
        cls = "over" if (espn_rec["ats"] or 0) >= break_even else "under"
        dk_text = (f" {dk_rec['ats']:.1%} on DraftKings last season ({dk_rec['wins']}&ndash;{dk_rec['losses']})."
                   if dk_rec and dk_rec.get("ats") is not None else "")
        return f"""
    <div class="stat"><span class="statl">{title}</span><b class="{cls}">{espn_rec['ats']:.1%} ATS</b>
      <span class="statn">{espn_rec['wins']:,}&ndash;{espn_rec['losses']:,} over {len(espn.get('seasons', []))} seasons (ESPN Bet),
      {espn_rec['units']:+.1f} units.{dk_text} {words}</span></div>"""

    dog = (espn.get("underdogs") or {}).get("all")
    fade = (espn.get("fades") or {}).get("all")
    tiles = (tile("Model picks the underdog to win", dog, ((dk.get("underdogs") or {}).get("all")),
                  "Bet the underdog with the points.")
             + tile("Fade teams that keep failing to cover", fade, ((dk.get("fades") or {}).get("all")),
                    "They tend to start covering: the market has already adjusted."))
    big = next((b for b in (espn.get("underdogs") or {}).get("bySpread", []) if b["band"].endswith("+")), None)
    corner = (f"""<p class="note">One corner looks alive: underdog picks getting {big['band'].rstrip('+')} or more points went
    {big['wins']}&ndash;{big['losses']}. Almost all are November games where the model barely knows one team, the same
    failure the disagreement table below describes, and it did not hold on DraftKings. Worth watching, not betting.</p>"""
              if big and big["bets"] else "")
    verdict = f"""
  <section class="bbverdict"><p class="ptitle">What the backtest says</p>
  <div class="bbstrats">{tiles}
  </div>
  <p class="note">Break-even at &minus;110 is {break_even:.2%}. Graded on the model as it stood the morning of each game,
  and each team&rsquo;s cover record from earlier games only.</p>{corner}
  </section>""" if tiles else ""

    rec_rows, picks_html, fade_html = "", "", ""
    if tracker:
        record = tracker["record"]
        names = {"dog": "Underdog picks", "fade": "Fade list"}
        for key, name in names.items():
            r = record.get(key) or {}
            ats = f"{r['ats']:.1%}" if r.get("ats") is not None else "&ndash;"
            clv = f"{r['clv']:+.1f}" if r.get("clv") is not None else "&ndash;"
            cls = "" if r.get("ats") is None else ("over" if r["ats"] >= break_even else "under")
            rec_rows += (f'<tr><td>{name}</td><td class="num">{r.get("graded", 0)}</td>'
                         f'<td class="num">{r.get("wins", 0)}&ndash;{r.get("losses", 0)}{"&ndash;" + str(r["pushes"]) if r.get("pushes") else ""}</td>'
                         f'<td class="num {cls}">{ats}</td><td class="num">{r.get("units", 0):+.1f}</td><td class="num">{clv}</td></tr>')

        def line(g, side):
            taken = g["market"] if side == "home" else -g["market"]
            return f'{esc(g[side])} {"+" if taken < 0 else "&minus;" if taken > 0 else ""}{abs(taken):.1f}' if taken else f"{esc(g[side])} PK"

        dogs = tracker["todayPicks"].get("dog", [])
        fades_today = tracker["todayPicks"].get("fade", [])
        game = lambda g: f'{esc(g["away"])} {"vs" if g["neutral"] else "at"} {esc(g["home"])}'          # noqa: E731
        dog_rows = "".join(f'<tr><td class="opp">{game(g)}</td><td class="num">{_favorite(g["market"], g["home"], g["away"])}</td>'
                           f'<td class="num">{_favorite(g["predicted"], g["home"], g["away"])}</td><td>{line(g, g["side"])}</td></tr>'
                           for g in dogs)
        fade_rows = "".join(f'<tr><td class="opp">{game(g)}</td><td>{esc(g["faded"])}</td><td>{line(g, g["side"])}</td></tr>'
                            for g in fades_today)
        picks_html = f"""
  <h3>Today&rsquo;s underdog picks</h3>
  {f'<div class="tablewrap"><table><thead><tr><th>Game</th><th class="num">Market</th><th class="num">Model</th><th>Pick</th></tr></thead><tbody>{dog_rows}</tbody></table></div>' if dog_rows else '<p class="empty">None today.</p>'}
  <h3>Today&rsquo;s fades</h3>
  {f'<div class="tablewrap"><table><thead><tr><th>Game</th><th>Fading</th><th>Pick</th></tr></thead><tbody>{fade_rows}</tbody></table></div>' if fade_rows else '<p class="empty">None today.</p>'}"""
        rules = tracker.get("rules") or {}
        listed = tracker.get("fades") or {}
        rows = "".join(
            f'<tr><td class="opp"><span class="nmcell">{identity_mark(teams[t], 16) if t in teams else ""}{esc(t)}</span></td>'
            f'<td class="num">{r["covers"]}&ndash;{r["misses"]}</td><td class="num">{r["coverRate"]:.0%}</td>'
            f'<td class="num">{r["againstSpread"]:+.1f}</td></tr>' for t, r in listed.items())
        fade_html = f"""
  <h3>The fade list</h3>
  <p class="hint">Teams covering {rules.get('fadeMaxCover', 0.35):.0%} or less of their games after
  {rules.get('fadeMinGames', 10)} or more against the spread. The pick is their opponent.</p>
  {f'<div class="tablewrap"><table><thead><tr><th>Team</th><th class="num">ATS</th><th class="num">Cover</th><th class="num" title="Average margin against the spread">vs spread</th></tr></thead><tbody>{rows}</tbody></table></div>' if rows else '<p class="empty">Nobody yet: it takes ten games against the spread to qualify.</p>'}"""

    record_html = f"""
  <h3>This season&rsquo;s record</h3>
  <div class="tablewrap"><table><thead><tr><th>Habit</th><th class="num">Graded</th><th class="num">Record</th>
    <th class="num">ATS</th><th class="num">Units</th><th class="num" title="Average closing line value, in points">CLV</th></tr></thead>
    <tbody>{rec_rows}</tbody></table></div>
  <p class="note">Logged the morning of each game at the DraftKings line then available, graded against the result
  and the closing line, and never edited.</p>""" if rec_rows else ""

    return f"""
  <h2>Two habits, tracked</h2>
  <p>Two ways these games have been bet for years: taking the underdog when the model has them winning outright,
  and betting against teams the market keeps getting wrong. Both are tracked here from the first game of the season.
  Tracked, not recommended.</p>
  <p class="bbhuman"><strong>A person decides, not the list.</strong> Every pick below comes from a fixed rule applied
  to the model and the market, and nothing more. It is a starting point for human judgement, never a bet on its own:
  before any money goes down, someone reads the game &mdash; injuries, lineups, travel, motivation, whatever the numbers
  cannot see &mdash; and makes the call. The record logs every pick the rule makes, whether or not anyone bet it, so it
  measures the rule by itself rather than those decisions.</p>
  {verdict}{record_html}{picks_html}{fade_html}
"""


def _bb_prior_section(payload: dict) -> str:
    model = payload.get("priorModel")
    if not model:
        return ""
    backtest = payload.get("priorBacktest")
    state = payload.get("priorState") or {}
    rmse = model.get("outOfSampleRmse") or {}
    table = ""
    if backtest:
        rows = "".join(
            f"""<tr><td>{esc(label)}</td><td class="num">{e['old']['games']:,}</td><td class="num">{e['old']['mae']:.2f}</td>
            <td class="num">{e['before rosters']['mae']:.2f}</td><td class="num">{e['with a roster']['mae']:.2f}</td>
            <td class="num">{e['with a roster']['gain']:+.2f} &plusmn;{e['with a roster']['gainError']:.2f}</td></tr>"""
            for label, e in backtest["bins"].items())
        table = f"""
  <p>Every game of {backtest['seasons'][0]}&ndash;{backtest['seasons'][1]} (2021, the COVID season, chained but not scored), predicted from only the earlier
  games of its own season, in slices of the season (the average miss, in points, of each prior; the last column is what a roster gains over the old rule). Each prior is chained properly, starting every season from the previous season's final ratings under the same
  method, and the new priors' coefficients are fitted leaving the predicted season out.</p>
  <div class="tablewrap"><table>
    <thead><tr><th>Season so far</th><th class="num">Games</th><th class="num" title="Average miss, in points, of the old prior">Old</th>
    <th class="num" title="Average miss with the version that needs no roster">Before rosters</th>
    <th class="num" title="Average miss with returning and incoming production">With roster</th>
    <th class="num" title="Points gained with a roster, and the margin of error">Gain</th></tr></thead>
    <tbody>{rows}</tbody></table></div>
  <p>The gain is real and modest, and it fades. Basketball plays about 6,000 games among 365 teams, so by the time a fifth of the season is gone the games have
  taught the model most of what the prior was guessing. Football, with a fraction of the games, keeps the benefit longer.</p>"""
    now = ""
    if state:
        season_label = f"{state['season'] - 1}&ndash;{str(state['season'])[2:]}"
        if state.get("mode") == "roster":
            now = (f"Rosters for {season_label} are posted for {state['teamsWithRosters']} of {state['teams']} teams, "
                   "so this season's preseason ratings use the roster.")
        else:
            now = (f"Rosters for {season_label} have not been posted yet, so the preseason ratings use the version "
                   "that does not need them. The site switches to the roster version by itself as the schools post their rosters, one team at a time.")
    ranked = (' The <a href="preseason.html">preseason rankings</a> show where each team starts.'
              if payload.get("preseason") else "")
    return f"""
  <h2 id="priors">Preseason priors</h2>
  <p>A season starts from a prior, and basketball's was last season's rating pulled 35% of the way to average for everyone. Rosters turn over faster in college
  basketball than anywhere else, so that treats a team that lost its whole rotation like one that kept it. The prior is now a regression on last season's rating
  and what is known about the roster: <strong>returning production</strong> (the share of last season's win shares still on the roster), <strong>incoming
  production</strong> (what the newcomers did last season somewhere else, which is the transfer portal) and the <strong>freshman class</strong>.</p>
  <p>Rosters for a coming season are posted late. Before they are, the prior uses only what last season and the draft already imply: how many of last year's
  minutes belong to players in their fourth year or later or headed to the NBA draft, and the freshman class. {now}{ranked}</p>
  <p>Scored on how good teams turned out to be, leaving each season out in turn, a season's final rating is missed by {rmse.get('old', {}).get('all', 0):.1f} points
  under the old rule, {rmse.get('before rosters', {}).get('all', 0):.1f} with the before-rosters version and {rmse.get('with a roster', {}).get('all', 0):.1f} with a roster. Part of the gap
  to the old rule is only its weight on last season being tuned for something else; the fair comparison is a last-season-only refit at
  {rmse.get('last season only', {}).get('all', 0):.1f}. The game-by-game test below is the one to trust.</p>{table}
  <p><strong>Two adjustments, found by testing and not by argument.</strong> The new prior keeps the division's level where the old one had it, because a
  level that is a point off lands on every game against a non-Division I opponent, which is most of November. And its spread is pulled in to
  {model['tighten']:.0%}: at full spread it is worse than the old prior, at that setting it is better in every part of the season, and at 50% it starts to give the gain back.</p>"""

def bb_method_page(payload: dict) -> str:
    """The basketball method page.

    Shorter than football's on purpose. Football has seventeen validated
    seasons, a frozen formula to compare against and a betting backtest behind
    it. Basketball has four validated workbooks and six chained seasons, and
    saying more than that would be borrowing football's credibility.
    """
    body = f"""
  <article class="prose">
  <h1>Method</h1>

  <p>MRI is a computer rating system. Ben ran it as an Excel workbook for college
  football and college basketball; the basketball workbooks stop at 2019&ndash;20.
  This is the same idea rebuilt, and carried forward through the seasons in
  between.</p>

  <h2>The rating</h2>
  <p>Every game becomes one equation &mdash;</p>
  <pre>margin  =  rating(home)  −  rating(away)  +  home court</pre>
  <p>&mdash; and the whole season is solved at once. A team's rating depends on its
  opponents' ratings, which depend on theirs, all the way down, so strength of
  schedule is not a separate statistic bolted on afterwards. It is what the
  solution is made of.</p>
  <ul>
    <li><strong>Margin is compressed.</strong> A 30-point win is worth more than a
    20-point win and not very much more, through a curve that is near-identity
    inside a normal result and flattens past it. Nothing is gained by running up
    a score.</li>
    <li><strong>Ratings are pulled toward a preseason estimate</strong> built from last
    season's rating and who is on the roster, so November means something. The pull
    fades on its own as games accumulate, and it is gone well before conference play.</li>
    <li><strong>Home court is estimated</strong> from the games rather than assumed,
    and neutral sites are excluded. It sits at {payload['homeField']:.1f} points here, and has
    run between 2.7 and 3.3 across the six rebuilt seasons.</li>
    <li><strong>Non-Division-I opponents are rated individually</strong> rather than
    pooled, so a November exhibition against a good one is not the same result as
    a November exhibition against a bad one.</li>
  </ul>

  <h2>Two numbers</h2>
  <p><strong>Power</strong> answers how good a team is, in points against an average
  Division I team, so the gap between two teams is a predicted spread.
  <strong>R&eacute;sum&eacute;</strong> answers what a team has earned, measured as wins above
  what an average team would have managed against the same schedule at the same
  venues. They are different questions and they are published separately.</p>

{_bb_prior_section(payload)}
  <h2>What is and is not established</h2>
  <p>The original formula was ported and checked against the surviving workbooks:
  it reproduces every published rating in 2012&ndash;13, 2017&ndash;18, 2018&ndash;19
  and 2019&ndash;20 to floating-point tolerance. That is the part that is proven.</p>
  <p>Ratings since then are a chain: 2019&ndash;20 primes 2020&ndash;21, which primes
  the next, through to now. Walking forward within each season &mdash; fit on the
  games played, score the games that come next &mdash; the model calls about 70% of
  games correctly with a mean margin error near 9.3 points.</p>
  <p>Its settings were searched over 80 combinations and the search found nothing
  that beat the starting guesses on seasons it had not seen. That is reported here
  because it is true: at this many games per team the knobs stop mattering, and a
  tuning exercise that claims a win it did not get is worth less than one that
  admits it.</p>

  <h2>What it cannot do</h2>
  <p>A margin error near 9.3 points is about where college basketball closing spreads
  sit. As with football, that is the honest signal that this should not be expected
  to beat a closing line. There is no betting page for basketball and there will not
  be one unless a backtest earns it.</p>
  </article>"""
    return page(f"Method — MRI basketball {season_text(payload)}", body, payload,
                description="How the MRI basketball rating works, and what it has been shown to do.")


# --------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------

def content_digest(payload: dict) -> str:
    """Fingerprint everything about the payload except when it was built."""
    material = {k: v for k, v in payload.items() if k not in {"generated", "digest"}}
    return hashlib.sha256(
        json.dumps(material, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]


def _settle_timestamp(payload: dict, out_dir: Path, name: str = "site.json") -> None:
    """Keep the previous timestamp when nothing but the clock has moved.

    The footer stamp is rendered into all 157 pages, so a build that changed
    nothing else still produced a 157-file diff and a commit every time the
    scheduled job ran. Carrying the old timestamp forward when the fingerprint
    matches makes the build idempotent - and makes the stamp mean "when these
    ratings last changed", which is the more useful claim anyway.
    """
    payload["digest"] = content_digest(payload)
    existing = out_dir / name
    if not existing.exists():
        return
    try:
        previous = json.loads(existing.read_text())
    except (OSError, json.JSONDecodeError):
        return
    if previous.get("digest") == payload["digest"] and previous.get("generated"):
        payload["generated"] = previous["generated"]


BRAND_WEB = Path(__file__).resolve().parents[3] / "site" / "assets" / "web"


def _copy_brand(site_root: Path) -> list[Path]:
    """Put the logo, icons and share card where the pages reference them.

    Copied, not generated: ``scripts/build_brand_assets.py`` derives these from
    the delivered art and commits the result, so the site build moves bytes and
    stays byte-identical run to run rather than depending on whichever Pillow
    happens to be installed to encode a PNG the same way twice.

    The favicon goes to the root as well as to assets/, because browsers and
    feed readers ask for /favicon.ico by habit whatever the page declares.
    """
    if not BRAND_WEB.is_dir():
        return []
    assets = site_root / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    out = []
    for source in sorted(BRAND_WEB.iterdir()):
        if source.suffix.lower() not in (".png", ".ico"):
            continue
        for target in ([assets / source.name, site_root / source.name]
                       if source.name == "favicon.ico" else [assets / source.name]):
            data = source.read_bytes()
            # Only write when it differs, so an unchanged logo does not restamp
            # the file and show up as a change in the daily commit.
            if not target.exists() or target.read_bytes() != data:
                target.write_bytes(data)
            out.append(target)
    return out


def build(payload: dict, site_root: Path, *, publish_details: bool = True) -> list[Path]:
    """Render one sport's pages.

    ``site_root`` is docs/ itself, not the sport's folder - the stylesheet, the
    CNAME and the Jekyll opt-out belong to the site rather than to either sport,
    and writing two copies of the stylesheet is how they drift apart. The sport's
    own pages go under ``site_root / chrome.home``.

    ``publish_details`` controls whether the per-team schedule detail is written
    into the published JSON. It is already rendered into every team page, and for
    basketball it is 4MB that would be recommitted on every weekly run, so the
    basketball build leaves it out.
    """
    chrome = chrome_for(payload)
    out_dir = site_root / chrome.home if chrome.home else site_root
    json_name = f"{chrome.sport}.json" if chrome.home else "site.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    _settle_timestamp(payload, out_dir, json_name)
    (out_dir / "team").mkdir(exist_ok=True)
    (out_dir / "conference").mkdir(exist_ok=True)

    written = []

    def write(path: Path, content: str):
        path.write_text(content)
        written.append(path)

    # Site-wide, written once at the root whichever sport is building. Without
    # .nojekyll, GitHub Pages runs the output through Jekyll, which skips files
    # and directories whose names begin with an underscore.
    site_root.mkdir(parents=True, exist_ok=True)
    write(site_root / ".nojekyll", "")
    if CUSTOM_DOMAIN:
        write(site_root / "CNAME", CUSTOM_DOMAIN + "\n")
    from . import bracketpages

    write(site_root / "styles.css", STYLES + bracketpages.STYLES)
    written.extend(_copy_brand(site_root))

    write(out_dir / "index.html", rankings_page(payload))
    write(out_dir / "conferences.html", conferences_index(payload))
    write(out_dir / "archive.html", archive_page(payload))
    write(out_dir / "method.html", method_page(payload))
    if payload.get("betting") and payload.get("board"):
        renderer = bb_betting_page if chrome.sport == "basketball" else betting_page
        write(out_dir / "betting.html", renderer(payload, payload["betting"], payload["board"]))

    # Only when the build produced them. The slate is both sports'; the rest are football's.
    archives = slate_archives(out_dir)
    slate_with_archives = lambda p: slate_page(p, archives=archives)                    # noqa: E731
    chaos_with_archives = lambda p: chaos_page(p, archives=archives)                    # noqa: E731
    bowls_with_archives = lambda p: slate_page(p, archives=archives, bowls=True)        # noqa: E731
    for key, name, renderer in (("sim", "simulation", simulation_page), ("slate", "slate", slate_with_archives),
                                ("gameday", "gameday", gameday_page), ("heisman", "heisman", heisman_page),
                                ("chaos", "chaos", chaos_with_archives), ("bowls", "bowls", bowls_with_archives)):
        if payload.get(key):
            write(out_dir / f"{name}.html", renderer(payload))
            write(out_dir / f"{name}.json", json.dumps(payload[key], indent=2))
    # Past weeks' slates are re-rendered from their saved data on every build, so a change to the page
    # reaches them too. The data itself is written once, by slatearchive.snapshot, and never again.
    for entry in archives:
        write(entry["path"].with_suffix(".html"),
              slate_page(payload, archive=entry["data"], archives=archives, archive_id=entry["id"]))
    if payload.get("homefield") and chrome.sport == "football":
        write(out_dir / "homefield.html", homefield_page(payload))
    if payload.get("record"):
        write(out_dir / "record.json", json.dumps(payload["record"], indent=2))
    if payload.get("preseason") and chrome.sport == "basketball":
        from . import bb_preseason

        write(out_dir / "preseason.html", bb_preseason.preseason_page(payload))
        write(out_dir / "preseason.json", json.dumps(payload["preseason"], indent=1))
    if payload.get("bracketology"):
        write(out_dir / "bracketology.html", bracketpages.list_page(payload))
        write(out_dir / "bracket.html", bracketpages.bracket_page(payload))
        write(out_dir / "bracketology.json", json.dumps(payload["bracketology"], indent=1))

    if payload.get("seasons"):
        (out_dir / "season").mkdir(exist_ok=True)
        write(out_dir / "seasons.html", seasons_index(payload))
        for entry in payload["seasons"]:
            write(out_dir / "season" / f"{season_slug(entry)}.html", season_page(entry, payload))

    # The season tables are rendered into their own pages; carrying them in the
    # published JSON as well would roughly double it for no reader.
    drop = {"seasons", "history", "gamelogs", "sim", "slate", "bowls", "record", "simBacktest", "cfpCheck",
            "priorModel", "priorBacktest", "priorState", "gameday", "gamedayBacktest",
            "heisman", "heismanBacktest", "bracketology", "bracketologyBacktest", "bbTracker", "bbStrategies",
            "hiddenHeisman", "rooting", "homefield", "preseason"} \
        | (set() if publish_details else {"details"})
    published = {k: v for k, v in payload.items() if k not in drop}
    write(out_dir / json_name, json.dumps(published, indent=2))

    logs = payload.get("gamelogs") or {}
    history = payload.get("history") or {}
    for team in payload["teams"]:
        write(out_dir / "team" / f"{slug(team['team'])}.html", team_page(team, payload))
        seasons_with_log = [
            row for row in history.get(team["team"], [])
            if (logs.get(row["season"]) or {}).get(team["team"])
        ]
        if seasons_with_log:
            folder = out_dir / "team" / slug(team["team"])
            folder.mkdir(exist_ok=True)
            for row in seasons_with_log:
                write(folder / f"{row['season']}.html",
                      team_season_page(team, row, logs[row["season"]][team["team"]], payload))
    for name in sorted(historical_team_names(payload)):
        write(out_dir / "team" / f"{slug(name)}.html", historical_team_page(name, payload))
    for conference in payload["conferences"]:
        name = conference["conference"]
        write(out_dir / "conference" / f"{slug(name)}.html", conference_page(name, payload))

    return written


STYLES = """
:root {
  --surface:#1a1a19; --plane:#0d0d0d; --primary:#ffffff; --secondary:#c3c2b7;
  --muted:#898781; --grid:#2c2c2a; --axis:#383835;
  --up:#0ca30c; --down:#d03b3b; --series:#AB011B; --alert:#f0a202;
  color-scheme: dark;
}
@media (prefers-color-scheme: light) {
  :root:not([data-theme="dark"]) {
    --surface:#fcfcfb; --plane:#f9f9f7; --primary:#0b0b0b; --secondary:#52514e;
    --muted:#898781; --grid:#e1e0d9; --axis:#c3c2b7;
    --up:#006300; --down:#d03b3b; --series:#AB011B; --alert:#b86e00;
    color-scheme: light;
  }
}
* { box-sizing: border-box; }
/* The browser hides [hidden] with display:none from its own stylesheet, which
   any author rule setting display beats. .row is display:flex, so every row the
   conference filter hid stayed on screen and the filter did nothing at all.
   This is the rule that makes the attribute mean what it says. */
[hidden] { display: none !important; }
html { -webkit-text-size-adjust: 100%; }
body { margin:0; background:var(--plane); color:var(--primary);
  font-family:system-ui,-apple-system,"Segoe UI",sans-serif; line-height:1.5; }
a { color:inherit; }
.wrap { max-width:1080px; margin:0 auto; padding-left:18px; padding-right:18px; }

header.site { border-bottom:1px solid var(--grid); background:var(--surface); }
.bar { display:flex; align-items:center; gap:14px; flex-wrap:wrap; padding-block:14px; }
/* The mark is the lockup image now. Height is fixed and width follows, so the
   art keeps its proportions whatever the file turns out to be; the width and
   height attributes on the img are only there to reserve the box before it
   loads and stop the header jumping. The wordmark is white, so the light theme
   gets a recoloured file through <picture> rather than the same file on a
   background it disappears into. */
.mark { display:inline-flex; align-items:center; text-decoration:none; }
.mark img { height:38px; width:auto; display:block; }
/* The sport switch sits beside the wordmark rather than inside the nav, because
   it changes which site you are on and the nav changes which page. Segmented so
   it reads as a choice between two, with the current one filled rather than
   merely coloured - colour alone would not survive a greyscale print or a
   colourblind reader. */
.sports { display:flex; border:1px solid var(--grid); border-radius:999px; overflow:hidden; }
.sports a { font-size:12px; font-weight:600; padding:4px 10px; text-decoration:none;
  color:var(--muted); white-space:nowrap; }
.sports a:hover { color:var(--primary); }
.sports a.on { background:var(--primary); color:var(--surface); }
header nav { display:flex; gap:12px; flex:1; flex-wrap:wrap; }
header nav a { font-size:13px; color:var(--secondary); text-decoration:none; }
header nav a:hover { color:var(--primary); }
.stamp { font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:0.05em; white-space:nowrap; }

main { padding-block:26px 40px; }
.grid { display:grid; grid-template-columns:1.55fr 1fr; gap:18px; align-items:start; }
/* Grid children default to min-width:auto, so one wide row drags the whole
   track past the viewport. This is the fix for that. */
.grid > * { min-width: 0; }
.panel { background:var(--surface); border:1px solid var(--grid); border-radius:12px;
  padding:16px; margin-bottom:18px; }
aside .panel:last-child { margin-bottom:0; }
.panelhead { display:flex; align-items:center; gap:12px; flex-wrap:wrap; justify-content:space-between; }
.ptitle { font-size:11px; text-transform:uppercase; letter-spacing:0.1em;
  color:var(--muted); margin:0 0 10px; font-weight:600; }
.panelhead .ptitle { margin-bottom:0; }
.controls { display:flex; gap:10px; flex-wrap:wrap; align-items:center; }
.controls select { background:var(--plane); color:var(--primary); border:1px solid var(--axis);
  border-radius:7px; padding:5px 8px; font-size:12px; font-family:inherit; max-width:100%; }
.sr { display:flex; align-items:center; gap:6px; font-size:10px; text-transform:uppercase;
  letter-spacing:0.09em; color:var(--muted); font-weight:600; }
.hint { font-size:12.5px; color:var(--secondary); margin:10px 0 14px; }
.note { font-size:12px; color:var(--secondary); margin:10px 0 0; }
.empty { font-size:13px; color:var(--muted); padding:10px 0; }

ul { list-style:none; margin:0; padding:0; }
.row { display:flex; align-items:center; gap:11px; padding:8px 10px; border-radius:8px;
  border-left:3px solid var(--team); }
.row:hover { background:color-mix(in oklab, var(--team) 10%, transparent); }
.rk { font-size:13px; font-weight:700; width:26px; color:var(--secondary);
  font-variant-numeric:tabular-nums; flex:none; }
.mid { flex:1; min-width:0; }
.top { display:flex; align-items:center; gap:7px; }
.logo { flex:none; object-fit:contain; }
.chip { width:20px; height:20px; border-radius:3px; flex:none; display:inline-block; }
.nm { font-weight:600; font-size:14px; text-decoration:none; white-space:nowrap;
  overflow:hidden; text-overflow:ellipsis; }
.nm:hover { text-decoration:underline; }
.sub { display:block; font-size:11px; color:var(--muted); margin-top:2px; }
.sub-item { margin-left:6px; }
.mv { font-size:10px; font-variant-numeric:tabular-nums; flex:none; }
.mv.up { color:var(--up); } .mv.down { color:var(--down); } .mv.flat { color:var(--muted); }
.sp { flex:none; }
.vals { text-align:right; flex:none; min-width:66px; display:flex; flex-direction:column; }
.pw { font-size:15px; font-weight:700; font-variant-numeric:tabular-nums; }
.rs { font-size:11px; color:var(--muted); font-variant-numeric:tabular-nums; }

.hero { display:flex; align-items:center; gap:14px; }
.heronum { font-size:48px; font-weight:800; line-height:1; letter-spacing:-0.03em; }
.heronm { font-size:15px; font-weight:600; }
.herologo { margin-left:auto; flex:none; display:flex; }
.heronm a { text-decoration:none; }
.herosub { font-size:12px; color:var(--secondary); }

.list li { display:flex; justify-content:space-between; gap:10px; padding:7px 0;
  border-bottom:1px solid var(--grid); font-size:13px; }
.list li:last-child { border-bottom:none; }
.gnm { font-weight:600; text-decoration:none; }
.gnm:hover { text-decoration:underline; }
.gv { color:var(--secondary); font-variant-numeric:tabular-nums; white-space:nowrap; }
.gv em { font-style:normal; color:var(--muted); }

.conf li { display:flex; align-items:center; gap:9px; padding:5px 0; font-size:12px; }
.confnm { width:98px; color:var(--secondary); flex:none; text-decoration:none; }
.confnm:hover { color:var(--primary); }
.track { flex:1; height:8px; background:var(--grid); border-radius:4px; overflow:hidden; }
.confbar { display:block; height:8px; background:var(--series); border-radius:0 4px 4px 0; }
.confbar.neg { background:var(--muted); }
.confv { color:var(--muted); font-variant-numeric:tabular-nums; flex:none; width:40px; text-align:right; }

h1 { font-size:28px; letter-spacing:-0.02em; margin:0 0 6px; }
h2 { font-size:17px; margin:26px 0 8px; }
.teamhead { display:flex; align-items:center; gap:14px; padding-bottom:14px;
  border-bottom:3px solid var(--team); margin-bottom:18px; }
.teamsub { color:var(--secondary); font-size:13px; margin:0 0 16px; }
.stats { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin-bottom:16px; }
.statv a { color:inherit; text-decoration:none; }
.stat { background:var(--surface); border:1px solid var(--grid); border-radius:10px; padding:12px; }
.statl { display:block; font-size:10px; text-transform:uppercase; letter-spacing:0.09em; color:var(--muted); }
.statv { display:block; font-size:26px; font-weight:700; line-height:1.25; }
.statn { display:block; font-size:11px; color:var(--muted); }
.sparkbig { line-height:1; padding:4px 0; }
.highlights { display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:10px; margin-bottom:8px; }
.hl { background:var(--surface); border:1px solid var(--grid); border-radius:9px; padding:9px 11px; }
.hll { display:block; font-size:10px; text-transform:uppercase; letter-spacing:0.09em; color:var(--muted); }
.hlv { font-size:13px; font-weight:600; }

.tablewrap { overflow-x:auto; border:1px solid var(--grid); border-radius:10px; background:var(--surface); }
table { width:100%; border-collapse:collapse; font-size:13.5px; }
thead th { text-align:left; font-size:10px; letter-spacing:0.09em; text-transform:uppercase;
  color:var(--muted); font-weight:600; padding:10px 10px 8px; border-bottom:1px solid var(--axis); white-space:nowrap; }
tbody td { padding:8px 10px; border-bottom:1px solid var(--grid); }
tbody tr:last-child td { border-bottom:none; }
.num { text-align:right; font-variant-numeric:tabular-nums; }
.hftable td.opp { min-width:200px; }
.hftable td.opp .muted { font-size:12px; }
th.num { text-align:right; }
.wk, .rec { color:var(--secondary); font-variant-numeric:tabular-nums; }
.site { color:var(--muted); font-size:12px; }
.opp a { text-decoration:none; } .opp a:hover { text-decoration:underline; }
.fcs { font-size:10px; color:var(--muted); border:1px solid var(--axis); border-radius:3px; padding:0 4px; }
.res .w { color:var(--up); font-weight:700; } .res .l { color:var(--down); font-weight:700; }
.perf.over { color:var(--up); } .perf.under { color:var(--down); }
.adds { font-weight:600; }
tfoot td { padding:8px 10px; border-top:1px solid var(--axis); color:var(--secondary); }
tfoot tr:last-child td { color:var(--primary); font-weight:700; }
.buildtable td:first-child { font-weight:600; }
.build .hint { max-width:78ch; }
.adds[title], .buildtable td[title] { cursor:help; }
.buildtable td.num { white-space:nowrap; }
.results td.res { white-space:nowrap; }
.muted { color:var(--muted); }
.conftable .tm { display:flex; align-items:center; gap:8px; }
.conftable .rule { width:3px; height:18px; border-radius:1px; background:var(--team); flex:none; }
.conftable .tm a { text-decoration:none; } .conftable .tm a:hover { text-decoration:underline; }
.archive td { font-size:12px; white-space:nowrap; }
.archive a { text-decoration:none; }

.confgrid { display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:12px; margin-top:16px; }
.confcard { background:var(--surface); border:1px solid var(--grid); border-radius:11px;
  padding:14px; text-decoration:none; display:block; }
.confcard:hover { border-color:var(--series); }
.ccname { display:block; font-weight:600; font-size:14px; }
.ccmean { display:block; font-size:24px; font-weight:700; font-variant-numeric:tabular-nums; }
.ccmeta { display:block; font-size:11px; color:var(--muted); }

.prose { max-width:70ch; }
.prose p, .prose li { color:var(--secondary); font-size:14.5px; }
.prose strong { color:var(--primary); }
.prose pre { background:var(--surface); border:1px solid var(--grid); border-radius:9px;
  padding:12px 14px; overflow-x:auto; font-size:12.5px; color:var(--primary); }
.compare.wide thead, .compare.wide tbody { min-width:430px; }
.compare { background:var(--surface); border:1px solid var(--grid); border-radius:10px;
  margin:14px 0; display:block; overflow-x:auto; max-width:100%; }
.compare thead, .compare tbody { display:table; width:100%; table-layout:fixed; }
.compare td { color:var(--secondary); } .compare td strong { color:var(--primary); }
/* Numbers sit right; their headings were still sitting left, so neither column
   lined up with the thing it labelled. */
.compare th:not(:first-child), .compare td:not(:first-child) { text-align:right; }
/* Season labels are two-part for basketball ("2025-26") and were breaking over
   two lines in a narrow first column. */
td.rk { white-space:nowrap; }
.of { color:var(--muted); font-weight:400; font-size:11px; }
/* Champion marks. Gold reads as "won something" without needing a legend, and
   every use of it is beside a number or a year, never carrying meaning alone. */
.trophy { color:#c8961e; vertical-align:-2px; margin-right:4px; }
.titles { display:flex; gap:12px; align-items:center; background:var(--surface);
  border:1px solid var(--grid); border-left:3px solid #c8961e; border-radius:10px;
  padding:12px 16px; margin-bottom:18px; }
.titles > div { display:flex; flex-direction:column; gap:2px; min-width:0; }
.titlesl { font-size:12px; font-weight:700; text-transform:uppercase;
  letter-spacing:0.08em; color:#c8961e; }
.titlesy { font-size:13px; color:var(--secondary); }
.titlesy a { color:var(--secondary); }
.wonchip { color:#c8961e; font-weight:600; }
tr.wonit td { background:color-mix(in srgb, #c8961e 7%, transparent); }
.rankchart { margin-top:14px; }
.rankchart svg { width:100%; height:auto; display:block; }
.rankchart .ct { font-size:10px; fill:var(--muted); }
.rankchart .ct.series { fill:var(--series); }
.rankchart .pt { fill:var(--series); }
.rankchart .pt2 { fill:var(--muted); }
.rankchart .champ { fill:#c8961e; stroke:var(--surface); stroke-width:1.5; }
.sysname { font-size:11px; white-space:nowrap; }
.compare tr.total td { color:var(--primary); font-weight:700; border-top:1px solid var(--axis); }
.verdict { border-left:3px solid var(--down); background:var(--surface); border-radius:0 10px 10px 0;
  padding:14px 16px; margin:18px 0; }
.vlead { font-size:18px; font-weight:700; color:var(--primary); margin:0 0 8px; }
/* Specific enough to beat `.compare td`. Colour is supplementary here - every
   value carries its own sign and the break-even figure is stated in the text -
   so this is emphasis, not the encoding. */
.over, td.over, .compare td.over { color:var(--up); }
.under, td.under, .compare td.under { color:var(--down); }

footer.site { border-top:1px solid var(--grid); background:var(--surface);
  padding-block:20px; font-size:12px; color:var(--secondary); }
footer.site p { margin:0 0 6px; }
footer.site .muted { color:var(--muted); }

@media (max-width:860px) { .grid { grid-template-columns:1fr; } }
@media (max-width:620px) {
  .bar { gap:10px 14px; }
  /* Full width so the mark takes its own line above the nav, as the wordmark
     did - but the image inside must not stretch with it, so it stays auto and
     shrinks a little for the narrower bar. */
  .mark { width:100%; }
  .mark img { height:32px; }
  header nav { flex:1 1 auto; gap:14px; }
  .stamp { flex:none; }
  .panelhead { align-items:flex-start; flex-direction:column; gap:10px; }
}
@media (max-width:520px) {
  /* Seven columns have to fit a phone without scrolling: the new one is the last. */
  .results th, .results td { padding-left:5px; padding-right:5px; }
  .results thead th { letter-spacing:0.03em; font-size:9.5px; }
  .buildtable th, .buildtable td { padding-left:7px; padding-right:7px; }
  .stats { grid-template-columns:1fr; }
  .sp { display:none; }
  h1 { font-size:23px; }
  .vals { min-width:60px; }
  .confnm { width:80px; }
}
/* season simulation, slate, record */
.prose.wide { max-width:none; }
.prose h3 { font-size:15px; margin:22px 0 4px; }
.lead { font-size:15.5px; color:var(--secondary); max-width:78ch; }
.grid.two { grid-template-columns:1fr 1fr; }
.prob { white-space:nowrap; }
.pbar { display:inline-block; height:7px; border-radius:2px; background:var(--series); margin-right:7px;
  vertical-align:middle; min-width:1px; }
.pbar.alt { background:var(--secondary); }
.nmcell { display:inline-flex; align-items:center; gap:6px; }
.nmcell a { text-decoration:none; } .nmcell a:hover { text-decoration:underline; }
.sub { font-size:11px; margin-left:6px; }
.rkchip { font-size:11px; color:var(--muted); font-variant-numeric:tabular-nums; }
.chk { display:inline-flex; align-items:center; gap:6px; font-size:12px; color:var(--secondary); }
.simtable td.rk, .slate td.wk, .slate td.perf { white-space:nowrap; }
table.slate tr.flagged td { background:color-mix(in srgb, var(--series) 9%, transparent); }
.confcard a { text-decoration:none; } .confcard a:hover { text-decoration:underline; }
.confcard .ccmeta { font-size:12.5px; color:var(--secondary); line-height:1.7; margin-top:6px; }
table.slate tr.rest td { border-top:none; font-size:12.5px; }
.small { font-size:12px; line-height:1.5; }
.panel.gd { margin-top:14px; }
/* slate: key-game cards, then a ledger per day grouped by kickoff window */
.slkey { margin:18px 0 26px; }
.slcards { display:grid; grid-template-columns:repeat(auto-fill,minmax(230px,1fr)); gap:10px; }
.slcard { background:var(--surface); border:1px solid var(--grid); border-top:3px solid var(--tc); border-radius:12px;
  padding:12px 14px; display:grid; gap:9px; align-content:start; min-width:0; }
.slcard p { margin:0; }
.slmeta { font-size:12px; color:var(--muted); }
.slvs { display:grid; gap:4px; font-weight:600; font-size:14.5px; min-width:0; }
.sllines { font-size:12.5px; color:var(--secondary); display:grid; grid-template-columns:1fr auto; gap:1px 8px;
  font-variant-numeric:tabular-nums; white-space:nowrap; }
.sllines b { color:var(--primary); }
.slwin { display:flex; height:6px; border-radius:3px; overflow:hidden; background:var(--grid); }
.slwin i { display:block; height:100%; }
.slstake { display:grid; gap:3px; min-width:0; }
.slstake .who { font-size:12px; color:var(--secondary); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.slstake .rng { position:relative; height:6px; background:var(--grid); border-radius:3px; }
.slstake .span { position:absolute; top:0; bottom:0; border-radius:3px; background:color-mix(in oklab, var(--series) 60%, var(--grid)); }
.slstake .now { position:absolute; top:-3px; width:2px; height:12px; background:var(--primary); border-radius:1px; }
.slstake .nums { display:flex; justify-content:space-between; gap:6px; font-size:11px; color:var(--muted); font-variant-numeric:tabular-nums; }
.slstake .nums b { color:var(--primary); font-weight:600; }
.slfilter { display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin:6px 0 4px; }
.slseg { display:flex; flex-wrap:wrap; gap:8px; }
.slseg button { background:var(--surface); border:1px solid var(--axis); border-radius:999px; color:var(--secondary); font:inherit; font-size:13px; padding:6px 13px; cursor:pointer; }
.slseg button.on { background:var(--primary); border-color:var(--primary); color:var(--surface); }
.slledger { background:var(--surface); border:1px solid var(--grid); border-radius:12px; overflow:hidden; }
.slhead, .slrow { display:grid; grid-template-columns:66px minmax(0,1.8fr) 44px 92px 104px 92px minmax(0,1.3fr);
  gap:12px; align-items:center; padding:9px 14px; }
.slhead { font-size:10px; letter-spacing:0.09em; text-transform:uppercase; color:var(--muted); font-weight:600;
  border-bottom:1px solid var(--axis); }
.slhead .r { text-align:right; }
.slslothead { margin:0; padding:7px 14px; font-size:12px; color:var(--secondary); background:var(--plane);
  border-bottom:1px solid var(--grid); }
.slslothead span { color:var(--muted); margin-left:6px; }
.slslot + .slslot .slslothead { border-top:1px solid var(--grid); }
.slrow { border-bottom:1px solid var(--grid); font-size:13.5px; }
.slslot .slrow:last-child { border-bottom:none; }
.slrow.key { box-shadow:inset 3px 0 0 var(--series); background:color-mix(in srgb, var(--series) 6%, transparent); }
.sltime { color:var(--secondary); font-size:12.5px; font-variant-numeric:tabular-nums; white-space:nowrap; }
.slgame { display:grid; gap:3px; min-width:0; }
.slgame .nmcell { min-width:0; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.slhome { display:flex; align-items:center; gap:6px; min-width:0; }
.sljoin { font-size:11px; flex:none; }
.slwp { text-align:right; font-variant-numeric:tabular-nums; color:var(--secondary); line-height:1.55; }
.slnum { text-align:right; font-variant-numeric:tabular-nums; white-space:nowrap; }
.slnum small { display:block; font-size:11px; color:var(--muted); }
.sledge { display:inline-block; font-size:11.5px; padding:1px 7px; border-radius:999px; border:1px solid var(--axis);
  color:var(--secondary); white-space:nowrap; font-variant-numeric:tabular-nums; }
.slst { min-width:0; }
/* basketball: a Tracked column in place of Edge, a conference filter, and a day switcher */
.slday.bb .slhead, .slday.bb .slrow { grid-template-columns:66px minmax(0,1.8fr) 44px 92px 104px minmax(0,0.9fr) minmax(0,1.2fr); }
.slday.bb.live .slhead, .slday.bb.live .slrow { grid-template-columns:66px minmax(0,1.6fr) 40px 36px 48px 84px 98px minmax(0,0.9fr) minmax(0,1fr); }
.slday.bb.nostakes .slhead, .slday.bb.nostakes .slrow { grid-template-columns:66px minmax(0,2fr) 44px 92px 104px minmax(0,1.1fr); }
.slday.bb.nostakes.live .slhead, .slday.bb.nostakes.live .slrow { grid-template-columns:66px minmax(0,1.9fr) 40px 36px 48px 84px 98px minmax(0,1fr); }
/* football: no week before the 2026 simulation has stake data - drop the column, widen Game. */
.slday.nostakes .slhead, .slday.nostakes .slrow { grid-template-columns:66px minmax(0,2.8fr) 44px 92px 104px 92px; }
.slday.nostakes.live .slhead, .slday.nostakes.live .slrow { grid-template-columns:66px minmax(0,2.4fr) 40px 36px 48px 84px 98px 84px; }
.sltags { display:flex; flex-wrap:wrap; gap:4px; min-width:0; }
.sltag { font-size:11px; padding:1px 7px; border-radius:999px; border:1px solid var(--axis); color:var(--secondary); white-space:nowrap; }
.sltag.dog { border-color:color-mix(in srgb, var(--up) 60%, var(--axis)); }
.sltag.fade { border-color:color-mix(in srgb, var(--down) 60%, var(--axis)); }
.slevent { display:block; font-size:10.5px; letter-spacing:0.04em; color:var(--secondary); text-transform:uppercase; font-weight:600;
  margin:0 0 2px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.slcard .slevent { margin:0; }
.slseed { font-size:11px; font-weight:700; color:var(--secondary); min-width:14px; text-align:right; font-variant-numeric:tabular-nums; }
.slconf { background:var(--plane); color:var(--primary); border:1px solid var(--axis); border-radius:8px; padding:5px 8px; font:inherit; font-size:13px; }
.slnav { display:flex; gap:16px; align-items:center; font-size:13px; margin:0 0 10px; }
.slnav a { color:var(--secondary); text-decoration:none; } .slnav a:hover { color:var(--primary); }
.slnav b { padding:3px 10px; border-radius:999px; background:var(--primary); color:var(--surface); font-weight:600; }
/* the rooting guide on team pages */
.rooting { margin:18px 0 8px; background:var(--surface); border:1px solid var(--grid); border-radius:12px; padding:0 14px; }
.rooting[open] { padding-bottom:14px; }
.rooting summary { cursor:pointer; list-style:none; display:flex; flex-wrap:wrap; align-items:center; gap:4px 12px; padding:12px 0; }
.rooting summary::-webkit-details-marker { display:none; }
/* As big as the heading, the way the Heisman page's open-close triangle is: at a small size it reads as decoration,
   and nobody finds the list. */
.rooting summary::before { content:"▶"; color:var(--primary); font-size:18px; line-height:1; width:18px; transition:transform .15s; }
.rooting[open] summary::before { transform:rotate(90deg); }
.rooting:not([open]):hover { border-color:var(--axis); background:color-mix(in srgb, var(--primary) 4%, var(--surface)); }
.rooting .rtteaser { flex-basis:100%; padding-left:30px; }
.rooting summary h2 { display:inline; margin:0; font-size:18px; }
.rtteaser { font-size:13px; color:var(--secondary); }
.rooting[open] .rtteaser { display:none; }
.rooting .rtlist { background:var(--plane); }
.rooting .rtone { margin:0; }
.rtone { background:var(--surface); border:1px solid var(--grid); border-radius:10px; padding:12px 14px; color:var(--secondary); }
.rtlist { list-style:none; margin:0; padding:0; background:var(--surface); border:1px solid var(--grid); border-radius:12px; }
.rtrow { display:grid; grid-template-columns:minmax(0,1.3fr) minmax(0,1.1fr) minmax(0,1.3fr); gap:14px; align-items:center;
  padding:10px 14px; border-bottom:1px solid var(--grid); font-size:13.5px; }
.rtrow:last-child { border-bottom:none; }
.rtgame { display:flex; flex-wrap:wrap; align-items:center; gap:6px; text-decoration:none; color:inherit; min-width:0; }
.rtgame:hover .nmcell a { text-decoration:underline; }
.rtl { display:block; font-size:10px; text-transform:uppercase; letter-spacing:0.09em; color:var(--muted); font-weight:600; margin-bottom:2px; }
.rtroot { display:flex; flex-wrap:wrap; align-items:center; gap:6px; min-width:0; }
.rtroot .rtl { flex-basis:100%; margin:0; }
.rtroot .nmcell { font-weight:600; }
.rttag { font-size:10px; font-weight:700; letter-spacing:0.06em; text-transform:uppercase; color:var(--alert);
  border:1px solid color-mix(in srgb, var(--alert) 60%, var(--axis)); border-radius:999px; padding:0 7px; }
.rtodds { color:var(--secondary); font-variant-numeric:tabular-nums; overflow-wrap:anywhere; }
.rtodds b { color:var(--primary); }
.rtdelta { display:inline-block; margin-left:6px; font-size:11.5px; color:var(--up); font-weight:600; }
@media (max-width:760px) { .rtrow { grid-template-columns:1fr; gap:8px; } }
/* the Hidden Heisman */
.hhicon { height:28px; width:auto; color:var(--alert); flex:none; vertical-align:middle; }
svg.hhicon { width:28px; }
.hhfeature .hhhead .hhicon { height:56px; }
.hlhh .hhicon { height:16px; margin-right:3px; vertical-align:-3px; }
.hhteam .hhicon { height:30px; margin-right:6px; vertical-align:-6px; }
.chicon { height:28px; width:auto; color:var(--series); flex:none; vertical-align:middle; }
svg.chicon { width:28px; }
.chaosmeter { background:var(--surface); border:1px solid var(--grid); border-top:3px solid var(--series);
  border-radius:14px; padding:16px 18px; margin:18px 0 24px; display:grid; gap:10px; }
.chaosmeter .ptitle { color:var(--series); margin:0; display:flex; align-items:center; gap:8px; }
.chaosmeter .chicon { height:20px; }
.chaosbar { position:relative; height:10px; background:var(--grid); border-radius:5px; overflow:hidden; }
.chaosbar i { display:block; height:100%; background:var(--series); border-radius:5px; }
.chaosstats { margin:0; font-size:13.5px; }
.chaosshocks, .chaostossups { list-style:none; margin:4px 0 0; padding:0; display:grid; gap:8px; }
/* Each shock/toss-up stacks its label, names and numbers on their own line - the same "give a
   wrapping cell its own row rather than let it wrap mid-line" idea as the Slate page's .slstake,
   applied by simply not sharing a row with anything else, plus the same ellipsis discipline on a
   long team name. */
.chaosshocks li, .chaostossups li { display:grid; gap:2px; min-width:0; }
.chaosshocks .who, .chaostossups .who { font-weight:600; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.chaosshocks .nums, .chaostossups .nums { font-size:12px; color:var(--muted); }
.chaosfallout { border-top:1px solid var(--grid); padding-top:10px; margin-top:4px; }
.chaosfallout p { margin:0 0 6px; font-size:13.5px; }
.chaoschips { display:flex; flex-wrap:wrap; gap:6px; }
.chaoschip { font-size:11.5px; font-weight:600; padding:2px 8px; border-radius:999px; white-space:nowrap; }
.chaoschip.up { color:var(--up); background:color-mix(in srgb, var(--up) 12%, transparent); }
.chaoschip.down { color:var(--down); background:color-mix(in srgb, var(--down) 12%, transparent); }
.chaospartial { font-size:10px; text-transform:uppercase; letter-spacing:0.08em; color:var(--muted);
  border:1px solid var(--grid); border-radius:999px; padding:1px 7px; }
.chaoslists { display:grid; grid-template-columns:repeat(3,1fr); gap:16px; margin:20px 0; }
.chaoslists .ptitle { margin-bottom:6px; }
.chaosranked { list-style:none; margin:0; padding:0; display:grid; gap:6px; }
.chaosranked li { display:flex; justify-content:space-between; gap:10px; font-size:13px;
  border-bottom:1px solid var(--grid); padding-bottom:5px; min-width:0; }
.chaosranked .who { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; min-width:0; }
.chaosranked .nums { flex:none; color:var(--secondary); font-variant-numeric:tabular-nums; white-space:nowrap; }
/* chaos.html's own "Biggest shocks ever" list reuses the Slate panel's stacked .chaosshocks/.who/.nums
   layout above rather than this flex row - a shock line's text ("Team A over Team B - 0.4% chance -
   1998 Week 8 - won 28-24") is long enough that a side-by-side row squeezes the team names down to
   almost nothing; stacking avoids that instead of fighting it with a narrower ellipsis. */
.chaoslists .chaosshocks li { border-bottom:1px solid var(--grid); padding-bottom:6px; }
.chaosstrips { margin:24px 0; }
.chaosstrip { display:grid; grid-template-columns:52px 1fr; align-items:center; gap:10px; padding:3px 0; }
.chaosstripyear { font-size:11px; color:var(--muted); font-variant-numeric:tabular-nums; }
.chaosstrip svg { width:100%; height:36px; display:block; }
table.sortable th[data-key] { cursor:pointer; user-select:none; }
table.sortable th[data-key]:hover { color:var(--primary); }
table.sortable th[data-dir="asc"]::after { content:" \\2191"; }
table.sortable th[data-dir="desc"]::after { content:" \\2193"; }
@media (max-width:760px) { .chaoslists { grid-template-columns:1fr; } }
.hhfeature { background:var(--surface); border:1px solid var(--grid); border-top:3px solid var(--alert); border-radius:14px;
  padding:16px 18px; margin:18px 0 24px; display:grid; gap:14px; }
.hhhead { display:flex; flex-wrap:wrap; align-items:center; gap:10px; }
.hhhead .ptitle { color:var(--alert); margin:0; }
.hhsub { font-size:12.5px; color:var(--muted); flex-basis:100%; }
.hhwho { display:flex; gap:12px; align-items:center; }
.hhwho h3 { margin:0; font-size:22px; } .hhwho p { margin:2px 0 0; font-size:13px; }
.hhwho .logo { width:44px; height:44px; }
.hhtiles { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px; }
.hhtile { background:var(--plane); border:1px solid var(--grid); border-radius:10px; padding:10px 12px; display:grid; }
.hhtile b { font-size:24px; font-variant-numeric:tabular-nums; } .hhtile span:last-child { color:var(--secondary); font-size:13px; }
.hhfacts { margin:0; padding-left:18px; font-size:14px; color:var(--secondary); display:grid; gap:4px; }
.hhfacts b { color:var(--primary); }
.hhseason { border-top-width:4px; background:color-mix(in srgb, var(--alert) 6%, var(--surface)); }
tr.hhaward td { background:color-mix(in srgb, var(--alert) 8%, transparent); }
.bbhuman { border-left:3px solid var(--alert); padding:8px 12px; background:color-mix(in srgb, var(--alert) 8%, transparent);
  border-radius:0 8px 8px 0; font-size:14px; }
.bbverdict { background:var(--surface); border:1px solid var(--grid); border-radius:12px; padding:14px 16px; margin:14px 0 20px; }
.bbstrats { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
.bbstrats b { display:block; font-size:22px; margin:4px 0; }
.bbstrats b.under { color:var(--down); } .bbstrats b.over { color:var(--up); }
/* live: the Score and Live columns appear on a day once any of its games has started */
.slx, .slscore, .sllive { display:none; }
.slday.live .slx, .slday.live .slscore, .slday.live .sllive { display:block; }
.slday.live .slhead, .slday.live .slrow { grid-template-columns:66px minmax(0,1.6fr) 40px 36px 48px 84px 98px 84px minmax(0,1.1fr); }
.slscore, .sllive { text-align:right; font-variant-numeric:tabular-nums; line-height:1.55; }
.slscore span { color:var(--secondary); } .slscore span.up { color:var(--primary); font-weight:700; }
.sllive { color:var(--primary); }
.sllive .hit { color:var(--up); } .sllive .miss { color:var(--down); }
.slscore .ball { display:inline-block; width:5px; height:5px; border-radius:50%; background:var(--alert); vertical-align:middle; margin-left:3px; }
.slrow.playing .sltime { color:var(--primary); font-weight:600; }
.slrow.final .sltime { color:var(--muted); }
.slupset { justify-self:start; font-size:10px; font-weight:700; letter-spacing:0.08em; text-transform:uppercase;
  color:var(--plane); background:var(--alert); border-radius:3px; padding:1px 6px; margin-top:2px; }
.slrow.upset { box-shadow:inset 3px 0 0 var(--alert); background:color-mix(in srgb, var(--alert) 9%, transparent); }
.slalerts { background:color-mix(in srgb, var(--alert) 10%, var(--surface)); border:1px solid color-mix(in srgb, var(--alert) 55%, var(--grid));
  border-radius:12px; padding:12px 16px; margin:16px 0; }
.slalerts .ptitle { color:var(--alert); }
.slalerts ul { list-style:none; margin:0; padding:0; display:grid; gap:6px; }
.slalerts li { font-size:14px; }
.slalerts li a { font-weight:600; text-decoration:none; } .slalerts li a:hover { text-decoration:underline; }
.slalerts .why { display:block; font-size:12.5px; color:var(--secondary); }
.slcardlive { font-size:12.5px; color:var(--secondary); font-variant-numeric:tabular-nums; }
.slcardlive b { color:var(--primary); }
.slstamp { font-size:12px; color:var(--muted); margin:4px 0 0; }
.slpast { font-size:13px; margin:6px 0 0; }
@media (max-width:760px) {
  .slhead { display:none; }
  .slrow { grid-template-columns:minmax(0,1fr) auto; grid-template-areas:"t t" "g w" "m k" "e s"; row-gap:7px; }
  .sltime { grid-area:t; font-size:11.5px; color:var(--muted); }
  .slgame { grid-area:g; } .slwp { grid-area:w; }
  .slmodel { grid-area:m; text-align:left; } .slmarket { grid-area:k; }
  .sledgec { grid-area:e; text-align:left; }
  .slst { grid-area:s; min-width:140px; }
  .slday.live .slrow { grid-template-columns:minmax(0,1fr) auto auto; grid-template-areas:"t t t" "g sc lv" "m k k" "e s s"; }
  .slday.live .slwp { display:none; }
  .slday.bb .slrow, .slday.bb.nostakes .slrow { grid-template-columns:minmax(0,1fr) auto; }
  .slday.bb.live .slrow, .slday.bb.nostakes.live .slrow { grid-template-columns:minmax(0,1fr) auto auto; }
  /* football: no leftover blank stakes row when the column is dropped entirely. */
  .slday.nostakes .slrow { grid-template-areas:"t t" "g w" "m k" "e e"; }
  .slday.nostakes.live .slrow { grid-template-areas:"t t t" "g sc lv" "m k k" "e e e"; }
  .sltags { grid-area:e; }
  .bbstrats { grid-template-columns:1fr; }
  .slscore { grid-area:sc; } .sllive { grid-area:lv; }
}
.mu { display:inline-flex; align-items:center; gap:6px; flex-wrap:wrap; }
@media (max-width:900px) { .grid.two { grid-template-columns:1fr; } }
"""
