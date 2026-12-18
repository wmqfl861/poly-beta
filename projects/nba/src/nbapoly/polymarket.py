"""Read Polymarket's NBA market objects into a uniform shape.

Input is one market object from the Gamma API, for example an element of
``GET https://gamma-api.polymarket.com/markets?tag_id=745&sports_market_types=spreads&closed=false``.
Only the three market types this tool prices are accepted: spreads, game
totals and team totals. Each has exactly two outcomes, each with its own token.

The conventions below were read off live data on 2026-12-06 and are checked,
not assumed: a market that does not fit them is rejected as unsupported.

* Game slug: ``nba-{away}-{home}-{date}``, e.g. ``nba-lal-okc-2026-12-06``.
* Spread: ``sportsMarketType`` "spreads", question "Spread: Lakers (-2.5)",
  slug ``...-spread-away-2pt5``. The first outcome is the team giving the
  points, and the slug says whether that team is home or away.
* Total: ``sportsMarketType`` "totals", outcomes "Over" and "Under".
* Team total: ``sportsMarketType`` "team_totals", question
  "Grizzlies Team Total: O/U 109.5", slug ``...-team-total-mem-109pt5``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable, Mapping

from .fees import FeeSchedule
from .types import Direction, MarketKind, Team

#: ``sportsMarketType`` values this tool prices, and what it calls them.
KINDS: dict[str, MarketKind] = {
    "spreads": "spread",
    "totals": "total",
    "team_totals": "team_total",
}

_GAME = re.compile(r"^(nba-([a-z0-9]+)-([a-z0-9]+)-(\d{4}-\d{2}-\d{2}))(?:-|$)")
_LINE = r"(\d+)pt(\d)$"
_SPREAD = re.compile(r"-spread-(home|away)-" + _LINE)
_TOTAL = re.compile(r"\d{4}-\d{2}-\d{2}-total-" + _LINE)
_TEAM_TOTAL = re.compile(r"-team-total-([a-z0-9]+)-" + _LINE)
_HANDICAP = re.compile(r"\(([+-]\d+(?:\.\d+)?)\)")
_TEAM_TOTAL_NAME = re.compile(r"^(.+?) Team Total:")


class UnsupportedMarket(ValueError):
    """The market is not one of the supported types, or breaks a convention."""


@dataclass(frozen=True)
class Game:
    slug: str  # "nba-lal-okc-2026-12-06"
    away: str  # "lal"
    home: str  # "okc"
    date: str  # "2026-12-06", the date in the slug (US local)


@dataclass(frozen=True)
class Outcome:
    """One side of a market: something that can be bought."""

    token_id: str
    name: str  # as listed, e.g. "Lakers" or "Over"
    kind: MarketKind
    #: Side the outcome is about: the spread side or the team-total team.
    #: None for game totals.
    team: Team | None
    #: For a spread, the handicap added to ``team``'s score. Otherwise the
    #: points threshold.
    line: float
    #: "over" or "under" for totals and team totals; None for spreads.
    direction: Direction | None
    #: Short label for reports, e.g. "Lakers -2.5", "全场大 220.5", "Grizzlies 小 109.5".
    label: str


@dataclass(frozen=True)
class Market:
    slug: str
    question: str
    kind: MarketKind
    game: Game
    start: datetime | None  # tip-off, timezone-aware
    outcomes: tuple[Outcome, Outcome]
    fees: FeeSchedule
    accepting_orders: bool
    min_shares: float
    #: Price step for orders. Whole cents for most markets; tenths of a cent
    #: where the price sits near 0 or 1.
    tick: float = 0.01


def parse_market(raw: Mapping[str, Any]) -> Market:
    """Parse one Gamma market object. Raises ``UnsupportedMarket`` otherwise."""
    slug = str(raw.get("slug") or "")
    kind = KINDS.get(str(raw.get("sportsMarketType")))
    if kind is None:
        raise UnsupportedMarket(f"{slug}: unsupported market type {raw.get('sportsMarketType')!r}")
    game = _parse_game(slug)
    names = _as_list(raw.get("outcomes"))
    tokens = _as_list(raw.get("clobTokenIds"))
    if len(names) != 2 or len(tokens) != 2:
        raise UnsupportedMarket(f"{slug}: expected two outcomes with two tokens")
    if raw.get("line") is None:
        raise UnsupportedMarket(f"{slug}: market has no line")
    line = float(raw["line"])
    if (abs(line) * 2) % 2 != 1:
        raise UnsupportedMarket(f"{slug}: line {line} is not a half-point line")
    question = str(raw.get("question") or "")

    if kind == "spread":
        outcomes = _spread_outcomes(slug, question, line, names, tokens)
    elif kind == "total":
        # The date must come straight before "-total-": a team-total slug has
        # "-team" in between and must not be priced as a game total.
        if _TOTAL.search(slug) is None:
            raise UnsupportedMarket(f"{slug}: total slug not recognised")
        _check_slug_line(slug, line)
        outcomes = _over_under_outcomes(slug, kind, None, "全场", line, names, tokens)
    else:
        match = _TEAM_TOTAL.search(slug)
        if match is None:
            raise UnsupportedMarket(f"{slug}: team-total slug not recognised")
        _check_slug_line(slug, line)
        abbr = match.group(1)
        if abbr not in (game.home, game.away) or game.home == game.away:
            raise UnsupportedMarket(f"{slug}: team {abbr!r} is not in the game slug")
        team: Team = "home" if abbr == game.home else "away"
        name = _TEAM_TOTAL_NAME.match(question)
        prefix = name.group(1) if name else abbr.upper()
        outcomes = _over_under_outcomes(slug, kind, team, prefix + " ", line, names, tokens)

    return Market(
        slug=slug,
        question=question,
        kind=kind,
        game=game,
        start=_parse_time(raw.get("gameStartTime")),
        outcomes=outcomes,
        fees=FeeSchedule.from_gamma(raw),
        accepting_orders=bool(raw.get("acceptingOrders")),
        min_shares=float(raw.get("orderMinSize") or 0.0),
        tick=_parse_tick(raw.get("orderPriceMinTickSize")),
    )


def came_true(outcome: Outcome, home: int, away: int) -> bool | None:
    """Whether ``outcome`` won at this final score, overtime included; None for a push.

    Checked against how Polymarket itself settled 3,983 markets of 43 games
    (``scripts/market_check.py``): they all agreed.
    """
    if outcome.kind == "spread":
        mine, theirs = (home, away) if outcome.team == "home" else (away, home)
        ahead = mine + outcome.line - theirs
    else:
        points = (
            home + away if outcome.kind == "total" else (home if outcome.team == "home" else away)
        )
        ahead = points - outcome.line
        if outcome.direction == "under":
            ahead = -ahead
    return None if ahead == 0 else ahead > 0


def parse_markets(raws: Iterable[Mapping[str, Any]]) -> tuple[list[Market], list[str]]:
    """Parse many market objects; return the supported ones and why others were skipped."""
    markets: list[Market] = []
    skipped: list[str] = []
    for raw in raws:
        try:
            markets.append(parse_market(raw))
        except UnsupportedMarket as exc:
            skipped.append(str(exc))
    return markets, skipped


def _parse_game(slug: str) -> Game:
    match = _GAME.match(slug)
    if match is None:
        raise UnsupportedMarket(f"{slug!r}: not an NBA game market slug")
    return Game(slug=match.group(1), away=match.group(2), home=match.group(3), date=match.group(4))


def _slug_line(slug: str) -> float | None:
    match = re.search(_LINE, slug)
    return float(f"{match.group(1)}.{match.group(2)}") if match else None


def _check_slug_line(slug: str, line: float) -> None:
    in_slug = _slug_line(slug)
    if in_slug is None or abs(in_slug - abs(line)) > 1e-9:
        raise UnsupportedMarket(f"{slug}: line {line} does not match the slug")


def _spread_outcomes(
    slug: str, question: str, line: float, names: list[str], tokens: list[str]
) -> tuple[Outcome, Outcome]:
    match = _SPREAD.search(slug)
    if match is None:
        raise UnsupportedMarket(f"{slug}: spread slug not recognised")
    _check_slug_line(slug, line)
    # The question states the handicap of the first outcome, sign included.
    # Fall back to the line field only when it is unambiguous (negative).
    stated = _HANDICAP.search(question)
    if stated is not None:
        handicap = float(stated.group(1))
        if abs(abs(handicap) - abs(line)) > 1e-9:
            raise UnsupportedMarket(f"{slug}: question handicap disagrees with line {line}")
    elif line < 0:
        handicap = line
    else:
        raise UnsupportedMarket(f"{slug}: cannot tell which side gives the points")
    first: Team = match.group(1)  # type: ignore[assignment]
    second: Team = "away" if first == "home" else "home"
    return (
        Outcome(
            token_id=str(tokens[0]),
            name=str(names[0]),
            kind="spread",
            team=first,
            line=handicap,
            direction=None,
            label=f"{names[0]} {handicap:+g}",
        ),
        Outcome(
            token_id=str(tokens[1]),
            name=str(names[1]),
            kind="spread",
            team=second,
            line=-handicap,
            direction=None,
            label=f"{names[1]} {-handicap:+g}",
        ),
    )


def _over_under_outcomes(
    slug: str,
    kind: MarketKind,
    team: Team | None,
    prefix: str,
    line: float,
    names: list[str],
    tokens: list[str],
) -> tuple[Outcome, Outcome]:
    if line <= 0:
        raise UnsupportedMarket(f"{slug}: total line must be positive, got {line}")
    directions = [str(name).strip().lower() for name in names]
    if sorted(directions) != ["over", "under"]:
        raise UnsupportedMarket(f"{slug}: outcomes {names} are not Over and Under")
    words = {"over": "大", "under": "小"}
    made = tuple(
        Outcome(
            token_id=str(token),
            name=str(name),
            kind=kind,
            team=team,
            line=line,
            direction=direction,  # type: ignore[arg-type]
            label=f"{prefix}{words[direction]} {line:g}",
        )
        for name, token, direction in zip(names, tokens, directions)
    )
    return made  # type: ignore[return-value]


def _as_list(value: Any) -> list[Any]:
    """Gamma encodes list fields as JSON strings; accept real lists too."""
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    return list(value) if isinstance(value, (list, tuple)) else []


def _parse_tick(value: Any) -> float:
    """Price step from ``orderPriceMinTickSize``; whole cents when it is missing or odd."""
    try:
        tick = float(value)
    except (TypeError, ValueError):
        return 0.01
    return tick if 0.0 < tick <= 0.1 else 0.01


def _parse_time(value: Any) -> datetime | None:
    """Parse ``gameStartTime``, e.g. "2026-12-07 00:00:00+00"."""
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value))
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else None
