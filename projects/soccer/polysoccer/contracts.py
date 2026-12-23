"""Polymarket's soccer events, read into matches and contracts.

A match is spread over several events: ``es2-rm-bur-2026-12-13`` carries home, draw and
away, and ``...-more-markets``, ``...-exact-score``, ``...-halftime-result`` and
``...-first-to-score`` the rest. The home team stands first in the slug. A contract is
taken only when its type, its title and, where the slug names a side, the slug agree on
what it pays for; anything else is left out and counted, never guessed.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime

from polybeta.core import Fee

LEAGUES: dict[str, str] = {
    "epl": "英超",
    "elc": "英冠",
    "lal": "西甲",
    "es2": "西乙",
    "bun": "德甲",
    "bl2": "德乙",
    "sea": "意甲",
    "itsb": "意乙",
    "fl1": "法甲",
    "fr2": "法乙",
}
"""Polymarket's league codes, the first part of every slug."""

_SLUG = re.compile(r"^([a-z0-9]+)-([a-z0-9]+)-([a-z0-9]+)-(\d{4}-\d{2}-\d{2})(?:-(.+))?$")
TITLE, SIDE, LINE = "标题和类型对不上", "主客对不上", "不是半球线"
_NUMBER = r"([+-]?\d+(?:\.\d+)?)"


RESULTS = ("win", "draw")
MAIN = (*RESULTS, "over", "btts")
"""The families of the main markets, which a match is fitted to. Both teams to score is traded
as much as the totals, and where the fit without it disagreed the price did not come round."""


@dataclass(frozen=True)
class Contract:
    """What the yes side pays for, on the score of the whole match or of the first half.

    ``win`` (of ``side``), ``draw``, ``over`` (total above ``line``), ``team_over`` (goals
    of ``side`` above it), ``spread`` (``side`` with ``line`` added wins), ``btts``,
    ``score`` (exactly ``score``), ``other_score`` (none of 0-0 up to ``listed``-1 each) and
    ``first`` (``side`` scores first, nobody when it is empty)."""

    kind: str
    side: str = ""
    line: float | None = None
    period: str = "full"
    score: tuple[int, int] | None = None
    listed: int = 0

    @property
    def anchors(self) -> bool:
        """Whether it is one of the main markets the match is fitted to."""
        return self.family in MAIN

    @property
    def family(self) -> str:
        """The name it is reported under."""
        if self.period == "half":
            return "half"
        return "score" if self.kind == "other_score" else self.kind


@dataclass(frozen=True)
class Listing:
    contract: Contract
    yes: str
    no: str
    condition: str
    title: str
    fee: Fee
    open: bool
    """Whether it takes orders now."""


@dataclass
class Match:
    key: str
    """The slug that all its events begin with."""
    league: str
    home: str
    away: str
    kickoff: datetime
    live: bool = False
    listings: list[Listing] = field(default_factory=list)


def _list(value: object) -> list:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    return value if isinstance(value, list) else []


def _when(value: object) -> datetime | None:
    text = str(value or "").strip().replace("Z", "+00:00")
    if re.search(r"[+-]\d{2}$", text):
        text += ":00"
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    return (moment if moment.tzinfo else moment.replace(tzinfo=UTC)).astimezone(UTC)


def _text(market: Mapping[str, object], key: str) -> str:
    return str(market.get(key) or "").strip()


def _type(market: Mapping[str, object]) -> str:
    nested = market.get("sports")
    nested = nested if isinstance(nested, Mapping) else {}
    return str(market.get("sportsMarketType") or nested.get("sportsMarketType") or "").lower()


def _slug_side(slug: str) -> str:
    found = re.findall(r"-(home|away)(?=-|$)", slug)
    return found[-1] if found else ""


def _contract(market: Mapping[str, object], home: str, away: str) -> Contract | str:
    """The contract, or why there is none."""
    kind, title = _type(market), _text(market, "groupItemTitle")
    names = [str(o).strip() for o in _list(market.get("outcomes"))]
    sides = {home: "home", away: "away"}
    yes_no, over_under = names == ["Yes", "No"], names == ["Over", "Under"]
    slug_side = _slug_side(_text(market, "slug"))
    try:
        line = float(market["line"]) if market.get("line") not in (None, "") else None  # type: ignore[arg-type]
    except (TypeError, ValueError):
        line = None

    def halves(value: float | None) -> bool:
        return value is not None and abs(value * 2) % 2 == 1

    def sided(contract: Contract) -> Contract | str:
        return contract if slug_side in ("", contract.side) else SIDE

    if kind == "moneyline" and yes_no:
        if title in sides:
            return Contract("win", sides[title])
        return Contract("draw") if title.startswith("Draw") else TITLE
    if kind == "both_teams_to_score" and yes_no:
        return Contract("btts") if title == "Both Teams to Score" else TITLE
    if kind == "both_teams_to_score_first_half" and yes_no:
        right = title == "Both Teams to Score in First Half"
        return Contract("btts", period="half") if right else TITLE
    if kind == "soccer_halftime_result" and yes_no:
        if title in sides:
            return sided(Contract("win", sides[title], period="half"))
        return Contract("draw", period="half") if title == "Draw" else TITLE
    if kind == "soccer_first_to_score" and yes_no:
        if title in sides:
            return sided(Contract("first", sides[title]))
        return Contract("first") if title == "Neither" else TITLE
    if kind == "soccer_exact_score" and yes_no:
        if title == "Any Other Score":
            return Contract("other_score")
        exact = re.fullmatch(rf"{re.escape(home)} (\d+) - (\d+) {re.escape(away)}", title)
        return Contract("score", score=(int(exact[1]), int(exact[2]))) if exact else TITLE
    if kind in ("totals", "first_half_totals", "soccer_team_totals", "soccer_first_half_team_totals"):
        if not over_under:
            return TITLE
        half = "first_half" in kind
        found = re.fullmatch(rf"(?:(.+?) )??(1st Half )?O/U {_NUMBER}", title)
        if not found or bool(found[2]) != half or line is None or float(found[3]) != line:
            return TITLE
        if not halves(line):
            return LINE
        period = "half" if half else "full"
        if "team" not in kind:
            return TITLE if found[1] else Contract("over", line=line, period=period)
        if found[1] not in sides:
            return TITLE
        return sided(Contract("team_over", sides[found[1]], line, period))
    if kind == "spreads":
        found = re.fullmatch(rf"(.+) \({_NUMBER}\)", title)
        if not found or found[1] not in sides or set(names) != {home, away} or names[0] != found[1]:
            return TITLE
        if line is None or float(found[2]) != line:
            return TITLE
        return sided(Contract("spread", sides[found[1]], line)) if halves(line) else LINE
    return f"不做的盘口 {kind or '（没写类型）'}"


def _names(main: Mapping[str, object], first: str, second: str) -> tuple[str, str] | None:
    """Home and away as the match's own markets write them."""
    found = {}
    for market in main.get("markets") or []:  # type: ignore[union-attr]
        slug = _text(market, "slug")
        for side, code in (("home", first), ("away", second)):
            if slug == f"{main.get('slug')}-{code}":
                found[side] = _text(market, "groupItemTitle")
    if len(found) == 2 and all(found.values()) and found["home"] != found["away"]:
        title = _text(main, "title")
        if title.startswith(found["home"]) and title.endswith(found["away"]):
            return found["home"], found["away"]
    return None


def read(events: Iterable[Mapping[str, object]]) -> tuple[list[Match], Counter]:
    """Matches by kickoff, and how many markets were left out for which reason."""
    groups: dict[str, dict[str, Mapping[str, object]]] = {}
    parts: dict[str, tuple[str, str, str]] = {}
    for event in events:
        found = _SLUG.match(_text(event, "slug"))
        if not found or found[1] not in LEAGUES:
            continue
        key = "-".join(found.group(1, 2, 3, 4))
        parts[key] = (found[1], found[2], found[3])
        groups.setdefault(key, {})[found[5] or ""] = event
    matches, left_out = [], Counter()
    for key, group in groups.items():
        league, first, second = parts[key]
        main = group.get("")
        teams = _names(main, first, second) if main else None
        if main is None or teams is None:
            left_out["没有主事件的比赛" if main is None else "认不出主客队的比赛"] += 1
            continue
        markets = [m for event in group.values() for m in event.get("markets") or []]  # type: ignore[union-attr]
        kickoff = next((t for t in (_when(m.get("gameStartTime")) for m in main["markets"]) if t), None)  # type: ignore[union-attr]
        kickoff = kickoff or _when(main.get("startTime"))
        if kickoff is None:
            left_out["没有开球时间的比赛"] += 1
            continue
        match = Match(key, league, *teams, kickoff, live=bool(main.get("live") or main.get("ended")))
        listings: list[Listing] = []
        for market in markets:
            contract = _contract(market, *teams)
            if isinstance(contract, str):
                left_out[contract] += 1
                continue
            tokens = [str(t) for t in _list(market.get("clobTokenIds")) or _list(market.get("positionIds"))]
            if len(tokens) != 2:
                left_out["没有代币号"] += 1
                continue
            takes_orders = bool(market.get("active", True)) and not market.get("closed")
            takes_orders = takes_orders and market.get("acceptingOrders") is not False
            listings.append(
                Listing(
                    contract,
                    *tokens,
                    condition=_text(market, "conditionId"),
                    title=_text(market, "question"),
                    fee=Fee.of(market),
                    open=takes_orders,
                )
            )
        match.listings = _checked(listings, left_out)
        matches.append(match)
    return sorted(matches, key=lambda m: (m.kickoff, m.key)), left_out


def _checked(listings: list[Listing], left_out: Counter) -> list[Listing]:
    """Two markets for the same thing mean one was misread: neither is kept. The market
    for any other score is worth something only next to a full square of listed scores."""
    count = Counter(item.contract for item in listings)
    scores = {item.contract.score for item in listings if item.contract.kind == "score"}
    top = max((max(s) for s in scores if s), default=-1) + 1
    square = {(h, a) for h in range(top) for a in range(top)}
    kept = []
    for item in listings:
        if count[item.contract] > 1:
            left_out["同一个盘口列了两次"] += 1
        elif item.contract.kind == "other_score":
            if top and scores == square:
                contract = Contract("other_score", listed=top)
                kept.append(Listing(contract, *_after(item)))
            else:
                left_out["“其他比分”，列出的比分不全"] += 1
        else:
            kept.append(item)
    return kept


def _after(item: Listing) -> tuple:
    return item.yes, item.no, item.condition, item.title, item.fee, item.open
