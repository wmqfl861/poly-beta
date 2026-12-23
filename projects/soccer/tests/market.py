"""A made-up Polymarket: the real listing of one match, with order books that follow a
score distribution and whatever a test changes about them."""

from __future__ import annotations

import copy
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from polybeta.core import Book, Refused, Unavailable
from polysoccer import model
from polysoccer.contracts import read

EVENTS = json.loads((Path(__file__).parent / "fixtures/gamma_es2_rm_bur_events.json").read_text(encoding="utf-8"))
KEY = "es2-rm-bur-2026-12-13"
KICKOFF = datetime(2026, 12, 13, 17, 30, tzinfo=UTC)
TRUE = model.Scores(1.45, 1.05, -0.06)


def before(hours: float) -> datetime:
    return KICKOFF - timedelta(hours=hours)


def events(**changes: object) -> list[dict]:
    """The match before kickoff (it was saved during the first half)."""
    out = copy.deepcopy(EVENTS)
    for event in out:
        event.update({"live": False, **changes})
    return out


def listings() -> dict[str, object]:
    """Slug ending -> listing."""
    match = read(events())[0][0]
    ends = {}
    for event in EVENTS:
        for market in event["markets"]:
            ends[json.loads(market["clobTokenIds"])[0]] = market["slug"].removeprefix(KEY + "-")
    return {ends[item.yes]: item for item in match.listings}


LISTINGS = listings()


def book(token: str, bid: float, ask: float, size: float = 500.0) -> Book:
    return Book(token, ((round(bid, 3), size),), ((round(ask, 3), size),))


class Market:
    """What ``polybeta.core.Client`` offers, from memory."""

    def __init__(self, listed: list[dict] | None = None, half: float = 0.01) -> None:
        self.listed = events() if listed is None else listed
        self.shift: dict[str, float] = {}
        self.half: dict[str, float] = {}
        self.width = half
        self.paid: dict[str, float] = {}
        self.minutes_kept = True
        """Whether the price history still has minute prices of the match."""
        self.done: dict[str, list[dict]] = {}
        self.broken: set[str] = set()
        self.refused: set[str] = set()
        """Tokens and conditions the services have no answer for."""
        self.asked: list[tuple] = []
        items = list(LISTINGS.values())
        self.true = dict(zip([i.yes for i in items], model.prices([i.contract for i in items], TRUE), strict=True))
        self.end = {i.yes: name for name, i in LISTINGS.items()}
        # The main markets stood where they belong all along; the others are up to the test.
        hours = (*range(42, 0, -1), 0.4, 0.2)
        self.history: dict[str, list[tuple[int, float]]] = {
            i.yes: [(int(before(h).timestamp()), self.true[i.yes]) for h in hours] for i in items if i.contract.anchors
        }

    def quoted(self, hours: float, *tokens: str) -> dict[str, list[tuple[int, float]]]:
        """A price history of one moment for each of them, or for all, at what they are worth."""
        moment = int(before(hours).timestamp())
        return {t: [(moment, round(self.true[t], 3))] for t in tokens or self.true}

    def _check(self, what: str) -> None:
        if what in self.broken:
            raise Unavailable(f"{what}: down")

    def sports(self) -> list[dict]:
        self._check("sports")
        return [{"sport": "es2", "series": "11"}, {"sport": "epl", "series": "12"}]

    def events(self, **filters: object) -> list[dict]:
        self.asked.append(("events", filters))
        self._check(f"events {filters['series_id']}")
        return self.listed if filters["series_id"] == 11 else []

    def mid(self, yes: str) -> float:
        return min(max(self.true[yes] + self.shift.get(self.end[yes], 0.0), 0.0), 1.0)

    def books(self, tokens: list[str]) -> dict[str, Book]:
        self._check("books")
        sides = {}
        for item in LISTINGS.values():
            half = self.half.get(self.end[item.yes], self.width)
            mid = round(self.mid(item.yes), 3)
            if not half < mid < 1 - half:
                continue
            sides[item.yes] = book(item.yes, mid - half, mid + half)
            sides[item.no] = book(item.no, 1 - mid - half, 1 - mid + half)
        return {t: sides[t] for t in tokens if t in sides}

    def payouts(self, tokens: list[str]) -> dict[str, float]:
        self._check("payouts")
        return {t: self.paid[t] for t in tokens if t in self.paid}

    def prices(self, token: str, start: float, end: float, *, bucket: int = 60) -> list[tuple[int, float]]:
        self.asked.append(("prices", token))
        self._check("prices")
        if token in self.refused:
            raise Refused("prices: HTTP 400")
        if bucket == 60 and not self.minutes_kept:
            return []
        return [(t, p) for t, p in self.history.get(token, []) if start <= t <= end]

    def trades(self, condition: str, since: float, *, event: bool = False) -> list[dict]:
        self.asked.append(("trades", condition))
        self._check("trades")
        if event:
            mine = {str(m["conditionId"]) for e in EVENTS if str(e["id"]) == condition for m in e["markets"]}
            return [t for c in sorted(mine) for t in self.done.get(c, []) if t["time"] >= since]
        if condition in self.refused:
            raise Refused("trades: more than 40 pages")
        return [t for t in self.done.get(condition, []) if t["time"] >= since]
