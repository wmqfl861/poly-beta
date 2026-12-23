"""The same questions asked of matches that are over: did the thin markets come round to the
fitted price, and what would the trades that were made have been worth to whoever trusted it?

The first is read off Polymarket's price history, where it can be read at all (see
``polysoccer.history``). The second needs no spreads: every trade of the hours before kickoff
has its price and the side that took the offer, so it says what an offer cost and at what
price a bid was hit. What was read is kept on disk, and a study that was cut short goes on
where it stopped.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from polybeta.core import Client, Unavailable, market_payouts

from . import history, rules
from .contracts import LEAGUES, Listing, Match, read
from .history import at
from .model import Fit
from .scan import fetch

HORIZONS = (30, 24, 12, 6)
"""Hours before kickoff at which the match is priced. Later than that, the second look three
hours on would be the close itself."""
LATER = 3.0
"""Hours after such a moment at which the thin price is read again (see ``evidence.movement``)."""
STALE = 6.0
"""Hours: a price older than this at such a moment is no price."""
LOOK = 3.0
"""Hours between two looks of the program when the rules are replayed."""
SKIPPED = ("score", "other_score")
"""Three dozen exact scores a match cost more requests than they tell."""
PAUSE = 0.055
"""Seconds between requests: the service allows 200 prices in ten seconds."""
READERS = 12
GIVE_UP = 5
"""Matches in a row that could not be read, after which something is wrong with more than a match."""


@dataclass
class Study:
    listed: int = 0
    """Matches of these days that are over."""
    matches: int = 0
    """Those that were read and had prices."""
    empty: int = 0
    """Those that were read and had none at all."""
    rows: list[dict] = field(default_factory=list)
    """One per contract and moment: its price, the fitted one, and what came after."""
    trades: list[dict] = field(default_factory=list)
    """One per trade, as the side that was not in a hurry sees it."""
    left_out: Counter = field(default_factory=Counter)
    skipped: Counter = field(default_factory=Counter)
    problems: list[str] = field(default_factory=list)


@dataclass
class Past:
    """What is kept of one match."""

    prices: dict[str, list[tuple[int, float]]]
    trades: list[dict]


class Shelf:
    """Prices and trades of the two days before kickoff, asked for once."""

    def __init__(self, client: Client, folder: Path, now: datetime) -> None:
        self.client, self.folder, self.now = client, folder, now
        folder.mkdir(parents=True, exist_ok=True)

    def of(self, match: Match, items: list[Listing], events: Iterable[str]) -> Past:
        start = match.kickoff - timedelta(hours=max(HORIZONS) + STALE)
        end = match.kickoff.timestamp()
        # Five minutes at the finest: minutes would say no more and are soon gone.
        step = max(history.bucket(start, self.now), 300)
        path = self.folder / f"{match.key}.{step}.json"
        kept = json.loads(path.read_text()) if path.exists() else {"prices": {}, "trades": None}
        missing = [i.yes for i in items if i.yes not in kept["prices"]]
        if missing or kept["trades"] is None:
            try:
                if kept["trades"] is None:
                    trades = [t for e in events for t in self.client.trades(e, start.timestamp(), event=True)]
                    kept["trades"] = [t for t in trades if t["time"] < end]
                for token in missing:
                    kept["prices"][token] = self.client.prices(token, start.timestamp(), end, bucket=step)
            finally:
                half = path.with_suffix(".tmp")
                half.write_text(json.dumps(kept))
                half.replace(path)  # a run that is killed must not leave half a file
        prices = {i.yes: [(int(t), float(p)) for t, p in kept["prices"][i.yes]] for i in items}
        return Past(prices, kept["trades"])


def _each(jobs: list, work: Callable, readers: int) -> Iterable:
    """The jobs' answers in their order, read side by side; none is begun after a stop."""
    pool = ThreadPoolExecutor(readers)
    try:
        yield from pool.map(work, jobs)
    finally:
        pool.shutdown(cancel_futures=True)


def study(
    client: Client,
    folder: Path,
    now: datetime,
    *,
    days: int = 60,
    leagues: Iterable[str] = LEAGUES,
    limit: int | None = None,
    readers: int = READERS,
) -> Study:
    out = Study()
    since = now - timedelta(days=days)

    def listed(code: str) -> tuple[list[dict], list[str]]:
        problems: list[str] = []
        day = f"{since - timedelta(days=1):%Y-%m-%dT00:00:00Z}"
        return fetch(client, [code], problems, closed="true", end_date_min=day)[0], problems

    events: list[dict] = []
    for found, problems in _each(list(leagues), listed, 5):
        events += found
        out.problems += problems
    paid: dict[str, float] = {}
    home: dict[str, str] = {}
    for event in events:
        for market in event.get("markets") or []:
            home[str(market.get("conditionId"))] = str(event.get("id"))
            paid.update(market_payouts(market))
    matches, out.skipped = read(events)
    over = sorted(
        (m for m in matches if since <= m.kickoff <= now - timedelta(hours=3)), key=lambda m: m.kickoff, reverse=True
    )
    out.listed = len(over)
    shelf = Shelf(client, folder, now)

    def past(match: Match) -> tuple[Match, list[Listing], Past | None, str]:
        items = [i for i in match.listings if i.contract.kind not in SKIPPED]
        thin = {home[i.condition] for i in items if not i.contract.anchors}
        try:
            return match, items, shelf.of(match, items, sorted(thin)), ""
        except Unavailable as error:
            return match, items, None, f"{match.key}：{error}"

    failed = 0
    for match, items, found, problem in _each(over[:limit], past, readers):
        if found is None:
            out.problems.append(problem)
            failed += 1
            if failed >= GIVE_UP:
                break
            continue
        failed = 0
        if not any(found.prices.values()):
            out.empty += 1
        else:
            out.matches += 1
            seen = _Match(match, items, found, paid)
            for hours in HORIZONS:
                out.rows += seen.rows(hours, out.left_out)
            out.trades += seen.trades(out.left_out)
    return out


class _Match:
    def __init__(self, match: Match, items: list[Listing], past: Past, paid: dict[str, float]) -> None:
        self.match, self.past, self.paid = match, past, paid
        self.kickoff = match.kickoff.timestamp()
        self.main = [i for i in items if i.contract.anchors]
        self.thin = [i for i in items if not i.contract.anchors]
        self.fits: dict[float, Fit | str] = {}
        self.fair: dict[float, dict[str, tuple[float, float]]] = {}
        self.began: dict[str, tuple[float | None, float | None]] = {}
        end = self.fairs(self.kickoff - history.CLOSE_WINDOW.total_seconds() / 2)
        self.close = {}
        for item in self.thin:
            price = history.closing(past.prices[item.yes], match.kickoff)
            if item.yes in end and history.borne_out(price, end[item.yes][0]):
                self.close[item.yes] = price

    def fairs(self, when: float) -> dict[str, tuple[float, float]]:
        """Fitted price and its error by contract, from the main markets as they stood."""
        if when not in self.fair:
            stale = STALE * 3600
            fit = history.fitted([(i.contract, at(self.past.prices[i.yes], when, stale)) for i in self.main])
            self.fits[when] = fit
            values = [] if isinstance(fit, str) else zip(*fit.price([i.contract for i in self.thin]), strict=True)
            self.fair[when] = {i.yes: (float(f), float(e)) for i, (f, e) in zip(self.thin, values, strict=False)}
        return self.fair[when]

    def _common(self, item: Listing) -> dict:
        return {
            "match": self.match.key, "league": self.match.league, "yes": item.yes, "family": item.contract.family,
            "when": self.kickoff, "close": self.close.get(item.yes), "paid": self.paid.get(item.yes),
        }  # fmt: skip

    def rows(self, hours: float, left_out: Counter) -> list[dict]:
        when, stale = self.kickoff - hours * 3600, STALE * 3600
        fairs = self.fairs(when)
        if not fairs:
            fit = self.fits[when]
            left_out[f"开球前 {hours} 小时{fit if isinstance(fit, str) else '没有其他盘口'}（场）"] += 1
            return []
        after = self.fairs(when + LATER * 3600)
        out = []
        for item in self.thin:
            price = at(self.past.prices[item.yes], when, stale)
            fair, error = fairs[item.yes]
            if price is None:
                left_out["那时没有价格（个）"] += 1
            elif not rules.PRICES[0] <= fair <= rules.PRICES[1]:
                continue
            elif not history.borne_out(price, fair):
                left_out["价格多半只有一边挂单，不能用（个）"] += 1
            else:
                later = at(self.past.prices[item.yes], when + LATER * 3600, stale)
                if item.yes not in after or not history.borne_out(later, after[item.yes][0]):
                    later = None
                out.append(
                    {**self._common(item), "hours": hours, "mid": price, "later": later, "fair": fair, "error": error}
                )
        return out

    def _look(self, item: Listing, hours: float) -> tuple[float, float] | None:
        """The price and the fitted one that a look at that moment would have found."""
        when = self.kickoff - hours * 3600
        middle, fair = at(self.past.prices[item.yes], when, STALE * 3600), self.fairs(when).get(item.yes)
        return (middle, fair[0]) if fair is not None and history.borne_out(middle, fair[0]) else None

    def _looks(self, item: Listing, hours: float, before: float) -> dict:
        """What the program had seen by then, when it looks every ``LOOK`` hours: the last
        time, and the first time it could have bid, which settles the side of the bids for
        good; and whether the price stood still from the last time until ``before``."""
        last = min(math.ceil(hours / LOOK) * LOOK, rules.HOURS[1])
        seen = self._look(item, last) or (None, None)
        if item.yes not in self.began:
            looks = (rules.HOURS[1] - n * LOOK for n in range(int(rules.HOURS[1] / LOOK)))
            self.began[item.yes] = next(filter(None, (self._look(item, h) for h in looks)), (None, None))
        first = self.began[item.yes]
        return {
            "seen_mid": seen[0], "seen_fair": seen[1], "first_mid": first[0], "first_fair": first[1],
            "stood": seen[0] is not None and self._stood(item, last, before),
        }  # fmt: skip

    def _stood(self, item: Listing, hours: float, until: float) -> bool:
        """Whether the price was the same all the way from a look until then."""
        points, start = self.past.prices[item.yes], self.kickoff - hours * 3600
        first, last = (bisect_right(points, (when, float("inf"))) for when in (start, until))
        return len({price for _, price in points[max(first - 1, 0) : last]}) == 1

    def trades(self, left_out: Counter) -> list[dict]:
        """Each trade as a bid that was hit: a purchase at p is, for the other side, a bid of
        1 - p on the other token."""
        sides = {t: (i, t == i.yes) for i in self.thin for t in (i.yes, i.no)}
        out = []
        for trade in self.past.trades:
            hours = (self.kickoff - trade["time"]) / 3600
            if trade["token"] not in sides or not rules.BIDS_END < hours <= rules.HOURS[1]:
                continue
            item, yes = sides[trade["token"]]
            held = "yes" if yes == (trade["side"] == "SELL") else "no"
            bid = trade["price"] if trade["side"] == "SELL" else 1 - trade["price"]
            if not rules.PRICES[0] <= bid <= rules.PRICES[1]:
                continue
            # What stood before the trade, which moves the price itself.
            before = (trade["time"] - 1) // 300 * 300
            fair = self.fairs(before).get(item.yes)
            middle = at(self.past.prices[item.yes], before, STALE * 3600)
            if fair is None or not history.borne_out(middle, fair[0]):
                left_out["成交时价格不全或只有一边挂单（笔）"] += 1
                continue
            row = self._common(item) | {"mid": middle, "fair": fair[0]} | self._looks(item, hours, before)
            if held == "no":
                turned = ("mid", "fair", "close", "paid", "seen_mid", "seen_fair", "first_mid", "first_fair")
                row |= {k: None if row[k] is None else 1 - row[k] for k in turned}
            row |= {"side": held, "hours": hours, "bid": bid, "size": trade["size"], "fee": item.fee.per_share(bid)}
            out.append(row)
        return out
