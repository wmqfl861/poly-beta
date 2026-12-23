"""Prices of the past, from Polymarket's price history: what they mean and how far they reach.

Minute prices are kept for a week, five-minute ones for sixty days, half-hour ones for ninety
(all at least). Asked for a finer price than it still has, the service answers with nothing
rather than with an error.

A price is the middle of the book, with a missing side taken for 0 or 1: an offer at 40 cents
that nobody bids against reads 20 (checked against 950 books of 2026-12-23). A third of the
thin books are like that, and nothing in the history says which. What gives them away is that
they are far from the price the main markets ask for (``rules.FAR``): of all prices within
four cents of it, 97 in 100 came from a book with both sides, at most twelve cents apart.
Below 5 cents and above 95 that says nothing, since half an offer of 5 cents is close too.
"""

from __future__ import annotations

import statistics
from bisect import bisect_right
from collections.abc import Sequence
from datetime import datetime, timedelta

from . import rules
from .contracts import RESULTS, Contract
from .model import Fit, fit

REACH = ((60, timedelta(days=6)), (300, timedelta(days=58)))
COARSE = 1800
HALF_SPREAD = 0.01
"""Of the main markets, whose spreads the history does not tell."""
CLOSE_WINDOW = timedelta(minutes=30)
CLOSE_GAP = timedelta(minutes=1)
"""Prices of the last minute may already know that the match has begun."""

Points = Sequence[tuple[int, float]]


def bucket(start: datetime, now: datetime) -> int:
    """Seconds between prices, the finest there still is of that moment."""
    return next((seconds for seconds, reach in REACH if now - start < reach), COARSE)


def at(points: Points, when: float, stale: float) -> float | None:
    """The last price up to that moment, unless it is older than ``stale`` seconds."""
    place = bisect_right(points, (when, float("inf"))) - 1
    if place < 0 or when - points[place][0] > stale:
        return None
    return points[place][1]


def closing(points: Points, kickoff: datetime) -> float | None:
    """The middle of the last half hour's prices, the last one before that if it has none."""
    end, late = (kickoff - CLOSE_GAP).timestamp(), (kickoff - CLOSE_WINDOW).timestamp()
    before = [(t, p) for t, p in points if t <= end]
    last = [p for t, p in before if t >= late]
    if last:
        return statistics.median(last)
    return before[-1][1] if before else None


def borne_out(price: float | None, fair: float) -> bool:
    """Whether a past price was the middle of a real book, going by the fitted one."""
    low, high = rules.PRICES
    return price is not None and low <= fair <= high and abs(price - fair) <= rules.FAR


def fitted(main: Sequence[tuple[Contract, float | None]]) -> Fit | str:
    """The match that past prices of its main markets describe, or why there is none. One of
    the others that these contradict had only one side and is left out. Two of the three
    results will do: they say what the third is, and the history has holes."""
    low, high = rules.ANCHOR_RANGE
    used = [(c, p) for c, p in main if p is not None and low <= p <= high]
    if len({(c.kind, c.side) for c, _ in used if c.kind in RESULTS}) < 2:
        return "胜平负没有价格"
    while sum(c.kind == "over" for c, _ in used) >= rules.MIN_TOTALS:
        found = fit([c for c, _ in used], [p for _, p in used], [2 * HALF_SPREAD] * len(used))
        misses = abs(found.misses)
        if misses.max() <= rules.WORST_MISS:
            return found
        worst = int(misses.argmax())
        if used[worst][0].kind in RESULTS:
            return "主盘互相对不上"
        used.pop(worst)
    return "大小球价格不够"
