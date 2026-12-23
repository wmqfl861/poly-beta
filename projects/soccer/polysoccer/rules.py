"""When a disagreement between Polymarket's own markets is worth a paper bet.

Fixed on 2026-12-23, before the first record was made, and reported under
``polysoccer.VERSION``. Changing a number here means a new version and an empty sample.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

from polybeta.core import Book, Fee, Fill

from .contracts import Listing, Match
from .model import Fit, fit

HOURS = (0.25, 36.0)
"""Matches this close to kickoff are priced."""

# What the match is fitted to.
ANCHOR_SPREAD = 0.06
ANCHOR_RANGE = (0.03, 0.97)
MIN_TOTALS = 2
WORST_MISS = 0.03
"""Main markets that no single score distribution fits within three cents are being
updated one after the other, or misread: nothing is priced from them."""

TRUST = 0.35
"""How far the price is expected to come round to the fitted one; the rest of the gap is the
thin market's own knowledge. A guess between two readings of the 28 German matches recorded
before (team totals and both teams to score). From the first quote to kickoff the price made
up 52% of the gap, give or take 22, but that counts whatever was off in the first quote as
the model's doing. From the second quote on, half a day later as a rule, it was 21%, give or
take 20, which leaves out what the market had already come round to."""

TAKE_EDGE = 0.01
"""What must be left after the fee, per share, to take an offer."""
MAKE_EDGE = 0.02
"""What must be left to rest a bid: more, since bids are hit when the news is bad."""
SIGNAL = 1.0
"""The gap must be at least this many standard errors."""
PRICES = (0.05, 0.95)
MAX_SPREAD = 0.12
STAKE = 20.0
"""USDC per bet, fee included; the same for every bet, so that each counts the same."""
BIDS_END = 1.25
"""Hours before kickoff at which resting bids run out: line-ups come out after. The bids
are orders with an end time, so no scan has to come by at that moment."""


@dataclass(frozen=True)
class Quote:
    """One contract at one moment: its book on the yes side and the fitted price."""

    listing: Listing
    yes: Book
    no: Book
    fair: float
    error: float


@dataclass(frozen=True)
class Bet:
    quote: Quote
    side: str
    """``yes`` or ``no``."""
    style: str
    """``take`` or ``make``."""
    price: float
    """The highest price paid, or the bid."""
    shares: float
    cost: float
    """Per share, fee included."""
    value: float
    """What a share is taken to be worth."""
    queue: float = 0.0
    """Shares already bid at the same price."""


def runs_out(at: datetime, hours: float) -> datetime:
    """The end time a bid was given, from when it was made and how far off kickoff was."""
    return at + timedelta(hours=hours - BIDS_END)


def anchor(match: Match, books: dict[str, Book]) -> Fit | str:
    """The match its main markets describe, or why there is none."""
    contracts, mids, spreads = [], [], []
    for item in match.listings:
        book = books.get(item.yes)
        if not item.contract.anchors or book is None or book.mid is None or book.spread is None:
            continue
        if book.spread <= ANCHOR_SPREAD + 1e-9 and ANCHOR_RANGE[0] <= book.mid <= ANCHOR_RANGE[1]:
            contracts.append(item.contract)
            mids.append(book.mid)
            spreads.append(book.spread)
    results = {(c.kind, c.side) for c in contracts if c.kind != "over"}
    if len(results) < 3:
        return "胜平负报价不全"
    if len(contracts) - len(results) < MIN_TOTALS:
        return "大小球报价不够"
    fitted = fit(contracts, mids, spreads)
    if abs(fitted.misses).max() > WORST_MISS:
        return "主盘互相对不上"
    return fitted


def quotes(match: Match, books: dict[str, Book], fitted: Fit) -> list[Quote]:
    """The other markets of the match, each with its fitted price."""
    items = [i for i in match.listings if not i.contract.anchors and i.open and i.yes in books]
    if not items:
        return []
    fair, error = fitted.price([i.contract for i in items])
    return [
        Quote(item, books[item.yes], books.get(item.no) or books[item.yes].other_side(item.no), f, e)
        for item, f, e in zip(items, fair.tolist(), error.tolist(), strict=True)
    ]


def _highest(value: float, fee: Fee, tick: float) -> float:
    """The highest price on the tick that leaves TAKE_EDGE after the fee."""
    price = math.floor((value - TAKE_EDGE) / tick + 1e-9) * tick
    while price > 0 and value - fee.cost(price) < TAKE_EDGE - 1e-12:
        price -= tick
    return round(price, 6)


def _sides(quote: Quote) -> list[tuple[str, Book, float, float]]:
    """(side, its book, fitted price, middle price) of both sides."""
    middle = quote.yes.mid
    if middle is None:
        return []
    return [
        ("yes", quote.yes, quote.fair, middle),
        ("no", quote.no, 1.0 - quote.fair, 1.0 - middle),
    ]


def decide(quote: Quote, hours: float) -> Bet | None:
    """The bet on this contract now, if any. Never both sides, and an offer that can be
    taken comes before a bid that may wait for nothing."""
    spread = quote.yes.spread
    if spread is None or spread > MAX_SPREAD + 1e-9:
        return None
    for side, book, fair, middle in _sides(quote):
        gap = fair - middle
        if gap < SIGNAL * quote.error:
            continue
        value = middle + TRUST * gap
        limit = min(_highest(value, quote.listing.fee, book.tick), PRICES[1])
        if book.ask is not None and PRICES[0] <= book.ask <= limit + 1e-9:
            fill: Fill = book.buy(usd=STAKE, limit=limit, fee=quote.listing.fee)
            if fill.shares >= book.min_size and fill.worst is not None:
                return Bet(quote, side, "take", fill.worst, fill.shares, fill.cost, value)
        if hours <= BIDS_END or book.bid is None or book.ask is None:
            continue
        best = min(value - MAKE_EDGE, book.ask - book.tick, book.bid + book.tick)
        bid = round(math.floor(best / book.tick + 1e-9) * book.tick, 6)
        # Behind the best bid it would only be reached by a crash.
        if bid >= book.bid - 1e-9 and PRICES[0] <= bid <= PRICES[1]:
            shares = max(STAKE / bid, book.min_size)
            return Bet(quote, side, "make", bid, shares, bid, value, book.bid_size_at(bid))
    return None
