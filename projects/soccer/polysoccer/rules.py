"""When a disagreement between Polymarket's own markets is worth a paper bet.

Fixed on 2026-12-23, before the first record was made, and reported under
``polysoccer.VERSION``. Changing a number here means a new version and an empty sample.
The numbers come from ``poly soccer study`` on the 865 matches of 2026-10-22 to 12-22: the
first two thirds were used to pick them, the last third to see whether they hold.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

from polybeta.core import Book

from .contracts import RESULTS, Listing, Match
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

TRUST = 0.45
"""How far the price is expected to come round to the fitted one; the rest of the gap is the
thin market's own knowledge. Of the gap at the last look (they are three hours
apart), the close bore out 46%, give or take 7, for the bids that were hit in the first two
thirds of the matches, and 36%, give or take 13, in the last third. It is less close to
kickoff, but on gaps this small that makes less than a tenth of a cent."""

MAKE_EDGE = 0.01
"""How far below its worth a share is bid for: about a third of it goes to sellers who know
better. A cent is one step of the price. Half as much again made each bid that was hit
worth a third more, but there were half as many."""
FAR = 0.04
"""A gap that no book with both sides has been seen to have (3.2 cents was the widest of 448,
2026-12-23): the contract is misread, or somebody knows something."""

# Offers are not taken. Where the fitted price promised a cent or more after the fee, the
# close bore out 1.4 cents before the fee, and the fee is 0.9: nothing was left in the last third.

UNTRIED = ("score",)
"""Families that are priced and recorded but not bet on: the study leaves exact scores out."""
PRICES = (0.05, 0.95)
MAX_SPREAD = 0.12
STAKE = 20.0
"""USDC per bet; the same for every bet, so that each counts the same."""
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
    """A resting bid. Whoever sells to it pays the fee."""

    quote: Quote
    side: str
    """``yes`` or ``no``."""
    price: float
    shares: float
    value: float
    """What a share is taken to be worth."""
    queue: float
    """Shares already bid at the same price."""


def bets_on(family: str) -> bool:
    return family not in UNTRIED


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
    if len({(c.kind, c.side) for c in contracts if c.kind in RESULTS}) < 3:
        return "胜平负报价不全"
    if sum(c.kind == "over" for c in contracts) < MIN_TOTALS:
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


def decide(quote: Quote, hours: float) -> Bet | None:
    """The bid on this contract now, if any, on the side that the fitted price favours."""
    middle, spread = quote.yes.mid, quote.yes.spread
    if middle is None or spread is None or spread > MAX_SPREAD + 1e-9 or hours <= BIDS_END:
        return None
    if not bets_on(quote.listing.contract.family):
        return None
    gap = quote.fair - middle
    if abs(gap) > FAR:
        return None
    side, book = ("yes", quote.yes) if gap >= 0 else ("no", quote.no)
    if book.mid is None or book.bid is None or book.ask is None:
        return None
    value = book.mid + TRUST * abs(gap)
    best = min(value - MAKE_EDGE, book.ask - book.tick, book.bid + book.tick)
    bid = round(math.floor(best / book.tick + 1e-9) * book.tick, 6)
    # Behind the best bid it would only be reached by a crash.
    if bid < book.bid - 1e-9 or not PRICES[0] <= bid <= PRICES[1]:
        return None
    return Bet(quote, side, bid, max(STAKE / bid, book.min_size), value, book.bid_size_at(bid))
