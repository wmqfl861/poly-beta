from __future__ import annotations

import market as M
import pytest
from polysoccer import rules
from polysoccer.contracts import read
from polysoccer.rules import Quote, decide

from polybeta.core import Book

FIRST = M.LISTINGS["first-to-score-home"]


def quote(mid: float, fair: float, half: float = 0.01, error: float = 0.01, size: float = 500.0) -> Quote:
    yes = M.book(FIRST.yes, mid - half, mid + half, size)
    return Quote(FIRST, yes, M.book(FIRST.no, 1 - mid - half, 1 - mid + half, size), fair, error)


def match_and_books(market: M.Market):
    (match,), _ = read(market.listed)
    return match, market.books([t for i in match.listings for t in (i.yes, i.no)])


# ----------------------------------------------------------------------- anchor
def test_the_match_is_read_from_its_main_markets_only():
    market = M.Market()
    market.shift = {"first-to-score-home": 0.2, "team-total-home-1pt5": -0.2, "spread-home-1pt5": 0.2}
    fitted = rules.anchor(*match_and_books(market))
    assert fitted.scores.home == pytest.approx(M.TRUE.home, abs=0.03)
    assert fitted.scores.away == pytest.approx(M.TRUE.away, abs=0.03)


def test_no_anchor_without_all_three_results():
    market = M.Market()
    market.half = {"draw": 0.05}  # ten cents wide
    assert rules.anchor(*match_and_books(market)) == "胜平负报价不全"


def test_no_anchor_without_two_totals():
    market = M.Market()
    market.half = {f"total-{n}pt5": 0.05 for n in range(9) if n != 2}
    assert rules.anchor(*match_and_books(market)) == "大小球报价不够"


def test_no_anchor_when_the_main_markets_contradict_each_other():
    market = M.Market()
    market.shift = {"total-1pt5": -0.12}
    assert rules.anchor(*match_and_books(market)) == "主盘互相对不上"


# ------------------------------------------------------------------------- bets
def test_nothing_to_do_when_the_book_is_tight():
    """Worth 50 at a bid of 49.5 or 49: less than a cent more."""
    assert decide(quote(0.50, 0.50, half=0.005), 10) is None
    assert decide(quote(0.50, 0.51), 10).price == 0.49  # 50.2, a cent and more above the bid


def test_bids_a_cent_below_what_a_share_is_worth():
    bet = decide(quote(0.50, 0.53, half=0.03), 10)
    assert (bet.side, bet.price, bet.queue) == ("yes", 0.48, 0)  # a tick above the best bid: nobody is ahead
    assert bet.value == pytest.approx(0.50 + rules.TRUST * 0.03)
    assert bet.shares * bet.price == pytest.approx(rules.STAKE)
    # One tick more would leave less than a cent, so it joins the 500 shares that are bid already.
    joined = decide(quote(0.50, 0.51), 10)
    assert (joined.price, joined.queue) == (0.49, 500)


def test_bids_for_no_when_yes_is_too_dear():
    bet = decide(quote(0.50, 0.47, half=0.03), 10)
    assert (bet.side, bet.price) == ("no", 0.48) and bet.value == pytest.approx(0.50 + rules.TRUST * 0.03)


def test_a_gap_no_real_book_has_is_left_alone():
    """The contract is misread, or somebody knows something."""
    assert decide(quote(0.50, 0.539, half=0.03), 10) and decide(quote(0.50, 0.541, half=0.03), 10) is None
    assert decide(quote(0.50, 0.459, half=0.03), 10) is None


def test_no_bids_once_line_ups_are_near():
    assert decide(quote(0.50, 0.53, half=0.03), rules.BIDS_END) is None


def test_leaves_long_shots_and_wide_or_one_sided_books_alone():
    assert decide(quote(0.04, 0.05, half=0.01), 10) is None
    assert decide(quote(0.50, 0.53, half=0.07), 10) is None
    one_sided = Book(FIRST.yes, (), ((0.40, 100.0),))
    assert decide(Quote(FIRST, one_sided, one_sided.other_side(FIRST.no), 0.38, 0.01), 10) is None


def test_never_crosses_the_offer():
    for half in (0.01, 0.02, 0.03, 0.05):
        for gap in (-0.04, -0.01, 0.0, 0.02, 0.04):
            asked = quote(0.50, 0.50 + gap, half=half)
            bet = decide(asked, 10)
            book = asked.yes if bet is None or bet.side == "yes" else asked.no
            assert bet is None or book.bid <= bet.price < book.ask


def test_exact_scores_are_not_bet_on():
    """The study leaves them out, so nothing is known about them."""
    score = next(i for i in M.LISTINGS.values() if i.contract.kind == "score")
    asked = quote(0.12, 0.13, half=0.03)
    assert decide(asked, 10) and decide(Quote(score, asked.yes, asked.no, asked.fair, asked.error), 10) is None
