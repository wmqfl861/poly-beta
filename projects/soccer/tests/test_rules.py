from __future__ import annotations

import market as M
import pytest
from polysoccer import rules
from polysoccer.contracts import read
from polysoccer.rules import Quote, decide

from polybeta.core import Book

BTTS = M.LISTINGS["btts"]


def quote(mid: float, fair: float, half: float = 0.01, error: float = 0.01, size: float = 500.0) -> Quote:
    yes = M.book(BTTS.yes, mid - half, mid + half, size)
    return Quote(BTTS, yes, M.book(BTTS.no, 1 - mid - half, 1 - mid + half, size), fair, error)


def match_and_books(market: M.Market):
    (match,), _ = read(market.listed)
    return match, market.books([t for i in match.listings for t in (i.yes, i.no)])


# ----------------------------------------------------------------------- anchor
def test_the_match_is_read_from_its_main_markets_only():
    market = M.Market()
    market.shift = {"btts": 0.2, "team-total-home-1pt5": -0.2, "spread-home-1pt5": 0.2}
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
def test_nothing_to_do_when_the_price_is_right():
    assert decide(quote(0.50, 0.50), 10) is None
    assert decide(quote(0.50, 0.525), 10) is None  # worth 50.9: not two cents above a bid of 49


def test_takes_an_offer_only_when_its_share_of_the_gap_pays_the_fee_and_more():
    # Offer at 51 cents plus 1.25 fee: a share must be worth 53.25 to leave a cent.
    assert decide(quote(0.50, 0.59), 10).style == "make"
    bet = decide(quote(0.50, 0.60), 10)
    assert (bet.style, bet.side, bet.price) == ("take", "yes", 0.51)
    assert bet.value == pytest.approx(0.535)
    assert bet.cost == pytest.approx(0.51 + 0.05 * 0.51 * 0.49)
    assert bet.shares * bet.cost == pytest.approx(rules.STAKE)


def test_buys_no_when_yes_is_too_dear():
    bet = decide(quote(0.50, 0.38), 10)
    assert (bet.style, bet.side, bet.price) == ("take", "no", 0.51)
    assert bet.value == pytest.approx(0.542)


def test_walks_up_only_while_it_still_pays():
    book = Book(BTTS.yes, ((0.49, 100.0),), ((0.51, 10.0), (0.52, 10.0), (0.53, 500.0)))
    bet = decide(Quote(BTTS, book, book.other_side(BTTS.no), 0.63, 0.01), 10)
    # Worth .5 + 35% of thirteen cents = 54.55: 52 costs 53.25 and leaves more than a cent, 53 does not.
    assert bet.price == 0.52 and bet.shares == pytest.approx(20)


def test_a_gap_inside_the_doubt_is_left_alone():
    assert decide(quote(0.50, 0.58, error=0.09), 10) is None


def test_rests_a_bid_when_the_offer_is_too_dear():
    bet = decide(quote(0.50, 0.56, half=0.03), 10)
    assert (bet.style, bet.side, bet.price, bet.cost) == ("make", "yes", 0.48, 0.48)
    assert bet.queue == 0  # one tick above the best bid, so nobody is ahead
    # Worth 51.05: two cents below that is 49, where 500 shares are bid already.
    joined = decide(quote(0.50, 0.53), 10)
    assert (joined.style, joined.price, joined.queue) == ("make", 0.49, 500)


def test_no_bids_once_line_ups_are_near():
    assert decide(quote(0.50, 0.56, half=0.03), rules.BIDS_END) is None
    assert decide(quote(0.50, 0.62), rules.BIDS_END).style == "take"


def test_leaves_long_shots_and_wide_or_one_sided_books_alone():
    assert decide(quote(0.03, 0.12, half=0.01), 10) is None
    assert decide(quote(0.50, 0.70, half=0.07), 10) is None
    one_sided = Book(BTTS.yes, (), ((0.40, 100.0),))
    assert decide(Quote(BTTS, one_sided, one_sided.other_side(BTTS.no), 0.6, 0.01), 10) is None


def test_too_little_on_offer_is_no_bet():
    bet = decide(quote(0.50, 0.60, size=3.0), 10)
    assert bet is None or bet.style == "make"
