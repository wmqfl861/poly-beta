"""The arithmetic of a review; ``test_cli.py`` runs one from an archive."""

from datetime import datetime, timedelta, timezone

import pytest

from nbapoly import Level, OrderBook
from nbapoly.review import (
    EDGES,
    MIN_GAMES,
    PRICED_SPREAD,
    Entry,
    Following,
    Review,
    SettledBet,
    bands,
    drift,
    priced,
)
from nbapoly.store import LoggedBet

T0 = datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc)
TIP = T0 + timedelta(hours=12)


def entry(game: str, *, fair: float, mid: float = 0.50, cost=None, close=None, won=None) -> Entry:
    return Entry(
        token_id=f"{game}-{fair}",
        game=game,
        kind="spread",
        label="Rockets -9.5",
        taken_at=T0,
        start=TIP,
        fair=fair,
        mid=mid,
        cost=cost,
        close=close,
        close_at=None if close is None else T0 + timedelta(hours=6),
        won=won,
    )


def test_a_book_has_a_price_while_its_two_sides_are_within_ten_cents():
    def book(bid: float | None, ask: float | None) -> OrderBook:
        return OrderBook(
            bids=[Level(bid, 100)] if bid is not None else [],
            asks=[Level(ask, 100)] if ask is not None else [],
        )

    assert PRICED_SPREAD == 0.10
    assert priced(book(0.49, 0.50)) and priced(book(0.40, 0.50))
    assert not priced(book(0.39, 0.50))
    # One side empty: Polymarket's record still gives such a book a middle, and it means nothing.
    assert not priced(book(None, 0.31)) and not priced(book(0.69, None))
    assert not priced(book(None, None))


def test_an_entry_knows_its_gap_and_its_move_when_they_can_be_known():
    priced = entry("g1", fair=0.56, cost=0.52, close=0.53)
    assert priced.gap == pytest.approx(0.04) and priced.move == pytest.approx(0.03)
    bare = entry("g1", fair=0.56)
    assert bare.gap is None and bare.move is None


def test_entries_are_banded_by_gap_and_judged_by_the_close_and_the_result():
    listed = [
        entry("g1", fair=0.50, cost=0.52, close=0.51, won=True),  # gap -2.0 points
        entry("g2", fair=0.50, cost=0.515, close=0.49, won=False),  # gap -1.5
        entry("g1", fair=0.60, cost=0.52),  # gap +8: no later look, game not played
        entry("g1", fair=0.52, cost=0.52, close=0.50),  # gap 0: on an edge, in the band above it
        entry("g3", fair=0.90),  # the book could not fill an order: no gap, left out
    ]
    found = bands(listed)
    assert [(band.low, band.high) for band in found] == list(zip([None, *EDGES], [*EDGES, None]))
    assert sum(band.entries for band in found) == 4
    by_low = {band.low: band for band in found}

    two = by_low[-0.03]
    assert (two.entries, two.games, two.closed, two.settled) == (2, 2, 2, 2)
    assert two.move == pytest.approx(0.0)  # one up a point, one down a point
    assert two.beat_close == pytest.approx(((0.51 - 0.52) + (0.49 - 0.515)) / 2)
    assert two.profit == pytest.approx(((1 - 0.52) + (0 - 0.515)) / 2)

    top = by_low[0.06]
    assert (top.entries, top.closed, top.settled) == (1, 0, 0)
    assert (top.move, top.beat_close, top.profit) == (None, None, None)

    on_edge = by_low[0.0]
    assert (on_edge.high, on_edge.entries) == (0.01, 1)
    # The price did not move; bought at 0.52, it stood two points under water at the close.
    assert on_edge.move == pytest.approx(0.0) and on_edge.beat_close == pytest.approx(-0.02)
    assert on_edge.settled == 0
    assert by_low[None].entries == 0


def half_way(games: int, repeats: int = 1, uneven: float = 0.0) -> list[Entry]:
    """Prices that go on to cover 0.4 of the distance to fair value.

    With ``uneven``, each game covers its own share of it, more or less than 0.4.
    """
    out = []
    for number in range(games):
        share = 0.4 + uneven * (-1) ** number * (1 + number % 3)
        for distance in (-0.04, -0.01, 0.02, 0.05):
            close = 0.50 + share * distance
            out += [entry(f"g{number}", fair=0.50 + distance, close=close)] * repeats
    return out


def test_drift_is_the_share_of_the_distance_to_fair_value_that_prices_covered():
    found = drift(half_way(6))
    assert found.slope == pytest.approx(0.4)
    assert found.error == pytest.approx(0.0, abs=1e-9)
    assert (found.games, found.entries) == (6, 24)


def test_drift_wants_enough_games_and_ignores_entries_without_a_close():
    assert drift(half_way(MIN_GAMES - 1)) is None
    assert drift(half_way(MIN_GAMES)) is not None
    unclosed = [entry(f"extra{number}", fair=0.60) for number in range(10)]
    assert drift(half_way(MIN_GAMES - 1) + unclosed) is None
    assert drift([]) is None


def test_meeting_the_same_outcomes_scan_after_scan_does_not_make_the_slope_surer():
    once, often = drift(half_way(8, uneven=0.05)), drift(half_way(8, repeats=10, uneven=0.05))
    assert 0.3 < once.slope < 0.5
    assert once.error > 0.01  # the games differ, which leaves real doubt
    assert often.slope == pytest.approx(once.slope)
    # Ten times the entries, the same eight games: the same error, not a third of it.
    assert often.error == pytest.approx(once.error)
    assert (often.games, often.entries) == (8, 320)


def following(game: str, gap: float, move: float, kind="total", hours: float = 0.0) -> Following:
    return Following(
        game=game,
        kind=kind,
        taken_at=T0 + timedelta(hours=hours),
        gap=gap,
        move=move,
        source="history",
    )


def test_following_is_counted_toward_where_the_sportsbook_stood():
    # The sportsbook had the total 2 points above Polymarket's, which then rose 1.5.
    assert following("g1", gap=2.0, move=1.5).followed == pytest.approx(1.5)
    # It had it 2 points below, and Polymarket's came down 1.5: followed just the same.
    assert following("g1", gap=-2.0, move=-1.5).followed == pytest.approx(1.5)
    assert following("g1", gap=-2.0, move=0.5).followed == pytest.approx(-0.5)  # went the other way


def test_the_lead_is_the_share_of_a_gap_that_polymarket_went_on_to_close():
    gaps = (-2.0, -0.5, 0.5, 1.0, 2.5)
    found = [
        following(f"g{number}", gap=gap, move=0.6 * gap + 0.1, hours=hour)
        for number in range(MIN_GAMES)
        for hour, gap in enumerate(gaps)
    ]
    # Spreads tell another story in the same games: Polymarket did not move at all.
    found += [following(f"g{number}", 1.0 + number, 0.0, "margin") for number in range(MIN_GAMES)]
    review = Review(scans=5, entries=[], bets=[], held=[], followings=found)
    total = review.lead("total")
    assert total.slope == pytest.approx(0.6) and total.error == pytest.approx(0.0, abs=1e-9)
    assert (total.games, total.entries) == (MIN_GAMES, MIN_GAMES * len(gaps))
    assert review.lead("margin").slope == pytest.approx(0.0)
    few = Review(scans=5, entries=[], bets=[], held=[], followings=found[: len(gaps) * 4])
    assert few.lead("total") is None  # four games
    assert Review(scans=0, entries=[], bets=[], held=[]).lead("total") is None


def logged(**changes) -> LoggedBet:
    fields = dict(
        token_id="tok", taken_at=T0, game="nba-phx-hou-2026-12-06", kind="spread",
        label="Rockets -19.5", model_prob=0.226, market_prob=0.125, final_prob=0.17,
        shares=150.0, stake=20.0, avg_price=0.13, cost_per_share=0.1333, taker_limit=0.14,
    )  # fmt: skip
    return LoggedBet(**{**fields, **changes})


def test_a_settled_bet_counts_its_profit_and_how_far_it_beat_the_close():
    open_bet = SettledBet(logged(), TIP)
    assert (open_bet.beat_close, open_bet.profit) == (None, None)
    won = SettledBet(logged(), TIP, close=0.225, close_at=TIP - timedelta(hours=1), won=True)
    assert won.beat_close == pytest.approx(0.225 - 0.1333)
    assert won.profit == pytest.approx(150.0 - 20.0)  # each share pays a dollar
    lost = SettledBet(logged(), TIP, close=0.10, won=False)
    assert lost.beat_close == pytest.approx(0.10 - 0.1333) and lost.profit == -20.0
