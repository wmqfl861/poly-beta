from datetime import datetime, timedelta, timezone

import pytest
from fakes import FakeSource

from nbapoly import BlockedHost, HttpError, Level, OrderBook, Store, take_snapshot

#: Six hours before the Lakers-Thunder tip-off of the sample markets.
NOW = datetime(2026, 12, 6, 18, 0, tzinfo=timezone.utc)


def book(bid: float = 0.49, ask: float = 0.50) -> OrderBook:
    return OrderBook(bids=[Level(bid, 1_000)], asks=[Level(ask, 1_000)])


def test_upcoming_games_are_kept_with_both_books(spread_away, total):
    source = FakeSource(
        [spread_away, total],
        {"1001": book(), "1002": book(0.50, 0.51), "3001": book(0.51, 0.52), "3002": book()},
    )
    snap = take_snapshot(source, now=NOW)

    assert snap.taken_at == NOW
    # Suns-Rockets tips off at 20:30 UTC, Lakers-Thunder at 00:00: soonest first.
    assert [m.slug for m in snap.markets] == [
        "nba-phx-hou-2026-12-06-total-220pt5",
        "nba-lal-okc-2026-12-06-spread-away-2pt5",
    ]
    assert snap.games == ["nba-phx-hou-2026-12-06", "nba-lal-okc-2026-12-06"]
    assert set(snap.books) == {"1001", "1002", "3001", "3002"}
    assert snap.books["3001"].best_ask == 0.52
    assert snap.skipped == []


def test_a_book_that_cannot_be_read_leaves_its_outcome_without_one(tmp_path, spread_away):
    source = FakeSource(
        [spread_away], {"1001": book()}, unreadable={"1002": "ValueError: level price 1.5"}
    )
    with Store(tmp_path / "scan.sqlite") as store:
        snap = take_snapshot(source, now=NOW, store=store)
        assert store.counts()["books"] == 1
    assert set(snap.books) == {"1001"}
    (missing,) = snap.skipped
    assert missing.startswith("nba-lal-okc-2026-12-06-spread-away-2pt5: no book for ")
    label = missing.split("no book for ")[1]
    assert snap.unreadable == [
        f"nba-lal-okc-2026-12-06-spread-away-2pt5 {label}: ValueError: level price 1.5"
    ]


def test_games_under_way_or_too_far_ahead_are_left_out(spread_away, spread_home, total):
    # At 21:00 UTC Suns-Rockets has started; Spurs-Grizzlies is 53 hours away.
    source = FakeSource([spread_away, spread_home, total], {"1001": book(), "1002": book()})
    snap = take_snapshot(source, now=NOW + timedelta(hours=3))

    assert [m.game.slug for m in snap.markets] == ["nba-lal-okc-2026-12-06"]
    assert snap.skipped == ["nba-phx-hou-2026-12-06-total-220pt5: game has already started"]
    # One request covers the books of every kept market, and no others.
    assert source.book_requests == [["1001", "1002"]]


def test_window_can_be_widened_or_removed(spread_away, spread_home):
    books = {"1001": book(), "1002": book(), "2001": book(), "2002": book()}
    wide = take_snapshot(
        FakeSource([spread_away, spread_home], books), now=NOW, within=timedelta(days=3)
    )
    unlimited = take_snapshot(FakeSource([spread_away, spread_home], books), now=NOW, within=None)
    narrow = take_snapshot(
        FakeSource([spread_away, spread_home], books), now=NOW, within=timedelta(hours=2)
    )
    assert len(wide.markets) == len(unlimited.markets) == 2
    assert narrow.markets == []


def test_unusable_markets_are_skipped_with_a_reason(spread_away, total):
    moneyline = dict(spread_away, slug="nba-lal-okc-2026-12-06", sportsMarketType="moneyline")
    total["gameStartTime"] = None
    snap = take_snapshot(FakeSource([moneyline, total]), now=NOW)
    assert snap.markets == []
    assert len(snap.skipped) == 2
    assert "unsupported market type" in snap.skipped[0]
    assert snap.skipped[1] == "nba-phx-hou-2026-12-06-total-220pt5: no usable start time"


def test_market_without_a_book_is_kept_and_noted(total):
    source = FakeSource([total], {"3001": book()})
    snap = take_snapshot(source, now=NOW)
    assert [m.slug for m in snap.markets] == ["nba-phx-hou-2026-12-06-total-220pt5"]
    assert set(snap.books) == {"3001"}
    assert snap.skipped == ["nba-phx-hou-2026-12-06-total-220pt5: no book for 全场小 220.5"]


def test_failure_to_fetch_books_is_not_hidden(spread_away, total):
    blocked = BlockedHost("clob.polymarket.com is blocked by the network policy", status=403)
    with pytest.raises(BlockedHost):
        take_snapshot(FakeSource([spread_away, total], books_error=blocked), now=NOW)
    down = HttpError("clob.polymarket.com failed after 3 attempts: HTTP 502")
    with pytest.raises(HttpError, match="HTTP 502"):
        take_snapshot(FakeSource([spread_away, total], books_error=down), now=NOW)


def test_nothing_upcoming_asks_for_no_books(total):
    source = FakeSource([total])
    snap = take_snapshot(source, now=NOW + timedelta(days=1))
    assert snap.markets == [] and snap.books == {}
    assert source.book_requests == [[]]


def test_everything_fetched_is_archived(spread_away, total):
    source = FakeSource(
        [spread_away, total],
        {"1001": book(), "1002": book(), "3001": book(0.51, 0.52), "3002": book(0.48, 0.49)},
    )
    with Store(":memory:") as store:
        take_snapshot(source, now=NOW, store=store)
        assert store.counts() == {"markets": 2, "outcomes": 4, "books": 4}
        taken_at, archived = store.latest_book("3001")
        assert taken_at == NOW
        assert (archived.best_bid, archived.best_ask) == (0.51, 0.52)
        assert store.market_seen("nba-lal-okc-2026-12-06-spread-away-2pt5") == (NOW, NOW)


def test_now_must_carry_a_time_zone(total):
    with pytest.raises(ValueError):
        take_snapshot(FakeSource([total]), now=datetime(2026, 12, 6, 18, 0))
