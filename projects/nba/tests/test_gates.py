from datetime import datetime, timedelta, timezone

import pytest
from samples import SPREAD_AWAY, TOTAL

from nbapoly import Level, OrderBook, Store, parse_market
from nbapoly.gates import (
    MINIMUM_GAMES,
    EarlyLook,
    early_looks,
    gate0,
    gate0_markdown,
    listing_time,
)

LISTED = datetime(2026, 12, 5, 23, 10, tzinfo=timezone.utc)


def total_market(line: float, tokens: tuple[str, str], *, listed: datetime = LISTED) -> dict:
    slug_line = f"{int(line)}pt{int(round(line * 10)) % 10}"
    return {
        **TOTAL,
        "slug": f"nba-phx-hou-2026-12-06-total-{slug_line}",
        "line": line,
        "question": f"Suns vs. Rockets: O/U {line}",
        "clobTokenIds": f'["{tokens[0]}", "{tokens[1]}"]',
        "acceptingOrdersTimestamp": listed.isoformat().replace("+00:00", "Z"),
        "createdAt": (listed - timedelta(seconds=9)).isoformat().replace("+00:00", "Z"),
    }


def book(bid: float, ask: float, ask_size: float = 100.0) -> OrderBook:
    return OrderBook(bids=[Level(bid, 100.0)], asks=[Level(ask, ask_size)])


@pytest.fixture
def store():
    with Store(":memory:") as opened:
        yield opened


def record(store, raw, seen_at, books):
    store.record_market(parse_market(raw), raw, seen_at)
    for token, (bid, ask, size) in books.items():
        store.record_book(token, book(bid, ask, size), seen_at)


def test_listing_time_prefers_when_orders_were_first_taken():
    raw = total_market(220.5, ("1", "2"))
    assert listing_time(raw) == LISTED
    del raw["acceptingOrdersTimestamp"]
    assert listing_time(raw) == LISTED - timedelta(seconds=9)
    assert listing_time({"createdAt": "not a time"}) is None


def test_early_look_reads_the_line_closest_to_even_at_the_first_scan(store):
    scan = LISTED + timedelta(hours=1, minutes=40)
    record(
        store,
        total_market(219.5, ("a1", "a2")),
        scan,
        {"a1": (0.58, 0.60, 100), "a2": (0.40, 0.42, 100)},
    )
    record(
        store,
        total_market(221.5, ("b1", "b2")),
        scan,
        {"b1": (0.49, 0.50, 300), "b2": (0.50, 0.51, 30)},
    )
    later = scan + timedelta(hours=2)
    record(
        store,
        total_market(221.5, ("b1", "b2")),
        later,
        {"b1": (0.40, 0.60, 1), "b2": (0.40, 0.60, 1)},
    )

    looks, late = early_looks(store)
    assert late == []
    (look,) = looks
    assert (look.game, look.kind, look.line) == ("nba-phx-hou-2026-12-06", "total", 221.5)
    assert look.taken_at == scan and look.listed_at == LISTED
    assert (look.bid, look.ask) == (0.49, 0.50)
    assert look.depth == pytest.approx((150.0, 15.3))
    assert look.spread == pytest.approx(0.01)
    # 15.30 USD on the under side is less than one 20 USD bet.
    assert not look.buyable


def test_games_first_seen_more_than_three_hours_after_listing_are_left_out(store):
    seen = LISTED + timedelta(hours=3, minutes=1)
    record(
        store,
        total_market(221.5, ("b1", "b2")),
        seen,
        {"b1": (0.49, 0.50, 300), "b2": (0.50, 0.51, 300)},
    )
    looks, late = early_looks(store)
    assert looks == []
    assert [(item.game, item.kind, item.first_seen) for item in late] == [
        ("nba-phx-hou-2026-12-06", "total", seen)
    ]


def test_markets_listed_without_any_book_count_as_never_seen(store):
    raw = {**SPREAD_AWAY, "acceptingOrdersTimestamp": "2026-12-06T01:00:00Z"}
    store.record_market(parse_market(raw), raw, LISTED + timedelta(hours=2))
    looks, late = early_looks(store)
    assert looks == [] and [(item.kind, item.first_seen) for item in late] == [("spread", None)]


def look(i: int, *, buyable: bool, kind: str = "total") -> EarlyLook:
    taken = LISTED + timedelta(days=i)
    ask = 0.51 if buyable else 0.54
    return EarlyLook(
        f"g{i}", kind, taken - timedelta(hours=1), taken, 220.5, 0.49, ask, (100.0, 80.0)
    )


def test_gate_waits_for_sixty_games_then_judges_the_first_sixty():
    looks = [look(i, buyable=i % 4 != 0) for i in range(MINIMUM_GAMES - 1)]
    assert gate0(looks, "total").status == "waiting"

    looks = [look(i, buyable=i % 4 != 0) for i in range(MINIMUM_GAMES + 20)]
    result = gate0(looks, "total")
    assert (result.games, result.buyable, result.status) == (60, 45, "pass")
    assert result.share == pytest.approx(0.75)
    assert gate0(looks, "spread").status == "waiting"


def test_gate_fails_below_three_in_four():
    looks = [look(i, buyable=i % 4 not in (0, 1)) for i in range(MINIMUM_GAMES)]
    result = gate0(looks, "total")
    assert (result.buyable, result.status) == (30, "fail")
    assert result.spread[0] == pytest.approx(0.035)
    assert result.depth == pytest.approx(80.0)


def test_report_states_each_kind_and_the_recent_looks():
    looks = [look(i, buyable=True) for i in range(3)]
    text = gate0_markdown(looks, [], LISTED + timedelta(days=5))
    assert "| 总分 | 3 / 60 | 3 | 100% | 样本未满，未判定 | 2.0 美分" in text
    assert "| 让分 | 0 / 60 | 0 | — |" in text
    assert "最近 10 个早盘样本" in text and "| g2 | 总分 |" in text


# --- the question beside gate 0: does Polymarket trail the sportsbook? -------

from datetime import date  # noqa: E402

import numpy as np  # noqa: E402
from samples import SPREAD_HOME  # noqa: E402

from nbapoly.espn import BookLine  # noqa: E402
from nbapoly.gates import (  # noqa: E402
    LAG_ENDED,
    LagPoint,
    implied_shift,
    lag_fit,
    lag_markdown,
    lag_points,
)
from nbapoly.scoredist import ScoreModel  # noqa: E402
from nbapoly.store import Anchor  # noqa: E402

GAME = "nba-phx-hou-2026-12-06"
START = datetime(2026, 12, 6, 20, 30, tzinfo=timezone.utc)


def spread_market(tokens: tuple[str, str]) -> dict:
    return {
        **SPREAD_HOME,
        "slug": f"{GAME}-spread-home-2pt5",
        "question": "Spread: Rockets (-2.5)",
        "line": -2.5,
        "outcomes": '["Rockets", "Suns"]',
        "clobTokenIds": f'["{tokens[0]}", "{tokens[1]}"]',
        "gameStartTime": "2026-12-06 20:30:00+00",
        "acceptingOrdersTimestamp": LISTED.isoformat().replace("+00:00", "Z"),
    }


def test_a_price_becomes_points_the_way_a_scan_reads_it():
    home = parse_market(SPREAD_HOME)  # the home side giving 20.5
    model = ScoreModel(mu_home=120.25, mu_away=99.75)
    assert abs(implied_shift(model, home, 0.5, simulations=50_000)) < 0.6
    assert 2.0 < implied_shift(model, home, 0.6, simulations=50_000) < 5.0
    away = parse_market(SPREAD_AWAY)  # the away side giving 2.5
    level = ScoreModel(mu_home=110.0, mu_away=112.5)
    assert implied_shift(level, away, 0.6, simulations=50_000) < -2.0  # the home side does worse
    total = parse_market(TOTAL)
    even = ScoreModel(mu_home=110.25, mu_away=110.25)
    assert implied_shift(even, total, 0.4, simulations=50_000) < -2.0
    assert implied_shift(even, total, 0.999) is None


def test_the_early_gap_and_polymarkets_later_move(store):
    scan = LISTED + timedelta(hours=1)
    record(store, total_market(220.5, ("t1", "t2")), scan,
           {"t1": (0.44, 0.46, 100), "t2": (0.54, 0.56, 100)})  # fmt: skip
    record(store, spread_market(("s1", "s2")), scan,
           {"s1": (0.49, 0.51, 100), "s2": (0.49, 0.51, 100)})  # fmt: skip
    store.record_anchor(
        Anchor(GAME, scan, BookLine("DraftKings", -2.5, 220.5), 111.5, 109.0, 0.0, -2.8)
    )
    # by the close Polymarket has come all the way to the sportsbook's total
    store.record_closes({"t1": (0.5, START - timedelta(minutes=5)),
                         "s1": (0.5, START - timedelta(minutes=5))}, START, START)  # fmt: skip

    looks, _ = early_looks(store)
    (point,) = [p for p in lag_points(store, looks, simulations=50_000) if p.kind == "total"]
    assert point.game == GAME and point.day == date(2026, 12, 6)
    model, market = (
        ScoreModel(mu_home=111.5, mu_away=109.0),
        parse_market(total_market(220.5, ("t1", "t2"))),
    )
    early = implied_shift(model, market, 0.45, simulations=50_000)
    assert 2.0 < point.gap == -early  # the sportsbook expected about 3 points more
    closed = implied_shift(model, market, 0.5, simulations=50_000)
    assert abs(point.move - (closed - early)) < 0.3  # and Polymarket went most of the way
    assert point.move > 1.5


def own_anchor(at: datetime, mu_home: float, mu_away: float) -> Anchor:
    """Our own model's fair value, as the scans keep it since 2026-12-08."""
    line = BookLine("自建模型", mu_away - mu_home, mu_home + mu_away, p_home_cover=0.5, p_over=0.5)
    return Anchor(GAME, at, line, mu_home, mu_away, 0.0, 0.0)


def test_the_lag_question_reads_no_anchor_of_our_own_model(store):
    scan = LISTED + timedelta(hours=1)
    record(store, total_market(220.5, ("t1", "t2")), scan,
           {"t1": (0.44, 0.46, 100), "t2": (0.54, 0.56, 100)})  # fmt: skip
    record(store, spread_market(("s1", "s2")), scan,
           {"s1": (0.49, 0.51, 100), "s2": (0.49, 0.51, 100)})  # fmt: skip
    store.record_closes({"t1": (0.5, START - timedelta(minutes=5)),
                         "s1": (0.5, START - timedelta(minutes=5))}, START, START)  # fmt: skip
    # An early look anchored on our own model is no sportsbook line: left out. Gate 0
    # itself still has the look.
    store.record_anchor(own_anchor(scan, 111.5, 109.0))
    looks, _ = early_looks(store)
    assert {look.kind for look in looks} == {"spread", "total"}
    assert lag_points(store, looks, simulations=50_000) == []


def test_the_close_is_read_against_the_last_sportsbook_anchor(store):
    scan = LISTED + timedelta(hours=1)
    record(store, total_market(220.5, ("t1", "t2")), scan,
           {"t1": (0.44, 0.46, 100), "t2": (0.54, 0.56, 100)})  # fmt: skip
    record(store, spread_market(("s1", "s2")), scan,
           {"s1": (0.49, 0.51, 100), "s2": (0.49, 0.51, 100)})  # fmt: skip
    store.record_anchor(
        Anchor(GAME, scan, BookLine("DraftKings", -2.5, 220.5), 111.5, 109.0, 0.0, -2.8)
    )
    store.record_closes({"t1": (0.5, START - timedelta(minutes=5)),
                         "s1": (0.5, START - timedelta(minutes=5))}, START, START)  # fmt: skip
    looks, _ = early_looks(store)
    before = lag_points(store, looks, simulations=50_000)
    # A later scan anchored on our own model changes nothing: the close is read against
    # the last sportsbook anchor, as before it.
    store.record_anchor(own_anchor(scan + timedelta(hours=2), 116.0, 100.0))
    assert lag_points(store, looks, simulations=50_000) == before and len(before) == 2


def test_the_lag_table_says_the_question_takes_no_more_games():
    text = lag_markdown([])
    table, ended = text.rsplit("\n\n", 1)
    assert ended == LAG_ENDED == "2026-12-08 起不读博彩公司盘口，这个问题不再累计。"
    assert table.splitlines()[-1] == "| 总分 | 0 | — | — | — | 样本太少 |"


def lag_sample(n: int, slope: float, *, noise: float = 0.5, seed: int = 1) -> list[LagPoint]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        gap = float(rng.normal(0.0, 1.5))
        day = date(2026, 12, 7) + timedelta(days=i // 4)
        out.append(LagPoint(f"g{i:03d}", "spread", day, gap, slope * gap + rng.normal(0.0, noise)))
    return out


def test_the_lag_question_is_answered_at_100_games_and_at_200_if_still_open():
    assert lag_fit(lag_sample(50, 0.9), "spread").verdict == "样本未满，未下结论"
    assert lag_fit(lag_sample(50, 0.9), "total") is None
    trailing = lag_fit(lag_sample(150, 0.9), "spread")
    assert trailing.games == 100 and trailing.days == 25
    assert abs(trailing.slope - 0.9) < 0.1 and trailing.verdict.startswith("慢半拍")
    assert lag_fit(lag_sample(150, 0.0), "spread").verdict == "不是简单的慢半拍"
    murky = lag_sample(250, 0.45, noise=6.0, seed=3)
    first = lag_fit(murky[:150], "spread")
    assert first.games == 100 and first.verdict == "没有定论，样本加到 200 场再看一次"
    assert lag_fit(murky, "spread").games == 200
    assert "斜率" in lag_markdown(lag_sample(150, 0.9))
