"""The shared Polymarket rules on their own: fees, books, payouts, reading, evidence."""

from __future__ import annotations

import json

import numpy as np
import pytest
import requests

from polybeta.core import FREE, SPORTS, Book, Client, Fee, Unavailable, market_payouts, score_payout
from polybeta.core import evidence


# ------------------------------------------------------------------------- fees
def test_fee_per_share():
    assert SPORTS.per_share(0.5) == pytest.approx(0.0125)
    assert SPORTS.cost(0.10) == pytest.approx(0.1045)
    assert SPORTS.per_share(0.0) == SPORTS.per_share(1.0) == 0
    assert Fee(0.05, 2).per_share(0.5) == pytest.approx(0.05 / 16)


@pytest.mark.parametrize(
    "market, fee",
    [
        ({"feesEnabled": True, "feeSchedule": {"rate": 0.03, "exponent": 1}}, Fee(0.03)),
        ({"feesEnabled": False, "feeSchedule": {"rate": 0.05}}, FREE),
        ({}, SPORTS),
        ({"feesEnabled": None, "feeSchedule": None}, SPORTS),
        ({"feeSchedule": {"rate": "x"}}, SPORTS),
        ({"feeSchedule": {"rate": 500}}, SPORTS),
        ({"feeSchedule": {"rate": 0}}, Fee(0.0)),
        ({"feeSchedule": '{"rate": 0.03, "exponent": 2}'}, Fee(0.03, 2.0)),
        ({"feeSchedule": "not json"}, SPORTS),
    ],
)
def test_fee_of_a_market(market, fee):
    assert Fee.of(market) == fee


# ------------------------------------------------------------------------- book
RAW = {
    "asset_id": "t",
    "tick_size": "0.01",
    "min_order_size": "5",
    "bids": [{"price": "0.40", "size": "50"}, {"price": "0.45", "size": "100"}],
    "asks": [
        {"price": "0.52", "size": "30"},
        {"price": "0.48", "size": "0"},
        {"price": "0.50", "size": "10"},
    ],
}


def test_book_sorts_and_drops_empty_levels():
    book = Book.parse(RAW)
    assert (book.bid, book.ask, book.mid, book.min_size) == (0.45, 0.50, 0.475, 5.0)
    assert book.spread == pytest.approx(0.05)
    assert book.bid_size_at(0.45) == 100 and book.bid_size_at(0.44) == 0


def test_one_sided_and_crossed_books_have_no_middle():
    assert Book.parse({"bids": RAW["bids"]}).mid is None
    assert Book.parse({"asks": RAW["asks"]}).mid is None
    assert Book("t", ((0.52, 1.0),), ((0.48, 1.0),)).mid is None
    assert Book.parse({}).spread is None


def test_buying_walks_the_book_and_counts_the_fee_in_the_budget():
    book = Book.parse(RAW)
    fill = book.buy(usd=10)
    assert fill.paid + fill.fee == pytest.approx(10)
    assert fill.worst == 0.52 and 0.51 < fill.cost < 0.54
    assert fill.paid == pytest.approx(10 * 0.50 + (fill.shares - 10) * 0.52)
    assert book.buy(usd=10, limit=0.51).shares == 10
    assert book.buy(usd=1000).shares == 40  # no more than is offered
    assert book.buy(usd=10, limit=0.49).shares == 0
    assert book.buy(usd=5, fee=FREE).shares == pytest.approx(10)


def test_the_other_side_of_a_book():
    other = Book.parse(RAW).other_side("u")
    assert (other.bid, other.ask) == (0.50, 0.55) and other.asks[0][1] == 100


# ---------------------------------------------------------------------- payouts
def _market(prices, closed=True, **more):
    return {
        "closed": closed,
        "clobTokenIds": json.dumps(["a", "b"]),
        "outcomePrices": json.dumps(prices),
        **more,
    }


def test_market_payouts():
    assert market_payouts(_market(["1", "0"])) == {"a": 1.0, "b": 0.0}
    assert market_payouts(_market(["0.5", "0.5"])) == {"a": 0.5, "b": 0.5}
    assert market_payouts(_market(["1", "0"], closed=False)) == {}
    assert market_payouts(_market(["0.9995", "0.0005"])) == {}
    assert market_payouts(_market(["0.62", "0.38"])) == {}
    last_price = _market(["0.62", "0.38"], umaResolutionStatus="resolved")
    assert market_payouts(last_price) == {"a": 0.62, "b": 0.38}
    assert market_payouts({"closed": True}) == {}
    # Half each is a price too: it waits while Polymarket says it has not resolved.
    for name in ("umaResolutionStatus", "resolutionStatus"):
        for status in ("active", "proposed", "disputed"):
            assert market_payouts(_market(["0.5", "0.5"], **{name: status})) == {}
        assert market_payouts(_market(["0.5", "0.5"], **{name: "resolved"})) == {"a": 0.5, "b": 0.5}
    for odd in (["NaN", "NaN"], ["1.5", "-0.5"], ["0", "0"], ["1", "1"]):
        assert market_payouts(_market(odd, resolutionStatus="resolved")) == {}
    assert market_payouts(_market(["1", "0"], positionIds='["p", "q"]'))["q"] == 0.0


@pytest.mark.parametrize(
    "args, kw, pays",
    [
        (("home", 2, 1), {}, 1),
        (("draw", 1, 1), {}, 1),
        (("btts", 3, 0), {}, 0),
        (("over", 2, 1), {"line": 2.5}, 1),
        (("over", 2, 1), {"line": 3}, 0.5),
        (("over", 2, 1), {"line": 2.75}, 0.75),
        (("team_over", 2, 1), {"side": "away", "line": 0.5}, 1),
        (("spread", 2, 1), {"side": "home", "line": -1.5}, 0),
        (("spread", 2, 1), {"side": "home", "line": -1}, 0.5),
        (("spread", 2, 1), {"side": "away", "line": 1.5}, 1),
    ],
)
def test_score_payout(args, kw, pays):
    assert score_payout(*args, **kw) == pays


def test_score_payout_refuses_nonsense():
    with pytest.raises(ValueError):
        score_payout("corners", 1, 1)
    with pytest.raises(ValueError):
        score_payout("over", 1, 1, line=2.3)


# ---------------------------------------------------------------------- reading
class Answer:
    def __init__(self, body, status=200):
        self.body, self.status_code = body, status

    def json(self):
        if isinstance(self.body, Exception):
            raise self.body
        return self.body


class Session:
    """Answers from a function of (method, url, params or body)."""

    def __init__(self, route):
        self.route, self.calls = route, []

    def get(self, url, params=None, timeout=None):
        return self._go("GET", url, params or {})

    def post(self, url, json=None, timeout=None):
        return self._go("POST", url, json)

    def _go(self, method, url, sent):
        self.calls.append((method, url, dict(sent) if isinstance(sent, dict) else sent))
        out = self.route(method, url, sent)
        if isinstance(out, Exception):
            raise out
        return out if isinstance(out, Answer) else Answer(out)


def client(route):
    return Client(Session(route), pause=0, sleep=lambda s: None)


def test_events_reads_both_kinds_to_the_last_page():
    def route(method, url, sent):
        if sent["version"] == "v1":
            return {"events": []}
        if "after_cursor" in sent:
            return {"events": [{"id": 2}]}
        return {"events": [{"id": 1}], "next_cursor": "x"}

    c = client(route)
    assert [e["id"] for e in c.events(series_id=9, closed="false")] == [1, 2]
    assert all(call[2]["series_id"] == 9 for call in c.session.calls)


def test_events_accepts_a_refusal_but_not_an_outage():
    def half(status):
        return lambda m, u, sent: Answer({}, status) if sent["version"] == "v2" else {"events": [{"id": 1}]}

    assert len(client(half(400)).events()) == 1
    for status in (503, 403):
        with pytest.raises(Unavailable):  # half the matches would seem to be gone
            client(half(status)).events()

    def breaks_off(method, url, sent):
        return Answer({}, 400) if "after_cursor" in sent else {"events": [{"id": 1}], "next_cursor": "x"}

    with pytest.raises(Unavailable):
        client(breaks_off).events()
    with pytest.raises(Unavailable):
        client(lambda *a: Answer({}, 400)).events()
    with pytest.raises(Unavailable):
        client(lambda *a: Answer({}, 503)).events()
    with pytest.raises(Unavailable):  # breaks off half way
        client(
            lambda m, u, s: Answer({}, 500) if "after_cursor" in s else {"events": [{"id": 1}], "next_cursor": "x"}
        ).events()
    with pytest.raises(Unavailable):
        client(lambda *a: {"error": "x"}).events()


def test_a_dropped_connection_is_tried_again():
    answers = [requests.ConnectionError(), Answer({}, 429), Answer([RAW])]
    c = client(lambda *a: answers.pop(0))
    assert c.books(["t"])["t"].ask == 0.50


def test_books_leaves_out_tokens_without_one():
    c = client(lambda m, u, body: [{**RAW, "asset_id": b["token_id"]} for b in body if b["token_id"] != "gone"])
    assert sorted(c.books(["a", "gone", "b", "a"])) == ["a", "b"]


def test_payouts_only_for_the_tokens_asked():
    c = client(lambda m, u, sent: [_market(["1", "0"])] if "a" in sent["clob_token_ids"] else [])
    assert c.payouts(["a", "zzz"]) == {"a": 1.0}


def _price(moment, price, seconds=60):
    return {"timestamp": moment, "price": price, "resolution_seconds": seconds}


def test_prices_leave_out_what_the_service_adds_at_the_end():
    # Asked after the match: the price of now, dated just before the end of the stretch.
    rows = [_price(40, 0.4), _price(10, "0.3"), _price(49, 0.41, 0), _price(50, 1.0, 0), _price(99, 0.9)]
    c = client(lambda *a: {"data": rows})
    assert c.prices("t", 5, 50) == [(10, 0.3), (40, 0.4)]
    sent = c.session.calls[0][2]
    assert (sent["token_id"], sent["start"], sent["end"], sent["bucket_seconds"]) == ("t", 5, 51, 60)


def test_prices_reads_every_page_and_long_stretches_in_parts():
    def route(method, url, sent):
        if "cursor" in sent:
            return {"data": [_price(20, 0.5)], "pagination": {"has_more": False}}
        return {"data": [_price(10, 0.4)], "pagination": {"has_more": True, "next_cursor": "x"}}

    assert client(route).prices("t", 5, 50) == [(10, 0.4), (20, 0.5)]
    long = client(lambda *a: {"data": []})
    long.prices("t", 0, 40 * 86400)
    asked = [(call[2]["start"], call[2]["end"]) for call in long.session.calls]
    assert asked == [(0, 1296000), (1296000, 2592000), (2592000, 3456001)]
    with pytest.raises(Unavailable):
        client(lambda *a: {"data": [], "pagination": {"has_more": True}}).prices("t", 5, 50)


def test_trades_go_back_to_the_moment_asked_or_fail():
    def trade(moment):
        return {"timestamp": moment, "token_id": "a", "price": 0.4, "size": 5, "side": "sell"}

    pages = {None: ([trade(50), trade(40)], "x"), "x": ([trade(30), trade(5)], "y")}

    def route(method, url, sent):
        rows, cursor = pages[sent.get("cursor")]
        return {"data": rows, "pagination": {"has_more": True, "next_cursor": cursor}}

    out = client(route).trades("c", 20)
    assert [t["time"] for t in out] == [30, 40, 50] and out[0]["side"] == "SELL"
    endless = client(
        lambda *a: {"data": [trade(50)], "pagination": {"has_more": True, "next_cursor": "x"}}
    )
    with pytest.raises(Unavailable):
        endless.trades("c", 20, max_pages=3)


# --------------------------------------------------------------------- evidence
def test_ratio_and_its_error_over_matches():
    rng = np.random.default_rng(1)
    draws = []
    for _ in range(300):
        match = np.repeat(rng.normal(0, 1, 50), 4)  # four bets that move together
        draws.append(evidence.mean(match, np.repeat(np.arange(50), 4)))
    spread = np.std([d.value for d in draws])
    assert np.mean([d.error for d in draws]) == pytest.approx(spread, rel=0.1)
    roi = evidence.ratio([1, -1, 3], [1, 1, 2], ["a", "b", "c"])
    assert roi.value == pytest.approx(0.75) and roi.groups == 3
    assert evidence.mean([], []).n == 0


def test_movement_finds_the_share_the_market_came_round_to():
    rng = np.random.default_rng(2)
    n = 4000
    then, gap = rng.uniform(0.3, 0.7, n), rng.normal(0, 0.03, n)
    noise = rng.normal(0, 0.02, n)
    for share in (0.0, 0.4):
        close = then + share * gap + noise
        found = evidence.movement(then + gap, then, then, close, np.arange(n) // 5)
        assert abs(found.value - share) < 3 * found.error and found.error < 0.02
    some = evidence.movement([0.6, np.nan], [0.5, 0.5], [0.5, 0.5], [0.55, 0.5], ["a", "b"])
    assert some.value == pytest.approx(0.5) and some.n == 1


def test_movement_is_not_fooled_by_what_was_off_in_the_first_reading():
    rng = np.random.default_rng(4)
    n = 6000
    truth, groups = rng.uniform(0.3, 0.7, n), np.arange(n) // 6
    first, second, close = (truth + rng.normal(0, 0.01, n) for _ in range(3))
    model = truth + rng.normal(0, 0.02, n)  # knows nothing the market does not
    assert evidence.movement(model, first, first, close, groups).value > 0.15  # the one reading: fooled
    found = evidence.movement(model, first, second, close, groups)
    assert abs(found.value) < 3 * found.error and found.error < 0.02


def _look(values, groups, when):
    values, groups = np.asarray(values, float), np.asarray(groups)
    return evidence.verdict(lambda keep: evidence.mean(values[keep], groups[keep]), groups, when)


def test_verdict_waits_for_a_checkpoint_and_then_stands():
    rng = np.random.default_rng(5)
    good = rng.normal(0.5, 1, 150)
    n = np.arange(150)
    assert _look(good[:99], n[:99], n[:99]).startswith("样本不够（99/100")
    assert _look(good[:100], n[:100], n[:100]) == "有优势（第 100 场时）"
    assert _look(-good[:100], n[:100], n[:100]) == "证明没用（第 100 场时）"
    # What comes in later changes nothing before the next checkpoint, whatever the row order.
    worse = np.concatenate([good[:100], np.full(50, -9.0)])
    mixed = rng.permutation(150)
    assert _look(worse[mixed], n[mixed], n[mixed]) == "有优势（第 100 场时）"
    level = np.tile([1.0, -1.0], 75)
    assert _look(level, n, n) == "看不出优势（看到第 100 场）"
    assert _look(np.concatenate([level, good + 1]), np.arange(300), np.arange(300)) == "有优势（第 200 场时）"


def test_the_first_look_that_crosses_settles_it():
    n = np.arange(200)
    rng = np.random.default_rng(6)
    values = np.concatenate([rng.normal(0.5, 1, 100), rng.normal(-3, 1, 100)])
    assert _look(values, n, n) == "有优势（第 100 场时）"


def test_rows_that_turn_up_after_a_look_do_not_change_it():
    rng = np.random.default_rng(7)
    n = np.arange(100)
    good = rng.normal(0.5, 1, 100)
    # A second contract of every match gets its close the day after, and it is a bad one.
    values, groups = np.concatenate([good, np.full(100, -9.0)]), np.concatenate([n, n])
    when = np.concatenate([n, n + 1000])
    assert _look(values, groups, when) == _look(good, n, n) == "有优势（第 100 场时）"
    # A match counts from its first row on: match 0 is among the first hundred of 101.
    values, groups = np.append(good, [good[0], -500.0]), np.append(n, [0, 100])
    assert _look(values, groups, np.append(n, [5000, 101])) == "有优势（第 100 场时）"


def test_verdict_counts_matches_not_bets():
    assert _look(np.ones(500), np.arange(500) // 10, np.arange(500)).startswith("样本不够（50/100")


def test_opening_the_report_after_every_match_keeps_the_error_rate():
    rng = np.random.default_rng(3)
    wins = runs = 0
    for _ in range(400):
        values = rng.normal(0, 1, 800)
        n = np.arange(800)
        said = {_look(values[:k], n[:k], n[:k]) for k in range(100, 801, 50)}
        wins += any(s.startswith("有优势") for s in said)
        runs += 1
    assert wins / runs < 0.045  # 2.5% and the luck of 400 runs
