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


def test_events_accepts_one_kind_being_refused_but_not_both():
    def half(method, url, sent):
        return Answer({}, 400) if sent["version"] == "v1" else {"events": [{"id": 1}]}

    assert len(client(half).events()) == 1
    with pytest.raises(Unavailable):
        client(lambda *a: Answer({}, 503)).events()
    with pytest.raises(Unavailable):  # breaks off half way, in both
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


def test_prices_are_cut_to_the_window():
    # The endpoint adds a point "now" after the window.
    rows = [{"timestamp": 30, "price": 0.4}, {"timestamp": 10, "price": "0.3"}, {"timestamp": 99, "price": 0.9}]
    assert client(lambda *a: {"data": rows}).prices("t", 5, 50) == [(10, 0.3), (30, 0.4)]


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
        found = evidence.movement(then + gap, then, then + share * gap + noise, np.arange(n) // 5)
        assert abs(found.value - share) < 3 * found.error and found.error < 0.02
    some = evidence.movement([0.6, np.nan], [0.5, 0.5], [0.55, 0.5], ["a", "b"])
    assert some.value == pytest.approx(0.5) and some.n == 1


def test_verdict_waits_for_a_checkpoint():
    make = lambda value, error, groups: evidence.Estimate(value, error, groups, groups)  # noqa: E731
    assert evidence.verdict(make(0.05, 0.001, 60)).startswith("样本不够")
    assert evidence.verdict(make(0.05, 0.01, 100)) == "有优势"
    assert evidence.verdict(make(0.02, 0.01, 100)) == "看不出优势"
    assert evidence.verdict(make(-0.05, 0.01, 250)) == "证明没用"


def test_four_looks_together_keep_the_error_rate():
    rng = np.random.default_rng(3)
    wins = 0
    runs = 4000
    for _ in range(runs):
        path = np.cumsum(rng.normal(0, 1, evidence.CHECKPOINTS[-1]))
        wins += any(path[c - 1] / np.sqrt(c) > evidence.Z for c in evidence.CHECKPOINTS)
    assert wins / runs < 0.025
