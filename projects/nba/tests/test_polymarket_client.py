from datetime import datetime, timedelta, timezone

import pytest
from fakes import FakeHttp
from samples import SUNS_ROCKETS_OVER_BOOK

from nbapoly import HttpError, PolymarketClient


def market(slug: str) -> dict:
    return {"id": slug, "slug": slug}


def gamma(pages_by_type: dict[str, list[list[dict]]]):
    """Serve each market type's pages in order of ``offset``; then empty pages."""

    def handler(url: str, params: dict):
        assert url == "https://gamma-api.polymarket.com/markets"
        start = 0
        for page in pages_by_type.get(params["sports_market_types"], []):
            if start == params["offset"]:
                return page
            start += len(page)
        return []

    return handler


def test_asks_for_open_nba_markets_of_each_type():
    http = FakeHttp(gamma({}))
    assert PolymarketClient(http).open_nba_markets() == []
    assert [params["sports_market_types"] for _, params in http.calls] == [
        "spreads",
        "totals",
        "team_totals",
    ]
    assert http.calls[0][1] == {
        "tag_id": 745,
        "sports_market_types": "spreads",
        "closed": "false",
        "order": "id",
        "ascending": "false",
        "limit": 100,
        "offset": 0,
    }


def test_follows_pages_until_one_comes_back_empty():
    # The server hands out 2 per page although 100 were asked for.
    http = FakeHttp(
        gamma({"spreads": [[market("a"), market("b")], [market("c"), market("d")], [market("e")]]})
    )
    found = PolymarketClient(http).open_nba_markets(["spreads"])
    assert [m["slug"] for m in found] == ["a", "b", "c", "d", "e"]
    assert [params["offset"] for _, params in http.calls] == [0, 2, 4, 5]


def test_each_market_is_returned_once():
    http = FakeHttp(
        gamma({"spreads": [[market("a"), market("b")]], "totals": [[market("b"), market("c")]]})
    )
    found = PolymarketClient(http).open_nba_markets(["spreads", "totals"])
    assert [m["slug"] for m in found] == ["a", "b", "c"]


def test_stops_when_the_server_ignores_the_offset():
    http = FakeHttp(lambda url, params: [market("a"), market("b")])
    found = PolymarketClient(http).open_nba_markets(["spreads"])
    assert [m["slug"] for m in found] == ["a", "b"]
    assert len(http.calls) == 2


def test_refuses_to_page_forever():
    counter = iter(range(10_000))
    http = FakeHttp(lambda url, params: [market(f"m{next(counter)}")])
    with pytest.raises(HttpError, match="more than 3 pages"):
        PolymarketClient(http, max_pages=3).open_nba_markets(["spreads"])
    assert len(http.calls) == 3


def test_answer_that_is_not_a_list_is_an_error():
    http = FakeHttp(lambda url, params: {"error": "bad request"})
    with pytest.raises(HttpError, match="expected a list"):
        PolymarketClient(http).open_nba_markets(["spreads"])


def test_book_is_fetched_by_token_and_parsed():
    http = FakeHttp(lambda url, params: SUNS_ROCKETS_OVER_BOOK)
    book = PolymarketClient(http).book("3001")
    assert http.calls == [("https://clob.polymarket.com/book", {"token_id": "3001"})]
    assert (book.best_bid, book.best_ask) == (0.51, 0.52)


def test_token_without_a_book_gives_an_empty_book():
    http = FakeHttp(lambda url, params: HttpError("clob answered HTTP 404", status=404))
    book = PolymarketClient(http).book("3001")
    assert book.best_bid is None and book.best_ask is None


def test_other_book_failures_are_not_hidden():
    http = FakeHttp(lambda url, params: HttpError("clob failed after 3 attempts: HTTP 502"))
    with pytest.raises(HttpError, match="502"):
        PolymarketClient(http).book("3001")
    with pytest.raises(HttpError, match="expected an order book"):
        PolymarketClient(FakeHttp(lambda url, params: [])).book("3001")


def clob_books(known: dict[str, dict]):
    """Serve ``POST /books``: one entry per known token, unknown ones left out."""

    def handler(url: str, body):
        assert url == "https://clob.polymarket.com/books"
        return [
            dict(known[item["token_id"]], asset_id=item["token_id"])
            for item in body
            if item["token_id"] in known
        ]

    return handler


def test_many_books_come_back_keyed_by_token():
    http = FakeHttp(clob_books({"3001": SUNS_ROCKETS_OVER_BOOK, "3002": {"bids": [], "asks": []}}))
    books = PolymarketClient(http).books(["3001", "3002", "no-such-token"])

    assert http.calls == [
        (
            "https://clob.polymarket.com/books",
            [{"token_id": "3001"}, {"token_id": "3002"}, {"token_id": "no-such-token"}],
        )
    ]
    assert set(books) == {"3001", "3002"}
    assert books["3001"].best_ask == 0.52
    assert books["3002"].best_ask is None


def test_books_are_asked_for_in_batches_without_repeats():
    known = {str(n): SUNS_ROCKETS_OVER_BOOK for n in range(7)}
    http = FakeHttp(clob_books(known))
    tokens = [str(n) for n in range(7)] + ["3", "3"]
    books = PolymarketClient(http, books_per_request=3).books(tokens)

    assert [[item["token_id"] for item in body] for _, body in http.calls] == [
        ["0", "1", "2"],
        ["3", "4", "5"],
        ["6"],
    ]
    assert set(books) == set(known)


def test_no_tokens_means_no_request():
    http = FakeHttp(clob_books({}))
    assert PolymarketClient(http).books([]) == {}
    assert http.calls == []


def test_books_answer_must_be_a_list_and_is_matched_to_what_was_asked():
    with pytest.raises(HttpError, match="expected a list of books"):
        PolymarketClient(FakeHttp(lambda url, body: {"error": "bad"})).books(["1"])
    # An entry for a token that was not asked for is ignored, as is junk.
    stray = FakeHttp(lambda url, body: [dict(SUNS_ROCKETS_OVER_BOOK, asset_id="999"), "junk"])
    assert PolymarketClient(stray).books(["1"]) == {}


def test_a_book_that_cannot_be_read_is_left_out_and_named():
    bad = dict(SUNS_ROCKETS_OVER_BOOK, asks=[{"price": "1.5", "size": "10"}])
    http = FakeHttp(
        clob_books({"3001": SUNS_ROCKETS_OVER_BOOK, "3002": bad, "3003": {"bids": [{}]}})
    )
    books = PolymarketClient(http).books(["3001", "3002", "3003"])
    assert set(books) == {"3001"} and books["3001"].best_ask == 0.52
    assert books.unreadable == {
        "3002": "ValueError: level price must be between 0 and 1, got 1.5",
        "3003": "KeyError: 'price'",
    }


def test_paging_and_batch_parameters_must_be_sensible():
    http = FakeHttp(lambda url, params: [])
    with pytest.raises(ValueError):
        PolymarketClient(http, page_size=0)
    with pytest.raises(ValueError):
        PolymarketClient(http, books_per_request=0)
    with pytest.raises(ValueError):
        PolymarketClient(http, books_per_request=501)


# --- price history ------------------------------------------------------------------

TIP = datetime(2026, 12, 6, 20, 30, tzinfo=timezone.utc)


def stamp(minutes_before_tip: float) -> int:
    return int((TIP - timedelta(minutes=minutes_before_tip)).timestamp())


def bucket(minutes_before_tip: float, price, seconds=60) -> dict:
    return {"timestamp": stamp(minutes_before_tip), "price": price, "resolution_seconds": seconds}


def answered(*points, more=None) -> dict:
    return {
        "data": list(points),
        "pagination": {"limit": 10000, "has_more": more is not None, "next_cursor": more},
    }


def test_price_history_is_asked_for_by_the_minute_a_token_at_a_time_in_time_order():
    by_token = {
        "3001": answered(bucket(3, 0.505), bucket(1, 0.515)),
        "3002": answered(bucket(2, 0.08)),
        "3003": answered(),
    }
    http = FakeHttp(lambda url, params: by_token[params["token_id"]])
    start = TIP - timedelta(minutes=15)
    found = PolymarketClient(http).price_history(["3001", "3002", "3003", "3001"], start, TIP)

    # The service leaves the end of the stretch out: one second more takes it in.
    assert http.calls == [
        (
            "https://data-api.polymarket.com/v2/prices-history",
            {
                "token_id": token,
                "start": int(start.timestamp()),
                "end": int(TIP.timestamp()) + 1,
                "bucket_seconds": 60,
            },
        )
        for token in ("3001", "3002", "3003")
    ]
    # A token with nothing in that stretch is absent, not empty.
    assert found == {
        "3001": [(TIP - timedelta(minutes=3), 0.505), (TIP - timedelta(minutes=1), 0.515)],
        "3002": [(TIP - timedelta(minutes=2), 0.08)],
    }


def test_price_history_drops_what_lies_outside_the_stretch_or_is_not_a_bucketed_price():
    answer = answered(
        bucket(20, 0.40),  # before the stretch
        bucket(-1, 0.60),  # after it
        bucket(5, 1.5),  # no price
        {"timestamp": "soon", "price": 0.5, "resolution_seconds": 60},
        {"price": 0.5, "resolution_seconds": 60},
        "junk",
        bucket(4, "0.52"),
        bucket(0.95, 1.0, seconds=0),  # an exact tick at the end of the stretch
        {"timestamp": stamp(0.9), "price": 0.5},
    )
    http = FakeHttp(lambda url, params: answer)
    found = PolymarketClient(http).price_history(["3001"], TIP - timedelta(minutes=15), TIP)
    assert found == {"3001": [(TIP - timedelta(minutes=4), 0.52)]}


def test_price_history_follows_the_pages_of_a_long_stretch():
    pages = {
        None: answered(bucket(6, 0.50), more="page-2"),
        "page-2": answered(bucket(5, 0.51), more="page-3"),
        "page-3": answered(bucket(4, 0.52)),
    }
    http = FakeHttp(lambda url, params: pages[params.get("cursor")])
    found = PolymarketClient(http).price_history(["3001"], TIP - timedelta(minutes=15), TIP)
    assert [params.get("cursor") for _, params in http.calls] == [None, "page-2", "page-3"]
    assert [price for _, price in found["3001"]] == [0.50, 0.51, 0.52]

    endless = FakeHttp(lambda url, params: answered(bucket(6, 0.50), more="again"))
    with pytest.raises(HttpError, match="pages"):
        PolymarketClient(endless).price_history(["3001"], TIP - timedelta(minutes=15), TIP)


def test_price_history_takes_twenty_tokens_at_most_and_aware_moments_only():
    http = FakeHttp(lambda url, params: answered())
    client = PolymarketClient(http)
    start = TIP - timedelta(minutes=15)
    assert client.price_history([], start, TIP) == {}
    with pytest.raises(ValueError, match="at most 20"):
        client.price_history([str(n) for n in range(21)], start, TIP)
    with pytest.raises(ValueError, match="timezone-aware"):
        client.price_history(["3001"], start.replace(tzinfo=None), TIP)
    with pytest.raises(ValueError, match="at most 15 days"):
        client.price_history(["3001"], TIP - timedelta(days=16), TIP)
    assert http.calls == []
    assert client.price_history([str(n) for n in range(20)], start, TIP) == {}
    assert len(http.calls) == 20


def test_price_history_answer_of_another_shape_is_an_error():
    for answer in ([], {"error": "bad request"}, {"data": {}}):
        http = FakeHttp(lambda url, params, answer=answer: answer)
        with pytest.raises(HttpError, match="expected price histories"):
            PolymarketClient(http).price_history(["3001"], TIP - timedelta(minutes=15), TIP)


def resolved(token: str, prices: str, **more) -> dict:
    """A closed market as Gamma lists it since its second version."""
    market = {"closed": True, "clobTokenIds": f'["{token}", "other"]', "outcomePrices": prices}
    return market | {"resolutionStatus": "resolved"} | more


def test_payouts_are_what_the_resolved_markets_paid():
    answers = {
        "off": [resolved("off", '["0.5", "0.5"]')],
        "won": [resolved("won", '["1", "0"]')],
        "put-off": [],  # still open: not among the closed ones
        "waiting": [resolved("waiting", '["0.9995", "0.0005"]', resolutionStatus="proposed")],
        "strange": [resolved("someone else's", '["1", "0"]'), None],
    }
    http = FakeHttp(lambda url, params: answers[params["clob_token_ids"]])
    assert PolymarketClient(http).payouts([*answers, "off"]) == {"off": 0.5, "won": 1.0}
    assert [params["clob_token_ids"] for _, params in http.calls] == list(answers)
    assert all(params["closed"] == "true" for _, params in http.calls)


def test_payouts_answer_of_another_shape_is_an_error():
    with pytest.raises(HttpError, match="expected a list of markets"):
        PolymarketClient(FakeHttp(lambda url, params: {"error": "x"})).payouts(["t"])
