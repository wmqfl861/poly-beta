"""Fetch NBA markets and order books from Polymarket's public, keyless APIs.

Two services are used, both read-only:

* Gamma (``gamma-api.polymarket.com``) lists markets. NBA markets carry tag
  745, and ``sports_market_types`` selects spreads, totals or team totals.
* CLOB (``clob.polymarket.com``) serves live order books, one token at a time
  or up to 500 tokens in one request.
* The data API (``data-api.polymarket.com``) serves what the price of a token
  was, minute by minute, one token a request. The CLOB served that until it
  retired its price history in December 2026 (it answers 410 since about
  2026-12-09 and points here).

Nothing here places orders or needs an account.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Sequence

from polybeta.core.payout import market_payouts

from .http import HttpError, JsonClient
from .orderbook import OrderBook
from .polymarket import KINDS

GAMMA_URL = "https://gamma-api.polymarket.com"
CLOB_URL = "https://clob.polymarket.com"
NBA_TAG_ID = 745
#: The documented ceiling of ``POST /books``.
MAX_BOOKS_PER_REQUEST = 500
#: Polymarket's price history, since the CLOB's was retired.
PRICES_URL = "https://data-api.polymarket.com/v2/prices-history"
#: Most tokens :meth:`PolymarketClient.price_history` takes in one call (each is
#: one request); the ceiling the retired ``POST /batch-prices-history`` had.
MAX_HISTORIES_PER_REQUEST = 20
#: Longest stretch the data API covers in one request.
MAX_PRICES_SPAN = timedelta(days=15)
#: Pages of one stretch followed before giving up; a page holds up to 10,000 points.
MAX_PRICE_PAGES = 20


def token_prices(
    http: JsonClient, token: str, start: datetime, end: datetime, *, bucket_seconds: int = 60
) -> list[tuple[datetime, float]]:
    """What one token was priced at from ``start`` to ``end``, both included, oldest first.

    A point a bucket of ``bucket_seconds``, dated by the bucket's start. The
    price is the middle of the token's order book: set against 80 two-sided
    books archived from 2026-12-09 on, the minute's price was within a quarter
    of a cent of the middle in 76 and never more than half a cent away; and of
    40 closes recorded from the CLOB's retired history, 34 came out the same
    from this one and none more than a cent apart (checked 2026-12-13). The
    exact ticks the service adds at the end of a stretch (``resolution_seconds``
    0) are left out, so that it stays a point a bucket as the CLOB's was: one
    of them read 1.0 a minute before a tip-off whose book stood at 0.455.
    """
    if start.tzinfo is None or end.tzinfo is None:
        raise ValueError("start and end must be timezone-aware")
    if end - start > MAX_PRICES_SPAN:
        raise ValueError(f"at most {MAX_PRICES_SPAN.days} days a request")
    params: dict[str, Any] = {
        "token_id": str(token),
        "start": int(start.timestamp()),
        "end": int(end.timestamp()) + 1,  # the service leaves the end out
        "bucket_seconds": bucket_seconds,
    }
    points: list[tuple[datetime, float]] = []
    for _ in range(MAX_PRICE_PAGES):
        answer = http.get(PRICES_URL, params)
        data = answer.get("data") if isinstance(answer, dict) else None
        if not isinstance(data, list):
            raise HttpError(
                f"data-api.polymarket.com returned {type(answer).__name__}, "
                "expected price histories"
            )
        for point in data:
            if not isinstance(point, dict):
                continue
            try:
                if not float(point.get("resolution_seconds") or 0) > 0:
                    continue
                moment = datetime.fromtimestamp(float(point["timestamp"]), timezone.utc)
                price = float(point["price"])
            except (KeyError, TypeError, ValueError, OverflowError, OSError):
                continue
            if start <= moment <= end and 0.0 <= price <= 1.0:
                points.append((moment, price))
        page = answer.get("pagination")
        cursor = (
            page.get("next_cursor") if isinstance(page, dict) and page.get("has_more") else None
        )
        if not cursor:
            return sorted(points)
        params = {**params, "cursor": cursor}
    raise HttpError(f"price history of {token} ran past {MAX_PRICE_PAGES} pages")


class Books(dict):
    """Order books by token id, and the books in the answer that could not be read."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        #: Token id -> why its book could not be read.
        self.unreadable: dict[str, str] = {}


class PolymarketClient:
    def __init__(
        self,
        http: JsonClient | None = None,
        *,
        page_size: int = 100,
        max_pages: int = 50,
        books_per_request: int = 250,
    ) -> None:
        if page_size < 1 or max_pages < 1:
            raise ValueError("page_size and max_pages must be positive")
        if not 1 <= books_per_request <= MAX_BOOKS_PER_REQUEST:
            raise ValueError(f"books_per_request must be 1 to {MAX_BOOKS_PER_REQUEST}")
        self.http = http if http is not None else JsonClient()
        self.page_size = page_size
        self.max_pages = max_pages
        self.books_per_request = books_per_request

    def open_nba_markets(self, market_types: Iterable[str] = tuple(KINDS)) -> list[dict[str, Any]]:
        """Raw market objects for every open NBA market of the given types.

        ``market_types`` are Gamma's ``sportsMarketType`` values. Each market
        is returned once, newest first within its type.
        """
        seen: set[str] = set()
        markets: list[dict[str, Any]] = []
        for market_type in market_types:
            for raw in self._pages(market_type):
                key = str(raw.get("slug") or raw.get("id"))
                if key not in seen:
                    seen.add(key)
                    markets.append(raw)
        return markets

    def _pages(self, market_type: str) -> Iterable[dict[str, Any]]:
        offset = 0
        seen: set[str] = set()
        for _ in range(self.max_pages):
            page = self.http.get(
                f"{GAMMA_URL}/markets",
                {
                    "tag_id": NBA_TAG_ID,
                    "sports_market_types": market_type,
                    "closed": "false",
                    "order": "id",
                    "ascending": "false",
                    "limit": self.page_size,
                    "offset": offset,
                },
            )
            if not isinstance(page, list):
                raise HttpError(f"Gamma returned {type(page).__name__}, expected a list of markets")
            # Stop on an empty page, not a short one: the server may cap the
            # page size below what was asked for. Also stop when a page brings
            # nothing new, which is what a server ignoring ``offset`` looks like.
            fresh = [
                raw
                for raw in page
                if isinstance(raw, dict) and str(raw.get("slug") or raw.get("id")) not in seen
            ]
            if not fresh:
                return
            seen.update(str(raw.get("slug") or raw.get("id")) for raw in fresh)
            yield from fresh
            offset += len(page)
        raise HttpError(
            f"more than {self.max_pages} pages of {market_type} markets; refusing to go on"
        )

    def book(self, token_id: str) -> OrderBook:
        """Live order book of one outcome token; empty if the token has none."""
        try:
            payload = self.http.get(f"{CLOB_URL}/book", {"token_id": token_id})
        except HttpError as exc:
            if exc.status == 404:
                return OrderBook(bids=(), asks=())
            raise
        if not isinstance(payload, dict):
            raise HttpError(f"CLOB returned {type(payload).__name__}, expected an order book")
        return OrderBook.from_clob(payload)

    def books(self, token_ids: Iterable[str]) -> Books:
        """Live order books of many tokens, fetched a batch at a time.

        A token the exchange has no book for is simply absent from the result.
        So is a book that cannot be read (a level priced outside 0 to 1, say),
        which ``Books.unreadable`` names: one bad book does not cost the rest.
        """
        wanted = list(dict.fromkeys(str(token) for token in token_ids))
        found = Books()
        for start in range(0, len(wanted), self.books_per_request):
            batch = wanted[start : start + self.books_per_request]
            payload = self.http.post(f"{CLOB_URL}/books", [{"token_id": token} for token in batch])
            if not isinstance(payload, list):
                raise HttpError(f"CLOB returned {type(payload).__name__}, expected a list of books")
            asked = set(batch)
            for entry in payload:
                token = str(entry.get("asset_id")) if isinstance(entry, dict) else None
                if token in asked:
                    try:
                        found[token] = OrderBook.from_clob(entry)
                    except (ValueError, TypeError, KeyError) as exc:
                        found.unreadable[token] = f"{type(exc).__name__}: {exc}"
        return found

    def price_history(
        self, token_ids: Sequence[str], start: datetime, end: datetime
    ) -> dict[str, list[tuple[datetime, float]]]:
        """What up to twenty tokens were priced at from ``start`` to ``end``, oldest first.

        A point a minute, whether or not the price moved, each the middle of
        the token's order book (:func:`token_prices`, one request a token). A
        book with one side empty is given a middle all the same, the missing
        side counted as 0 or 1; that number says nothing, and only someone who
        has seen the book can tell.

        A token with no price in that time is absent from the result.
        """
        wanted = list(dict.fromkeys(str(token) for token in token_ids))
        if len(wanted) > MAX_HISTORIES_PER_REQUEST:
            raise ValueError(f"at most {MAX_HISTORIES_PER_REQUEST} tokens a call")
        if start.tzinfo is None or end.tzinfo is None:
            raise ValueError("start and end must be timezone-aware")
        found: dict[str, list[tuple[datetime, float]]] = {}
        for token in wanted:
            points = token_prices(self.http, token, start, end)
            if points:
                found[token] = points
        return found

    def payouts(self, token_ids: Sequence[str]) -> dict[str, float]:
        """What a share of each token paid out: 1, 0, or 0.5 for a game that was called off.

        One request a token. A token whose market Polymarket has not resolved
        is absent from the result: a postponed game's stay open until it is played.
        """
        found: dict[str, float] = {}
        for token in dict.fromkeys(str(token) for token in token_ids):
            listed = self.http.get(
                f"{GAMMA_URL}/markets", {"clob_token_ids": token, "closed": "true"}
            )
            if not isinstance(listed, list):
                raise HttpError(
                    f"Gamma returned {type(listed).__name__}, expected a list of markets"
                )
            for raw in listed:
                if isinstance(raw, dict) and token in (paid := market_payouts(raw)):
                    found[token] = paid[token]
        return found
