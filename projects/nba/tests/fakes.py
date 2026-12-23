"""Stand-ins for the network, so no test ever leaves the machine."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import requests

from nbapoly import OrderBook
from nbapoly.espn import parse_injuries, parse_news, parse_scoreboard
from nbapoly.polymarket_client import Books


class FakeResponse:
    def __init__(self, status: int = 200, body: Any = None, headers: dict | None = None) -> None:
        self.status_code = status
        self._body = body
        self.headers = headers or {}

    def json(self) -> Any:
        if isinstance(self._body, ValueError):
            raise self._body
        return self._body


class FakeSession:
    """Answers each request with the next scripted response, or raises it."""

    def __init__(self, *script: Any) -> None:
        self.script = list(script)
        #: (method, url, keyword arguments) of every request made.
        self.calls: list[tuple[str, str, dict]] = []

    def request(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append((method, url, kwargs))
        step = self.script.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step


def tunnel_refused(status: int) -> requests.exceptions.ProxyError:
    """The error ``requests`` raises when the proxy will not open a connection."""
    return requests.exceptions.ProxyError(
        "HTTPSConnectionPool(host='example.test', port=443): Max retries exceeded with url: "
        "/book?token_id=1403 (Caused by ProxyError('Unable to connect to proxy', "
        f"OSError('Tunnel connection failed: {status} Forbidden')))"
    )


class FakeHttp:
    """A ``JsonClient`` stand-in: ``handler(url, params_or_body)`` gives the answer."""

    def __init__(self, handler) -> None:
        self.handler = handler
        #: (url, query parameters or JSON body) of every request made.
        self.calls: list[tuple[str, Any]] = []

    def get(self, url: str, params: dict | None = None) -> Any:
        return self._answer(url, dict(params or {}))

    def post(self, url: str, body: Any) -> Any:
        return self._answer(url, body)

    def _answer(self, url: str, sent: Any) -> Any:
        self.calls.append((url, sent))
        result = self.handler(url, sent)
        if isinstance(result, BaseException):
            raise result
        return result


class FakeSource:
    """A ``PolymarketClient`` stand-in holding markets and books in memory."""

    def __init__(
        self,
        markets: list[dict],
        books: dict[str, OrderBook] | None = None,
        *,
        books_error: BaseException | None = None,
        unreadable: dict[str, str] | None = None,
    ) -> None:
        self.markets = markets
        self.available = books or {}
        self.books_error = books_error
        #: Token id -> why the book the exchange sent for it could not be read.
        self.unreadable = unreadable or {}
        #: Token ids asked for, one list per ``books`` call.
        self.book_requests: list[list[str]] = []

    def open_nba_markets(self) -> list[dict]:
        return list(self.markets)

    def books(self, token_ids) -> Books:
        asked = list(token_ids)
        self.book_requests.append(asked)
        if self.books_error is not None:
            raise self.books_error
        found = Books({token: self.available[token] for token in asked if token in self.available})
        found.unreadable = {token: why for token, why in self.unreadable.items() if token in asked}
        return found


class FakePrices:
    """Polymarket's record of past prices: ``history`` gives each token its (moment, price) points.

    ``asked`` records the tokens and the stretch of every request, in order.
    """

    def __init__(
        self,
        history: dict[str, list[tuple[datetime, float]]] | None = None,
        *,
        error: BaseException | None = None,
        fail_after: int | None = None,
        paid: dict[str, float] | None = None,
    ) -> None:
        self.history = history or {}
        #: What each token's market paid out; one that is not here is not resolved.
        self.paid = paid or {}
        self.payouts_asked: list[list[str]] = []
        #: Token -> what asking for its payout raises.
        self.refused: dict[str, BaseException] = {}
        self.error = error
        #: With ``error``: how many requests are answered before it is raised.
        self.fail_after = fail_after
        self.asked: list[tuple[list[str], datetime, datetime]] = []

    def price_history(self, token_ids, start: datetime, end: datetime):
        if self.error is not None and len(self.asked) >= (self.fail_after or 0):
            self.asked.append((list(token_ids), start, end))
            raise self.error
        self.asked.append((list(token_ids), start, end))
        found = {}
        for token in token_ids:
            points = sorted(p for p in self.history.get(token, []) if start <= p[0] <= end)
            if points:
                found[token] = points
        return found

    def payouts(self, token_ids):
        self.payouts_asked.append(list(token_ids))
        if self.error is not None:
            raise self.error
        for token in token_ids:
            if token in self.refused:
                raise self.refused[token]
        return {token: self.paid[token] for token in token_ids if token in self.paid}


class FakeEspn:
    """An ``EspnClient`` stand-in: scoreboards by date, summaries by game id, one injury list.

    Holds payloads shaped like ESPN's and parses them the way the real client
    does. ``asked`` records every date and game id requested, in order.
    ``news_feeds`` maps a team code, or None for the league, to that feed's
    articles; ``news_asked`` records which feeds were requested.
    """

    def __init__(
        self,
        scoreboards: dict[str, list[dict]] | None = None,
        summaries: dict[str, dict] | None = None,
        injuries: dict | None = None,
        *,
        news: dict[str | None, list[dict]] | None = None,
        scoreboard_error: BaseException | None = None,
        injuries_error: BaseException | None = None,
        news_errors: dict[str | None, BaseException] | None = None,
    ) -> None:
        self.scoreboards = scoreboards or {}
        self.summaries = summaries or {}
        self.injury_list = injuries or {}
        self.news_feeds = news or {}
        self.scoreboard_error = scoreboard_error
        self.injuries_error = injuries_error
        self.news_errors = news_errors or {}
        self.asked: list[str] = []
        self.news_asked: list[str | None] = []

    def scoreboard(self, dates: str):
        self.asked.append(dates)
        if self.scoreboard_error is not None:
            raise self.scoreboard_error
        return parse_scoreboard({"events": self.scoreboards.get(dates, [])})

    def summary(self, espn_id: str) -> dict:
        self.asked.append(espn_id)
        return self.summaries[espn_id]

    def injuries(self):
        self.asked.append("injuries")
        if self.injuries_error is not None:
            raise self.injuries_error
        return parse_injuries(self.injury_list)

    def news(self, team: str | None = None):
        self.news_asked.append(team)
        if team in self.news_errors:
            raise self.news_errors[team]
        return parse_news({"articles": self.news_feeds.get(team, [])})
