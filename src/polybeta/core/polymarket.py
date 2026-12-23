"""Reading Polymarket: events, books, prices, trades and resolutions. Reads only.

One rule throughout: "could not read it" is an error, never an empty answer. An empty
list means that Polymarket has nothing, which is a different thing to act on.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import requests

from .book import Book
from .payout import market_payouts

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
DATA = "https://data-api.polymarket.com"
RETRY = frozenset({429, 500, 502, 503, 504})
REFUSALS = frozenset({400, 404, 422})


class Unavailable(RuntimeError):
    """Polymarket could not be read, or not to the end."""


class Refused(Unavailable):
    """It is up and has no answer to this one question: it does not take it, or the answer
    runs past every sensible number of pages. Asking for something else may well work."""


def _chunks(items: list[str], size: int) -> Iterable[list[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


class Client:
    def __init__(
        self,
        session: Any = None,
        *,
        pause: float = 0.1,
        tries: int = 4,
        timeout: float = 25.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.session = session or requests.Session()
        self.pause, self.tries, self.timeout, self.sleep = pause, tries, timeout, sleep
        self._turn, self._next = threading.Lock(), 0.0

    def _wait(self) -> None:
        """Questions leave ``pause`` seconds apart, however many threads ask them."""
        with self._turn:
            now = time.monotonic()
            at = max(now, self._next)
            self._next = at + self.pause
        if at > now:
            self.sleep(at - now)

    def _json(self, url: str, *, params: Any = None, body: Any = None, missing_ok: bool = False) -> Any:
        problem = ""
        for attempt in range(self.tries):
            if attempt:
                self.sleep(2.0**attempt)
            self._wait()
            try:
                if body is None:
                    answer = self.session.get(url, params=params, timeout=self.timeout)
                else:
                    answer = self.session.post(url, json=body, timeout=self.timeout)
            except requests.RequestException as error:
                problem = type(error).__name__
                continue
            if answer.status_code == 404 and missing_ok:
                return None
            if answer.status_code in RETRY:
                problem = f"HTTP {answer.status_code}"
                continue
            if answer.status_code in REFUSALS:
                raise Refused(f"{url}: HTTP {answer.status_code}")
            if answer.status_code != 200:
                raise Unavailable(f"{url}: HTTP {answer.status_code}")
            try:
                return answer.json()
            except ValueError as error:
                raise Unavailable(f"{url}: not JSON") from error
        raise Unavailable(f"{url}: {problem} ({self.tries} times)")

    # ------------------------------------------------------------------ Gamma
    def sports(self) -> list[dict]:
        """Every league with its code, series and tags."""
        return list(self._json(f"{GAMMA}/sports") or [])

    def events(self, *, max_pages: int = 60, **filters: Any) -> list[dict]:
        """Every event the filters match (``series_id``, ``tag_id``, ``closed`` ...).

        Gamma keeps its old and its new markets apart and answers for one kind at a time,
        so both are asked. A kind it refuses from the start is fine as long as the other
        answers in full; one that cannot be read, or that breaks off, is not, since its
        matches would seem to be gone."""
        found: dict[str, dict] = {}
        refused = []
        for version in ("v1", "v2"):
            params = {**filters, "limit": 100, "version": version}
            for _ in range(max_pages):
                try:
                    page = self._json(f"{GAMMA}/events/keyset", params=params)
                except Refused as error:
                    if "after_cursor" in params:
                        raise Unavailable(f"events ({version}) broke off: {error}") from error
                    refused.append(f"{version}: {error}")
                    break
                items, cursor = self._page(page)
                found.update((str(event.get("id")), event) for event in items)
                if not cursor or not items:
                    break
                params["after_cursor"] = cursor
            else:
                raise Unavailable(f"events ({version}): more than {max_pages} pages")
        if len(refused) == 2:
            raise Unavailable("events: " + "; ".join(refused))
        return list(found.values())

    @staticmethod
    def _page(page: Any) -> tuple[list[dict], str | None]:
        if isinstance(page, list):
            return page, None
        if not isinstance(page, Mapping):
            raise Unavailable("events: unknown shape")
        items = next((page[k] for k in ("events", "data", "items") if isinstance(page.get(k), list)), None)
        if items is None:
            raise Unavailable(f"events: unknown shape {sorted(page)[:6]}")
        cursor = page.get("next_cursor") or page.get("nextCursor") or page.get("after_cursor")
        return items, cursor or None

    def payouts(self, tokens: Iterable[str]) -> dict[str, float]:
        """Token to payout, for those whose market is resolved."""
        wanted = list(dict.fromkeys(str(t) for t in tokens))
        paid: dict[str, float] = {}
        for chunk in _chunks(wanted, 20):
            markets = self._json(
                f"{GAMMA}/markets", params={"clob_token_ids": chunk, "closed": "true", "limit": 100}
            )
            for market in markets or []:
                paid.update({t: p for t, p in market_payouts(market).items() if t in chunk})
        return paid

    # ------------------------------------------------------------------- CLOB
    def books(self, tokens: Iterable[str]) -> dict[str, Book]:
        """The books that exist; a token without one is left out."""
        out: dict[str, Book] = {}
        for chunk in _chunks(list(dict.fromkeys(str(t) for t in tokens)), 500):
            for raw in self._json(f"{CLOB}/books", body=[{"token_id": t} for t in chunk]) or []:
                book = Book.parse(raw)
                out[book.token] = book
        return out

    # --------------------------------------------------------------- Data API
    def prices(
        self, token: str, start: float, end: float, *, bucket: int = 60, max_pages: int = 20
    ) -> list[tuple[int, float]]:
        """(time, price) of a token from one moment to another, both included, oldest first:
        the middle of its book, a point a ``bucket`` of seconds.

        The service adds a few points of its own at the end (``resolution_seconds`` 0), dated
        inside the stretch asked for but holding the price of now: 1.0 a minute before a
        kickoff, once the match is over. They are left out."""
        out: dict[int, float] = {}
        # Fifteen days is the longest stretch it answers for.
        for begin in range(int(start), int(end) + 1, 15 * 86400):
            stop = min(begin + 15 * 86400, int(end) + 1)  # it leaves the end out
            params: dict[str, Any] = {
                "token_id": str(token), "start": begin, "end": stop, "bucket_seconds": int(bucket)
            }  # fmt: skip
            for _ in range(max_pages):
                page = self._json(f"{DATA}/v2/prices-history", params=params)
                rows = page.get("data") if isinstance(page, Mapping) else None
                if not isinstance(rows, list):
                    raise Unavailable("prices-history: unknown shape")
                for row in rows:
                    moment, price = row.get("timestamp"), row.get("price")
                    if moment is None or price is None or not float(row.get("resolution_seconds") or 0) > 0:
                        continue
                    if start <= int(moment) <= end:
                        out[int(moment)] = float(price)
                more = page.get("pagination") or {}
                if not more.get("has_more"):
                    break
                if not more.get("next_cursor"):
                    raise Unavailable("prices-history: more pages but no cursor")
                params["cursor"] = more["next_cursor"]
            else:
                raise Refused(f"prices-history: more than {max_pages} pages")
        return sorted(out.items())

    def trades(
        self, market: str, since: float, *, event: bool = False, size: int = 500, max_pages: int = 40
    ) -> list[dict]:
        """Every trade of a market since a moment, or of all markets of an event: ``time``,
        ``token``, ``price``, ``size``, ``side`` of whoever took the offer; oldest first.
        Raises when the pages run out before that moment."""
        out: list[dict] = []
        params: dict[str, Any] = {"event_id" if event else "condition": market, "limit": size}
        for _ in range(max_pages):
            page = self._json(f"{DATA}/v2/trades", params=params)
            rows = page.get("data") if isinstance(page, Mapping) else page
            if not isinstance(rows, list):
                raise Unavailable("trades: unknown shape")
            for row in rows:
                out.append(
                    {
                        "time": int(row.get("timestamp") or 0),
                        "token": str(row.get("token_id") or row.get("asset") or ""),
                        "price": float(row.get("price") or 0),
                        "size": float(row.get("size") or 0),
                        "side": str(row.get("side") or "").upper(),
                    }
                )
            more = (page.get("pagination") or {}) if isinstance(page, Mapping) else {}
            if not rows or not more.get("has_more") or out[-1]["time"] < since:
                return sorted((t for t in out if t["time"] >= since), key=lambda t: t["time"])
            if not more.get("next_cursor"):
                raise Unavailable("trades: more pages but no cursor")
            params["cursor"] = more["next_cursor"]
        raise Refused(f"trades: more than {max_pages} pages")
