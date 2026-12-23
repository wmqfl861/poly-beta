"""Fill the archive with what happened: results, box scores, sportsbook lines, closing prices."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Any, Callable, Iterable, Iterator, Protocol, Sequence

from .espn import PLAY_IN, PLAYOFFS, REGULAR_SEASON, EspnGame, parse_box, parse_summary_line
from .http import BlockedHost, HttpError
from .polymarket import Market
from .polymarket_client import MAX_HISTORIES_PER_REQUEST
from .store import Store


class GameSource(Protocol):
    """What ingestion needs from ESPN; ``EspnClient`` provides it."""

    def scoreboard(self, dates: str) -> tuple[list[EspnGame], list[str]]: ...

    def summary(self, espn_id: str) -> dict[str, Any]: ...


class PriceSource(Protocol):
    """What closing prices and payouts are read from; ``PolymarketClient`` provides it."""

    def price_history(
        self, token_ids: Sequence[str], start: datetime, end: datetime
    ) -> dict[str, list[tuple[datetime, float]]]: ...

    def payouts(self, token_ids: Sequence[str]) -> dict[str, float]: ...


#: Season types worth keeping. Preseason games say little about real form.
KEPT_SEASON_TYPES = (REGULAR_SEASON, PLAYOFFS, PLAY_IN)

#: The closing price is read from the prices on record between these two
#: distances before the scheduled tip-off; the ball goes up some ten minutes
#: after that, so all of them are from before the game.
#:
#: Not from the last minute: that is when the books are emptied, and the
#: middle of an emptying book is no price. Over the 1,111 markets of twelve
#: games (2026-11-29 to 12-05), 1.3% of those that ever traded stood more
#: than 2 cents from their level of a quarter of an hour before when read
#: between two minutes and one minute before the scheduled start, which is
#: no more than at any time in the ten minutes before; read in the last
#: minute, 8.8% did, most of them by more than 5 cents.
CLOSE_FROM = timedelta(minutes=10)
CLOSE_UNTIL = timedelta(minutes=1)
#: How long after tip-off a close is first asked for: the record runs a
#: minute or so behind.
CLOSE_SETTLED = timedelta(minutes=10)
#: A market with no price in those minutes is asked about again until this long
#: after tip-off, and only then put on record as having none: an empty answer
#: soon after a game may be the record not filled in yet (the data API still
#: gives the minute prices of games of days before).
CLOSE_FINAL = timedelta(hours=24)
#: How many calls for closes the scheduled ``ingest`` has out at once, each
#: worker with a client of its own. One at a time, at 0.3 to 0.6 seconds a
#: token, the 94 markets of 2026-12-14 01:49 UTC took some 40 seconds, all of
#: it before that scan's snapshot. Asked for the 370 markets of three tip-off
#: hours of 2026-12-06 both ways (on 2026-12-14, every answer from the service
#: itself, not its cache), four at a time gave the same 740 closes in 35
#: seconds instead of 121, and no call was turned away. One turned away for
#: coming too fast (HTTP 429) is tried again after the pause the service asks
#: for (``JsonClient``).
CLOSE_WORKERS = 4
#: How long after its start a game without a final score is taken for one that may never get
#: one: Polymarket is then asked, at every run, whether it has resolved the markets bet on.
PAYOUT_AFTER = timedelta(hours=24)


def season_months(season: int) -> list[str]:
    """Months (``YYYYMM``) an NBA season spans: October to June.

    ``season`` is the year the season ends in, as ESPN counts: 2027 is 2026-27.
    """
    return [f"{season - 1}{month:02d}" for month in (10, 11, 12)] + [
        f"{season}{month:02d}" for month in range(1, 7)
    ]


def ingest_scoreboards(
    client: GameSource,
    store: Store,
    dates: Iterable[str],
    *,
    now: datetime | None = None,
    pause: float = 0.5,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[int, list[str]]:
    """Record every regular-season and playoff game on the given scoreboards.

    ``dates`` are months (``YYYYMM``) or days (``YYYYMMDD``). Returns how many
    games were recorded and why any event was skipped.
    """
    recorded = 0
    skipped: list[str] = []
    for index, date in enumerate(dates):
        if index:
            sleep(pause)
        games, problems = client.scoreboard(date)
        skipped.extend(problems)
        seen_at = now if now is not None else datetime.now(timezone.utc)
        for game in games:
            if game.season_type in KEPT_SEASON_TYPES:
                store.record_game(game, seen_at)
                recorded += 1
    return recorded, skipped


def ingest_summaries(
    client: GameSource,
    store: Store,
    espn_ids: Iterable[str],
    *,
    pause: float = 0.3,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[int, list[str]]:
    """Record the box score, and the sportsbook line if ESPN still has it, of each game.

    One request per game, with a pause in between to stay a light user of a
    free service. A game whose summary cannot be fetched is skipped, and asked
    for again next time. Returns how many games were recorded and what went
    wrong with the others.
    """
    recorded = 0
    problems: list[str] = []
    for index, espn_id in enumerate(espn_ids):
        if index:
            sleep(pause)
        try:
            payload = client.summary(espn_id)
        except BlockedHost:
            raise
        except HttpError as exc:  # asked for again at the next run
            problems.append(f"{espn_id}: {exc}")
            continue
        try:
            teams, players = parse_box(payload)
        except ValueError as exc:
            problems.append(f"{espn_id}: {exc}")
            continue
        store.record_box(espn_id, teams, players)
        line = parse_summary_line(payload)
        if line is not None:
            store.record_line(espn_id, line)
        recorded += 1
    return recorded, problems


def ingest_closes(
    client: PriceSource,
    store: Store,
    *,
    now: datetime | None = None,
    pause: float = 0.1,
    sleep: Callable[[float], None] = time.sleep,
    workers: int = 1,
    new_client: Callable[[], PriceSource] | None = None,
) -> tuple[int, int]:
    """Record the closing price of every archived market whose game has tipped off.

    The close is the median of the prices Polymarket has on record from ten
    minutes to one minute before the scheduled tip-off, a price being the
    middle of the book (``PolymarketClient.price_history``); it is dated by
    the last of them. The median, so that one stray minute in a thin book
    does not become the close. It is asked for once a market, of its first
    outcome; the other outcome's book is the same book seen from the other
    side (all 6,883 pairs archived on 2026-12-06 were), so its close is one
    minus the first's. A market with no price in that stretch is asked about
    again at later runs until :data:`CLOSE_FINAL` after tip-off; then it is
    recorded as having none and is not asked about again.

    Markets are asked about twenty to a call, with a pause in between; the
    data API answers one token a request (``PolymarketClient.price_history``).
    With ``workers`` above one, that many calls are out at once, each worker
    with a client from ``new_client`` (all sharing ``client`` without it) and
    pausing between its own calls. The answers are put on record in the order
    the calls would be made one at a time, so the archive ends up the same.
    When a call fails, the calls not yet made are dropped, the answers already
    in are put on record all the same, and the failure is raised.
    Returns how many markets were asked about and how many of them had a close.
    """
    now = now if now is not None else datetime.now(timezone.utc)
    waiting: dict[datetime, list[Market]] = {}
    for market in store.markets_awaiting_close(now - CLOSE_SETTLED):
        if market.start is not None:
            waiting.setdefault(market.start, []).append(market)
    calls = [
        (start, markets[index : index + MAX_HISTORIES_PER_REQUEST])
        for start, markets in waiting.items()
        for index in range(0, len(markets), MAX_HISTORIES_PER_REQUEST)
    ]
    asked = found = 0
    for start, batch, history in _answers(client, calls, pause, sleep, workers, new_client):
        closes: dict[str, tuple[float, datetime] | None] = {}
        opened, shut = start - CLOSE_FROM, start - CLOSE_UNTIL
        for market in batch:
            first, second = market.outcomes
            points = [
                (at, price) for at, price in history.get(first.token_id, ()) if opened <= at <= shut
            ]
            if not points:
                if now - start >= CLOSE_FINAL:
                    closes[first.token_id] = closes[second.token_id] = None
                continue  # within a day of tip-off: asked again next time
            at = max(at for at, _ in points)
            price = round(median(price for _, price in points), 6)
            closes[first.token_id] = (price, at)
            closes[second.token_id] = (round(1.0 - price, 6), at)
            found += 1
        store.record_closes(closes, start, now)
        asked += len(batch)
    return asked, found


def ingest_payouts(client: PriceSource, store: Store, *, now: datetime) -> tuple[int, int]:
    """Record what Polymarket paid on the paper bets whose game never got a final score.

    A game that is called off is resolved 50-50, and one put off keeps its
    markets open until it is played, so an answer settles a bet for good. Bets
    with a final score are settled by it and not asked about. Each answer is
    put on record as it comes; a token the service refuses does not cost the
    others, and the failure is raised at the end.
    Returns how many tokens were asked about and how many of them had been paid.
    """
    from .ledger import unscored

    waiting = unscored(store, now - PAYOUT_AFTER)
    found = 0
    failure: HttpError | None = None
    for token in waiting:
        try:
            paid = client.payouts([token])
        except BlockedHost:
            raise
        except HttpError as exc:
            failure = failure or exc
            if exc.status is None:  # the service is down, not this one token refused
                break
            continue
        store.record_payouts(paid, now)
        found += len(paid)
    if failure is not None:
        raise failure
    return len(waiting), found


_Call = tuple[datetime, list[Market]]
_History = dict[str, list[tuple[datetime, float]]]


def _ask(client: PriceSource, start: datetime, batch: list[Market]) -> _History:
    """The prices on record of the first outcomes of ``batch``, in the minutes that make a close."""
    tokens = [market.outcomes[0].token_id for market in batch]
    return client.price_history(tokens, start - CLOSE_FROM, start - CLOSE_UNTIL)


def _answers(
    client: PriceSource,
    calls: Sequence[_Call],
    pause: float,
    sleep: Callable[[float], None],
    workers: int,
    new_client: Callable[[], PriceSource] | None,
) -> Iterator[tuple[datetime, list[Market], _History]]:
    """Each call with its answer, in the order of ``calls``: see :func:`ingest_closes`."""
    if workers <= 1 or len(calls) <= 1:
        for number, (start, batch) in enumerate(calls):
            if number:
                sleep(pause)
            yield start, batch, _ask(client, start, batch)
        return

    local = threading.local()

    def ask(start: datetime, batch: list[Market]) -> _History:
        if not hasattr(local, "client"):  # the worker's first call
            local.client = new_client() if new_client is not None else client
        else:
            sleep(pause)
        return _ask(local.client, start, batch)

    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="closes")
    try:
        futures = [pool.submit(ask, start, batch) for start, batch in calls]
        failure: Exception | None = None
        for (start, batch), future in zip(calls, futures):
            if future.cancelled():
                continue
            try:
                history = future.result()
            except Exception as exc:
                if failure is None:
                    failure = exc
                    for later in futures:
                        later.cancel()
                continue
            yield start, batch, history
        if failure is not None:
            raise failure
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
