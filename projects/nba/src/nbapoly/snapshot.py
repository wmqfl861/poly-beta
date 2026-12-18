"""Take one consistent look at the upcoming NBA markets and their order books."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Iterable, Protocol

from .orderbook import OrderBook
from .polymarket import Market, UnsupportedMarket, parse_market
from .store import Store


class MarketSource(Protocol):
    """What a snapshot needs from Polymarket; ``PolymarketClient`` provides it."""

    def open_nba_markets(self) -> list[dict]: ...

    def books(self, token_ids: Iterable[str]) -> dict[str, OrderBook]: ...


@dataclass(frozen=True)
class Snapshot:
    taken_at: datetime
    #: Supported markets of games that have not tipped off, soonest first.
    markets: list[Market]
    #: Order book per outcome token. A token the exchange has no book for is absent.
    books: dict[str, OrderBook]
    #: Why markets or books were left out, for the log.
    skipped: list[str] = field(default_factory=list)
    #: Books the exchange sent that could not be read: the market, the outcome and why.
    #: Their outcomes are left without a book, like those the exchange has none for.
    unreadable: list[str] = field(default_factory=list)

    @property
    def games(self) -> list[str]:
        """Game slugs in the snapshot, soonest first."""
        return list(dict.fromkeys(market.game.slug for market in self.markets))


def take_snapshot(
    source: MarketSource,
    *,
    now: datetime | None = None,
    within: timedelta | None = timedelta(hours=48),
    store: Store | None = None,
) -> Snapshot:
    """Fetch the open markets of upcoming games, and both books of each.

    Only games that tip off after ``now`` and no later than ``now + within``
    are kept (``within=None`` keeps every upcoming game). Games already under
    way are left out because the model prices games before they start. When a
    ``store`` is given, everything fetched is recorded in it.
    """
    now = now if now is not None else datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")

    kept: list[tuple[Market, dict]] = []
    skipped: list[str] = []
    for raw in source.open_nba_markets():
        try:
            market = parse_market(raw)
        except UnsupportedMarket as exc:
            skipped.append(str(exc))
            continue
        if market.start is None:
            skipped.append(f"{market.slug}: no usable start time")
        elif market.start <= now:
            skipped.append(f"{market.slug}: game has already started")
        elif within is not None and market.start > now + within:
            continue  # too far ahead to be worth a book request; not worth logging
        else:
            kept.append((market, raw))
    kept.sort(key=lambda pair: (pair[0].start, pair[0].game.slug, pair[0].kind, pair[0].slug))

    books = source.books(outcome.token_id for market, _ in kept for outcome in market.outcomes)
    bad = getattr(books, "unreadable", {})
    unreadable: list[str] = []
    for market, raw in kept:
        if store is not None:
            store.record_market(market, raw, now)
        for outcome in market.outcomes:
            book = books.get(outcome.token_id)
            if book is None:
                skipped.append(f"{market.slug}: no book for {outcome.label}")
                if outcome.token_id in bad:
                    unreadable.append(f"{market.slug} {outcome.label}: {bad[outcome.token_id]}")
            elif store is not None:
                store.record_book(outcome.token_id, book, now)

    return Snapshot(
        taken_at=now,
        markets=[market for market, _ in kept],
        books=books,
        skipped=skipped,
        unreadable=unreadable,
    )
