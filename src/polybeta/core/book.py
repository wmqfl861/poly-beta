"""One token's order book, and what a purchase really gets out of it."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .fees import SPORTS, Fee

Level = tuple[float, float]


@dataclass(frozen=True)
class Fill:
    shares: float
    paid: float
    """Price times shares, without the fee."""
    fee: float
    worst: float | None
    """The highest price it reached."""

    @property
    def cost(self) -> float:
        """Per share, with the fee."""
        return (self.paid + self.fee) / self.shares if self.shares else float("nan")


def _levels(rows: object, *, highest_first: bool) -> tuple[Level, ...]:
    out: dict[float, float] = {}
    for row in rows if isinstance(rows, Iterable) and not isinstance(rows, str | bytes) else ():
        price, size = (row["price"], row["size"]) if isinstance(row, Mapping) else (row[0], row[1])
        price, size = float(price), float(size)
        # A level with nothing left on it is not a price anybody can trade at.
        if size > 0 and 0.0 < price < 1.0:
            out[price] = out.get(price, 0.0) + size
    return tuple(sorted(out.items(), reverse=highest_first))


@dataclass(frozen=True)
class Book:
    token: str
    bids: tuple[Level, ...] = ()
    """Highest first."""
    asks: tuple[Level, ...] = ()
    """Lowest first."""
    tick: float = 0.01
    min_size: float = 5.0

    @classmethod
    def parse(cls, raw: Mapping[str, object]) -> Book:
        def number(key: str, default: float) -> float:
            try:
                return float(raw.get(key) or default)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return default

        return cls(
            token=str(raw.get("asset_id") or raw.get("token_id") or ""),
            bids=_levels(raw.get("bids"), highest_first=True),
            asks=_levels(raw.get("asks"), highest_first=False),
            tick=number("tick_size", 0.01),
            min_size=number("min_order_size", 5.0),
        )

    @property
    def bid(self) -> float | None:
        return self.bids[0][0] if self.bids else None

    @property
    def ask(self) -> float | None:
        return self.asks[0][0] if self.asks else None

    @property
    def spread(self) -> float | None:
        """None when a side is empty or the book is crossed: then it has no fair middle."""
        if self.bid is None or self.ask is None or self.ask <= self.bid:
            return None
        return self.ask - self.bid

    @property
    def mid(self) -> float | None:
        return None if self.spread is None else (self.bid + self.ask) / 2  # type: ignore[operator]

    def bid_size_at(self, price: float) -> float:
        return sum(size for p, size in self.bids if abs(p - price) < 1e-9)

    def buy(self, *, usd: float, limit: float = 1.0, fee: Fee = SPORTS) -> Fill:
        """Take the offers up to ``limit`` until ``usd``, fee included, is spent."""
        shares = paid = charged = 0.0
        worst = None
        for price, size in self.asks:
            if price > limit + 1e-12:
                break
            left = usd - paid - charged
            each = fee.cost(price)
            take = min(size, left / each)
            if take <= 1e-9:
                break
            shares, paid, charged, worst = (
                shares + take,
                paid + take * price,
                charged + take * fee.per_share(price),
                price,
            )
        return Fill(shares, paid, charged, worst)

    def other_side(self, token: str) -> Book:
        """The book of the opposite outcome, as this one implies it: an offer to sell this
        outcome at 40 cents is a bid of 60 for the other."""

        def turned(levels: tuple[Level, ...]) -> tuple[Level, ...]:
            return tuple((round(1.0 - p, 6), s) for p, s in levels)

        return Book(token, turned(self.asks), turned(self.bids), self.tick, self.min_size)
