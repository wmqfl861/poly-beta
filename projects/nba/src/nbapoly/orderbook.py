"""Order book of one outcome token, and what it costs to buy from it.

A quoted price is only worth something if size is resting behind it. Every
recommendation is therefore priced by walking the ask side of the book for the
stake in question, level by level, and adding the taker fee.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from .fees import FeeSchedule, SPORTS

#: Tolerance for float comparisons on prices, sizes and budgets.
EPS = 1e-9


@dataclass(frozen=True)
class Level:
    """Resting size at one price."""

    price: float
    size: float

    def __post_init__(self) -> None:
        if not 0.0 < self.price < 1.0:
            raise ValueError(f"level price must be between 0 and 1, got {self.price}")
        if self.size < 0:
            raise ValueError(f"level size must be >= 0, got {self.size}")


@dataclass(frozen=True)
class Fill:
    """Result of buying from the ask side."""

    shares: float
    notional: float  # USDC paid to the makers, before fees
    fees: float  # USDC taker fees
    worst_price: float | None  # highest price level touched

    @property
    def cost(self) -> float:
        """Total USDC spent: notional plus fees."""
        return self.notional + self.fees

    @property
    def avg_price(self) -> float | None:
        """Volume-weighted price before fees; None if nothing filled."""
        return self.notional / self.shares if self.shares > EPS else None

    @property
    def cost_per_share(self) -> float | None:
        """All-in cost of one share; None if nothing filled.

        This is the break-even win probability of the position.
        """
        return self.cost / self.shares if self.shares > EPS else None


EMPTY_FILL = Fill(shares=0.0, notional=0.0, fees=0.0, worst_price=None)


class OrderBook:
    """Bids (best first, descending) and asks (best first, ascending)."""

    def __init__(self, bids: Iterable[Level], asks: Iterable[Level]) -> None:
        self.bids: tuple[Level, ...] = tuple(
            sorted((lv for lv in bids if lv.size > EPS), key=lambda lv: -lv.price)
        )
        self.asks: tuple[Level, ...] = tuple(
            sorted((lv for lv in asks if lv.size > EPS), key=lambda lv: lv.price)
        )

    @classmethod
    def from_clob(cls, payload: Mapping[str, Any]) -> "OrderBook":
        """Parse the body of ``GET https://clob.polymarket.com/book?token_id=...``.

        The API returns prices and sizes as strings, and lists both sides with
        the best price last. Levels are re-sorted here, so any order is accepted.
        """

        def side(name: str) -> list[Level]:
            return [
                Level(price=float(lv["price"]), size=float(lv["size"]))
                for lv in payload.get(name) or []
            ]

        return cls(bids=side("bids"), asks=side("asks"))

    @property
    def best_bid(self) -> float | None:
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> float | None:
        return self.asks[0].price if self.asks else None

    @property
    def spread(self) -> float | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return self.best_ask - self.best_bid

    @property
    def mid(self) -> float | None:
        """Midpoint of the best bid and ask: the market-implied probability."""
        if self.best_bid is None or self.best_ask is None:
            return None
        return (self.best_bid + self.best_ask) / 2.0

    def buy(
        self,
        *,
        budget: float | None = None,
        shares: float | None = None,
        limit_price: float | None = None,
        fees: FeeSchedule = SPORTS,
    ) -> Fill:
        """Simulate a taker buy that walks the asks from the best price up.

        Stops at whichever comes first: ``budget`` USDC spent (fees included),
        ``shares`` bought, a level priced above ``limit_price``, or the book
        running out. At least one of ``budget`` and ``shares`` is required.
        """
        if budget is None and shares is None:
            raise ValueError("give a budget, a share count, or both")
        if budget is not None and budget < 0:
            raise ValueError(f"budget must be >= 0, got {budget}")
        if shares is not None and shares < 0:
            raise ValueError(f"shares must be >= 0, got {shares}")

        got = 0.0
        notional = 0.0
        paid_fees = 0.0
        worst: float | None = None
        for level in self.asks:
            if limit_price is not None and level.price > limit_price + EPS:
                break
            take = level.size
            if shares is not None:
                take = min(take, shares - got)
            if budget is not None:
                unit_cost = fees.cost_per_share(level.price)
                take = min(take, (budget - notional - paid_fees) / unit_cost)
            if take <= EPS:
                break
            got += take
            notional += take * level.price
            paid_fees += fees.total(level.price, take)
            worst = level.price
        if got <= EPS:
            return EMPTY_FILL
        return Fill(shares=got, notional=notional, fees=paid_fees, worst_price=worst)

    def ask_size_up_to(self, limit_price: float) -> float:
        """Shares resting on the ask side at ``limit_price`` or better."""
        return sum(lv.size for lv in self.asks if lv.price <= limit_price + EPS)
