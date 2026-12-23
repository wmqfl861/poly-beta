"""Polymarket taker fees.

Polymarket charges takers only; resting (maker) orders trade free. Per the fee
docs (https://docs.polymarket.com/trading/fees) a taker buying ``C`` shares at
price ``p`` pays ``C * rate * p * (1 - p)`` USDC, and sports markets use
``rate = 0.05``: 100 shares at 0.50 cost 1.25 USDC in fees.

Every market also publishes its own parameters in the ``feeSchedule`` field of
the Gamma API (``rate``, ``exponent``, ``takerOnly``). Read the schedule from
the market instead of relying on the defaults here, since rates differ by
category and have changed before.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class FeeSchedule:
    """Fee parameters of one market.

    ``exponent`` generalises the documented formula to
    ``rate * (p * (1 - p)) ** exponent``. Sports markets publish ``exponent = 1``,
    which is the documented formula exactly; other values are untested against
    real fills.
    """

    rate: float = 0.05
    exponent: float = 1.0

    def __post_init__(self) -> None:
        if self.rate < 0:
            raise ValueError(f"fee rate must be >= 0, got {self.rate}")
        if self.exponent <= 0:
            raise ValueError(f"fee exponent must be > 0, got {self.exponent}")

    @classmethod
    def from_gamma(cls, market: Mapping[str, Any]) -> "FeeSchedule":
        """Build the schedule from a Gamma API market object.

        Only a market that says ``feesEnabled`` false trades free. One that says
        nothing, or leaves its schedule or rate out, is charged the documented
        sports rate: a field missing from an answer must not look like an edge
        of up to 1.25 points.
        """
        if market.get("feesEnabled") is False:
            return NO_FEE
        schedule = market.get("feeSchedule") or {}
        rate, exponent = schedule.get("rate"), schedule.get("exponent")
        return cls(
            rate=SPORTS.rate if rate is None else float(rate),
            exponent=SPORTS.exponent if exponent is None else float(exponent),
        )

    def per_share(self, price: float) -> float:
        """Taker fee in USDC for one share bought at ``price``."""
        _check_price(price)
        if self.rate == 0:
            return 0.0
        return self.rate * (price * (1.0 - price)) ** self.exponent

    def total(self, price: float, shares: float) -> float:
        """Taker fee in USDC for ``shares`` bought at ``price``."""
        if shares < 0:
            raise ValueError(f"shares must be >= 0, got {shares}")
        return self.per_share(price) * shares

    def cost_per_share(self, price: float) -> float:
        """All-in cost of one share for a taker: price plus fee.

        Because a winning share pays 1 USDC, this is also the win probability
        at which taking ``price`` breaks even.
        """
        return price + self.per_share(price)


#: Schedule for resting (maker) orders and fee-free markets.
NO_FEE = FeeSchedule(rate=0.0)

#: Documented schedule for sports markets as of December 2026.
SPORTS = FeeSchedule(rate=0.05, exponent=1.0)


def _check_price(price: float) -> None:
    if not 0.0 < price < 1.0:
        raise ValueError(f"price must be strictly between 0 and 1, got {price}")
