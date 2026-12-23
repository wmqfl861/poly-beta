"""The taker fee. A resting order that somebody else takes pays none.

Per share: ``rate * (p * (1 - p)) ** exponent`` (docs.polymarket.com, fees). Sports
markets carry rate 0.05 and exponent 1, so a share bought at 50 cents costs 1.25 cents
more and one bought at 10 cents 0.45.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass


def _number(value: object) -> float | None:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class Fee:
    rate: float = 0.05
    exponent: float = 1.0

    def per_share(self, price: float) -> float:
        if self.rate <= 0 or not 0.0 < price < 1.0:
            return 0.0
        return self.rate * (price * (1.0 - price)) ** self.exponent

    def cost(self, price: float) -> float:
        """What one share bought at ``price`` costs with the fee."""
        return price + self.per_share(price)

    @classmethod
    def of(cls, market: Mapping[str, object]) -> Fee:
        """The fee of one Gamma market. Only a plain ``feesEnabled: false`` is free: a
        market that says nothing gets the sports rate, since charging a fee that is not
        there costs a missed bet and missing one that is there makes a losing bet look good."""
        if market.get("feesEnabled") is False:
            return FREE
        schedule = market.get("feeSchedule")
        if isinstance(schedule, str):  # some answers and older snapshots carry it as text
            try:
                schedule = json.loads(schedule)
            except ValueError:
                schedule = None
        schedule = schedule if isinstance(schedule, Mapping) else {}
        rate, exponent = _number(schedule.get("rate")), _number(schedule.get("exponent"))
        if rate is None or rate < 0:
            rate = SPORTS.rate
        if rate > 1:  # given in basis points
            rate /= 10_000
        return cls(rate, 1.0 if exponent is None else exponent)


SPORTS = Fee()
FREE = Fee(0.0)
