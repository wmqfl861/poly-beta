"""What a share pays.

Polymarket's own resolution decides: 1, 0, or 0.5 each when it settles 50-50 (a match
that is called off). A match put off to another day keeps its markets open until it is
played, so nothing is settled, and nothing written off, before Polymarket has resolved.
A score is only good for checking that resolution and for pricing.
"""

from __future__ import annotations

import json
from collections.abc import Mapping


def _list(value: object) -> list:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    return value if isinstance(value, list) else []


def market_payouts(market: Mapping[str, object]) -> dict[str, float]:
    """Token to payout for a resolved Gamma market; empty while it is not resolved.

    The prices of a closed market are its payouts once they add to one and are not
    prices any more: 0.9995 against 0.0005 still waits for the resolution. Half each is
    a price as well, so it waits while Polymarket gives a status and that is not yet
    resolved. A market may also resolve at its last traded price (Polymarket does so for
    some matches that are abandoned); that counts only when Polymarket says it is resolved."""
    if not market.get("closed"):
        return {}
    try:
        prices = [float(p) for p in _list(market.get("outcomePrices"))]
    except (TypeError, ValueError):
        return {}
    if len(prices) != 2 or not (abs(sum(prices) - 1.0) <= 1e-6 and min(prices) >= 0.0):
        return {}
    said = [market.get(name) for name in ("umaResolutionStatus", "resolutionStatus")]
    status = [str(word).lower() for word in said if word]
    won = max(prices) > 1.0 - 1e-6
    half = abs(prices[0] - 0.5) < 1e-6
    if not (won or "resolved" in status or (half and not status)):
        return {}
    paid: dict[str, float] = {}
    # A market can carry its tokens under both names; either finds its payout.
    for name in ("clobTokenIds", "positionIds"):
        tokens = [str(t) for t in _list(market.get(name))]
        if len(tokens) == 2:
            paid.update(zip(tokens, prices, strict=True))
    return paid


def _over(value: float, line: float) -> float:
    if abs(line * 4 - round(line * 4)) > 1e-9:
        raise ValueError(f"not a line: {line}")
    if round(line * 4) % 2:  # a quarter line is half on each neighbour
        return (_over(value, line - 0.25) + _over(value, line + 0.25)) / 2
    return 1.0 if value > line else 0.5 if value == line else 0.0


def score_payout(kind: str, home: int, away: int, *, side: str = "", line: float = 0.0) -> float:
    """What the yes side of a contract pays on a final score; the no side pays the rest.

    ``home``, ``draw``, ``away``, ``btts``, ``over`` (total above ``line``), ``team_over``
    (goals of ``side`` above ``line``), ``spread`` (``side`` with ``line`` added wins).
    An exact hit on a whole line pays half to each side."""
    mine, theirs = (home, away) if side != "away" else (away, home)
    if kind == "home":
        return float(home > away)
    if kind == "draw":
        return float(home == away)
    if kind == "away":
        return float(home < away)
    if kind == "btts":
        return float(home > 0 and away > 0)
    if kind == "over":
        return _over(home + away, line)
    if kind == "team_over":
        return _over(mine, line)
    if kind == "spread":
        return _over(mine - theirs, -line)
    raise ValueError(f"unknown contract: {kind}")
