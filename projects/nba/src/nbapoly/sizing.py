"""Stake sizing for binary contracts that pay 1 USDC when they win."""

from __future__ import annotations

import math


def kelly_fraction(prob: float, cost: float) -> float:
    """Full-Kelly share of bankroll for a contract costing ``cost`` per share.

    Paying ``cost`` to win 1 with probability ``prob`` is a bet at net odds
    ``(1 - cost) / cost``, for which the Kelly fraction is
    ``(prob - cost) / (1 - cost)``. Returns 0 when there is no edge.
    """
    if not 0.0 <= prob <= 1.0:
        raise ValueError(f"prob must be between 0 and 1, got {prob}")
    if not 0.0 < cost < 1.0:
        raise ValueError(f"cost must be strictly between 0 and 1, got {cost}")
    return max(0.0, (prob - cost) / (1.0 - cost))


def stake_fraction(
    prob: float,
    cost: float,
    *,
    kelly_multiplier: float = 0.25,
    max_fraction: float = 0.02,
) -> float:
    """Share of bankroll to stake: fractional Kelly, capped per bet.

    Full Kelly assumes ``prob`` is exactly right. It never is, so the default
    stakes a quarter of it and never more than ``max_fraction`` of bankroll.
    """
    if not 0.0 < kelly_multiplier <= 1.0:
        raise ValueError(f"kelly_multiplier must be in (0, 1], got {kelly_multiplier}")
    if not 0.0 < max_fraction <= 1.0:
        raise ValueError(f"max_fraction must be in (0, 1], got {max_fraction}")
    return min(max_fraction, kelly_multiplier * kelly_fraction(prob, cost))


def logit(p: float) -> float:
    if not 0.0 < p < 1.0:
        raise ValueError(f"probability must be strictly between 0 and 1, got {p}")
    return math.log(p / (1.0 - p))


def expit(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def blend_with_market(model_prob: float, market_prob: float, model_weight: float) -> float:
    """Shrink the model's probability toward the market's, in log-odds space.

    The market price is itself a strong forecast, so the model only gets
    ``model_weight`` of the say. With weight 0 the result is the market's
    probability and no bet can ever show an edge; with weight 1 the market is
    ignored. The right weight comes from backtesting, not from this module.
    """
    if not 0.0 <= model_weight <= 1.0:
        raise ValueError(f"model_weight must be between 0 and 1, got {model_weight}")
    # Keep the model's estimate off 0 and 1 so the log-odds stay finite. A
    # simulation can return exactly 0 or 1 for a far-out line.
    clipped = min(max(model_prob, 1e-6), 1.0 - 1e-6)
    return expit(model_weight * logit(clipped) + (1.0 - model_weight) * logit(market_prob))
