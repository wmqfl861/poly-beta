"""Whether a rule or a model has shown anything, by the same yardstick for every project.

Results alone need thousands of bets before luck averages out: at even prices the return
of 400 bets still swings by five points either way. Two measures need far fewer:

* **What the price did next.** When a model knows something the market does not yet, the
  price moves toward it by the start of play. The slope of (closing price - price then) on
  (model - price then) is the share of the disagreement the market came round to: 0 when
  the model only adds noise, 1 when it was right all along.
* **Closing value.** Closing price less what was paid, fee included.

Bets on one match win and lose together, so every error here is taken over matches.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from dataclasses import dataclass

import numpy as np

#: Looked at when this many matches are in, not whenever somebody opens the report: a test
#: read every day passes by luck far more often than its 2.5% says.
CHECKPOINTS = (100, 200, 400, 800)
#: Bound for each of the four looks, so that the four together keep to 2.5%.
Z = 2.5


@dataclass(frozen=True)
class Estimate:
    value: float
    error: float
    """Standard error over matches."""
    groups: int
    n: int

    @property
    def low(self) -> float:
        return self.value - 1.96 * self.error

    @property
    def high(self) -> float:
        return self.value + 1.96 * self.error


EMPTY = Estimate(math.nan, math.nan, 0, 0)


def _sums(values: np.ndarray, groups: Sequence[Hashable]) -> tuple[np.ndarray, int]:
    index: dict[Hashable, int] = {}
    codes = np.array([index.setdefault(g, len(index)) for g in groups], dtype=int)
    return np.bincount(codes, values, minlength=len(index)), len(index)


def ratio(top: Sequence[float], bottom: Sequence[float], groups: Sequence[Hashable]) -> Estimate:
    """sum(top) / sum(bottom) with its error over groups: a mean when ``bottom`` is ones,
    a return on stakes when it is the stakes."""
    t, b = np.asarray(top, float), np.asarray(bottom, float)
    if not len(t) or not b.sum():
        return EMPTY
    value = float(t.sum() / b.sum())
    scores, count = _sums(t - value * b, groups)
    if count < 2:
        return Estimate(value, math.nan, count, len(t))
    error = math.sqrt(float((scores**2).sum()) * count / (count - 1)) / abs(float(b.sum()))
    return Estimate(value, error, count, len(t))


def mean(values: Sequence[float], groups: Sequence[Hashable]) -> Estimate:
    return ratio(values, np.ones(len(values)), groups)


def movement(
    model: Sequence[float],
    then: Sequence[float],
    close: Sequence[float],
    groups: Sequence[Hashable],
) -> Estimate:
    """The share of (model - price then) that the price made up by the close.

    Through the origin: a constant would soak up a market-wide drift, but which side of a
    market is called yes is a convention, so there is no drift to have."""
    x = np.asarray(model, float) - np.asarray(then, float)
    y = np.asarray(close, float) - np.asarray(then, float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if not len(x) or not (x @ x):
        return EMPTY
    slope = float(x @ y / (x @ x))
    scores, count = _sums(x * (y - slope * x), [g for g, k in zip(groups, keep, strict=True) if k])
    if count < 2:
        return Estimate(slope, math.nan, count, len(x))
    error = math.sqrt(float((scores**2).sum()) * count / (count - 1)) / float(x @ x)
    return Estimate(slope, error, count, len(x))


def verdict(estimate: Estimate, *, floor: float = 0.0) -> str:
    """In words, at the last checkpoint the number of matches has passed."""
    passed = [c for c in CHECKPOINTS if estimate.groups >= c]
    if not passed or not math.isfinite(estimate.error):
        return f"样本不够（{estimate.groups}/{CHECKPOINTS[0]} 场）"
    if estimate.value - Z * estimate.error > floor:
        return "有优势"
    if estimate.value + Z * estimate.error < floor:
        return "证明没用"
    return "看不出优势"
