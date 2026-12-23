"""Whether a rule or a model has shown anything, by the same yardstick for every project.

Results alone need thousands of bets before luck averages out: at even prices the return
of 400 bets still swings by five points either way. Two measures need far fewer:

* **What the price did next.** When a model knows something the market does not yet, the
  price moves toward it by the start of play. The slope of (closing price - price a little
  later) on (model - price then) is the share of the disagreement the market came round to:
  0 when the model only adds noise, 1 when it was right all along. The two prices have to
  be two readings, the further apart the better. With one, whatever was off in it stands on
  both sides, and a model that knows nothing seems to have called its going away. What is
  still off in the second reading (an order nobody took back for hours) counts all the same.
* **Closing value.** Closing price less what was paid, fee included.

Bets on one match win and lose together, so every error here is taken over matches.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass

import numpy as np

#: Judged on the first 100, 200, 400 and 800 matches and on nothing in between, however
#: often somebody opens the report: a test read on every new match passes by luck far more
#: often than its 2.5% says.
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
    later: Sequence[float],
    close: Sequence[float],
    groups: Sequence[Hashable],
) -> Estimate:
    """The share of (model - price then) that the price made up from ``later`` to the close.

    ``later`` is the next reading of the same price (see the top of this file). What the
    market came round to between the two is not counted, so this errs on the low side.
    Through the origin: a constant would soak up a market-wide drift, but which side of a
    market is called yes is a convention, so there is no drift to have."""
    x = np.asarray(model, float) - np.asarray(then, float)
    y = np.asarray(close, float) - np.asarray(later, float)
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


def slopes(
    y: Sequence[float], xs: Sequence[Sequence[float]], groups: Sequence[Hashable], weights: Sequence[float]
) -> list[Estimate]:
    """What each of ``xs`` adds to ``y`` when the others are held, through the origin."""
    top, x, w = np.asarray(y, float), np.column_stack([np.asarray(v, float) for v in xs]), np.asarray(weights, float)
    keep = np.isfinite(top) & np.isfinite(x).all(axis=1)
    top, x, w = top[keep], x[keep], w[keep]
    names = [g for g, k in zip(groups, keep, strict=True) if k]
    square = x.T @ (w[:, None] * x)
    if len(top) <= x.shape[1] or np.linalg.matrix_rank(square) < x.shape[1]:
        return [EMPTY] * x.shape[1]
    inverse = np.linalg.inv(square)
    found = inverse @ (x.T @ (w * top))
    left = w * (top - x @ found)
    scores = np.column_stack([_sums(column * left, names)[0] for column in x.T])
    count = len(scores)
    spread = inverse @ (scores.T @ scores) @ inverse * (count / (count - 1) if count > 1 else math.nan)
    return [Estimate(float(b), math.sqrt(v), count, len(top)) for b, v in zip(found, np.diag(spread), strict=True)]


def verdict(
    estimate: Callable[[np.ndarray], Estimate],
    groups: Sequence[Hashable],
    when: Sequence[float],
    *,
    floor: float = 0.0,
) -> str:
    """In words, and the same words until the next checkpoint.

    ``estimate`` is given a mask of the rows to use, ``when`` says when each row became
    known. Matches count in the order in which they came in, with the rows known by the time
    the last of them did: what turns up later cannot change a look that has been taken. The
    first look that crosses a bound settles the matter, and after the last one there is
    nothing left to wait for."""
    first: dict[Hashable, float] = {}
    for group, moment in zip(groups, when, strict=True):
        first[group] = min(moment, first.get(group, math.inf))
    order = sorted(first, key=lambda g: (first[g], str(g)))
    if len(order) < CHECKPOINTS[0]:
        return f"样本不够（{len(order)}/{CHECKPOINTS[0]} 场）"
    seen = 0
    for look in CHECKPOINTS:
        if len(order) < look:
            break
        seen = look
        among, taken = set(order[:look]), first[order[look - 1]]
        rows = zip(groups, when, strict=True)
        found = estimate(np.array([g in among and moment <= taken for g, moment in rows], dtype=bool))
        if not math.isfinite(found.error):
            continue
        if found.value - Z * found.error > floor:
            return f"有优势（第 {look} 场时）"
        if found.value + Z * found.error < floor:
            return f"证明没用（第 {look} 场时）"
    return f"看不出优势（看到第 {seen} 场）"
