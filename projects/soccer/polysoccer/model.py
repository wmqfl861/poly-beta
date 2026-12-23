"""One score distribution per match, fitted to the match's main markets.

Goals are Poisson with a correction for low scores (Dixon-Coles) and a slight thinning of
wide wins. That form was picked among ten on 11,000 matches (2019-2022) by how well it
prices twelve other markets when it is only told 1X2 and over 2.5, and it stayed the best
on the 11,700 after them; no form was off by more than about a point on any market.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .contracts import Contract

GOALS = 12
"""Scores 0 to 11 on each side."""
WIDE = 0.05
"""Every goal of the margin beyond the first makes a score this much less likely."""
FIRST_HALF = 0.445
"""The share of goals that fall before half-time (52,000 matches)."""
RHO, RHO_SPREAD = -0.06, 0.06
"""The low-score correction before the prices are looked at: middle and width of what
single matches ask for."""
FORM = 0.02
"""How far the form itself can be off: this times sqrt(p(1-p)), one point at even chances."""
SHARPEST = 0.005
"""No middle price is taken to be more exact than half a cent."""

_K = np.arange(GOALS)
_LOG_FACT = np.array([math.lgamma(k + 1) for k in _K])
_H, _A = np.indices((GOALS, GOALS))
_THIN = np.exp(-WIDE * np.maximum(np.abs(_H - _A) - 1, 0))


def _poisson(rate: float) -> np.ndarray:
    return np.exp(_K * math.log(rate) - rate - _LOG_FACT)


@dataclass(frozen=True)
class Scores:
    """What a match looks like: goal rates and the low-score correction."""

    home: float
    away: float
    rho: float = RHO

    def full(self) -> np.ndarray:
        grid = np.outer(_poisson(self.home), _poisson(self.away)) * _THIN
        for h, a, change in (
            (0, 0, -self.home * self.away * self.rho),
            (0, 1, self.home * self.rho),
            (1, 0, self.away * self.rho),
            (1, 1, -self.rho),
        ):
            grid[h, a] *= max(1.0 + change, 0.05)
        return grid / grid.sum()

    def half(self) -> np.ndarray:
        """The first half. The two halves are as good as independent. Its share is one of the
        goals expected, which are a little fewer than the rates once wide wins are thinned."""
        full = self.full()
        home, away = float((full * _H).sum()), float((full * _A).sum())
        grid = np.outer(_poisson(FIRST_HALF * home), _poisson(FIRST_HALF * away))
        return grid / grid.sum()


def _pays(contract: Contract, grid: np.ndarray) -> float:
    kind, line = contract.kind, contract.line or 0.0
    mine, theirs = (_H, _A) if contract.side != "away" else (_A, _H)
    if kind == "win":
        return float(grid[mine > theirs].sum())
    if kind == "draw":
        return float(np.trace(grid))
    if kind == "over":
        return float(grid[_H + _A > line].sum())
    if kind == "team_over":
        return float(grid[mine > line].sum())
    if kind == "spread":
        return float(grid[mine - theirs + line > 0].sum())
    if kind == "btts":
        return float(grid[1:, 1:].sum())
    if kind == "score" and contract.score is not None:
        return float(grid[contract.score])
    if kind == "other_score":
        return float(1.0 - grid[: contract.listed, : contract.listed].sum())
    raise ValueError(f"no price for {contract}")


def prices(contracts: Sequence[Contract], scores: Scores) -> np.ndarray:
    """What the yes side of each contract is worth."""
    grids = {"full": scores.full(), "half": scores.half()}
    out = []
    for contract in contracts:
        if contract.kind == "first":
            goalless = float(grids["full"][0, 0])
            share = (scores.home if contract.side == "home" else scores.away) / (
                scores.home + scores.away
            )
            out.append(goalless if not contract.side else (1.0 - goalless) * share)
        else:
            out.append(_pays(contract, grids[contract.period]))
    return np.array(out)


@dataclass(frozen=True)
class Fit:
    scores: Scores
    spread: np.ndarray
    """Covariance of (log home rate, log away rate, rho)."""
    misses: np.ndarray
    """Fitted less quoted, per market it was fitted to."""

    def price(self, contracts: Sequence[Contract]) -> tuple[np.ndarray, np.ndarray]:
        """Fair price and its standard error, per contract."""
        z = _vector(self.scores)
        fair = prices(contracts, self.scores)
        slopes = _slopes(contracts, z, fair)
        wobble = np.einsum("ij,jk,ik->i", slopes, self.spread, slopes)
        return fair, np.sqrt(np.maximum(wobble, 0.0) + FORM**2 * fair * (1.0 - fair))


def _vector(scores: Scores) -> np.ndarray:
    return np.array([math.log(scores.home), math.log(scores.away), scores.rho])


def _scores(z: np.ndarray) -> Scores:
    return Scores(math.exp(z[0]), math.exp(z[1]), float(z[2]))


def _slopes(contracts: Sequence[Contract], z: np.ndarray, at: np.ndarray) -> np.ndarray:
    step = 1e-5
    columns = [(prices(contracts, _scores(z + step * unit)) - at) / step for unit in np.eye(3)]
    return np.stack(columns, axis=1)


def fit(contracts: Sequence[Contract], mids: Sequence[float], spreads: Sequence[float]) -> Fit:
    """The match that the quoted middle prices describe, a wide market counting for less."""
    quoted = np.asarray(mids, float)
    exact = np.maximum(np.asarray(spreads, float) / 2, SHARPEST)
    weight = 1.0 / (exact**2 + FORM**2 * quoted * (1.0 - quoted))
    prior = np.diag([1e-6, 1e-6, 1.0 / RHO_SPREAD**2])
    middle = np.array([0.0, 0.0, RHO])
    z = np.array([0.3, 0.1, RHO])
    for _ in range(40):
        at = prices(contracts, _scores(z))
        slopes = _slopes(contracts, z, at)
        precision = slopes.T @ (weight[:, None] * slopes) + prior
        step = np.linalg.solve(precision, slopes.T @ (weight * (quoted - at)) + prior @ (middle - z))
        z = z + np.clip(step, -0.4, 0.4)
        z[:2] = np.clip(z[:2], math.log(0.05), math.log(7.0))
        z[2] = np.clip(z[2], -0.3, 0.3)
        if np.abs(step).max() < 1e-8:
            break
    at = prices(contracts, _scores(z))
    slopes = _slopes(contracts, z, at)
    precision = slopes.T @ (weight[:, None] * slopes) + prior
    return Fit(_scores(z), np.linalg.inv(precision), at - quoted)
