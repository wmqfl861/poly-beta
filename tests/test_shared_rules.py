"""The six projects keep their own code for fees and payouts. This holds each of them to
the shared rules, so that a change in one place cannot drift away unnoticed."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from polybeta.core import Fee, score_payout
from polybeta.registry import PROJECTS

@pytest.fixture(autouse=True, scope="module")
def _projects_importable():
    before = list(sys.path)
    sys.path += [str(p.path / path) for p in PROJECTS for path in p.python_paths]
    yield
    sys.path[:] = before


PRICES = [0.03, 0.10, 0.37, 0.50, 0.82, 0.97]
SCORES = [(h, a) for h in range(6) for a in range(6)]
LINES = [0.5, 1.5, 2.5, 3.5]
SPREADS = [-2.5, -1.5, -0.5, 0.5, 1.5]


def _england_fee(price, rate):
    from engpoly.betting.edge import taker_fee_per_share

    return taker_fee_per_share(price, rate)


def _spain_fee(price, rate):
    from lpoly.betting.decide import fee_per_share

    return fee_per_share(price, rate)


def _germany_fee(price, rate):
    from blpoly.betting.edge import taker_fee_per_share

    return taker_fee_per_share(price, rate)


def _italy_fee(price, rate):
    from calcio_edge.strategy.fees import taker_fee_per_share

    return taker_fee_per_share(price, rate)


def _france_fee(price, rate):
    from ligue_poly.betting.staking import taker_fee_per_share

    return taker_fee_per_share(price, rate)


def _nba_fee(price, rate):
    from nbapoly.fees import FeeSchedule

    return FeeSchedule(rate=rate).per_share(price)


FEES = {
    "england": _england_fee,
    "spain": _spain_fee,
    "germany": _germany_fee,
    "italy": _italy_fee,
    "france": _france_fee,
    "nba": _nba_fee,
}


@pytest.mark.parametrize("project", FEES)
def test_same_fee(project):
    for rate in (0.05, 0.03, 0.0):
        for price in PRICES:
            assert FEES[project](price, rate) == pytest.approx(Fee(rate).per_share(price), abs=1e-6)


# Each project's payout of (kind, side, line) on a score, in the shared names.
def _england(kind, side, line):
    from engpoly.model.markets import Selection, payoff_matrix

    names = {"home": "home_win", "away": "away_win", "over": "total_over", "btts": "btts_yes"}
    return payoff_matrix(Selection(names.get(kind, kind), side or None, line), 6)


def _spain(kind, side, line):
    from lpoly.model.markets import Outcome

    names = {"over": "total_over", "btts": "btts_yes"}
    outcome = Outcome(names.get(kind, kind), team=side or None, line=line)
    grid = np.zeros((6, 6))
    for h, a in SCORES:
        one = np.zeros((11, 11))
        one[h, a] = 1.0
        grid[h, a] = outcome.prob(one)
    return grid


def _germany(kind, side, line):
    from blpoly.model.markets import MarketSpec, settlement

    names = {"home": "home_win", "away": "away_win", "over": "total_over", "btts": "btts_yes"}
    win, push = settlement(MarketSpec(names.get(kind, kind), line, side or None), 6)
    return win + push / 2


def _italy(kind, side, line):
    from calcio_edge.model.markets import Market, yes_payoff

    names = {"home": "home_win", "away": "away_win", "over": "total", "team_over": "team_total"}
    return yes_payoff(Market(names.get(kind, kind), line, side or None), 5)


def _france(kind, side, line):
    from ligue_poly.betting.staking import win_mask

    if kind in ("home", "draw", "away"):
        mask = win_mask(6, "1x2", result=kind)
    elif kind == "btts":
        mask = win_mask(6, "btts", answer="yes")
    elif kind == "over":
        mask = win_mask(6, "total", direction="over", line=line)
    elif kind == "team_over":
        mask = win_mask(6, "team_total", side=side, direction="over", line=line)
    else:
        mask = win_mask(6, "spread", side=side, line=line)
    return mask.astype(float)


SOCCER = {
    "england": _england,
    "spain": _spain,
    "germany": _germany,
    "italy": _italy,
    "france": _france,
}

CONTRACTS = (
    [("home", "", None), ("draw", "", None), ("away", "", None), ("btts", "", None)]
    + [("over", "", line) for line in LINES]
    + [("team_over", side, line) for side in ("home", "away") for line in LINES[:3]]
    + [("spread", side, line) for side in ("home", "away") for line in SPREADS]
)


@pytest.mark.parametrize("project", SOCCER)
def test_same_payout(project):
    for kind, side, line in CONTRACTS:
        want = np.array(
            [[score_payout(kind, h, a, side=side, line=line or 0.0) for a in range(6)] for h in range(6)]
        )
        got = np.asarray(SOCCER[project](kind, side, line))
        assert np.allclose(got, want), (project, kind, side, line)


@pytest.mark.parametrize("project", ["england", "germany", "italy"])
def test_same_payout_on_whole_and_quarter_lines(project):
    """Spain and France skip these lines, so only the others are held to them."""
    for kind, side, line in [("over", "", 2.0), ("over", "", 2.25), ("spread", "home", -1.0), ("spread", "away", 0.75)]:
        want = np.array([[score_payout(kind, h, a, side=side, line=line) for a in range(6)] for h in range(6)])
        assert np.allclose(np.asarray(SOCCER[project](kind, side, line)), want), (project, kind, side, line)
