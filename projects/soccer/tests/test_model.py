from __future__ import annotations

import market as M
import numpy as np
import pytest
from polysoccer import model
from polysoccer.contracts import Contract

from polybeta.core import score_payout

ITEMS = list(M.LISTINGS.values())
CONTRACTS = [i.contract for i in ITEMS]


def test_prices_are_the_payouts_over_the_scores():
    """Every full-time price is the shared payout rule averaged over the score grid."""
    grid = M.TRUE.full()
    names = {"win": None, "draw": "draw", "over": "over", "team_over": "team_over", "spread": "spread", "btts": "btts"}
    checked = 0
    for contract, price in zip(CONTRACTS, model.prices(CONTRACTS, M.TRUE), strict=True):
        if contract.period != "full" or contract.kind not in names:
            continue
        kind = names[contract.kind] or contract.side
        want = sum(
            grid[h, a] * score_payout(kind, h, a, side=contract.side, line=contract.line or 0.0)
            for h in range(model.GOALS)
            for a in range(model.GOALS)
        )
        assert price == pytest.approx(want, abs=1e-12), contract
        checked += 1
    assert checked == 3 + 9 + 10 + 12 + 1


def test_things_that_exclude_each_other_add_to_one():
    price = dict(zip(CONTRACTS, model.prices(CONTRACTS, M.TRUE), strict=True))

    def total(*wanted):
        return sum(price[c] for c in wanted)

    for period in ("full", "half"):
        sides = [Contract("win", "home", period=period), Contract("win", "away", period=period)]
        assert total(*sides, Contract("draw", period=period)) == pytest.approx(1)
    assert total(Contract("first", "home"), Contract("first", "away"), Contract("first")) == pytest.approx(1)
    scores = [c for c in CONTRACTS if c.kind in ("score", "other_score")]
    assert len(scores) == 37 and total(*scores) == pytest.approx(1)


def test_known_values():
    """Pinned: a change to the form of the model is a new version of the rules."""
    price = dict(zip(CONTRACTS, model.prices(CONTRACTS, M.TRUE), strict=True))
    got = [
        price[c]
        for c in (Contract("win", "home"), Contract("draw"), Contract("over", line=2.5), Contract("btts"),
                  Contract("score", score=(1, 1)), Contract("over", line=0.5, period="half"))
    ]  # fmt: skip
    assert got == pytest.approx([0.44924, 0.28520, 0.44965, 0.50941, 0.13566, 0.66723], abs=1e-5)


def test_fit_finds_the_match_behind_the_prices():
    main = [c for c in CONTRACTS if c.anchors]
    price = model.prices(main, M.TRUE)
    keep = [k for k, p in enumerate(price) if 0.03 < p < 0.97]
    main, price = [main[k] for k in keep], price[keep]
    noisy = price + np.random.default_rng(4).normal(0, 0.004, len(price))
    fitted = model.fit(main, noisy, [0.01] * len(price))
    assert fitted.scores.home == pytest.approx(M.TRUE.home, abs=0.03)
    assert fitted.scores.away == pytest.approx(M.TRUE.away, abs=0.03)
    fair, error = fitted.price(CONTRACTS)
    truth = model.prices(CONTRACTS, M.TRUE)
    assert np.abs(fair - truth).max() < 0.01
    assert (np.abs(fair - truth) < 2 * error + 1e-9).all()


def test_wide_markets_count_less_and_leave_more_doubt():
    main = [Contract("win", "home"), Contract("draw"), Contract("win", "away")]
    main += [Contract("over", line=x) for x in (1.5, 2.5, 3.5)]
    price = model.prices(main, M.TRUE)
    btts = [Contract("btts")]
    tight, wide = (model.fit(main, price, [w] * 6).price(btts)[1][0] for w in (0.01, 0.06))
    assert wide > tight > model.FORM / 2 * 0.99
    off = price + np.array([0, 0, 0, 0, 0.03, 0])
    pulled = model.fit(main, off, [0.01, 0.01, 0.01, 0.01, 0.06, 0.01]).price(btts)[0][0]
    believed = model.fit(main, off, [0.01] * 6).price(btts)[0][0]
    truth = model.prices(btts, M.TRUE)[0]
    assert abs(pulled - truth) < abs(believed - truth)


@pytest.mark.parametrize("rates", [(0.35, 3.4), (4.2, 0.4), (0.8, 0.7)])
def test_lopsided_matches_fit_too(rates):
    truth = model.Scores(*rates, -0.03)
    main = [Contract("win", "home"), Contract("draw"), Contract("win", "away")]
    main += [Contract("over", line=x + 0.5) for x in range(1, 6)]
    fitted = model.fit(main, model.prices(main, truth), [0.02] * len(main))
    assert abs(fitted.misses).max() < 0.004
    assert (fitted.scores.home, fitted.scores.away) == pytest.approx(rates, rel=0.03)


def test_half_time_is_a_share_of_the_goals_expected():
    """With a strong favourite, wide wins are thinned: the first half must not know better."""
    scores = model.Scores(3.2, 0.5)
    h, a = np.indices((model.GOALS, model.GOALS))
    full, half = scores.full(), scores.half()
    for goals in (h, a):
        assert (half * goals).sum() == pytest.approx(model.FIRST_HALF * (full * goals).sum(), abs=1e-6)
