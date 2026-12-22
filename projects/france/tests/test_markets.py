import numpy as np
import pytest
from scipy.stats import poisson

from ligue_poly.model.markets import MarketPricer, score_matrix


@pytest.fixture
def pr():
    return MarketPricer(score_matrix(1.6, 1.1, -0.08))


def test_matrix_normalized_and_independent_when_rho_zero():
    m = score_matrix(1.4, 1.2, 0.0, 10)
    assert m.sum() == pytest.approx(1.0)
    expected = np.outer(poisson.pmf(np.arange(11), 1.4), poisson.pmf(np.arange(11), 1.2))
    assert np.allclose(m, expected / expected.sum())


def test_negative_rho_raises_low_draws():
    a = MarketPricer(score_matrix(1.3, 1.1, 0.0))
    b = MarketPricer(score_matrix(1.3, 1.1, -0.1))
    assert b.P[0, 0] > a.P[0, 0] and b.P[1, 1] > a.P[1, 1]
    assert b.draw > a.draw


def test_1x2_sums_to_one(pr):
    assert pr.home_win + pr.draw + pr.away_win == pytest.approx(1.0)


@pytest.mark.parametrize("line", [0.5, 1.5, 2.5, 3.5, 4.5])
def test_totals_complement(pr, line):
    assert pr.total_over(line) + pr.total_under(line) == pytest.approx(1.0)


def test_btts_identity(pr):
    P = pr.P
    expected = 1 - P[0, :].sum() - P[:, 0].sum() + P[0, 0]
    assert pr.btts_yes == pytest.approx(expected)
    assert pr.btts_yes <= min(pr.team_over("home", 0.5), pr.team_over("away", 0.5)) + 1e-12


def test_team_totals(pr):
    assert pr.team_over("home", 0.5) == pytest.approx(1 - pr.P[0, :].sum())
    assert pr.team_over("away", 1.5) == pytest.approx(pr.P[:, 2:].sum())
    assert pr.team_over("home", 1.5) + pr.team_under("home", 1.5) == pytest.approx(1.0)


def test_spreads(pr):
    margin = np.subtract.outer(np.arange(11), np.arange(11))
    assert pr.spread_cover("home", -1.5) == pytest.approx(pr.P[margin >= 2].sum())
    assert pr.spread_cover("away", -1.5) == pytest.approx(pr.P[margin <= -2].sum())
    # 主队 +1.5 = 1 - 客队 -1.5
    assert pr.spread_cover("home", 1.5) == pytest.approx(1 - pr.spread_cover("away", -1.5))
    assert pr.spread_cover("home", -0.5) == pytest.approx(pr.home_win)


def test_asian_handicap_draw_no_bet_fair_odds(pr):
    # 0 球让球 = 平局退款；公平赔率下期望回报为 0
    fair = (pr.home_win + pr.away_win) / pr.home_win
    assert pr.asian_handicap_ev("home", 0.0, fair) == pytest.approx(0.0, abs=1e-12)
    assert pr.fair_ah_odds("home", 0.0) == pytest.approx(fair, rel=1e-6)


def test_quarter_line_is_average_of_halves(pr):
    ev_q = pr.asian_handicap_ev("home", -0.25, 2.0)
    assert ev_q == pytest.approx(0.5 * pr.asian_handicap_ev("home", 0.0, 2.0) + 0.5 * pr.asian_handicap_ev("home", -0.5, 2.0))
    ev_t = pr.asian_total_ev(True, 2.75, 2.0)
    assert ev_t == pytest.approx(0.5 * pr.asian_total_ev(True, 2.5, 2.0) + 0.5 * pr.asian_total_ev(True, 3.0, 2.0))


def test_half_line_fair_ah_odds_equals_inverse_prob(pr):
    p = pr.spread_cover("home", -1.5)
    assert pr.fair_ah_odds("home", -1.5) == pytest.approx(1 / p, rel=1e-6)


def test_expected_goals_close_to_lambda():
    pr = MarketPricer(score_matrix(1.7, 0.9, 0.0, 12))
    assert pr.exp_home_goals == pytest.approx(1.7, rel=1e-3)
    assert pr.exp_away_goals == pytest.approx(0.9, rel=1e-3)
