import numpy as np
import pandas as pd
import pytest

from calcio_edge.model.dixon_coles import fit_dixon_coles
from calcio_edge.model.market_implied import (
    devig_multiplicative,
    devig_power,
    devig_shin,
    fit_rates_to_targets,
    implied_rates_from_odds,
)
from calcio_edge.model.markets import (
    AWAY,
    HOME,
    Market,
    asian_fair_odds,
    asian_outcomes,
    fair_value,
    one_x_two,
    price_board,
)
from calcio_edge.model.scoreline import deaverage_rates, red_card_mixture_matrix, score_matrix
from calcio_edge.model.simulate import simulate_league


@pytest.fixture(scope="module")
def P():
    return score_matrix(1.55, 1.05, rho=-0.06, max_goals=12)


def test_matrix_is_distribution(P):
    assert P.min() >= 0
    assert abs(P.sum() - 1) < 1e-12


def test_dc_preserves_marginal_means():
    lam, mu = 1.6, 0.9
    P0 = score_matrix(lam, mu, 0.0, max_goals=15)
    P1 = score_matrix(lam, mu, -0.12, max_goals=15)
    k = np.arange(16)
    assert abs((P1.sum(1) * k).sum() - lam) < 1e-6
    assert abs((P1.sum(0) * k).sum() - mu) < 1e-6
    assert np.trace(P1) > np.trace(P0)  # ρ<0 抬高低比分平局


def test_1x2_btts_identities(P):
    h, d, a = one_x_two(P)
    assert abs(h + d + a - 1) < 1e-12
    assert abs(fair_value(P, Market("home_win")) - h) < 1e-12
    btts = fair_value(P, Market("btts"))
    assert abs(btts - (1 - P[0, :].sum() - P[:, 0].sum() + P[0, 0])) < 1e-12


def test_spread_and_totals(P):
    h, d, a = one_x_two(P)
    assert abs(fair_value(P, Market("spread", -0.5, HOME)) - h) < 1e-12
    assert abs(fair_value(P, Market("spread", 0.5, AWAY)) - (a + d)) < 1e-12
    margin2 = sum(P[i, j] for i in range(13) for j in range(13) if i - j >= 2)
    assert abs(fair_value(P, Market("spread", -1.5, HOME)) - margin2) < 1e-12
    over = fair_value(P, Market("total", 2.5))
    under = sum(P[i, j] for i in range(13) for j in range(13) if i + j <= 2)
    assert abs(over + under - 1) < 1e-12
    assert abs(fair_value(P, Market("team_total", 0.5, AWAY)) - (1 - P[:, 0].sum())) < 1e-12


def test_integer_line_push_is_half(P):
    exact2 = sum(P[i, j] for i in range(13) for j in range(13) if i + j == 2)
    over2 = sum(P[i, j] for i in range(13) for j in range(13) if i + j > 2)
    assert abs(fair_value(P, Market("total", 2.0)) - (over2 + 0.5 * exact2)) < 1e-12


def test_asian_handicap(P):
    h, d, a = one_x_two(P)
    o = asian_outcomes(P, 0.0, "handicap", HOME)  # 平手盘 = 平局退款
    assert abs(o["push"] - d) < 1e-12 and abs(o["win"] - h) < 1e-12
    assert abs(asian_fair_odds(P, 0.0) - (h + a) / h) < 1e-12
    q = asian_outcomes(P, -0.75, "handicap", HOME)
    assert abs(sum(q.values()) - 1) < 1e-12
    assert q["half_win"] > 0 and q["push"] == 0


def test_price_board_shape(P):
    b = price_board(P)
    assert len(b) == 3 + 10 + 5 + 6 + 1
    assert ((b["YES公允价"] >= 0) & (b["YES公允价"] <= 1)).all()


def test_devig_methods_sum_to_one():
    odds = (1.95, 3.6, 4.3)
    for f in (devig_multiplicative, devig_power, devig_shin):
        assert abs(f(odds).sum() - 1) < 1e-9


def test_rate_inversion_recovers_truth():
    lam, mu, rho = 1.72, 0.94, -0.05
    Pt = score_matrix(lam, mu, rho, max_goals=12)
    targets = [(Market("home_win"), fair_value(Pt, Market("home_win"))),
               (Market("draw"), fair_value(Pt, Market("draw"))),
               (Market("away_win"), fair_value(Pt, Market("away_win"))),
               (Market("total", 2.5), fair_value(Pt, Market("total", 2.5)))]
    out = fit_rates_to_targets(targets, rho=rho)
    assert abs(out["lam"] - lam) < 1e-3 and abs(out["mu"] - mu) < 1e-3


def test_implied_rates_from_odds_with_margin():
    out = implied_rates_from_odds((1.80, 3.70, 4.90), (1.95, 1.95))
    assert 1.2 < out["lam"] < 2.2 and 0.6 < out["mu"] < 1.4 and out["max_abs_err"] < 0.02


def test_red_card_mixture():
    lam, mu, p_bar = 1.5, 1.1, 0.11
    l11, m11 = deaverage_rates(lam, mu, p_bar)
    Pm = red_card_mixture_matrix(l11, m11, p_bar, p_bar, max_goals=15)
    k = np.arange(16)
    assert abs(Pm.sum() - 1) < 1e-12
    assert abs((Pm.sum(1) * k).sum() - lam) < 1e-4  # 联赛平均红牌率下还原原进球率
    hi_red = red_card_mixture_matrix(l11, m11, 0.30, p_bar, max_goals=15)
    assert one_x_two(hi_red)[0] < one_x_two(Pm)[0]


def test_dixon_coles_fit_recovers_structure():
    df = simulate_league(n_teams=20, n_seasons=3, seed=3)
    cut = df.date.sort_values().iloc[-100]
    model = fit_dixon_coles(df, ref_date=cut, half_life_days=300, xg_weight=0.5)
    assert model.info["converged"]
    test = df[df.date >= cut]
    fitted = np.array([model.rates(r.home, r.away)[0] for r in test.itertuples()])
    assert np.corrcoef(np.log(fitted), np.log(test.true_lam))[0, 1] > 0.8
    assert 0.12 < model.home_adv[0] < 0.38
    assert -0.25 < model.league_rho() < 0.10


def test_no_lookahead():
    df = simulate_league(n_teams=10, n_seasons=1, seed=1)
    cut = df.date.sort_values().iloc[50]
    model = fit_dixon_coles(df, ref_date=cut)
    assert model.info["n_matches"] == int((pd.to_datetime(df.date) < cut).sum())


def test_league_level_half_life_tracks_a_goal_surge():
    """前几个赛季进球少、最近 60 天进球突然变多：短半衰期的联赛水平应该更快跟上。"""
    from calcio_edge.model.dixon_coles import fit_dixon_coles
    from calcio_edge.model.simulate import simulate_league

    sim = simulate_league(n_teams=10, n_seasons=3, seed=7, base=0.0, team_prefix="T", start="2023-08-19")
    last = sim["date"].max()
    recent = sim["date"] > last - pd.Timedelta(days=60)
    sim.loc[recent, "hg"] += 1  # 最近两个月每场主队多进一球
    slow = fit_dixon_coles(sim, ref_date=last, half_life_days=240)
    fast = fit_dixon_coles(sim, ref_date=last, half_life_days=240, level_half_life_days=30)
    obs = float((sim.loc[recent, "hg"] + sim.loc[recent, "ag"]).mean())
    def total(m):
        return float(np.mean([sum(m.rates(h, a, None)) for h, a in zip(sim.loc[recent, "home"], sim.loc[recent, "away"])]))
    assert abs(total(fast) - obs) < abs(total(slow) - obs)


def test_shrink_totals_keeps_ratio_and_pulls_to_mean():
    from calcio_edge.model.blend import shrink_totals

    lam, mu = shrink_totals(2.4, 1.2, 2.5, 0.5)
    assert lam / mu == pytest.approx(2.0) and 2.5 < lam + mu < 3.6
    assert shrink_totals(2.4, 1.2, 2.5, 1.0) == (2.4, 1.2) and shrink_totals(2.4, 1.2, None, 0.5) == (2.4, 1.2)
    lam0, mu0 = shrink_totals(2.4, 1.2, 2.5, 0.0)
    assert lam0 + mu0 == pytest.approx(2.5)


def test_market_weight_pulls_ratings_toward_market_targets():
    from calcio_edge.model.dixon_coles import fit_dixon_coles
    from calcio_edge.model.simulate import simulate_league

    sim = simulate_league(n_teams=10, n_seasons=2, seed=11, base=0.0, team_prefix="T", start="2023-08-19")
    sim["hmk"], sim["amk"] = 1.4, 1.1  # 市场一直认为主队场均 1.4 球、客队 1.1 球
    m0 = fit_dixon_coles(sim, ref_date=sim["date"].max(), half_life_days=240)
    m1 = fit_dixon_coles(sim, ref_date=sim["date"].max(), half_life_days=240, mkt_weight=1.0)
    spread0 = np.std([m0.rating(t)[0] for t in m0.teams])
    spread1 = np.std([m1.rating(t)[0] for t in m1.teams])
    assert spread1 < 0.5 * spread0  # 目标全是同一个市场值 → 球队之间几乎没有差别
    lam, mu = m1.rates(m1.teams[0], m1.teams[1])
    assert lam == pytest.approx(1.4, rel=0.05) and mu == pytest.approx(1.1, rel=0.05)
