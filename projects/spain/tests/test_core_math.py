import math

import numpy as np
import pandas as pd
import pytest

from lpoly.betting.kelly import effective_price, expected_log_growth, kelly_binary, kelly_joint, return_matrix
from lpoly.model.dixon_coles import fit_dc
from lpoly.model.market_implied import devig, implied_lambdas
from lpoly.model.markets import Outcome, asian_handicap, prob_1x2, prob_btts, prob_total_over
from lpoly.model.score_matrix import dc_tau, expected_goals, score_matrix
from lpoly.poly.fees import taker_fee, walk_book_buy


def test_matrix_and_markets_consistency():
    M = score_matrix(1.6, 1.1, rho=-0.08, draw_infl=0.0)
    assert abs(M.sum() - 1) < 1e-12
    h, d, a = prob_1x2(M)
    assert abs(h + d + a - 1) < 1e-12
    assert abs(Outcome("btts_yes").prob(M) - prob_btts(M)) < 1e-12
    assert abs(Outcome("btts_yes").prob(M) + Outcome("btts_no").prob(M) - 1) < 1e-12
    assert abs(prob_total_over(M, 2.5) + Outcome("total_under", line=2.5).prob(M) - 1) < 1e-12
    # 让球的等价关系
    assert abs(Outcome("spread", team="home", line=-0.5).prob(M) - h) < 1e-12
    assert abs(Outcome("spread", team="home", line=0.5).prob(M) - (h + d)) < 1e-12
    assert abs(Outcome("spread", team="away", line=0.5).prob(M) - (1 - h)) < 1e-12
    assert abs(Outcome("spread", team="home", line=-1.5).prob(M)
               + Outcome("spread", team="away", line=1.5).prob(M) - 1) < 1e-12
    # 单队大小
    assert abs(Outcome("team_over", team="home", line=0.5).prob(M) - (1 - M[0, :].sum())) < 1e-12
    # 否方
    assert abs(Outcome("home", negate=True).prob(M) - (1 - h)) < 1e-12


def test_dc_tau_preserves_mass():
    lh, la, rho = 1.7, 0.9, -0.12
    n = 25
    k = np.arange(n)
    from scipy.stats import poisson
    P = np.outer(poisson.pmf(k, lh), poisson.pmf(k, la))
    assert abs((P * dc_tau(lh, la, rho, n)).sum() - P.sum()) < 1e-12
    M = score_matrix(lh, la, rho)
    eh, ea = expected_goals(M)
    assert abs(eh - lh) < 0.02 and abs(ea - la) < 0.02


def test_asian_quarter_line():
    M = score_matrix(1.5, 1.0)
    q = asian_handicap(M, "home", -0.75)
    a, b = asian_handicap(M, "home", -0.5), asian_handicap(M, "home", -1.0)
    assert abs(q["win"] - (a["win"] + b["win"]) / 2) < 1e-12
    assert abs(sum(q.values()) - 1) < 1e-12


def _simulate_league(seed=7, n_teams=20, seasons=3, mu=0.15, home=0.25, rho=-0.08):
    rng = np.random.default_rng(seed)
    teams = [f"T{i:02d}" for i in range(n_teams)]
    att = rng.normal(0, 0.25, n_teams)
    de = rng.normal(0, 0.20, n_teams)
    att -= att.mean()
    de -= de.mean()
    rows = []
    day = pd.Timestamp("2022-08-15")
    for s in range(seasons):
        for i in range(n_teams):
            for j in range(n_teams):
                if i == j:
                    continue
                lh = math.exp(mu + home + att[i] - de[j])
                la = math.exp(mu + att[j] - de[i])
                M = score_matrix(lh, la, rho)
                flat = rng.choice(M.size, p=M.ravel())
                x, y = divmod(flat, M.shape[1])
                rows.append((day + pd.Timedelta(days=int(rng.integers(0, 280)) + 365 * s), teams[i], teams[j], x, y))
    df = pd.DataFrame(rows, columns=["date", "home", "away", "hg", "ag"]).sort_values("date")
    return df, dict(zip(teams, att)), dict(zip(teams, de))


def test_dc_recovers_parameters():
    df, att, de = _simulate_league()
    ref = df["date"].max() + pd.Timedelta(days=1)
    m = fit_dc(df, ref, "TEST", half_life_days=1e6, ridge=0.01, fit_rho=True, window_days=5000)
    est_a = np.array([m.attack[t] for t in att])
    est_d = np.array([m.defence[t] for t in de])
    assert np.corrcoef(est_a, list(att.values()))[0, 1] > 0.9
    assert np.corrcoef(est_d, list(de.values()))[0, 1] > 0.85
    assert abs(m.home_adv - 0.25) < 0.08
    assert -0.25 < m.rho < 0.05


def test_devig_and_implied():
    p = devig([2.10, 3.40, 3.90])
    assert abs(p.sum() - 1) < 1e-9 and p[0] > p[2]
    M = score_matrix(1.55, 1.05, -0.06)
    h, d, a = prob_1x2(M)
    lh, la = implied_lambdas(h, d, a, prob_total_over(M, 2.5), rho=-0.06)
    assert abs(lh - 1.55) < 0.03 and abs(la - 1.05) < 0.03


def test_fees_match_polymarket_table():
    # 文档里体育类 100 股手续费：0.10→0.45，0.30→1.05，0.50→1.25
    assert taker_fee(100, 0.10) == pytest.approx(0.45)
    assert taker_fee(100, 0.30) == pytest.approx(1.05)
    assert taker_fee(100, 0.50) == pytest.approx(1.25)
    f = walk_book_buy([(0.52, 50), (0.50, 40), (0.55, 1000)], budget=60, rate=0.05)
    assert f.shares > 90 and f.worst_price == 0.55
    assert f.cost == pytest.approx(60, abs=1e-6)
    assert f.eff_price > f.avg_price


def test_kelly_single_and_joint():
    q, pe = 0.55, effective_price(0.48, 0.05)
    k1 = kelly_binary(q, pe)
    assert k1 == pytest.approx((q - pe) / (1 - pe))
    M = score_matrix(1.6, 1.0, -0.05)
    home = Outcome("home")
    pe_home = 0.45  # 明显低于模型概率
    r = [return_matrix(home.mask(M.shape[0]), pe_home)]
    s = kelly_joint(M, r)
    assert s[0] == pytest.approx(kelly_binary(home.prob(M), pe_home), abs=2e-3)
    # 两注相关：联合解的增长率不低于只下单注
    over = Outcome("total_over", line=2.5)
    r2 = r + [return_matrix(over.mask(M.shape[0]), 0.40)]
    s2 = kelly_joint(M, r2)
    assert expected_log_growth(M, r2, s2) >= expected_log_growth(M, r, s) - 1e-9
    assert s2.sum() < 0.99
