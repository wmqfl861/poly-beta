import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson

from engpoly.model.availability import PlayerAvail, team_lineup_adjustment
from engpoly.model.calibration import IsotonicCalibrator, rps
from engpoly.model.dixon_coles import fit_dixon_coles, promotion_priors, simulate_league
from engpoly.model.market_implied import blend_lambdas, devig, devig_power, implied_lambdas
from engpoly.model.markets import Selection, asian_expected_return, one_x_two, payoff_matrix, prob, summary
from engpoly.model.score_matrix import (RedCardParams, dc_matrix, expected_remaining, matrix_means,
                                        red_card_mixture)

AV_CFG = {
    "replacement_ratio": {"GK": 0.9, "DEF": 0.7, "MID": 0.6, "FWD": 0.55},
    "defence_impact": {"GK": 0.06, "DEF": 0.025, "MID": 0.01, "FWD": 0.0},
    "returning_efficiency": 0.8, "base_recent_weight": 0.3,
    "own_attack_cap": [-0.25, 0.15], "opp_attack_cap": [-0.10, 0.25],
    "role_defaults": {"attack": {"key": 0.06, "regular": 0.03, "rotation": 0.01, "fringe": 0.0, "unknown": 0.015},
                      "defence": {"key": 0.03, "regular": 0.015, "rotation": 0.005, "fringe": 0.0, "unknown": 0.008},
                      "gk_first_choice": 0.06},
    "duration_weight": {"new": 1.0, "recent": 1.0, "long_term": 0.6, "unknown": 1.0},
}


# ---------------------------------------------------------------- score matrix
def test_dc_matrix_normalised_and_independent_when_rho_zero():
    m = dc_matrix(1.6, 1.1, 0.0, 15)
    assert abs(m.sum() - 1) < 1e-12
    expect = np.outer(poisson.pmf(range(16), 1.6), poisson.pmf(range(16), 1.1))
    assert np.allclose(m, expect / expect.sum(), atol=1e-12)


def test_dc_rho_shifts_low_scores_only():
    a, b = dc_matrix(1.4, 1.2, 0.0), dc_matrix(1.4, 1.2, -0.1)
    assert b[0, 0] > a[0, 0] and b[1, 1] > a[1, 1] and b[1, 0] < a[1, 0]
    assert abs(b[3, 2] / a[3, 2] - 1) < 0.01  # 其他比分只因归一化略变


def test_red_card_mixture_preserves_means_at_baseline():
    lh, la = 1.5, 1.2
    p = 0.065
    rc = RedCardParams(p_home=p, p_away=p, baseline_p=p)
    m = red_card_mixture(lh, la, 0.0, rc)
    mh, ma = matrix_means(m)
    assert abs(mh - lh) / lh < 0.01 and abs(ma - la) / la < 0.01
    # 高红牌风险的主队：主队期望进球下降，客队上升
    m2 = red_card_mixture(lh, la, 0.0, RedCardParams(p_home=0.2, p_away=p, baseline_p=p))
    mh2, ma2 = matrix_means(m2)
    assert mh2 < mh and ma2 > ma
    assert abs(mh2 / mh - 1) < 0.05  # 量级小：几个百分点


def test_expected_remaining_between_0_and_1():
    r = expected_remaining((0.06, 0.10, 0.14, 0.18, 0.24, 0.28))
    assert 0.2 < r < 0.5


# ---------------------------------------------------------------- markets
def test_market_identities():
    m = dc_matrix(1.7, 0.9, -0.07)
    h, d, a = one_x_two(m)
    assert abs(h + d + a - 1) < 1e-12
    for L in (0.5, 1.5, 2.5, 3.5):
        assert abs(prob(m, Selection("total_over", line=L)) + prob(m, Selection("total_under", line=L)) - 1) < 1e-12
        assert abs(prob(m, Selection("team_over", "home", L)) + prob(m, Selection("team_under", "home", L)) - 1) < 1e-12
    for L in (-1.5, -2.5):
        ph = prob(m, Selection("spread", "home", L))
        pa = prob(m, Selection("spread", "away", -L))
        assert abs(ph + pa - 1) < 1e-12
    # 主队 -0.5 赢盘 = 主胜
    assert abs(prob(m, Selection("spread", "home", -0.5)) - h) < 1e-12
    # 双进
    i, j = np.indices(m.shape)
    assert abs(prob(m, Selection("btts_yes")) - m[(i > 0) & (j > 0)].sum()) < 1e-12
    # 单队大小球 = 边际泊松（ρ 只改 0/1 比分，所以 2 球以上的边际不变）
    m0 = dc_matrix(1.7, 0.9, 0.0)
    assert abs(prob(m0, Selection("team_over", "home", 1.5)) - (1 - poisson.cdf(1, 1.7))) < 1e-9


def test_asian_handicap_quarter_and_push():
    m = dc_matrix(1.5, 1.1, -0.05)
    odds = 1.95
    # 0 球（平手盘）：平局退款
    h, d, a = one_x_two(m)
    assert abs(asian_expected_return(m, Selection("spread", "home", 0.0), odds) - (h * (odds - 1) - a)) < 1e-12
    # -0.25 = 一半平手 + 一半 -0.5
    ev_q = asian_expected_return(m, Selection("spread", "home", -0.25), odds)
    ev_0 = asian_expected_return(m, Selection("spread", "home", 0.0), odds)
    ev_h = asian_expected_return(m, Selection("spread", "home", -0.5), odds)
    assert abs(ev_q - 0.5 * (ev_0 + ev_h)) < 1e-12
    # 整数线走盘时 payoff = 0.5（二元合约按 50/50 结算）
    pay = payoff_matrix(Selection("total_over", line=2.0), 16)
    assert pay[1, 1] == 0.5 and pay[2, 1] == 1.0 and pay[1, 0] == 0.0


# ---------------------------------------------------------------- dixon coles
def test_dixon_coles_recovers_strengths():
    teams = [f"T{i:02d}" for i in range(20)]
    df, truth = simulate_league(teams, seasons=3, seed=11)
    p = fit_dixon_coles(df, df["date"].max() + pd.Timedelta(days=1), "SIM", half_life_days=5000, ridge=0.5,
                        goals_weight=0.4)
    at = np.array([truth[t][0] for t in teams])
    ah = np.array([p.attack[t] for t in teams])
    dt = np.array([truth[t][1] for t in teams])
    dh = np.array([p.defence[t] for t in teams])
    assert np.corrcoef(at, ah)[0, 1] > 0.9 and np.corrcoef(dt, dh)[0, 1] > 0.9
    assert 0.1 < p.home_adv < 0.35
    assert -0.25 <= p.rho <= 0.1


def test_dixon_coles_uses_only_past_and_priors_for_new_team():
    teams = [f"T{i:02d}" for i in range(12)]
    df, _ = simulate_league(teams, seasons=2, seed=2)
    cut = df["date"].iloc[len(df) // 2]
    p = fit_dixon_coles(df, cut, "SIM", priors={"NEWBIE": (-0.3, -0.2)}, extra_teams=["NEWBIE"])
    assert p.n_matches == int((df["date"] < cut).sum())
    a, d = p.team_params("NEWBIE")
    assert abs(a + 0.3) < 0.05 and abs(d + 0.2) < 0.05
    lh_new, _ = p.lambdas("NEWBIE", "T00")
    lh_old, _ = p.lambdas("T01", "T00")
    assert lh_new < lh_old * 1.5


def test_promotion_priors():
    pri = {"promoted": {"attack": -0.1, "defence": -0.1}, "relegated": {"attack": 0.2, "defence": 0.2}}
    out = promotion_priors("ELC", ["A", "B", "C"], prev_same_league=["A"], prev_upper_league=["B"], cfg_priors=pri)
    assert out == {"B": (0.2, 0.2), "C": (-0.1, -0.1)}


# ---------------------------------------------------------------- market implied
def test_devig_sums_to_one_and_power_handles_longshots():
    odds = [1.55, 4.2, 6.5]
    for method in ("power", "multiplicative", "shin"):
        p = devig(odds, method)
        assert abs(sum(p) - 1) < 1e-9
    pp, pm = devig_power(odds), devig(odds, "multiplicative")
    assert pp[2] < pm[2]  # 幂函数法给冷门更低的概率


def test_implied_lambdas_round_trip():
    lh, la, rho = 1.75, 0.95, -0.06
    m = dc_matrix(lh, la, rho, 12)
    h, d, a = one_x_two(m)
    po = prob(m, Selection("total_over", line=2.5))
    eh, ea = implied_lambdas(h, d, a, po, rho=rho)
    assert abs(eh - lh) < 0.02 and abs(ea - la) < 0.02


def test_blend_lambdas_fresh_news_not_diluted():
    model, market = (1.4, 1.2), (1.5, 1.1)
    fresh = (math.log(0.9), 0.0)
    base = blend_lambdas(model, market, 0.35)
    withnews = blend_lambdas((1.4 * 0.9, 1.2), market, 0.35, fresh)
    assert abs(withnews[0] / base[0] - 0.9) < 1e-9  # 新消息的影响完整保留
    assert blend_lambdas(model, None, 0.35) == model


# ---------------------------------------------------------------- availability
def test_availability_relative_to_rating_window():
    # 主力前锋本场缺阵：本队进攻下降
    star = PlayerAvail("Star", "X", "FWD", xgi90=0.7, minutes_share=0.9, recent_share=0.95, play_prob=0.0)
    adj = team_lineup_adjustment("X", [star], 2.2, AV_CFG)
    assert -0.15 < adj.own_attack_log < -0.08
    # 长期伤员（评分窗口里本来就很少上场）继续缺阵：几乎不调整
    longterm = PlayerAvail("LT", "X", "FWD", xgi90=0.7, minutes_share=0.05, recent_share=0.0, play_prob=0.0)
    adj2 = team_lineup_adjustment("X", [longterm], 2.2, AV_CFG)
    assert abs(adj2.own_attack_log) < 0.01
    # 门将缺阵：对手进攻上升
    gk = PlayerAvail("GK1", "X", "GK", xgi90=0.0, minutes_share=1.0, recent_share=1.0, play_prob=0.0)
    adj3 = team_lineup_adjustment("X", [gk], 2.2, AV_CFG)
    assert 0.04 < adj3.opp_attack_log < 0.07


def test_availability_role_based_and_caps():
    ps = [PlayerAvail(f"P{k}", "Y", "FWD", play_prob=0.0, importance="key") for k in range(10)]
    adj = team_lineup_adjustment("Y", ps, None, AV_CFG)
    assert abs(adj.own_attack_log - math.log(0.75)) < 1e-9  # 触发 −25% 上限
    ret = PlayerAvail("Back", "Y", "MID", play_prob=1.0, importance="key", returning=True)
    adj2 = team_lineup_adjustment("Y", [ret], None, AV_CFG)
    assert adj2.own_attack_log > 0


def test_fresh_flag_tracks_news_after_snapshot():
    snap = pd.Timestamp("2026-12-06T10:00:00Z")
    p_old = PlayerAvail("Old", "Z", "FWD", xgi90=0.5, minutes_share=0.9, play_prob=0.0,
                        info_utc=pd.Timestamp("2026-12-05T10:00:00Z"))
    p_new = PlayerAvail("New", "Z", "MID", xgi90=0.4, minutes_share=0.9, play_prob=0.0,
                        info_utc=pd.Timestamp("2026-12-06T12:00:00Z"))
    adj = team_lineup_adjustment("Z", [p_old, p_new], 2.0, AV_CFG, snap)
    assert adj.fresh_own_log < 0 and adj.fresh_own_log > adj.own_attack_log


# ---------------------------------------------------------------- calibration
def test_isotonic_calibrator_monotone_and_identity_when_small():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 4000)
    y = (rng.uniform(size=p.size) < np.clip(p * 0.8 + 0.1, 0, 1)).astype(float)
    cal = IsotonicCalibrator(min_samples=500)
    cal.fit("totals", p, y)
    xs = np.linspace(0.05, 0.95, 19)
    ys = [cal.transform("totals", x) for x in xs]
    assert all(b >= a - 1e-12 for a, b in zip(ys, ys[1:]))
    assert abs(cal.transform("totals", 0.9) - 0.82) < 0.06
    small = IsotonicCalibrator(min_samples=500)
    small.fit("btts", p[:100], y[:100])
    assert small.transform("btts", 0.37) == 0.37


def test_rps_perfect_and_worst():
    P = np.array([[1, 0, 0], [0, 0, 1]], float)
    assert rps(P, np.array([0, 2])) == 0
    assert rps(np.array([[0, 0, 1.0]]), np.array([0])) == 1
