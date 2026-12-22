import math

import numpy as np
import pandas as pd
import pytest

from blpoly.model.dixon_coles import fit_dixon_coles, priors_for_new_teams
from blpoly.model.market_implied import devig_power, implied_lambdas
from blpoly.model.markets import MarketSpec, one_x_two, price, settlement
from blpoly.model.score_matrix import score_matrix
from blpoly.model.simulate import simulate_league


@pytest.fixture(scope="module")
def m():
    return score_matrix(1.7, 1.1, -0.08)


def test_matrix_and_1x2_sum(m):
    assert m.sum() == pytest.approx(1.0)
    assert sum(one_x_two(m)) == pytest.approx(1.0)


def test_complements(m):
    sp = MarketSpec("spread", -1.5, "home")
    assert price(m, sp)["p_win"] + price(m, sp.complement())["p_win"] == pytest.approx(1.0)
    assert price(m, MarketSpec("total_over", 2.5))["p_win"] + price(m, MarketSpec("total_under", 2.5))["p_win"] == pytest.approx(1.0)
    assert sp.complement().label("A", "B") == "B +1.5"


def test_spread_and_btts_by_hand(m):
    i, j = np.meshgrid(np.arange(m.shape[0]), np.arange(m.shape[0]), indexing="ij")
    assert price(m, MarketSpec("spread", -1.5, "home"))["p_win"] == pytest.approx(m[(i - j) >= 2].sum())
    assert price(m, MarketSpec("spread", 1.5, "away"))["p_win"] == pytest.approx(m[(j - i) >= -1].sum())
    assert price(m, MarketSpec("btts_yes"))["p_win"] == pytest.approx(m[1:, 1:].sum())
    assert price(m, MarketSpec("team_over", 1.5, "home"))["p_win"] == pytest.approx(m[2:, :].sum())
    assert price(m, MarketSpec("team_over", 0.5, "away"))["p_win"] == pytest.approx(m[:, 1:].sum())


def test_asian_whole_and_quarter_lines(m):
    h, d, a = one_x_two(m)
    q = price(m, MarketSpec("spread", -0.25, "home"))
    assert q["p_win"] == pytest.approx(h)
    assert q["p_push"] == pytest.approx(0.5 * d)
    w = price(m, MarketSpec("spread", -1.0, "home"))
    i, j = np.meshgrid(np.arange(m.shape[0]), np.arange(m.shape[0]), indexing="ij")
    assert w["p_win"] == pytest.approx(m[(i - j) >= 2].sum())
    assert w["p_push"] == pytest.approx(m[(i - j) == 1].sum())
    win, push = settlement(MarketSpec("total_over", 2.75), m.shape[0])
    assert win[2, 1] == 0.5 and push[2, 1] == 0.5  # 正好 3 球：2.5 那一半赢、3.0 那一半退本
    with pytest.raises(ValueError):
        MarketSpec("total_over", 2.3)


def test_devig_and_implied_lambdas(m):
    p = devig_power([1.80, 3.90, 4.60])
    assert p.sum() == pytest.approx(1.0) and p[0] > p[2] > 0
    h, _, a = one_x_two(m)
    po = price(m, MarketSpec("total_over", 2.5))["p_win"]
    lh, la, rmse = implied_lambdas(h, a, po, 2.5, -0.08)
    assert lh == pytest.approx(1.7, abs=0.02) and la == pytest.approx(1.1, abs=0.02) and rmse < 1e-3


@pytest.fixture(scope="module")
def sim():
    return simulate_league(seasons=4, seed=5)


def test_dixon_coles_recovers_truth(sim):
    df, truth = sim
    model = fit_dixon_coles(df, half_life_days=720, kappa=1.0)
    idx = [model.teams.index(t) for t in truth["teams"]]
    assert np.corrcoef(model.attack[idx], truth["attack"])[0, 1] > 0.8
    assert np.corrcoef(model.defence[idx], truth["defence"])[0, 1] > 0.8
    assert model.home_adv == pytest.approx(truth["home_adv"], abs=0.1)
    assert -0.3 < model.rho < 0.2
    c = model.log_lambda_cov("Team00", "Team01")
    assert c.shape == (2, 2) and np.all(np.linalg.eigvalsh(c) >= -1e-12)


def test_xg_blend_and_new_team_priors(sim):
    df, _ = sim
    m1 = fit_dixon_coles(df, xg_weight=0.6)
    assert all(np.isfinite(m1.lambdas("Team00", "Team01")))
    prev = fit_dixon_coles(df)
    current = [t for t in prev.teams if t not in ("Team00", "Team01")] + ["Newcomer"]
    pri = priors_for_new_teams(prev, current)
    r = prev.ratings().set_index("team")
    assert pri["Newcomer"][0] == pytest.approx(r.loc[["Team00", "Team01"], "attack"].mean())
    m2 = fit_dixon_coles(df, priors=pri, extra_teams=["Newcomer"])
    k = m2.teams.index("Newcomer")
    assert m2.attack[k] == pytest.approx(pri["Newcomer"][0], abs=1e-6)  # 没有比赛 → 完全等于先验


def test_time_cutoff_excludes_future(sim):
    df, _ = sim
    cut = df["date"].iloc[len(df) // 2]
    model = fit_dixon_coles(df, ref_date=cut)
    assert model.n_matches == int((df["date"] < cut).sum())


def test_negated_labels_read_naturally():
    from blpoly.model.markets import MarketSpec

    assert MarketSpec("btts_yes", negate=True).label() == "双方不都进球"
    assert MarketSpec("total_over", 2.5, negate=True).label() == "总进球 小 2.5"
    assert MarketSpec("team_over", 1.5, "away", negate=True).label("A", "B") == "B 进球 小 1.5"
    assert MarketSpec("total_over", 3.0, negate=True).label() == "非（总进球 大 3）"  # 整数线有走水，不能直接说成小球
    assert MarketSpec("spread", -1.5, "home", negate=True).label("A", "B") == "B +1.5"


def test_goal_glm_features_and_prediction():
    """特征进球回归：赛前特征不含当场信息；能训练并给出未赛比赛的正的预期进球，主队平均更高。"""
    import numpy as np
    import pandas as pd

    from blpoly.model.goal_glm import FeatureBuilder, glm_lambdas
    from blpoly.model.simulate import simulate_league

    hist, _ = simulate_league(seasons=4, seed=3, league="BL1")
    for c in ("hs", "as_", "hst", "ast", "hc", "ac"):
        if c not in hist.columns:
            hist[c] = np.nan
    F = FeatureBuilder().process(hist)
    first = F.iloc[0]
    assert np.isnan(first["h_gf_s"]) and first["h_n"] == 0  # 第一场之前没有状态
    t = hist.iloc[0]["home"]
    later = F[(F["home"] == t) | (F["away"] == t)].iloc[1]
    side = "h" if later["home"] == t else "a"
    assert later[f"{side}_n"] == 1  # 只计入了之前的一场
    dc_hist = hist[["date", "home", "away"]].assign(lam_h=1.5, lam_a=1.1)
    teams = sorted(set(hist["home"]))
    day = hist["date"].max() + pd.Timedelta(days=7)
    fixtures = [(teams[i], teams[i + 1], day) for i in range(0, 10, 2)]
    lams = glm_lambdas(hist, dc_hist, fixtures, {(h, a): (1.5, 1.1) for h, a, _ in fixtures}, train_start=str(hist["date"].min().date()))
    vals = np.array(list(lams.values()))
    assert vals.shape == (5, 2) and np.isfinite(vals).all() and (vals > 0).all()
    assert vals[:, 0].mean() > vals[:, 1].mean()
