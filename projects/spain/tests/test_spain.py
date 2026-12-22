"""西班牙专项部件：比分形状校正、主客分开的转化率、各队主场优势（可选）、滚动回测里的 θ。"""
import math

import numpy as np
import pandas as pd
import pytest

from lpoly.model.dixon_coles import DCModel, fit_dc
from lpoly.model.score_matrix import btts_shape, score_matrices, score_matrix
from lpoly.model.shot_models import combine_models
from lpoly.model.spain import fit_btts_tilt, rolling_tilt, tilt_from_preds


def _classes(M):
    i, j = np.indices(M.shape)
    return M[i > j].sum(), M[i == j].sum(), M[i < j].sum(), M[(i > 0) & (j > 0)].sum()


def test_btts_shape_keeps_1x2_and_raises_btts():
    M = score_matrix(1.45, 1.05, -0.06, 0.05)
    T = btts_shape(M, 0.2)
    h0, d0, a0, b0 = _classes(M)
    h1, d1, a1, b1 = _classes(T)
    assert T.sum() == pytest.approx(1.0)
    assert (h1, d1, a1) == pytest.approx((h0, d0, a0), abs=1e-12)
    assert b1 > b0 + 0.03
    assert btts_shape(M, 0.0) is M
    assert _classes(btts_shape(M, -0.2))[3] < b0


def test_score_matrices_matches_scalar_version():
    rng = np.random.default_rng(1)
    lh, la = rng.uniform(0.5, 2.5, 6), rng.uniform(0.4, 2.0, 6)
    rho, di, th = rng.uniform(-0.1, 0.05, 6), rng.uniform(0, 0.2, 6), rng.uniform(-0.2, 0.3, 6)
    V = score_matrices(lh, la, rho, di, 10, th)
    for k in range(6):
        assert np.abs(V[k] - score_matrix(lh[k], la[k], rho[k], di[k], 10, th[k])).max() < 1e-12


def test_fit_btts_tilt_recovers_theta():
    rng = np.random.default_rng(7)
    n, true = 6000, 0.25
    lh, la = rng.uniform(0.8, 2.0, n), rng.uniform(0.6, 1.6, n)
    M = score_matrices(lh, la, -0.05, 0.0, 10, true)
    flat = M.reshape(n, -1)
    cells = np.array([rng.choice(flat.shape[1], p=row / row.sum()) for row in flat])
    hg, ag = cells // 11, cells % 11
    est = fit_btts_tilt(lh, la, -0.05, 0.0, hg, ag, np.ones(n), ridge=0.0)
    assert est == pytest.approx(true, abs=0.06)


def _oos_frame(theta, n=900, seed=3, start="2023-08-01"):
    rng = np.random.default_rng(seed)
    lh, la = rng.uniform(0.9, 1.9, n), rng.uniform(0.7, 1.5, n)
    M = score_matrices(lh, la, -0.04, 0.0, 10, theta).reshape(n, -1)
    cells = np.array([rng.choice(121, p=row / row.sum()) for row in M])
    dates = pd.Timestamp(start) + pd.to_timedelta(np.sort(rng.integers(0, 900, n)), unit="D")
    return pd.DataFrame({"div": "SP2", "date": dates, "lh": lh, "la": la, "rho": -0.04, "draw_infl": 0.0,
                         "hg": cells // 11, "ag": cells % 11})


def test_tilt_from_preds_uses_only_past_and_needs_enough_matches():
    P = _oos_frame(0.3)
    ref = P["date"].iloc[600]
    th = tilt_from_preds(P, ref, half_life=365, window_days=1100, ridge=0.1, min_matches=300)
    assert th is not None and 0.05 < th < 0.6
    # 未来的比赛不影响结果
    later = P.copy()
    later.loc[later["date"] >= ref, ["hg", "ag"]] = 0
    assert tilt_from_preds(later, ref, 365, 1100, 0.1, 300) == pytest.approx(th)
    assert tilt_from_preds(P, P["date"].iloc[100], 365, 1100, 0.1, 300) is None


def test_rolling_tilt_is_zero_until_history_exists():
    P = _oos_frame(0.3)
    s = rolling_tilt(P, 365, 1100, 0.1, 300)
    assert (s[P["date"] < P["date"].iloc[300]] == 0).all()
    assert s.iloc[-1] > 0.05


def _stat_model(home_adv, conv_h, conv_a):
    m = DCModel("SP2", {"A": 0.1, "B": -0.1}, {"A": 0.0, "B": 0.0}, mu=2.0, home_adv=home_adv)
    m.meta.update({"stat": "shots", "conversion": (conv_h + conv_a) / 2, "conv_home": conv_h, "conv_away": conv_a})
    return m


def test_split_conversion_moves_home_advantage():
    goals = DCModel("SP2", {"A": 0.1, "B": -0.1}, {"A": 0.0, "B": 0.0}, mu=0.1, home_adv=0.3)
    part = _stat_model(0.2, 0.106, 0.100)
    pooled = combine_models(goals, [(part, 0.103, 0.4)])
    split = combine_models(goals, [(part, 0.103, 0.4)], split_conversion=True)
    assert split.home_adv - pooled.home_adv == pytest.approx(0.4 * math.log(0.106 / 0.100))
    assert split.mu == pytest.approx(0.6 * 0.1 + 0.4 * (2.0 + math.log(0.100)))
    # 主客平均的进球水平几乎不变
    lp, ls = pooled.lambdas("A", "B"), split.lambdas("A", "B")
    assert sum(ls) == pytest.approx(sum(lp), rel=0.02)
    assert ls[0] > lp[0] and ls[1] < lp[1]


def test_team_home_advantage_is_optional():
    rng = np.random.default_rng(5)
    teams = [f"T{i}" for i in range(8)]
    rows, day = [], pd.Timestamp("2025-08-01")
    for rnd in range(60):
        for i, h in enumerate(teams):
            for a in teams[i + 1:]:
                hh, aa = (h, a) if rnd % 2 == 0 else (a, h)
                boost = 0.6 if hh == "T0" else 0.0
                rows.append({"date": day, "home": hh, "away": aa,
                             "hg": rng.poisson(math.exp(0.1 + 0.25 + boost / 2)), "ag": rng.poisson(math.exp(0.1 - boost / 2))})
        day += pd.Timedelta(days=7)
    d = pd.DataFrame(rows)
    plain = fit_dc(d, day, "SP1", half_life_days=1e6, ridge=1.0)
    assert plain.team_home == {}
    m = fit_dc(d, day, "SP1", half_life_days=1e6, ridge=1.0, team_ha_ridge=2.0)
    others = [v for t, v in m.team_home.items() if t != "T0"]
    assert m.team_home["T0"] - np.mean(others) > 0.25        # 收缩后小于真实值 0.6，但明显最大
    assert m.team_home["T0"] == max(m.team_home.values())
    lh0, la0 = DCModel(**{**m.__dict__, "team_home": {}}).lambdas("T0", "T1")
    lh1, la1 = m.lambdas("T0", "T1")
    assert lh1 > lh0 and la1 < la0


def test_walk_forward_estimates_shape_only_from_the_past():
    from lpoly import backtest as bt
    from lpoly.config import DEFAULTS
    from lpoly.demo import simulate
    import copy
    res, _, _ = simulate(np.random.default_rng(11), seasons=(2022, 2023, 2024, 2025))
    mc = copy.deepcopy(DEFAULTS["model"])
    mc["shot_models"]["enabled"] = False
    mc["spain"]["btts_shape"].update({"min_matches": 200})
    P = bt.walk_forward(res, "SP1", "2025-08-01", "2026-12-01", mc, None, None, 14)
    assert len(P) and "btts_tilt" in P and P["date"].min() >= pd.Timestamp("2025-08-01")
    assert (P["btts_tilt"] != 0).any()
    M = score_matrices(P["lh"], P["la"], P["rho"], P["draw_infl"], 10, P["btts_tilt"])
    i, j = np.indices(M.shape[1:])
    assert np.allclose(P["p_btts"], (M * ((i > 0) & (j > 0))).sum((1, 2)))
    mc["spain"]["btts_shape"]["enabled"] = False
    Q = bt.walk_forward(res, "SP1", "2025-08-01", "2026-12-01", mc, None, None, 14)
    assert (Q["btts_tilt"] == 0).all() and np.allclose(Q[["p_home", "p_draw", "p_away"]], P[["p_home", "p_draw", "p_away"]])
