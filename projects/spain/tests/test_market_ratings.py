"""市场评分：从收盘赔率反解 λ、拟合攻防、拉伸、和进球模型融合。"""
import math

import numpy as np
import pandas as pd

from lpoly.model.dixon_coles import DCModel
from lpoly.model.market_ratings import add_implied_lambdas, build_final_model, fit_market_ratings, stretch_model

TEAMS = ["A", "B", "C", "D", "E", "F"]
ATT = dict(zip(TEAMS, [0.35, 0.20, 0.05, -0.05, -0.20, -0.35]))
DEF = dict(zip(TEAMS, [0.30, 0.15, 0.0, -0.05, -0.15, -0.25]))
MU, H = 0.10, 0.25


def synthetic(n_rounds=12, start="2026-01-01"):
    rows, day = [], pd.Timestamp(start)
    for r in range(n_rounds):
        for i, h in enumerate(TEAMS):
            for a in TEAMS[i + 1:]:
                hh, aa = (h, a) if r % 2 == 0 else (a, h)
                lh = math.exp(MU + H + ATT[hh] - DEF[aa])
                la = math.exp(MU + ATT[aa] - DEF[hh])
                rows.append({"div": "SP1", "date": day, "home": hh, "away": aa, "imp_lh": lh, "imp_la": la})
        day += pd.Timedelta(days=7)
    return pd.DataFrame(rows)


def test_fit_recovers_ratings():
    df = synthetic()
    m = fit_market_ratings(df, df["date"].max() + pd.Timedelta(days=1), "SP1", half_life_days=60, ridge=1e-6)
    for h in TEAMS:
        for a in TEAMS:
            if h != a:
                lh, la = m.lambdas(h, a)
                assert abs(lh - math.exp(MU + H + ATT[h] - DEF[a])) < 1e-6
                assert abs(la - math.exp(MU + ATT[a] - DEF[h])) < 1e-6
    assert abs(m.home_adv - H) < 1e-6 and m.meta["kind"] == "market"


def test_ridge_pulls_newcomer_to_prior_and_only_past_data_used():
    df = synthetic()
    cut = df["date"].min() + pd.Timedelta(days=28)
    m = fit_market_ratings(df, cut, "SP1", ridge=0.5, priors={"Z": (-0.2, -0.15)}, min_matches=10)
    assert m.meta["n_matches"] == int((df["date"] < cut).sum())       # 不偷看 ref_date 之后的比赛
    assert m.rating("Z") == (-0.2, -0.15) or abs(m.attack["Z"] + 0.2) < 1e-9
    assert fit_market_ratings(df.head(5), cut, "SP1") is None          # 比赛太少


def test_stretch_keeps_level_and_widens_gaps():
    m = fit_market_ratings(synthetic(), "2026-06-01", "SP1", ridge=1e-6)
    s = stretch_model(m, 1.1)
    base = [math.log(x) for h in TEAMS for a in TEAMS if h != a for x in m.lambdas(h, a)]
    new = [math.log(x) for h in TEAMS for a in TEAMS if h != a for x in s.lambdas(h, a)]
    assert abs(np.mean(base) - np.mean(new)) < 1e-9                     # 平均进球水平不变
    assert abs(np.std(new) / np.std(base) - 1.1) < 1e-9                 # 强弱差距放大 10%
    assert stretch_model(m, 1.0) is m


def test_build_final_model():
    mk = fit_market_ratings(synthetic(), "2026-06-01", "SP1", ridge=1e-6)
    dc = DCModel(division="SP1", attack={"A": 0.0, "B": 0.0}, defence={"A": 0.0, "B": 0.0}, mu=0.2, home_adv=0.3,
                 rho=-0.1, draw_infl=0.05, eff_matches={"A": 30.0, "B": 25.0})
    mrc = {"enabled": True, "stretch": 1.0, "dc_weight": 0.0, "rho": -0.05, "draw_infl": 0.0}
    f = build_final_model(dc, mk, mrc)
    assert f.lambdas("A", "F") == mk.lambdas("A", "F") or abs(f.lambdas("A", "F")[0] - mk.lambdas("A", "F")[0]) < 1e-9
    assert f.rho == -0.05 and f.draw_infl == 0.0 and f.eff_matches == dc.eff_matches and f.meta["base"] == "market"
    half = build_final_model(dc, mk, {**mrc, "dc_weight": 0.5})
    lh = half.lambdas("A", "B")[0]
    assert abs(math.log(lh) - 0.5 * (math.log(dc.lambdas("A", "B")[0]) + math.log(mk.lambdas("A", "B")[0]))) < 1e-9
    assert build_final_model(dc, None, mrc) is dc


def test_add_implied_lambdas():
    df = pd.DataFrame({"odds_h": [1.80, np.nan], "odds_d": [3.6, 3.3], "odds_a": [4.8, 3.0],
                       "odds_o25": [1.85, 2.0], "odds_u25": [2.0, 1.85]})
    out = add_implied_lambdas(df)
    assert out.loc[0, "imp_lh"] > out.loc[0, "imp_la"] > 0 and np.isnan(out.loc[1, "imp_lh"])
    out.loc[0, "imp_lh"] = 9.9                                           # 已有的不重算
    assert add_implied_lambdas(out).loc[0, "imp_lh"] == 9.9


def test_priced_fraction_for_absences():
    """长期缺阵已经反映在近期赔率里：按市场评分的时间权重算缺席占比。"""
    from lpoly.pipeline import Pipeline
    pres = [(3.0, {"Isi Palazón", "Pathé Ciss"}), (10.0, {"Isi Palazón"}), (17.0, {"Isi Palazón", "Pathé Ciss"})]
    f = Pipeline.priced_fraction("Ciss", pres, 20)
    w = [0.5 ** (a / 20) for a, _ in pres]
    assert abs(f - w[1] / sum(w)) < 1e-12                               # 只缺了中间一场
    assert Pipeline.priced_fraction("Isi", pres, 20) == 0.0              # 一直在踢：新伤，全额调整
    assert Pipeline.priced_fraction("Falcao", pres, 20) == 1.0           # 一直没上场：早已计入
    assert Pipeline.priced_fraction("Isi", None, 20) is None
