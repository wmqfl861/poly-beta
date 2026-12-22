"""射正/射门评分、模型混合、强弱放大，以及价值回测。"""
import json
import math

import numpy as np
import pandas as pd
import pytest

from lpoly.backtest import value_study
from lpoly.model.dixon_coles import DCModel, fit_dc
from lpoly.model.shot_models import combine_models, fit_own_model, has_shot_data

TEAMS = ["A", "B", "C", "D", "E", "F"]


def _sim(n_rounds=40, seed=1):
    rng = np.random.default_rng(seed)
    att = dict(zip(TEAMS, [0.3, 0.15, 0.0, 0.0, -0.15, -0.3]))
    rows, day = [], pd.Timestamp("2024-08-15")
    for r in range(n_rounds):
        perm = rng.permutation(TEAMS)
        for i in range(0, 6, 2):
            h, a = perm[i], perm[i + 1]
            sh = rng.poisson(4.5 * math.exp(att[h] - att[a] + 0.15))
            sa = rng.poisson(4.5 * math.exp(att[a] - att[h]))
            rows.append({"date": day, "home": h, "away": a, "h_sot": sh, "a_sot": sa,
                         "h_shots": sh * 3 + rng.poisson(2), "a_shots": sa * 3 + rng.poisson(2),
                         "hg": rng.binomial(sh, 0.3), "ag": rng.binomial(sa, 0.3), "season": 2024})
        day += pd.Timedelta(days=7)
    return pd.DataFrame(rows), day


def test_combine_is_log_mixture_and_stretch():
    df, ref = _sim()
    g = fit_dc(df, ref, "SP2", half_life_days=240, ridge=1.0, fit_rho=False)
    s = fit_dc(df.assign(hg=df.h_sot, ag=df.a_sot), ref, "SP2", half_life_days=60, ridge=1.0, fit_rho=False)
    t = fit_dc(df.assign(hg=df.h_shots, ag=df.a_shots), ref, "SP2", half_life_days=60, ridge=1.0, fit_rho=False)
    m = combine_models(g, [(s, 0.3, 0.3), (t, 0.1, 0.2)])
    for h, a in (("A", "F"), ("D", "B")):
        want = [0.5 * math.log(x) + 0.3 * (math.log(y) + math.log(0.3)) + 0.2 * (math.log(z) + math.log(0.1))
                for x, y, z in zip(g.lambdas(h, a), s.lambdas(h, a), t.lambdas(h, a))]
        assert np.allclose(np.log(m.lambdas(h, a)), want)
    m2 = combine_models(g, [(s, 0.3, 0.3), (t, 0.1, 0.2)], stretch=1.1)
    l1, l2 = np.log(m.lambdas("A", "F")), np.log(m2.lambdas("A", "F"))
    assert math.isclose(l1.mean(), l2.mean()) and math.isclose(l2[0] - l2[1], 1.1 * (l1[0] - l1[1]))
    assert m2.meta["base"] == "own" and m2.meta["w_goals"] == 0.5
    with pytest.raises(ValueError):
        combine_models(g, [(s, 0.3, 0.8), (t, 0.1, 0.3)])


def test_fit_own_model_and_old_json(tmp_path):
    df, ref = _sim()
    g = fit_dc(df, ref, "SP2", half_life_days=240, ridge=1.0, fit_rho=False)
    cfg = {"enabled": True, "ridge": 1.0, "SP2": {"w_sot": 0.3, "hl_sot": 60, "w_shots": 0.2, "hl_shots": 60,
                                                   "stretch": 1.1}}
    m = fit_own_model(df, ref, "SP2", g, cfg)
    assert m is not g and m.stretch == 1.1 and [p["stat"] for p in m.meta["parts"]] == ["sot", "shots"]
    assert 0.25 < m.meta["parts"][0]["conversion"] < 0.35            # 进球 ≈ 射正 × 0.3
    la, lf = m.lambdas("A", "F")
    assert la > lf
    assert fit_own_model(df, ref, "SP2", g, {**cfg, "enabled": False}) is g
    assert fit_own_model(df.drop(columns=["h_sot", "a_sot"]), ref, "SP2", g, cfg) is g and not has_shot_data(df.iloc[:10])
    # 旧版保存的模型文件没有 stretch 字段，读出来按 1.0
    m.save(tmp_path / "m.json")
    d = json.loads((tmp_path / "m.json").read_text())
    d.pop("stretch")
    (tmp_path / "old.json").write_text(json.dumps(d))
    assert DCModel.load(tmp_path / "old.json").stretch == 1.0 and DCModel.load(tmp_path / "m.json").stretch == 1.1


def test_value_study():
    base = {"date": pd.Timestamp("2025-01-01"), "home": "A", "away": "B", "odds_h_open": np.nan, "odds_d_open": np.nan,
            "odds_a_open": np.nan, "odds_max_h": np.nan, "odds_max_d": np.nan, "odds_max_a": np.nan,
            "odds_o25": np.nan, "odds_u25": np.nan, "p_btts": 0.5}
    # 收盘 2.0 / 3.5 / 4.0；模型看好主胜 60%（公平价约 48%）
    rows = [{**base, "hg": hg, "ag": ag, "p_home": 0.60, "p_draw": 0.22, "p_away": 0.18, "p_over25": 0.5,
             "odds_h": 2.0, "odds_d": 3.5, "odds_a": 4.0} for hg, ag in ((2, 0), (0, 1), (1, 0), (1, 1))]
    st = value_study(pd.DataFrame(rows))
    b = st["bets"]
    assert st["n_bets"] == 4 and set(b["label"]) == {"主胜"}
    assert math.isclose(b["pnl_close"].mean(), (1 + 1 - 1 - 1) / 4)         # 赢两场（赔率 2.0）输两场
    t = st["tables"]["全部"].iloc[0]
    assert t["笔数"] == 4 and t["实际命中"] == "50%"
