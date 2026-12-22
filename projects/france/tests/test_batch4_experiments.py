"""审计第 4 批实验的代码（默认都不生效）：E1 的跨联赛评级延续 carry_beta、E8 的无身价球队岭惩罚 novalue_ridge、
E9 的训练数据钩子 train_hook、E5 的比分分布候选（lab/e5_home_dist.py）与正式定价的一致性、新面孔先验的确定性。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ligue_poly.model.cards import RedCardParams, red_card_mixture_matrix
from ligue_poly.model.core import CoreSpec, carry_priors, fit_core
from ligue_poly.model.dixon_coles import newcomer_priors
from ligue_poly.model.markets import score_matrix
from ligue_poly.model.residual import oos_core_predictions
from ligue_poly.synthetic import synthetic_league


def _two_leagues():
    """法乙 2023–24 两季（真实攻防已知）；2025 赛季把法乙最强、最弱的两队"升"进法甲。"""
    f2, truth = synthetic_league("F2", seasons=(2023, 2024, 2025), seed=11, team_prefix="B")
    f1, _ = synthetic_league("F1", seasons=(2023, 2024, 2025), seed=12, team_prefix="A")
    att = dict(zip(truth["teams"], truth["attack"] + truth["defence"]))
    strong, weak = max(att, key=att.get), min(att, key=att.get)
    # 2025 赛季：strong / weak 换进法甲（顶替 A-T00 / A-T01），法乙那边由它们俩换下去
    m25 = f1["season"] == 2025
    f1.loc[m25, ["home", "away"]] = f1.loc[m25, ["home", "away"]].replace({"A-T00": strong, "A-T01": weak})
    m25b = f2["season"] == 2025
    f2.loc[m25b, ["home", "away"]] = f2.loc[m25b, ["home", "away"]].replace({strong: "A-T00", weak: "A-T01"})
    hist = pd.concat([f1, f2], ignore_index=True).sort_values("date").reset_index(drop=True)
    return hist, strong, weak


def test_carry_priors_differentiate_movers_and_keep_cohort_mean():
    hist, strong, weak = _two_leagues()
    played = hist[hist["date"] < pd.Timestamp("2025-07-01")]
    origins = {strong: "from_below", weak: "from_below", "Nobody FC": "from_below"}
    pm = {t: (-0.2, -0.15) for t in origins}
    spec = CoreSpec(weights={"goals": 1.0}, ridge=1.0)
    assert carry_priors(played, "F1", 2025, pm, origins, "F2", spec, 0.0) == pm  # β = 0：原样
    cp = carry_priors(played, "F1", 2025, pm, origins, "F2", spec, 0.5)
    s, w = cp[strong], cp[weak]
    assert s[0] + s[1] > -0.35 > w[0] + w[1]  # 在法乙强的升班马先验更高
    assert np.isclose((s[0] + w[0]) / 2, -0.2) and np.isclose((s[1] + w[1]) / 2, -0.15)  # 同批平均仍是通用先验
    assert cp["Nobody FC"] == (-0.2, -0.15)  # 另一个联赛没有评级（如从 National 升上来）：不变
    # 法乙一侧只认来自法甲的降级队（from_above）；from_below 不动
    cp2 = carry_priors(played, "F2", 2025, pm, {strong: "from_below"}, "F1", spec, 0.5)
    assert cp2 == pm
    # 缓存：同一赛季只拟合一次
    cache = {}
    carry_priors(played, "F1", 2025, pm, origins, "F2", spec, 0.5, cache=cache, cache_key=("sup", 2025))
    assert list(cache) == [("sup", 2025)]
    assert carry_priors(played, "F1", 2025, pm, origins, "F2", spec, 0.5, cache=cache,
                        cache_key=("sup", 2025)) == cp


def test_oos_core_carry_beta_zero_is_identity_and_positive_moves_movers():
    hist, strong, weak = _two_leagues()
    base = {lg: {"sup": {"weights": {"goals": 1.0}, "ridge": 2.0}, "tot": {"weights": {"goals": 1.0}, "ridge": 2.0}}
            for lg in ("F1", "F2")}
    zero = {lg: {sub: {**v, "carry_beta": 0.0} for sub, v in d.items()} for lg, d in base.items()}
    on = {lg: {sub: {**v, "carry_beta": 0.7} for sub, v in d.items()} for lg, d in base.items()}
    kw = dict(start="2025-08-07", end="2025-10-01", refit_days=7, leagues=("F1",))
    a = oos_core_predictions(hist, base, None, **kw)
    b = oos_core_predictions(hist, zero, None, **kw)
    c = oos_core_predictions(hist, on, None, **kw)
    assert np.array_equal(a[["lam", "mu"]].to_numpy(), b[["lam", "mu"]].to_numpy())
    hs = c["home"] == strong
    hw = c["home"] == weak
    assert hs.any() and hw.any()
    # 强的升班马主场进球期望上调、弱的下调（与 β = 0 相比）
    assert (c.loc[hs, "lam"] / a.loc[hs, "lam"]).mean() > 1.0 > (c.loc[hw, "lam"] / a.loc[hw, "lam"]).mean()
    # 训练数据钩子：不改数据的钩子与 None 逐位相同；钩子只在重拟合时改训练数据
    seen = []
    d = oos_core_predictions(hist, base, None, train_hook=lambda t, day: (seen.append(day), t)[1], **kw)
    assert np.array_equal(a[["lam", "mu"]].to_numpy(), d[["lam", "mu"]].to_numpy()) and len(seen) >= 7


def test_novalue_ridge_only_for_newcomers_without_value_prior():
    hist, strong, weak = _two_leagues()
    f1 = hist[hist["league"] == "F1"]
    ref = pd.Timestamp("2025-11-01")
    pm = {strong: (-0.2, -0.15), weak: (-0.2, -0.15)}
    teams = sorted(set(f1.loc[f1["season"] == 2025, "home"]))
    vr = {t: 0.1 * (k - len(teams) / 2) / len(teams) for k, t in enumerate(teams) if t not in (strong, weak)}
    spec = CoreSpec(weights={"goals": 1.0}, ridge=10.0, value_beta=(0.3, 0.18))
    lo = CoreSpec(weights={"goals": 1.0}, ridge=10.0, value_beta=(0.3, 0.18), novalue_ridge=1.0)
    p0, p1 = fit_core(spec, f1, ref, "F1", pm, vr), fit_core(lo, f1, ref, "F1", pm, vr)
    dev = lambda p, t: abs(p.team_rating(t)[0] - pm[t][0]) + abs(p.team_rating(t)[1] - pm[t][1])  # noqa: E731
    assert dev(p1, strong) > dev(p0, strong) and dev(p1, weak) > dev(p0, weak)  # 惩罚小 → 更多由数据决定
    # 没有身价先验的联赛（法乙）：novalue_ridge 不起作用，逐位相同
    q0 = fit_core(CoreSpec(weights={"goals": 1.0}, ridge=2.5), f1, ref, "F1", pm, {})
    q1 = fit_core(CoreSpec(weights={"goals": 1.0}, ridge=2.5, novalue_ridge=1.0), f1, ref, "F1", pm, {})
    assert np.array_equal(q0.attack, q1.attack) and np.array_equal(q0.defence, q1.defence)


def test_newcomer_priors_deterministic_across_hash_seeds():
    """newcomer_priors 的求均值顺序不依赖集合遍历顺序：以前随进程的字符串哈希种子（PYTHONHASHSEED）变，
    法乙逐周前推每次运行差 1e-12 级。两个不同种子的子进程结果必须逐位相同。"""
    import os
    import subprocess

    code = ("import pandas as pd, numpy as np; from ligue_poly.model.dixon_coles import newcomer_priors\n"
            "rows=[]\n"
            "for ss in (2020, 2021, 2022):\n"
            "    teams=[f'T{k:02d}' for k in range(10)] if ss==2020 else [f'T{k:02d}' for k in range(ss-2017, ss-2007)]\n"
            "    for i,h in enumerate(teams):\n"
            "        for j,a in enumerate(teams):\n"
            "            if h!=a: rows.append(dict(league='F1', season=ss, home=h, away=a, hg=(i*7+j*3+ss)%4, ag=(i*5+j+ss)%3))\n"
            "p=newcomer_priors(pd.DataFrame(rows), min_cases=1)\n"
            "print(repr(sorted((k, tuple(float(x).hex() for x in v)) for k,v in p.items())))\n")
    root = str(Path(__file__).resolve().parents[1])
    outs = []
    for seed in ("1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": root}
        outs.append(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout)
    assert outs[0] == outs[1] == outs[2] and "from_below" in outs[0]


def test_e5_lab_distributions_match_production_pricing():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab"))
    e5 = pytest.importorskip("e5_home_dist")
    params = RedCardParams()
    tab = pd.DataFrame({"lam": [1.6, 0.9, 2.4], "mu": [1.1, 1.3, 0.7], "rho": [-0.05, -0.02, 0.03],
                        "p_red_h": [0.1, np.nan, 0.2], "p_red_a": [0.12, np.nan, 0.05], "red_league": [0.11, np.nan, 0.11]})
    sc = e5.Scenarios(tab, params)
    P = e5.matrices(tab["lam"], tab["mu"], tab["rho"], sc)
    for i, r in enumerate(tab.itertuples()):
        ref = (red_card_mixture_matrix(r.lam, r.mu, r.rho, r.p_red_h, r.p_red_a, r.red_league, params, 10)
               if np.isfinite(r.p_red_h) else score_matrix(r.lam, r.mu, r.rho, 10))
        assert np.abs(P[i] - ref).max() < 1e-12
    lam, mu = np.array([1.4, 0.8]), np.array([1.0, 1.7])
    pois = e5.base_matrix(lam, mu, np.zeros(2), None)
    assert np.abs(e5.base_matrix(lam, mu, np.zeros(2), {"nb": (1e-12, 1e-12)}) - pois).max() < 1e-9
    assert np.abs(e5.base_matrix(lam, mu, np.zeros(2), {"cmp": (1.0, 1.0)}) - pois).max() < 1e-12
    assert np.abs(e5.base_matrix(lam, mu, np.zeros(2), {"bp": 0.0}) - pois).max() < 1e-12
    # 均值不变：负二项、COM-泊松、双变量泊松都保持（截断前的）期望进球
    G = np.arange(11)
    for d in ({"nb": (0.1, 0.05)}, {"cmp": (1.15, 0.9)}, {"bp": 0.2}):
        M = e5.base_matrix(lam, mu, np.zeros(2), d)
        assert np.allclose((M.sum(axis=2) * G).sum(1), lam, atol=2e-3) and np.allclose((M.sum(axis=1) * G).sum(1), mu, atol=2e-3)
    # 欠离散：ν > 1 时方差 < 均值
    p = e5._cmp(np.array([1.5]), 1.2)
    m = (p * G).sum(-1)
    assert ((p * G ** 2).sum(-1) - m ** 2) < m


def test_engine_fit_warns_research_only_carry_beta(tmp_path, caplog):
    """carry_beta 只在逐周前推（回测/训练）里实现；实盘配置里写了它，Engine.fit 要告警（训练/线上会不一致）。"""
    import logging

    from ligue_poly.config import load_config
    from ligue_poly.pipeline import Engine

    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path)
    cfg["leagues"] = ["F2"]
    cfg["model"]["xg_history"]["enabled"] = False
    hist, _ = synthetic_league("F2", seed=4)
    eng = Engine(cfg)
    eng.load_history(history=hist)
    with caplog.at_level(logging.WARNING, logger="ligue_poly.pipeline"):
        eng.fit(ref_date=hist["date"].max() + pd.Timedelta(days=1))
    assert not any("carry_beta" in r.message for r in caplog.records)
    cfg["model"]["split"]["F2"]["sup"] = {**cfg["model"]["split"]["F2"]["sup"], "carry_beta": 0.5}
    with caplog.at_level(logging.WARNING, logger="ligue_poly.pipeline"):
        e2 = Engine(cfg)
        e2.load_history(history=hist)
        e2.fit(ref_date=hist["date"].max() + pd.Timedelta(days=1))
    assert any("carry_beta" in r.message for r in caplog.records)
