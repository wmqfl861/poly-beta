"""模型实验室：目标、空场主场优势、截距重估、总进球收缩、决策时点、配对比较、一倍标准误。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engpoly.research import model_lab as ml
from engpoly.research.e1 import decision_time


def _league(n_days=500, seed=3, late_rate=None, empty_until=None):
    rng = np.random.default_rng(seed)
    teams = ["A", "B", "C", "D", "E", "F"]
    rows = []
    start = pd.Timestamp("2022-01-01 15:00")
    for k in range(n_days):
        d = start + pd.Timedelta(days=k)
        h, a = rng.choice(teams, 2, replace=False)
        rate = 1.3 if late_rate is None or k < n_days - 120 else late_rate
        rows.append({"date": d, "season": "2122", "home": h, "away": a, "hg": rng.poisson(rate * 1.15),
                     "ag": rng.poisson(rate), "hs": 12, "as_": 10, "hst": 4, "ast": 3})
    m = pd.DataFrame(rows)
    m["empty"] = ((m["date"] < pd.Timestamp(empty_until)).astype(float) if empty_until else 0.0)
    return m


def test_targets_shots_and_xg():
    df = pd.DataFrame({"hg": [2, 0], "ag": [1, 1], "hs": [10, 8], "as_": [6, 12], "hst": [5, 2], "ast": [3, 6],
                       "hxg": [np.nan, 1.5], "axg": [np.nan, 0.5]})
    yh, ya = ml.targets(df, ml.Variant())
    assert yh.tolist() == pytest.approx([2.0, 0.4 * 0 + 0.6 * 1.5])       # 与现有模型同一口径
    v = ml.Variant(shots_weight=0.5, off_ratio=0.25)
    yh2, _ = ml.targets(df, v)
    sx = np.array([5 + 0.25 * 5, 2 + 0.25 * 6])
    scale = (2 + 0 + 1 + 1) / (sx.sum() + (3 + 0.25 * 3) + (6 + 0.25 * 6))
    assert yh2[0] == pytest.approx(0.5 * 2 + 0.5 * scale * sx[0])


def test_empty_stadium_param_only_when_present():
    m = _league(empty_until="2022-06-01")
    ref = pd.Timestamp("2023-05-01 16:00")
    f = ml.fit(m, ref, ml.Variant(lookback_days=1100), {}, ["A", "B", "C", "D", "E", "F"])
    assert 0.05 < f.eta < 0.3                                              # 普通主场优势仍按非空场比赛估
    m2 = m[m["date"] >= pd.Timestamp("2022-06-01")]
    f2 = ml.fit(m2, ref, ml.Variant(), {}, ["A", "B", "C", "D", "E", "F"])
    assert np.isfinite(f2.eta)


def test_level_half_life_tracks_recent_scoring():
    m = _league(late_rate=2.0)
    ref = pd.Timestamp("2023-05-20 16:00")
    slow = ml.fit(m, ref, ml.Variant(half_life_days=720), {}, list("ABCDEF"))
    fast = ml.fit(m, ref, ml.Variant(half_life_days=720, level_half_life=30), {}, list("ABCDEF"))
    assert fast.mu > slow.mu + 0.1


def test_total_shrink_keeps_ratio_and_moves_toward_mean():
    f = ml.Fit(mu=0.2, eta=0.2, att={"A": 0.4, "B": -0.2}, dfn={"A": 0.2, "B": -0.1}, rho=0.0, mean_total=2.6, shrink=0.5)
    raw = ml.Fit(**{**f.__dict__, "shrink": 1.0})
    lh, la = f.lambdas("A", "B")
    rh, ra = raw.lambdas("A", "B")
    assert lh / la == pytest.approx(rh / ra)
    assert lh + la == pytest.approx(2.6 + 0.5 * (rh + ra - 2.6))


def test_decision_times_match_e1():
    d = pd.Series(pd.to_datetime(["2026-12-05 15:00", "2026-12-08 19:45", "2025-08-16 12:30"]))
    got = ml.decision_times(d)
    for loc, dt in zip(d, got):
        ko = pd.Timestamp(loc).tz_localize("Europe/London").tz_convert("UTC")
        assert dt == decision_time(ko).tz_convert("Europe/London").tz_localize(None)


def test_paired_and_one_se_choice():
    p = pd.DataFrame({"date": pd.date_range("2023-01-01", periods=60, freq="D"), "home": "A", "away": "B",
                      "hg": [1, 0, 2] * 20, "ag": [0, 0, 1] * 20, "p_home_win": 0.5, "p_draw": 0.25, "p_away_win": 0.25,
                      "p_over_2.5": 0.5, "p_btts": 0.5, "p_home_o15": 0.4, "p_away_o15": 0.3, "p_home_m15": 0.2})
    better = p.assign(p_home_win=0.6, p_draw=0.25, p_away_win=0.15)
    r = ml.paired(better, p)
    assert r["n"] == 60 and r["diff"] < 0 and r["se"] > 0
    vs = [ml.Variant(), ml.Variant(half_life_days=150), ml.Variant(half_life_days=365)]
    res = pd.DataFrame({"league": "EPL", "ll": [1.700, 1.699, 1.6995], "se": [0.002, 0.002, 0.002]})
    assert ml.one_se_choice(res, vs, "EPL").half_life_days == 365          # 一个标准误以内选半衰期最长的


def test_one_se_choice_uses_paired_difference_to_best():
    base = pd.DataFrame({"date": pd.date_range("2023-01-01", periods=80, freq="D"), "home": "A", "away": "B",
                         "hg": [1, 0, 2, 1] * 20, "ag": [0, 0, 1, 1] * 20, "p_home_win": 0.45, "p_draw": 0.3,
                         "p_away_win": 0.25, "p_over_2.5": 0.5, "p_btts": 0.5, "p_home_o15": 0.4, "p_away_o15": 0.3,
                         "p_home_m15": 0.2})
    best = base.assign(p_home_win=0.5, p_draw=0.3, p_away_win=0.2)
    close = best.copy()                                                     # 与最优无差别：在一个配对标准误以内
    vs = [ml.Variant(half_life_days=150), ml.Variant(half_life_days=365), ml.Variant(half_life_days=500)]
    preds = {("EPL", vs[0]): best, ("EPL", vs[1]): close, ("EPL", vs[2]): base}
    res = pd.DataFrame({"league": "EPL", "ll": [ml.losses(p)["ll"].mean() for p in (best, close, base)],
                        "se": 0.0})
    ch = ml.one_se_choice(res, vs, "EPL", preds)
    assert ch.half_life_days in (365, 500)                                  # 不会选比最优差一个配对标准误以上的
    pr = ml.paired(preds[("EPL", ch)], best)
    assert pr["diff"] <= pr["se"]


def test_targets_rolling_scale_uses_previous_seasons_only():
    df = pd.DataFrame({"season": ["1011", "1011", "1112"], "hg": [2, 2, 0], "ag": [0, 0, 0],
                       "hs": [10, 10, 30], "as_": [10, 10, 30], "hst": [2, 2, 10], "ast": [2, 2, 10]})
    v = ml.Variant(shots_weight=1.0, off_ratio=0.0, xg_weight=0.0)
    yh, _ = ml.targets_rolling(df, v)
    assert yh[0] == pytest.approx(0.5 * 2)                                  # 第一季用自己的比例：4 球 / 8 射正
    assert yh[2] == pytest.approx(0.5 * 10)                                 # 第二季只用第一季的比例，不看本季


def _two_seasons(seed=5, jump=0.0):
    rng = np.random.default_rng(seed)
    teams = list("ABCDEF")
    rows = []
    for si, (season, start) in enumerate((("2122", "2021-08-01"), ("2223", "2022-08-01"))):
        d0 = pd.Timestamp(start) + pd.Timedelta(hours=15)
        k = 0
        for rep in range(6):
            for h in teams:
                for a in teams:
                    if h == a:
                        continue
                    boost = jump if (h == "A" and si == 1) else 0.0
                    rows.append({"date": d0 + pd.Timedelta(days=2 * k), "season": season, "home": h, "away": a,
                                 "hg": rng.poisson(1.4 * np.exp(boost)), "ag": rng.poisson(1.1), "empty": 0.0})
                    k += 1
    return pd.DataFrame(rows)


def test_dynamic_model_no_lookahead_and_adapts():
    m = _two_seasons(jump=0.8)
    seg = ("2022-09-01", "2022-12-01")
    v = ml.Variant(dyn=True, ridge=10, q_day=1e-4, q_season=0.01)
    p = ml.predict_segment_dyn(m, "EPL", seg, v, {}, None)
    assert len(p) > 0 and np.allclose(p[["p_home_win", "p_draw", "p_away_win"]].sum(axis=1), 1.0, atol=1e-3)
    # 改动预测窗口之后的比分，不影响之前的预测
    m2 = m.copy()
    late = m2["date"] >= pd.Timestamp("2022-11-01")
    m2.loc[late, "hg"] = 9
    p2 = ml.predict_segment_dyn(m2, "EPL", seg, v, {}, None)
    early = p["fit_at"] < pd.Timestamp("2022-10-30")
    assert np.allclose(p.loc[early, "lam_h"].to_numpy(), p2.loc[early, "lam_h"].to_numpy())
    # 过程噪声更大，A 队实力上升后跟得更快
    slow = ml.predict_segment_dyn(m, "EPL", seg, ml.Variant(dyn=True, ridge=10, q_day=0.0), {}, None)
    late_a = (p["home"] == "A") & (p["date"] > pd.Timestamp("2022-11-01"))
    assert p.loc[late_a, "lam_h"].mean() > slow.loc[late_a, "lam_h"].mean()


def test_promo_map_priors_falls_back_and_maps():
    rng = np.random.default_rng(1)
    up_rows, lo_rows = [], []
    seasons = [f"{y % 100:02d}{(y + 1) % 100:02d}" for y in range(2010, 2022)]
    upper_teams = [f"U{i}" for i in range(8)]
    lower_teams = [f"L{i}" for i in range(8)]
    for si, s in enumerate(seasons):
        # 每季上下联赛交换两队：上季下联赛最强的两队升上去
        d0 = pd.Timestamp(f"20{s[:2]}-08-01 15:00")
        k = 0
        for lg, teams, rows in (("U", upper_teams, up_rows), ("L", lower_teams, lo_rows)):
            for h, a in [(h, a) for h in teams for a in teams if h != a] * 2:     # 每季 112 场
                rows.append({"date": d0 + pd.Timedelta(days=k // 4), "season": s, "home": h, "away": a,
                             "hg": rng.poisson(1.4), "ag": rng.poisson(1.1), "empty": 0.0})
                k += 1
        upper_teams, lower_teams = upper_teams[:-2] + lower_teams[:2], lower_teams[2:] + upper_teams[-2:]
    up, lo = pd.DataFrame(up_rows), pd.DataFrame(lo_rows)
    cfg = {"promoted": {"attack": -0.25, "defence": -0.25}}
    cur = sorted(set(up[up.season == "2122"].home))
    few = ml.promo_map_priors("EPL", "1112", up, lo, sorted(set(up[up.season == "1112"].home)), cfg)
    assert all(v == (-0.25, -0.25) for v in few.values())                 # 配对太少：固定先验
    got = ml.promo_map_priors("EPL", "2122", up, lo, cur, cfg, min_pairs=10)
    new = [t for t in cur if t not in set(up[up.season == "2021"].home)]
    assert new and all(t in got for t in new)
    assert any(got[t] != (-0.25, -0.25) for t in new)                       # 配对够了：用映射


def test_add_fpl_xg_keeps_football_data_after_fpl_coverage():
    m = pd.DataFrame({"date": pd.to_datetime(["2026-10-01 15:00", "2026-12-01 15:00"]), "home": ["A", "A"],
                      "away": ["B", "C"], "hxg": [9.0, 1.7], "axg": [9.0, 0.4]})
    fx = pd.DataFrame({"date": pd.to_datetime(["2026-10-01"]), "home": ["A"], "away": ["B"], "hxg": [1.2], "axg": [0.8]})
    out = ml.add_fpl_xg(m, fx)
    assert out["hxg"].tolist() == [1.2, 1.7] and out["axg"].tolist() == [0.8, 0.4]
