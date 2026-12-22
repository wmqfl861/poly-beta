"""衍生盘检验：选项与概率、去重、取价、赛果核对、对数损失符号、Holm、下单回放。全部离线。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engpoly.betting.edge import taker_fee_per_share
from engpoly.model.markets import Selection, prob
from engpoly.model.score_matrix import dc_matrix
from engpoly.research import derivatives as dv
from engpoly.research import e1


def _tok(mk, kind, side, line, ver="v1", tid=None, resolved=1.0, lg="EPL"):
    return {"league": lg, "match_key": mk, "home": "A", "away": "B", "kickoff_utc": "2026-12-05T15:00:00+00:00",
            "token_id": tid or f"{mk}-{kind}-{side}-{line}-{ver}", "sel_kind": kind, "sel_side": side, "sel_line": line,
            "version": ver, "resolved_price": resolved}


def test_selection_and_probability_mapping():
    m = dc_matrix(1.5, 1.0, -0.03, 15)
    # 双进：不带 side / line
    sel = dv.token_selection("btts_yes", float("nan"), float("nan"))
    assert sel.side is None and sel.line is None
    assert prob(m, sel) == pytest.approx(prob(m, Selection("btts_yes")))
    # 让球：主队 −1.5 = 主队净胜 ≥ 2；客队 +1.5 是它的补集
    h = prob(m, dv.token_selection("spread", "home", -1.5))
    a = prob(m, dv.token_selection("spread", "away", 1.5))
    assert h + a == pytest.approx(1.0)
    # 单队：主队大 0.5 = 主队至少进 1 球
    t = prob(m, dv.token_selection("team_over", "home", 0.5))
    assert t == pytest.approx(1 - m[0, :].sum())
    # 大小球 1.5
    o = prob(m, dv.token_selection("total_over", None, 1.5))
    assert o == pytest.approx(1 - m[0, 0] - m[0, 1] - m[1, 0])


def test_line_filter_and_one_token_per_market():
    rows = [_tok("g1", "spread", "home", -1.5), _tok("g1", "spread", "home", -3.5), _tok("g1", "spread", "away", -2.5),
            _tok("g1", "total_over", None, 1.5), _tok("g1", "total_over", None, 2.5), _tok("g1", "total_over", None, 3.5),
            _tok("g1", "team_over", "home", 0.5), _tok("g1", "team_over", "home", 2.5),
            _tok("g1", "btts_yes", None, None), _tok("g1", "home_win", None, None)]
    out = dv.filter_and_dedup(pd.DataFrame(rows))
    assert len(out) == 6
    assert set(out["sel_kind"]) == set(dv.CATS)
    assert not out.duplicated(["match_key", "sel_kind", "sel_side", "sel_line"]).any()


def test_dedup_prefers_higher_version_and_collapses_two_faces():
    rows = [_tok("g1", "total_over", None, 1.5, ver="v1"), _tok("g1", "total_over", None, 1.5, ver="v2"),
            # 同一市场的两面：v1 留了主队 −1.5，v2 留了客队 +1.5
            _tok("g1", "spread", "home", -1.5, ver="v1"), _tok("g1", "spread", "away", 1.5, ver="v2"),
            # 另一场：同版本的两面，只留一个
            _tok("g2", "spread", "home", -2.5, ver="v1"), _tok("g2", "spread", "away", 2.5, ver="v1"),
            # 主队 −1.5 和客队 −1.5 是两个不同的市场，都保留
            _tok("g3", "spread", "home", -1.5), _tok("g3", "spread", "away", -1.5)]
    out = dv.filter_and_dedup(pd.DataFrame(rows))
    t = out[out["match_key"] == "g1"]
    assert t[t["sel_kind"] == "total_over"]["version"].tolist() == ["v2"]
    sp = t[t["sel_kind"] == "spread"]
    assert len(sp) == 1 and sp.iloc[0]["version"] == "v2" and sp.iloc[0]["sel_side"] == "away"
    assert len(out[(out["match_key"] == "g2") & (out["sel_kind"] == "spread")]) == 1
    assert len(out[(out["match_key"] == "g3") & (out["sel_kind"] == "spread")]) == 2


def test_price_at_and_missing_six_hour_price():
    ko = pd.Timestamp("2026-12-05 15:00", tz="UTC")
    t6 = ko - pd.Timedelta(hours=6)
    h = pd.DataFrame({"time": pd.to_datetime(["2026-12-05 08:00", "2026-12-05 12:00"], utc=True), "price": [0.40, 0.45]})
    assert e1.price_at(h, t6, dv.MAX_AGE_MAIN) == 0.40            # 9:00 之前最后一个点是 8:00，差 1 小时 → 合格
    h2 = pd.DataFrame({"time": pd.to_datetime(["2026-12-05 05:30"], utc=True), "price": [0.40]})
    assert e1.price_at(h2, t6, dv.MAX_AGE_MAIN) is None           # 3.5 小时前：主分析缺失
    assert e1.price_at(h2, t6, dv.MAX_AGE_LOOSE) == 0.40          # 放宽到 6 小时才有
    assert e1.price_at(h2, t6 - pd.Timedelta(hours=1), dv.MAX_AGE_MAIN) is None   # 点在 t 之后不算


def test_six_hour_price_in_panel_and_settlement_check():
    ko = pd.Timestamp("2026-12-05 15:00", tz="UTC")
    base = {"league": "EPL", "home": "A", "away": "B", "kickoff_utc": ko.isoformat(), "hg": 2, "ag": 1,
            "lam_h": 1.5, "lam_a": 1.2, "rho": -0.03, "fit_at_utc": pd.Timestamp("2026-12-04 16:00", tz="UTC"),
            "match_key": "g1", "sel_line": 1.5, "sel_side": None, "version": "v1"}
    toks = pd.DataFrame([
        {**base, "token_id": "ok", "sel_kind": "total_over", "resolved_price": 1.0},        # 3 球 > 1.5：赢
        {**base, "token_id": "bad", "sel_kind": "total_over", "resolved_price": 0.0},       # 结算对不上
        {**base, "token_id": "nop", "sel_kind": "total_over", "resolved_price": 1.0},       # 没有价格
    ])
    times = pd.to_datetime(["2026-12-05 08:50", "2026-12-05 14:55"], utc=True)
    prices = pd.concat([pd.DataFrame({"token_id": t, "time": times, "price": [0.7, 0.8]}) for t in ("ok", "bad")])
    p = dv.build_panel(toks, prices).set_index("token_id")
    assert p.loc["ok", "y"] == 1.0 and p.loc["ok", "resolved_ok"]
    assert not p.loc["bad", "resolved_ok"]
    assert p.loc["ok", "pm_6h"] == 0.7 and p.loc["ok", "pm_close"] == 0.8
    assert pd.isna(p.loc["nop", "pm_6h"])
    assert not p.loc["ok", "late_fit"]                                 # 周五 16:00 拟合，早于开球前 6 小时
    d = dv._subset(p.reset_index(), "6h", "p_model")
    assert set(d["token_id"]) == {"ok"}                                 # 缺价格和对不上的都被排除


def test_late_fit_flag():
    ko = pd.Timestamp("2026-12-08 19:45", tz="UTC")
    t = dv.times_for(ko, pd.Timestamp("2026-12-08 16:00", tz="UTC"))
    assert t["dec"] > t["6h"]                                           # 13:45 < 16:00
    t2 = dv.times_for(pd.Timestamp("2026-12-05 15:00", tz="UTC"), pd.Timestamp("2026-12-04 16:00", tz="UTC"))
    assert t2["dec"] < t2["6h"]


def test_settlement_halves_and_spread():
    assert dv.settle(Selection("spread", "home", -1.5), 3, 1) == 1.0
    assert dv.settle(Selection("spread", "home", -1.5), 2, 1) == 0.0
    assert dv.settle(Selection("team_over", "away", 0.5), 3, 0) == 0.0
    assert dv.settle(Selection("btts_yes"), 1, 1) == 1.0


def test_logloss_diff_sign():
    y = np.array([1.0, 0.0, 1.0, 0.0])
    model = np.array([0.9, 0.1, 0.9, 0.1])     # 比 PM 准
    pm = np.array([0.6, 0.4, 0.6, 0.4])
    diff = dv.logloss(model, y) - dv.logloss(pm, y)
    assert (diff < 0).all()                                             # 负 = 模型更好
    assert (dv.logloss(pm, y) - dv.logloss(model, y) > 0).all()
    # 截断：0 和 1 不会出现无穷
    assert np.isfinite(dv.logloss(np.array([0.0]), np.array([1.0]))).all()
    g = np.repeat(np.arange(40), 2)
    ci = dv.cluster_boot(np.tile(diff[:2], 40), g)
    assert ci["mean"] < 0 and ci["hi"] < 0 and ci["p"] < 0.01


def test_cluster_boot_matches_e1_ci_and_uses_match_clusters():
    rng = np.random.default_rng(1)
    v = pd.Series(rng.normal(0.1, 1, 300))
    c = pd.Series(np.repeat(np.arange(100), 3))
    mine = dv.cluster_boot(v, c)
    lo, hi = e1._cluster_ci(v, c)
    assert mine["lo"] == pytest.approx(lo) and mine["hi"] == pytest.approx(hi)
    assert mine["se"] > 0 and 0 < mine["p"] < 1


def test_holm():
    out = dv.holm({"a": 0.01, "b": 0.02, "c": 0.04, "d": 0.5})
    assert out["a"] == pytest.approx(0.04)
    assert out["b"] == pytest.approx(0.06)
    assert out["c"] == pytest.approx(0.08)
    assert out["d"] == pytest.approx(0.5)
    # 单调：小 p 的校正值不会比大 p 的更大
    out2 = dv.holm({"a": 0.001, "b": 0.30, "c": 0.20})
    assert out2["a"] <= out2["c"] <= out2["b"]
    assert dv.holm({"a": 0.5, "b": float("nan")}) == {"a": 0.5}


def _bet_frame(rows):
    base = {"match_key": "g", "cat": "total_over", "y": 1.0, "pm_close": 0.60}
    return pd.DataFrame([{**base, **r, "match_key": f"g{i}"} for i, r in enumerate(rows)])


def test_bets_cost_and_clv_yes_and_no():
    # 买是：中间价 0.50、模型 0.60：成本 = 0.52 + 费
    d = _bet_frame([{"pm_use": 0.50, "p_model": 0.60}])
    b, n = dv.bets_for(d, "pm_use", "p_model", h=0.02)
    assert n == 0 and len(b) == 1 and b.iloc[0]["side"] == "yes"
    cost = 0.52 + taker_fee_per_share(0.52)
    assert b.iloc[0]["cost"] == pytest.approx(cost)
    assert b.iloc[0]["clv"] == pytest.approx(0.60 - cost)
    assert b.iloc[0]["ret"] == pytest.approx(1.0 - cost)
    # 买否：中间价 0.50、模型 0.40：成本 = (1 − 0.5 + 0.02) + 费；收盘 0.60 → 否的收盘价 0.40
    d = _bet_frame([{"pm_use": 0.50, "p_model": 0.40, "y": 0.0}])
    b, _ = dv.bets_for(d, "pm_use", "p_model", h=0.02)
    assert len(b) == 1 and b.iloc[0]["side"] == "no"
    assert b.iloc[0]["cost"] == pytest.approx(cost)
    assert b.iloc[0]["clv"] == pytest.approx(0.40 - cost)
    assert b.iloc[0]["ret"] == pytest.approx(1.0 - cost)          # 否赢了


def test_bets_thresholds_range_and_maker():
    d = _bet_frame([
        {"pm_use": 0.50, "p_model": 0.56},                      # 边际 0.56 − 0.5223 = 0.0377 ≥ 0.025，相对 7% → 买
        {"pm_use": 0.50, "p_model": 0.54},                      # 0.0177 < 0.025 → 不买
        {"pm_use": 0.04, "p_model": 0.20},                      # 中间价出范围
        {"pm_use": 0.50, "p_model": 0.56, "cat": "team_over"},  # 单队门槛 0.040：0.0377 不够
    ])
    b, _ = dv.bets_for(d, "pm_use", "p_model", h=0.02)
    assert sorted(b["match_key"]) == ["g0"]
    # 挂单上限：成本 = 中间价，不付费、不加价差
    bm, _ = dv.bets_for(d, "pm_use", "p_model", maker=True)
    assert bm[bm["match_key"] == "g0"].iloc[0]["cost"] == pytest.approx(0.50)
    assert "g1" in set(bm["match_key"])                         # 0.54 − 0.50 = 0.04 ≥ 0.025


def test_bets_drop_without_close_and_report_count():
    d = _bet_frame([{"pm_use": 0.50, "p_model": 0.60, "pm_close": np.nan}, {"pm_use": 0.50, "p_model": 0.60}])
    b, n = dv.bets_for(d, "pm_use", "p_model")
    assert len(b) == 1 and n == 1


def test_bets_relative_edge_condition():
    # 低价：边际够门槛，但相对 < 4%？ 成本 0.08，边际 0.03 → 相对 37%，通过；这里验证相对条件本身
    d = _bet_frame([{"pm_use": 0.90, "p_model": 0.95, "cat": "btts_yes"}])   # 成本 ≈ 0.92 + 0.0037，边际 ≈ 0.026 < 0.030
    b, _ = dv.bets_for(d, "pm_use", "p_model")
    assert b.empty


def test_evaluate_flags_insufficient_and_candidate():
    rng = np.random.default_rng(0)
    rows = []
    for i in range(300):                                    # 英超让球：模型明显更准，价格有偏
        y = float(i % 10 < 7)
        rows.append({"league": "EPL", "match_key": f"s{i}", "cat": "spread", "y": y, "p_model": 0.70,
                     "pm_6h": 0.50 + 0.001 * (i % 7),
                     "pm_close": 0.68, "resolved_ok": True, "late_fit": False, "abs_line": 1.5})
    for i in range(30):                                     # 英冠让球：只有 30 场
        rows.append({"league": "ELC", "match_key": f"e{i}", "cat": "spread", "y": 1.0, "p_model": 0.7, "pm_6h": 0.6,
                     "pm_close": 0.68, "resolved_ok": True, "late_fit": False, "abs_line": 1.5})
    t = dv.evaluate(pd.DataFrame(rows), "6h")
    sp = t[(t["league"] == "EPL") & (t["cat"] == "spread")].iloc[0]
    assert sp["diff"] < 0 and sp["holm_sig"] and sp["bets"] >= 100 and sp["clv_lo"] > 0 and sp["candidate"]
    assert t[(t["league"] == "ELC") & (t["cat"] == "spread")].iloc[0]["verdict"] == "样本不足"
    assert not t[(t["league"] == "ELC") & (t["cat"] == "spread")].iloc[0]["candidate"]
    assert t[t["league"] == "ELC"]["p_holm"].isna().all()   # 样本不足的不进 Holm


def test_attach_model_matches_within_a_day_and_reports_missing():
    frozen = {"EPL": pd.DataFrame({"date": pd.to_datetime(["2026-12-05 15:00"]), "fit_at": pd.to_datetime(["2026-12-04 16:00"]),
                                   "home": ["A"], "away": ["B"], "hg": [2], "ag": [1], "lam_h": [1.4], "lam_a": [1.1], "rho": [-0.03]})}
    toks = pd.DataFrame([_tok("g1", "btts_yes", None, None), {**_tok("g2", "btts_yes", None, None), "home": "X"}])
    t, g = dv.attach_model(toks, frozen)
    assert t["match_key"].tolist() == ["g1"] and t.iloc[0]["hg"] == 2
    assert g.set_index("match_key")["matched"].to_dict() == {"g1": True, "g2": False}
    assert t.iloc[0]["fit_at_utc"] == pd.Timestamp("2026-12-04 16:00", tz="UTC")


def test_implied_matrix_recovers_main_market_and_needs_all_prices():
    m = dc_matrix(1.6, 1.1, -0.05, 15)
    from engpoly.model.markets import one_x_two
    h, d, a = one_x_two(m)
    o = prob(m, Selection("total_over", line=2.5))
    t = pd.Timestamp("2026-12-05 09:00", tz="UTC")
    mk = lambda p: pd.DataFrame({"time": pd.to_datetime(["2026-12-05 08:30"], utc=True), "price": [p]})
    mp = {"home_win": mk(h), "draw": mk(d), "away_win": mk(a), "over25": mk(o)}
    im = dv.implied_matrix(mp, t)
    assert im is not None
    assert prob(im, Selection("btts_yes")) == pytest.approx(prob(m, Selection("btts_yes")), abs=0.01)
    del mp["draw"]
    assert dv.implied_matrix(mp, t) is None
    mp["draw"] = pd.DataFrame({"time": pd.to_datetime(["2026-12-05 01:00"], utc=True), "price": [d]})   # 太旧
    assert dv.implied_matrix(mp, t) is None
