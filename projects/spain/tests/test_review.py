"""大分歧复核：四步检查的规则、大模型证据核对、历史分歧统计。"""
import numpy as np
import pandas as pd

from lpoly.backtest import disagreement_study
from lpoly.betting import review as rv
from lpoly.config import DEFAULTS
from lpoly.model.markets import Outcome

RC = DEFAULTS["review"]
H, A = "Rayo Vallecano", "Athletic Club"


def test_market_lean():
    assert rv.market_lean(Outcome("home"), H, A) == {"type": "team", "weaker": H, "stronger": A}
    assert rv.market_lean(Outcome("home", negate=True), H, A)["weaker"] == A          # 买“主队不胜”
    assert rv.market_lean(Outcome("spread", team="away", line=-1.5), H, A)["weaker"] == A
    assert rv.market_lean(Outcome("total_over", line=2.5), H, A) == {"type": "goals", "fewer": True}
    assert rv.market_lean(Outcome("btts_no"), H, A) == {"type": "goals", "fewer": False}
    assert rv.market_lean(Outcome("team_under", team="home", line=1.5), H, A) == {"type": "goals", "fewer": False, "team": H}
    assert "更不看好Rayo Vallecano" in rv.lean_text(rv.market_lean(Outcome("home"), H, A))


def test_conclude_follows_user_order():
    cks = [rv.Check("data"), rv.Check("news"), rv.Check("liquidity"), rv.Check("model")]
    assert rv.conclude(cks) == "passed"
    cks[3].fail("x")
    cks[2].fail("y")
    assert rv.conclude(cks) == "liquidity"            # 新闻 → 流动性 → 模型，取第一个没通过的


def test_check_data():
    # 同场其他盘口都和模型一致，只有这个差很多 → 疑似映射错误
    c = rv.check_data(0.20, [0.01, -0.02, 0.015, 0.0], None, 0.2, 0.18, 0.82, {}, [], RC)
    assert not c.ok and "映射" in c.reasons[0]
    # 整场都有分歧（模型对这场的看法整体不同）→ 不是映射问题
    assert rv.check_data(0.20, [0.19, -0.16, 0.12, -0.08], None, 0.2, 0.18, 0.82, {}, [], RC).ok
    assert not rv.check_data(0.2, [], [0.30, 0.30, 0.30], 0.2, 0.18, 0.82, {}, [], RC).ok      # 三项之和 0.90
    assert not rv.check_data(0.2, [], None, 0.20, 0.18, 0.70, {}, [], RC).ok                   # 两边卖价之和 < 1
    miss = rv.check_data(0.2, [], None, 0.2, 0.18, 0.82, {H: 2, A: 1}, ["改期补赛"], RC)
    assert not miss.ok and "最近 2 场" in miss.reasons[0] and "改期补赛" in miss.notes


def test_news_rules():
    missing = {H: [{"player": "Isi Palazón", "p_out": 0.95, "status": "out", "role": "key", "att_imp": 0.2, "def_imp": 0.05}],
               A: [{"player": "X", "p_out": 0.3, "status": "doubtful", "role": "key"}]}
    events = {A: [{"type": "high_motivation", "direction": "positive", "confidence": 0.8, "evidence": "Valverde recupera a todos"}]}
    r = rv.news_rule_check({"type": "team", "weaker": H, "stronger": A}, H, A, missing, events)
    assert any("Isi Palazón" in x for x in r) and any("正面消息" in x for x in r)
    # 反方向（市场更不看好客队）时，主队缺阵不能拿来解释
    assert not rv.news_rule_check({"type": "team", "weaker": A, "stronger": H}, H, A, missing, {})
    # 市场预期进球更少：进攻球员缺阵可以解释；防守球员缺阵不行
    assert rv.news_rule_check({"type": "goals", "fewer": True}, H, A, missing, {})
    dmiss = {H: [{"player": "Lejeune", "p_out": 1.0, "status": "suspended", "role": "unknown", "att_imp": 0.01, "def_imp": 0.15}]}
    assert not rv.news_rule_check({"type": "goals", "fewer": True}, H, A, dmiss, {})
    assert rv.news_rule_check({"type": "goals", "fewer": False}, H, A, dmiss, {})


def test_parse_review_verifies_evidence():
    arts = [{"id": "a1", "title": "El Rayo, en cuadro", "text": "Iñigo Pérez no podrá contar con cinco titulares ante el Athletic.",
             "domain": "as.com"}]
    good = {"verdict": "explains", "reasons": [{"article_id": "a1", "explanation": "巴列卡诺五名主力缺阵",
                                                "evidence": "no podrá contar con cinco titulares"}]}
    v, ok, notes = rv.parse_review(good, arts)
    assert v == "explains" and len(ok) == 1 and "as.com" in ok[0]
    bad = {"verdict": "explains", "reasons": [{"article_id": "a1", "explanation": "编的", "evidence": "el entrenador ha sido destituido"}]}
    v, ok, notes = rv.parse_review(bad, arts)
    assert v == "no" and not ok and notes                      # 证据在原文里找不到 → 不采信
    assert "Articles:" in rv.build_review_prompt("m", ["lean"], [], arts)


def test_check_liquidity():
    asks = [(0.20, 1000.0), (0.21, 500.0)]
    assert rv.check_liquidity(0.18, 0.20, asks, 227_000, RC).ok
    assert not rv.check_liquidity(0.10, 0.20, asks, 227_000, RC).ok          # 价差 10 个点
    assert not rv.check_liquidity(0.19, 0.20, [(0.20, 50.0)], 227_000, RC).ok  # 只有 10 USDC 深度
    assert not rv.check_liquidity(0.19, 0.20, asks, 300, RC).ok               # 几乎没人交易
    assert not rv.check_liquidity(None, 0.20, asks, 227_000, RC).ok


def test_check_model():
    form = {H: {"n": 13, "ppg": 1.15, "gf": 1.23, "ga": 1.69}, A: {"n": 13, "ppg": 1.46, "gf": 1.46, "ga": 1.15}}
    lean = {"type": "team", "weaker": H, "stronger": A}
    lam, pw, eff = {H: 1.27, A: 1.14}, {H: 0.39, A: 0.32}, {H: 24.0, A: 24.0}
    # 巴列卡诺那场：本赛季毕尔巴鄂更好，模型却更看好巴列卡诺 → 模型问题
    c = rv.check_model(lean, 0.39, 0.19, None, H, A, lam, pw, form, eff, [], RC)
    assert not c.ok and "往季" in c.reasons[0] and "没有 Pinnacle 赔率参照" in c.notes
    # 默认 Pinnacle 只作参照：和 Polymarket 一致、只有模型偏离，也不判模型有问题，只写备注
    c = rv.check_model(lean, 0.39, 0.19, 0.20, H, A, lam, {H: 0.30, A: 0.35}, {}, eff, [], RC)
    assert c.ok and any("仅参照" in n and "高 19 个点" in n for n in c.notes)
    # 打开 pinnacle_check 后恢复旧规则
    rc_pin = {**RC, "pinnacle_check": True}
    c = rv.check_model(lean, 0.39, 0.19, 0.20, H, A, lam, {H: 0.30, A: 0.35}, {}, eff, [], rc_pin)
    assert not c.ok and "Pinnacle" in c.reasons[0]
    c = rv.check_model(lean, 0.39, 0.19, 0.37, H, A, lam, {H: 0.39, A: 0.32}, {}, eff, [], rc_pin)
    assert c.ok and "Pinnacle 站在模型这边" in c.notes
    assert not rv.check_model(lean, 0.39, 0.19, None, H, A, lam, pw, {}, {H: 4.0, A: 24.0}, [], RC).ok
    # 进球：本赛季两队场均总进球远低于模型预期
    c = rv.check_model({"type": "goals", "fewer": True}, 0.6, 0.45, None, H, A, {H: 1.8, A: 1.4}, pw, form, eff, [], RC)
    assert not c.ok and "模型偏高" in c.reasons[0]


def test_season_form():
    df = pd.DataFrame({"div": "SP1", "season": 2026, "home": [H, A], "away": [A, H], "hg": [2, 1], "ag": [0, 1]})
    f = rv.season_form(df, "SP1", 2026)
    assert f[H] == {"n": 2, "ppg": 2.0, "gf": 1.5, "ga": 0.5} and f[A]["ppg"] == 0.5


def test_unit_pnl_and_stats():
    assert rv.unit_pnl(True, 0.25) == 3.0 and rv.unit_pnl(False, 0.25) == -1.0 and rv.unit_pnl(True, None) is None
    df = pd.DataFrame({"result": [1, 0, 0, 0], "q": [0.4] * 4, "mid": [0.2] * 4, "pnl_model": [3.0, -1, -1, -1],
                       "pnl_reverse": [-1, 0.25, 0.25, 0.25], "clv": [0.01, -0.02, np.nan, 0.0], "g": ["a", "a", "b", "b"]})
    t = rv.stats_table(df)
    assert t.iloc[0]["实际命中"] == "25%" and t.iloc[0]["按模型下注收益"] == "+0.0%" and t.iloc[0]["反着下注收益"] == "-6.2%"
    assert len(rv.stats_table(df, "g")) == 2


def test_disagreement_study_counts_both_sides():
    preds = pd.DataFrame([
        # 模型主胜 50%，收盘去水约 30%：记“主胜·是”；平 25% vs 30%、客胜 25% vs 40% → 客胜·否（75% vs 60%）
        {"date": "2025-01-01", "home": "A", "away": "B", "hg": 0, "ag": 1, "p_home": 0.50, "p_draw": 0.25, "p_away": 0.25,
         "p_over25": 0.5, "odds_h": 3.2, "odds_d": 3.2, "odds_a": 2.4, "odds_o25": np.nan, "odds_u25": np.nan},
        {"date": "2025-01-02", "home": "C", "away": "D", "hg": 2, "ag": 2, "p_home": 0.40, "p_draw": 0.30, "p_away": 0.30,
         "p_over25": 0.70, "odds_h": 2.5, "odds_d": 3.3, "odds_a": 3.0, "odds_o25": 2.0, "odds_u25": 1.85},
    ])
    st = disagreement_study(preds, 0.10)
    rows = st["rows"]
    assert set(rows["market"]) >= {"主胜·是", "客胜·否", "大2.5球·是"}
    assert st["matches"] == 2 and not st["tables"]["按盘口"].empty
    big = rows[rows["market"] == "大2.5球·是"].iloc[0]
    assert big["result"] == 1 and abs(big["pnl_model"] - (1 / big["mid"] - 1)) < 1e-12


def test_parse_review_per_lean():
    arts = [{"id": "a1", "title": "t", "text": "El Granada suma nueve partidos sin perder.", "domain": "as.com"},
            {"id": "a2", "title": "t", "text": "El Tenerife no podrá contar con su portero titular.", "domain": "marca.com"}]
    out = {"leans": [
        {"id": "L1", "verdict": "no", "reasons": []},
        {"id": "L2", "verdict": "explains", "reasons": [
            {"article_id": "a2", "explanation": "特内里费主力门将缺阵", "evidence": "no podrá contar con su portero titular"}]}]}
    assert rv.parse_review(out, arts, "L1")[0] == "no"
    v, ok, _ = rv.parse_review(out, arts, "L2")
    assert v == "explains" and "marca.com" in ok[0]
    assert rv.parse_review(out, arts, "L3")[0] == "no"                    # 没给结论的方向按“不能解释”
    p = rv.build_review_prompt("m", ["a", "b"], [], arts)
    assert "- L1: a" in p and "- L2: b" in p


def test_news_rules_ignore_other_events():
    ev = {H: [{"type": "other", "direction": "negative", "confidence": 0.9, "evidence": "algo"}]}
    assert not rv.news_rule_check({"type": "team", "weaker": H, "stronger": A}, H, A, {}, ev)
    ev = {H: [{"type": "coach_under_pressure", "direction": "negative", "confidence": 0.8, "evidence": "el técnico, en la cuerda floja"}]}
    assert rv.news_rule_check({"type": "team", "weaker": H, "stronger": A}, H, A, {}, ev)


def test_pin_bucket_and_bet_stats():
    assert rv.pin_bucket(None) == "没有 Pinnacle" and rv.pin_bucket(float("nan")) == "没有 Pinnacle"
    assert rv.pin_bucket(-0.01) == "Pinnacle 更看好"
    assert rv.pin_bucket(0.03) == "模型高 0–5 点" and rv.pin_bucket(0.07) == "模型高 5–10 点"
    assert rv.pin_bucket(0.10) == rv.pin_bucket(0.25) == "模型高 10 点以上（差距过大）"
    df = pd.DataFrame({"status": ["won", "lost", "lost", "won"], "stake": [10.0, 10.0, 10.0, 10.0],
                       "pnl": [15.0, -10.0, -10.0, 10.0], "eff_price": [0.40, 0.40, 0.50, 0.50],
                       "model_q": [0.5, 0.5, 0.6, 0.6], "clv": [0.02, np.nan, -0.01, 0.03],
                       "g": ["a", "a", "b", "b"]})
    t = rv.bet_stats(df)
    r = t.iloc[0]
    assert r["笔数"] == 4 and r["盈亏USDC"] == 5.0 and r["收益率"] == "+12.5%"
    assert r["命中率"] == "50%" and r["盈亏平衡命中率"] == "45%" and r["平均CLV"] == "+1.3点"
    assert list(rv.bet_stats(df, "g")["分组"]) == ["a", "b"]
