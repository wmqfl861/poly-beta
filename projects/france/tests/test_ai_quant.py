"""AI 新闻量化：抽取 v2（出场概率、角色、缺阵场次、首发预测）、正文抽取、比赛级研判的收缩与接入。"""
import math
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from ligue_poly.config import load_config
from ligue_poly.data.news import Article, extract_main_text
from ligue_poly.news_ai.assess import (assessment_adjust, build_context, context_hash, form_string, standings_table,
                                       validate_assessment)
from ligue_poly.news_ai.extract import Fact, aggregate, fact_to_pi, validate_facts
from ligue_poly.pipeline import Engine, MatchInfo
from ligue_poly.synthetic import synthetic_league

NOW = datetime(2026, 12, 9, 10, tzinfo=timezone.utc)


def _art(text, teams=("Lyon",), hours=3):
    return Article("https://rmcsport.bfmtv.com/x", "OL : le point", "", "RMC Sport", NOW - timedelta(hours=hours),
                   set(teams), body=text)


SQUAD = {"Lyon": {1: "Dominik Greif", 2: "Moussa Niakhaté", 3: "Felix Bacher", 4: "Corentin Tolisso",
                  5: "Alejandro Rodríguez", 6: "Ernest Nuamah", 7: "Malick Fofana", 8: "Tanner Tessmann",
                  9: "Nicolás Tagliafico", 10: "Ainsley Maitland-Niles", 11: "Georges Mikautadze", 12: "Rayan Cherki"}}


def test_extraction_v2_fields_and_probable_lineup():
    text = ("Corentin Tolisso est incertain pour le choc face à l'OM, il souffre d'une gêne à la cuisse. "
            "Malick Fofana est forfait pour trois semaines. La composition probable de l'OL : Greif - Maitland-Niles, "
            "Niakhaté, Bacher, Tagliafico - Tessmann, Tolisso - Nuamah, Rodríguez, Fofana - Mikautadze.")
    raw = {"facts": [
        {"team": "Lyon", "player": "Tolisso", "fact_type": "injury", "status": "doubtful", "play_probability": 0.45,
         "player_role": "key", "confidence": 0.8, "evidence": "Corentin Tolisso est incertain pour le choc"},
        {"team": "Lyon", "player": "Malick Fofana", "fact_type": "injury", "status": "out", "play_probability": 1.7,
         "player_role": "superstar", "absence_matches": 3, "confidence": 0.9,
         "evidence": "Malick Fofana est forfait pour trois semaines"},
        {"team": "Lyon", "player": None, "fact_type": "probable_lineup", "status": "unknown",
         "players": ["Greif", "Maitland-Niles", "Niakhaté", "Bacher", "Tagliafico", "Tessmann", "Tolisso", "Nuamah",
                     "Rodríguez", "Fofana", "Mikautadze"], "formation": "4-2-3-1", "confidence": 0.7,
         "evidence": "La composition probable de l'OL : Greif - Maitland-Niles"},
        {"team": "Lyon", "player": None, "fact_type": "probable_lineup", "status": "unknown",
         "players": ["Nobody", "Ghost", "Phantom", "Unknown", "Fake", "Guy", "Other", "None", "X"],
         "evidence": "La composition probable de l'OL"},
        {"team": "Lyon", "player": None, "fact_type": "probable_lineup", "status": "unknown", "lineup_for": "played",
         "players": ["Greif", "Maitland-Niles", "Niakhaté", "Bacher", "Tagliafico", "Tessmann", "Tolisso", "Nuamah",
                     "Rodríguez", "Fofana", "Mikautadze"], "evidence": "La composition probable de l'OL : Greif"},
    ]}
    facts = validate_facts(raw, _art(text), SQUAD)
    by = {(f.fact_type, f.player): f for f in facts}
    t = by[("injury", "Tolisso")]
    assert t.player_id == 4 and t.play_probability == 0.45 and t.player_role == "key"
    f = by[("injury", "Malick Fofana")]
    assert f.play_probability is None and f.player_role == "unknown" and f.absence_matches == 3  # 越界值被丢弃
    lu = [x for x in facts if x.fact_type == "probable_lineup"]
    assert len(lu) == 1 and len(lu[0].lineup_ids) == 11 and lu[0].formation == "4-2-3-1"  # 名字对不上的那份被丢弃


def _fact(**kw):
    base = dict(team="Lyon", player="Corentin Tolisso", player_id=4, fact_type="injury", status="doubtful",
                rotation_level="none", direction="negative", expected_return=None, affects_next_match=True,
                is_official=False, is_rumor=False, confidence=0.9, evidence="e", summary_zh="", url="u",
                source="RMC Sport", published=NOW - timedelta(hours=2), reliability=0.75)
    base.update(kw)
    return Fact(**base)


def test_pi_blends_ai_probability_but_not_for_suspensions():
    assert fact_to_pi(_fact(play_probability=None)) == pytest.approx(0.40)
    assert fact_to_pi(_fact(play_probability=0.8)) == pytest.approx(0.60)  # 0.5×0.40 + 0.5×0.8
    assert fact_to_pi(_fact(play_probability=0.8), ai_weight=0.0) == pytest.approx(0.40)
    assert fact_to_pi(_fact(fact_type="suspension", status="out", play_probability=0.9)) == 0.0
    assert fact_to_pi(_fact(status="unknown", play_probability=0.2)) == pytest.approx(0.4)  # 0.5×0.6 + 0.5×0.2


def test_absence_matches_window_and_probable_lineup_selection():
    md = NOW + timedelta(days=4)
    old_out = _fact(status="out", absence_matches=3, published=NOW - timedelta(days=6))
    st = aggregate([old_out], match_date=md, now=NOW)["Lyon"]
    assert list(st.availability.values())[0]["pi"] == 0.0  # 3 场缺阵期内：6 天前的新闻也不淡出
    st2 = aggregate([_fact(status="out", absence_matches=1, published=NOW - timedelta(days=12))],
                    match_date=md, now=NOW)["Lyon"]
    assert not st2.availability  # 只缺 1 场、已经过去两周
    lu_old = _fact(fact_type="probable_lineup", player=None, player_id=None, status="unknown", lineup_ids=[1, 2, 3],
                   published=NOW - timedelta(hours=30))
    lu_new = _fact(fact_type="probable_lineup", player=None, player_id=None, status="unknown", lineup_ids=[1, 2, 4],
                   published=NOW - timedelta(hours=2))
    st3 = aggregate([lu_old, lu_new], match_date=NOW + timedelta(days=2), now=NOW)["Lyon"]
    assert st3.probable_lineup["starting"] == [1, 2, 4]
    too_early = _fact(fact_type="probable_lineup", player=None, player_id=None, status="unknown",
                      lineup_ids=[9], published=md - timedelta(days=5))
    assert aggregate([too_early], match_date=md, now=NOW)["Lyon"].probable_lineup is None


def test_extract_main_text_prefers_jsonld_then_article():
    body = "Le milieu lyonnais " * 40
    html = (f"<html><head><script type='application/ld+json'>{{\"@graph\": [{{\"@type\": \"NewsArticle\", "
            f"\"articleBody\": \"{body}\"}}]}}</script></head><body><nav>menu</nav><p>ignored</p></body></html>")
    assert extract_main_text(html).startswith("Le milieu lyonnais")
    html2 = ("<html><body><nav>Accueil Menu</nav><article><h2>Compo probable</h2><p>Greif dans les buts.</p>"
             "<ul><li>Défense : Niakhaté, Bacher</li></ul></article><footer>Mentions</footer></body></html>")
    t = extract_main_text(html2)
    assert "Greif dans les buts." in t and "Niakhaté" in t and "Mentions" not in t and "Accueil" not in t


def test_validate_and_shrink_assessment():
    raw = {"home": {"goals_for_pct": 25, "goals_against_pct": -3, "rotation_risk": 0.7, "motivation": 2,
                    "confidence": 0.8, "key_points_zh": ["欧冠前轮换"]},
           "away": {"goals_for_pct": "x", "goals_against_pct": 4, "rotation_risk": 0, "confidence": 0.5},
           "summary_zh": "主队可能轮换"}
    a = validate_assessment(raw)
    assert a["home"]["goals_for_pct"] == 8 and a["home"]["motivation"] == 1 and a["away"]["goals_for_pct"] == 0
    adj = assessment_adjust(a, "home", weight=0.5, cap=0.04)
    assert adj["soft_att"] == pytest.approx(min(0.04, 0.4 * math.log1p(0.08)))
    assert adj["soft_def"] == pytest.approx(-0.4 * math.log1p(-0.03))  # 少丢球 → 防守变强（正）
    assert adj["rotation_mult"] == pytest.approx(1 - 0.35 * 0.7 * 0.8)
    away = assessment_adjust(a, "away")
    assert away["soft_def"] < 0 and away["rotation_mult"] == 1.0
    assert validate_assessment({"home": {}}) is None
    assert assessment_adjust(None, "home") == {"soft_att": 0.0, "soft_def": 0.0, "rotation_mult": 1.0}


def _engine(tmp_path):
    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path)
    cfg["leagues"] = ["F1"]
    hist, truth = synthetic_league("F1", seed=8)
    e = Engine(cfg)
    e.load_history(history=hist)
    e.fit(ref_date=hist.date.max() + pd.Timedelta(days=3))
    return e, truth, hist


def test_assessment_goes_to_model_side_only_by_default(tmp_path):
    e, truth, hist = _engine(tmp_path)
    h, a = truth["teams"][0], truth["teams"][1]
    now = datetime.now(timezone.utc)
    mk = {"home": 0.45, "draw": 0.28, "away": 0.27, "total_line": 2.5, "over_fair": 0.5, "snapshot": now.isoformat()}
    ass = validate_assessment({"home": {"goals_for_pct": 8, "goals_against_pct": 0, "rotation_risk": 0,
                                        "motivation": 1, "confidence": 1},
                               "away": {"goals_for_pct": 0, "goals_against_pct": 0, "rotation_risk": 0,
                                        "motivation": 0, "confidence": 1}, "summary_zh": "主队战意强"})
    e.cfg["model"]["market_blend"]["mode"] = "blend"
    e.cfg["model"]["market_blend"]["weight_model_by_league"] = {"F1": 0.0}
    kick = now + timedelta(days=3)
    plain = e.predict(MatchInfo("F1", h, a, kick, market=mk))
    with_ai = e.predict(MatchInfo("F1", h, a, kick, market=mk, assessment=ass))
    assert with_ai.lam_model > plain.lam_model  # 模型一侧看得到 AI 研判
    assert with_ai.lam == pytest.approx(plain.lam, rel=1e-9)  # 模型权重 0 时，不叠加到市场锚点上
    assert with_ai.details["ai"]["home"]["soft_att"] > 0
    e.cfg["model"]["ai_assess"]["market_side"] = True
    on_market = e.predict(MatchInfo("F1", h, a, kick, market=mk, assessment=ass))
    assert on_market.lam > plain.lam  # 打开 market_side 后才叠加到市场上
    no_ai = e.predict(MatchInfo("F1", h, a, kick, market=mk, assessment=ass), use_ai=False)
    assert no_ai.lam == pytest.approx(plain.lam, rel=1e-9) and "ai" not in no_ai.details


def test_context_is_stable_and_has_table(tmp_path):
    e, truth, hist = _engine(tmp_path)
    h, a = truth["teams"][2], truth["teams"][3]
    kick = datetime.now(timezone.utc) + timedelta(days=2)
    info = MatchInfo("F1", h, a, kick, rest_days={h: 3.2})
    info.extra["next_match"] = {h: {"in_days": 3.0, "competition": "UEFA Champions League", "opponent": "X",
                                    "venue": "away"}}
    season = int(hist["season"].max())
    ctx = build_context(info, 1.43, 1.12, e.history, season, info.extra)
    assert ctx["teams"]["home"]["rest_days"] == 3.2 and ctx["teams"]["home"]["next_match"]["in_days"] == 3.0
    assert ctx["teams"]["home"]["rank"] >= 1 and "points_gap_to_16th" in ctx["teams"]["home"]
    assert "market" not in ctx and ctx["model_expected_goals"] == {"home": 1.4, "away": 1.1}
    assert context_hash(ctx) == context_hash(build_context(info, 1.43, 1.12, e.history, season, info.extra))
    tab = standings_table(e.history, "F1", season)
    assert tab["rank"].tolist() == list(range(1, len(tab) + 1)) and tab["points"].is_monotonic_decreasing
    assert form_string(e.history, "F1", h, kick).count(";") <= 4


def test_calibrate_scores_variants_and_settles_signals(tmp_path):
    import json as _json

    from ligue_poly.betting.staking import Candidate
    from ligue_poly.research.calibrate import summarize
    from ligue_poly.store import Store

    st = Store(tmp_path / "db.sqlite")
    kick = datetime(2026, 11, 28, 19, 45, tzinfo=timezone.utc)

    class P:  # 与 Prediction.summary() 同结构的最小替身
        def __init__(self, ph, pdr, pa, o25):
            self.match_key, self.league, self.home, self.away, self.kickoff = "F1:2026-11-28:Lyon-Nice", "F1", "Lyon", \
                "Nice", kick
            self.lam, self.mu = 1.5, 1.0
            self._s = {"markets": {"1x2": {"home": ph, "draw": pdr, "away": pa}, "totals": {"2.5": o25},
                                   "btts_yes": 0.5},
                       "lambda": {"market": [1.45, 1.05]}, "rho": -0.03, "details": {"market": {"rho_market": -0.05}}}

        def summary(self):
            return self._s

    for variant, probs in (("full", (0.55, 0.25, 0.20, 0.5)), ("no_ai", (0.50, 0.27, 0.23, 0.5)),
                           ("stat_only", (0.40, 0.30, 0.30, 0.5))):
        st.save_prediction("r1", P(*probs), variant)
    st.conn.execute("UPDATE predictions SET created_at=?", ((kick - timedelta(hours=3)).isoformat(),))
    c = Candidate(match_key="F1:2026-11-28:Lyon-Nice", label="胜平负·Lyon胜·是", token_id="t", mask=None, p_model=0.55,
                  best_bid=0.44, best_ask=0.45, kind="1x2", selection={"result": "home"})
    c.a_eff, c.ev, c.stake, c.shares, c.accepted, c.p_used = 0.46, 0.1, 20.0, 43.0, True, 0.52
    st.save_signal("r1", c)
    # 信号也必须在开球前（结算只算开球前 ≥ 5 分钟的扫描）
    st.conn.execute("UPDATE signals SET created_at=?", ((kick - timedelta(hours=3)).isoformat(),))
    hist = pd.DataFrame([{"league": "F1", "season": 2026, "date": pd.Timestamp("2026-11-28"), "home": "Lyon",
                          "away": "Nice", "hg": 2.0, "ag": 1.0, "close_ph": 0.52, "close_pd": 0.26, "close_pa": 0.22,
                          "close_po25": 0.55}])
    res = summarize(st.conn, hist, min_matches=1)
    v = {r["variant"]: r for r in res["variants"]}
    assert set(v) >= {"full", "no_ai", "stat_only", "market", "closing_odds"}
    assert v["full"]["logloss_1x2"] < v["no_ai"]["logloss_1x2"] < v["stat_only"]["logloss_1x2"]  # 主队赢了
    sig = res["signals"]
    assert sig["settled"] == 1 and sig["pnl_usdc"] == pytest.approx(20 * (1 / 0.46 - 1), abs=0.01)
    assert sig["clv_mean"] == pytest.approx(0.52 / 0.46 - 1, abs=0.02)  # 收盘主胜约 52%
    assert any("AI 研判" in n for n in res["notes"])
    _json.dumps(res, default=str)
