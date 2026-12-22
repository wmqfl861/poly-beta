"""赛前公布的大名单（squad_list）：抽取校验、只取开球前 3 天内的最新一份、不在名单 = 缺阵；"不含新闻"的对照版本。"""
from datetime import datetime, timedelta, timezone

import pandas as pd

from ligue_poly.config import load_config
from ligue_poly.data.news import Article
from ligue_poly.model.lineup import compute_player_values
from ligue_poly.news_ai.extract import Fact, aggregate, validate_facts
from ligue_poly.pipeline import Engine, MatchInfo
from ligue_poly.synthetic import synthetic_league, synthetic_squad

NOW = datetime(2026, 12, 9, 10, tzinfo=timezone.utc)
NAMES = ["Greif", "Descamps", "Niakhaté", "Bacher", "Tagliafico", "Maitland-Niles", "Mangala", "Tessmann",
         "Tolisso", "Morton", "Nuamah", "Fofana", "Rodríguez", "Mikautadze", "Karabec", "Abner", "Kumbedi",
         "Mata", "Benrahma", "Sulc", "Merah", "Zeffane"]
SQUAD = {"Lyon": {i + 1: n for i, n in enumerate(NAMES)}}


def _art(hours=20):
    return Article("https://www.ol.fr/x", "Le groupe pour Lens", "", "OL", NOW - timedelta(hours=hours), {"Lyon"},
                   body="Le groupe lyonnais : " + ", ".join(NAMES[:20]))


def test_squad_list_validation():
    raw = {"facts": [
        {"team": "Lyon", "player": None, "fact_type": "squad_list", "status": "unknown", "players": NAMES[:20],
         "lineup_for": "upcoming", "is_official": True, "confidence": 0.95, "evidence": "Le groupe lyonnais : Greif"},
        {"team": "Lyon", "player": None, "fact_type": "squad_list", "status": "unknown", "players": NAMES[:10],
         "evidence": "Le groupe lyonnais : Greif"},                      # 不完整的名单不要
        {"team": "Lyon", "player": None, "fact_type": "squad_list", "status": "unknown", "players": NAMES[:20],
         "lineup_for": "played", "evidence": "Le groupe lyonnais : Greif"},  # 已经踢过的那场不要
        {"team": "Lyon", "player": None, "fact_type": "squad_list", "status": "unknown", "players": NAMES[:20],
         "competition": "europe", "evidence": "Le groupe lyonnais : Greif"},  # 欧战的大名单不要
    ]}
    facts = validate_facts(raw, _art(), SQUAD)
    assert len(facts) == 1 and facts[0].fact_type == "squad_list" and len(facts[0].lineup_ids) == 20


def _list_fact(ids, hours_before, official=True, kickoff=NOW):
    return Fact(team="Lyon", player=None, player_id=None, fact_type="squad_list", status="unknown",
                rotation_level="none", direction="neutral", expected_return=None, affects_next_match=True,
                is_official=official, is_rumor=False, confidence=0.9, evidence="e", summary_zh="大名单", url="u",
                source="OL", published=kickoff - timedelta(hours=hours_before), reliability=1.0,
                lineup_ids=list(ids), lineup_names=[SQUAD["Lyon"][i] for i in ids])


def test_aggregate_keeps_latest_official_list_within_three_days():
    old = _list_fact(range(1, 21), hours_before=100)          # 开球前 4 天多：太早
    media = _list_fact(range(1, 20), hours_before=10, official=False)
    club = _list_fact(range(2, 22), hours_before=20)          # 官方的优先于更晚的媒体版本
    st = aggregate([old, media, club], match_date=NOW, now=NOW - timedelta(hours=1))["Lyon"]
    assert st.squad_list["official"] and st.squad_list["ids"] == list(range(2, 22))
    st2 = aggregate([old], match_date=NOW, now=NOW)["Lyon"]
    assert st2.squad_list is None


def _engine(tmp_path):
    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path)
    cfg["leagues"] = ["F2"]
    hist, truth = synthetic_league("F2", seed=5)
    e = Engine(cfg)
    e.load_history(history=hist)
    e.fit(ref_date=hist.date.max() + pd.Timedelta(days=3))
    return e, truth


def test_players_missing_from_official_list_are_out_and_no_news_ignores_it(tmp_path):
    e, truth = _engine(tmp_path)
    h, a = truth["teams"][0], truth["teams"][1]
    kick = datetime.now(timezone.utc) + timedelta(hours=20)
    sq = compute_player_values(synthetic_squad(h, matches_played=20))
    star = sq.sort_values("presence", ascending=False).iloc[0]
    listed = [int(p) for p in sq["player_id"] if p != star["player_id"]][:20]
    f = Fact(team=h, player=None, player_id=None, fact_type="squad_list", status="unknown", rotation_level="none",
             direction="neutral", expected_return=None, affects_next_match=True, is_official=True, is_rumor=False,
             confidence=0.95, evidence="e", summary_zh="大名单", url="u", source="club",
             published=datetime.now(timezone.utc) - timedelta(hours=1), reliability=1.0,
             lineup_ids=listed, lineup_names=[])

    def info():
        i = MatchInfo("F2", h, a, kick, home_squad=sq)
        i.facts = [f]
        return i

    p = e.predict(info())
    miss = {m["player"]: m for m in p.details["lineup"]["home"]["missing"]}
    assert star["name"] in miss and miss[star["name"]]["pi"] == 0.0
    assert miss[star["name"]].get("reason") == "不在官方大名单里"
    assert p.details["squad_list"]["home"]["official"] and p.details["squad_list"]["home"]["players"] == 20
    q = e.predict(info(), use_news=False)   # 对照版本：不读新闻，大名单不起作用
    assert star["name"] not in {m["player"] for m in q.details["lineup"]["home"]["missing"]}
    assert q.lam != p.lam


def test_watch_interval_tightens_near_kickoff():
    from ligue_poly.cli import watch_interval_minutes

    assert watch_interval_minutes(NOW + timedelta(hours=1), now=NOW) == 15      # 官方首发窗口
    assert watch_interval_minutes(NOW + timedelta(hours=20), now=NOW) == 60     # 发布会、大名单
    assert watch_interval_minutes(NOW + timedelta(days=3), now=NOW) == 180
    assert watch_interval_minutes(None, now=NOW) == 180


def test_llm_client_respects_deadline():
    import time as _t

    import pytest
    from ligue_poly.news_ai.llm import LLMClient, LLMError

    class Boom:
        calls = 0

        def post(self, *a, **k):
            Boom.calls += 1
            raise AssertionError("不应在预算用完后再发请求")

    c = LLMClient("http://x", "k", "m", session=Boom())
    c.deadline = _t.monotonic() - 1
    with pytest.raises(LLMError):
        c.chat_json("s", "u")
    assert Boom.calls == 0


def test_odds_consensus_skips_event_with_invalid_odds():
    from ligue_poly.data.odds_api import consensus

    def ev(h, a, prices):
        return {"home_team": h, "away_team": a, "commence_time": "2026-12-12T19:00:00Z",
                "bookmakers": [{"key": "pinnacle", "last_update": "x", "markets": [{"key": "h2h", "outcomes": [
                    {"name": h, "price": prices[0]}, {"name": a, "price": prices[1]}, {"name": "Draw", "price": prices[2]}]}]}]}

    out = consensus([ev("Red Star", "Grenoble", (1.0, 100.0, 100.0)), ev("Metz", "Reims", (2.6, 2.7, 3.4))])
    assert list(out) == [("Metz", "Reims", "2026-12-12")]  # 一场停盘不该拖垮其余场次的参考赔率
