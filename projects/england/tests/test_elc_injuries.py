"""英冠伤病：按场搜新闻、ESPN 球员分量、名单不严格匹配。全部离线（打桩网络）。"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from engpoly.ai.aggregator import PlayerNews, TeamNews
from engpoly.ai.extractor import ArticleIn, NewsExtractor
from engpoly.ai.schemas import Extraction, PlayerUpdate
from engpoly.data import espn, news
from engpoly.data.news import Article
from engpoly.model.availability import PlayerAvail, team_lineup_adjustment
from engpoly.utils.teams import default_resolver

NOW = datetime.now(timezone.utc)


def _rss(items: list[tuple[str, str, datetime]]) -> str:
    body = "".join(
        f"<item><title>{t}</title><link>http://www.bing.com/news/apiclick.aspx?ref=FexRss&amp;url={u}"
        f"&amp;c=1</link><description>{t}</description><pubDate>{d.strftime('%a, %d %b %Y %H:%M:%S GMT')}</pubDate></item>"
        for t, u, d in items)
    return f'<?xml version="1.0"?><rss version="2.0"><channel><title>x</title>{body}</channel></rss>'


def test_bing_news_unwraps_publisher_url(monkeypatch):
    monkeypatch.setattr(news, "get_text", lambda url, **k: _rss([
        ("Millwall team news", "https%3a%2f%2fwww.example.co.uk%2fmillwall-team-news", NOW)]))
    arts = news.bing_news("Millwall injury news")
    assert len(arts) == 1
    assert arts[0].url == "https://www.example.co.uk/millwall-team-news"
    assert arts[0].source == "bing:example.co.uk"


def test_collect_match_news_filters_window_and_assigns_teams(monkeypatch):
    r = default_resolver()
    kickoff = NOW + timedelta(hours=20)
    pool = [
        Article("bing:a", "https://a/1", "Middlesbrough vs Preston team news: two doubts", "", NOW - timedelta(hours=5)),
        Article("bing:b", "https://b/2", "Middlesbrough injury update on Morris", "", NOW - timedelta(days=1)),
        Article("bing:c", "https://c/3", "Preston North End injury news", "", NOW - timedelta(days=2)),
        Article("bing:d", "https://d/4", "Middlesbrough old injury story", "", NOW - timedelta(days=30)),  # 太旧
        Article("bing:e", "https://e/5", "Middlesbrough after the match", "", kickoff + timedelta(hours=3)),  # 开球后
    ]
    calls = []
    monkeypatch.setattr(news, "bing_news", lambda q: calls.append(q) or [Article(**a.__dict__) for a in pool])
    monkeypatch.setattr(news, "fetch_full_text", lambda url: f"body of {url}")
    out = news.collect_match_news("Middlesbrough", "Preston", r, {"lookback_days": 7}, kickoff)
    assert len(calls) == 3 and "vs" in calls[0]
    boro = [a.url for a in out["Middlesbrough"]]
    pne = [a.url for a in out["Preston"]]
    assert "https://d/4" not in boro and "https://e/5" not in boro
    assert boro[0] == "https://a/1"            # 同时提到两队的 team news 排最前
    assert "https://a/1" in pne and "https://c/3" in pne
    assert all(a.body.startswith("body of") for a in out["Middlesbrough"] + out["Preston"])


def test_collect_match_news_can_skip_full_text(monkeypatch):
    r = default_resolver()
    monkeypatch.setattr(news, "bing_news", lambda q: [Article("bing:a", "https://a/1", "Millwall team news", "", NOW)])
    monkeypatch.setattr(news, "fetch_full_text", lambda url: pytest.fail("不应抓正文"))
    out = news.collect_match_news("Millwall", "Stoke", r, {"match_fetch_full_text": False}, NOW + timedelta(days=1))
    assert out["Millwall"][0].body == ""


def _roster_json(players):
    return {"athletes": [{"displayName": n, "position": {"abbreviation": pos},
                          "statistics": {"splits": {"categories": [
                              {"name": "general", "stats": [{"name": "appearances", "value": apps},
                                                            {"name": "subIns", "value": subs}]},
                              {"name": "offensive", "stats": [{"name": "totalGoals", "value": g},
                                                              {"name": "goalAssists", "value": a}]}]}}}
                         for n, pos, apps, subs, g, a in players]}


def test_roster_stats_parses_espn(monkeypatch):
    monkeypatch.setattr(espn, "get_json", lambda url, params=None: _roster_json(
        [("Largie Ramazani", "F", 15, 2, 5, 1), ("Reserve Keeper", "G", 0, 0, 0, 0)]))
    df = espn.roster_stats("eng.2", "379")
    row = df[df["name"] == "Largie Ramazani"].iloc[0]
    assert (row["position"], row["starts"], row["goals"], row["assists"]) == ("FWD", 13, 5, 1)
    assert df[df["name"] == "Reserve Keeper"].iloc[0]["position"] == "GK"


def _ctx():
    class Cfg:
        def get(self, key, default=None):
            return default
    class Ctx:
        cfg = Cfg()
    return Ctx()


def _players():
    rows = [("Middlesbrough", "Star Striker", "FWD", 18, 0, 9, 3), ("Middlesbrough", "Squad Defender", "DEF", 10, 4, 0, 1),
            ("Middlesbrough", "Never Played", "MID", 0, 0, 0, 0), ("Middlesbrough", "Other Mid", "MID", 18, 0, 2, 4),
            ("Preston", "Some Forward", "FWD", 15, 3, 4, 2)]
    df = pd.DataFrame(rows, columns=["team", "name", "position", "apps", "sub_ins", "goals", "assists"])
    df["starts"] = df["apps"] - df["sub_ins"]
    df["minutes"] = df["starts"] * 82 + df["sub_ins"] * 20
    df["full_name"] = df["name"]
    return df


def test_elc_players_uses_espn_weights_and_falls_back_to_roles():
    from engpoly.runner import elc_players
    when = pd.Timestamp.now(tz="UTC")
    tn = TeamNews(team="Middlesbrough", players={
        "Striker": PlayerNews(name="Striker", prob=0.0, n_sources=1, importance="key", position="FWD",
                              out_duration="new", returning=False, latest_utc=when, evidence="Striker is out"),
        "New Signing": PlayerNews(name="New Signing", prob=0.0, n_sources=1, importance="regular", position="MID",
                                  out_duration="new", returning=False, latest_utc=when, evidence="out"),
    })
    ps, team_x = elc_players(_ctx(), "Middlesbrough", _players(), {"Middlesbrough": 19}, tn, None)
    by = {p.name: p for p in ps}
    assert team_x == pytest.approx((9 + 3 + 0 + 1 + 0 + 0 + 2 + 4) / 19)
    star = by["Star Striker"]  # 姓氏匹配到 ESPN 名单
    assert star.source == "espn+news" and star.xgi90 is not None and star.minutes_share > 0.8
    assert by["New Signing"].source == "news" and by["New Signing"].xgi90 is None
    adj = team_lineup_adjustment("Middlesbrough", ps, team_x, {})
    assert adj.own_attack_log < -0.05  # 头号射手缺阵，进攻明显下降


def test_elc_players_lineup_marks_absent_regulars():
    from engpoly.runner import elc_players
    lu = {"Middlesbrough": {"starters": ["Other Mid", "Squad Defender"], "bench": [], "fetched": pd.Timestamp.now(tz="UTC")}}
    ps, _ = elc_players(_ctx(), "Middlesbrough", _players(), {"Middlesbrough": 19}, None, lu)
    by = {p.name: p for p in ps}
    assert by["Star Striker"].play_prob == 0.0 and by["Other Mid"].play_prob == 1.0
    assert "Never Played" not in by  # 0 分钟的人不进表


def test_espn_zero_minute_player_not_penalised():
    p = PlayerAvail(name="X", team="T", position="MID", minutes_share=0.0, play_prob=0.0, importance="key", source="espn")
    adj = team_lineup_adjustment("T", [p], None, {})
    assert adj.own_attack_log == 0 and adj.opp_attack_log == 0


class _LLM:
    model = "fake"

    def __init__(self, payload):
        self.payload = payload

    def chat_json(self, system, user, max_tokens=None):
        return self.payload


def test_extractor_non_strict_roster_keeps_unknown_players():
    body = "Boss confirmed John Newman is out with a hamstring injury. Ramazani is a doubt."
    payload = {"team": "Burnley", "relevant": True, "player_updates": [
        {"player_name": "John Newman", "status": "out", "evidence": "John Newman is out with a hamstring injury"},
        {"player_name": "Ramazani", "status": "doubtful", "evidence": "Ramazani is a doubt"}]}
    art = ArticleIn("n1", "Burnley", "Preston", "", "bing:x", "", "Burnley team news", body)
    roster = [("Largie Ramazani", "FWD")]
    strict = NewsExtractor(_LLM(payload)).extract(art, roster)
    loose = NewsExtractor(_LLM(payload)).extract(art, roster, strict_roster=False)
    assert [p.player_name for p in strict.player_updates] == ["Largie Ramazani"]
    assert sorted(p.player_name for p in loose.player_updates) == ["John Newman", "Largie Ramazani"]


def test_likely_starter_gets_no_boost_but_returning_player_does():
    likely = PlayerAvail(name="A", team="T", position="DEF", xgi90=0.3, minutes_share=0.5, play_prob=1.0,
                         importance="regular", source="espn+news")
    back = PlayerAvail(name="B", team="T", position="FWD", xgi90=0.5, minutes_share=0.2, play_prob=0.9,
                       importance="key", returning=True, source="espn+news")
    assert team_lineup_adjustment("T", [likely], 2.0, {}).items == []
    adj = team_lineup_adjustment("T", [back], 2.0, {})
    assert adj.own_attack_log > 0


def test_likely_players_are_treated_as_available():
    # 预测首发文章里的“likely”（0.8）不应该扣分；存疑（0.5）照常扣
    likely = PlayerAvail(name="A", team="T", position="FWD", xgi90=0.5, minutes_share=0.85, play_prob=0.8,
                         source="espn+news")
    doubt = PlayerAvail(name="B", team="T", position="FWD", xgi90=0.5, minutes_share=0.85, play_prob=0.5,
                        source="espn+news")
    no_data = PlayerAvail(name="C", team="T", position="MID", play_prob=0.8, importance="key", source="news")
    assert team_lineup_adjustment("T", [likely, no_data], 2.0, {}).items == []
    assert team_lineup_adjustment("T", [doubt], 2.0, {}).own_attack_log < 0
