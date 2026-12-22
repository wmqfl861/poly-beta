"""API-Football 解析（按官方文档的返回格式构造）、伤停 + 新闻 → 阵容调整、cli news、scan 使用阵容调整。"""
from datetime import datetime, timezone

import math

import pandas as pd
import pytest

from calcio_edge.data import api_football as af
from calcio_edge.data.history import add_proxy_xg
from calcio_edge.live.availability import AvailabilityInputs, build_tracker, collect_news, match_adjustments
from calcio_edge.live.scanner import ScanConfig, scan
from calcio_edge.news.schema import ArticleExtraction

NOW = datetime(2026, 12, 7, 4, 0, tzinfo=timezone.utc)


def _player(pid, name, pos, starts, minutes, goals=0, assists=0, team=(489, "AC Milan")):
    return {"player": {"id": pid, "name": name}, "statistics": [
        {"team": {"id": 999, "name": "Old Club"}, "league": {"id": 135}, "games": {"appearences": 2, "lineups": 2, "minutes": 180, "position": pos}, "goals": {"total": 5}},
        {"team": {"id": team[0], "name": team[1]}, "league": {"id": 135},
         "games": {"appearences": starts + 1, "lineups": starts, "minutes": minutes, "position": pos},
         "goals": {"total": goals, "assists": assists}, "shots": {"total": goals * 3}}]}


MILAN = [_player(1, "M. Maignan", "Goalkeeper", 14, 1260), _player(2, "F. Tomori", "Defender", 13, 1170),
         _player(3, "S. Gabbia", "Defender", 12, 1100), _player(4, "Y. Fofana", "Midfielder", 13, 1150, 1, 2),
         _player(5, "C. Pulisic", "Attacker", 13, 1100, 7, 3), _player(6, "R. Leao", "Attacker", 12, 1000, 5, 4),
         _player(7, "Riserva", "Attacker", 1, 150, 0, 0)]
INTER = [_player(11, "Y. Sommer", "Goalkeeper", 14, 1260, team=(505, "Inter")),
         _player(12, "A. Bastoni", "Defender", 14, 1260, 1, 2, team=(505, "Inter")),
         _player(13, "L. Martinez", "Attacker", 13, 1150, 9, 2, team=(505, "Inter")),
         _player(14, "M. Thuram", "Attacker", 12, 1050, 6, 4, team=(505, "Inter"))]
FIXTURES = [{"fixture": {"id": 7001, "referee": "D. Doveri, Italy", "date": "2026-12-08T19:45:00+00:00", "status": {"short": "NS"}},
             "league": {"id": 135, "round": "Regular Season - 15"},
             "teams": {"home": {"id": 489, "name": "AC Milan"}, "away": {"id": 505, "name": "Inter"}}}]
INJURIES = [
    {"player": {"id": 5, "name": "C. Pulisic", "type": "Missing Fixture", "reason": "Hamstring Injury"},
     "team": {"id": 489, "name": "AC Milan"}, "fixture": {"id": 7001, "date": "2026-12-08T19:45:00+00:00"}},
    {"player": {"id": 11, "name": "Y. Sommer", "type": "Missing Fixture", "reason": "Red Card"},
     "team": {"id": 505, "name": "Inter"}, "fixture": {"id": 7001, "date": "2026-12-08T19:45:00+00:00"}},
    {"player": {"id": 99, "name": "Mai Visto", "type": "Missing Fixture", "reason": "Knee Injury"},
     "team": {"id": 489, "name": "AC Milan"}, "fixture": {"id": 7001, "date": "2026-12-08T19:45:00+00:00"}},
]


def fake_getter(url, params, headers, timeout):
    assert headers["x-apisports-key"] == "test-key"
    path = url.split("v3.football.api-sports.io/")[1]
    if path == "fixtures":
        return {"errors": [], "response": FIXTURES}, {"x-ratelimit-requests-remaining": "97"}
    if path == "injuries":
        return {"errors": [], "response": INJURIES}, {}
    if path == "players":
        squad = MILAN if params["team"] == 489 else INTER
        page = params["page"]
        return {"errors": [], "paging": {"current": page, "total": 2}, "response": squad[:4] if page == 1 else squad[4:]}, {}
    if path == "fixtures/lineups":
        return {"errors": [], "response": []}, {}
    raise AssertionError(path)


def _rosters(client):
    return {"AC Milan": af.player_values(client.player_stats("serie_a", 489, 2026)),
            "Inter": af.player_values(client.player_stats("serie_a", 505, 2026))}


def test_api_football_client_and_parsers():
    c = af.ApiFootball("test-key", min_interval=0, getter=fake_getter)
    fx = c.fixtures("serie_a", "2026-12-07", "2026-12-10")
    assert fx.loc[0, ["fixture_id", "home", "away", "referee", "status"]].tolist() == [7001, "AC Milan", "Inter", "D. Doveri, Italy", "NS"]
    assert fx.loc[0, "kickoff"] == pd.Timestamp("2026-12-08 19:45")
    inj = c.injuries("serie_a", "2026-12-08")
    assert inj["suspended"].tolist() == [False, True, False]
    st = c.player_stats("serie_a", 489, 2026)
    assert len(st) == 7 and st.loc[st.player == "C. Pulisic", "goals"].item() == 7  # 只取本队那条（转会前的 5 球不算）
    v = af.player_values(st)
    pul, ris = v[v.player == "C. Pulisic"].iloc[0], v[v.player == "Riserva"].iloc[0]
    assert pul.start_share == pytest.approx(13 / 14) and ris.start_share == pytest.approx(1 / 14)
    assert pul.att_value > ris.att_value > 0 and v.loc[v.position == "G", "def_value"].item() == 1.0
    assert c.used == 4 and c.remaining == "97"
    assert af.season_of("2026-12-07") == 2026 and af.season_of("2027-03-01") == 2026


def test_api_football_errors_are_raised():
    def plan_error(url, params, headers, timeout):
        return {"errors": {"plan": "Free plans do not have access to this season"}, "response": []}, {}

    c = af.ApiFootball("test-key", min_interval=0, getter=plan_error)
    with pytest.raises(af.ApiFootballError, match="plan"):
        c.injuries("serie_a", "2026-12-08")
    c2 = af.ApiFootball("test-key", budget=1, min_interval=0, getter=fake_getter)
    c2.fixtures("serie_a", "2026-12-07", "2026-12-10")
    with pytest.raises(af.ApiFootballError, match="预算"):
        c2.fixtures("serie_a", "2026-12-07", "2026-12-10")


def test_injuries_news_and_lineups_move_rates():
    c = af.ApiFootball("test-key", min_interval=0, getter=fake_getter)
    rosters = _rosters(c)
    fx = c.fixtures("serie_a", "2026-12-07", "2026-12-10")
    base = match_adjustments(fx, rosters, build_tracker(AvailabilityInputs(rosters), NOW)[0], NOW)
    assert base.loc[0, "dlog_home"] == pytest.approx(0.0) and base.loc[0, "dlog_away"] == pytest.approx(0.0)

    tr, log = build_tracker(AvailabilityInputs(rosters, c.injuries("serie_a", "2026-12-08")), NOW)
    assert tr.p_start("11", NOW) == 0.0                    # 红牌停赛：直接锁定
    assert tr.p_start("5", NOW) < 0.1                       # 伤停名单 'Missing Fixture'：大幅降低
    assert len(log) == 2                                    # 本赛季没出场的球员被忽略
    adj = match_adjustments(fx, rosters, tr, NOW).iloc[0]
    # 米兰：缺主力攻击手（自己进球 ↓）+ 国米门将停赛（米兰进球 ↑）；国米：米兰少一个攻击手，防守略弱（国米进球微升）
    assert abs(adj.dlog_home) < 0.3 and 0.0 < adj.dlog_away < 0.05
    assert "Pulisic" in adj.home_absent and "Sommer" in adj.away_absent
    own_h = match_adjustments(fx, {"AC Milan": rosters["AC Milan"], "Inter": rosters["Inter"].iloc[0:0]}, tr, NOW).iloc[0]
    assert own_h.dlog_home < 0 < adj.dlog_home - own_h.dlog_home  # 米兰缺攻击手是负贡献，国米门将停赛是正贡献
    assert own_h.dlog_away == pytest.approx(adj.dlog_away)  # 国米没有球员数据时，国米自己那部分不调整

    news = [{"team": "Inter", "provider": "zhipu",
             "article": {"title": "Inter, Martinez ko", "source": "La Gazzetta dello Sport", "published_at": NOW},
             "result": ArticleExtraction.model_validate({"relevant": True, "events": [
                 {"team": "Inter", "player": "Lautaro Martinez", "event_type": "injury", "status": "out", "certainty": "reported", "evidence": "Lautaro out"},
                 {"team": "Inter", "player": None, "event_type": "motivation", "certainty": "rumor", "intensity": 1, "evidence": "derby"}]})}]
    tr2, log2 = build_tracker(AvailabilityInputs(rosters, None, news), NOW)
    assert tr2.p_start("13", NOW) < 0.3 and any(e["status"] == "motivation" for e in log2)
    tr3, _ = build_tracker(AvailabilityInputs(rosters, None, [], {"Inter": {"11", "12", "13"}}), NOW)
    assert tr3.p_start("14", NOW) == 0.0 and tr3.p_start("13", NOW) == 1.0


def test_collect_news_filters_and_calls_llm():
    feed = [{"title": "Inter, infortunio per Lautaro", "summary": "", "url": "u1", "source": "Sky Sport", "published_at": NOW},
            {"title": "Inter, la storia del club", "summary": "", "url": "u2", "source": "x", "published_at": NOW},
            {"title": "Inter, infortunio vecchio", "summary": "", "url": "u3", "source": "x", "published_at": datetime(2026, 11, 1, tzinfo=timezone.utc)}]

    class Router:
        calls = []

        def extract(self, art):
            self.calls.append(art["url"])
            return ArticleExtraction(relevant=True, events=[]), "zhipu"

    r = Router()
    assert collect_news({"Inter": ["Inter"]}, r, NOW, fetch=lambda url, src: feed) == []  # 没有事件的文章不保留
    assert r.calls == ["u1"]  # 无关键词、超过 48 小时的都没交给 LLM


def test_cli_news_end_to_end(monkeypatch, tmp_path):
    from calcio_edge import cli

    monkeypatch.setenv("API_FOOTBALL_KEY", "test-key")
    monkeypatch.setattr(af, "_requests_get", fake_getter)
    monkeypatch.setattr(pd.Timestamp, "now", classmethod(lambda cls, tz=None: pd.Timestamp("2026-12-07 04:00", tz="UTC")))
    out = tmp_path / "availability.csv"
    cli.main(["news", "--mode", "article", "--leagues", "serie_a", "--no-llm", "--min-interval", "0", "--cache", str(tmp_path / "cache"),
              "--out", str(out), "--log-dir", str(tmp_path / "logs")])
    adj = pd.read_csv(out)
    assert adj.loc[0, "home"] == "AC Milan" and adj.loc[0, "dlog_home"] != 0
    assert (tmp_path / "logs" / "injuries_log.csv").exists() and (tmp_path / "logs" / "evidence_log.csv").exists()
    assert len(list((tmp_path / "cache").glob("players_serie_a_2026_*.json"))) == 2  # 球员数据已缓存


def test_scan_applies_availability_to_model_part(history):
    df, _ = add_proxy_xg(history)
    now = history.date.max() + pd.Timedelta(days=1)
    ev = {"title": "A00 vs. A01", "markets": [{"question": "A00 vs. A01: O/U 2.5", "sportsMarketType": "totals", "line": 2.5,
                                               "outcomes": '["Over", "Under"]', "clobTokenIds": '["t1", "t2"]',
                                               "bestBid": 0.45, "bestAsk": 0.47}]}
    adjust = pd.DataFrame([{"home": "A00", "away": "A01", "dlog_home": -0.10, "dlog_away": 0.05}])
    s0 = scan(df, {"serie_a": [ev]}, None, cfg=ScanConfig(), now=now)
    s1 = scan(df, {"serie_a": [ev]}, None, cfg=ScanConfig(), now=now, adjust=adjust)
    assert s1.loc[0, "λ"] == pytest.approx(s0.loc[0, "λ"] * math.exp(-0.10))
    assert s1.loc[0, "μ"] == pytest.approx(s0.loc[0, "μ"] * math.exp(0.05))
    assert s1.loc[0, "阵容调整"] == "-0.100/+0.050" and s0.loc[0, "阵容调整"] == ""


def test_cli_news_falls_back_to_odds_api_fixtures(monkeypatch, tmp_path, capsys):
    from calcio_edge import cli
    from calcio_edge.data import odds_api

    def suspended(url, params, headers, timeout):
        return {"errors": {"access": "Your account is suspended"}, "response": []}, {}

    monkeypatch.setenv("API_FOOTBALL_KEY", "test-key")
    monkeypatch.setenv("ODDS_API_KEY", "odds-key")
    monkeypatch.setattr(af, "_requests_get", suspended)
    ko = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=30)).isoformat()
    monkeypatch.setattr(odds_api, "fetch_events", lambda lg, key: [
        {"id": "e1", "commence_time": ko, "home_team": "Inter Milan", "away_team": "Torino"}])
    out = tmp_path / "availability.csv"
    cli.main(["news", "--mode", "article", "--leagues", "serie_a", "--no-llm", "--min-interval", "0", "--cache", str(tmp_path / "c"),
              "--data", str(tmp_path / "none"), "--out", str(out), "--log-dir", str(tmp_path / "logs")])
    text = capsys.readouterr().out
    assert "suspended" in text and "The Odds API 的赛程" in text and "Inter Milan vs Torino" in text
    assert pd.read_csv(out).loc[0, "dlog_home"] == 0.0
    assert (tmp_path / "logs" / "news_digest.txt").exists()


def test_stale_news_names_and_certainty_are_cleaned():
    news = [{"team": "Benevento", "provider": "zhipu",
             "article": {"title": "Le formazioni di Juve Stabia-Benevento", "source": "Fan blog", "published_at": NOW},
             "result": ArticleExtraction.model_validate({"relevant": True, "events": [
                 {"team": "Benevento", "player": "Verdi", "event_type": "confirmed_lineup", "status": "probable_starter",
                  "certainty": "official", "evidence": "le formazioni", "match": "Juve Stabia-Benevento"},
                 {"team": "Benevento", "player": "Rossi", "event_type": "injury", "status": "out",
                  "certainty": "official", "evidence": "Rossi ko", "match": "Benevento-Padova"},
                 {"team": "Benevento", "player": "unknown", "event_type": "rotation_hint", "status": "bench",
                  "certainty": "reported", "evidence": "turnover"}]})}]
    inp = AvailabilityInputs({}, None, news, {}, ["Benevento", "Padova"], {"Benevento": "Padova", "Padova": "Benevento"})
    _, log = build_tracker(inp, NOW)
    assert [e["player"] for e in log] == ["Rossi", None]           # 上一轮的首发被剔除，"unknown" 变成球队层面
    assert log[0]["certainty"] == "reported"                         # 普通网站标“官方”降为“报道”


def test_squads_fix_team_attribution_and_drop_non_players():
    def ev(player, team="Venezia"):
        return {"team": team, "player": player, "event_type": "injury", "status": "out", "certainty": "reported", "evidence": "x"}

    news = [{"team": "Venezia", "provider": "zhipu",
             "article": {"title": "Venezia-Sassuolo", "source": "x", "published_at": NOW},
             "result": ArticleExtraction.model_validate({"relevant": True, "events": [ev("Berardi"), ev("regia"), ev("Yeboah"), ev("Rossi", "Juventus")]})}]
    squads = {"US Sassuolo Calcio": ["Domenico Berardi", "Andrea Consigli"], "Venezia FC": ["John Yeboah", "Filip Stankovic"],
              "Juventus FC": ["Mario Rossi"]}
    opp = {"Venezia": "Sassuolo", "Sassuolo": "Venezia"}
    _, log = build_tracker(AvailabilityInputs({}, None, news, {}, ["Venezia", "Sassuolo"], opp, squads), NOW)
    assert [(e["team"], e["player"]) for e in log] == [("Sassuolo", "Berardi"), ("Venezia", "Yeboah")]


def test_fetch_squads_parses_and_caches(tmp_path):
    from calcio_edge.data.football_data_org import fetch_squads

    calls = []

    def getter(url, headers):
        calls.append(url)
        assert headers["X-Auth-Token"] == "k"
        return {"teams": [{"name": "US Sassuolo Calcio", "squad": [{"name": "Domenico Berardi", "position": "Offence"}]}]}

    assert fetch_squads("k", cache_dir=tmp_path, getter=getter) == {"US Sassuolo Calcio": ["Domenico Berardi"]}
    fetch_squads("k", cache_dir=tmp_path, getter=getter)
    assert len(calls) == 1


def test_cli_news_after_hours_skips_matches_in_post_lineup_window(monkeypatch, tmp_path, capsys):
    """paper-run 赛前那一轮：开球前不到 0.95 小时的比赛归首发后那一轮，不再量化一遍。"""
    from calcio_edge import cli
    from calcio_edge.data import odds_api

    def suspended(url, params, headers, timeout):
        return {"errors": {"access": "Your account is suspended"}, "response": []}, {}

    monkeypatch.setenv("API_FOOTBALL_KEY", "test-key")
    monkeypatch.setenv("ODDS_API_KEY", "odds-key")
    monkeypatch.setattr(af, "_requests_get", suspended)
    now = pd.Timestamp.now(tz="UTC")
    monkeypatch.setattr(odds_api, "fetch_events", lambda lg, key: [
        {"id": "e1", "commence_time": (now + pd.Timedelta(hours=0.5)).isoformat(), "home_team": "Inter Milan", "away_team": "Torino"},
        {"id": "e2", "commence_time": (now + pd.Timedelta(hours=2)).isoformat(), "home_team": "AC Milan", "away_team": "Lazio"}])
    out = tmp_path / "availability.csv"
    cli.main(["news", "--mode", "article", "--leagues", "serie_a", "--no-llm", "--min-interval", "0", "--cache", str(tmp_path / "c"),
              "--data", str(tmp_path / "none"), "--out", str(out), "--log-dir", str(tmp_path / "logs"),
              "--within-hours", "3.2", "--after-hours", "0.95"])
    assert "只量化 0.95–3.2 小时内开球的 1 场" in capsys.readouterr().out
    adj = pd.read_csv(out)
    assert list(adj["home"]) == ["AC Milan"]
