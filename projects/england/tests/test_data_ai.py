import json

import numpy as np
import pandas as pd

from engpoly.ai.aggregator import SourcedExtraction, aggregate_team_news
from engpoly.ai.extractor import ArticleIn, NewsExtractor, match_player, verify_evidence
from engpoly.ai.llm import extract_json
from engpoly.ai.schemas import Extraction
from engpoly.backtest.backtest import betting_simulation, evaluate, fit_calibration, walk_forward
from engpoly.data.football_data_uk import parse_csv
from engpoly.data.news import dedupe, parse_rss
from engpoly.model.dixon_coles import simulate_league
from engpoly.utils.teams import TeamResolver, normalize

NEWS_CFG = {
    "source_weights": {"official": 1.0, "reputable": 0.8, "tabloid": 0.5, "fan": 0.3, "unknown": 0.5},
    "rumor_factor": 0.5,
    "event_effects": {"rotation_expected": {"attack": -0.04, "opp_attack": 0.03, "uncertain": False},
                      "manager_change": {"attack": 0.0, "opp_attack": 0.0, "uncertain": True},
                      "other": {"attack": 0.0, "opp_attack": 0.0, "uncertain": False}},
    "magnitude_scale": {"small": 0.5, "medium": 1.0, "large": 1.5},
}

ARTICLE = ("Leicester City boss confirmed on Friday that striker Jamie Vardy will miss Saturday's game with a "
           "hamstring problem. Midfielder Harry Winks is a doubt after picking up a knock in training. "
           "The manager also said he expects to rotate ahead of next week's cup semi-final.")


# ---------------------------------------------------------------- teams
def test_team_resolver_variants():
    r = TeamResolver()
    for raw, canon in [("Manchester United FC", "Man United"), ("Man Utd", "Man United"), ("Nottingham Forest", "Nott'm Forest"),
                       ("Brighton & Hove Albion", "Brighton"), ("Wolverhampton Wanderers FC", "Wolves"),
                       ("Queens Park Rangers", "QPR"), ("Sheffield Wednesday", "Sheffield Weds"), ("Wrexham AFC", "Wrexham"),
                       ("Tottenham Hotspur", "Tottenham"), ("Hull City AFC", "Hull")]:
        assert r.resolve(raw) == canon, raw
    assert r.resolve("Manchester City") == "Man City"
    assert r.find_in_text("Spread: Sheffield United FC (-1.5)", ["Sheffield United", "Wrexham"]) == "Sheffield United"
    assert normalize("Nott'm Forest") == "nottm forest"


# ---------------------------------------------------------------- football-data.co.uk
def test_parse_football_data_csv():
    csv = ("Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HTHG,HTAG,HTR,Referee,HxG,AxG,HS,AS,HST,AST,HF,AF,HC,AC,HY,AY,HR,AR,"
           "PSH,PSD,PSA,PSCH,PSCD,PSCA,P>2.5,P<2.5,PC>2.5,PC<2.5,AHh,PAHH,PAHA,AHCh,PCAHH,PCAHA\n"
           "E1,14/08/2026,20:00,Wolves,Blackburn,2,2,D,1,1,D,F Hallam,1.97,0.84,15,8,6,3,10,12,7,3,2,1,0,0,"
           "1.80,3.70,4.60,1.75,3.80,4.90,1.95,1.90,1.92,1.98,-0.75,1.95,1.95,-0.75,1.93,1.97\n"
           "E1,15/08/2026,15:00,Sheffield Weds,QPR,0,1,A,0,0,D,T Bramall,,,9,11,2,4,11,9,4,6,3,2,1,0,"
           "2.60,3.20,2.80,2.55,3.25,2.85,2.20,1.70,2.25,1.68,0,1.95,1.95,0,1.92,1.98\n")
    df = parse_csv(csv.encode("utf-8"), "E1", "2627", TeamResolver())
    assert list(df["home"]) == ["Wolves", "Sheffield Weds"] and list(df["away"]) == ["Blackburn", "QPR"]
    assert df.loc[0, "hxg"] == 1.97 and np.isnan(df.loc[1, "hxg"])
    assert df.loc[0, "referee"] == "F Hallam" and df.loc[1, "hr"] == 1
    assert df.loc[0, "psc_h"] == 1.75 and df.loc[0, "pc_o25"] == 1.92 and df.loc[0, "ahc_line"] == -0.75
    assert df.loc[0, "date"] == pd.Timestamp("2026-08-14 20:00")


# ---------------------------------------------------------------- RSS
def test_parse_rss_and_dedupe():
    xml = """<?xml version="1.0"?><rss><channel>
      <item><title>Vardy out for Leicester</title><link>https://example.com/a?utm=1</link>
        <description>&lt;p&gt;Striker misses game&lt;/p&gt;</description><pubDate>Sat, 05 Dec 2026 10:00:00 GMT</pubDate>
        <source url="https://bbc.co.uk">BBC</source></item>
      <item><title>Vardy out for Leicester!</title><link>https://example.com/b</link>
        <pubDate>Sat, 05 Dec 2026 09:00:00 GMT</pubDate></item>
    </channel></rss>"""
    arts = parse_rss(xml, "google_news")
    assert len(arts) == 2 and arts[0].summary == "Striker misses game" and arts[0].source == "google_news:BBC"
    assert len(dedupe(arts)) == 1
    assert arts[0].key("Leicester") != arts[0].key("Watford")


# ---------------------------------------------------------------- AI extraction
def test_verify_evidence_and_match_player():
    assert verify_evidence("striker Jamie Vardy will miss Saturday's game", ARTICLE)
    assert verify_evidence("Striker Jamie Vardy will miss Saturdays game with a hamstring issue", ARTICLE)  # 轻微改写
    assert not verify_evidence("Vardy has been ruled out for six weeks with a broken leg", ARTICLE)
    roster = ["Jamie Vardy", "Harry Winks", "Mads Hermansen"]
    assert match_player("Vardy", roster) == "Jamie Vardy"
    assert match_player("H. Winks", roster) == "Harry Winks"
    assert match_player("Kasey McAteer", roster) is None


def test_extract_json_tolerates_fences():
    assert extract_json('Here you go:\n```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('noise {"b": [1, 2]} trailing') == {"b": [1, 2]}


class FakeLLM:
    model = "fake"

    def __init__(self, payload):
        self.payload = payload

    def chat_json(self, system, user, max_tokens=1500):
        assert "Leicester City" in user and "Jamie Vardy" in user
        return self.payload


def test_extractor_drops_hallucinated_items():
    payload = {"team": "Leicester City", "relevant": True, "source_reliability": "official", "is_rumor": False,
               "player_updates": [
                   {"player_name": "Jamie Vardy", "status": "out", "importance": "key", "position": "FWD",
                    "evidence": "striker Jamie Vardy will miss Saturday's game with a hamstring problem", "confidence": 0.95},
                   {"player_name": "Harry Winks", "status": "doubtful", "position": "MID",
                    "evidence": "Midfielder Harry Winks is a doubt after picking up a knock in training", "confidence": 0.8},
                   {"player_name": "Mads Hermansen", "status": "out", "position": "GK",
                    "evidence": "Hermansen has been ruled out for a month", "confidence": 0.9}],  # 原文没有 → 丢弃
               "team_events": [{"type": "rotation_expected", "direction": "negative", "magnitude": "medium",
                                "evidence": "he expects to rotate ahead of next week's cup semi-final", "confidence": 0.8}]}
    ex = NewsExtractor(FakeLLM(payload), db=None)
    art = ArticleIn("n1", "Leicester City", "Watford", "2026-12-12T15:00:00Z", "bbc", "2026-12-11T09:00:00Z",
                    "Leicester team news", ARTICLE)
    out = ex.extract(art, [("Jamie Vardy", "FWD"), ("Harry Winks", "MID"), ("Mads Hermansen", "GK")])
    names = [p.player_name for p in out.player_updates]
    assert names == ["Jamie Vardy", "Harry Winks"]
    assert out.player_updates[0].prob() == 0.0 and out.player_updates[1].prob() == 0.5
    assert len(out.team_events) == 1


def test_aggregate_team_news_merges_and_marks_fresh():
    early = Extraction.model_validate({"team": "L", "source_reliability": "tabloid", "player_updates": [
        {"player_name": "Jamie Vardy", "status": "doubtful", "importance": "key", "evidence": "x" * 20, "confidence": 0.6}]})
    late = Extraction.model_validate({"team": "L", "source_reliability": "official", "player_updates": [
        {"player_name": "Jamie Vardy", "status": "out", "evidence": "y" * 20, "confidence": 0.95}],
        "team_events": [{"type": "rotation_expected", "direction": "negative", "magnitude": "medium",
                         "evidence": "z" * 20, "confidence": 1.0}]})
    items = [SourcedExtraction(early, pd.Timestamp("2026-12-09T08:00:00Z")),
             SourcedExtraction(late, pd.Timestamp("2026-12-11T09:00:00Z"))]
    tn = aggregate_team_news("L", items, NEWS_CFG, pd.Timestamp("2026-12-12T15:00:00Z"),
                             snapshot_utc=pd.Timestamp("2026-12-10T00:00:00Z"))
    pv = tn.players["Jamie Vardy"]
    assert pv.prob < 0.2 and pv.importance == "key" and pv.n_sources == 2
    assert tn.att_log < 0 and tn.fresh_att_log == tn.att_log  # 事件晚于快照 → 全部算新消息


# ---------------------------------------------------------------- backtest
def test_walk_forward_evaluate_calibrate():
    teams = [f"T{i:02d}" for i in range(16)]
    df, _ = simulate_league(teams, seasons=3, seed=4, start="2022-08-06")
    df["season"] = df["date"].map(lambda d: f"{(d.year if d.month >= 7 else d.year - 1) % 100:02d}"
                                            f"{((d.year if d.month >= 7 else d.year - 1) + 1) % 100:02d}")
    # 造一组“收盘赔率”：真实结果附近带抽水
    rng = np.random.default_rng(1)
    df["psc_h"], df["psc_d"], df["psc_a"] = 2.3 + rng.normal(0, .1, len(df)), 3.4, 3.1
    df["pc_o25"], df["pc_u25"] = 1.95, 1.95
    preds = walk_forward(df, "SIM", "2024-01-01", "2025-06-30", {"half_life_days": 240}, {}, refit_days=14)
    assert len(preds) > 200
    res = evaluate(preds)
    assert {"胜平负", "大小 2.5", "双进"} <= set(res.table["盘口"])
    cal = fit_calibration(preds, min_samples=200)
    assert "totals" in cal.maps
    sim = betting_simulation(preds, 0.03)
    assert "注数" in sim.columns


def test_api_football_cache_saves_quota(tmp_path, monkeypatch):
    from engpoly.data import api_football as af
    from engpoly.storage import DB
    calls = []

    def fake_get_json(url, params=None, headers=None, **kw):
        calls.append(url)
        return {"errors": [], "response": [{"player": {"name": "A", "type": "Missing Fixture", "reason": "Knee"},
                                            "team": {"name": "Stoke City"}, "fixture": {"id": 1, "date": "2026-12-12T15:00:00+00:00"}}]}

    monkeypatch.setattr(af, "get_json", fake_get_json)
    db = DB(tmp_path / "q.db")
    api = af.ApiFootball("k", db, cache_dir=tmp_path / "cache")
    for _ in range(3):
        df = api.injuries(40, 2026)
    assert len(calls) == 1 and db.quota_used("api_football") == 1
    assert df.loc[0, "team"] == "Stoke" and df.loc[0, "type"] == "Missing Fixture"


def test_llm_client_coding_endpoint_and_max_thinking(monkeypatch, caplog):
    from engpoly.ai import llm as llm_mod
    from engpoly.config import LLM_PRESETS

    sent = []

    class Resp:
        def __init__(self, code, payload):
            self.status_code, self._p, self.text = code, payload, str(payload)

        def json(self):
            return self._p

    class Sess:
        def post(self, url, json=None, headers=None, timeout=None):
            sent.append((url, dict(json)))
            if "response_format" in json:  # 假装套餐地址不接受 JSON 模式
                return Resp(400, {"error": "response_format not supported"})
            return Resp(200, {"choices": [{"message": {"content": '{"ok": true}', "reasoning_content": "..."}}]})

    monkeypatch.setattr(llm_mod, "session", lambda: Sess())
    monkeypatch.setattr(llm_mod, "_warned_coding", False)
    p = LLM_PRESETS["zhipu_coding"]
    with caplog.at_level("WARNING"):
        cli = llm_mod.LLMClient(p["base_url"], p["model"], "k", extra_body=p["extra_body"], temperature=p["temperature"],
                                top_p=p["top_p"], max_retries=0)
    assert any("编程套餐" in r.message for r in caplog.records)
    assert cli.chat_json("sys", "user") == {"ok": True}
    url, first = sent[0]
    assert url == "https://open.bigmodel.cn/api/coding/paas/v4/chat/completions"
    assert first["model"] == "glm-5.3-flash" and first["reasoning_effort"] == "max"
    assert first["thinking"] == {"type": "enabled"} and first["temperature"] == 1.0 and first["top_p"] == 0.95
    # 400 时先去掉 JSON 模式，思考设置保留
    second = sent[1][1]
    assert "response_format" not in second and second["reasoning_effort"] == "max"


def test_check_keys_without_keys(tmp_path, monkeypatch):
    import copy

    import yaml

    from engpoly import runner
    from engpoly.config import PROJECT_ROOT, Settings
    from engpoly.storage import DB
    for k in ("ODDS_API_KEY", "FOOTBALL_DATA_ORG_TOKEN", "API_FOOTBALL_KEY", "GUARDIAN_API_KEY", "LLM_API_KEY",
              "LLM_PROVIDER", "LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    raw = copy.deepcopy(yaml.safe_load((PROJECT_ROOT / "config" / "config.yaml").read_text(encoding="utf-8")))
    ctx = runner.Context(cfg=Settings(raw=raw, root=tmp_path), db=DB(tmp_path / "k.db"))
    monkeypatch.setattr(runner.pm_api, "geoblock", lambda: {"blocked": False, "country": "CN", "region": ""})
    rows = runner.check_keys(ctx)
    status = {r["服务"]: r["状态"] for r in rows}
    assert status["The Odds API"] == "未填写" and status["API-Football"] == "未填写"
    assert status["Polymarket 地区"] == "可用"


def test_failed_extraction_not_cached_and_429_retried(tmp_path, monkeypatch):
    from engpoly.ai import llm as llm_mod
    from engpoly.ai.extractor import ArticleIn, NewsExtractor
    from engpoly.storage import DB

    calls = {"n": 0}

    class Resp:
        def __init__(self, code, payload):
            self.status_code, self._p, self.text = code, payload, str(payload)

        def json(self):
            return self._p

    class Sess:
        def post(self, url, json=None, headers=None, timeout=None):
            calls["n"] += 1
            return Resp(429, {"error": {"code": "1302", "message": "rate limit"}})

    monkeypatch.setattr(llm_mod, "session", lambda: Sess())
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    db = DB(tmp_path / "t.db")
    cli = llm_mod.LLMClient("https://example.com/v4", "m", "k", max_retries=1)
    ext = NewsExtractor(cli, db)
    art = ArticleIn("n1", "Arsenal", "Chelsea", "2026-12-12T15:00:00Z", "bbc", "2026-12-10T10:00:00Z",
                    "Saka doubt", "Saka is a doubt for the weekend.")
    out = ext.extract(art, [])
    assert out.relevant is False and calls["n"] == 2  # 429 重试了一次
    assert db.query("SELECT * FROM extractions").empty  # 失败没有写缓存


def test_news_lock(tmp_path, monkeypatch):
    """新闻任务同一时间只跑一个：第二个进程跳过，前一个结束后可以再跑。"""
    from engpoly import runner
    from engpoly.utils.locks import FileLock

    held = FileLock(tmp_path / "data" / "news.lock")
    assert held.acquire()

    class Cfg:
        data_dir = tmp_path / "data"

    ctx = type("Ctx", (), {"cfg": Cfg()})()
    monkeypatch.setattr(runner, "_run_news", lambda c, h, lg: {"articles": 1, "players": 0, "events": 0})
    assert runner.run_news(ctx, 72)["skipped"] == 1
    held.release()
    assert runner.run_news(ctx, 72) == {"articles": 1, "players": 0, "events": 0}


def test_price_history_falls_back_to_clob_when_data_api_empty(monkeypatch):
    from engpoly.data import polymarket as pm

    def fake(url, params=None, **kw):
        if "data-api" in url:
            return {"history": []}
        return {"history": [{"t": 1764000000, "p": 0.41}, {"t": 1764003600, "p": 0.43}]}

    monkeypatch.setattr(pm, "get_json", fake)
    h = pm.price_history("tok", start_ts=1763990000, end_ts=1764010000, bucket_seconds=3600)
    assert len(h) == 2 and list(h["price"]) == [0.41, 0.43]


def test_token_payout_finds_token_in_either_id_list(monkeypatch):
    from engpoly.data import polymarket as pm

    raw = {"closed": True, "outcomePrices": '["0", "1"]', "clobTokenIds": '["c1", "c2"]', "positionIds": '["p1", "p2"]'}
    monkeypatch.setattr(pm, "get_json", lambda url, **k: raw)
    assert pm.token_payout("m", "c2") == 1.0 and pm.token_payout("m", "p1") == 0.0
    assert pm.token_payout("m", "zz") is None


def test_ignored_unmatched_names_do_not_warn(caplog):
    """A8：team_ignore_unmatched 里的名字对不上时不告警；解析结果和不忽略时一样。"""
    import logging

    from engpoly.utils.teams import resolver_from_settings

    class Cfg:
        raw = {"team_aliases": {}, "team_ignore_unmatched": ["Villarreal CF", "re:^FC Bayern"]}

        def get(self, key, default=None):
            return self.raw.get(key, default)

    expected = TeamResolver().resolve("Villarreal CF")       # 不忽略时的解析结果
    caplog.clear()
    r = resolver_from_settings(Cfg())
    with caplog.at_level(logging.WARNING, logger="engpoly.utils.teams"):
        assert r.resolve("Villarreal CF") == expected == "Villarreal CF"
        assert r.resolve("FC Bayern München") == "FC Bayern München"
        assert r.resolve("Arsenal FC") == "Arsenal"
    assert "Villarreal" not in caplog.text and "Bayern" not in caplog.text
    assert {"Villarreal CF", "FC Bayern München"} <= r.unmatched          # 仍记在“没对上”的名单里
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="engpoly.utils.teams"):
        r.resolve("Mystery Town FC")
    assert "Mystery Town FC" in caplog.text
