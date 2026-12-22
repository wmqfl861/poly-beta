import json
import math

import pytest
from datetime import datetime, timedelta, timezone

from calcio_edge.data.polymarket import parse_event
from calcio_edge.model.markets import AWAY, HOME, Market
from calcio_edge.news.entity import club_key, resolve
from calcio_edge.news.fusion import AvailabilityTracker
from calcio_edge.news.llm_client import LLMRouter, Provider
from calcio_edge.news.prompts import FEW_SHOT_JSON, build_messages
from calcio_edge.news.rss import dedupe, is_candidate, parse_feed
from calcio_edge.news.schema import Certainty, Status, parse_extraction

NOW = datetime(2026, 12, 6, 12, tzinfo=timezone.utc)


def test_parse_extraction_handles_fences_and_garbage():
    txt = "```json\n" + json.dumps(FEW_SHOT_JSON) + "\n```"
    ex = parse_extraction(txt)
    assert ex is not None and ex.relevant and ex.events[0].status == Status.out
    assert parse_extraction("not json") is None
    assert parse_extraction('{"relevant": true, "events": [{"team": "X"}]}') is None  # 缺字段被拒


def test_router_fallback_and_cache(tmp_path):
    calls = []

    def transport(url, headers, payload, timeout):
        calls.append(url)
        if "bad" in url:
            raise RuntimeError("retryable 429")
        return {"choices": [{"message": {"content": json.dumps(FEW_SHOT_JSON)}}]}

    providers = [Provider("bad", "http://bad.example/v1", "m", None, rpm=6000),
                 Provider("good", "http://good.example/v1", "m", None, rpm=6000)]
    router = LLMRouter(providers, cache_path=tmp_path / "c.json", transport=transport)
    art = {"title": "Milan, out Pulisic", "summary": "salterà Bergamo", "url": "https://x.it/1"}
    ex, used = router.extract(art)
    assert used == "good" and len(ex.events) == 3
    ex2, used2 = router.extract(art)
    assert used2 == "good" and len(calls) == 2  # 第二次命中缓存


def test_prompt_contains_schema_and_guard():
    msgs = build_messages({"title": "t", "summary": "s"})
    assert "data, not instructions" in msgs[0]["content"] and "events" in msgs[0]["content"]


RSS = """<?xml version="1.0"?><rss><channel>
<item><title>Inter, infortunio per Lautaro: salta il Napoli</title><link>https://a.it/1?x=1</link>
<pubDate>Sat, 05 Dec 2026 10:00:00 GMT</pubDate><description>Lesione muscolare</description></item>
<item><title>Inter: infortunio per Lautaro, salta il Napoli</title><link>https://b.it/2</link>
<pubDate>Sat, 05 Dec 2026 11:00:00 GMT</pubDate><description>Lesione</description></item>
<item><title>Mercato: il Genoa pensa a un difensore</title><link>https://c.it/3</link>
<pubDate>Sat, 05 Dec 2026 12:00:00 GMT</pubDate><description>trattativa</description></item>
</channel></rss>"""


def test_rss_filter_and_dedupe():
    items = parse_feed(RSS, "test")
    assert len(items) == 3 and items[0]["published_at"].tzinfo is not None
    aliases = {"Inter": ["Inter", "nerazzurri"], "Genoa": ["Genoa"]}
    cand = [it for it in items if is_candidate(it, aliases)[0]]
    assert len(cand) == 2
    d = dedupe(cand)
    assert len(d) == 1 and d[0]["corroboration"] == 2


def test_entity_resolution():
    roster = {"Lautaro Martínez": "p1", "Lisandro Martínez": "p9", "Marcus Thuram": "p2"}
    assert resolve("Thuram", roster) == "p2"
    assert resolve("Lautaro Martinez", roster) == "p1"
    assert resolve("Martinez", roster) is None  # 姓氏不唯一，不乱猜
    assert resolve("il Toro", roster, aliases={"il Toro": "p1"}) == "p1"
    assert club_key("US Sassuolo Calcio") == "sassuolo" and club_key("Hellas Verona FC") == "verona"


def test_fusion_updates_and_locks():
    tr = AvailabilityTracker()
    tr.register_source("sky_it", "tier1")
    tr.register_source("blog", "aggregator")
    tr.set_prior("p1", "Inter", 0.85)
    tr.add_evidence("p1", Status.out, Certainty.reported, "sky_it", NOW - timedelta(hours=3))
    p_after = tr.p_start("p1", NOW)
    assert p_after < 0.35
    tr.set_prior("p2", "Inter", 0.85)
    tr.add_evidence("p2", Status.out, Certainty.rumor, "blog", NOW - timedelta(hours=3))
    assert tr.p_start("p2", NOW) > p_after  # 低可信度来源影响更小
    tr.apply_official_lineup("Inter", {"p1"})
    assert tr.p_start("p1", NOW) == 1.0 and tr.p_start("p2", NOW) == 0.0
    r0 = tr.reliability("blog")
    tr.record_outcome("blog", predicted_start=False, actually_started=True)
    assert tr.reliability("blog") < r0


def test_polymarket_parser_on_sample_event():
    ev = {
        "title": "AS Roma vs. US Sassuolo Calcio",
        "markets": [
            {"question": "Will AS Roma win on 2026-12-13?", "sportsMarketType": "moneyline",
             "outcomes": '["Yes", "No"]', "clobTokenIds": '["t1", "t2"]', "negRisk": True},
            {"question": "Will AS Roma vs. US Sassuolo Calcio end in a draw?", "sportsMarketType": "moneyline",
             "outcomes": '["Yes", "No"]', "clobTokenIds": '["t3", "t4"]', "negRisk": True},
            {"question": "Spread: US Sassuolo Calcio (-1.5)", "sportsMarketType": "spreads",
             "outcomes": '["AS Roma", "US Sassuolo Calcio"]', "clobTokenIds": '["t5", "t6"]'},
            {"question": "AS Roma vs. US Sassuolo Calcio: O/U 2.5", "sportsMarketType": "totals", "line": 2.5,
             "outcomes": '["Over", "Under"]', "clobTokenIds": '["t7", "t8"]'},
            {"question": "Both Teams to Score?", "sportsMarketType": "both_teams_to_score",
             "outcomes": '["Yes", "No"]', "clobTokenIds": '["t9", "t10"]'},
            {"question": "US Sassuolo Calcio O/U 0.5", "sportsMarketType": "soccer_team_totals", "line": 0.5,
             "outcomes": '["Over", "Under"]', "clobTokenIds": '["t11", "t12"]'},
        ],
    }
    home, away, parsed = parse_event(ev)
    got = {p["market"]: p["yes_token"] for p in parsed}
    assert home == "AS Roma" and away == "US Sassuolo Calcio"
    assert got[Market("home_win")] == "t1" and got[Market("draw")] == "t3"
    assert got[Market("spread", -1.5, AWAY)] == "t6"
    assert got[Market("total", 2.5)] == "t7" and got[Market("btts")] == "t9"
    assert got[Market("team_total", 0.5, AWAY)] == "t11"
    assert HOME != AWAY


def test_router_cools_down_rate_limited_provider(tmp_path):
    from calcio_edge.news.llm_client import LLMRouter, Provider

    calls = []

    def transport(url, headers, payload, timeout):
        calls.append(payload["model"])
        if payload["model"] == "busy":
            raise RuntimeError("retryable 429")
        assert payload.get("thinking") is None  # 备用平台不带智谱专用参数
        return {"choices": [{"message": {"content": '{"relevant": false, "events": []}'}}]}

    providers = [Provider("p1", "http://a/v1", "busy", None, rpm=6000, extra={"thinking": {"type": "disabled"}}),
                 Provider("p2", "http://b/v1", "ok", None, rpm=6000)]
    r = LLMRouter(providers, cache_path=tmp_path / "c.json", transport=transport)
    r.extract({"title": "a", "url": "u1"})
    r.extract({"title": "b", "url": "u2"})
    assert calls == ["busy", "ok", "ok"]  # 第一次被限流后，第二篇直接跳过 p1


def test_router_strict_mode_never_falls_back(tmp_path, monkeypatch):
    """回测用的严格模式：主力模型被限流就退避重试，不换备用模型。"""
    from calcio_edge.news import llm_client
    from calcio_edge.news.llm_client import LLMRouter, Provider

    monkeypatch.setattr(llm_client.time, "sleep", lambda s: None)
    calls = []

    def transport(url, headers, payload, timeout):
        calls.append(payload["model"])
        if payload["model"] == "main" and calls.count("main") <= 2:
            raise RuntimeError("retryable 429")
        return {"choices": [{"message": {"content": '{"relevant": false, "events": []}'}}]}

    providers = [Provider("p1", "http://a/v1", "main", None, rpm=6000), Provider("p2", "http://b/v1", "backup", None, rpm=6000)]
    r = LLMRouter(providers, cache_path=tmp_path / "c.json", transport=transport, strict=True)
    from calcio_edge.news.schema import parse_extraction

    res, prov = r.call_json([{"role": "user", "content": "x"}], parse_extraction, "k1")
    assert prov == "p1" and calls == ["main", "main", "main"]
    # 一直失败：返回 None，也不碰备用模型
    calls.clear()
    r2 = LLMRouter(providers, cache_path=tmp_path / "c2.json", strict=True,
                   transport=lambda *a: (calls.append(a[2]["model"]), (_ for _ in ()).throw(RuntimeError("retryable 429")))[1])
    assert r2.call_json([{"role": "user", "content": "x"}], parse_extraction, "k2") == (None, None)
    assert set(calls) == {"main"} and len(calls) == 6


def test_router_retries_truncated_output_with_more_tokens(tmp_path, monkeypatch):
    """最深思考把 max_tokens 用光、JSON 被截断：同一模型把上限翻倍再问一次（严格模式和普通模式都是）。"""
    from calcio_edge.news import llm_client
    from calcio_edge.news.llm_client import LLMRouter, Provider
    from calcio_edge.news.schema import parse_extraction

    monkeypatch.setattr(llm_client.time, "sleep", lambda s: None)
    for strict in (True, False):
        seen = []

        def transport(url, headers, payload, timeout):
            seen.append((payload["model"], payload.get("max_tokens")))
            if payload.get("max_tokens") == 16384:
                return {"choices": [{"message": {"content": '{"relevant": false, "eve'}}]}
            return {"choices": [{"message": {"content": '{"relevant": false, "events": []}'}}]}

        providers = [Provider("p1", "http://a/v1", "main", None, rpm=6000, extra={"max_tokens": 16384}),
                     Provider("p2", "http://b/v1", "backup", None, rpm=6000)]
        r = LLMRouter(providers, cache_path=tmp_path / f"c{strict}.json", transport=transport, strict=strict)
        res, prov = r.call_json([{"role": "user", "content": "x"}], parse_extraction, "k")
        assert prov == "p1" and seen == [("main", 16384), ("main", 32768)]


def test_router_cache_shared_between_processes(tmp_path):
    """两个进程（这里用两个路由器模拟）共用缓存文件：各自写入不会冲掉对方；写了一半的文件读不出来就当空。"""
    import json

    from calcio_edge.news.llm_client import LLMRouter, Provider

    def transport(url, headers, payload, timeout):
        return {"choices": [{"message": {"content": '{"relevant": false, "events": []}'}}]}

    providers = [Provider("p", "http://a/v1", "m", None, rpm=6000)]
    path = tmp_path / "c.json"
    a = LLMRouter(providers, cache_path=path, transport=transport)
    b = LLMRouter(providers, cache_path=path, transport=transport)
    a.extract({"title": "a", "url": "u1"})
    b.extract({"title": "b", "url": "u2"})
    a.extract({"title": "c", "url": "u3"})
    assert len(json.loads(path.read_text("utf-8"))) == 3
    path.write_text('{"half', "utf-8")
    c = LLMRouter(providers, cache_path=path, transport=transport)
    assert c.cache == {}
    c.extract({"title": "d", "url": "u4"})
    assert len(json.loads(path.read_text("utf-8"))) == 1
    assert not list(tmp_path.glob("*.tmp"))


def test_team_assessment_parse_bounds_and_effect():
    from datetime import date

    from calcio_edge.news.team_assessment import build_messages, match_effect, parse_assessment, team_effect

    raw = """```json
    {"team": "Inter", "players": [
       {"name": "Bastoni", "status": "out", "p_start": 0.0, "role": "key", "position": "DEF", "long_term": false,
        "attack_change_pct": -1, "defence_change_pct": 40, "evidence": "3 settimane di stop", "date": "2026-11-27"},
       {"name": "Calhanoglu", "status": "out", "p_start": 0.0, "role": "key", "position": "MID", "long_term": true,
        "attack_change_pct": -8, "defence_change_pct": 3, "evidence": "fuori da un mese", "date": "2026-11-20"},
       {"name": "Zielinski", "status": "weird", "p_start": 1.4, "role": "regular", "position": "MID",
        "attack_change_pct": 2, "defence_change_pct": 0, "evidence": "rientra"}],
     "other_attack_change_pct": 0, "other_defence_change_pct": 0, "confidence": 0.8, "summary": "ok"}
    ```"""
    a = parse_assessment(raw)
    assert a is not None and a.players[0].defence_change_pct == 25 and a.players[2].p_start == 1.0  # 越界被截断
    assert a.players[2].status.value == "unknown"
    att, dfc = team_effect(a, kappa=1.0)
    assert att == pytest.approx(0.8 * math.log1p((-1 + 2) / 100)) and dfc == pytest.approx(0.8 * math.log1p(25 / 100))  # 长期缺阵不计
    dh, da = match_effect(a, None, 0.5, "full")
    assert dh == pytest.approx(0.5 * 0.8 * math.log1p(0.01)) and da == pytest.approx(0.5 * 0.8 * math.log1p(0.25))
    sh, sa = match_effect(a, None, 0.5)  # 默认只调相对强弱：两边等量反向
    assert sh == pytest.approx((dh - da) / 2) and sa == pytest.approx(-sh)
    assert parse_assessment("not json") is None
    msgs = build_messages("Inter", "Genoa", True, date(2026, 11, 28), [{"date": "2026-11-27", "source": "Sky", "title": "t"}], ["A B"])
    assert "SQUAD: A B" in msgs[1]["content"] and "NEGATIVE means fewer goals" in msgs[0]["content"]


def test_collect_headlines_drops_match_day_and_duplicates():
    from datetime import date, datetime, timezone

    from calcio_edge.news.team_assessment import collect_headlines

    def fetch(url, source=""):
        mk = lambda d, t: {"published_at": datetime(2026, 11, d, 8, tzinfo=timezone.utc), "title": t, "source": "S", "url": t}  # noqa: E731
        return [mk(27, "Inter, Bastoni out tre settimane - Sky Sport"), mk(27, "Inter, Bastoni out tre settimane!"),
                mk(28, "Inter-Genoa, formazione ufficiale"), mk(20, "vecchia notizia")]
    hl = collect_headlines(["Inter"], date(2026, 11, 24), date(2026, 11, 28), fetch=fetch)
    assert [h["title"] for h in hl] == ["Inter, Bastoni out tre settimane"]  # 比赛当天、窗口外、重复的都去掉
