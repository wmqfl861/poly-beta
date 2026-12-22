"""审计 P1-5（AI 研判回退、新闻预算从入口算、墙钟上限、未读积压）与 P3-5（watch 的 CSV 下载节流）。"""
import json
import threading
import time
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from ligue_poly import runner
from ligue_poly.config import load_config
from ligue_poly.data import football_data, news
from ligue_poly.data.news import Article, FeedResult
from ligue_poly.deadline import run_bounded
from ligue_poly.pipeline import Engine, MatchInfo, freshness
from ligue_poly.synthetic import synthetic_league


def _cfg(tmp_path):
    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path)
    cfg["leagues"] = ["F2"]
    return cfg


def test_run_bounded_returns_at_deadline_and_reports_unfinished():
    gate = threading.Event()

    def fn(x):
        if x == "hang":
            gate.wait(30)  # 模拟卡住的网络请求
        return x.upper()

    t0 = time.monotonic()
    got = []
    res = run_bounded(fn, ["a", "hang", "b", "c"], workers=2, deadline=time.monotonic() + 0.5,
                      on_result=lambda it, v, e: got.append(v))
    assert time.monotonic() - t0 < 2.0
    assert sorted(got) == ["A", "B", "C"] and res.abandoned == ["hang"] and not res.pending
    gate.set()
    assert all(t.daemon for t in threading.enumerate() if t.name.startswith("ligue-poly"))


# ---------------------------------------------------------------- AI 研判：失败/超时回退
class _Store:
    def __init__(self, prev):
        self.prev, self.saved = prev, []

    def get_assessment(self, *a, **k):
        return None

    def latest_assessment(self, match_key, max_age_hours=12.0):
        return dict(self.prev) if self.prev else None

    def save_assessment(self, *a, **k):
        self.saved.append(a)


class _Match:
    def __init__(self, kick):
        self.match_key, self.title, self.kickoff = "F2:x:A-B", "A vs B", kick


class _Eng:
    def __init__(self, prev):
        self.store, self.history = _Store(prev), None

    def predict(self, info, use_info=True):
        class P:
            lam_base, mu_base = 1.4, 1.1
        return P()


PREV = {"summary_zh": "旧研判", "home": {"goals_for_pct": 2.0, "goals_against_pct": 0.0, "rotation_risk": 0.0,
                                      "motivation": 0.0, "confidence": 0.5, "key_points_zh": []},
        "away": {"goals_for_pct": 0.0, "goals_against_pct": 0.0, "rotation_risk": 0.0, "motivation": 0.0,
                 "confidence": 0.5, "key_points_zh": []}, "assessed_at": "2026-12-14T06:00:00+00:00"}


class _HungLLM:
    """chat_json 卡住不返回（模拟服务端不断开、慢慢吐数据）。"""

    def __init__(self, gate):
        self.gate, self.calls, self.tokens_out, self.deadline = gate, 0, 0, None

    def chat_json(self, system, user):
        self.calls += 1
        self.gate.wait(60)
        raise AssertionError("不该等到它返回")


def _assess_cfg(tmp_path):
    cfg = _cfg(tmp_path)
    cfg["llm"]["api_key"] = "fake"
    cfg["model"]["ai_assess"]["max_minutes"] = 0.01  # 0.6 秒预算
    return cfg


def test_assessment_falls_back_to_latest(tmp_path, monkeypatch):
    cfg = _assess_cfg(tmp_path)
    kick = datetime.now(timezone.utc) + timedelta(hours=20)
    m = _Match(kick)
    infos = {m.match_key: MatchInfo("F2", "A", "B", kick)}

    class FailLLM(_HungLLM):
        def chat_json(self, system, user):
            from ligue_poly.news_ai.llm import LLMError
            self.calls += 1
            raise LLMError("Read timed out")

    eng = _Eng(PREV)
    st = runner.run_assessments(cfg, eng, [m], infos, client=FailLLM(None))
    assert st["fallback"] == 1 and st["assessed"] == 0 and st["failed"] == 1
    a = infos[m.match_key].assessment
    assert a["stale"] is True and a["summary_zh"] == "旧研判"
    # 关掉回退：照旧本轮不用 AI
    cfg["model"]["ai_assess"]["fallback_latest"] = False
    infos2 = {m.match_key: MatchInfo("F2", "A", "B", kick)}
    assert runner.run_assessments(cfg, _Eng(PREV), [m], infos2, client=FailLLM(None))["fallback"] == 0
    assert infos2[m.match_key].assessment is None


def test_stale_assessment_is_marked_in_details(tmp_path):
    cfg = _cfg(tmp_path)
    hist, truth = synthetic_league("F2", seed=5)
    e = Engine(cfg)
    e.load_history(history=hist)
    e.fit(ref_date=hist.date.max() + pd.Timedelta(days=3))
    h, a = truth["teams"][0], truth["teams"][1]
    info = MatchInfo("F2", h, a, datetime.now(timezone.utc) + timedelta(hours=20))
    info.assessment = {**PREV, "stale": True}
    ai = e.predict(info).details["ai"]
    assert ai["stale"] is True and ai["assessed_at"] == PREV["assessed_at"]


def test_hung_llm_call_does_not_block_scan(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "LLM_GRACE_SECONDS", 0.3)
    cfg = _assess_cfg(tmp_path)
    kick = datetime.now(timezone.utc) + timedelta(hours=20)
    m = _Match(kick)
    infos = {m.match_key: MatchInfo("F2", "A", "B", kick)}
    gate = threading.Event()
    t0 = time.monotonic()
    st = runner.run_assessments(cfg, _Eng(PREV), [m], infos, client=_HungLLM(gate))
    took = time.monotonic() - t0
    gate.set()
    assert took < 0.6 + 0.3 + 1.0  # 预算 + 宽限，不等卡住的调用
    assert st["timed_out"] == 1 and st["fallback"] == 1 and infos[m.match_key].assessment["stale"]


# ---------------------------------------------------------------- 新闻：预算从入口算、积压统计
def _news_env(tmp_path, monkeypatch, slow_seconds=5.0):
    cfg = _cfg(tmp_path)
    cfg["news"]["fetch_full_text"] = False
    now = datetime.now(timezone.utc)
    kick = now + timedelta(hours=10)
    (tmp_path / "upcoming.json").write_text(json.dumps(
        [{"league": "F2", "home": "Sochaux", "away": "Montpellier", "kickoff": kick.isoformat()}]))
    calls = []

    def fake_feed(url, session=None):
        calls.append(url)
        if "lequipe" in url:  # 一个源卡住
            time.sleep(slow_seconds)
        if "rmcsport" in url:
            out = FeedResult()
            out.error = "Connection reset by peer"
            return out
        if "footmercato" in url:
            return FeedResult([Article(f"https://x.fr/{k}", f"Sochaux : un joueur forfait {k}", "Il est forfait.",
                                       "x.fr", now - timedelta(hours=k + 1)) for k in range(6)])
        return FeedResult()

    monkeypatch.setattr(news, "fetch_feed", fake_feed)
    monkeypatch.setattr(runner, "load_cached_squads", lambda cfg: {})

    class OkLLM:
        calls = tokens_in = tokens_out = 0
        deadline = None

        def chat_json(self, system, user):
            OkLLM.calls += 1
            time.sleep(0.05)
            return {"facts": []}

    monkeypatch.setattr(runner, "make_llm", lambda cfg: OkLLM())
    return cfg, calls


def test_run_news_budget_includes_collection(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "LLM_GRACE_SECONDS", 0.2)
    cfg, calls = _news_env(tmp_path, monkeypatch, slow_seconds=5.0)
    t0 = time.monotonic()
    out = runner.run_news(cfg, max_articles=4, max_minutes=0.05)  # 3 秒预算：抓源最多 0.9 秒
    took = time.monotonic() - t0
    assert took < 3 + 0.2 + 1.0  # 卡住 5 秒的源没有让本轮超出预算
    assert out["feeds_timeout"] >= 1 and out["feeds_failed"] >= 1
    assert out["articles_considered"] == 6 and out["articles_processed"] == 4
    assert out["unread_backlog"] == 2 and out["unread_next24h"] == 2  # 还没读的 2 篇都与 10 小时后开球的球队有关
    assert set(out["stage_seconds"]) >= {"history", "news_collect", "news_llm", "total"}
    saved = json.loads((tmp_path / "last_news.json").read_text(encoding="utf-8"))
    assert saved["unread_backlog"] == 2 and saved["budget_minutes"] == 0.05
    # 扫描的 freshness.news 读到积压
    e = Engine(cfg)
    f = freshness(e)
    assert f["news"]["unread_backlog"] == 2 and f["news"]["unread_next24h"] == 2


def test_news_priority_prefers_lineup_titles_near_kickoff():
    now = datetime.now(timezone.utc)
    up = [{"home": "Lyon", "away": "Nice", "kickoff": (now + timedelta(hours=2)).isoformat()},
          {"home": "Lens", "away": "Brest", "kickoff": (now + timedelta(hours=1)).isoformat()},
          {"home": "Metz", "away": "Laval", "kickoff": (now + timedelta(days=2)).isoformat()}]

    def art(title, team, h):
        return Article("u" + title, title, "", "s", now - timedelta(hours=h), {team})

    a1 = art("Lyon : la compo officielle", "Lyon", 1)      # 2 小时后开球 + 首发类标题
    a2 = art("Lens : l'entraîneur s'exprime", "Lens", 0.5)  # 1 小时后开球，普通标题
    a3 = art("Metz : le groupe convoqué", "Metz", 0.2)     # 2 天后开球：不在"临近开球"组
    key, nearest = runner.news_priority([a1, a2, a3], up, now)
    assert [a.title for a in sorted([a3, a2, a1], key=key)] == [a1.title, a2.title, a3.title]


# ---------------------------------------------------------------- CSV 下载节流
def test_csv_refresh_throttled_and_failure_reported(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    cfg["player_data"]["source"] = "none"  # 不碰 ESPN
    cfg["model"]["xg_history"]["enabled"] = False
    cfg["model"]["squad_value"]["enabled"] = False
    raw = tmp_path / "raw"
    raw.mkdir()
    cur = football_data.current_season()
    hist, _ = synthetic_league("F2", seed=3)
    for s in range(cur - cfg["history_seasons"] + 1, cur + 1):  # 本地已有 CSV
        (raw / f"F2_{football_data.season_code(s)}.csv").write_text(
            "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG\nF2,01/09/2025,Metz,Laval,1,0\n", encoding="utf-8")
    gets = []

    def reset(url, timeout=None, **k):
        gets.append(url)
        raise requests.ConnectionError("Connection reset by peer")

    monkeypatch.setattr(football_data.requests, "get", reset)
    e = Engine(cfg)
    h = e.load_history(download=True)
    assert len(gets) == 1  # 第一个请求连接失败后，本轮不再逐个等超时
    assert e.csv_refresh["attempted"] and e.csv_refresh["failed"] == 1 and len(h) > 0  # 照用本地 CSV
    assert "ConnectionError" in e.csv_state()["last_error"]
    f = freshness(e)
    assert any("football-data.co.uk" in a for a in f["alerts"]) and f["csv"]["failed"] == 1
    # 3 小时内不重试：一个请求都不发
    e2 = Engine(cfg)
    e2.load_history(download=True)
    assert len(gets) == 1 and not e2.csv_refresh["attempted"] and "失败" in e2.csv_refresh["reason"]
    # 强制刷新（update）照样试
    Engine(cfg).load_history(download=True, refresh_csv=True)
    assert len(gets) == 2
    # 成功之后 12 小时内不再下载；2 小时内有开球也不下载
    monkeypatch.setattr(football_data.requests, "get", lambda url, timeout=None, **k: gets.append(url) or type(
        "R", (), {"content": b"Div,Date,HomeTeam,AwayTeam,FTHG,FTAG\n" + b"F2,01/09/2025,Metz,Laval,1,0\n" * 20,
                  "raise_for_status": lambda self: None})())
    Engine(cfg).load_history(download=True, refresh_csv=True)
    n = len(gets)
    assert Engine(cfg).csv_state()["last_error"] is None
    e3 = Engine(cfg)
    e3.load_history(download=True)
    assert len(gets) == n and "上次刷新" in e3.csv_refresh["reason"]
    st = e3.csv_state()
    st["last_ok"] = (datetime.now(timezone.utc) - timedelta(hours=20)).isoformat()
    (tmp_path / Engine.CSV_STATE).write_text(json.dumps(st))
    (tmp_path / "upcoming.json").write_text(json.dumps(
        [{"league": "F2", "home": "Metz", "away": "Laval",
          "kickoff": (datetime.now(timezone.utc) + timedelta(minutes=50)).isoformat()}]))
    e4 = Engine(cfg)
    e4.load_history(download=True)
    assert len(gets) == n and "开球" in e4.csv_refresh["reason"]
