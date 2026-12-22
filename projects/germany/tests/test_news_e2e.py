"""F9 / F18 端到端：读新闻打开时走一遍 main()（假 RSS、假 Google News、假 LLM，不联网、不调智谱）。"""
import re
from urllib.parse import unquote

import pandas as pd

import e2e_helpers as E
import news_helpers as N
from blpoly.news.sources import Article


def _feeds(monkeypatch, calls):
    """RSS / 球队 feed：一篇写 Team00 伤停的稿子；Google News：按查询里的队名各给一篇。"""
    import blpoly.data.ligainsider as li
    import blpoly.news.sources as src

    now = pd.Timestamp.now(tz="UTC")

    def fake_fetch(url, source, *a, **k):
        calls.append(source)
        if source == "google_news":
            team = re.search(r'q=%22(.+?)%22', url)
            t = unquote(team.group(1)) if team else "?"
            return [Article("google_news", f"https://example.test/gn/{t}", f"{t}: Abwehrchef fällt verletzt aus",
                            f"Bei {t} fällt der Abwehrchef verletzt aus.", now - pd.Timedelta(hours=3))]
        return [Article(source, "https://example.test/rss/1", "Team00 muss auf Stürmer Meier verzichten",
                        "Team00 muss auf Stürmer Meier verzichten, er ist verletzt.", now - pd.Timedelta(hours=5))]

    monkeypatch.setattr(src, "fetch_feed", fake_fetch)
    monkeypatch.setattr(li, "fetch_teams", lambda *a, **k: {})


def _reply(ids, user):
    m = re.search(r"\[article_id=(\w+)\][^\n]*\n标题: Team00 muss auf Stürmer Meier verzichten", user)
    if not m or "指定球队: Team00" not in user:
        return {"events": []}
    return {"events": [{"article_id": m.group(1), "player": "Meier", "player_team": "self", "event_type": "injury", "status": "out",
                        "certainty": 0.9, "evidence": "muss auf Stürmer Meier verzichten", "position": "FWD"}]}


def test_news_on_end_to_end(tmp_path, monkeypatch):
    import blpoly.news.llm_client as lc

    calls = []
    _feeds(monkeypatch, calls)
    monkeypatch.setattr(lc, "from_config", lambda _cfg: N.FakeLLM(_reply))
    N.FakeLLM.calls = []
    r = E.run(tmp_path, monkeypatch, news=True, ask=0.20, extra_cfg="llm: {provider: zhipu, model: fake-model, workers: 1}\n")
    assert "google_news" in calls and N.FakeLLM.calls                         # 查了 Google News，也调用了（假）大模型
    rep = E.latest(r.dir, "*_report.md").read_text(encoding="utf-8")
    assert "新闻（AI）Team00：Meier · 伤病/缺阵" in rep and "Team00 缺阵：Meier" in rep
    assert "新闻读取：Team00 相关 2 篇（缓存 0、新读 2、没读成 0）；Team01 相关" in rep          # F6：每队的计数进报告
    assert "篇没读成" not in rep
    assert "【警告】LigaInsider：4 / 4 支球队没取到" in rep.split("## 下注建议")[0]       # 一个都没对上也要看得见
    d = pd.read_csv(r.dir / "data/paper/experimental.csv")
    assert set(d["inputs"].str.extract(r"news=(\w+)")[0]) == {"ok"} and set(d["inputs"].str.extract(r"li=(\w+)")[0]) == {"fail"}
    assert list((tmp_path / "data/cache/news_v3").glob("*.json"))                # 读成功的写了缓存


def test_news_llm_failure_end_to_end(tmp_path, monkeypatch):
    import blpoly.news.llm_client as lc

    _feeds(monkeypatch, [])
    monkeypatch.setattr(lc, "from_config", lambda _cfg: N.FakeLLM(fail=True))
    r = E.run(tmp_path, monkeypatch, news=True, ask=0.20, extra_cfg="llm: {provider: zhipu, model: fake-model, workers: 1}\n")
    rep = E.latest(r.dir, "*_report.md").read_text(encoding="utf-8")
    head = rep.split("## 下注建议")[0]
    assert "【警告】新闻" in head and "读取失败" in head
    assert "Team00 的新闻有" in rep and "篇没读成" in rep
    d = pd.read_csv(r.dir / "data/paper/experimental.csv")
    assert d["inputs"].str.contains("news=partial").all()
    assert not list((tmp_path / "data/cache/news_v3").glob("*.json"))            # 失败的不缓存


def test_google_news_cut_when_budget_is_spent(tmp_path, monkeypatch):
    calls = []
    _feeds(monkeypatch, calls)
    mod = E.load_script()
    cfg = N.make_cfg(tmp_path, budget=0)
    cfg.adjustments.news.google_news = True
    cfg.adjustments.news.team_feeds = True
    now = pd.Timestamp("2026-12-18T12:00:00Z")
    jobs = [N.make_job(mod, now + pd.Timedelta(hours=20))]
    st, llm_calls = N.run(mod, monkeypatch, jobs, [], cfg, now, lambda: N.FakeLLM(_reply))
    assert st["google_news_cut"] == 2 and "google_news" not in calls and llm_calls == []
    calls.clear()
    cfg2 = N.make_cfg(tmp_path, budget=1000)
    cfg2.adjustments.news.google_news = True
    st2, _ = N.run(mod, monkeypatch, [N.make_job(mod, now + pd.Timedelta(hours=20))], [], cfg2, now, lambda: N.FakeLLM(_reply))
    assert st2["google_news_cut"] == 0 and calls.count("google_news") == 2
