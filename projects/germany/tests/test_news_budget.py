"""F9：读新闻的失败方式——坏缓存不再让整次扫描崩溃、读失败看得见（不进 flags）、总时限、先读离开球最近的比赛、
读新闻前先把收盘报价落盘。全部用假 LLM，不联网、不调智谱。"""
import json

import pandas as pd
import pytest
import requests

import e2e_helpers as E
import news_helpers as N
from blpoly import paper
from blpoly.news.llm_client import LLMClient, LLMError

NOW = pd.Timestamp("2026-12-18T12:00:00Z")
KO = NOW + pd.Timedelta(hours=26)


@pytest.fixture(scope="module")
def mod():
    return E.load_script()


def _cache_file_of(tmp_path, article_id):
    """news_v3 下某篇文章的缓存文件（按文件里存的 article.id 找）。"""
    for f in (tmp_path / "data/cache/news_v3").glob("*.json"):
        if json.loads(f.read_text(encoding="utf-8"))["article"]["id"] == article_id:
            return f
    raise AssertionError(f"没有 {article_id} 的缓存文件")


def test_bad_cache_is_ignored_and_reread(tmp_path, mod, monkeypatch):
    """审核复现 F9-①：缓存文件为空 / 旧结构（缺字段）以前会让 read_news 抛异常、整次扫描没有报告。
    F6 之后按文章缓存：坏掉的那一篇当作没缓存、单独重读，其余 5 篇照用缓存。"""
    cfg = N.make_cfg(tmp_path)
    arts = N.bayern_articles(6, NOW)
    j0 = N.make_job(mod, KO)
    st, calls = N.run(mod, monkeypatch, [j0], arts, cfg, NOW, lambda: N.FakeLLM(N.injury_reply))
    assert len(calls) == 1 and st["read"] == 6 and len(list((tmp_path / "data/cache/news_v3").glob("*.json"))) == 6
    first = sorted(a.player for a in j0.inp.news["Bayern Munich"]["absences"])
    assert len(first) == 2
    victim = calls[0][0]                                  # 第一批里读出了事件的那一篇
    for bad in ("", '{"ok": [{"article_id": "a1", "event_type": "injury"}], "rejected": 0}', "[1, 2", '{"raw_events": "x"}'):
        _cache_file_of(tmp_path, victim).write_text(bad, encoding="utf-8")
        j = N.make_job(mod, KO)
        st, calls = N.run(mod, monkeypatch, [j], arts, cfg, NOW, lambda: N.FakeLLM(N.injury_reply))
        assert calls == [[victim]] and st["read"] == 1 and st["cached"] == 5          # 只重读坏掉的那一篇
        assert sorted(a.player for a in j.inp.news["Bayern Munich"]["absences"]) == first
    st, calls = N.run(mod, monkeypatch, [N.make_job(mod, KO)], arts, cfg, NOW, lambda: N.FakeLLM(N.injury_reply))
    assert calls == [] and st["cached"] == 6                                  # 重读后写回了好的缓存


def test_budget_zero_calls_no_llm(tmp_path, mod, monkeypatch):
    cfg = N.make_cfg(tmp_path, budget=0)
    j = N.make_job(mod, KO)
    st, calls = N.run(mod, monkeypatch, [j], N.bayern_articles(12, NOW), cfg, NOW, lambda: N.FakeLLM(N.injury_reply))
    assert calls == [] and j.inp.news["Bayern Munich"]["unread"] == 12 and st["skipped"] == 12
    assert j.inp.news["Bayern Munich"]["absences"] == [] and j.inp.flags == []


def test_budget_runs_out_after_first_batch(tmp_path, mod, monkeypatch):
    """第一批睡 0.2 秒、总预算 0.1 秒：第二批被跳过，记为没读成；这一批的超时不超过剩余时间。"""
    cfg = N.make_cfg(tmp_path, per_call=6, workers=1, budget=0.1, batch_min=0)
    j = N.make_job(mod, KO)
    st, calls = N.run(mod, monkeypatch, [j], N.bayern_articles(12, NOW), cfg, NOW, lambda: N.FakeLLM(N.injury_reply, sleep=0.2))
    assert len(calls) == 1 and st["read"] == 6 and st["skipped"] == 6
    assert j.inp.news["Bayern Munich"]["unread"] == 6 and N.FakeLLM.timeouts[0] <= 0.1
    assert len(j.inp.news["Bayern Munich"]["absences"]) == 2


def test_cli_budget_overrides_config(tmp_path, mod, monkeypatch):
    cfg = N.make_cfg(tmp_path, budget=1000)
    j = N.make_job(mod, KO)
    st, calls = N.run(mod, monkeypatch, [j], N.bayern_articles(6, NOW), cfg, NOW, lambda: N.FakeLLM(N.injury_reply), budget_sec=0)
    assert calls == [] and st["budget"] == 0


def test_llm_failure_is_visible_but_not_a_flag(tmp_path, mod, monkeypatch):
    """审核复现 F9-②：读失败以前没有任何标记。现在记 unread，明细里提示；但不进 flags（flags 会拦正式建议）。"""
    cfg = N.make_cfg(tmp_path)
    j = N.make_job(mod, KO)
    st, _ = N.run(mod, monkeypatch, [j], N.bayern_articles(6, NOW), cfg, NOW, lambda: N.FakeLLM(fail=True))
    assert st["failed"] == 6 and j.inp.news["Bayern Munich"]["unread"] == 6 and j.inp.flags == []
    assert not list((tmp_path / "data/cache/news_v3").glob("*.json"))       # 失败的不缓存，下次重试


def test_unread_line_in_match_details():
    from blpoly.config import load_config
    from blpoly.model.dixon_coles import fit_dixon_coles
    from blpoly.model.simulate import simulate_league
    from blpoly.pipeline import MatchInput, price_match, pricing_summary

    hist, _ = simulate_league(seasons=2, seed=3, league="BL1")
    model = fit_dixon_coles(hist, half_life_days=180, kappa=3.0, league="BL1")
    ko = pd.Timestamp(hist["date"].max() + pd.Timedelta(days=7), tz="UTC")
    news = {"Team00": {"absences": [], "cleared": [], "flags": [], "adjustments": [], "events": [], "unread": 6}}
    p = price_match(MatchInput("BL1", "Team00", "Team01", ko, news=news), model, load_config(None), hist)
    assert "Team00 的新闻有 6 篇没读成" in pricing_summary(p) and not any("没读成" in f for f in p.flags)


def test_closest_kickoff_is_read_first(tmp_path, mod, monkeypatch):
    cfg = N.make_cfg(tmp_path, workers=1)
    far = N.make_job(mod, NOW + pd.Timedelta(hours=40), away="Hoffenheim", raw=("FC Bayern München", "TSG Hoffenheim"))
    near = N.make_job(mod, NOW + pd.Timedelta(hours=10), away="Augsburg", raw=("FC Bayern München", "FC Augsburg"))
    N.run(mod, monkeypatch, [far, near], N.bayern_articles(6, NOW), cfg, NOW, lambda: N.FakeLLM(N.injury_reply))
    assert N.FakeLLM.opponents == ["Augsburg", "Hoffenheim"]


def test_llm_unavailable_marks_everything_unread(tmp_path, mod, monkeypatch):
    import blpoly.news.llm_client as lc

    def boom(_cfg):
        raise ValueError("缺少 API key")

    monkeypatch.setattr(lc, "from_config", boom)
    cfg = N.make_cfg(tmp_path)
    j = N.make_job(mod, KO)
    st = mod.read_news([j], N.bayern_articles(6, NOW), cfg, NOW)
    assert st["llm_unavailable"] and j.inp.news["Bayern Munich"]["unread"] == 6


class _TimeoutSession:
    def __init__(self):
        self.timeouts = []

    def post(self, *a, timeout=None, **k):
        self.timeouts.append(timeout)
        raise requests.Timeout("模拟：读超时")


def test_llm_client_respects_call_timeout(monkeypatch):
    import blpoly.news.llm_client as lc

    monkeypatch.setattr(lc.time, "sleep", lambda s: None)
    s = _TimeoutSession()
    cli = LLMClient(provider="zhipu", model="x", api_key="FAKE_KEY_123456", timeout=600, min_interval=0, session=s)
    with pytest.raises(LLMError):
        cli.chat("s", "u", timeout=5)
    assert len(s.timeouts) == 1 and s.timeouts[0] == pytest.approx(5.0, abs=0.05)   # 只试一次：剩余时间不够重试
    s2 = _TimeoutSession()
    cli2 = LLMClient(provider="zhipu", model="x", api_key="FAKE_KEY_123456", timeout=600, min_interval=0, session=s2)
    with pytest.raises(LLMError):
        cli2.chat("s", "u")
    assert s2.timeouts == [600, 600]                                          # 不带 timeout：和以前一样重试一次


def test_llm_client_429_without_time_left_does_not_wait(monkeypatch):
    import blpoly.news.llm_client as lc

    waits = []
    monkeypatch.setattr(lc.time, "sleep", lambda x: waits.append(x))

    class S429:
        def post(self, *a, timeout=None, **k):
            r = requests.Response()
            r.status_code = 429
            r._content = b"{}"
            r.headers["retry-after"] = "20"
            return r

    cli = LLMClient(provider="zhipu", model="x", api_key="FAKE_KEY_123456", timeout=600, min_interval=0, session=S429())
    with pytest.raises(LLMError, match="剩余时间不够"):
        cli.chat("s", "u", timeout=10)
    assert waits == []


def _open_row(token, kickoff, last_hrs, status="open", **kw):
    r = {c: None for c in paper.COLS}
    r.update({"recorded_at": "2026-12-17T12:00:00+00:00", "hrs": 30.0, "league": "BL1", "home": "Team00", "away": "Team01",
              "home_label": "Team00", "away_label": "Team01", "kickoff_utc": str(kickoff), "market": "双方都进球",
              "pm_type": "both_teams_to_score", "outcome": "Yes", "token_id": token, "kind": "btts_yes", "negate": False,
              "q_model": 0.5, "q_ref": 0.45, "gap_big": False, "in_band": True, "best_ask": 0.40, "cost": 0.412, "ev": 0.21,
              "last_bid": 0.38, "last_ask": 0.40, "last_hrs": last_hrs, "status": status})
    r.update(kw)
    return r


def test_refresh_quotes_only_touches_open_rows(tmp_path):
    path = tmp_path / "experimental.csv"
    ko = NOW + pd.Timedelta(hours=5)
    rows = [_open_row("a", ko, 30.0), _open_row("b", ko, 30.0), _open_row("c", ko, 30.0, status="settled", hg=1, ag=1, win=1.0),
            _open_row("d", NOW - pd.Timedelta(hours=1), 30.0)]
    pd.DataFrame(rows, columns=paper.COLS).to_csv(path, index=False)
    quotes = {"a": (0.41, 0.43), "c": (0.99, 0.995), "d": (0.5, 0.6), "zzz": (0.1, 0.2)}
    assert paper.refresh_quotes(quotes, NOW, path) == 1
    d = paper.load(path).set_index("token_id")
    assert len(d) == 4
    assert (d.loc["a", "last_bid"], d.loc["a", "last_ask"]) == (0.41, 0.43) and abs(d.loc["a", "last_hrs"] - 5) < 1e-6
    assert (d.loc["b", "last_bid"], d.loc["c", "last_bid"], d.loc["d", "last_bid"]) == (0.38, 0.38, 0.38)
    assert paper.refresh_quotes({}, NOW, path) == 0 and paper.refresh_quotes(quotes, NOW, tmp_path / "missing.csv") == 0


class Killed(BaseException):
    """模拟 timeout 在读新闻阶段把进程杀掉（不是普通异常，外层接不住）。"""


def _news_on(monkeypatch):
    import blpoly.data.ligainsider as li
    import blpoly.news.sources as src

    monkeypatch.setattr(src, "fetch_feed", lambda *a, **k: [])
    monkeypatch.setattr(li, "fetch_teams", lambda *a, **k: {})


def test_quotes_are_saved_before_news(tmp_path, monkeypatch):
    path = tmp_path / "data/paper/experimental.csv"
    path.parent.mkdir(parents=True)
    ko = pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=24)
    pd.DataFrame([_open_row("Team00bt-0", ko, 40.0)], columns=paper.COLS).to_csv(path, index=False)
    _news_on(monkeypatch)

    def patch(mod):
        def killed(*a, **k):
            raise Killed()

        monkeypatch.setattr(mod, "read_news", killed)

    with pytest.raises(Killed):
        E.run(tmp_path, monkeypatch, news=True, patch=patch, ask=0.32)
    r = paper.load(path).iloc[0]
    assert (r["last_bid"], r["last_ask"]) == (0.30, 0.32) and 23 < r["last_hrs"] < 24.1


def test_read_news_crash_still_gives_report(tmp_path, monkeypatch):
    _news_on(monkeypatch)

    def patch(mod):
        monkeypatch.setattr(mod, "read_news", lambda *a, **k: (_ for _ in ()).throw(json.JSONDecodeError("坏缓存", "", 0)))

    r = E.run(tmp_path, monkeypatch, news=True, patch=patch, ask=0.20)
    rep = E.latest(r.dir, "*_report.md").read_text(encoding="utf-8")
    assert "新闻整体读取失败" in rep
    d = pd.read_csv(r.dir / "data/paper/experimental.csv")
    assert d["inputs"].str.contains("news=fail").all()
