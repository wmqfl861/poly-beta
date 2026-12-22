"""首发快速通道（P1-1）：ESPN 赛前数据只在两队首发都在时缓存、lineups 轮询一出首发就快速重扫（不调大模型）、
每场的首发状态写进 details / last_scan.json / 报告。"""
import json
from datetime import datetime, timedelta, timezone

import pytest

from ligue_poly import runner
from ligue_poly.config import load_config
from ligue_poly.data.espn import Espn
from ligue_poly.store import Store
from test_scan_flow import FakeClob, FakeEspn, FakeGamma, FakeLLM, _history, _roster

NOW = datetime.now(timezone.utc).replace(microsecond=0)


def _summary(teams=()):
    ro = {"Lyon": _roster("Lyon", "167", 1000), "Monaco": _roster("Monaco", "174", 2000)}
    return {"header": {"id": "9"}, "rosters": [ro[t] if t in teams else {"team": ro[t]["team"], "roster": []}
                                              for t in ("Lyon", "Monaco")]}


def test_summary_without_lineups_is_not_cached(tmp_path):
    replies = [_summary(), _summary(), _summary(("Lyon", "Monaco"))]

    class Resp:
        def __init__(self, data):
            self.data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self.data

    class Sess:
        headers = {}

        def __init__(self):
            self.n = 0

        def get(self, *a, **k):
            self.n += 1
            return Resp(replies[min(self.n - 1, len(replies) - 1)])

    s = Sess()
    es = Espn(cache_dir=tmp_path, session=s, min_interval=0)
    es.summary("fra.1", "9")
    assert not list(tmp_path.glob("*summary*"))  # 空的赛前数据不缓存
    es.summary("fra.1", "9")
    assert s.n == 2  # 下一次照常请求（以前会用 10 分钟内的空缓存）
    es.summary("fra.1", "9")
    assert len(list(tmp_path.glob("*summary*"))) == 1 and s.n == 3  # 两队首发都在：缓存
    es.summary("fra.1", "9")
    assert s.n == 3  # 读缓存
    es.summary("fra.1", "9", refresh=True)
    assert s.n == 4  # refresh：不读缓存（首发轮询）


class SoonGamma(FakeGamma):
    """同一场里昂–摩纳哥，但 60 分钟后开球（首发窗口内）。"""

    def __init__(self, *a, **k):
        super().__init__()
        start = (NOW + timedelta(minutes=60)).strftime("%Y-%m-%d %H:%M:%S+00")
        for ev in (self.main, self.more):
            for m in ev["markets"]:
                m["gameStartTime"] = start


class LineupEspn(FakeEspn):
    """里昂–摩纳哥 60 分钟后开球；首发按 phase 公布：0 = 都没有，1 = 只有里昂，2 = 两队都有。
    只有首发轮询（refresh=True）推进 phase，扫描里的普通请求不推进。"""

    phases = [(), ("Lyon",), ("Lyon", "Monaco")]
    phase = 0
    polls = 0

    def __init__(self, *a, **k):
        super().__init__()
        self.kick = NOW + timedelta(minutes=60)
        e = self.events["9"]
        self.events["9"] = (self.kick, *e[1:])

    def summary(self, slug, event_id, final=False, refresh=False):
        if event_id == "9":
            if refresh:
                LineupEspn.polls += 1
                LineupEspn.phase = min(LineupEspn.polls - 1, 2)
            return _summary(self.phases[LineupEspn.phase])
        return super().summary(slug, event_id, final)


def _cfg(tmp_path, monkeypatch):
    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path)
    cfg["leagues"] = ["F1"]
    cfg["llm"]["api_key"] = "fake"
    hist = _history()
    monkeypatch.setattr(runner.Engine, "load_history", lambda self, download=True, history=None: setattr(
        self, "history", hist) or hist)
    monkeypatch.setattr(runner, "GammaClient", SoonGamma)
    monkeypatch.setattr(runner, "ClobPublic", FakeClob)
    monkeypatch.setattr(runner, "Espn", LineupEspn)
    LineupEspn.phase = LineupEspn.polls = 0
    return cfg


def test_lineups_loop_rescans_on_new_lineup(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, monkeypatch)
    fake = FakeLLM()
    monkeypatch.setattr(runner, "make_llm", lambda cfg: fake)
    mk = f"F1:{(NOW + timedelta(minutes=60)).strftime('%Y-%m-%d')}:Lyon-Monaco"
    st = Store(tmp_path / "ligue_poly.sqlite")
    st.save_assessment(mk, "old-hash", {}, fake.chat_json("", "Ligue 1 Lyon"), "glm")  # 上一轮的 AI 研判
    fake.calls = 0
    (tmp_path / "upcoming.json").write_text(json.dumps([{"league": "F1", "home": "Lyon", "away": "Monaco",
                                                         "kickoff": (NOW + timedelta(minutes=60)).isoformat()}]))
    scans = []
    real = runner.run_scan

    def spy(cfg, **kw):
        res = real(cfg, **kw)
        scans.append((kw, res))
        return res

    monkeypatch.setattr(runner, "run_scan", spy)
    clock = [NOW]
    out = runner.run_lineups(cfg, within=75, until=10, poll=120, max_wait=55, clock=lambda: clock[0],
                             sleep=lambda s: clock.__setitem__(0, clock[0] + timedelta(seconds=s)))
    assert out["polls"] == 3 and len(out["scans"]) == 2  # 第 2 次轮询（里昂）、第 3 次（摩纳哥）各重扫一次
    assert all(kw.get("fast") and kw.get("days") == 1 for kw, _ in scans)
    assert fake.calls == 0  # 快速通道不调大模型
    res = scans[-1][1]
    assert res["fast"] and res["ai_assess"] == {"enabled": True, "assessed": 0, "cached": 1, "fast": True}
    assert res["lineups"][mk]["home"] == "official" and res["lineups"][mk]["away"] == "official"
    assert "两队首发都已扫描" in out["reason"]
    state = json.loads((tmp_path / "lineup_state.json").read_text(encoding="utf-8"))
    assert set(state[mk]) == {"Lyon", "Monaco"} and all(v["scanned"] for v in state[mk].values())
    # 再跑一次：首发没变，不再重扫
    LineupEspn.polls = 2
    again = runner.run_lineups(cfg, within=75, until=10, poll=120, max_wait=3, clock=lambda: clock[0],
                               sleep=lambda s: clock.__setitem__(0, clock[0] + timedelta(seconds=s)))
    assert again["scans"] == [] and len(scans) == 2


def test_lineups_exits_quickly_without_matches(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, monkeypatch)
    monkeypatch.setattr(runner, "Espn", None)  # 窗口里没有比赛：连 ESPN 客户端都不建
    (tmp_path / "upcoming.json").write_text(json.dumps([{"league": "F1", "home": "Lyon", "away": "Monaco",
                                                         "kickoff": (NOW + timedelta(hours=5)).isoformat()}]))
    out = runner.run_lineups(cfg, sleep=lambda s: pytest.fail("不该等待"))
    assert out["matches"] == [] and out["polls"] == 0 and "没有要开球的比赛" in out["reason"]


def test_lineup_status_in_details_last_scan_and_report(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path, monkeypatch)
    LineupEspn.phase = 2  # 两队首发都已公布
    res = runner.run_scan(cfg, days=1, offline_history=True, fast=True)
    mk = next(iter(res["lineups"]))
    ls = res["lineups"][mk]
    assert ls["home"] == ls["away"] == "official" and ls["fetched_at"]
    last = json.loads((tmp_path / "last_scan.json").read_text(encoding="utf-8"))
    assert last["lineups"][mk]["home"] == "official"
    assert {"signal_list", "player_layer", "flagged_matches", "flagged_outcomes", "ai_assess", "next_kickoff"} <= set(last)
    html = open(res["report"], encoding="utf-8").read()
    assert "首发：Lyon 官方首发 / Monaco 官方首发" in html
    pay = Store(tmp_path / "ligue_poly.sqlite").conn.execute(
        "SELECT payload FROM predictions WHERE variant='full'").fetchone()[0]
    assert json.loads(pay)["details"]["lineup_status"]["away"] == "official"
    # 首发公布前：预计首发
    LineupEspn.phase = 0
    res = runner.run_scan(cfg, days=1, offline_history=True, fast=True)
    assert res["lineups"][mk]["home"] == "expected" and res["lineups"][mk]["fetched_at"] is None


def test_prematch_runs_once_per_kickoff_slot(tmp_path, monkeypatch):
    """prematch（给定时任务每 10 分钟跑一次）：只有比赛进入开球前 50 分钟才跑 watch --once + 盯首发；同一开球时段只跑一次；
    离开球不足 10 分钟、或没有 upcoming.json 时什么都不做（不联网）。"""
    import json as _json
    from argparse import Namespace
    from datetime import datetime, timedelta, timezone

    from ligue_poly import cli, pipeline, timeutil
    from ligue_poly.config import load_config

    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path)
    now = datetime(2026, 12, 19, 18, 0, tzinfo=timezone.utc)
    monkeypatch.setattr(timeutil, "utc_now", lambda: now)

    class Clock(datetime):  # pipeline.load_upcoming 直接读系统时钟：测试里两处用同一个时间，否则过了 12-19 必然失败
        @classmethod
        def now(cls, tz=None):
            return timeutil.utc_now()

    monkeypatch.setattr(pipeline, "datetime", Clock)
    calls = []
    monkeypatch.setattr(cli, "cmd_watch", lambda c, a: calls.append(a))
    args = Namespace(lead=50.0, min_lead=10.0, days=3, max=20, lineup_wait=35.0)
    cli.cmd_prematch(cfg, args)  # 没有 upcoming.json
    assert calls == []
    ko1 = (now + timedelta(minutes=45)).isoformat()  # 两场同时开球 → 一个时段
    ko2 = (now + timedelta(minutes=120)).isoformat()
    (tmp_path / "upcoming.json").write_text(_json.dumps([{"match_key": "a", "kickoff": ko1}, {"match_key": "b", "kickoff": ko1},
                                                         {"match_key": "c", "kickoff": ko2}]))
    cli.cmd_prematch(cfg, args)
    assert len(calls) == 1 and calls[0].once is True and calls[0].lineup_wait == 35.0 and calls[0].max == 20
    cli.cmd_prematch(cfg, args)  # 10 分钟后再触发：同一时段不重复
    assert len(calls) == 1
    state = _json.loads((tmp_path / cli.PREMATCH_STATE).read_text())
    assert state["done"] == [datetime.fromisoformat(ko1).astimezone(timezone.utc).isoformat()]
    # 第二个时段进入 50 分钟窗口 → 再跑一次；离开球只剩 5 分钟的不跑
    now2 = now + timedelta(minutes=75)
    monkeypatch.setattr(timeutil, "utc_now", lambda: now2)
    cli.cmd_prematch(cfg, args)
    assert len(calls) == 2
    assert cli.prematch_due([{"kickoff": (now2 + timedelta(minutes=5)).isoformat()}], set(), now2) == []
    assert cli.prematch_due([{"kickoff": "坏的时间"}, {}], set(), now2) == []


def test_final_summary_never_served_from_stale_prematch_cache(tmp_path):
    """赛前 summary（首发）与赛后 summary 共用一个缓存文件：联网时"已完赛"的读取不能返回赛前快照（会丢掉最近一轮的
    进球、黄红牌、出场时间），要重新请求；只有已完赛的 summary 才长期缓存。只读缓存模式照旧返回缓存（不能联网）。"""
    import json as _json

    from ligue_poly.data.espn import Espn, summary_completed

    pre = {"header": {"competitions": [{"status": {"type": {"completed": False}}}]}, "rosters": []}
    post = {"header": {"competitions": [{"status": {"type": {"completed": True}}}]}, "rosters": [], "boxscore": {}}

    class Resp:
        def __init__(self, data):
            self.data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self.data

    class Sess:
        def __init__(self, data):
            self.headers, self.calls, self.data = {}, 0, data

        def get(self, url, params=None, timeout=None):
            self.calls += 1
            return Resp(self.data)

    es = Espn(cache_dir=tmp_path, session=Sess(post), min_interval=0)
    path = es._cache_path("fra.1/summary", {"event": "42"})
    path.write_text(_json.dumps(pre))  # 赛前扫描留下的快照
    got = es.summary("fra.1", "42", final=True)
    assert summary_completed(got) and es.s.calls == 1
    assert summary_completed(_json.loads(path.read_text()))  # 缓存换成了赛后数据
    es.summary("fra.1", "42", final=True)
    assert es.s.calls == 1  # 之后直接用缓存
    # 赛后请求如果还没显示完赛（ESPN 状态滞后），不写长期缓存
    path.write_text(_json.dumps(pre))
    es2 = Espn(cache_dir=tmp_path, session=Sess(pre), min_interval=0)
    es2.summary("fra.1", "42", final=True)
    es2.summary("fra.1", "42", final=True)
    assert es2.s.calls == 2
    # 只读缓存模式：返回缓存里的赛前快照，不联网
    off = Espn(cache_dir=tmp_path, cache_only=True)
    assert off.summary("fra.1", "42", final=True) == pre
