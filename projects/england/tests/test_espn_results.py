"""ESPN 最近赛果：解析比分和射门；实时拟合时只补 football-data 还没有的比赛。"""
from __future__ import annotations

import pandas as pd

from engpoly import runner
from engpoly.data import espn


def _scoreboard(day):
    return {"events": [
        {"id": "1", "date": "2026-12-05T15:00Z", "competitions": [{
            "status": {"type": {"name": "STATUS_FULL_TIME", "completed": True}},
            "competitors": [{"homeAway": "home", "score": "3", "team": {"id": "10", "displayName": "Bolton Wanderers"}},
                            {"homeAway": "away", "score": "1", "team": {"id": "11", "displayName": "Blackburn Rovers"}}]}]},
        {"id": "2", "date": "2026-12-05T17:30Z", "competitions": [{
            "status": {"type": {"name": "STATUS_SCHEDULED", "completed": False}},
            "competitors": [{"homeAway": "home", "score": "0", "team": {"id": "12", "displayName": "Millwall"}},
                            {"homeAway": "away", "score": "0", "team": {"id": "13", "displayName": "Stoke City"}}]}]},
    ]} if day == "20261205" else {"events": []}


def _summary(event_id):
    return {"header": {"competitions": [{"competitors": [{"homeAway": "home", "team": {"id": "10"}},
                                                          {"homeAway": "away", "team": {"id": "11"}}]}]},
            "boxscore": {"teams": [
                {"team": {"id": "11"}, "statistics": [{"name": "totalShots", "displayValue": "7"},
                                                      {"name": "shotsOnTarget", "displayValue": "2"}]},
                {"team": {"id": "10"}, "statistics": [{"name": "totalShots", "displayValue": "15"},
                                                      {"name": "shotsOnTarget", "displayValue": "6"}]}]}}


def _fake_cached(url, params, cache_dir, ttl, settled=None):
    return _scoreboard(params["dates"]) if url.endswith("/scoreboard") else _summary(params["event"])


def test_recent_results_parses_scores_and_shots(monkeypatch):
    monkeypatch.setattr(espn, "_cached", _fake_cached)
    r = espn.recent_results("eng.2", "2026-12-05", "2026-12-06")
    assert len(r) == 1                                   # 未完赛的不要
    x = r.iloc[0]
    assert (x["home"], x["away"], x["hg"], x["ag"]) == ("Bolton", "Blackburn", 3, 1)
    assert (x["hs"], x["hst"], x["as_"], x["ast"]) == (15, 6, 7, 2)      # 按主客队 id 对上，顺序颠倒也不错
    assert x["date"] == pd.Timestamp("2026-12-05 15:00")                # 英国当地时间（冬令时 = UTC）


def test_live_loader_adds_only_missing_matches(monkeypatch):
    fd = pd.DataFrame({"date": pd.to_datetime(["2026-11-29 12:00"]), "season": "2627", "home": ["Bolton"],
                       "away": ["Millwall"], "hg": [1], "ag": [0]})
    monkeypatch.setattr(runner, "load_matches", lambda ctx, lg, offline=True: fd)
    r = pd.DataFrame({"event_id": ["9", "1"], "kickoff_utc": pd.to_datetime(["2026-11-29 12:00Z", "2026-12-05 15:00Z"]),
                      "date": pd.to_datetime(["2026-11-29 12:00", "2026-12-05 15:00"]), "home": ["Bolton", "Bolton"],
                      "away": ["Millwall", "Blackburn"], "hg": [1, 3], "ag": [0, 1], "hs": [9, 15], "as_": [4, 7],
                      "hst": [3, 6], "ast": [1, 2]})
    monkeypatch.setattr(espn, "recent_results", lambda *a, **k: r)

    class Cfg:
        def get(self, k, d=None):
            return {"current_season": "2627"}.get(k, d)

    class Ctx:
        cfg = Cfg()
        cache_dir = None

        def league_cfg(self, lg):
            return {"espn_league": "eng.2"}

        from engpoly.utils.teams import default_resolver
        resolver = default_resolver()

    live = runner.load_matches_live(Ctx(), "ELC", now=pd.Timestamp("2026-12-07", tz="UTC"))
    assert len(live) == 2 and list(live["source"]) == ["football-data", "espn"]
    assert live.iloc[1]["hg"] == 3 and live.iloc[1]["season"] == "2627"


def _ctx(resolver_ok=True):
    from engpoly.utils.teams import default_resolver

    class Cfg:
        def get(self, k, d=None):
            return {"current_season": "2627"}.get(k, d)

    class Ctx:
        cfg, cache_dir, resolver = Cfg(), None, default_resolver()

        def league_cfg(self, lg):
            return {"espn_league": "eng.2"}
    return Ctx()


def test_live_loader_when_espn_has_nothing_new(monkeypatch):
    """ESPN 的比赛 football-data 都有了：以前筛空之后在 pandas 3 上抛 TypeError，拟合和决策记录全部中断。"""
    fd = pd.DataFrame({"date": pd.to_datetime(["2026-12-05 15:00"]), "season": "2627", "home": ["Bolton"],
                       "away": ["Blackburn"], "hg": [3], "ag": [1]})
    monkeypatch.setattr(runner, "load_matches", lambda ctx, lg, offline=True: fd)
    r = pd.DataFrame({"event_id": ["1"], "kickoff_utc": pd.to_datetime(["2026-12-05 15:00Z"]),
                      "date": pd.to_datetime(["2026-12-05 15:00"]), "home": pd.array(["Bolton"], dtype="string"),
                      "away": pd.array(["Blackburn"], dtype="string"), "hg": [3], "ag": [1], "hs": [15], "as_": [7],
                      "hst": [6], "ast": [2]})
    monkeypatch.setattr(espn, "recent_results", lambda *a, **k: r)
    live = runner.load_matches_live(_ctx(), "ELC", now=pd.Timestamp("2026-12-07", tz="UTC"))
    assert len(live) == 1 and "data_warning" not in live.attrs


def test_live_loader_marks_a_fit_without_recent_results(monkeypatch):
    fd = pd.DataFrame({"date": pd.to_datetime(["2026-11-29 12:00"]), "season": "2627", "home": ["Bolton"],
                       "away": ["Millwall"], "hg": [1], "ag": [0]})
    monkeypatch.setattr(runner, "load_matches", lambda ctx, lg, offline=True: fd)

    def down(*a, **k):
        raise ConnectionError("ESPN down")
    monkeypatch.setattr(espn, "recent_results", down)
    assert "ConnectionError" in runner.load_matches_live(_ctx(), "ELC").attrs["data_warning"]


def test_page_saved_before_kickoff_is_fetched_again(monkeypatch, tmp_path):
    """开球前存的赛程页，过了一天不能再当成 30 天有效；全部踢完之后存的才长期用。"""
    import os

    finished, calls = {"now": False}, []

    def get_json(url, params=None):
        calls.append(params)
        t = {"name": "STATUS_FULL_TIME", "completed": True, "state": "post"} if finished["now"] else \
            {"name": "STATUS_SCHEDULED", "completed": False, "state": "pre"}
        return {"events": [{"id": "1", "date": "2026-12-05T15:00Z", "competitions": [{
            "status": {"type": t}, "competitors": [
                {"homeAway": "home", "score": "3", "team": {"displayName": "Bolton Wanderers"}},
                {"homeAway": "away", "score": "1", "team": {"displayName": "Blackburn Rovers"}}]}]}]}
    monkeypatch.setattr(espn, "get_json", get_json)
    read = lambda: espn.recent_results("eng.2", "2026-12-05", "2026-12-05", cache_dir=tmp_path, with_shots=False)

    def saved_at(when):
        for p in (tmp_path / "espn").glob("*.json"):
            os.utime(p, (when, when))
    assert read().empty
    saved_at(pd.Timestamp("2026-12-05 10:00", tz="UTC").timestamp())      # 比赛当天上午存的
    finished["now"] = True
    assert len(read()) == 1 and len(calls) == 2
    saved_at(pd.Timestamp("2026-12-07 10:00", tz="UTC").timestamp())      # 踢完之后存的
    if pd.Timestamp.now(tz="UTC") < pd.Timestamp("2027-01-05", tz="UTC"):
        assert len(read()) == 1 and len(calls) == 2


def test_day_page_is_settled_only_after_the_day_and_without_open_games():
    day, late = pd.Timestamp("2026-12-05"), pd.Timestamp("2026-12-07", tz="UTC")
    page = lambda **t: {"events": [{"competitions": [{"status": {"type": t}}]}]}
    assert espn._day_settled({"events": []}, late, day)
    assert espn._day_settled(page(completed=True, state="post"), late, day)
    assert espn._day_settled(page(completed=False, state="post", name="STATUS_POSTPONED"), late, day)
    assert not espn._day_settled(page(completed=False, state="in"), late, day)
    assert not espn._day_settled(page(completed=True, state="post"), pd.Timestamp("2026-12-05 20:00", tz="UTC"), day)
