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


def _fake_cached(url, params, cache_dir, ttl):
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
