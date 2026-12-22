"""ESPN 首发：解析、首发未公布时返回空、run_lineups 写库。"""
import pandas as pd

from engpoly import runner
from engpoly.data import espn
from tests.test_v11_scan import _ctx


def _summary(n_home=11, n_away=11):
    def roster(team, n):
        players = [{"athlete": {"displayName": f"{team} P{i}"}, "starter": i < n} for i in range(18)]
        return {"team": {"displayName": team}, "roster": players}
    return {"rosters": [roster("Preston North End", n_home), roster("Queens Park Rangers", n_away)]}


def test_espn_lineups_parse_and_unannounced(monkeypatch):
    monkeypatch.setattr(espn, "get_json", lambda url, params=None, **k: _summary())
    lu = espn.lineups("eng.2", "1")
    assert set(lu["team"]) == {"Preston", "QPR"} and lu["is_starter"].sum() == 22
    monkeypatch.setattr(espn, "get_json", lambda url, params=None, **k: _summary(11, 0))
    assert espn.lineups("eng.2", "1").empty


def test_run_lineups_uses_espn(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, monkeypatch)
    ko = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(minutes=40)).floor("min")

    def fake(url, params=None, **k):
        if url.endswith("/scoreboard"):
            return {"events": [{"id": "9", "date": ko.isoformat(), "competitions": [{
                "competitors": [{"homeAway": "home", "team": {"displayName": "Preston North End"}},
                                {"homeAway": "away", "team": {"displayName": "Queens Park Rangers"}}],
                "status": {"type": {"name": "STATUS_SCHEDULED"}}}]}]}
        return _summary()

    monkeypatch.setattr(espn, "get_json", fake)
    assert runner.run_lineups(ctx, 65) == 1
    assert runner.run_lineups(ctx, 65) == 0          # 已读过的不重复
    lu = runner.lineup_for(ctx, "Preston", "QPR", ko)
    assert len(lu["Preston"]["starters"]) == 11
