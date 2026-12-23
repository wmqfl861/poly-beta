"""2026-12-23 修的几处“出了错却看不出来”：赛程快照、开球前那一轮、订单簿、当季 CSV、修正层、样本。"""
import json
from argparse import Namespace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
import requests

from ligue_poly import SAMPLE_ID, cli, pipeline, runner, timeutil
from ligue_poly.config import load_config
from ligue_poly.data import football_data
from ligue_poly.research import ledger
from ligue_poly.store import Store
from tests.test_ledger import KICK, MK, NOW, _cfg, _prediction, _signal
from tests.test_scan_flow import FakeClob, FakeGamma, NoEspn, _history

FUTURE = datetime.now(timezone.utc) + timedelta(days=2)


def _match(lg, h, a, ko=FUTURE):
    return SimpleNamespace(league=lg, home=h, away=a, kickoff=ko)


# ---------------------------------------------------------------- 赛程快照
def test_outage_keeps_the_last_fixture_list(tmp_path):
    p = tmp_path / "upcoming.json"
    pipeline.save_upcoming(p, [_match("F1", "Lyon", "Nice"), _match("F2", "Metz", "Pau")])
    pipeline.save_upcoming(p, [_match("F2", "Metz", "Pau")], {"F1"})              # F1 的列表没取到
    assert {(r["league"], r["home"]) for r in pipeline.load_upcoming(p)} == {("F1", "Lyon"), ("F2", "Metz")}
    pipeline.save_upcoming(p, [_match("F1", "Lyon", "Nice", FUTURE + timedelta(hours=2))], {"F1"})
    rows = pipeline.load_upcoming(p)                                              # 同一场以这次读到的为准
    assert len(rows) == 1 and rows[0]["kickoff"] == (FUTURE + timedelta(hours=2)).isoformat()
    pipeline.save_upcoming(p, [])                                                 # 读全了、确实没有比赛
    assert pipeline.load_upcoming(p) == []


def test_reader_names_the_leagues_it_could_not_read():
    class Gamma(FakeGamma):
        def list_upcoming_main_events(self, tag_id=None, *a, **k):
            if tag_id == 1:
                raise requests.ConnectionError("503")
            return [self.main]
    errors, incomplete = {}, set()
    out = runner.load_pm_matches(Gamma(), {"tags": {"F1": 1, "F2": 2}}, ["F1", "F2"], 4, errors, incomplete)
    assert incomplete == {"F1"} and errors["gamma"] and len(out) == 1


# ---------------------------------------------------------------- 开球前那一轮
def test_failed_prematch_round_is_tried_again(tmp_path, monkeypatch):
    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path)
    clock = {"now": datetime.now(timezone.utc)}
    monkeypatch.setattr(timeutil, "utc_now", lambda: clock["now"])
    ko = clock["now"] + timedelta(minutes=48)
    (tmp_path / "upcoming.json").write_text(json.dumps([{"league": "F1", "home": "a", "away": "b",
                                                         "kickoff": ko.isoformat()}]))
    results, calls = [False, False, True], []
    monkeypatch.setattr(cli, "cmd_watch", lambda c, a: calls.append(1) or results[len(calls) - 1])
    args = Namespace(lead=50.0, min_lead=10.0, days=3, max=20, lineup_wait=35.0)
    done = lambda: json.loads((tmp_path / cli.PREMATCH_STATE).read_text())["done"]
    cli.cmd_prematch(cfg, args)
    assert len(calls) == 1 and done() == []
    for n in (2, 3):
        clock["now"] += timedelta(minutes=10)
        cli.cmd_prematch(cfg, args)
        assert len(calls) == n
    assert done() == [ko.isoformat()]
    clock["now"] += timedelta(minutes=10)
    cli.cmd_prematch(cfg, args)
    assert len(calls) == 3


def test_prematch_gives_up_after_three_tries_and_leaves_a_running_round_alone(tmp_path, monkeypatch):
    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path)
    clock = {"now": datetime.now(timezone.utc)}
    monkeypatch.setattr(timeutil, "utc_now", lambda: clock["now"])
    ko = (clock["now"] + timedelta(minutes=49)).isoformat()
    (tmp_path / "upcoming.json").write_text(json.dumps([{"league": "F1", "kickoff": ko}]))
    calls = []

    def watch(c, a):
        calls.append(1)
        if len(calls) == 1:                 # 这一轮还没跑完，另一个定时任务又来触发
            cli.cmd_prematch(cfg, args)
        return False
    monkeypatch.setattr(cli, "cmd_watch", watch)
    args = Namespace(lead=50.0, min_lead=10.0, days=3, max=20, lineup_wait=35.0)
    for _ in range(4):
        cli.cmd_prematch(cfg, args)
        clock["now"] += timedelta(minutes=5)
    assert len(calls) == cli.PREMATCH_TRIES


# ---------------------------------------------------------------- 订单簿、修正层
def _scan(tmp_path, monkeypatch, clob=FakeClob, required=False):
    cfg = load_config(None)
    cfg.update(data_dir=str(tmp_path), leagues=["F1"])
    cfg["model"]["residual"]["required"] = required
    hist = _history()
    monkeypatch.setattr(runner, "Espn", NoEspn)
    monkeypatch.setattr(runner.Engine, "load_history",
                        lambda self, download=True, history=None: setattr(self, "history", hist) or hist)
    monkeypatch.setattr(runner, "GammaClient", FakeGamma)
    monkeypatch.setattr(runner, "ClobPublic", clob)
    return runner.run_scan(cfg, days=4, offline_history=True, offline_odds=True)


def test_round_without_books_does_not_count_as_a_look(tmp_path, monkeypatch):
    class Down(FakeClob):
        def books(self, token_ids):
            return {}
    res = _scan(tmp_path, monkeypatch, Down)
    assert res["errors"]["books"] and res["matches"] == 1
    db = tmp_path / "ligue_poly.sqlite"
    assert Store(db).conn.execute("SELECT COUNT(*) FROM signals").fetchone()[0] == 0


def test_signals_carry_sample_and_engine(tmp_path, monkeypatch):
    res = _scan(tmp_path, monkeypatch)
    db = tmp_path / "ligue_poly.sqlite"
    rows = Store(db).conn.execute("SELECT DISTINCT sample, engine FROM signals").fetchall()
    assert len(rows) == 1 and rows[0][0] == SAMPLE_ID and rows[0][1].endswith("|core only") and res["matches"] == 1


def test_missing_residual_model_gives_no_recommendation(tmp_path, monkeypatch):
    free = _scan(tmp_path / "a", monkeypatch)
    held = _scan(tmp_path / "b", monkeypatch, required=True)
    assert "修正层没用上" in held["errors"]["residual"][0]
    assert held["signals"] == 0 and held["shadow_list"] == [] and held["matches"] == free["matches"] == 1
    assert free["signals"] + len(free["shadow_list"]) > 0


@pytest.mark.parametrize("stats,expected", [({"used": True}, False), ({"used": False, "reason": "disabled"}, True),
                                            ({"used": False, "reason": "stale"}, True)])
def test_residual_problem(stats, expected):
    cfg = load_config(None)
    cfg["model"]["residual"].update(enabled=True, required=True)
    cfg["model"]["core"] = "split"
    assert bool(runner.residual_problem(cfg, stats)) is expected
    cfg["model"]["residual"]["enabled"] = False
    assert runner.residual_problem(cfg, stats) is None


# ---------------------------------------------------------------- 当季 CSV
HEAD = b"Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR\n"


def _csv(n):
    return HEAD + b"".join(b"F1,%02d/09/2026,20:00,Lyon,Nice,1,0,H\n" % (k + 1) for k in range(n))


@pytest.mark.parametrize("body,rows,ok", [
    (b"<!DOCTYPE html><html><body>" + b"Too many requests. " * 40 + b"</body></html>", 9, False),
    (b"", 9, False), (_csv(4), 9, False), (_csv(12), 12, True)])
def test_only_a_real_and_longer_file_replaces_the_local_one(tmp_path, monkeypatch, body, rows, ok):
    season = football_data.current_season()
    path = tmp_path / f"F1_{football_data.season_code(season)}.csv"
    path.write_bytes(_csv(9))
    monkeypatch.setattr(football_data.requests, "get", lambda url, timeout=None: SimpleNamespace(
        content=body, raise_for_status=lambda: None))
    st = {}
    got = football_data.download(["F1"], [season], cache_dir=tmp_path, refresh_current=True, status=st)
    assert got == [path] and football_data._match_rows(path.read_bytes()) == rows
    assert (st["ok"], st["failed"]) == ((1, 0) if ok else (0, 1)) and not list(tmp_path.glob("*.part"))


# ---------------------------------------------------------------- 样本
def test_report_leaves_old_samples_out(tmp_path):
    st = Store(tmp_path / "t.db")
    _prediction(st, MK, "F1", "Lyon", "Nice")
    _signal(st, "r1", MK, 60, "A", True, 0.40, 5.0)
    _signal(st, "r1", MK, 60, "B", True, 0.42, 5.0)
    st.conn.execute("UPDATE signals SET sample=?, engine='x' WHERE token_id='B'", (SAMPLE_ID,))
    st.conn.commit()
    ledger.record(st.conn, _cfg(tmp_path), now=NOW)
    now = ledger.report(st.conn, policy="last", sample=SAMPLE_ID)
    assert now["rows"] == 1 and now["other_samples_rows"] == 3 and NOW > KICK
    assert ledger.report(st.conn, policy="last")["rows"] == 2
