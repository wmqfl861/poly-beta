"""纸面交易时段：按间隔扫描、按需重取赔率、结束时撤掉全部纸面挂单。"""
from __future__ import annotations

import pandas as pd

from engpoly import runner


class FakeClock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_paper_session_loop(monkeypatch, tmp_path):
    calls = []
    clk = FakeClock()

    def fake_scan(ctx, hours, mode, bet, leagues):
        calls.append(("scan", mode, bet, clk.t))
        clk.t += 20  # 一次扫描花 20 秒

    monkeypatch.setattr(runner, "scan", fake_scan)
    monkeypatch.setattr(runner, "snapshot_odds", lambda ctx, leagues=None: calls.append(("odds", clk.t)) or 10)
    monkeypatch.setattr(runner, "run_lineups", lambda ctx, m, leagues=None: calls.append(("lineups", clk.t)) or 0)
    monkeypatch.setattr(runner, "cancel_orders", lambda ctx, mode, **kw: calls.append(("cancel", mode, kw)) or {"cancelled": 0})
    monkeypatch.setattr(runner.ledger, "load_orders", lambda db, mode, **kw: pd.DataFrame())
    monkeypatch.setattr(runner.ledger, "resting", lambda df: df)

    class Ctx:
        db = None

    res = runner.paper_session(Ctx(), minutes=30, interval_min=5, leagues=["ELC"], odds_every_min=15,
                               shadow=False, clock=clk, sleep=clk.sleep)
    scans = [c for c in calls if c[0] == "scan"]
    odds = [c for c in calls if c[0] == "odds"]
    assert len(scans) == 6 and all(c[1] == "paper" and c[2] is True for c in scans)   # 0、5、…、25 分钟
    assert len(odds) == 2                                                              # 0 分钟和 15 分钟
    assert calls[-1][0] == "cancel" and calls[-1][2].get("all_") is True                # 结束时撤掉全部挂单
    assert res["scans"] == 6 and res["open_after"] == 0


def test_paper_session_keep_orders(monkeypatch):
    clk = FakeClock()
    monkeypatch.setattr(runner, "scan", lambda *a, **k: None)
    monkeypatch.setattr(runner, "snapshot_odds", lambda *a, **k: 0)
    monkeypatch.setattr(runner, "run_lineups", lambda *a, **k: 0)
    monkeypatch.setattr(runner, "cancel_orders", lambda *a, **k: (_ for _ in ()).throw(AssertionError("不该撤单")))
    monkeypatch.setattr(runner.ledger, "load_orders", lambda db, mode, **kw: pd.DataFrame())
    monkeypatch.setattr(runner.ledger, "resting", lambda df: df)

    class Ctx:
        db = None

    res = runner.paper_session(Ctx(), minutes=4, interval_min=5, keep_orders=True, shadow=False, clock=clk,
                               sleep=clk.sleep)
    assert res["scans"] == 1 and res["cancelled"] is None


def test_paper_session_wakes_for_close_snapshot(monkeypatch):
    """开球前 5 分钟不在扫描节拍上时，时段会按时醒来记收盘。"""
    from engpoly.research import shadow

    clk = FakeClock()
    close_at = clk.t + 7 * 60            # 第 7 分钟该记收盘（扫描在 0、5、10 分钟）
    ticks = []
    monkeypatch.setattr(runner, "scan", lambda *a, **k: None)
    monkeypatch.setattr(runner, "snapshot_odds", lambda *a, **k: 0)
    monkeypatch.setattr(runner, "run_lineups", lambda *a, **k: 0)
    monkeypatch.setattr(runner, "cancel_orders", lambda *a, **k: {"cancelled": 0})
    monkeypatch.setattr(runner.ledger, "load_orders", lambda db, mode, **kw: pd.DataFrame())
    monkeypatch.setattr(runner.ledger, "resting", lambda df: df)
    done = {"close": False}

    def tick(ctx, leagues, now):
        ticks.append(now.timestamp())
        if abs(now.timestamp() - close_at) < 1:
            done["close"] = True
            return {"post_lineup": 0, "close": 30}
        return {"post_lineup": 0, "close": 0}

    def nxt(ctx, leagues, now):
        return None if done["close"] else pd.Timestamp(close_at, unit="s", tz="UTC")

    monkeypatch.setattr(shadow, "session_tick", tick)
    monkeypatch.setattr(shadow, "next_close_time", nxt)

    class Ctx:
        db = None

    res = runner.paper_session(Ctx(), minutes=12, interval_min=5, clock=clk, sleep=clk.sleep)
    assert res["scans"] == 3 and res["shadow_close"] == 30
    assert any(abs(t - close_at) < 1 for t in ticks)


def _ops_ctx(tmp_path, monkeypatch):
    import copy

    import yaml

    from engpoly.config import PROJECT_ROOT, Settings
    from engpoly.storage import DB

    raw = copy.deepcopy(yaml.safe_load((PROJECT_ROOT / "config" / "config.yaml").read_text(encoding="utf-8")))
    raw["leagues"] = {"ELC": raw["leagues"]["ELC"]}
    for k in ("FOOTBALL_DATA_ORG_TOKEN", "API_FOOTBALL_KEY", "POLYMARKET_PRIVATE_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ODDS_API_KEY", "FAKE-KEY-FOR-TEST")
    return runner.Context(cfg=Settings(raw=raw, root=tmp_path), db=DB(tmp_path / "t.db"))


def test_snapshot_odds_respects_reserve_and_min_age(tmp_path, monkeypatch):
    """A5：额度到保留线就不取；联赛最新快照不到 30 分钟就不取（开球前 2 小时、1 小时各取一次都能取到）。"""
    import json

    ctx = _ops_ctx(tmp_path, monkeypatch)
    assert ctx.cfg.get("ops.odds_reserve") == 10 and ctx.cfg.get("ops.odds_min_age_min") == 30
    calls = []

    class FakeOdds:
        def __init__(self, key, resolver=None):
            assert key == "FAKE-KEY-FOR-TEST"
            self.remaining = None

        def snapshot(self, db, league, sport, regions, markets, bookmakers):
            calls.append(league)
            self.remaining = "47"
            snap = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
            df = pd.DataFrame([{"snapshot_utc": snap, "league": league, "home": "A", "away": "B", "bookmaker": "pinnacle",
                                "market": "h2h", "outcome": "home", "point": None, "price": 2.0}])
            db.insert_rows("odds_snapshots", df.to_dict("records"))
            return df

    monkeypatch.setattr(runner, "OddsApi", FakeOdds)
    monkeypatch.setattr(runner, "_odds_remaining_free", lambda key: (_ for _ in ()).throw(AssertionError("不该查")))
    qfile = ctx.cfg.data_dir / "odds_quota.json"
    now = pd.Timestamp.now(tz="UTC")
    iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
    # 剩余 8 ≤ 保留 10（刚记录的）→ 不调用
    qfile.write_text(json.dumps({"remaining": 8, "time": iso(now - pd.Timedelta(hours=1))}))
    assert runner.snapshot_odds(ctx) == 0 and calls == []
    # 额度够，但库里有 10 分钟前的快照 → 不调用
    qfile.write_text(json.dumps({"remaining": 40, "time": iso(now - pd.Timedelta(hours=1))}))
    ctx.db.insert_rows("odds_snapshots", [{"snapshot_utc": iso(now - pd.Timedelta(minutes=10)), "league": "ELC",
                                           "home": "A", "away": "B", "bookmaker": "pinnacle", "market": "h2h",
                                           "outcome": "home", "price": 2.0}])
    assert runner.snapshot_odds(ctx) == 0 and calls == []
    # 开球前 2 小时取过、现在是开球前 1 小时（61 分钟前的快照）→ 调用一次，写额度文件
    ctx.db.execute("DELETE FROM odds_snapshots")
    ctx.db.insert_rows("odds_snapshots", [{"snapshot_utc": iso(now - pd.Timedelta(minutes=61)), "league": "ELC",
                                           "home": "A", "away": "B", "bookmaker": "pinnacle", "market": "h2h",
                                           "outcome": "home", "price": 2.0}])
    assert runner.snapshot_odds(ctx) == 1 and calls == ["ELC"]
    q = json.loads(qfile.read_text())
    assert q["remaining"] == 47 and "ELC" in q["leagues"]
    # 紧接着再跑（比如 --odds-every 太小）：刚取过 → 不调用；命令行把最小间隔设成 0 → 调用
    assert runner.snapshot_odds(ctx) == 0 and calls == ["ELC"]
    assert runner.snapshot_odds(ctx, min_age_min=0) == 1 and calls == ["ELC", "ELC"]
    # 额度用完的记录已经超过 24 小时：先用不耗额度的接口刷新（新周期）再决定
    qfile.write_text(json.dumps({"remaining": 3, "time": iso(now - pd.Timedelta(hours=30))}))
    ctx.db.execute("DELETE FROM odds_snapshots")
    monkeypatch.setattr(runner, "_odds_remaining_free", lambda key: 500.0)
    assert runner.snapshot_odds(ctx) == 1 and calls == ["ELC"] * 3


def test_paper_session_passes_odds_min_age(monkeypatch):
    clk = FakeClock()
    seen = []
    monkeypatch.setattr(runner, "scan", lambda *a, **k: None)
    monkeypatch.setattr(runner, "snapshot_odds", lambda ctx, leagues=None, **kw: seen.append(kw) or 0)
    monkeypatch.setattr(runner, "run_lineups", lambda *a, **k: 0)
    monkeypatch.setattr(runner, "cancel_orders", lambda *a, **k: {"cancelled": 0})
    monkeypatch.setattr(runner.ledger, "load_orders", lambda db, mode, **kw: pd.DataFrame())
    monkeypatch.setattr(runner.ledger, "resting", lambda df: df)

    class Ctx:
        db = None

    runner.paper_session(Ctx(), minutes=4, interval_min=5, shadow=False, clock=clk, sleep=clk.sleep)
    runner.paper_session(Ctx(), minutes=4, interval_min=5, shadow=False, clock=clk, sleep=clk.sleep,
                         odds_min_age_min=0)
    assert seen == [{}, {"min_age_min": 0}]


def test_close_tick_not_delayed_by_slow_scan(monkeypatch):
    """A6：一次扫描要 240 秒。离收盘时刻（开球前 5 分钟）不到 150 秒时先记收盘再扫描，
    收盘记录仍落在开球前 3–7 分钟内（以前要等扫描完，会落到开球前 2.7 分钟，被排除）。"""
    from engpoly.research import shadow

    clk = FakeClock()
    kickoff = clk.t + 700                      # 收盘时刻 = clk.t + 400；扫描在 0、5、10 分钟
    recorded = []

    def slow_scan(*a, **k):
        clk.t += 240

    def tick(ctx, leagues, now):
        mins = (kickoff - now.timestamp()) / 60
        if not recorded and 3 <= mins <= 7:               # 和 shadow.session_tick 的收盘窗口一样
            recorded.append(now.timestamp())
            return {"post_lineup": 0, "close": 30}
        return {"post_lineup": 0, "close": 0}

    def nxt(ctx, leagues, now):
        return None if recorded else pd.Timestamp(kickoff - 300, unit="s", tz="UTC")

    monkeypatch.setattr(runner, "scan", slow_scan)
    monkeypatch.setattr(runner, "snapshot_odds", lambda *a, **k: 0)
    monkeypatch.setattr(runner, "run_lineups", lambda *a, **k: 0)
    monkeypatch.setattr(runner, "cancel_orders", lambda *a, **k: {"cancelled": 0})
    monkeypatch.setattr(runner.ledger, "load_orders", lambda db, mode, **kw: pd.DataFrame())
    monkeypatch.setattr(runner.ledger, "resting", lambda df: df)
    monkeypatch.setattr(shadow, "session_tick", tick)
    monkeypatch.setattr(shadow, "next_close_time", nxt)

    class Ctx:
        db = None

    res = runner.paper_session(Ctx(), minutes=15, interval_min=5, clock=clk, sleep=clk.sleep)
    assert res["shadow_close"] == 30 and len(recorded) == 1
    assert 3 * 60 <= kickoff - recorded[0] <= 7 * 60
    assert res["scans"] >= 2


def test_lineup_poll_triggers_post_lineup_record(monkeypatch):
    """A7：打开 --lineup-poll 60 时，首发在第 7 分钟出现 → 60 秒内写出首发后记录，不用等第 10 分钟的扫描；
    默认（关闭）时和以前一样，只在扫描时读首发（开球前 65 分钟内）。"""
    from engpoly.research import shadow

    def run(poll_sec):
        clk = FakeClock()
        t0 = clk.t
        lineup_at = t0 + 7 * 60
        state = {"seen": False, "post_at": None}
        calls = {"lineups": [], "scans": [], "window": 0, "audit": 0}

        def fake_lineups(ctx, minutes, leagues=None):
            calls["lineups"].append((clk.t - t0, minutes))
            if clk.t >= lineup_at and not state["seen"]:
                state["seen"] = True
                return 1
            return 0

        def tick(ctx, leagues, now):
            if state["seen"] and state["post_at"] is None:
                state["post_at"] = now.timestamp()
                return {"post_lineup": 30, "close": 0}
            return {"post_lineup": 0, "close": 0}

        monkeypatch.setattr(runner, "scan", lambda *a, **k: calls["scans"].append(clk.t - t0))
        monkeypatch.setattr(runner, "snapshot_odds", lambda *a, **k: 0)
        monkeypatch.setattr(runner, "run_lineups", fake_lineups)
        monkeypatch.setattr(runner, "record_lineup_window",
                            lambda *a, **k: calls.__setitem__("window", calls["window"] + 1) or 4)
        monkeypatch.setattr(runner, "audit_lineups", lambda *a, **k: calls.__setitem__("audit", calls["audit"] + 1) or 0)
        monkeypatch.setattr(runner, "cancel_orders", lambda *a, **k: {"cancelled": 0})
        monkeypatch.setattr(runner.ledger, "load_orders", lambda db, mode, **kw: pd.DataFrame())
        monkeypatch.setattr(runner.ledger, "resting", lambda df: df)
        monkeypatch.setattr(shadow, "session_tick", tick)
        monkeypatch.setattr(shadow, "next_close_time", lambda ctx, leagues, now: None)

        class Ctx:
            db = None

        res = runner.paper_session(Ctx(), minutes=12, interval_min=5, clock=clk, sleep=clk.sleep,
                                   lineup_poll_sec=poll_sec)
        return res, state, calls, lineup_at, t0

    res, state, calls, lineup_at, t0 = run(60)
    assert state["post_at"] is not None and 0 <= state["post_at"] - lineup_at <= 60
    assert res["shadow_post_lineup"] == 30 and res["lineup_polls"] >= 6
    assert 7 * 60 in calls["scans"]                       # 读到新首发后马上扫描一次
    assert calls["window"] == res["lineup_polls"] and res["lineup_window_rows"] == 4 * res["lineup_polls"]
    # 默认关闭：只在 0、5、10 分钟的扫描时读首发，参数是 65 分钟；首发后记录要等到第 10 分钟
    res0, state0, calls0, lineup_at, t0 = run(0)
    assert [m for _, m in calls0["lineups"]] == [65.0] * 3 and calls0["scans"] == [0, 300, 600]
    assert state0["post_at"] - t0 == 600 and "lineup_polls" not in res0
    assert calls0["window"] == 0 and calls0["audit"] == 0


def test_lineup_window_and_audit_tables_only_when_called(tmp_path, monkeypatch):
    """A7：分钟级盘口（lineup_window）和临场首发复读（lineups_audit）写各自的新表，不碰 lineups 和影子记录。"""
    from engpoly.data import espn
    from engpoly.data import polymarket as pm_api
    from engpoly.data.polymarket import Book, PolyGame, PolyMarket, PolyOutcome
    from engpoly.model.markets import Selection

    ctx = _ops_ctx(tmp_path, monkeypatch)
    now = pd.Timestamp("2026-12-14 19:00", tz="UTC")
    tables = lambda: set(ctx.db.query("SELECT name FROM sqlite_master WHERE type='table'")["name"])
    assert not {"lineup_window", "lineups_audit"} & tables()          # 开关关着时不建表

    def game(ko):
        mk = [PolyMarket("m1", "c1", "s", "e", "Q", "H", "moneyline", None,
                         [PolyOutcome("Yes", "tok-h", Selection("home_win")), PolyOutcome("No", "tok-nh", Selection("not_home_win"))]),
              PolyMarket("m2", "c2", "s", "e", "Q", "O/U 2.5", "totals", 2.5,
                         [PolyOutcome("Over", "tok-o", Selection("total_over", line=2.5)),
                          PolyOutcome("Under", "tok-u", Selection("total_under", line=2.5))])]
        return PolyGame("elc-h-a-2026-12-14", "elc", "H vs A", "Home", "Away", ko, mk, kickoff_source="fixtures")

    g_win = game(now + pd.Timedelta(minutes=60))
    monkeypatch.setattr(runner, "discover", lambda c, lg, hours: [g_win])
    monkeypatch.setattr(pm_api, "fetch_books", lambda ids: {i: Book(i, [(0.40, 10)], [(0.42, 20)]) for i in ids})
    cache: dict = {}
    assert runner.record_lineup_window(ctx, ["ELC"], now, cache) == 2          # 主胜“是”、大 2.5
    rows = ctx.db.query("SELECT * FROM lineup_window")
    assert set(rows["token_id"]) == {"tok-h", "tok-o"} and (rows["bid"] == 0.40).all()
    g_win.kickoff_utc = now + pd.Timedelta(minutes=30)                         # 不在 85–45 分钟里
    assert runner.record_lineup_window(ctx, ["ELC"], now, {}) == 0
    # 开球前 10 分钟：再读一次首发，存 lineups_audit，lineups 表不动
    g_win.kickoff_utc = now + pd.Timedelta(minutes=10)
    monkeypatch.setattr(espn, "fixtures", lambda code, day, resolver: pd.DataFrame(
        [{"event_id": "e1", "home": "Home", "away": "Away", "kickoff_utc": g_win.kickoff_utc}]))
    monkeypatch.setattr(espn, "lineups", lambda code, eid, resolver: pd.DataFrame(
        [{"team": "Home", "player": "P1", "is_starter": 1}, {"team": "Away", "player": "P2", "is_starter": 0}]))
    assert runner.audit_lineups(ctx, ["ELC"], now, {}) == 1
    assert runner.audit_lineups(ctx, ["ELC"], now, {}) == 0                   # 每场只记一次
    assert len(ctx.db.query("SELECT * FROM lineups_audit")) == 2
    assert ctx.db.query("SELECT COUNT(*) AS n FROM lineups")["n"].iloc[0] == 0
