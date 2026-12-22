"""v1.1 端到端：多轮扫描不重复下单、撤改、单场出错撤单保护、交易锁、下单前核验、结算、doctor、live-check、闸门。"""
import copy
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from engpoly import runner
from engpoly.betting import ledger
from engpoly.betting.executor import Executor
from engpoly.config import PROJECT_ROOT, Settings
from engpoly.data import polymarket as pm_api
from engpoly.data.polymarket import PolyGame, assign_selections, group_games, parse_book
from engpoly.demo import TEAMS, _fake_event
from engpoly.model.discipline import fit_card_model
from engpoly.model.dixon_coles import DCParams, fit_dixon_coles, simulate_league
from engpoly.model.markets import summary
from engpoly.model.score_matrix import dc_matrix
from engpoly.storage import DB, utcnow_iso
from engpoly.utils.locks import FileLock
from engpoly.utils.teams import TeamResolver

HOME, AWAY = "Northbridge", "Eastvale"
_REAL_UPCOMING = runner.upcoming_fixtures      # world fixture 会把它换掉；A6 的缓存测试要用真的


def _ctx(tmp_path, monkeypatch):
    raw = copy.deepcopy(yaml.safe_load((PROJECT_ROOT / "config" / "config.yaml").read_text(encoding="utf-8")))
    raw["leagues"] = {"ELC": raw["leagues"]["ELC"]}
    raw["team_aliases"] = {t: t for t in TEAMS}
    # 这个文件里的端到端测试按 v1.1 的价格历史规则写（through）；成交记录规则（trade）见 test_paper_fill_trade.py
    raw["betting"]["paper_fill_rule"] = "through"
    cfg = Settings(raw=raw, root=tmp_path)
    for k in ("FOOTBALL_DATA_ORG_TOKEN", "API_FOOTBALL_KEY", "ODDS_API_KEY", "POLYMARKET_PRIVATE_KEY"):
        monkeypatch.delenv(k, raising=False)
    return runner.Context(cfg=cfg, db=DB(tmp_path / "t.db"))


@pytest.fixture
def world(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, monkeypatch)
    df, _ = simulate_league(TEAMS, seasons=2, seed=9, start="2025-08-09")
    df["hy"], df["ay"], df["hr"], df["ar"], df["referee"] = 2, 2, 0, 0, "Ref A"
    ref = df["date"].max() + pd.Timedelta(days=1)
    dc = fit_dixon_coles(df, ref, "ELC")
    cards = fit_card_model(df, ref, "ELC")
    monkeypatch.setattr(runner, "load_models", lambda c, lg, max_age_days=7.0: (dc, cards))
    kickoff = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=10)).floor("min")
    lh, la = dc.lambdas(HOME, AWAY)
    fair = summary(dc_matrix(lh * 0.88, la * 1.12, dc.rho, 15))
    events, raw_books = _fake_event(HOME, AWAY, kickoff.strftime("%Y-%m-%d %H:%M:%S+00"), fair)
    for e in events:
        e["slug"] = e["slug"].replace("epl-", "elc-")
    resolver = TeamResolver(extra_aliases={t: t for t in TEAMS})
    state = {"books": {k: parse_book(v) for k, v in raw_books.items()}, "fixtures": "matched"}

    def fake_discover(tag_id, sport, resolver_=None, hours_ahead=72.0):
        gs = group_games(events, sport, resolver)
        for g in gs:
            assign_selections(g, resolver)
        return gs

    def fake_fixtures(c, lg, hours):
        if state["fixtures"] == "none":
            return pd.DataFrame(columns=["home", "away", "kickoff_utc", "referee"])
        h, a = (HOME, AWAY) if state["fixtures"] == "matched" else (AWAY, HOME)
        return pd.DataFrame([{"home": h, "away": a, "kickoff_utc": kickoff, "referee": "Ref A"}])

    monkeypatch.setattr(pm_api, "discover_games", fake_discover)
    monkeypatch.setattr(pm_api, "fetch_books", lambda ids: dict(state["books"]))
    monkeypatch.setattr(runner, "upcoming_fixtures", fake_fixtures)
    # 价格历史（可在测试里替换）：默认一个“现在”的高价点 → 挂单没有穿价、窗口已覆盖
    state["hist"] = lambda tok: pd.DataFrame({"time": [pd.Timestamp.now(tz="UTC")], "price": [0.99]})
    monkeypatch.setattr(pm_api, "price_history", lambda tok, **kw: state["hist"](tok))
    # 公开成交记录（规则 trade 用；可在测试里替换）：默认没有任何成交。测试不访问网络。
    from engpoly.betting import pm_trades
    state["trades"] = lambda cid: pm_trades.normalize_trades([])
    state["trade_calls"] = []
    monkeypatch.setattr(pm_trades, "fetch_trades",
                        lambda cid, start=None, end=None, **kw: state["trade_calls"].append(cid) or state["trades"](cid))
    # Pinnacle 快照（与模型一致的去水价）
    m = summary(dc_matrix(lh, la, dc.rho, 15))
    snap = utcnow_iso()
    rows = [{"snapshot_utc": snap, "league": "ELC", "commence_utc": kickoff.isoformat(), "home": HOME, "away": AWAY,
             "bookmaker": "pinnacle", "market": "h2h", "outcome": o, "point": None, "price": 1 / (p * 1.02)}
            for o, p in (("home", m["home"]), ("draw", m["draw"]), ("away", m["away"]))]
    rows += [{"snapshot_utc": snap, "league": "ELC", "commence_utc": kickoff.isoformat(), "home": HOME, "away": AWAY,
              "bookmaker": "pinnacle", "market": "totals", "outcome": o, "point": 2.5, "price": 1 / (p * 1.02)}
             for o, p in (("over", m["over_2.5"]), ("under", 1 - m["over_2.5"]))]
    ctx.db.insert_rows("odds_snapshots", rows)
    return ctx, state, kickoff


def _orders(ctx):
    return ctx.db.query("SELECT * FROM orders ORDER BY created_utc")


def test_repeated_scans_do_not_stack_orders(world):
    ctx, state, _ = world
    runner.scan(ctx, hours=72, mode="paper", bet=True)
    first = _orders(ctx)
    assert len(first) > 0 and set(first["status"]) <= {"paper_open", "paper_filled"}
    df = ledger.load_orders(ctx.db, "paper")
    for tok in df["token_id"].unique():
        assert ledger.token_exposure(df, df["match_key"].iloc[0], tok) <= 0.02 * 1000 + 1e-6
    assert ledger.match_exposure(df, df["match_key"].iloc[0]) <= 0.03 * 1000 + 1e-6
    for _ in range(5):
        runner.scan(ctx, hours=72, mode="paper", bet=True)
    again = _orders(ctx)
    assert len(again) == len(first) and (again["status"].values == first["status"].values).all()


def test_rescan_reprices_with_lagging_history_and_respects_caps(world):
    ctx, state, _ = world
    first_scan = pd.Timestamp.now(tz="UTC")
    runner.scan(ctx, hours=72, mode="paper", bet=True)
    open_ = _orders(ctx)
    makers = open_[open_["status"] == "paper_open"]
    if makers.empty:
        pytest.skip("这组模拟数据没有产生挂单")
    for tok in makers["token_id"]:
        # 别人撤掉了高价买单：买一下降 3 跳，我们的挂单价不必那么高 → 撤单后按新价重挂
        b = state["books"][tok]
        state["books"][tok] = pm_api.Book(tok, [(round(b.bids[0][0] - 0.03, 2), 400)], b.asks, b.tick_size,
                                          b.min_order_size)
    # 价格历史有滞后：最后一个点停在第一次扫描时 → 撤单后成交待定，旧单仍按全额占用敞口
    state["hist"] = lambda tok: pd.DataFrame({"time": [first_scan], "price": [0.99]})
    runner.scan(ctx, hours=72, mode="paper", bet=True)
    old = _orders(ctx).set_index("order_ref").loc[makers["order_ref"]]
    assert (old["status"] == "paper_cancelled").all() and old["fill_checked_utc"].isna().all()
    df = ledger.load_orders(ctx.db, "paper")
    mk = df["match_key"].iloc[0]
    assert ledger.match_exposure(df, mk) <= 0.03 * 1000 + 1e-6
    for tok in df["token_id"].unique():
        assert ledger.token_exposure(df, mk, tok) <= 0.02 * 1000 + 1e-6
    n_mid = len(_orders(ctx))
    # 历史追上来、确认旧单没成交 → 敞口释放，下一轮补挂
    state["hist"] = lambda tok: pd.DataFrame({"time": [pd.Timestamp.now(tz="UTC")], "price": [0.99]})
    runner.scan(ctx, hours=72, mode="paper", bet=True)
    after = _orders(ctx)
    old = after.set_index("order_ref").loc[makers["order_ref"]]
    assert old["fill_checked_utc"].notna().all() and (old["filled_size"] == 0).all()
    new_open = after[(after["status"] == "paper_open")]
    assert len(after) >= n_mid and len(new_open) > 0
    df = ledger.load_orders(ctx.db, "paper")
    assert ledger.match_exposure(df, mk) <= 0.03 * 1000 + 1e-6


def test_game_error_cancels_its_orders_and_lock_skips(world, monkeypatch):
    ctx, state, _ = world
    runner.scan(ctx, hours=72, mode="paper", bet=True)
    n_open = int((_orders(ctx)["status"] == "paper_open").sum())
    lock = FileLock(ctx.cfg.data_dir / "trade.lock")
    assert lock.acquire()
    assert runner.scan(ctx, hours=72, mode="paper", bet=True) == {}
    lock.release()
    monkeypatch.setattr(runner, "forecast_match", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("坏数据")))
    paths = runner.scan(ctx, hours=72, mode="paper", bet=True)
    assert paths["html"].exists()
    st = _orders(ctx)["status"]
    assert (st == "paper_open").sum() == 0 and (st == "paper_cancelled").sum() == n_open


@pytest.mark.parametrize("case,expect", [("none", "赛程里找不到"), ("reversed", "主客方向")])
def test_unverified_fixture_blocks_orders(world, case, expect):
    ctx, state, _ = world
    state["fixtures"] = case
    paths = runner.scan(ctx, hours=72, mode="paper", bet=True)
    assert _orders(ctx).empty
    assert expect in paths["md"].read_text(encoding="utf-8")


def test_no_market_data_blocks_orders(world):
    """要求庄家数据时（按庄家价定价的配置），没有赔率快照就不下单。"""
    ctx, state, _ = world
    ctx.cfg.raw["betting"]["require_bookmaker"] = True
    ctx.db.execute("DELETE FROM odds_snapshots")
    runner.scan(ctx, hours=72, mode="paper", bet=True)
    assert _orders(ctx).empty


def test_live_scan_blocked_by_gate_places_nothing(world, monkeypatch):
    from tests.test_v11_trading import FakeClient

    ctx, state, _ = world
    fc = FakeClient()
    monkeypatch.setattr(Executor, "_live_client", lambda self: fc)
    runner.scan(ctx, hours=72, mode="live", bet=True)
    assert not [c for c in fc.calls if c[0] == "place"] and _orders(ctx).empty


def test_trade_blockers_cover_names_matches_kickoff(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, monkeypatch)
    dc = DCParams(league="ELC", mu=0.3, home_adv=0.2, attack={HOME: 0.1, AWAY: 0.0, "Newbie": 0.0},
                  defence={HOME: 0.1, AWAY: 0.0, "Newbie": 0.0}, rho=-0.05, ref_date="2026-12-01",
                  half_life_days=240, goals_weight=0.4, ridge=3, n_matches=100,
                  team_matches={HOME: 30, AWAY: 30, "Newbie": 0})
    ko = pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=5)
    g = PolyGame("elc-nor-eas", "elc", "t", HOME, AWAY, ko, kickoff_source="fixtures", fixture_status="matched")
    assert runner.trade_blockers(ctx, g, dc, True) is None
    g2 = PolyGame("x", "elc", "t", "Mystery FC", AWAY, ko, kickoff_source="gamma", fixture_status="matched")
    r = runner.trade_blockers(ctx, g2, dc, True)
    assert "队名未识别" in r and "开球时间未经赛程确认" in r
    ctx.cfg.raw["team_aliases"]["Newbie"] = "Newbie"
    ctx._resolver = None
    del ctx._resolver
    g3 = PolyGame("x", "elc", "t", "Newbie", AWAY, ko + pd.Timedelta(hours=30), kickoff_source="fixtures",
                  fixture_status="matched")
    ctx.cfg.raw["betting"]["require_bookmaker"] = True
    r3 = runner.trade_blockers(ctx, g3, dc, False)
    assert "比赛不足" in r3 and "无庄家数据" in r3 and "距开球超过" in r3
    ctx.cfg.raw["betting"]["require_bookmaker"] = False     # 模型定价：庄家价只作参考
    assert "无庄家数据" not in runner.trade_blockers(ctx, g3, dc, False)
    dc.verified_new_teams = ["Newbie"]
    assert "比赛不足" not in (runner.trade_blockers(ctx, g3, dc, True) or "")


# ---------------------------------------------------------------- 球员调整
def test_injuries_only_for_this_fixture():
    ko = pd.Timestamp("2026-12-12 15:00", tz="UTC")
    inj = pd.DataFrame([
        {"player": f"Old {k}", "type": "Missing Fixture", "team": HOME, "date": ko - pd.Timedelta(days=30 + k)}
        for k in range(12)] + [{"player": "Now Out", "type": "Missing Fixture", "team": HOME, "date": ko}])
    players = runner.news_only_players(HOME, None, None, inj, ko)
    assert [p.name for p in players] == ["Now Out"]
    assert runner.news_only_players(HOME, None, None, inj, None) == []


def test_zero_minute_fpl_players_do_not_move_lambda(tmp_path, monkeypatch):
    from engpoly.model.availability import team_lineup_adjustment

    ctx = _ctx(tmp_path, monkeypatch)
    rows = [{"team": HOME, "name": f"Kid{k}", "full_name": f"Kid {k}", "position": "MID", "minutes": 0, "status": "a",
             "chance_next": np.nan, "xg": 0.0, "xa": 0.0, "news_added": None} for k in range(8)]
    rows.append({"team": HOME, "name": "Star", "full_name": "Big Star", "position": "FWD", "minutes": 1350, "status": "a",
                 "chance_next": np.nan, "xg": 6.0, "xa": 2.0, "news_added": None})
    players = pd.DataFrame(rows)
    lineup = {HOME: {"starters": ["Big Star"], "bench": [], "fetched": pd.Timestamp.now(tz="UTC")}}
    out, team_xgi = runner.epl_players(ctx, HOME, players, {HOME: 15}, None, lineup)
    assert [p.name for p in out] == ["Star"]
    adj = team_lineup_adjustment(HOME, out, team_xgi, ctx.cfg.get("availability", {}), None)
    assert abs(adj.own_attack_log) < 1e-9


# ---------------------------------------------------------------- 结算
def test_settle_records_pnl_with_fee_and_defers_unconfirmed(tmp_path, monkeypatch):
    from tests.test_v11_trading import order

    ctx = _ctx(tmp_path, monkeypatch)
    ko = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=5)
    iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
    ctx.db.insert_rows("orders", [
        order("tk", kickoff_utc=iso(ko), created_utc=iso(ko - pd.Timedelta(hours=3)), order_kind="taker",
              fee_per_share=0.0125, status="paper_filled", filled_size=10.0, fill_checked_utc=utcnow_iso()),
        order("mk", token_id="t2", kickoff_utc=iso(ko), created_utc=iso(ko - pd.Timedelta(hours=3)),
              status="paper_expired", cancelled_utc=iso(ko)),
    ])
    monkeypatch.setattr(pm_api, "token_payout", lambda m, t: 1.0)
    monkeypatch.setattr(pm_api, "price_history", lambda tok, **kw: (_ for _ in ()).throw(RuntimeError("接口挂了")))
    out = runner.settle(ctx)
    rows = ctx.db.query("SELECT * FROM orders").set_index("order_ref")
    assert abs(rows.loc["tk", "pnl"] - 4.875) < 1e-9 and pd.isna(rows.loc["tk", "closing_price"])
    assert pd.isna(rows.loc["mk", "settled_utc"]) and len(out) == 1
    hist = pd.DataFrame({"time": [ko - pd.Timedelta(hours=1), ko + pd.Timedelta(minutes=5)], "price": [0.45, 0.52]})
    monkeypatch.setattr(pm_api, "price_history", lambda tok, **kw: hist)
    runner.settle(ctx)
    rows = ctx.db.query("SELECT * FROM orders").set_index("order_ref")
    assert rows.loc["mk", "status"] == "paper_filled" and abs(rows.loc["mk", "pnl"] - 5.0) < 1e-9
    assert rows.loc["tk", "closing_price"] == 0.45   # 之后补上的收盘价


def test_closing_price_prefers_shadow_close_and_skips_kickoff_bucket(tmp_path, monkeypatch):
    """A3：收盘价先用影子记录的盘口（价差 ≤ 4 分），再退到 pre_close；完全没有影子记录才用价格历史，
    而且不取开球那一刻的点（Sheffield United 小 2.5：19:40 = 0.855，19:45 开球那一刻 = 0.505）。"""
    ctx = _ctx(tmp_path, monkeypatch)
    ko = pd.Timestamp("2026-12-08 19:45", tz="UTC")
    hist = pd.DataFrame({"time": [ko - pd.Timedelta(minutes=10), ko - pd.Timedelta(minutes=5), ko],
                         "price": [0.855, 0.855, 0.505]})
    calls = []
    monkeypatch.setattr(runner, "_history_fn", lambda tok, a, b: calls.append(tok) or hist)
    iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")

    def rec(tok, kind, t, bid, ask):
        return {"record_id": f"{tok}-{kind}-{t}", "kind": kind, "scheme": "market", "token_id": tok,
                "created_utc": iso(t), "kickoff_utc": iso(ko), "bid": bid, "ask": ask, "match_key": "m"}

    ctx.db.insert_rows("shadow_records", [
        rec("a", "close", ko - pd.Timedelta(minutes=5), 0.82, 0.89),          # 价差 7 分：不用
        rec("a", "pre_close", ko - pd.Timedelta(minutes=29), 0.80, 0.82),     # 合格，但不是最后一条
        rec("a", "pre_close", ko - pd.Timedelta(minutes=9), 0.84, 0.87),      # 最后一条合格的 → 0.855
        rec("a", "pre_close", ko - pd.Timedelta(minutes=8), 0.70, 0.90),      # 更晚，但价差过宽
        rec("b", "close", ko - pd.Timedelta(minutes=5), 0.71, 0.98),          # 盘口太薄，没有合格的 pre_close
        rec("b", "pre_close", ko - pd.Timedelta(minutes=10), 0.66, None),
        rec("c", "close", ko - pd.Timedelta(minutes=5), 0.84, 0.86),          # 收盘记录本身合格
        rec("c", "close", ko + pd.Timedelta(minutes=1), 0.10, 0.11),          # 不早于开球：不算
    ])
    assert runner.closing_price_with_source(ctx.db, "a", ko) == (pytest.approx(0.855), "shadow_pre_close")
    assert runner.closing_price_with_source(ctx.db, "c", ko) == (pytest.approx(0.85), "shadow_close")
    assert runner.closing_price_with_source(ctx.db, "b", ko) == (None, None)
    assert calls == []                                                          # 有影子记录时不查价格历史
    assert runner.closing_price_with_source(ctx.db, "zzz", ko) == (pytest.approx(0.855), "history")
    assert calls == ["zzz"]
    assert runner._closing_price("zzz", ko) == pytest.approx(0.855)            # 取 19:40，不取 19:45 的 0.505
    monkeypatch.setattr(runner, "_history_fn", lambda tok, a, b: hist[hist["time"] >= ko])
    assert runner.closing_price_with_source(ctx.db, "zzz", ko) == (None, None)  # 只有开球那一刻的点


def test_fixtures_cache_used_when_api_fails(world, monkeypatch, caplog):
    """A6：football-data.org 第一次成功（存缓存），第二次报错 → 用 24 小时内的缓存，比赛仍是 matched、开球时间仍算赛程核实。"""
    ctx, state, kickoff = world
    monkeypatch.setattr(runner, "upcoming_fixtures", _REAL_UPCOMING)
    monkeypatch.setenv("FOOTBALL_DATA_ORG_TOKEN", "FAKE-TOKEN")
    calls = []

    class FakeFdo:
        def __init__(self, token, resolver=None):
            assert token == "FAKE-TOKEN"

        def upcoming(self, competition, days=7):
            calls.append((competition, days))
            if len(calls) > 1:
                raise ConnectionError("football-data.org 挂了")
            return pd.DataFrame([{"fdorg_id": 1, "kickoff_utc": kickoff, "status": "TIMED", "matchday": 20,
                                  "home": HOME, "away": AWAY, "referee": "Ref A", "hg": None, "ag": None}])

    monkeypatch.setattr(runner, "FootballDataOrg", FakeFdo)
    g1 = runner.discover(ctx, "ELC", 72)
    assert g1 and g1[0].fixture_status == "matched" and g1[0].kickoff_source == "fixtures"
    assert (ctx.cache_dir / "fixtures_ELC.json").exists()
    with caplog.at_level("WARNING"):
        g2 = runner.discover(ctx, "ELC", 72)
    assert len(calls) == 2 and "赛程缓存" in caplog.text
    assert g2[0].fixture_status == "matched" and g2[0].kickoff_source == "fixtures"
    assert g2[0].kickoff_utc == g1[0].kickoff_utc and g2[0].referee == g1[0].referee == "Ref A"
    cached = runner._load_fixtures_cache(ctx, "ELC", 5)
    assert list(cached.columns) == ["fdorg_id", "kickoff_utc", "status", "matchday", "home", "away", "referee", "hg", "ag"]
    assert str(cached["kickoff_utc"].dt.tz) == "UTC" and int(cached["fdorg_id"].iloc[0]) == 1
    # 缓存超过 24 小时：不用（回到原来的行为：英冠没有赛程）
    import json as _json
    p = ctx.cache_dir / "fixtures_ELC.json"
    d = _json.loads(p.read_text(encoding="utf-8"))
    d["saved_utc"] = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=25)).strftime("%Y-%m-%dT%H:%M:%SZ")
    p.write_text(_json.dumps(d), encoding="utf-8")
    g3 = runner.discover(ctx, "ELC", 72)
    assert g3[0].fixture_status == "missing"


def test_last_match_dates_cached_and_warns(tmp_path, monkeypatch, caplog):
    """A6：休息天数用的最近赛果在 ctx 上缓存 30 分钟；取不到时记 WARNING，不缓存。"""
    ctx = _ctx(tmp_path, monkeypatch)
    monkeypatch.setenv("FOOTBALL_DATA_ORG_TOKEN", "FAKE-TOKEN")
    calls = []
    fail = {"CL": False}

    class FakeFdo:
        def __init__(self, token, resolver=None):
            pass

        def matches(self, comp, date_from=None, date_to=None, status=None):
            calls.append(comp)
            if fail.get(comp):
                raise ConnectionError("down")
            return pd.DataFrame([{"home": HOME if comp == "ELC" else "X", "away": AWAY,
                                  "kickoff_utc": pd.Timestamp("2026-12-10 19:45", tz="UTC")}])

    monkeypatch.setattr(runner, "FootballDataOrg", FakeFdo)
    a = runner.last_match_dates(ctx)
    b = runner.last_match_dates(ctx)
    assert a == b and HOME in a and calls == ["PL", "ELC", "CL"]          # 第二次走缓存
    ctx2 = _ctx(tmp_path / "b", monkeypatch)
    monkeypatch.setenv("FOOTBALL_DATA_ORG_TOKEN", "FAKE-TOKEN")
    fail["CL"] = True
    with caplog.at_level("WARNING"):
        c = runner.last_match_dates(ctx2)
    assert HOME in c and "最近赛果读取失败（CL）" in caplog.text
    runner.last_match_dates(ctx2)
    assert calls.count("CL") == 3                                          # 不完整的结果不缓存，下次重试


# ---------------------------------------------------------------- doctor
def test_doctor_offline_and_detects_problems(tmp_path, monkeypatch):
    from engpoly import doctor
    from engpoly.utils import http

    ctx = _ctx(tmp_path, monkeypatch)
    monkeypatch.setenv("ODDS_API_KEY", "SECRET-ODDS-123")

    def no_net(*a, **k):
        raise ConnectionError("network down SECRET-ODDS-123")

    monkeypatch.setattr(http, "request", no_net)
    monkeypatch.setattr(doctor, "download_season", no_net)
    monkeypatch.setattr(runner, "check_keys", lambda c: [{"服务": "The Odds API", "状态": "失败", "说明": "x"}])
    rows, out = doctor.run_doctor(ctx)
    assert any(r["结果"] == "失败" for r in rows) and out.exists()
    blob = "".join(p.read_text(encoding="utf-8") for p in out.iterdir())
    assert "SECRET-ODDS-123" not in blob and "SECRET-ODDS-123" not in json.dumps(rows, ensure_ascii=False)
    # 假事件：一个解析不了的队名、一个映射不了的盘口
    kickoff = (pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=20)).strftime("%Y-%m-%d %H:%M:%S+00")
    fair = summary(dc_matrix(1.4, 1.1, -0.05, 15))
    events, _ = _fake_event("Mystery Town", AWAY, kickoff, fair)
    for e in events:
        e["slug"] = e["slug"].replace("epl-", "elc-")
    events[1]["markets"].append({"id": "999", "question": "Weird", "groupItemTitle": "??", "sportsMarketType": "totals",
                                 "outcomes": json.dumps(["Higher", "Lower"]), "clobTokenIds": json.dumps(["a", "b"]),
                                 "line": 2.5, "gameStartTime": kickoff})
    monkeypatch.setattr(pm_api, "list_events", lambda tag, **kw: events)
    monkeypatch.setattr(pm_api, "list_closed_events_recent", lambda tag, since, **kw: [])
    rows, _ = doctor.run_doctor(ctx)
    text = json.dumps(rows, ensure_ascii=False)
    assert "Mystery Town" in text and "未映射盘口" in text


# ---------------------------------------------------------------- live-check
def test_live_check_with_fake_sdk(tmp_path, monkeypatch):
    from tests.test_v11_trading import FakeClient

    ctx = _ctx(tmp_path, monkeypatch)
    fc = FakeClient()
    monkeypatch.setattr(Executor, "_live_client", lambda self: fc)
    monkeypatch.setattr(runner, "_pick_check_tokens", lambda c: [
        {"token": "t1", "desc": "普通", "condition_id": "c1", "neg_risk": False},
        {"token": "t2", "desc": "胜平负", "condition_id": "c2", "neg_risk": True}])
    monkeypatch.setattr(pm_api, "fetch_books", lambda ids: {i: pm_api.Book(i, [(0.40, 100)], [(0.42, 100)]) for i in ids})
    steps = runner.live_check(ctx)
    assert steps[-1]["步骤"] == "读取并解析持仓" and steps[-1]["结果"] == "失败"   # 没有持仓：无法核对字段
    fc.positions = {"t-held": 5.0}
    steps = runner.live_check(ctx)
    assert all(s["结果"] == "通过" for s in steps), steps
    assert [c for c in fc.calls if c[0] == "place"][0][2] == "0.01"
    assert ctx.db.query("SELECT ok FROM live_checks").iloc[-1, 0] == 1
    # 只测了一种代币：不算通过
    monkeypatch.setattr(runner, "_pick_check_tokens", lambda c: [
        {"token": "t1", "desc": "普通", "condition_id": "c1", "neg_risk": False}])
    steps = runner.live_check(ctx)
    cover = [x for x in steps if x["步骤"].startswith("覆盖普通代币")]
    assert cover and cover[0]["结果"] == "失败" and ctx.db.query("SELECT ok FROM live_checks").iloc[-1, 0] == 0


# ---------------------------------------------------------------- 计划第 5 节与其余验收
def test_calibration_is_loaded_per_league(world, monkeypatch):
    from engpoly.model.calibration import IsotonicCalibrator

    ctx, state, _ = world
    seen = []
    orig = IsotonicCalibrator.load
    monkeypatch.setattr(IsotonicCalibrator, "load", classmethod(lambda cls, p: (seen.append(str(p)), orig(p))[1]))
    runner.scan(ctx, hours=72)
    assert seen and all(x.endswith("calibration_ELC.json") for x in seen)


def test_cancel_waits_for_lock_and_league_error_cancels(world, monkeypatch):
    import threading

    ctx, state, _ = world
    runner.scan(ctx, hours=72, mode="paper", bet=True)
    n_open = int((_orders(ctx)["status"] == "paper_open").sum())
    lock = FileLock(ctx.cfg.data_dir / "trade.lock")
    assert lock.acquire()
    threading.Timer(0.6, lock.release).start()
    res = runner.cancel_orders(ctx, "paper", minutes=24 * 60)       # 等锁，然后撤掉全部（24 小时内开球）
    assert res.get("cancelled") == n_open
    runner.scan(ctx, hours=72, mode="paper", bet=True)               # 重新挂上
    assert (_orders(ctx)["status"] == "paper_open").sum() > 0
    monkeypatch.setattr(pm_api, "fetch_books", lambda ids: (_ for _ in ()).throw(RuntimeError("CLOB 挂了")))
    runner.scan(ctx, hours=72, mode="paper", bet=True)
    assert (_orders(ctx)["status"] == "paper_open").sum() == 0      # 联赛级出错：该联赛挂单全部撤掉


def test_live_scan_places_when_gate_passes(world, monkeypatch):
    from tests.test_v11_trading import FakeClient, order

    ctx, state, _ = world
    ctx.cfg.raw["betting"]["live_gate"] = {"enabled": True, "min_bets": 4, "min_clv_lower": 0.0}
    rows = [order(f"p{k}", match_key=f"m{k}", token_id=f"x{k}", status="paper_filled", filled_size=10.0,
                  fill_checked_utc=utcnow_iso(), settled_utc=utcnow_iso(), closing_price=0.55 + 0.01 * k, pnl=1.0,
                  fill_rule="trade")
            for k in range(6)]
    ctx.db.insert_rows("orders", rows)
    ctx.db.insert_rows("live_checks", [{"created_utc": utcnow_iso(), "ok": 1, "details": []}])
    assert runner.live_gate_status(ctx)["ok"]
    fc = FakeClient()
    monkeypatch.setattr(Executor, "_live_client", lambda self: fc)
    runner.scan(ctx, hours=72, mode="live", bet=True)
    live = ctx.db.query("SELECT * FROM orders WHERE mode='live'")
    assert len([c for c in fc.calls if c[0] == "place"]) == len(live) > 0
    assert set(live["status"]) == {"live_open"}
    runner.scan(ctx, hours=72, mode="live", bet=True)                # 重复扫描：不再加单
    assert len(ctx.db.query("SELECT * FROM orders WHERE mode='live'")) == len(live)


def test_chain_scan_cancel_settle_perf(world, monkeypatch):
    from engpoly.reports.perf import load_bets, perf_report

    ctx, state, kickoff = world
    runner.scan(ctx, hours=72, mode="paper", bet=True)
    placed = _orders(ctx)
    assert len(placed) > 0
    # “时间过去”：把开球改到 5 小时前、下单改到 8 小时前
    ko = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=5)
    iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
    ctx.db.execute("UPDATE orders SET kickoff_utc=?, created_utc=?", (ko.isoformat(), iso(ko - pd.Timedelta(hours=3))))
    # 开球前一小时价格跌穿所有挂单价 → 挂单成交；收盘价取开球前最后一个点
    state["hist"] = lambda tok: pd.DataFrame({"time": [ko - pd.Timedelta(hours=1), ko - pd.Timedelta(minutes=10),
                                                      ko + pd.Timedelta(minutes=30)], "price": [0.01, 0.6, 0.7]})
    res = runner.cancel_orders(ctx, "paper")
    assert res["cancelled"] == int((placed["status"] == "paper_open").sum())
    monkeypatch.setattr(pm_api, "token_payout", lambda m, t: 1.0 if int(t) % 2 else 0.0)
    out = runner.settle(ctx)
    rows = _orders(ctx)
    assert rows["settled_utc"].notna().all() and len(out) == len(rows)
    filled = rows[rows["filled_size"] > 0]
    exp_pnl = sum(r["filled_size"] * ((1.0 if int(r["token_id"]) % 2 else 0.0) - r["price"] - (r["fee_per_share"] or 0))
                  for _, r in filled.iterrows())
    assert abs(rows["pnl"].sum() - exp_pnl) < 1e-6 and (filled["closing_price"] == 0.6).all()
    bets = load_bets(ctx.db, "paper", fill_rule="through")
    assert len(bets) == filled.groupby(["match_key", "token_id"]).ngroups
    assert load_bets(ctx.db, "paper").empty                 # 默认只统计成交记录规则（trade）的单
    text, path = perf_report(ctx.db, "paper", ctx.cfg.report_dir, "t", fill_rule="through")
    assert path.exists() and "按盘口" in text and "成交率" in text


def test_settle_marks_stuck_live_orders_unresolved_only_after_reconcile(tmp_path, monkeypatch):
    from tests.test_v11_trading import FakeClient, order

    ctx = _ctx(tmp_path, monkeypatch)
    ko = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=5)
    old = (ko - pd.Timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    ctx.db.insert_rows("orders", [order("s", mode="live", status="live_error", kickoff_utc=ko.isoformat(),
                                        created_utc=old, price=0.4, size=10.0)])
    monkeypatch.setattr(pm_api, "token_payout", lambda m, t: 0.0)
    monkeypatch.setattr(pm_api, "price_history", lambda tok, **kw: pd.DataFrame({"time": [], "price": []}))
    # SDK 不可用：本轮没对账，不能标未决
    monkeypatch.setattr(Executor, "_live_client", lambda self: (_ for _ in ()).throw(RuntimeError("no sdk")))
    runner.settle(ctx)
    row = ctx.db.query("SELECT * FROM orders").iloc[0]
    assert row["status"] == "live_error" and pd.isna(row["settled_utc"])
    # 对账跑完但仍无法排除（同一代币有不认识的挂单）→ 标未决，输了按全额亏
    fc = FakeClient()
    fc.orders["M"] = dict(id="M", asset_id="t1", price=0.2, original_size=99.0, size_matched=0, status="LIVE",
                          created_at=pd.Timestamp.now(tz="UTC"))
    monkeypatch.setattr(Executor, "_live_client", lambda self: fc)
    runner.settle(ctx)
    row = ctx.db.query("SELECT * FROM orders").iloc[0]
    assert row["status"] == "live_unresolved" and abs(row["pnl"] + 4.0) < 1e-9
    assert ledger.open_exposure(ledger.load_orders(ctx.db, "live")) == 0.0


def test_settle_closes_live_open_orders(tmp_path, monkeypatch):
    from tests.test_v11_trading import FakeClient, order

    ctx = _ctx(tmp_path, monkeypatch)
    fc = FakeClient()
    monkeypatch.setattr(Executor, "_live_client", lambda self: fc)
    ko = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=5)
    fc.orders["E9"] = dict(id="E9", asset_id="t1", price=0.5, original_size=10.0, size_matched=4.0, status="CANCELED",
                           created_at=ko)
    ctx.db.insert_rows("orders", [order("o", mode="live", status="live_open", exchange_order_id="E9",
                                        kickoff_utc=ko.isoformat())])
    monkeypatch.setattr(pm_api, "token_payout", lambda m, t: 1.0)
    monkeypatch.setattr(pm_api, "price_history", lambda tok, **kw: pd.DataFrame({"time": [], "price": []}))
    runner.settle(ctx)
    row = ctx.db.query("SELECT * FROM orders").iloc[0]
    assert row["status"] in ("live_cancelled", "live_expired") and row["filled_size"] == 4.0
    assert abs(row["pnl"] - 2.0) < 1e-9
    from engpoly.betting.risk import RiskManager
    st = RiskManager(ctx.db, {"live_bankroll": 1000}, "live", wallet_balance=100.0).state()
    assert st.cash == 100.0     # 已结算的单不再占用挂单额度


def test_load_models_refits_old_model_without_team_counts(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path, monkeypatch)
    dc = DCParams(league="ELC", mu=0.3, home_adv=0.2, attack={HOME: 0.1}, defence={HOME: 0.1}, rho=-0.05,
                  ref_date=str(pd.Timestamp.now().date()), half_life_days=240, goals_weight=0.4, ridge=3, n_matches=100)
    dc.to_json(ctx.models_dir / "ELC_dc.json")
    d = json.loads((ctx.models_dir / "ELC_dc.json").read_text())
    d.pop("team_matches")
    (ctx.models_dir / "ELC_dc.json").write_text(json.dumps(d))
    (ctx.models_dir / "ELC_cards.json").write_text("{}")
    called = []
    monkeypatch.setattr(runner, "fit_models", lambda c, lg: called.append(lg) or ("dc", "cards"))
    assert runner.load_models(ctx, "ELC") == ("dc", "cards") and called == ["ELC"]
