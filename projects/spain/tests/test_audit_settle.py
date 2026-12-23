"""2026-12-14 审核修复：挂单按成交记录判成交（P0-4）、v2 价格历史（P0-4 / P0-5）、回测历史更新（P0-5）、
结算核对和改期（P1-6）、盘口快照的收盘价和 CLV（P1-10）、旧单补算新口径。全部离线。"""
import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from lpoly.betting.decide import evaluate
from lpoly.betting.review import bet_stats, paid_share
from lpoly.model.markets import Outcome
from lpoly.model.score_matrix import score_matrix
from lpoly.pipeline import Pipeline
from lpoly.poly.clob import Clob
from lpoly.poly.mapping import PMOutcome
from lpoly.storage import now_iso
from tests.test_parsers import FakeHttp, Resp
from tests.test_pipeline_offline import make_cfg

UTC = timezone.utc


def _pl(tmp_path):
    pl = Pipeline(make_cfg(tmp_path))
    pl._event_now = lambda div, eid: None
    pl._final_score = lambda div, home, away, ko: (2.0, 0.0)          # 主队 2:0
    pl.clob.price_history = lambda tok, s, e, bucket_seconds=300, ttl=600: [(s + 600, 0.55)]
    pl.clob.resolution_price = lambda tok, s, e: None
    pl.gamma.market_by_token = lambda tok: None          # 旧单补算新口径时不去查真实的 Gamma（保持离线）
    return pl


def _bet(pl, *, maker=1, price=0.50, shares=20.0, status="pending", cid="0xc", queue=0.0, hours_ago=5,
         outcome=None, strategy="s1214", **extra):
    ko = datetime.now(UTC) - timedelta(hours=hours_ago)
    row = {"created": (ko - timedelta(hours=24)).isoformat(timespec="seconds"), "mode": "paper",
           "match_key": f"{ko:%Y-%m-%d}|Real Betis|Sevilla", "div": "SP1", "kickoff": ko.isoformat(timespec="seconds"),
           "home": "Real Betis", "away": "Sevilla", "market": "moneyline", "token_id": "tokY",
           "outcome": json.dumps(outcome or {"kind": "home", "team": None, "line": None, "x": None, "y": None, "negate": False}),
           "label": "Real Betis 胜", "model_q": 0.56, "price": price, "eff_price": price, "shares": shares,
           "stake": round(shares * price, 2), "fee": 0.0, "maker": maker, "status": status, "notes": "",
           "strategy": strategy, "condition_id": cid, "opp_token_id": "tokN", "queue_ahead": queue,
           "min_size": 5.0, "shares_ordered": shares, **extra}
    return pl.store.insert("bets", row)


def _trades(*rows):
    return lambda cid, s, e: [(s + 100 + i, tok, side, p, sz) for i, (tok, side, p, sz) in enumerate(rows)]


def test_settle_pending_filled_by_trades(tmp_path):
    pl = _pl(tmp_path)
    bid = _bet(pl, queue=5.0)
    pl.clob.trades = _trades(("tokY", "SELL", 0.49, 15.0), ("tokN", "BUY", 0.52, 12.0), ("tokY", "SELL", 0.55, 99.0))
    pl.settle()
    b = pl.store.query("SELECT * FROM bets WHERE id=?", (bid,))[0]
    # 能吃到本单的：卖 0.49 的 15 股 + 买对面 ≥ 0.50 的 12 股 = 27，扣掉排在前面的 5 股 = 22 ≥ 20 → 全部成交
    assert b["status"] == "won" and b["fill_rule"] == "trades_v2" and b["shares"] == 20.0
    assert b["pnl"] == pytest.approx(20 * 0.5)


def test_settle_pending_partial_fill(tmp_path):
    pl = _pl(tmp_path)
    bid = _bet(pl)
    pl.clob.trades = _trades(("tokY", "SELL", 0.50, 8.0))
    pl.settle()
    b = pl.store.query("SELECT * FROM bets WHERE id=?", (bid,))[0]
    assert b["status"] == "won" and b["shares"] == 8.0 and b["stake"] == pytest.approx(4.0)
    assert "部分成交 8.00/20.00" in b["notes"] and b["shares_ordered"] == 20.0


def test_settle_pending_no_trades_is_unfilled(tmp_path):
    pl = _pl(tmp_path)
    bid = _bet(pl)
    pl.clob.trades = _trades(("tokY", "BUY", 0.45, 100.0), ("tokY", "SELL", 0.51, 100.0))   # 没有能吃到 0.50 买单的
    pl.settle()
    b = pl.store.query("SELECT * FROM bets WHERE id=?", (bid,))[0]
    assert b["status"] == "unfilled" and b["pnl"] == 0 and b["fill_rule"] == "trades_v2"


def test_settle_pending_trades_unavailable_stays_pending(tmp_path):
    pl = _pl(tmp_path)
    bid = _bet(pl)
    pl.clob.trades = lambda cid, s, e: None
    pl.settle()
    assert pl.store.query("SELECT status FROM bets WHERE id=?", (bid,))[0]["status"] == "pending"
    old = _bet(pl, hours_ago=24 * 4)                                   # 开球 3 天以后仍取不到 → 退回旧规则
    pl.settle()
    b = pl.store.query("SELECT * FROM bets WHERE id=?", (old,))[0]
    assert b["status"] == "unfilled" and b["fill_rule"] == "mid_touch_v1"      # 中间价 0.55 没跌到 0.50


def test_old_bets_without_condition_id_use_old_rule(tmp_path):
    pl = _pl(tmp_path)
    bid = _bet(pl, cid=None, price=0.56)
    pl.clob.trades = lambda cid, s, e: pytest.fail("旧单不该查成交记录")
    pl.settle()
    b = pl.store.query("SELECT * FROM bets WHERE id=?", (bid,))[0]
    assert b["status"] == "won" and b["fill_rule"] == "mid_touch_v1"          # 中间价 0.55 ≤ 0.56


def test_backfill_fill_v2_only_writes_new_columns(tmp_path):
    """旧挂单按成交记录补算新口径：只写 status_v2 / pnl_v2 / fill_shares_v2，原来的 status / pnl 不动。"""
    pl = _pl(tmp_path)
    won = _bet(pl, status="won", cid=None, queue=None, price=0.5, shares=20.0, hg=2.0, ag=0.0, pnl=10.0,
               strategy="s1208")
    lost = _bet(pl, status="lost", cid=None, queue=None, price=0.5, shares=20.0, hg=2.0, ag=0.0, pnl=-10.0,
                strategy="s1208", outcome={"kind": "away", "team": None, "line": None, "x": None, "y": None, "negate": False})
    taker = _bet(pl, status="won", maker=0, cid=None, price=0.5, shares=10.0, hg=2.0, ag=0.0, pnl=5.0, strategy="s1208")
    pl.gamma.market_by_token = lambda tok: {"conditionId": "0xc", "clobTokenIds": '["tokY", "tokN"]'}
    pl.clob.trades = _trades(("tokY", "SELL", 0.5, 12.0))
    before = {r["id"]: (r["status"], r["pnl"]) for r in pl.store.query("SELECT * FROM bets")}
    assert pl.backfill_fill_v2() == 3
    rows = {r["id"]: r for r in pl.store.query("SELECT * FROM bets")}
    assert {i: (r["status"], r["pnl"]) for i, r in rows.items()} == before
    assert rows[won]["status_v2"] == "won" and rows[won]["fill_shares_v2"] == 12.0 and rows[won]["pnl_v2"] == pytest.approx(6.0)
    assert rows[lost]["status_v2"] == "lost" and rows[lost]["pnl_v2"] == pytest.approx(-6.0)
    assert "偏乐观" in rows[won]["fill_v2_note"] and rows[taker]["status_v2"] == "won" and rows[taker]["pnl_v2"] == 5.0
    t = pl.fill_basis_table(None, "s1208")
    assert list(t["口径"]) == ["现在的记录", "按成交记录", "假设挂单全部按挂单价成交"]
    assert t.loc[1, "盈亏USDC"] == pytest.approx(5.0)          # 6 − 6 + 5


def test_price_history_v2_drops_tail_point():
    data = {"data": [{"timestamp": 1000, "price": 0.50, "resolution_seconds": 300},
                     {"timestamp": 1300, "price": 0.52, "resolution_seconds": 300},
                     {"timestamp": 1499, "price": 0.52, "resolution_seconds": 0},
                     {"timestamp": 1500, "price": 1.0, "resolution_seconds": 0}],
            "pagination": {"limit": 10000, "offset": 0, "has_more": False, "next_cursor": None}}
    c = Clob(FakeHttp([("v2/prices-history", Resp(data))]))
    assert c.price_history("t", 900, 1500) == [(1000, 0.50), (1300, 0.52)]
    assert c.resolution_price("t", 900, 1500) == 1.0
    old = Clob(FakeHttp([("v2/prices-history", Resp({"history": [{"t": 1000, "p": 0.4}, {"t": 1498, "p": 1.0}]}))]))
    assert old.price_history("t", 900, 1500) == [(1000, 0.4)]          # 旧格式：仍按“结束前 60 秒”去掉


def test_price_history_follows_pagination():
    pages = {"0": {"data": [{"timestamp": 1000, "price": 0.5, "resolution_seconds": 300}],
                   "pagination": {"has_more": True, "next_cursor": "abc"}},
             "abc": {"data": [{"timestamp": 1300, "price": 0.6, "resolution_seconds": 300}],
                     "pagination": {"has_more": False}}}
    c = Clob(FakeHttp([("v2/prices-history", lambda p: Resp(pages[p.get("cursor", "0")]))]))
    assert c.price_history("t", 900, 2000) == [(1000, 0.5), (1300, 0.6)]


def test_trades_paginates_and_filters_window():
    pages = {None: {"data": [{"timestamp": 3000, "token_id": "a", "side": "BUY", "price": 0.5, "size": 1},
                             {"timestamp": 1500, "token_id": "a", "side": "SELL", "price": 0.4, "size": 2}],
                    "pagination": {"has_more": True, "next_cursor": "n1"}},
             "n1": {"data": [{"timestamp": 1200, "token_id": "b", "side": "BUY", "price": 0.6, "size": 3},
                             {"timestamp": 500, "token_id": "a", "side": "SELL", "price": 0.4, "size": 4}],
                    "pagination": {"has_more": True, "next_cursor": "n2"}}}
    http = FakeHttp([("v2/trades", lambda p: Resp(pages[p.get("cursor")]))])
    tr = Clob(http).trades("0xc", 1000, 2000)
    assert tr == [(1200, "b", "BUY", 0.6, 3.0), (1500, "a", "SELL", 0.4, 2.0)]
    assert all("offset" not in (p or {}) for _, p in http.calls)          # 早于窗口的那一页之后就不再翻
    assert Clob(FakeHttp([])).trades("0xc", 1000, 2000) is None


def test_maker_note_join_vs_below():
    from lpoly.poly.fees import round_to_tick
    M = score_matrix(2.5, 0.6, -0.05)
    o = Outcome("home")
    q = o.prob(M)

    def pmo(tok):
        return PMOutcome(token_id=tok, outcome=o, market_type="moneyline", question="q", outcome_name="Yes", market_id="m",
                         tick=0.01, min_size=5, fee_rate=0.05, fee_exponent=1.0, best_ask=None, best_bid=None,
                         accepting=True, neg_risk=False, first=True, condition_id="0xc", opp_token_id="n")
    cfg = {"markets": ["moneyline"], "min_ev": 0.04, "min_edge_pts": 0.025, "min_price": 0.05, "max_price": 0.95,
           "prefer_maker": True, "maker_offset": 0.05, "max_spread": 0.5, "taker_window_minutes": 120}
    limit = round_to_tick(q / 1.04 - 0.05, 0.01, down=True)
    match = {"match_key": "k", "div": "SP1", "kickoff": "2099-01-01T00:00:00+00:00", "home": "A", "away": "B"}
    notes = {}
    for name, bid in (("join", limit), ("below", limit + 0.02), ("inside", limit - 0.03)):
        books = {"t": {"asks": [(round(limit + 0.04, 2), 100)], "bids": [(round(bid, 2), 40.0), (round(bid - 0.01, 2), 30.0)]}}
        c, _ = evaluate(match, M, [pmo("t")], books, cfg, minutes_to_kickoff=24 * 60)
        notes[name] = (c[0].notes, c[0].queue_ahead) if c and c[0].maker else None
    assert notes["join"] == ("排在最优买价（排队）", 40.0)
    assert notes["below"][0] == "低于最优买价，成交机会较低" and notes["below"][1] == 70.0
    assert notes["inside"] == ("", 0.0)


def test_settle_follows_rescheduled_kickoff(tmp_path):
    pl = _pl(tmp_path)
    bid = _bet(pl, status="open", maker=0, event_id="401")
    new_ko = pd.Timestamp(datetime.now(UTC) + timedelta(days=3))
    pl._event_now = lambda div, eid: {"kickoff": new_ko, "completed": False, "state": "pre", "home": "Real Betis",
                                      "away": "Sevilla", "hg": None, "ag": None}
    pl.settle()
    b = pl.store.query("SELECT * FROM bets WHERE id=?", (bid,))[0]
    assert b["status"] == "open" and b["kickoff_actual"].startswith(new_ko.strftime("%Y-%m-%dT%H:%M"))
    assert "比赛改期" in b["settle_note"] and b["kickoff"] != b["kickoff_actual"]      # 原来的 kickoff 不改


def _closed(prices):
    """Gamma 上一个已关闭的市场：tokY、tokN 各付多少。"""
    return [{"closed": True, "clobTokenIds": '["tokY", "tokN"]', "outcomePrices": json.dumps(prices)}]


def test_settle_without_result_waits_for_polymarket(tmp_path):
    """没踢成的比赛：Polymarket 没结算就一直开着，不作废。"""
    pl = _pl(tmp_path)
    pl._final_score = lambda *a: None
    pl.espn.last_error = None
    asked = []
    pl.http.get_json = lambda url, params=None, **kw: asked.append(params) or []
    recent = _bet(pl, status="open", maker=0, hours_ago=10)
    old = _bet(pl, status="open", maker=0, hours_ago=80)
    pl.settle()
    rows = {r["id"]: r for r in pl.store.query("SELECT * FROM bets")}
    assert rows[recent]["status"] == rows[old]["status"] == "open"
    assert asked == [{"clob_token_ids": "tokY", "closed": "true"}]       # 只问超过 72 小时的那一笔


def test_settle_without_result_pays_what_polymarket_paid(tmp_path):
    """比赛取消，Polymarket 按 50-50 结算：0.60 买的亏 0.10 一股，0.40 买的赚 0.10 一股。"""
    pl = _pl(tmp_path)
    pl._final_score = lambda *a: None
    pl.espn.last_error = None
    pl.http.get_json = lambda url, params=None, **kw: _closed(["0.5", "0.5"])
    dear = _bet(pl, status="open", maker=0, hours_ago=80, price=0.60)
    cheap = _bet(pl, status="open", maker=0, hours_ago=80, price=0.40)
    out = pl.settle()
    rows = {r["id"]: r for r in pl.store.query("SELECT * FROM bets")}
    assert rows[dear]["status"] == "lost" and rows[dear]["pnl"] == pytest.approx(-2.0)
    assert rows[cheap]["status"] == "won" and rows[cheap]["pnl"] == pytest.approx(2.0)
    assert out["settled"] == 2 and rows[dear]["hg"] is None and "0.5" in rows[dear]["settle_note"]
    pl.clob.resolution_price = lambda tok, s, e: 0.5
    assert pl._check_resolutions() == []                                # 本来就是按它结算的，不算不一致


def test_cancelled_matches_count_as_half_in_every_table(tmp_path):
    """三笔取消的注（0.60、0.40、0.50 买入，每股付 0.5）：平均每注 +2.8%，以前按赢 / 输算成 −16.7%。"""
    pl = _pl(tmp_path)
    pl._final_score = lambda *a: None
    pl.espn.last_error = None
    pl.http.get_json = lambda url, params=None, **kw: _closed(["0.5", "0.5"])
    for price in (0.60, 0.40, 0.50):
        _bet(pl, status="open", maker=0, hours_ago=80, price=price)
    pl.settle()
    assert {r["pays"] for r in pl.store.query("SELECT pays FROM bets")} == {0.5}
    c = pl.shadow_eval().set_index("组").loc["C. 实际记录的注单（按成交记录口径）"]
    assert c["每注收益"] == "+2.8%" and c["命中-价格"].startswith("+0.0")
    assert "= +0.0 ±" in pl.evidence_summary()[0]
    assert bet_stats(pl._settled_bets())["命中率"].iloc[0] == "50%"
    assert set(pl.fill_basis_table()["命中率"]) == {"50%"}


def test_old_bets_without_the_column_count_by_status(tmp_path):
    pl = _pl(tmp_path)
    _bet(pl, status="won", maker=0, pnl=10.0)
    _bet(pl, status="lost", maker=0, pnl=-10.0)
    bets = pl._settled_bets()
    assert dict(zip(bets["status"], paid_share(bets))) == {"won": 1.0, "lost": 0.0}


def test_settle_says_when_polymarket_could_not_be_read(tmp_path):
    pl = _pl(tmp_path)
    pl._final_score = lambda *a: None
    pl.espn.last_error = None

    def down(url, params=None, **kw):
        raise ConnectionError("gamma down")

    pl.http.get_json = down
    bid = _bet(pl, status="open", maker=0, hours_ago=80)
    notes = pl.settle()["notes"]
    assert any("下次再试" in n and "gamma down" in n for n in notes) and not any("还没结算" in n for n in notes)
    assert pl.store.query("SELECT status FROM bets WHERE id=?", (bid,))[0]["status"] == "open"


def test_settle_without_result_waits_when_espn_is_down(tmp_path):
    pl = _pl(tmp_path)
    pl._final_score = lambda *a: None
    pl.espn.last_error = "ESPN down"                                    # 接口失败时不能当成“没有赛果”
    pl.http.get_json = lambda url, params=None, **kw: _closed(["1", "0"])
    bid = _bet(pl, status="open", maker=0, hours_ago=90)
    pl.settle()
    assert pl.store.query("SELECT status FROM bets WHERE id=?", (bid,))[0]["status"] == "open"


def test_settle_flags_resolution_mismatch(tmp_path):
    pl = _pl(tmp_path)
    ok = _bet(pl, status="open", maker=0)
    bad = _bet(pl, status="open", maker=0)
    pl.clob.resolution_price = lambda tok, s, e: 1.0
    pl.store.execute("UPDATE bets SET token_id='tokBad' WHERE id=?", (bad,))
    pl.clob.resolution_price = lambda tok, s, e: 0.0 if tok == "tokBad" else 1.0
    out = pl.settle()
    rows = {r["id"]: r for r in pl.store.query("SELECT * FROM bets")}
    assert rows[ok]["settle_mismatch"] == 0 and rows[bad]["settle_mismatch"] == 1
    assert any("结算不一致" in m for m in out["settle_mismatch"])
    assert len(pl._settled_bets()) == 1 and len(pl.mismatch_bets()) == 1       # 不一致的不混进统计


def test_update_history_skips_tokens_without_prices(tmp_path):
    from lpoly.poly import history as H
    ko = pd.Timestamp("2026-12-01 20:00", tz="UTC")
    mk = pd.DataFrame([{"div": "SP1", "slug": "lal-a-b-2026-12-01", "home": "A", "away": "B", "kickoff": ko,
                        "market_id": str(i), "family": "btts", "token": f"t{i}", "outcome": "{}", "label": "x",
                        "line": None, "volume": 1.0, "fee_rate": 0.05} for i in range(3)])
    orig = H.closed_markets
    H.closed_markets = lambda gamma: mk
    try:
        class C:
            data_base = "https://data-api.polymarket.com"
            http = FakeHttp([])

            def price_history(self, tok, s, e, bucket_seconds=300, ttl=600):
                return [] if tok == "t2" else [(e - 25 * 3600, 0.4), (e - 3600 * 2, 0.45), (e - 600, 0.47)]
        path = tmp_path / "h.pkl"
        out = H.update_history(None, C(), path)
        assert sorted(out["token"]) == ["t0", "t1"] and out.attrs["n_missing"] == 1 and out.attrs["n_new"] == 3
        assert out["p_close"].notna().all() and out["min_after_24h"].notna().all()

        class C2(C):
            def price_history(self, tok, s, e, bucket_seconds=300, ttl=600):
                return [(e - 25 * 3600, 0.4)]
        out2 = H.update_history(None, C2(), path)                     # 下次只重取没价格的 t2
        assert sorted(out2["token"]) == ["t0", "t1", "t2"] and out2.attrs["n_new"] == 1
        old = pd.read_pickle(path)
        old.loc[old["token"] == "t0", ["p_24h", "p_3h", "p_1h"]] = float("nan")
        old.loc[old["token"] == "t0", "n_pts"] = 0
        old.to_pickle(path)
        out3 = H.update_history(None, C2(), path)                     # 已有行里没价格的也重取
        assert out3.attrs["n_new"] == 1 and out3.loc[out3["token"] == "t0", "n_pts"].iloc[0] == 1
    finally:
        H.closed_markets = orig


def test_closed_markets_uses_base_slug():
    from lpoly.poly import history as H
    from lpoly.poly.gamma import Gamma
    from lpoly.teams import TeamRegistry
    evs = json.loads((__import__("pathlib").Path(__file__).parent / "fixtures" / "gamma_es2_rm_bur_events.json").read_text())
    fake = FakeHttp([("/sports", Resp([{"sport": "es2", "series": "10245"}])), ('"series_id": 10245', Resp({"events": evs}))])
    g = Gamma(fake, TeamRegistry())
    df = H.closed_markets(g, divs=("SP2",), pages=1)
    assert set(df["slug"]) == {"es2-rm-bur-2026-12-13"} and df["token"].is_unique
    fams = set(df["family"])
    assert {"moneyline", "totals", "btts", "spreads", "team_totals"} <= fams
    assert df["line"].notna().any() and (df["line"] != 2.5).any()      # 全部盘口线都留着（加了 line 列）
    assert H.in_bt_lines(df).sum() < len(df)


def test_quotes_written_and_clv_filled_on_settle(tmp_path):
    from tests.test_pipeline_offline import _setup
    pl, state = _setup(tmp_path, lambda cfg: cfg["review"].update(threshold_pts=0.5))
    fx = pl.fixtures(days=5)
    preds = pl.predict(fx, pl.fit(fixtures=fx))
    scan = pl.scan(preds, mode="paper")
    Q = pl.store.query("SELECT * FROM quotes")
    assert len(Q) >= 6 and {q["decision"] for q in Q} >= {"bet", "rejected"}      # 不只是下注的那个代币
    assert all(q["strategy"] == pl.cfg["betting"]["strategy"] and q["kickoff"].endswith("+00:00") for q in Q)
    bet_q = [q for q in Q if q["decision"] == "bet"]
    assert len(bet_q) == 1 and bet_q[0]["token_id"] == scan["placed"][0].get("token_id", "hY")
    past_dt = datetime.now(UTC) - timedelta(hours=5)
    pl.store.execute("UPDATE quotes SET kickoff=?", (past_dt.isoformat(),))
    pl.store.execute("UPDATE bets SET kickoff=?, created=?", (past_dt.isoformat(), (datetime.now(UTC) - timedelta(days=1)).isoformat()))
    state["done"], state["date"] = True, past_dt.strftime("%Y-%m-%dT%H:%MZ")
    pl.settle()
    Q = pl.store.query("SELECT * FROM quotes")
    assert all(q["y"] is not None for q in Q)
    hy = next(q for q in Q if q["token_id"] == "hY")
    assert hy["y"] == 1 and hy["close_mid"] == pytest.approx(0.31) and hy["clv_mid"] == pytest.approx(0.31 - hy["mid"])
    t = pl.decision_clv_table()
    assert not t.empty and int(t.loc[t["分组"].str.startswith("全部候选"), "笔数"].iloc[0]) >= 1


def test_settle_error_in_one_bet_does_not_stop_others(tmp_path):
    pl = _pl(tmp_path)
    bad = _bet(pl, cid="0xbad")
    good = _bet(pl, status="open", maker=0)

    def trades(cid, s, e):
        if cid == "0xbad":
            raise ValueError("接口返回了奇怪的数据")
        return []
    pl.clob.trades = trades
    out = pl.settle()
    rows = {r["id"]: r for r in pl.store.query("SELECT * FROM bets")}
    assert rows[bad]["status"] == "pending" and rows[good]["status"] == "won"
    assert out["settled"] == 1 and any("结算出错" in n for n in out["notes"])
