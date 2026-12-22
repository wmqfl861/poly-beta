"""A4：纸面挂单按 Polymarket 公开成交记录判定成交（规则 trade，引擎 1.2）。测试不访问网络。"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from engpoly.betting import ledger, pm_trades
from engpoly.betting.executor import Executor
from engpoly.betting.paper import FILLED, PARTIAL, PENDING, UNFILLED, paper_fill_status, trade_fill_status
from engpoly.storage import DB
from tests.test_v11_scan import _orders, world  # noqa: F401  （world 是 fixture）
from tests.test_v11_trading import iso, order

FIX = json.loads((Path(__file__).parent / "fixtures" / "a4_fake_fills.json").read_text(encoding="utf-8"))
T0 = pd.Timestamp("2026-12-10 18:00", tz="UTC")


def trades(*rows) -> pd.DataFrame:
    """rows：(相对 T0 的分钟, 代币, 价格, 股数)。"""
    return pm_trades.normalize_trades([{"timestamp": int((T0 + pd.Timedelta(minutes=m)).timestamp()),
                                        "token_id": tok, "price": p, "size": s} for m, tok, p, s in rows])


def _case(label):
    c = FIX["cases"][label]
    created, ko = pd.Timestamp(c["created_utc"]), pd.Timestamp(c["kickoff_utc"])
    hist = pd.DataFrame({"time": pd.to_datetime([h["time"] for h in c["history"]], utc=True),
                         "price": [h["price"] for h in c["history"]]})
    return c, created, ko, hist, pm_trades.normalize_trades(c["trades"])


# ---------------------------------------------------------------- 1. 两笔真实的假成交
@pytest.mark.parametrize("label", ["Sheffield United 小 2.5", "Man United 小 4.5"])
def test_mid_below_price_without_trades_is_not_a_fill(label, tmp_path):
    """中间价跌破挂单价、窗口内没有任何成交：旧规则（through）判成交，新规则判未成交。"""
    c, created, ko, hist, tr = _case(label)
    end = ko - pd.Timedelta(minutes=2)
    now = ko + pd.Timedelta(hours=3)
    assert paper_fill_status(c["price"], created, end, hist=hist, rule="through", now=now) == FILLED   # 当时的假成交
    win = tr[(tr["time"] >= created) & (tr["time"] <= end)]
    assert win.empty
    tf = trade_fill_status(c["price"], c["size"], created, end, token_id=c["token_id"], trades=tr,
                           complement_token=c["complement_token"], queue_ahead=0.0, now=now)
    assert tf.status == UNFILLED and tf.shares == 0
    # 经执行器：已过期、成交量待定的单，取到成交记录后定为未成交，敞口释放
    db = DB(tmp_path / "t.db")
    db.insert_rows("orders", [order("x", token_id=c["token_id"], condition_id=c["condition_id"], price=c["price"],
                                    size=c["size"], created_utc=c["created_utc"], kickoff_utc=c["kickoff_utc"],
                                    status="paper_expired", cancelled_utc=iso(end), fill_rule="trade",
                                    raw={"complement_token": c["complement_token"], "queue_ahead": 0.0})])
    seen = []
    n = Executor(db, "paper", {}).finalize_paper_fills(None, trades_fn=lambda cid, a, b: seen.append(cid) or tr)
    row = db.query("SELECT * FROM orders").iloc[0]
    assert n == 1 and seen == [c["condition_id"]]
    assert row["status"] == "paper_expired" and row["filled_size"] == 0 and pd.notna(row["fill_checked_utc"])
    assert ledger.open_exposure(ledger.load_orders(db, "paper")) == 0.0


# ---------------------------------------------------------------- 2–4. 判定规则
def test_trade_below_price_fills():
    created, end = T0, T0 + pd.Timedelta(minutes=40)
    tr = trades((5, "A", 0.41, 100), (10, "A", 0.39, 12), (50, "A", 0.30, 999))     # 窗口外的不算
    tf = trade_fill_status(0.40, 10, created, end, token_id="A", trades=tr, queue_ahead=0, now=end)
    assert tf.status == FILLED and tf.shares == 10
    part = trade_fill_status(0.40, 20, created, end, token_id="A", trades=tr, queue_ahead=0, now=end)
    assert part.status == PARTIAL and part.shares == 12
    # 窗口还没结束（挂单还开着）：部分成交不是最终结果
    assert trade_fill_status(0.40, 20, created, end, token_id="A", trades=tr, queue_ahead=0,
                             now=end - pd.Timedelta(minutes=1)).status == PARTIAL
    # 卖一已经 ≤ 挂单价：按订单簿成交（现有逻辑），股数不超过挂单价及以下的卖单深度
    assert trade_fill_status(0.40, 10, created, end, token_id="A", trades=trades(), best_ask=0.40).status == FILLED
    assert trade_fill_status(0.40, 10, created, end, token_id="A", trades=trades(), best_ask=0.40,
                             ask_depth=25).status == FILLED
    thin = trade_fill_status(0.40, 202, created, end, token_id="A", trades=trades((2, "B", 0.61, 40)),
                             complement_token="B", best_ask=0.40, ask_depth=30, queue_ahead=0, now=end)
    assert thin.status == PARTIAL and thin.shares == pytest.approx(70)            # 订单簿 30 + 另一代币 40
    assert trade_fill_status(0.40, 202, created, end, token_id="A", trades=None, best_ask=0.40,
                             ask_depth=30).status == PENDING                       # 深度不够、成交记录取不到：待定


def test_complement_trade_above_one_minus_price_fills():
    created, end = T0, T0 + pd.Timedelta(minutes=40)
    tr = trades((3, "B", 0.60, 50), (7, "B", 0.61, 20))     # 正好 1 − X 的不算，高于 1 − X 的算
    tf = trade_fill_status(0.40, 10, created, end, token_id="A", trades=tr, complement_token="B", queue_ahead=0,
                           now=end)
    assert tf.status == FILLED and tf.shares == 10
    only_eq = trades((3, "B", 0.60, 50))
    assert trade_fill_status(0.40, 10, created, end, token_id="A", trades=only_eq, complement_token="B",
                             queue_ahead=0, now=end).status == UNFILLED
    # 不知道另一个代币是谁：不看它（偏保守）
    assert trade_fill_status(0.40, 10, created, end, token_id="A", trades=tr, queue_ahead=0, now=end).status == UNFILLED


def test_trades_at_price_respect_queue_ahead():
    created, end = T0, T0 + pd.Timedelta(minutes=40)

    def at(total_parts):
        return trades(*[(1 + k, "A", 0.40, s) for k, s in enumerate(total_parts)])

    kw = dict(token_id="A", queue_ahead=50.0, now=end)
    assert trade_fill_status(0.40, 10, created, end, trades=at([20, 10]), **kw).status == UNFILLED     # 30 < 50
    p = trade_fill_status(0.40, 10, created, end, trades=at([30, 25]), **kw)                           # 55 − 50 = 5
    assert p.status == PARTIAL and p.shares == pytest.approx(5)
    assert trade_fill_status(0.40, 10, created, end, trades=at([40, 25]), **kw).status == FILLED       # 65 − 50 ≥ 10
    # 浮点价格（0.3999999988）也算正好等于挂单价，不算“低于”
    noisy = trades((1, "A", 0.3999999988, 65))
    assert trade_fill_status(0.40, 10, created, end, trades=noisy, **kw).status == FILLED
    assert trade_fill_status(0.40, 10, created, end, trades=trades((1, "A", 0.3999999988, 30)), **kw).status == UNFILLED
    # 排队量未知：等于挂单价的成交都不算我们的
    assert trade_fill_status(0.40, 10, created, end, token_id="A", trades=at([500]), queue_ahead=None,
                             now=end).status == UNFILLED


# ---------------------------------------------------------------- 5. 成交记录取不到
def test_trades_api_error_is_pending_and_counts_full_exposure(tmp_path):
    db = DB(tmp_path / "t.db")
    now = pd.Timestamp.now(tz="UTC")
    db.insert_rows("orders", [order("a", fill_rule="trade", created_utc=iso(now - pd.Timedelta(minutes=30)),
                                    raw={"complement_token": "t1-no", "queue_ahead": 0.0})])

    def broken(cid, a, b):
        raise RuntimeError("data-api 挂了")

    ex = Executor(db, "paper", {"paper_fill_rule": "trade"}, trades_fn=broken)
    assert ex.check_paper_fills(db.query("SELECT * FROM orders")) == 0
    assert db.query("SELECT status FROM orders").iloc[0, 0] == "paper_open"
    ex.cancel(db.query("SELECT * FROM orders"), "测试")
    row = db.query("SELECT * FROM orders").iloc[0]
    assert row["status"] == "paper_cancelled" and pd.isna(row["fill_checked_utc"])              # 待定
    df = ledger.load_orders(db, "paper")
    assert ledger.token_exposure(df, "epl-a-b-x", "t1") == pytest.approx(10 * 0.50)            # 按全额占用
    assert ex.finalize_paper_fills(None) == 0                                                    # 仍然取不到：不动
    assert pd.isna(db.query("SELECT fill_checked_utc FROM orders").iloc[0, 0])
    # 一天以后还取不到：标为未决，不计绩效、不占敞口
    old = now - pd.Timedelta(hours=30)
    db.update("orders", "order_ref", "a", cancelled_utc=iso(old), created_utc=iso(old - pd.Timedelta(hours=1)),
              kickoff_utc=iso(old + pd.Timedelta(minutes=10)))
    assert ex.finalize_paper_fills(None) == 1
    assert db.query("SELECT status FROM orders").iloc[0, 0] == "paper_unresolved"


def test_cancel_settles_fill_on_the_spot(tmp_path):
    """撤单当场定结果：部分成交按成交股数记，未成交写 0；都写 fill_checked_utc。"""
    db = DB(tmp_path / "t.db")
    now = pd.Timestamp.now(tz="UTC")
    created = now - pd.Timedelta(minutes=20)
    db.insert_rows("orders", [
        order("p", token_id="A", condition_id="c1", price=0.40, size=10, fill_rule="trade", created_utc=iso(created),
              raw={"complement_token": "B", "queue_ahead": 0.0}),
        order("u", token_id="C", condition_id="c2", price=0.40, size=10, fill_rule="trade", created_utc=iso(created),
              raw={"complement_token": "D", "queue_ahead": 0.0}),
    ])
    tr = {"c1": pm_trades.normalize_trades([{"timestamp": int((now - pd.Timedelta(minutes=5)).timestamp()),
                                             "token_id": "A", "price": 0.38, "size": 4}]),
          "c2": pm_trades.normalize_trades([])}
    calls = []
    ex = Executor(db, "paper", {"paper_fill_rule": "trade"}, trades_fn=lambda cid, a, b: calls.append(cid) or tr[cid])
    assert ex.cancel(db.query("SELECT * FROM orders"), "测试") == 2
    rows = db.query("SELECT * FROM orders").set_index("order_ref")
    assert rows.loc["p", "status"] == "paper_cancelled" and rows.loc["p", "filled_size"] == 4
    assert rows.loc["u", "status"] == "paper_cancelled" and rows.loc["u", "filled_size"] == 0
    assert rows["fill_checked_utc"].notna().all() and sorted(calls) == ["c1", "c2"]
    df = ledger.load_orders(db, "paper")
    assert ledger.token_exposure(df, "epl-a-b-x", "A") == pytest.approx(4 * 0.40)
    assert ledger.token_exposure(df, "epl-a-b-x", "C") == 0.0


# ---------------------------------------------------------------- 6. 撤单后同一轮就能补挂
def test_cancel_confirmed_unfilled_reprices_in_same_scan(world):
    from engpoly import runner
    from engpoly.data import polymarket as pm_api

    ctx, state, _ = world
    ctx.cfg.raw["betting"]["paper_fill_rule"] = "trade"
    runner.scan(ctx, hours=72, mode="paper", bet=True)
    first = _orders(ctx)
    makers = first[first["status"] == "paper_open"]
    if makers.empty:
        pytest.skip("这组模拟数据没有产生挂单")
    assert (makers["fill_rule"] == "trade").all()
    raw0 = json.loads(makers["raw"].iloc[0])
    assert raw0.get("complement_token") and raw0.get("queue_ahead") is not None
    for tok in makers["token_id"]:
        b = state["books"][tok]
        state["books"][tok] = pm_api.Book(tok, [(round(b.bids[0][0] - 0.03, 2), 400)], b.asks, b.tick_size,
                                          b.min_order_size)
    runner.scan(ctx, hours=72, mode="paper", bet=True)
    after = _orders(ctx)
    old = after.set_index("order_ref").loc[makers["order_ref"]]
    # 撤单当场按成交记录确认未成交（没有任何成交）→ 敞口释放
    assert (old["status"] == "paper_cancelled").all() and old["fill_checked_utc"].notna().all()
    assert (old["filled_size"] == 0).all() and state["trade_calls"]
    new_open = after[(after["status"] == "paper_open") & ~after["order_ref"].isin(makers["order_ref"])]
    again = set(new_open["token_id"]) & set(makers["token_id"])
    assert again                                       # 同一轮扫描就按新价补挂（联合凯利重新分配，不一定每个代币都补）
    for tok in again:
        assert new_open[new_open["token_id"] == tok]["price"].iloc[0] < makers[makers["token_id"] == tok]["price"].iloc[0]
    df = ledger.load_orders(ctx.db, "paper")
    mk = df["match_key"].iloc[0]
    for tok in df["token_id"].unique():
        assert ledger.token_exposure(df, mk, tok) <= 0.02 * 1000 + 1e-6
    assert ledger.match_exposure(df, mk) <= 0.03 * 1000 + 1e-6


# ---------------------------------------------------------------- 成交记录接口
def test_fetch_trades_pages_by_cursor_and_stops_at_window(monkeypatch):
    base = int(pd.Timestamp("2026-12-13 18:00", tz="UTC").timestamp())
    page1 = [{"token_id": "A", "price": 0.5, "size": 1, "timestamp": base + 600 - k, "transaction_hash": f"h{k}",
              "proxy_wallet": "0xabc", "name": "someone"} for k in range(3)]
    page2 = [{"token_id": "B", "price": 0.5, "size": 2, "timestamp": (base - 100) * 1000, "transaction_hash": "h9"}]
    calls = []

    def fake_get(url, params=None, **kw):
        calls.append(dict(params))
        assert url.endswith("/v2/trades") and params["condition"] == "0xcond"
        cur = params.get("cursor")
        if cur is None:
            return {"data": page1, "pagination": {"limit": 500, "offset": 0, "has_more": True, "next_cursor": "CUR"}}
        if cur == "CUR":
            return {"data": page2, "pagination": {"limit": 500, "offset": 500, "has_more": True, "next_cursor": "CUR2"}}
        assert cur == "CUR2"
        return {"data": [], "pagination": {"limit": 500, "offset": 1000, "has_more": False, "next_cursor": None}}

    monkeypatch.setattr(pm_trades, "get_json", fake_get)
    df = pm_trades.fetch_trades("0xcond", pd.Timestamp(base, unit="s", tz="UTC"))
    assert len(calls) == 2                                      # 第 2 页已早于窗口起点：不再翻
    assert list(df.columns) == pm_trades.COLUMNS and len(df) == 3 and set(df["token_id"]) == {"A"}
    assert df["time"].is_monotonic_increasing
    full = pm_trades.fetch_trades("0xcond", pd.Timestamp(base - 200, unit="s", tz="UTC"))
    assert len(full) == 4 and full["time"].iloc[0] == pd.Timestamp(base - 100, unit="s", tz="UTC")  # 毫秒时间戳
    # 一直有下一页、始终到不了窗口起点：报错（不能把不全的记录当成“没有成交”）
    monkeypatch.setattr(pm_trades, "get_json", lambda url, params=None, **kw: {
        "data": page1, "pagination": {"has_more": True, "next_cursor": "X"}})
    with pytest.raises(RuntimeError):
        pm_trades.fetch_trades("0xcond", pd.Timestamp(base - 10_000, unit="s", tz="UTC"), max_pages=3)
