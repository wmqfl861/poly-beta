"""v1.1：账本、纸面成交、live 对账、风控分模式、联合凯利固定持仓、挂单复核、结算、绩效与闸门。"""
import os
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from engpoly import ENGINE_VERSION
from engpoly.betting import ledger
from engpoly.betting.edge import Quote
from engpoly.betting.executor import Executor, OrderPlan
from engpoly.betting.kelly import joint_kelly
from engpoly.betting.paper import FILLED, PENDING, UNFILLED, paper_fill_status
from engpoly.betting.planner import Candidate, review_open_orders
from engpoly.betting.risk import RiskManager
from engpoly.data.polymarket import Book, PolyMarket, PolyOutcome
from engpoly.model.markets import Selection, payoff_matrix
from engpoly.model.score_matrix import dc_matrix
from engpoly.storage import DB, utcnow_iso
from engpoly.utils.locks import FileLock

NOW = pd.Timestamp.now(tz="UTC")


def iso(ts: pd.Timestamp) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def order(ref, **kw):
    row = {"order_ref": ref, "created_utc": iso(NOW - pd.Timedelta(hours=1)), "mode": "paper", "status": "paper_open",
           "league": "EPL", "match_key": "epl-a-b-x", "kickoff_utc": iso(NOW + pd.Timedelta(hours=5)),
           "market_id": "m1", "condition_id": "c1", "token_id": "t1", "market_type": "totals", "label": "大 2.5",
           "side": "BUY", "price": 0.50, "size": 10.0, "stake_usd": 5.0, "p_model": 0.56, "edge": 0.06,
           "order_kind": "maker", "fee_per_share": 0.0, "engine_version": ENGINE_VERSION, "fill_rule": "through"}
    row.update(kw)
    return row


def plan(**kw):
    p = dict(match_key="epl-a-b-x", kickoff_utc=NOW + pd.Timedelta(hours=5), market_id="m1", condition_id="c1",
             token_id="t1", market_type="totals", label="大 2.5", price=0.50, size=10.0, p_model=0.56, edge=0.06,
             post_only=True, league="EPL")
    p.update(kw)
    return OrderPlan(**p)


# ---------------------------------------------------------------- 账本
def test_ledger_counts_by_status(tmp_path):
    db = DB(tmp_path / "t.db")
    db.insert_rows("orders", [
        order("a"),                                                             # 挂单：全额
        order("b", status="paper_filled", filled_size=4.0, fill_checked_utc=utcnow_iso()),
        order("c", status="paper_cancelled", cancelled_utc=utcnow_iso()),      # 撤单未确认：全额
        order("d", status="paper_cancelled", filled_size=0.0, fill_checked_utc=utcnow_iso()),  # 确认未成交
        order("e", status="live_failed", mode="paper"),
        order("f", token_id="t2", order_kind="taker", fee_per_share=0.0125, status="paper_filled",
              filled_size=10.0, fill_checked_utc=utcnow_iso()),
    ])
    df = ledger.load_orders(db, "paper")
    got = dict(zip(df["order_ref"], df["counted"]))
    assert got == {"a": 10.0, "b": 4.0, "c": 10.0, "d": 0.0, "e": 0.0, "f": 10.0}
    assert abs(ledger.token_exposure(df, "epl-a-b-x", "t1") - (10 + 4 + 10) * 0.5) < 1e-9
    assert abs(ledger.token_exposure(df, "epl-a-b-x", "t2") - 10 * 0.5125) < 1e-9
    pos = ledger.token_positions(df, "epl-a-b-x")
    assert sorted(pos) == ["t1", "t2"] and pos["t2"] == [(10.0, 0.5125)]


# ---------------------------------------------------------------- 纸面成交
def test_paper_fill_rules():
    created, end = NOW - pd.Timedelta(hours=2), NOW - pd.Timedelta(minutes=30)
    hist = pd.DataFrame({"time": [created + pd.Timedelta(minutes=10), NOW - pd.Timedelta(minutes=5)],
                         "price": [0.50, 0.52]})
    # 最低价刚好等于挂单价：穿价规则不成交，碰价规则成交
    assert paper_fill_status(0.50, created, end, hist=hist, rule="through") == UNFILLED
    assert paper_fill_status(0.50, created, end, hist=hist, rule="touch") == FILLED
    hist2 = hist.assign(price=[0.49, 0.52])
    assert paper_fill_status(0.50, created, end, hist=hist2) == FILLED
    # 卖一已经 ≤ 挂单价：按成交
    assert paper_fill_status(0.50, created, NOW, best_ask=0.50, hist=None) == FILLED
    # 历史还没覆盖窗口终点：待定
    short = hist.iloc[:1]
    assert paper_fill_status(0.50, created, NOW, hist=short) == PENDING
    # 撤单之后的穿价不算
    late = pd.DataFrame({"time": [NOW - pd.Timedelta(minutes=10)], "price": [0.40]})
    assert paper_fill_status(0.50, created, end, hist=late) == UNFILLED


def test_paper_taker_and_maker_cancel_then_finalize(tmp_path):
    db = DB(tmp_path / "t.db")
    ex = Executor(db, "paper", {"paper_fill_rule": "through"})
    book = Book("t1", bids=[(0.49, 100)], asks=[(0.50, 6.0), (0.55, 100)])
    r = ex.place(plan(post_only=False, fee_per_share=0.0125), book)
    assert r["status"] == "paper_filled" and r["filled_size"] == 6.0 and r["cancelled_utc"]
    m = ex.place(plan(token_id="t9", price=0.45))
    assert m["status"] == "paper_open"
    rows = db.query("SELECT * FROM orders WHERE order_ref=?", (m["order_ref"],))
    # 撤单时价格历史还没覆盖到现在 → 撤单但成交待定，敞口仍按全额
    created = pd.Timestamp(rows["created_utc"].iloc[0])
    old_hist = pd.DataFrame({"time": [created - pd.Timedelta(minutes=5)], "price": [0.47]})
    ex.cancel(rows, "测试", history_fn=lambda t, a, b: old_hist)
    row = db.query("SELECT * FROM orders WHERE order_ref=?", (m["order_ref"],)).iloc[0]
    assert row["status"] == "paper_cancelled" and pd.isna(row["fill_checked_utc"])
    assert ledger.token_exposure(ledger.load_orders(db, "paper"), "epl-a-b-x", "t9") == pytest.approx(4.5)
    # 历史覆盖撤单时刻且没穿价 → 确认未成交，敞口释放
    cover = pd.DataFrame({"time": [pd.Timestamp(row["cancelled_utc"]) + pd.Timedelta(minutes=1)], "price": [0.47]})
    assert ex.finalize_paper_fills(lambda t, a, b: cover) == 1
    assert ledger.token_exposure(ledger.load_orders(db, "paper"), "epl-a-b-x", "t9") == 0.0


def test_check_paper_fills_uses_book_then_history(tmp_path):
    db = DB(tmp_path / "t.db")
    db.insert_rows("orders", [order("a"), order("b", token_id="t2")])
    ex = Executor(db, "paper", {})
    rows = db.query("SELECT * FROM orders")
    books = {"t1": Book("t1", [(0.49, 10)], [(0.50, 5)]), "t2": Book("t2", [(0.49, 10)], [(0.52, 5)])}
    assert ex.check_paper_fills(rows, books, history_fn=lambda t, a, b: (_ for _ in ()).throw(RuntimeError("x"))) == 1
    st = dict(db.query("SELECT order_ref, status FROM orders").values)
    assert st == {"a": "paper_filled", "b": "paper_open"}  # 价格历史失败时不判定


# ---------------------------------------------------------------- live：模拟 SDK
class FakeClient:
    def __init__(self):
        self.orders, self.trades, self.calls = {}, [], []
        self.positions: dict[str, float] = {}
        self.n, self.raise_after_accept, self.reject, self.cancel_error = 0, False, False, False

    def place_limit_order(self, asset_id, side, price, size, post_only, expiration):
        self.calls.append(("place", asset_id, price, size, post_only, expiration))
        if self.reject:
            return SimpleNamespace(ok=False, code="INVALID_ORDER", message="tick size", order_id=None)
        self.n += 1
        oid = f"o{self.n}"
        self.orders[oid] = dict(id=oid, asset_id=asset_id, price=float(price), original_size=float(size),
                                size_matched=0.0, status="LIVE", created_at=pd.Timestamp.now(tz="UTC"))
        if self.raise_after_accept:
            raise TimeoutError("read timeout")
        return SimpleNamespace(ok=True, order_id=oid, status="live")

    def get_order(self, order_id):
        return SimpleNamespace(**self.orders[order_id])

    def list_open_orders(self):
        return [SimpleNamespace(**o) for o in self.orders.values() if o["status"] == "LIVE"]

    def cancel_orders(self, order_ids):
        self.calls.append(("cancel_orders", tuple(order_ids)))
        if self.cancel_error:
            raise ConnectionError("cancel endpoint down")
        ok, bad = [], {}
        for i in order_ids:
            o = self.orders.get(i)
            if o and o["status"] == "LIVE":
                o["status"] = "CANCELED"
                ok.append(i)
            else:
                bad[i] = "order already matched"
        return SimpleNamespace(canceled=tuple(ok), not_canceled=bad)

    def cancel_all(self):
        self.calls.append(("cancel_all",))
        return self.cancel_orders([i for i, o in self.orders.items() if o["status"] == "LIVE"])

    def list_account_trades(self, asset_id=None, after=None):
        return [SimpleNamespace(**t) for t in self.trades if asset_id is None or t["asset_id"] == asset_id]

    def list_positions(self, market=None):
        return [SimpleNamespace(asset_id=k, size=v) for k, v in self.positions.items()]


def test_live_place_writes_first_and_reconciles_unknown_outcome(tmp_path):
    db = DB(tmp_path / "t.db")
    fc = FakeClient()
    ex = Executor(db, "live", {}, client=fc)
    ok = ex.place(plan())
    assert ok["status"] == "live_open" and ok["exchange_order_id"] == "o1"
    fc.raise_after_accept = True
    err = ex.place(plan(token_id="t2", price=0.40))
    assert err["status"] == "live_error"  # 结果未知，但交易所其实挂上了
    fc.raise_after_accept, fc.reject = False, True
    bad = ex.place(plan(token_id="t3"))
    assert bad["status"] == "live_failed"
    unknown = ex.reconcile_live()
    st = dict(db.query("SELECT order_ref, status FROM orders").values)
    assert st[err["order_ref"]] == "live_open" and unknown == []
    assert db.query("SELECT exchange_order_id FROM orders WHERE order_ref=?", (err["order_ref"],)).iloc[0, 0] == "o2"
    # 吃单的过期时间只有几分钟，挂单到开球前
    exps = [c[5] for c in fc.calls if c[0] == "place"]
    assert exps[0] > time.time() + 3600


def test_live_cancel_checks_response_and_manual_orders(tmp_path):
    db = DB(tmp_path / "t.db")
    fc = FakeClient()
    ex = Executor(db, "live", {}, client=fc)
    a = ex.place(plan())
    b = ex.place(plan(token_id="t2"))
    fc.orders["o2"]["status"] = "MATCHED"            # 撤单前已全部成交
    fc.orders["o2"]["size_matched"] = 10.0
    fc.orders["manual"] = dict(id="manual", asset_id="tx", price=0.3, original_size=5, size_matched=0, status="LIVE",
                               created_at=pd.Timestamp.now(tz="UTC"))
    n = ex.cancel_all_ours()
    st = dict(db.query("SELECT order_ref, status FROM orders").values)
    assert n == 1 and st[a["order_ref"]] == "live_cancelled" and st[b["order_ref"]] == "live_filled"
    assert ("cancel_all",) not in fc.calls and fc.orders["manual"]["status"] == "LIVE"
    unknown = ex.reconcile_live()
    assert [u["id"] for u in unknown] == ["manual"]
    ex.cancel_unknown([u["id"] for u in unknown])
    assert fc.orders["manual"]["status"] == "CANCELED"
    ex.cancel_everything()
    assert ("cancel_all",) in fc.calls


def test_reconcile_resolves_unknown_outcomes_by_position(tmp_path):
    db = DB(tmp_path / "t.db")
    fc = FakeClient()
    old = iso(pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=30))
    db.insert_rows("orders", [
        order("x", mode="live", status="live_error", created_utc=old),                       # 没挂上、没持仓 → 失败
        order("y", mode="live", status="live_submitting", created_utc=old, token_id="t2"),   # 持仓多出 4 股 → 成交 4
        order("z", mode="live", status="live_error", created_utc=old, token_id="t4"),        # 同代币有不认识的挂单 → 保持
        # 审核复现的场景：较早的 O1 在 O2 之后成交 10 股，O2 从没上交易所 → O2 不能记成交
        order("o1", mode="live", status="live_filled", token_id="t3", exchange_order_id="E1", filled_size=10.0,
              fill_checked_utc=utcnow_iso(), created_utc=iso(pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=2))),
        order("o2", mode="live", status="live_error", token_id="t3", created_utc=old),
        # 认领：交易所的 created_at 是毫秒数字字符串
        order("c", mode="live", status="live_error", token_id="t5", price=0.33, size=12.0,
              created_utc=iso(pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=2))),
    ])
    fc.positions = {"t2": 4.0, "t3": 10.0}
    fc.trades.append(dict(asset_id="t3", price=0.50, size=10.0, side="SELL", matched_at=pd.Timestamp.now(tz="UTC")))
    fc.orders["M"] = dict(id="M", asset_id="t4", price=0.2, original_size=99.0, size_matched=0, status="LIVE",
                          created_at=pd.Timestamp.now(tz="UTC"))
    ms = str(int((pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=1)).timestamp() * 1000))
    fc.orders["C"] = dict(id="C", asset_id="t5", price=0.33, original_size=12.0, size_matched=2.0, status="LIVE",
                          created_at=ms)
    unknown = Executor(db, "live", {}, client=fc).reconcile_live()
    rows = db.query("SELECT order_ref, status, filled_size, exchange_order_id FROM orders").set_index("order_ref")
    assert rows.loc["x", "status"] == "live_failed" and rows.loc["x", "filled_size"] == 0
    assert rows.loc["y", "status"] == "live_filled" and rows.loc["y", "filled_size"] == 4.0
    assert rows.loc["z", "status"] == "live_error"
    assert rows.loc["o2", "status"] == "live_failed"
    assert rows.loc["c", "status"] == "live_open" and rows.loc["c", "exchange_order_id"] == "C"
    assert [u["id"] for u in unknown] == ["M"]


def test_reconcile_rechecks_unconfirmed_cancels_and_cancel_errors_retry(tmp_path):
    db = DB(tmp_path / "t.db")
    fc = FakeClient()
    ex = Executor(db, "live", {}, client=fc)
    a = ex.place(plan())
    fc.cancel_error = True
    rows = db.query("SELECT * FROM orders")
    assert ex.cancel(rows, "测试") == 0
    assert db.query("SELECT status FROM orders").iloc[0, 0] == "live_open"     # 撤单接口报错：状态不变
    fc.cancel_error = False
    assert ex.cancel(db.query("SELECT * FROM orders"), "重试") == 1
    # 撤单后查单失败 → 成交量未确认，下次对账补上
    db.update("orders", "order_ref", a["order_ref"], fill_checked_utc=None, filled_size=None)
    fc.orders["o1"]["size_matched"] = 3.0
    ex.reconcile_live()
    row = db.query("SELECT * FROM orders").iloc[0]
    assert row["status"] == "live_cancelled" and row["filled_size"] == 3.0 and pd.notna(row["fill_checked_utc"])


def test_balance_units_and_live_equity_cap(tmp_path):
    from engpoly.betting.executor import usd_from_balance

    assert usd_from_balance(9_000_000) == 9.0 and usd_from_balance("9000000") == 9.0
    assert usd_from_balance(9.5) == 9.5 and usd_from_balance(250.0) == 250.0 and usd_from_balance(None) is None
    db = DB(tmp_path / "t.db")
    cfg = {"live_bankroll": 1000, "max_bet_frac": 0.02, "max_match_frac": 0.03, "max_day_frac": 0.1,
           "max_open_frac": 0.25, "min_order_usd": 1}
    rm = RiskManager(db, cfg, "live", wallet_balance=250.0)
    assert rm.state().equity == 250.0
    assert rm.clip("m", [("t", 50.0, 0.0)]) == [5.0]          # 单注 2% × 250
    # 刚下的单写进数据库后计入挂单占用，本轮已分配额度清零，不重复扣现金
    db.insert_rows("orders", [order("n", mode="live", status="live_open", match_key="m", token_id="t", price=0.5, size=10)])
    rm.refresh()
    assert rm._allocated == 0.0 and abs(rm.state().cash - 245.0) < 1e-9


def test_own_best_bid_is_not_outbid():
    from engpoly.betting.edge import quote

    book = Book("t", bids=[(0.49, 50.0), (0.48, 100.0)], asks=[(0.53, 100.0)])
    mine = {0.49: 50.0}                                       # 买一就是我们自己的挂单
    assert quote("t", 0.60, book, 20, 0.03).maker_price == 0.50          # 不扣自己：会对自己加价
    assert quote("t", 0.60, book.without_own(mine), 20, 0.03).maker_price == 0.49


def test_paper_too_late_and_unresolved_history(tmp_path):
    db = DB(tmp_path / "t.db")
    ex = Executor(db, "paper", {})
    late = ex.place(plan(kickoff_utc=pd.Timestamp.now(tz="UTC") + pd.Timedelta(minutes=3)))
    assert late["status"] == "skipped_too_late"
    old = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=30)
    db.insert_rows("orders", [order("u", status="paper_expired", created_utc=iso(old - pd.Timedelta(hours=2)),
                                    cancelled_utc=iso(old), kickoff_utc=iso(old))])
    ex.finalize_paper_fills(lambda t, a, b: (_ for _ in ()).throw(RuntimeError("no history")))
    row = db.query("SELECT * FROM orders WHERE order_ref='u'").iloc[0]
    assert row["status"] == "paper_unresolved" and pd.notna(row["settled_utc"]) and pd.isna(row["pnl"])


# ---------------------------------------------------------------- 风控
def test_risk_separates_modes_and_caps(tmp_path):
    db = DB(tmp_path / "t.db")
    db.insert_rows("orders", [order("w", status="paper_filled", filled_size=10, fill_checked_utc=utcnow_iso(),
                                    pnl=300.0, settled_utc=utcnow_iso())])
    cfg = {"bankroll": 1000, "live_bankroll": 1000, "max_bet_frac": 0.02, "max_match_frac": 0.03,
           "max_day_frac": 0.5, "max_open_frac": 0.05, "min_order_usd": 1}
    assert RiskManager(db, cfg, "paper").state().equity == 1300
    live = RiskManager(db, cfg, "live")
    assert live.state().equity == 1000
    # 单代币累计：已有 15 美元挂单，单注上限 20 → 只能再下 5
    db.insert_rows("orders", [order("l1", mode="live", status="live_open", price=0.5, size=30)])
    live.refresh()
    assert live.clip("epl-a-b-x", [("t1", 50.0, 0.0)]) == [5.0]
    # 总敞口 5%（50 美元）：已挂 15 + 5，再来一场最多 30（单注仍不超过 20）
    db.insert_rows("orders", [order("l2", mode="live", status="live_open", price=0.5, size=10, match_key="z")])
    live.refresh()
    got = live.clip("epl-c-d-y", [("t5", 20.0, 0.0), ("t6", 20.0, 0.0)])
    assert got == [20.0, 10.0]
    # 钱包余额限制
    cash = RiskManager(db, cfg, "live", wallet_balance=30.0)   # 已挂 20 → 可用 10 × 0.95
    assert cash.clip("epl-e-f", [("t7", 20.0, 0.0)])[0] <= 9.5 + 1e-9


# ---------------------------------------------------------------- 凯利固定持仓
def test_joint_kelly_with_existing_position_adds_nothing():
    m = dc_matrix(1.6, 1.1, -0.05)
    pay = payoff_matrix(Selection("home_win"), m.shape[0])
    p = float((m * pay).sum())
    c = p - 0.06
    f1 = joint_kelly(m, [pay], [c], max_total=1.0, fraction=0.25)[0]
    base = f1 * (pay / c - 1.0)   # 已按 0.25 凯利持有
    f2 = joint_kelly(m, [pay], [c], max_total=1.0, fraction=0.25, base=base)[0]
    assert f1 > 0.01 and f2 < 0.05 * f1


# ---------------------------------------------------------------- 挂单复核
def _cand(token, p, maker_price, kind="maker", note="", accepting=True, required=0.025):
    sel = Selection("total_over", line=2.5, label="大 2.5")
    out = PolyOutcome("Over", token, sel)
    mkt = PolyMarket("m1", "c1", "s", "e", "Q", "O/U 2.5", "totals", 2.5, [out], accepting_orders=accepting)
    q = Quote(token, p, 0.48, 0.52, None, None, None, maker_price, None, 0.0, 0.01, 5.0)
    return Candidate(mkt, out, "totals", p, None, q, required, kind, maker_price, maker_price, None, None, note)


def test_review_open_orders_decisions():
    rows = pd.DataFrame([order("a", token_id="t1", price=0.50), order("b", token_id="t2", price=0.50),
                         order("c", token_id="t3", price=0.50), order("d", token_id="t4", price=0.50),
                         order("e", token_id="t5", price=0.50, status="live_error", mode="live")])
    cands = [_cand("t1", 0.56, 0.50), _cand("t2", 0.52, 0.49), _cand("t3", 0.58, 0.52), _cand("t4", 0.6, 0.5, accepting=False)]
    cancels, kept = review_open_orders(rows, cands, {"min_ev": 0.04})
    why = {r["order_ref"]: reason for r, reason in cancels}
    assert set(why) == {"b", "c", "d"} and "t1" in kept and "t5" in kept
    assert "门槛" in why["b"] and "0.52" in why["c"]
    blocked, _ = review_open_orders(rows, cands, {"min_ev": 0.04}, blocked="无庄家数据")
    assert len(blocked) == 4


def test_review_keeps_order_that_only_has_pinnacle_flag():
    """A2：⚠ 只是和 Pinnacle 差得多的提示，不是撤单理由；skip（现在不能交易）才撤，原因写 skip 本身。"""
    from dataclasses import replace

    rows = pd.DataFrame([order("a", token_id="t1", price=0.50)])
    flagged = _cand("t1", 0.60, 0.50, note="⚠⚠ 与 Pinnacle 相差 +12.0 点")          # 边际 0.10，足够
    assert flagged.note.startswith("⚠") and flagged.skip == ""
    cancels, kept = review_open_orders(rows, [flagged], {"min_ev": 0.04})
    assert cancels == [] and kept == {"t1"}
    bad = replace(flagged, note="⚠ 与 Pinnacle 相差 +6.0 点；买卖价差过宽，跳过", skip="买卖价差过宽，跳过")
    cancels, kept = review_open_orders(rows, [bad], {"min_ev": 0.04})
    assert [reason for _, reason in cancels] == ["买卖价差过宽，跳过"] and kept == set()
    # 真不满足门槛时，原因里不再带 ⚠ 文字
    weak = replace(flagged, p=0.51)
    cancels, _ = review_open_orders(rows, [weak], {"min_ev": 0.04})
    assert len(cancels) == 1 and "已不满足门槛" in cancels[0][1] and "⚠" not in cancels[0][1]


# ---------------------------------------------------------------- 进程锁
def test_file_lock_pid_and_wait(tmp_path):
    p = tmp_path / "trade.lock"
    a = FileLock(p, stale_seconds=600)
    assert a.acquire()
    assert not FileLock(p, stale_seconds=600).acquire()
    a.release()
    if os.name == "posix":
        p.write_text("999999 0")                    # 进程已不存在 → 立即接管
        assert FileLock(p, stale_seconds=600).acquire()
        p.unlink()
    p.write_text(f"{os.getpid()} 0")
    old = time.time() - 700
    os.utime(p, (old, old))                         # 没人持有的旧锁文件：直接可用
    c = FileLock(p, stale_seconds=600)
    assert c.acquire()
    if os.name == "posix":
        os.utime(p, (old, old))                     # 持有者还活着：再旧也不接管
        assert not FileLock(p, stale_seconds=1).acquire()
        d = FileLock(p, stale_seconds=600)
        c.release()
        c.release()                                 # 重复释放不影响别人
        assert d.acquire()
        assert not FileLock(p).acquire()
        d.release()


# ---------------------------------------------------------------- 绩效与闸门
def test_perf_groups_bets_and_gate(tmp_path):
    from engpoly.reports.perf import cluster_bootstrap, gate_status, load_bets, summarize

    db = DB(tmp_path / "t.db")
    rows = []
    for k in range(40):
        mk = f"m{k // 2}"
        kw = dict(match_key=mk, token_id=f"t{k}", status="paper_filled", filled_size=10.0, fill_checked_utc=utcnow_iso(),
                  settled_utc=utcnow_iso(), closing_price=0.53, pnl=5.0 if k % 2 else -5.0, fill_rule="trade")
        rows.append(order(f"o{k}", **kw))
    rows.append(order("dup", match_key="m0", token_id="t0", status="paper_filled", filled_size=10.0, price=0.40,
                      fill_checked_utc=utcnow_iso(), settled_utc=utcnow_iso(), closing_price=0.53, pnl=6.0,
                      fill_rule="trade"))
    rows.append(order("taker", match_key="m30", token_id="tk", order_kind="taker", fee_per_share=0.0125,
                      status="paper_filled", filled_size=10.0, fill_checked_utc=utcnow_iso(), settled_utc=utcnow_iso(),
                      closing_price=0.53, pnl=4.875, fill_rule="trade"))
    rows.append(order("old", engine_version=None, status="paper_filled", filled_size=10.0, settled_utc=utcnow_iso(),
                      pnl=1.0, token_id="old", fill_rule="trade"))
    rows.append(order("v11", engine_version="1.1", status="paper_filled", filled_size=10.0, settled_utc=utcnow_iso(),
                      pnl=1.0, token_id="v11", fill_rule="trade"))
    rows.append(order("touch", fill_rule="touch", status="paper_filled", filled_size=10.0, settled_utc=utcnow_iso(),
                      pnl=1.0, token_id="touch"))
    rows.append(order("through", fill_rule="through", status="paper_filled", filled_size=10.0, settled_utc=utcnow_iso(),
                      pnl=1.0, token_id="through"))
    db.insert_rows("orders", rows)
    bets = load_bets(db, "paper")
    assert len(bets) == 41                         # 同一比赛同一代币合并；1.2 以前的版本、价格历史规则（v1.1）不计
    t0 = bets[bets["token_id"] == "t0"].iloc[0]
    assert t0["n_orders"] == 2 and abs(t0["avg_price"] - 0.45) < 1e-9
    tk = bets[bets["token_id"] == "tk"].iloc[0]
    assert abs(tk["clv"] - (0.53 - 0.50 - 0.0125)) < 1e-9
    mean, lo, hi = cluster_bootstrap(bets)
    assert lo < mean < hi
    assert summarize(bets).iloc[0]["注数"] == 41
    g = gate_status(db, {"min_bets": 30})
    assert not g["ok"] and "live-check" in g["reason"]
    db.insert_rows("live_checks", [{"created_utc": utcnow_iso(), "ok": 1, "details": []}])
    assert gate_status(db, {"min_bets": 30})["ok"]
    assert not gate_status(db, {"min_bets": 300})["ok"]


def test_cluster_bootstrap_wider_than_naive_and_empty_report(tmp_path):
    from engpoly.reports.perf import cluster_bootstrap, perf_report

    rng = np.random.default_rng(1)
    clv = rng.normal(0.01, 0.05, 60)
    bets = pd.DataFrame({"match_key": np.repeat([f"m{i}" for i in range(60)], 3), "clv": np.repeat(clv, 3)})
    _, lo, hi = cluster_bootstrap(bets, n=3000)
    idx = rng.integers(0, len(bets), size=(3000, len(bets)))
    naive = bets["clv"].to_numpy()[idx].mean(axis=1)
    assert (hi - lo) > 1.4 * (np.quantile(naive, 0.975) - np.quantile(naive, 0.025))
    text, path = perf_report(DB(tmp_path / "t.db"), "paper", tmp_path, "x")
    assert path is None and "还没有" in text


def test_position_parse_failure_is_not_zero(tmp_path, monkeypatch):
    db = DB(tmp_path / "t.db")
    fc = FakeClient()
    fc.list_positions = lambda market=None: [SimpleNamespace(weird="t1", qty=12.0)]   # 字段名认不出
    monkeypatch.delenv("POLYMARKET_WALLET_ADDRESS", raising=False)
    old = iso(pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=30))
    db.insert_rows("orders", [order("x", mode="live", status="live_error", created_utc=old, order_kind="taker")])
    ex = Executor(db, "live", {}, client=fc)
    assert ex._position_size(fc, "c1", "t1") is None
    ex.reconcile_live()
    assert db.query("SELECT status FROM orders").iloc[0, 0] == "live_error"   # 解析不出：继续按全额计


def test_windows_file_lock_fallback(tmp_path, monkeypatch):
    from engpoly.utils import locks

    monkeypatch.setattr(locks, "fcntl", None)
    p = tmp_path / "w.lock"
    a = locks.FileLock(p, stale_seconds=600)
    assert a.acquire() and not locks.FileLock(p, stale_seconds=600).acquire()
    old = time.time() - 700
    os.utime(p, (old, old))
    b = locks.FileLock(p, stale_seconds=600)
    assert b.acquire()                     # 过期锁当场接管（wait=0 也成功）
    a.release()                            # 令牌不同：不删别人的锁
    assert p.exists() and not locks.FileLock(p, stale_seconds=600).acquire()
    b.release()
    assert not p.exists()


# ---------------------------------------------------------------- A9：绩效报表
def test_fill_rate_counts_bets_not_order_rows(tmp_path):
    """同一代币反复挂撤 5 行订单、其中 1 行成交：按注算是 1 注里成交 1 注（不是 5 行里 1 行）。"""
    from engpoly.reports.perf import fill_rate, fill_rate_detail, fill_rate_table, perf_report

    db = DB(tmp_path / "t.db")
    t0 = NOW - pd.Timedelta(hours=3)
    rows = []
    for k in range(4):        # 4 行撤单（各在簿 10 分钟），确认没成交
        rows.append(order(f"c{k}", status="paper_cancelled", fill_rule="trade", filled_size=0.0, pnl=0.0,
                          created_utc=iso(t0 + pd.Timedelta(minutes=15 * k)),
                          cancelled_utc=iso(t0 + pd.Timedelta(minutes=15 * k + 10)),
                          fill_checked_utc=utcnow_iso(), settled_utc=utcnow_iso()))
    rows.append(order("f", status="paper_filled", fill_rule="trade", filled_size=10.0, pnl=5.0, closing_price=0.49,
                      closing_source="shadow_close", created_utc=iso(t0 + pd.Timedelta(minutes=60)),
                      fill_checked_utc=iso(t0 + pd.Timedelta(minutes=90)), settled_utc=utcnow_iso()))
    rows.append(order("other", token_id="t2", status="paper_expired", fill_rule="trade", filled_size=0.0, pnl=0.0,
                      created_utc=iso(t0), cancelled_utc=iso(t0 + pd.Timedelta(hours=1)), fill_checked_utc=utcnow_iso(),
                      settled_utc=utcnow_iso()))
    rows.append(order("v11", token_id="t3", status="paper_filled", fill_rule="through", filled_size=10.0, pnl=1.0,
                      settled_utc=utcnow_iso()))                       # 旧规则：不计
    db.insert_rows("orders", rows)
    assert fill_rate(db, "paper") == (1, 2)
    d = fill_rate_detail(db, "paper")
    assert d["orders"] == 6 and d["bets"] == 2 and d["filled_bets"] == 1
    assert d["hours_on_book"] == pytest.approx(4 * 10 / 60 + 0.5 + 1.0, abs=0.01)
    tab = fill_rate_table(db, "paper")
    assert tab["注数"].sum() == 2 and tab["有成交"].sum() == 1 and tab["订单行数"].sum() == 6
    text, path = perf_report(db, "paper", tmp_path, "x")
    assert "引擎版本 ≥ 1.2" in text and "纸面成交规则 trade" in text and "已结算 2 注（6 行订单），其中有成交 1 注" in text
    assert "按收盘价来源" in text and "shadow_close" in text and "天然不为正" in text


def test_too_late_plan_writes_no_order_row(tmp_path):
    db = DB(tmp_path / "t.db")
    ex = Executor(db, "paper", {"paper_fill_rule": "trade"})
    before = len(db.query("SELECT * FROM orders"))
    r = ex.place(plan(kickoff_utc=pd.Timestamp.now(tz="UTC") + pd.Timedelta(minutes=3)))
    assert r["status"] == "skipped_too_late"
    assert len(db.query("SELECT * FROM orders")) == before == 0
    ok = ex.place(plan(kickoff_utc=pd.Timestamp.now(tz="UTC") + pd.Timedelta(minutes=30)))
    assert ok["status"] == "paper_open" and len(db.query("SELECT * FROM orders")) == 1


# ---------------------------------------------------------------- A10：持仓接口 v2
def test_positions_fallback_uses_data_api_v2(tmp_path, monkeypatch):
    """SDK 查不了持仓时改用公开 Data API：v1 /positions 已下线（410），v2 返回 {data, pagination}，股数在 current_size。"""
    from engpoly.utils import http

    class NoPositionsClient(FakeClient):
        list_positions = None                     # 这个“SDK”没有持仓接口

    db = DB(tmp_path / "t.db")
    fc = NoPositionsClient()
    monkeypatch.setenv("POLYMARKET_WALLET_ADDRESS", "0xwallet")
    calls = []
    pages = {None: {"data": [{"token_id": "t1", "condition_id": "c1", "current_size": 4.0, "total_size": 0.0}],
                    "pagination": {"limit": 100, "offset": 0, "has_more": True, "next_cursor": "C2"}},
             "C2": {"data": [{"token_id": "t2", "condition_id": "c2", "current_size": 1.5, "total_size": 9.0}],
                    "pagination": {"limit": 100, "offset": 100, "has_more": False, "next_cursor": None}}}

    def fake_get(url, params=None, **kw):
        calls.append((url, dict(params)))
        assert url.endswith("/v2/positions") and params["user"] == "0xwallet" and "offset" not in params
        return pages[params.get("cursor")]

    monkeypatch.setattr(http, "get_json", fake_get)
    ex = Executor(db, "live", {}, client=fc)
    assert ex.list_positions(fc) == [("t1", 4.0), ("t2", 1.5)] and len(calls) == 2
    assert ex._position_size(fc, "c1", "t2") == 1.5
    # 条目里认不出股数：返回 None（不能当成 0 股）
    pages[None] = {"data": [{"token_id": "t1", "weird": 3}], "pagination": {"has_more": False}}
    assert ex.list_positions(fc) is None
    # 接口挂了：也是 None
    monkeypatch.setattr(http, "get_json", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("410")))
    assert ex.list_positions(fc) is None
