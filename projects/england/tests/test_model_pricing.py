"""完全按自己的模型定价：Pinnacle 只作参考和标注；订单记下参考概率和定价方式；绩效按差距分档。"""
from __future__ import annotations

import pandas as pd

from engpoly.betting.executor import Executor, OrderPlan
from engpoly.betting.planner import evaluate_game, plan_orders
from engpoly.data.polymarket import PolyGame, PolyMarket, PolyOutcome, parse_book
from engpoly.model.markets import Selection
from engpoly.model.pipeline import MatchForecast
from engpoly.model.score_matrix import dc_matrix
from engpoly.reports import perf
from engpoly.storage import DB


def _fc(lam_model, lam_market, pricing="model"):
    mat = dc_matrix(*lam_model, -0.05, 10)
    return MatchForecast(inputs=None, lam_base=lam_model, lam_model=lam_model, lam_market=lam_market,
                         lam_final=lam_model, rho=-0.05, p_red=(0.0, 0.0), matrix=mat, uncertain=False,
                         notes=[], items=[], pricing=pricing)


def _game():
    pm = PolyMarket(market_id="m", condition_id="c", slug="s", event_slug="e", question="Will Arsenal win?",
                    group_item_title="Arsenal", market_type="moneyline", line=None,
                    outcomes=[PolyOutcome("Yes", "tok", Selection("home_win", label="Arsenal 胜"))])
    g = PolyGame(base_slug="epl-ars-che", sport="epl", title="Arsenal vs Chelsea", home="Arsenal", away="Chelsea",
                 kickoff_utc=pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=5))
    g.markets = [pm]
    return g


BOOK = {"tok": parse_book({"asset_id": "tok", "bids": [{"price": "0.40", "size": "500"}],
                           "asks": [{"price": "0.42", "size": "500"}]})}
CFG = {"min_edge": {"moneyline": 0.025}, "min_ev": 0.04, "order_mode": "maker", "require_bookmaker": False,
       "flag_gap_vs_book": [0.05, 0.10], "max_model_gap": 0.20}


def test_model_pricing_trades_without_bookmaker_and_flags_big_gaps():
    # 模型：主胜约 0.53；Pinnacle 参考：主胜约 0.41（与 Polymarket 一致）
    fc = _fc((1.9, 1.0), (1.3, 1.1))
    c = evaluate_game(_game(), fc, BOOK, CFG)[0]
    assert c.p > 0.5 and abs(c.p_book - 0.41) < 0.05
    assert c.order_kind in ("maker", "taker")                 # 按模型价下单
    assert c.note.startswith("⚠⚠ 与 Pinnacle 相差 +")        # 差 ≥ 10 个点
    fc2 = _fc((1.9, 1.0), None)                               # 没有庄家数据也能交易
    assert evaluate_game(_game(), fc2, BOOK, CFG)[0].order_kind != "none"
    strict = dict(CFG, require_bookmaker=True)
    assert evaluate_game(_game(), fc2, BOOK, strict)[0].order_kind == "none"


def test_orders_record_reference_probability_and_pricing(tmp_path):
    fc = _fc((1.9, 1.0), (1.3, 1.1))
    g = _game()
    cands = evaluate_game(g, fc, BOOK, CFG)

    class Risk:
        def clip(self, match_key, items):
            return [usd for _, usd, _ in items]

    plans = plan_orders(g, fc, cands, dict(CFG, kelly_fraction=0.25, max_bet_frac=0.02), Risk(), 1000.0, {}, set(), "EPL")
    assert plans and plans[0].pricing == "model" and abs(plans[0].p_book - cands[0].p_book) < 1e-12
    db = DB(tmp_path / "t.db")
    row = Executor(db, "paper", {"paper_fill_rule": "through"}).place(plans[0], BOOK["tok"])
    got = db.query("SELECT p_book, pricing FROM orders WHERE order_ref=?", (row["order_ref"],)).iloc[0]
    assert got["pricing"] == "model" and abs(got["p_book"] - plans[0].p_book) < 1e-9


def test_flagged_order_survives_rescan(tmp_path):
    """A2：模型和 Pinnacle 差 ≥ 10 点（⚠⚠），连续扫两次：第一次挂单，第二次复核不撤、不加单。"""
    from engpoly.betting import ledger
    from engpoly.betting.planner import review_open_orders

    fc = _fc((1.9, 1.0), (1.3, 1.1))
    g = _game()
    db = DB(tmp_path / "t.db")
    ex = Executor(db, "paper", {"paper_fill_rule": "through"})
    cfg = dict(CFG, kelly_fraction=0.25, max_bet_frac=0.02)

    class Risk:
        def clip(self, match_key, items):
            return [usd for _, usd, _ in items]

    for _ in range(2):
        rows_open = ledger.resting(ledger.load_orders(db, "paper", match_key=g.match_key, unsettled=True))
        cands = evaluate_game(g, fc, BOOK, cfg)
        assert cands[0].note.startswith("⚠⚠") and cands[0].skip == "" and cands[0].order_kind == "maker"
        cancels, kept = review_open_orders(rows_open, cands, cfg)
        assert cancels == []
        for pl in plan_orders(g, fc, cands, cfg, Risk(), 1000.0, {}, kept, "EPL"):
            ex.place(pl, BOOK.get(pl.token_id))
    rows = db.query("SELECT status FROM orders")
    assert len(rows) == 1 and rows["status"].iloc[0] == "paper_open"


def test_gap_bucket():
    assert perf.gap_bucket(0.50, None) == "无 Pinnacle 参考"
    assert perf.gap_bucket(0.50, 0.49) == "差 < 2.5 点"
    assert perf.gap_bucket(0.50, 0.46) == "差 2.5–5 点"
    assert perf.gap_bucket(0.50, 0.43) == "差 5–10 点"
    assert perf.gap_bucket(0.50, 0.30) == "差 ≥ 10 点"
