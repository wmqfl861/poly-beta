from __future__ import annotations

import market as M
import pytest
from polysoccer import report as R
from polysoccer.rules import STAKE
from polysoccer.scan import scan
from polysoccer.settle import closing_price, settle

BTTS = M.LISTINGS["btts"]


def trade(hours: float, token: str, side: str, price: float, size: float) -> dict:
    return {"time": int(M.before(hours).timestamp()), "token": token, "side": side, "price": price, "size": size}


def with_take(store) -> M.Market:
    market = M.Market()
    market.shift = {"btts": -0.09}
    scan(store, market, M.before(20), ["es2"])
    return market


def with_bid(store) -> tuple[M.Market, dict]:
    market = M.Market()
    market.half = {"btts": 0.03}
    market.shift = {"btts": -0.07}
    scan(store, market, M.before(20), ["es2"])
    (bid,) = store.rows("SELECT * FROM bets")
    return market, dict(bid)


def bet(store) -> dict:
    return dict(store.rows("SELECT * FROM bets ORDER BY id")[0])


def test_a_late_scan_is_the_close(store):
    market = with_take(store)
    market.shift = {"btts": -0.02}
    scan(store, market, M.before(0.5), ["es2"])
    done = settle(store, market, M.before(-3))
    row = store.rows("SELECT close, close_from FROM contracts WHERE yes=?", (BTTS.yes,))[0]
    assert row["close_from"] == "scan" and row["close"] == pytest.approx(market.true[BTTS.yes] - 0.02, abs=2e-3)
    assert done.closes > 40 and ("prices", BTTS.yes) not in market.asked


def test_otherwise_the_price_history_is(store):
    market = with_take(store)
    at = [int(M.before(h).timestamp()) for h in (2, 0.4, 0.2, 0.1, 0.005)]
    market.history[BTTS.yes] = list(zip(at, (0.40, 0.44, 0.45, 0.48, 0.90), strict=True))
    assert closing_price(market, BTTS.yes, M.KICKOFF) == 0.45  # not the last seconds, not two hours ago
    market.history[BTTS.yes] = market.history[BTTS.yes][:1]
    assert closing_price(market, BTTS.yes, M.KICKOFF) == 0.40
    settle(store, market, M.before(-3))
    assert store.rows("SELECT close, close_from FROM contracts WHERE yes=?", (BTTS.yes,))[0]["close"] == 0.40


def test_a_price_that_never_was_is_given_up_after_two_days(store):
    market = with_take(store)
    settle(store, market, M.before(-3))
    assert store.rows("SELECT close_from FROM contracts WHERE yes=?", (BTTS.yes,))[0]["close_from"] is None
    settle(store, market, M.before(-72))
    market.asked.clear()
    settle(store, market, M.before(-73))
    assert not [a for a in market.asked if a[0] == "prices"]


def test_pays_what_polymarket_paid(store):
    market = with_take(store)
    settle(store, market, M.before(-3))
    assert bet(store)["state"] == "open"  # not resolved yet: nothing is assumed from anywhere else
    market.paid = {BTTS.yes: 1.0}
    market.history[BTTS.yes] = [(int(M.before(0.3).timestamp()), 0.47)]
    settle(store, market, M.before(-4))
    row = bet(store)
    assert (row["state"], row["paid"], row["close"]) == ("settled", 1.0, 0.47)


def test_a_match_called_off_pays_half(store):
    market = with_take(store)
    market.paid = {BTTS.yes: 0.5}
    settle(store, market, M.before(-30))
    assert bet(store)["paid"] == 0.5


def test_no_side_is_turned_around(store):
    market = M.Market()
    market.shift = {"btts": 0.09}
    scan(store, market, M.before(20), ["es2"])
    assert bet(store)["side"] == "no"
    market.paid = {BTTS.yes: 0.0}
    market.history[BTTS.yes] = [(int(M.before(0.3).timestamp()), 0.55)]
    settle(store, market, M.before(-4))
    assert bet(store)["paid"] == 1.0 and bet(store)["close"] == pytest.approx(0.45)


def test_a_bid_fills_from_what_others_sold_at_its_price(store):
    market, bid = with_bid(store)
    price = bid["price"]
    market.done[BTTS.condition] = [
        trade(21, BTTS.yes, "SELL", price, 999),  # before it stood
        trade(15, BTTS.yes, "SELL", price + 0.01, 999),  # somebody bid more
        trade(14, BTTS.yes, "BUY", price, 999),  # a purchase takes offers, not bids
        trade(13, BTTS.yes, "SELL", price, 10),
        trade(12, BTTS.no, "BUY", 1 - price, 7),  # buying no at 1 - p is selling yes at p
        trade(-1, BTTS.yes, "SELL", price, 999),  # the match is on
    ]
    settle(store, market, M.before(-1))
    row = bet(store)
    assert row["filled"] == pytest.approx(17) and row["state"] == "open" and row["cost"] == price  # no fee
    market.paid = {BTTS.yes: 1.0}
    settle(store, market, M.before(-3))
    assert bet(store)["state"] == "settled"


def test_the_queue_goes_first(store):
    market, bid = with_bid(store)
    store.change("UPDATE bets SET queue=100")
    market.done[BTTS.condition] = [trade(13, BTTS.yes, "SELL", bid["price"], 103)]
    settle(store, market, M.before(-1))
    assert bet(store)["state"] == "unfilled"  # three shares left over are fewer than an order may have


def test_one_stake_in_all_however_often_the_bid_moved(store):
    market, bid = with_bid(store)
    market.shift = {"btts": -0.09}
    scan(store, market, M.before(18), ["es2"])
    market.done[BTTS.condition] = [
        trade(19, BTTS.yes, "SELL", 0.01, 30),
        trade(10, BTTS.yes, "SELL", 0.01, 999),
    ]
    settle(store, market, M.before(-1))
    rows = store.rows("SELECT * FROM bets")
    assert rows[0]["filled"] == pytest.approx(30)
    assert sum(r["filled"] * r["cost"] for r in rows) == pytest.approx(STAKE)


def test_trouble_with_one_source_leaves_the_rest(store):
    market, _ = with_bid(store)
    market.broken = {"trades", "prices"}
    market.paid = {BTTS.yes: 1.0}
    done = settle(store, market, M.before(-3))
    assert len(done.problems) == 2 and done.paid == 1
    assert bet(store)["state"] == "open"  # whether it was bought is not known yet


# ----------------------------------------------------------------------- report
def test_report_says_how_far_the_price_came(store):
    market = M.Market()
    market.shift = {"btts": -0.06, "team-total-home-1pt5": 0.06}
    scan(store, market, M.before(20), ["es2"])
    market.shift = {"btts": -0.03, "team-total-home-1pt5": 0.03}
    scan(store, market, M.before(0.5), ["es2"])
    settle(store, market, M.before(-3))
    rows = R.movement_rows(store)
    from polybeta.core import evidence

    closed = [r for r in rows if r["close"] is not None]
    slope = evidence.movement(*([r[k] for r in closed] for k in ("fair", "mid", "close", "match")))
    assert slope.value == pytest.approx(0.5, abs=0.06)
    text = R.report(store)
    assert "单队进球" in text and "样本不够（1/100 场）" in text and "吃单" in text


def test_report_leaves_out_quotes_from_before_a_new_date(store):
    scan(store, M.Market(), M.before(20), ["es2"])
    assert R.movement_rows(store)
    store.change("UPDATE matches SET kickoff='2027-01-20T17:30:00+00:00'")
    assert not R.movement_rows(store)


def test_report_keeps_versions_apart_and_warns_about_changed_code(store):
    scan(store, M.Market(), M.before(20), ["es2"])
    assert "还没有扫描记录" in R.report(store, "anchor-0")
    scan(store, M.Market(), M.before(19), ["es2"])
    assert "不同的代码" not in R.report(store)
    store.change("UPDATE scans SET code='other' WHERE id=1")
    assert "2 份不同的代码" in R.report(store)
