from __future__ import annotations

import market as M
import numpy as np
import pytest
from polysoccer import report as R
from polysoccer.rules import STAKE
from polysoccer.scan import scan
from polysoccer.settle import closing_price, settle
from polysoccer.store import stamp

BTTS = M.LISTINGS["btts"]


def trade(hours: float, token: str, side: str, price: float, size: float) -> dict:
    return {"time": int(M.before(hours).timestamp()), "token": token, "side": side, "price": price, "size": size}


def with_take(store) -> M.Market:
    market = M.Market()
    market.shift = {"btts": -0.12}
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


def close_of(store) -> tuple:
    row = store.rows("SELECT close, close_from FROM contracts WHERE yes=?", (BTTS.yes,))[0]
    return row["close"], row["close_from"]


@pytest.mark.parametrize(
    "hours, half, source",
    [(0.7, 0.01, "scan"), (0.9, 0.01, "history"), (0.5, 0.05, "scan"), (0.5, 0.2, "history")],
)
def test_only_a_late_look_at_a_sound_book_is_the_close(store, hours, half, source):
    """An hour before is too early, and the middle of 0.2 and 0.6 is nobody's price."""
    market = with_take(store)
    market.half = {"btts": half}
    scan(store, market, M.before(hours), ["es2"])
    market.history[BTTS.yes] = [(int(M.before(0.3).timestamp()), 0.44)]
    settle(store, market, M.before(-3))
    assert close_of(store)[1] == source and (source == "scan" or close_of(store)[0] == 0.44)


def test_a_look_after_a_kickoff_that_was_moved_up_is_not_the_close(store):
    market = with_take(store)
    scan(store, market, M.before(0.4), ["es2"])
    store.change("UPDATE matches SET kickoff=?", (stamp(M.before(0.6)),))  # by then it was on
    market.history[BTTS.yes] = [(int(M.before(0.8).timestamp()), 0.44)]
    settle(store, market, M.before(-3))
    assert close_of(store) == (0.44, "history")


def test_a_bet_made_for_another_kickoff_has_no_close(store):
    market = with_take(store)
    store.change("UPDATE matches SET kickoff=?", (stamp(M.before(-48)),))
    market.history[BTTS.yes] = [(int(M.before(-47.7).timestamp()), 0.44)]
    market.paid = {BTTS.yes: 1.0}
    settle(store, market, M.before(-52))
    assert close_of(store)[0] == 0.44 and bet(store)["paid"] == 1.0 and bet(store)["close"] is None


def test_a_close_that_comes_in_after_the_payout_reaches_the_bet(store):
    market = with_take(store)
    market.paid = {BTTS.yes: 1.0}
    market.broken = {"prices"}
    settle(store, market, M.before(-3))
    assert bet(store)["state"] == "settled" and bet(store)["close"] is None
    market.broken = set()
    market.history[BTTS.yes] = [(int(M.before(0.3).timestamp()), 0.47)]
    done = settle(store, market, M.before(-24))
    assert bet(store)["close"] == 0.47 and bet(store)["paid"] == 1.0 and done.bets == 0


def test_history_that_is_down_does_not_keep_the_scans_closes_out(store):
    market = with_take(store)
    late = {i.yes for i in list(M.LISTINGS.values())}
    scan(store, market, M.before(0.5), ["es2"])
    # Twenty contracts without a late look come first, and none of them can be read.
    early = sorted(late)[:20]
    store.change(f"UPDATE quotes SET slot=4 WHERE slot=5 AND yes IN ({','.join('?' * 20)})", early)
    market.broken = {"prices"}
    done = settle(store, market, M.before(-3))
    rows = store.rows(
        "SELECT q.yes, c.close FROM quotes q JOIN contracts c ON c.yes=q.yes WHERE q.slot=5 AND q.bid IS NOT NULL"
    )
    assert rows and all(r["close"] is not None for r in rows) and len(done.problems) == 1
    assert len([a for a in market.asked if a[0] == "prices"]) == 5


def test_a_scan_can_record_while_settle_is_reading(tmp_path):
    from polysoccer.store import Store

    path = tmp_path / "s.sqlite"
    mine, other = Store(path), Store(path)
    other.db.execute("PRAGMA busy_timeout=0")
    market = with_take(mine)
    market.paid = {i.yes: 1.0 for i in M.LISTINGS.values()}
    market.history = {i.yes: [(int(M.before(0.3).timestamp()), 0.4)] for i in M.LISTINGS.values()}
    written = []

    def between(real):
        def ask(*args, **kwargs):
            other.add("scans", at="x", version="x", code="x")  # raises when the file is locked
            other.save()
            written.append(real.__name__)
            return real(*args, **kwargs)

        return ask

    for name in ("prices", "payouts", "trades"):
        setattr(market, name, between(getattr(market, name)))
    mine.change("UPDATE bets SET style='make', filled=NULL")
    mine.save()
    settle(mine, market, M.before(-3))
    assert {"prices", "payouts", "trades"} == set(written)
    mine.close(), other.close()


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
    market.shift = {"btts": 0.12}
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
        trade(1.0, BTTS.yes, "SELL", price, 999),  # it ran out at an hour and a quarter
        trade(-1, BTTS.yes, "SELL", price, 999),  # the match is on
    ]
    settle(store, market, M.before(-1))
    row = bet(store)
    assert row["filled"] == pytest.approx(17) and row["state"] == "open" and row["cost"] == price  # no fee
    market.paid = {BTTS.yes: 1.0}
    settle(store, market, M.before(-3))
    assert bet(store)["state"] == "settled"


def test_a_bid_ends_with_a_kickoff_that_was_moved_up(store):
    market, bid = with_bid(store)
    store.change("UPDATE matches SET kickoff=?", (stamp(M.before(5)),))
    market.done[BTTS.condition] = [
        trade(6, BTTS.yes, "SELL", bid["price"], 10),
        trade(4, BTTS.yes, "SELL", bid["price"], 999),
    ]
    settle(store, market, M.before(-1))
    assert bet(store)["filled"] == pytest.approx(10) and bet(store)["until"] == stamp(M.before(5))


def test_a_bid_nobody_withdrew_is_dated_by_when_it_ran_out(store):
    market, _ = with_bid(store)
    settle(store, market, M.before(-1))
    assert bet(store)["until"] == stamp(M.before(1.25))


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
    scan_at = lambda hours, off: (  # noqa: E731
        market.shift.update({"btts": -off, "team-total-home-1pt5": off}),
        scan(store, market, M.before(hours), ["es2"]),
    )
    scan_at(20, 0.06)
    scan_at(19, 0.06)
    scan_at(0.5, 0.03)
    settle(store, market, M.before(-3))
    rows = R.movement_rows(store)
    assert {r["slot"] for r in rows} == {1}  # the last look is the close, not a start
    assert R._came_round(rows, "close").value == pytest.approx(0.5, abs=0.06)
    text = R.report(store)
    assert "单队进球" in text and "样本不够（1/100 场）" in text and "吃单" in text


def test_what_goes_back_by_the_next_look_is_not_counted(store):
    """The first look was three cents off and the price was right again an hour later."""
    market = M.Market()
    market.shift = {"btts": -0.03}
    scan(store, market, M.before(20), ["es2"])
    market.shift = {}
    for hours in (19, 0.5):
        scan(store, market, M.before(hours), ["es2"])
    settle(store, market, M.before(-3))
    assert abs(R._came_round(R.movement_rows(store), "close").value) < 0.01


def test_a_second_look_that_is_the_close_or_a_wide_first_one_counts_for_nothing(store):
    market = M.Market()
    market.half = {"btts": 0.07}
    scan(store, market, M.before(2), ["es2"])
    scan(store, market, M.before(0.5), ["es2"])
    settle(store, market, M.before(-3))
    rows = R.movement_rows(store)
    assert rows and BTTS.yes not in {r["yes"] for r in rows}
    assert all(r["later"] is None for r in rows) and "| — | — |" in R.report(store)


def test_last_hour_quotes_do_not_start_a_row(store):
    scan(store, M.Market(), M.before(0.9), ["es2"])
    assert store.rows("SELECT 1 FROM quotes") and not R.movement_rows(store)


@pytest.mark.parametrize("share, said", [(0.0, "证明没用"), (0.02, "证明没用"), (0.4, "有优势")])
def test_one_verdict_on_all_markets_together(share, said):
    rng = np.random.default_rng(1)
    rows = []
    for match in range(130):
        for _ in range(8):
            mid, later, gap = 0.5, 0.5 + rng.normal(0, 0.005), rng.normal(0, 0.02)
            close = later + share * gap + rng.normal(0, 0.01)
            rows.append(
                {"match": match, "when": match, "mid": mid, "fair": mid + gap, "later": later, "close": close,
                 "paid": None, "family": "btts"}
            )  # fmt: skip
    assert R.movement_verdict(rows) == f"{said}（第 100 场时）"
    assert "结论" not in R.movement_table(rows)[0]


def test_a_bid_counts_for_what_was_bought():
    row = {"cost": 0.4, "match": "a"}
    rows = [{**row, "filled": 5, "close": 0.45}, {**row, "filled": 50, "close": 0.39, "match": "b"}]
    assert R.closing_value(rows).value == pytest.approx((5 * 0.05 - 50 * 0.01) / 55)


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
