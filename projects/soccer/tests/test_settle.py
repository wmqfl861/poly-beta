from __future__ import annotations

import market as M
import numpy as np
import pytest
from polysoccer import report as R
from polysoccer.rules import STAKE
from polysoccer.scan import scan
from polysoccer.settle import closing_price, settle
from polysoccer.store import stamp

from polybeta.core import Unavailable

FIRST = M.LISTINGS["first-to-score-home"]


def trade(hours: float, token: str, side: str, price: float, size: float) -> dict:
    return {"time": int(M.before(hours).timestamp()), "token": token, "side": side, "price": price, "size": size}


def with_bid(store) -> tuple[M.Market, dict]:
    market = M.Market(half=0.005)
    market.half = {"first-to-score-home": 0.03}
    market.shift = {"first-to-score-home": -0.03}
    scan(store, market, M.before(20), ["es2"])
    (bid,) = store.rows("SELECT * FROM bets")
    return market, dict(bid)


def bought(store) -> M.Market:
    """A bid that somebody sold to."""
    market, bid = with_bid(store)
    market.done[FIRST.condition] = [trade(15, FIRST.yes, "SELL", bid["price"], 999)]
    return market


def bet(store) -> dict:
    return dict(store.rows("SELECT * FROM bets ORDER BY id")[0])


def test_a_late_scan_is_the_close(store):
    market = bought(store)
    market.shift = {"first-to-score-home": -0.02}
    scan(store, market, M.before(0.5), ["es2"])
    done = settle(store, market, M.before(-3))
    row = store.rows("SELECT close, close_from FROM contracts WHERE yes=?", (FIRST.yes,))[0]
    assert row["close_from"] == "scan" and row["close"] == pytest.approx(market.true[FIRST.yes] - 0.02, abs=2e-3)
    assert done.closes > 40 and ("prices", FIRST.yes) not in market.asked


def close_of(store) -> tuple:
    row = store.rows("SELECT close, close_from FROM contracts WHERE yes=?", (FIRST.yes,))[0]
    return row["close"], row["close_from"]


@pytest.mark.parametrize(
    "hours, half, source",
    [(0.7, 0.01, "scan"), (0.9, 0.01, "history"), (0.5, 0.05, "scan"), (0.5, 0.2, "history")],
)
def test_only_a_late_look_at_a_sound_book_is_the_close(store, hours, half, source):
    """An hour before is too early, and the middle of 0.2 and 0.6 is nobody's price."""
    market = bought(store)
    market.half = {"first-to-score-home": half}
    scan(store, market, M.before(hours), ["es2"])
    market.history[FIRST.yes] = [(int(M.before(0.3).timestamp()), 0.50)]
    settle(store, market, M.before(-3))
    assert close_of(store)[1] == source and (source == "scan" or close_of(store)[0] == 0.50)


def test_a_look_after_a_kickoff_that_was_moved_up_is_not_the_close(store):
    market = bought(store)
    scan(store, market, M.before(0.4), ["es2"])
    store.change("UPDATE matches SET kickoff=?", (stamp(M.before(0.6)),))  # by then it was on
    market.history[FIRST.yes] = [(int(M.before(0.8).timestamp()), 0.50)]
    settle(store, market, M.before(-3))
    assert close_of(store) == (0.50, "history")


def test_a_bet_made_for_another_kickoff_has_no_close(store):
    market = bought(store)
    store.change("UPDATE matches SET kickoff=?", (stamp(M.before(-48)),))
    market.history = market.quoted(-47.7) | {FIRST.yes: [(int(M.before(-47.7).timestamp()), 0.50)]}
    market.paid = {FIRST.yes: 1.0}
    settle(store, market, M.before(-52))
    assert close_of(store)[0] == 0.50 and bet(store)["paid"] == 1.0 and bet(store)["close"] is None


def test_a_close_that_comes_in_after_the_payout_reaches_the_bet(store):
    market = bought(store)
    market.paid = {FIRST.yes: 1.0}
    market.broken = {"prices"}
    settle(store, market, M.before(-3))
    assert bet(store)["state"] == "settled" and bet(store)["close"] is None
    market.broken = set()
    market.history[FIRST.yes] = [(int(M.before(0.3).timestamp()), 0.53)]
    done = settle(store, market, M.before(-24))
    assert bet(store)["close"] == 0.53 and bet(store)["paid"] == 1.0 and done.bets == 0


def test_history_that_is_down_does_not_keep_the_scans_closes_out(store):
    market = bought(store)
    scan(store, market, M.before(0.5), ["es2"])
    # Twenty contracts have no late look, so their closes would come from the history.
    early = sorted(i.yes for i in M.LISTINGS.values())[:20]
    store.change(f"UPDATE quotes SET slot=4 WHERE slot=5 AND yes IN ({','.join('?' * 20)})", early)
    market.broken = {"prices"}
    done = settle(store, market, M.before(-3))
    rows = store.rows(
        "SELECT q.yes, c.close FROM quotes q JOIN contracts c ON c.yes=q.yes WHERE q.slot=5 AND q.bid IS NOT NULL"
    )
    assert rows and all(r["close"] is not None for r in rows) and len(done.problems) == 1
    assert len([a for a in market.asked if a[0] == "prices"]) == 5  # then it is left alone


def test_contracts_without_an_answer_do_not_hold_up_the_rest(store):
    """The same few come first every day: they must neither use up the run nor stay for ever."""
    market = bought(store)
    main = {i.yes for i in M.LISTINGS.values() if i.contract.anchors}
    tokens = [r["yes"] for r in store.rows("SELECT yes FROM contracts") if r["yes"] not in main]
    market.history = market.quoted(0.3)
    market.refused = set(tokens[:10])
    settle(store, market, M.before(-3))
    closes = "SELECT close_from, COUNT(*) n FROM contracts WHERE yes IN (SELECT yes FROM quotes) GROUP BY 1 ORDER BY 1"
    far = sum(not 0.05 <= market.true[t] <= 0.95 for t in tokens[10:])  # where nothing can be told
    rest = [("history", len(tokens) - 10 - far), ("unsure", far)]
    assert [tuple(r) for r in store.rows(closes)] == [(None, 10), *rest]
    settle(store, market, M.before(-3 * 24))
    assert store.rows(closes)[0]["n"] == 10  # may still come
    some, market.refused = market.refused, set(market.true)
    settle(store, market, M.before(-8 * 24))
    assert store.rows(closes)[0]["n"] == 10  # nothing at all was answered: it may be how we ask
    market.refused = some
    settle(store, market, M.before(-8 * 24))
    assert [tuple(r) for r in store.rows(closes)] == [rest[0], ("none", 10), rest[1]]


def many_bids(store, market: M.Market) -> list[str]:
    """The bid of ``with_bid`` on every contract."""
    (row,) = store.rows("SELECT * FROM bets WHERE style='make'")
    fields = {k: row[k] for k in row.keys() if k not in ("id", "yes", "token")}
    others = [i for i in M.LISTINGS.values() if not i.contract.anchors and i.yes != FIRST.yes]
    known = {r["yes"] for r in store.rows("SELECT yes FROM contracts")}
    for item in others:
        if item.yes in known:
            store.add("bets", yes=item.yes, token=item.yes, **fields)
    return [r["condition"] for r in store.rows("SELECT condition FROM contracts WHERE yes IN (SELECT yes FROM bets)")]


def test_bids_without_an_answer_do_not_hold_up_the_rest(store):
    market, _ = with_bid(store)
    conditions = many_bids(store, market)
    market.refused = set(conditions[:10])
    states = "SELECT state, COUNT(*) n FROM bets GROUP BY 1 ORDER BY 1"
    settle(store, market, M.before(-3))
    assert [tuple(r) for r in store.rows(states)] == [("open", 10), ("unfilled", len(conditions) - 10)]
    assert settle(store, market, M.before(-8 * 24)).void == 0  # nothing else was answered
    store.change("UPDATE bets SET state='open', filled=NULL WHERE id=(SELECT MAX(id) FROM bets)")
    done = settle(store, market, M.before(-8 * 24))
    assert done.void == 10 and [r["state"] for r in store.rows(states)] == ["unfilled", "void"]
    assert "另有 10 张挂单" in R.report(store)


def test_a_source_that_is_down_is_left_alone_after_five(store):
    market, _ = with_bid(store)
    many_bids(store, market)
    market.broken = {"trades"}
    done = settle(store, market, M.before(-3))
    assert len([a for a in market.asked if a[0] == "trades"]) == 5 and len(done.problems) == 1


def test_a_close_is_not_put_down_for_a_kickoff_that_has_just_moved(store):
    market = bought(store)
    market.history = market.quoted(0.3)
    real = market.prices

    def moved(*args, **kwargs):
        store.change("UPDATE matches SET kickoff=?", (stamp(M.before(-26)),))
        return real(*args, **kwargs)

    market.prices = moved
    assert settle(store, market, M.before(-3)).closes == 0
    assert not store.rows("SELECT 1 FROM contracts WHERE close_from IS NOT NULL")


def test_a_scan_can_record_while_settle_is_reading(tmp_path, monkeypatch):
    from polysoccer import settle as module
    from polysoccer.store import Store

    monkeypatch.setattr(module, "BATCH", 20)
    path = tmp_path / "s.sqlite"
    mine, other = Store(path), Store(path)
    other.db.execute("PRAGMA busy_timeout=0")
    market, _ = with_bid(mine)
    many_bids(mine, market)
    market.paid = {i.yes: 1.0 for i in M.LISTINGS.values()}
    market.history = market.quoted(0.3)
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
    mine.save()
    settle(mine, market, M.before(-3))
    assert all(written.count(name) > 1 for name in ("prices", "payouts", "trades"))
    mine.close(), other.close()


def test_otherwise_the_price_history_is(store):
    market = bought(store)
    at = [int(M.before(h).timestamp()) for h in (2, 0.4, 0.2, 0.1, 0.005)]
    market.history[FIRST.yes] = list(zip(at, (0.50, 0.52, 0.53, 0.56, 0.90), strict=True))
    assert closing_price(market, FIRST.yes, M.KICKOFF, M.before(-3)) == 0.53  # not the last seconds, not two hours ago
    market.history[FIRST.yes] = market.history[FIRST.yes][:1]
    assert closing_price(market, FIRST.yes, M.KICKOFF, M.before(-3)) == 0.50
    settle(store, market, M.before(-3))
    assert store.rows("SELECT close, close_from FROM contracts WHERE yes=?", (FIRST.yes,))[0]["close"] == 0.50


@pytest.mark.parametrize("off", [0.0, -0.03, -0.265, 0.235])
def test_half_an_offer_is_not_a_close(store, off):
    """An offer at 0.53 without a bid reads 0.265 in the history, a bid at 0.53 without an offer 0.765."""
    market = bought(store)
    worth = market.true[FIRST.yes]
    market.history[FIRST.yes] = [(int(M.before(0.3).timestamp()), worth + off)]
    market.paid = {FIRST.yes: 1.0}
    done = settle(store, market, M.before(-3))
    if abs(off) <= 0.04:
        assert close_of(store) == (worth + off, "history") and bet(store)["close"] == worth + off
    else:
        assert close_of(store) == (None, "unsure") and done.unsound == 1
        assert bet(store)["state"] == "settled" and bet(store)["close"] is None  # it still pays
    market.asked.clear()
    settle(store, market, M.before(-4))
    assert ("prices", FIRST.yes) not in market.asked


def test_a_close_waits_for_the_main_markets(store):
    """Without them nothing tells a price from half an offer. After a week it is given up."""
    market = bought(store)
    market.history[FIRST.yes] = market.quoted(0.3)[FIRST.yes]
    over = [i.yes for n, i in M.LISTINGS.items() if i.contract.anchors and i.contract.kind == "over"]
    market.refused = set(over)
    settle(store, market, M.before(-3))
    assert close_of(store) == (None, None)
    settle(store, market, M.before(-8 * 24))
    assert close_of(store) == (None, "unsure")


@pytest.mark.parametrize("days", [1, 10])
def test_one_timeout_does_not_cost_a_match_its_closes(store, days):
    market = bought(store)
    market.history[FIRST.yes] = market.quoted(0.3)[FIRST.yes]
    real, draw = market.prices, M.LISTINGS["draw"].yes

    def prices(token, *args, **kwargs):
        if token == draw:
            raise Unavailable("timeout")
        return real(token, *args, **kwargs)

    market.prices = prices
    settle(store, market, M.before(-24 * days))
    assert close_of(store) == (None, None)
    market.prices = real
    settle(store, market, M.before(-24 * days - 1))
    assert close_of(store)[1] == "history"


def test_a_main_market_without_prices_is_waited_for_and_then_done_without(store):
    """The price history has holes. What is still on its way shortly after the match may come;
    two days later the rest has to do, and two of the three results say what the third is."""
    market = bought(store)
    market.history[FIRST.yes] = market.quoted(0.3)[FIRST.yes]
    del market.history[M.LISTINGS["draw"].yes]
    settle(store, market, M.before(-0.5))
    assert close_of(store) == (None, None)
    settle(store, market, M.before(-49))
    assert close_of(store) == (pytest.approx(market.true[FIRST.yes], abs=1e-3), "history")


def test_a_long_shot_gets_no_close_from_the_history(store):
    """Half an offer of six cents is as close to what it is worth as its price is."""
    market = bought(store)
    long_shot = M.LISTINGS["team-total-away-3pt5"]
    market.history[long_shot.yes] = market.quoted(0.3)[long_shot.yes]
    settle(store, market, M.before(-3))
    row = store.rows("SELECT close, close_from FROM contracts WHERE yes=?", (long_shot.yes,))[0]
    assert tuple(row) == (None, "unsure")


def test_a_late_run_still_finds_the_close(store):
    """Minute prices are gone after a week; the five-minute ones are asked for then."""
    market = bought(store)
    market.minutes_kept = False
    market.history[FIRST.yes] = market.quoted(0.3)[FIRST.yes]
    settle(store, market, M.before(-10 * 24))
    assert close_of(store) == (pytest.approx(market.true[FIRST.yes], abs=1e-3), "history")


def test_a_price_that_never_was_is_given_up_after_two_days(store):
    market = bought(store)
    settle(store, market, M.before(-3))
    assert store.rows("SELECT close_from FROM contracts WHERE yes=?", (FIRST.yes,))[0]["close_from"] is None
    settle(store, market, M.before(-72))
    market.asked.clear()
    settle(store, market, M.before(-73))
    assert not [a for a in market.asked if a[0] == "prices"]


def test_pays_what_polymarket_paid(store):
    market = bought(store)
    settle(store, market, M.before(-3))
    assert bet(store)["state"] == "open"  # not resolved yet: nothing is assumed from anywhere else
    market.paid = {FIRST.yes: 1.0}
    market.history[FIRST.yes] = [(int(M.before(0.3).timestamp()), 0.53)]
    settle(store, market, M.before(-4))
    row = bet(store)
    assert (row["state"], row["paid"], row["close"]) == ("settled", 1.0, 0.53)


def test_a_match_called_off_pays_half(store):
    market = bought(store)
    market.paid = {FIRST.yes: 0.5}
    settle(store, market, M.before(-30))
    assert bet(store)["paid"] == 0.5


def test_no_side_is_turned_around(store):
    market = M.Market(half=0.005)
    market.half = {"first-to-score-home": 0.03}
    market.shift = {"first-to-score-home": 0.03}
    scan(store, market, M.before(20), ["es2"])
    assert bet(store)["side"] == "no"
    market.done[FIRST.condition] = [trade(15, FIRST.yes, "BUY", 1 - bet(store)["price"], 999)]
    market.paid = {FIRST.yes: 0.0}
    market.history[FIRST.yes] = [(int(M.before(0.3).timestamp()), 0.53)]
    settle(store, market, M.before(-4))
    assert bet(store)["paid"] == 1.0 and bet(store)["close"] == pytest.approx(0.47)


def test_a_bid_fills_from_what_others_sold_at_its_price(store):
    market, bid = with_bid(store)
    price = bid["price"]
    market.done[FIRST.condition] = [
        trade(21, FIRST.yes, "SELL", price, 999),  # before it stood
        trade(15, FIRST.yes, "SELL", price + 0.01, 999),  # somebody bid more
        trade(14, FIRST.yes, "BUY", price, 999),  # a purchase takes offers, not bids
        trade(13, FIRST.yes, "SELL", price, 10),
        trade(12, FIRST.no, "BUY", 1 - price, 7),  # buying no at 1 - p is selling yes at p
        trade(1.0, FIRST.yes, "SELL", price, 999),  # it ran out at an hour and a quarter
        trade(-1, FIRST.yes, "SELL", price, 999),  # the match is on
    ]
    settle(store, market, M.before(-1))
    row = bet(store)
    assert row["filled"] == pytest.approx(17) and row["state"] == "open" and bet(store)["price"] == price
    market.paid = {FIRST.yes: 1.0}
    settle(store, market, M.before(-3))
    assert bet(store)["state"] == "settled"


def test_a_bid_ends_with_a_kickoff_that_was_moved_up(store):
    market, bid = with_bid(store)
    store.change("UPDATE matches SET kickoff=?", (stamp(M.before(5)),))
    market.done[FIRST.condition] = [
        trade(6, FIRST.yes, "SELL", bid["price"], 10),
        trade(4, FIRST.yes, "SELL", bid["price"], 999),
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
    market.done[FIRST.condition] = [trade(13, FIRST.yes, "SELL", bid["price"], 103)]
    settle(store, market, M.before(-1))
    assert bet(store)["state"] == "unfilled"  # three shares left over are fewer than an order may have


def test_one_stake_in_all_however_often_the_bid_moved(store):
    market, bid = with_bid(store)
    market.shift = {"first-to-score-home": -0.01}
    scan(store, market, M.before(18), ["es2"])
    market.done[FIRST.condition] = [
        trade(19, FIRST.yes, "SELL", 0.01, 30),
        trade(10, FIRST.yes, "SELL", 0.01, 999),
    ]
    settle(store, market, M.before(-1))
    rows = store.rows("SELECT * FROM bets")
    assert rows[0]["filled"] == pytest.approx(30)
    assert sum(r["filled"] * r["price"] for r in rows) == pytest.approx(STAKE)


def with_offer(store) -> M.Market:
    """An offer taken and a bid beside it, on the same contract."""
    market = M.Market(half=0.005)
    market.half = {"first-to-score-home": 0.01}
    market.shift = {"first-to-score-home": -0.035}
    scan(store, market, M.before(20), ["es2"])
    return market


def by_style(store) -> dict[str, dict]:
    return {r["style"]: dict(r) for r in store.rows("SELECT * FROM bets")}


def test_an_offer_is_bought_whatever_the_trades_say(store):
    """And neither it nor the bid counts against the other's stake."""
    market = with_offer(store)
    before = by_style(store)["take"]
    market.done[FIRST.condition] = [trade(15, FIRST.yes, "SELL", 0.01, 999)]
    market.paid = {FIRST.yes: 1.0}
    market.history[FIRST.yes] = [(int(M.before(0.3).timestamp()), market.true[FIRST.yes])]
    done = settle(store, market, M.before(-3))
    now = by_style(store)
    assert done.fills == 1 and done.bets == 2 and {r["state"] for r in now.values()} == {"settled"}
    assert now["take"]["filled"] == before["shares"] and now["make"]["filled"] * now["make"]["price"] == pytest.approx(STAKE)
    head, _, taken, bid = R.bet_table(R.bet_rows(store))
    assert head.startswith("| 方式 |") and taken.startswith("| 吃单 | 1 | 0 | 0 | 1 | 1 |") and bid.startswith("| 挂单 | 1 | 0 | 0 | 1 | 1 |")
    row = now["take"]
    assert R.closing_value([row]).value == pytest.approx(market.true[FIRST.yes] - row["price"] - row["fee"])
    cost = row["price"] + row["fee"]
    assert f"{100 * (1 - cost) / cost:+.1f}" in taken


def test_an_offer_settles_when_the_trades_of_the_bid_cannot_be_had(store):
    market = with_offer(store)
    market.broken = {"trades"}
    market.paid = {FIRST.yes: 0.0}
    settle(store, market, M.before(-3))
    now = by_style(store)
    assert now["take"]["state"] == "settled" and now["take"]["paid"] == 0 and now["make"]["state"] == "open"
    market.broken = set()
    others = many_bids(store, market)
    market.refused = {FIRST.condition}
    assert len(others) > 1 and settle(store, market, M.before(-8 * 24)).void == 1
    assert by_style(store)["take"]["state"] == "settled"


def test_trouble_with_one_source_leaves_the_rest(store):
    market, _ = with_bid(store)
    market.broken = {"trades", "prices"}
    market.paid = {FIRST.yes: 1.0}
    done = settle(store, market, M.before(-3))
    assert len(done.problems) == 2 and done.paid == 1
    assert bet(store)["state"] == "open"  # whether it was bought is not known yet


# ----------------------------------------------------------------------- report
def test_report_says_how_far_the_price_came(store):
    market = M.Market()
    scan_at = lambda hours, off: (  # noqa: E731
        market.shift.update({"first-to-score-home": -off, "team-total-home-1pt5": off}),
        scan(store, market, M.before(hours), ["es2"]),
    )
    scan_at(20, 0.03)
    scan_at(16, 0.03)
    scan_at(0.5, 0.015)
    settle(store, market, M.before(-3))
    rows = R.movement_rows(store)
    assert {r["slot"] for r in rows} == {1}  # the last look is the close, not a start
    assert R._came_round(rows, "close").value == pytest.approx(0.5, abs=0.06)
    text = R.report(store)
    assert "单队进球" in text and "样本不够（1/100 场）" in text and "| 吃单 | 0 |" in text and "| 挂单 | " in text


def test_what_goes_back_by_the_next_look_is_not_counted(store):
    """The first look was three cents off and the price was right again soon after."""
    market = M.Market()
    market.shift = {"first-to-score-home": -0.03}
    scan(store, market, M.before(20), ["es2"])
    market.shift = {}
    for hours in (16, 0.5):
        scan(store, market, M.before(hours), ["es2"])
    settle(store, market, M.before(-3))
    assert abs(R._came_round(R.movement_rows(store), "close").value) < 0.01


def test_a_second_look_that_is_the_close_or_a_wide_first_one_counts_for_nothing(store):
    market = M.Market()
    market.half = {"first-to-score-home": 0.07}
    scan(store, market, M.before(4), ["es2"])
    scan(store, market, M.before(0.5), ["es2"])
    settle(store, market, M.before(-3))
    rows = R.movement_rows(store)
    assert rows and FIRST.yes not in {r["yes"] for r in rows}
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
                 "paid": None, "family": "first"}
            )  # fmt: skip
    assert R.movement_verdict(rows) == f"{said}（第 100 场时）"
    assert "结论" not in R.movement_table(rows)[0]


def test_a_bets_verdict_counts_it_from_when_its_close_came_in():
    """A hundred matches paid on the first day; half of their closes came in on the second."""
    rows = []
    for match in range(150):
        day = f"2026-12-{10 + (match % 2 or match >= 100):02d}T00:00:00+00:00"
        value = 0.05 if day[8:10] == "10" else -0.4
        rows.append({"match": match, "state": "settled", "filled": 40, "price": 0.5, "fee": 0.0, "style": "make", "paid": 0.5,
                     "close": 0.5 + value + 0.001 * (match % 3), "settled_at": "2026-12-10T00:00:00+00:00",
                     "close_at": day})  # fmt: skip
    early = [r for r in rows if r["close_at"][8:10] == "10"]
    assert len(early) == 50 and "样本不够（50/100 场）" in R.bet_table(early)[3]
    more = [dict(r, match=r["match"] + 1000) for r in early]
    assert "有优势（第 100 场时）" in R.bet_table([*early, *more])[3]
    assert "有优势（第 100 场时）" in R.bet_table([*rows, *more])[3]  # what came later changes nothing


def test_a_bid_counts_for_what_was_bought():
    row = {"price": 0.4, "fee": 0.0, "match": "a"}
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
