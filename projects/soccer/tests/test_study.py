"""``poly soccer study``: matches that are over, from the price history and the trades made."""

from __future__ import annotations

import market as M
import pytest
from polysoccer import __main__ as cli
from polysoccer import history
from polysoccer import study as T

FIRST, HOME = M.LISTINGS["first-to-score-home"], M.LISTINGS["team-total-home-1pt5"]
NOW = M.before(-24)


def over(**prices: float) -> M.Market:
    """The match when it is done, its thin markets at what they are worth all along, except
    for what ``prices`` says of their moments: (hours, cents off)."""
    market = M.Market(M.events(ended=True))
    for name, item in M.LISTINGS.items():
        moments = prices.get(name.replace("-", "_"), [(42, 0.0)])
        hours = [h for h in (*range(42, 0, -1), 0.4, 0.2)]
        off = {h: [o for start, o in moments if h <= start][-1] for h in hours}
        market.history[item.yes] = [(int(M.before(h).timestamp()), market.true[item.yes] + off[h]) for h in hours]
    return market


def run(market, folder, now=NOW, **more) -> T.Study:
    return T.study(market, folder, now, leagues=["es2"], readers=2, **more)


def rows(result: T.Study, item, hours: float) -> list[dict]:
    return [r for r in result.rows if r["yes"] == item.yes and r["hours"] == hours]


def test_measures_what_came_after(tmp_path):
    """Three cents off, and half way back in the last four hours."""
    result = run(over(first_to_score_home=[(42, -0.03), (4, -0.015)]), tmp_path)
    assert (result.listed, result.matches, result.empty, result.problems) == (1, 1, 0, [])
    assert {r["hours"] for r in result.rows} == set(T.HORIZONS)
    for hours in (24, 12):
        (row,) = rows(result, FIRST, hours)
        assert row["fair"] - row["mid"] == pytest.approx(0.03, abs=0.003)
        assert row["later"] == pytest.approx(row["mid"]) and row["close"] - row["mid"] == pytest.approx(0.015)
    assert not any(r["family"] == "score" for r in result.rows)


def test_half_an_offer_is_left_out_and_said_so(tmp_path):
    """No bid at all until ten hours before: the history reads half the offer."""
    half = -M.Market().true[FIRST.yes] / 2
    result = run(over(first_to_score_home=[(42, half), (10, 0.0)]), tmp_path)
    assert not rows(result, FIRST, 24) and not rows(result, FIRST, 12) and rows(result, FIRST, 6)
    assert result.left_out["价格多半只有一边挂单，不能用（个）"] == 3
    result = run(over(first_to_score_home=[(42, 0.0), (1, half)]), tmp_path / "close")
    assert rows(result, FIRST, 24)[0]["close"] is None


def test_a_second_look_at_half_an_offer_is_none(tmp_path):
    """The bid goes for a while and comes back: that was no way the price took."""
    half = -M.Market().true[FIRST.yes] / 2
    result = run(over(first_to_score_home=[(42, -0.01), (22, half), (18, -0.01)]), tmp_path)
    (row,) = rows(result, FIRST, 24)
    assert row["later"] is None and row["close"] is not None


def test_a_hole_in_the_history_of_one_result_does_not_matter(tmp_path):
    market = over()
    market.history[M.LISTINGS["draw"].yes] = []
    (row,) = rows(run(market, tmp_path), FIRST, 24)
    assert row["fair"] == pytest.approx(market.true[FIRST.yes], abs=0.01)


def test_a_main_market_with_half_an_offer_does_not_spoil_the_match(tmp_path):
    market = over()
    (some,) = [i for n, i in M.LISTINGS.items() if i.contract.kind == "over" and i.contract.line == 3.5 and i.contract.anchors]
    market.history[some.yes] = [(t, p / 2) for t, p in market.history[some.yes]]
    (row,) = rows(run(market, tmp_path), FIRST, 24)
    assert row["fair"] == pytest.approx(market.true[FIRST.yes], abs=0.005)


def trade(hours: float, token: str, side: str, price: float, size: float = 10) -> dict:
    return {"time": int(M.before(hours).timestamp()), "token": token, "side": side, "price": price, "size": size}


def test_trades_are_seen_from_the_side_that_was_not_in_a_hurry(tmp_path):
    market = over(first_to_score_home=[(42, 0.0), (2, 0.02)])
    market.paid = {FIRST.yes: 1.0}
    market.done[FIRST.condition] = [
        trade(20, FIRST.yes, "BUY", 0.53),  # somebody bid 0.47 for no
        trade(19, FIRST.yes, "SELL", 0.49),  # somebody bid 0.49 for yes
        trade(18, FIRST.no, "BUY", 0.51),  # the same
        trade(40, FIRST.yes, "BUY", 0.53),  # before a scan would have seen it
        trade(1, FIRST.yes, "BUY", 0.53),  # bids have run out
        trade(-1, FIRST.yes, "BUY", 0.53),
    ]
    one, two, three = run(market, tmp_path).trades
    true = market.true[FIRST.yes]
    assert (one["side"], one["bid"]) == ("no", pytest.approx(0.47)) and (two["side"], two["bid"]) == ("yes", 0.49)
    assert one["fair"] == pytest.approx(1 - true, abs=0.005) and one["close"] == pytest.approx(1 - true - 0.02)
    assert two["fair"] == pytest.approx(true, abs=0.005) and two["close"] == pytest.approx(true + 0.02)
    assert {k: three[k] for k in ("side", "bid", "fair", "close", "fee")} == pytest.approx(
        {k: two[k] for k in ("side", "bid", "fair", "close", "fee")}
    )
    assert one["mid"] == pytest.approx(1 - true) and two["mid"] == pytest.approx(true)
    assert one["fee"] == pytest.approx(0.05 * 0.53 * 0.47)


def test_what_was_read_is_kept(tmp_path):
    market = over()
    run(market, tmp_path)
    market.asked.clear()
    market.broken = {"prices", "trades"}
    assert run(market, tmp_path).matches == 1
    assert not [a for a in market.asked if a[0] in ("prices", "trades")]
    assert [p.suffix for p in tmp_path.iterdir()] == [".json"]


def test_what_could_not_be_read_is_said(tmp_path):
    market = over()
    market.broken = {"prices"}
    result = run(market, tmp_path)
    assert result.matches == 0 and len(result.problems) == 1 and M.KEY in result.problems[0]


def test_a_match_without_prices_is_counted_as_such(tmp_path):
    market = over()
    market.history = {}
    result = run(market, tmp_path)
    assert (result.listed, result.matches, result.empty) == (1, 0, 1) and not result.rows


def test_never_asks_for_minutes(tmp_path):
    """They are gone after a week, and what is gone comes back as nothing, not as an error."""
    market = over()
    market.minutes_kept = False
    assert run(market, tmp_path).matches == 1


def test_only_the_days_asked_for(tmp_path):
    market = over()
    assert run(market, tmp_path, M.before(-24 * 90)).listed == 0
    asked = [a[1] for a in market.asked if a[0] == "events"]
    assert asked and all(f["end_date_min"] == "2027-01-11T00:00:00Z" for f in asked)


def test_the_finest_price_that_is_left():
    from datetime import timedelta

    assert [history.bucket(NOW - timedelta(days=d), NOW) for d in (1, 5, 7, 57, 70)] == [60, 60, 300, 300, 1800]


def test_prints_what_it_found(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(cli, "DATA", tmp_path)
    market = over(first_to_score_home=[(42, -0.03), (4, -0.015)])
    market.done[FIRST.condition] = [trade(20, FIRST.yes, "BUY", 0.53)]
    assert cli.main(["--leagues", "es2", "study"], market, NOW) == 0
    out = capsys.readouterr().out
    assert "24 小时" in out and "谁先进球" in out


def test_trades_by_how_cheap_they_were():
    """One busy contract counts once in each band, whatever number of trades it had."""
    from polysoccer.report import trades_table

    deal = {"side": "yes", "fair": 0.50, "bid": 0.488, "close": 0.50, "paid": 1.0, "fee": 0.012}
    rows = [{**deal, "match": "a", "yes": "1"}] * 9 + [
        {**deal, "match": "a", "yes": "2", "close": 0.48, "paid": 0.0},
        {**deal, "match": "b", "yes": "3", "close": None, "paid": 0.0},
        {**deal, "match": "b", "yes": "3", "bid": 0.52, "paid": 0.0},
    ]
    dearer, cheaper = trades_table(rows)[2:]
    assert dearer.startswith("| 比它还贵 | 1 | 1 | -2.0 |")
    assert cheaper.startswith("| 1 到 1.5 分 | 2 | 3 | +0.2 |")
    assert "| 1.2 |" in cheaper


def test_how_far_to_trust_the_fitted_price():
    """What the rules take for granted comes out of the trades again."""
    import numpy as np
    from polysoccer.report import trust

    rng = np.random.default_rng(2)
    rows = []
    for n in range(3000):
        half, gap = rng.choice([0.005, 0.01, 0.015, 0.02]), rng.normal(0, 0.01)
        close = 0.5 + 0.3 * gap - 0.3 * half + rng.normal(0, 0.01)
        rows.append({"match": n // 6, "yes": n, "side": "yes", "bid": 0.5 - half, "mid": 0.5, "fair": 0.5 + gap, "close": close})
    spread, gap = trust(rows)
    assert spread.value == pytest.approx(0.7, abs=3 * spread.error) and spread.error < 0.03
    assert gap.value == pytest.approx(0.3, abs=3 * gap.error) and gap.error < 0.03
    assert trust([])[0].n == 0


def deal(hours: float, bid: float, **changes) -> dict:
    """A hit bid in a book three cents to either side of 0.50, worth 0.52 by the fit."""
    row = {"match": "a", "yes": "1", "side": "yes", "hours": hours, "bid": bid, "size": 10.0, "mid": 0.50, "family": "half"}
    row |= {"seen_mid": 0.50, "seen_fair": 0.52, "first_mid": 0.50, "first_fair": 0.51, "close": 0.51, "paid": 1.0}
    return row | {"fair": 0.52, "fee": 0.0125, "stood": True} | changes


def test_replays_what_the_rules_would_have_bought():
    from polysoccer.report import replay, replay_text
    from polysoccer.rules import MAKE_EDGE, STAKE, TRUST

    top = int((0.50 + TRUST * 0.02 - MAKE_EDGE) * 100 + 1e-9) / 100
    for bid in (0.45, top):  # what it paid is what it would have bid at most, not what the seller took
        assert [r["price"] for r in replay([deal(20, bid)])] == [pytest.approx(top)]
    assert not replay([deal(20, top + 0.01)])  # more than a share is worth to it
    assert not replay([deal(20, 0.45, seen_fair=0.49)])  # it would have bid for the other side
    assert not replay([deal(20, 0.45, seen_mid=None, seen_fair=None)])
    assert not replay([deal(20, 0.45, family="score")])
    assert not replay([deal(20, 0.45, size=4.9)]) and len(replay([deal(20, 0.45, size=3.0), deal(9, 0.45, size=3.0)])) == 2
    # One stake in all, the earliest sales first.
    many = replay([deal(h, 0.45, size=30.0, close=None) for h in (2, 20, 10)])
    assert [r["hours"] for r in many] == [20, 10] and sum(r["filled"] * r["price"] for r in many) == pytest.approx(STAKE)
    # The contract stays with the side it began on, as in the ledger, bought or not.
    assert not replay([deal(20, 0.45, first_fair=0.49)])
    said = replay_text([deal(20, 0.45), deal(19, 0.45, match="b", yes="2")], 3)
    assert "2 个合约" in said and "2 场（一共 3 场）" in said and f"赚 +{100 * (0.51 - top) / top:.1f}" in said
    assert "一笔也碰不上" in replay_text([], 3)


def test_replays_the_offers_that_somebody_took():
    """Seen from the other side: a bid of 47 that was hit is an offer of 53 that was taken."""
    from polysoccer.report import replay_takes, takes_text
    from polysoccer.rules import STAKE

    def offer(hours: float, price: float, fair: float, seen: float, **changes) -> dict:
        row = deal(hours, 1 - price, fair=1 - fair, seen_fair=1 - seen, close=1 - 0.52, paid=0.0)
        return row | {"fee": 0.05 * price * (1 - price), "size": 999.0} | changes

    (row,) = replay_takes([offer(20, 0.50, 0.53, 0.53)])
    assert (row["price"], row["close"], row["paid"]) == (0.50, pytest.approx(0.52), 1.0)
    assert row["filled"] * (row["price"] + row["fee"]) == pytest.approx(STAKE)
    assert not replay_takes([offer(20, 0.50, 0.53, 0.52)])  # not cheap enough yet at the last look
    assert replay_takes([offer(20, 0.50, 0.53, 0.52)], looked=False)
    assert not replay_takes([offer(20, 0.50, 0.53, 0.53, stood=False)])  # it may have come later
    assert replay_takes([offer(20, 0.50, 0.53, 0.53, seen_fair=None, stood=False)], looked=False)
    assert not replay_takes([offer(20, 0.50, 0.53, 0.53, size=4.9)])
    assert not replay_takes([offer(20, 0.50, 0.53, 0.53, family="score")])
    # Once per contract, the earliest; what was on offer is known from the trade only.
    (row,) = replay_takes([offer(9, 0.49, 0.53, 0.53), offer(20, 0.50, 0.53, 0.53, size=10.0)])
    assert (row["price"], row["filled"]) == (0.50, 10)
    said = takes_text([offer(20, 0.50, 0.53, 0.53), offer(19, 0.50, 0.53, 0.52, match="b", yes="2")], 3)
    assert "2 个合约，分在 2 场（一共 3 场）" in said and "1 个合约，分在 1 场（一共 3 场）" in said
    assert f"到收盘时赚 {100 * (0.52 - 0.5125) / 0.5125:+.1f}" in said
    assert takes_text([], 3).count("一个也没有") == 2


def test_an_offer_stood_at_the_look_if_the_price_has_not_moved_since(tmp_path):
    market = over(first_to_score_home=[(42, -0.02), (19, -0.03), (14, -0.02)])
    market.done[FIRST.condition] = [trade(h, FIRST.yes, "BUY", 0.50) for h in (22, 18.5, 17, 13, 11)]
    assert [r["stood"] for r in run(market, tmp_path).trades] == [True, False, True, False, True]


def test_the_side_is_settled_at_the_first_look(tmp_path):
    """Dear for the first day and cheap after: it would have begun with no and stayed there."""
    from polysoccer.report import replay

    market = over(first_to_score_home=[(42, 0.03), (20, -0.03)])
    market.done[FIRST.condition] = [trade(10, FIRST.yes, "SELL", 0.45)]
    (row,) = run(market, tmp_path).trades
    assert row["seen_fair"] > row["seen_mid"] and row["first_fair"] < row["first_mid"] and not replay([row])


def test_the_last_look_is_the_one_before_the_trade(tmp_path):
    """Looks are at 21, 18 ... hours: what the price did since the last is not known yet."""
    market = over(first_to_score_home=[(42, -0.01), (19, -0.03)])
    market.done[FIRST.condition] = [trade(18.5, FIRST.yes, "SELL", 0.45), trade(17, FIRST.no, "BUY", 0.55)]
    early, late = run(market, tmp_path).trades
    true = market.true[FIRST.yes]
    assert early["mid"] == pytest.approx(true - 0.03) and early["seen_mid"] == pytest.approx(true - 0.01)
    assert early["first_mid"] == late["first_mid"] == pytest.approx(true - 0.01)
    assert late["seen_mid"] == pytest.approx(true - 0.03) and late["seen_fair"] == pytest.approx(true, abs=0.005)
