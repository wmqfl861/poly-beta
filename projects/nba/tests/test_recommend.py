import pytest

from nbapoly import (
    NO_FEE,
    SPORTS,
    Level,
    OrderBook,
    Quote,
    Settings,
    apply_game_cap,
    evaluate,
    kelly_fraction,
)
from nbapoly.recommend import maker_limit_price, taker_limit_price

LAKERS_THUNDER = "nba-lal-okc-2026-12-06"
SUNS_ROCKETS = "nba-phx-hou-2026-12-06"


def book(bid: float, ask: float, *, ask_size: float = 10_000, more_asks=()) -> OrderBook:
    return OrderBook(bids=[Level(bid, 10_000)], asks=[Level(ask, ask_size), *more_asks])


def quote(
    order_book: OrderBook,
    *,
    game: str = LAKERS_THUNDER,
    label: str = "Lakers -2.5",
    kind: str = "spread",
) -> Quote:
    return Quote(game=game, kind=kind, label=label, book=order_book)


# --- limit prices -----------------------------------------------------------


def test_taker_limit_is_the_highest_price_that_still_leaves_the_edge():
    # Taking 0.51 costs 0.5225 all in and leaves 3.6 points of edge on a 55.84%
    # probability; taking 0.52 costs 0.5325 and leaves only 2.6.
    assert taker_limit_price(0.5584, 0.03, SPORTS) == pytest.approx(0.51)


def test_maker_limit_is_higher_because_resting_orders_pay_no_fee():
    assert maker_limit_price(0.5584, 0.03) == pytest.approx(0.52)
    for cents in range(5, 96):
        prob = cents / 100
        taker = taker_limit_price(prob, 0.03, SPORTS)
        maker = maker_limit_price(prob, 0.03)
        if taker is not None:
            assert maker is not None and maker >= taker - 1e-12


def test_no_limit_price_when_nothing_leaves_the_edge():
    assert taker_limit_price(0.02, 0.03, SPORTS) is None
    assert maker_limit_price(0.02, 0.03) is None


def test_limit_prices_stay_on_the_tick_grid():
    assert maker_limit_price(0.04, 0.03) == pytest.approx(0.01)
    assert maker_limit_price(1.0, 0.0) == pytest.approx(0.99)
    assert taker_limit_price(1.0, 0.0, SPORTS) == pytest.approx(0.99)


def test_limit_prices_follow_a_finer_tick():
    # Near the edges Polymarket quotes in tenths of a cent.
    assert taker_limit_price(0.0862, 0.03, SPORTS, tick=0.001) == pytest.approx(0.053)
    assert maker_limit_price(0.0862, 0.03, tick=0.001) == pytest.approx(0.056)
    assert taker_limit_price(0.0862, 0.03, SPORTS) == pytest.approx(0.05)
    assert maker_limit_price(1.0, 0.0, tick=0.001) == pytest.approx(0.999)


def test_recommendation_uses_the_quote_s_tick():
    fine = Quote(
        game=LAKERS_THUNDER,
        kind="spread",
        label="Lakers -12.5",
        book=OrderBook(bids=[Level(0.050, 500)], asks=[Level(0.052, 500)]),
        tick=0.001,
    )
    rec = evaluate(fine, 0.0862, Settings(model_weight=1.0))
    assert rec.action == "bet"
    assert rec.taker_limit == pytest.approx(0.053)
    assert rec.maker_limit == pytest.approx(0.056)

    dear = Quote(
        game=LAKERS_THUNDER,
        kind="spread",
        label="Lakers -12.5",
        book=OrderBook(bids=[Level(0.054, 500)], asks=[Level(0.058, 500)]),
        tick=0.001,
    )
    passed = evaluate(dear, 0.0862, Settings(model_weight=1.0))
    assert passed.reasons == ("卖一价 0.058 高于最高买入价 0.053",)
    with pytest.raises(ValueError):
        Quote(game=LAKERS_THUNDER, kind="spread", label="x", book=fine.book, tick=0.0)


# --- bets -------------------------------------------------------------------


def test_default_settings_recommend_a_bet_when_the_model_is_well_clear_of_the_market():
    # Guards against thresholds that can never all be met at once: with the
    # defaults, a model 12.5 points above an even-money market is a bet.
    rec = evaluate(quote(book(0.49, 0.50)), 0.62)

    assert rec.action == "bet"
    assert rec.reasons == ()
    assert rec.model_prob == 0.62
    assert rec.market_prob == pytest.approx(0.495)
    # Half the weight on the model, half on the market, in log-odds.
    assert rec.final_prob == pytest.approx(0.5584, abs=1e-4)
    assert rec.taker_limit == pytest.approx(0.51)
    assert rec.maker_limit == pytest.approx(0.52)
    assert rec.avg_price == pytest.approx(0.50)
    assert rec.cost_per_share == pytest.approx(0.5125)
    assert rec.edge == pytest.approx(0.0459, abs=1e-4)
    # A quarter of Kelly is about 2.4% of bankroll; the per-bet cap holds it at 2%.
    assert rec.stake == pytest.approx(20.0)
    assert rec.shares == pytest.approx(20.0 / 0.5125)


def test_small_edge_is_sized_by_kelly_below_the_cap():
    rec = evaluate(quote(book(0.49, 0.50)), 0.545, Settings(model_weight=1.0))

    assert rec.action == "bet"
    assert rec.final_prob == pytest.approx(0.545)
    assert rec.stake == pytest.approx(1000 * 0.25 * (0.545 - 0.5125) / (1 - 0.5125))
    assert rec.stake < 20.0


def test_stake_scales_with_bankroll():
    small = evaluate(quote(book(0.49, 0.50)), 0.62, Settings(bankroll=500))
    large = evaluate(quote(book(0.49, 0.50)), 0.62, Settings(bankroll=5_000))
    assert small.stake == pytest.approx(10.0)
    assert large.stake == pytest.approx(100.0)


def test_fill_never_reaches_above_the_taker_limit():
    thin = book(0.49, 0.50, ask_size=10, more_asks=[Level(0.51, 10), Level(0.52, 5_000)])
    rec = evaluate(quote(thin), 0.62, Settings(bankroll=100_000))

    assert rec.action == "bet"
    assert rec.taker_limit == pytest.approx(0.51)
    # 10 shares at 0.50 and 10 at 0.51; the 5,000 resting at 0.52 are left alone
    # even though the budget would cover them.
    assert rec.shares == pytest.approx(20)
    assert rec.avg_price == pytest.approx(0.505)
    assert rec.stake == pytest.approx(
        10 * SPORTS.cost_per_share(0.50) + 10 * SPORTS.cost_per_share(0.51)
    )


def test_stake_is_justified_by_the_price_actually_paid():
    # Only 10 shares rest at the best ask, so most of the order fills one tick
    # higher. Kelly at that dearer average cost allows less than Kelly at the
    # best ask did, and the stake must come down to match.
    settings = Settings(model_weight=1.0, max_bet_fraction=0.10, max_game_fraction=0.10)
    thin_top = book(0.49, 0.50, ask_size=10, more_asks=[Level(0.51, 10_000)])
    rec = evaluate(quote(thin_top), 0.56, settings)

    assert rec.action == "bet"
    assert 0.50 < rec.avg_price < 0.51
    at_best_ask = 1000 * 0.25 * kelly_fraction(0.56, SPORTS.cost_per_share(0.50))
    at_paid_cost = 1000 * 0.25 * kelly_fraction(0.56, rec.cost_per_share)
    assert rec.stake <= at_paid_cost + 1e-6
    assert rec.stake < at_best_ask - 1.0


# --- passes -----------------------------------------------------------------


def test_pass_when_the_ask_is_above_the_highest_price_worth_paying():
    rec = evaluate(quote(book(0.49, 0.50)), 0.56)

    assert rec.action == "pass"
    assert rec.final_prob == pytest.approx(0.5276, abs=1e-4)
    assert rec.taker_limit == pytest.approx(0.48)
    assert rec.reasons == ("卖一价 0.50 高于最高买入价 0.48",)
    assert rec.stake == 0 and rec.shares == 0
    assert rec.edge is None


def test_pass_still_reports_the_price_to_wait_for():
    rec = evaluate(quote(book(0.49, 0.50)), 0.56)
    # Resting a bid at 0.49 would leave the edge if it gets filled.
    assert rec.maker_limit == pytest.approx(0.49)


def test_pass_when_the_model_agrees_with_or_is_below_the_market():
    assert evaluate(quote(book(0.49, 0.50)), 0.495).action == "pass"
    assert evaluate(quote(book(0.49, 0.50)), 0.40).action == "pass"


def test_pass_when_no_price_at_all_leaves_the_edge():
    rec = evaluate(quote(book(0.02, 0.03)), 0.02)
    assert rec.action == "pass"
    assert rec.taker_limit is None
    assert rec.reasons == ("卖一价 0.03 高于最高买入价，没有价位能留出足够优势",)


def test_pass_when_the_bid_ask_spread_is_too_wide():
    rec = evaluate(quote(book(0.44, 0.50)), 0.62)
    assert rec.action == "pass"
    assert rec.reasons == ("买卖价差 6 美分，超过上限 4 美分",)


def test_pass_when_the_model_is_implausibly_far_from_the_market():
    rec = evaluate(quote(book(0.49, 0.50)), 0.75)
    assert rec.action == "pass"
    assert rec.reasons == ("模型概率 75.0% 与市场价 49.5% 相差过大，可能是模型漏了信息",)


def test_pass_when_one_side_of_the_book_is_empty():
    no_bids = OrderBook(bids=(), asks=[Level(0.50, 1_000)])
    for empty in (OrderBook(bids=(), asks=()), no_bids):
        rec = evaluate(quote(empty), 0.62)
        assert rec.action == "pass"
        assert rec.reasons == ("订单簿缺少买单或卖单，没有可参考的市场价",)
        assert rec.market_prob is None and rec.final_prob is None
        assert rec.taker_limit is None and rec.maker_limit is None


def test_pass_when_too_few_shares_are_on_offer():
    thin = book(0.49, 0.50, ask_size=3, more_asks=[Level(0.60, 5_000)])
    rec = evaluate(quote(thin), 0.62)
    assert rec.action == "pass"
    assert rec.reasons == ("可成交数量不足 5 份",)
    assert rec.stake == 0 and rec.shares == 0


def test_pass_when_the_market_is_not_accepting_orders():
    rec = evaluate(quote(book(0.49, 0.50)), 0.62, tradable=False)
    assert rec.action == "pass"
    assert rec.reasons == ("盘口暂停接单",)
    # The numbers are still reported for when it reopens.
    assert rec.final_prob == pytest.approx(0.5584, abs=1e-4)
    assert rec.taker_limit == pytest.approx(0.51)


def test_the_market_s_own_fee_schedule_decides_the_cost():
    # 53.5% against a 0.50 ask leaves 3.5 points before fees but only 2.25
    # after the sports taker fee, so it is a bet only where no fee is charged.
    settings = Settings(model_weight=1.0)
    order_book = book(0.49, 0.50)
    charged = Quote(game=LAKERS_THUNDER, kind="spread", label="Lakers -2.5", book=order_book)
    free = Quote(
        game=LAKERS_THUNDER, kind="spread", label="Lakers -2.5", book=order_book, fees=NO_FEE
    )

    assert evaluate(charged, 0.535, settings).action == "pass"
    rec = evaluate(free, 0.535, settings)
    assert rec.action == "bet"
    assert rec.cost_per_share == pytest.approx(0.50)


# --- per-game cap -----------------------------------------------------------


def test_game_cap_scales_the_bets_of_one_game_together():
    order_book = book(0.49, 0.50)
    recs = [
        evaluate(quote(order_book, label="Lakers -2.5"), 0.62),
        evaluate(quote(order_book, label="全场大 220.5", kind="total"), 0.62),
        evaluate(quote(order_book, label="Lakers 大 112.5", kind="team_total"), 0.62),
        evaluate(quote(order_book, game=SUNS_ROCKETS, label="全场大 220.5", kind="total"), 0.62),
        evaluate(quote(order_book, label="Thunder +2.5"), 0.40),
    ]
    assert [r.action for r in recs] == ["bet", "bet", "bet", "bet", "pass"]

    capped = apply_game_cap(recs)

    # Three 2% bets on one game are cut to the 4% game cap between them.
    assert sum(r.stake for r in capped[:3]) == pytest.approx(40.0)
    for before, after in zip(recs[:3], capped[:3]):
        assert after.action == "bet"
        assert after.stake == pytest.approx(before.stake * 2 / 3)
        assert after.shares == pytest.approx(before.shares * 2 / 3)
        assert after.cost_per_share == before.cost_per_share
        assert after.edge == before.edge
    # The other game's bet and the pass are untouched.
    assert capped[3] is recs[3]
    assert capped[4] is recs[4]


def test_game_at_or_under_the_cap_is_untouched():
    order_book = book(0.49, 0.50)
    recs = [
        evaluate(quote(order_book, label="Lakers -2.5"), 0.62),
        evaluate(quote(order_book, label="全场大 220.5", kind="total"), 0.62),
    ]
    capped = apply_game_cap(recs)
    assert [after is before for before, after in zip(recs, capped)] == [True, True]


def test_bet_scaled_below_the_minimum_order_becomes_a_pass():
    deep = book(0.49, 0.50)
    shallow = book(0.49, 0.50, ask_size=5.5, more_asks=[Level(0.60, 5_000)])
    recs = [evaluate(quote(deep, label=f"盘口 {i}"), 0.62) for i in range(3)]
    recs.append(evaluate(quote(shallow, label="小单"), 0.62))
    assert recs[-1].action == "bet"
    assert recs[-1].shares == pytest.approx(5.5)

    capped = apply_game_cap(recs)

    assert capped[-1].action == "pass"
    assert capped[-1].reasons == ("同场比赛合计仓位超限，按比例缩减后不足最小下单量",)
    assert capped[-1].stake == 0 and capped[-1].shares == 0
    assert capped[-1].edge is None
    assert sum(r.stake for r in capped) <= 40.0 + 1e-6


# --- validation -------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(bankroll=0),
        dict(min_edge=-0.01),
        dict(max_bet_fraction=0.05, max_game_fraction=0.04),
    ],
)
def test_incoherent_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)


@pytest.mark.parametrize("prob", [-0.01, 1.01])
def test_model_probability_must_be_a_probability(prob):
    with pytest.raises(ValueError):
        evaluate(quote(book(0.49, 0.50)), prob)


# --- how far an offer is from fair value ------------------------------------------


def test_raw_edge_is_the_model_against_the_cost_of_a_minimum_order():
    rec = evaluate(quote(book(0.49, 0.50)), 0.53)
    # 0.50 plus the 1.25 cent fee; the model's own number, before any shrinking.
    assert rec.action == "pass"
    assert rec.entry_cost() == pytest.approx(0.5125)
    assert rec.raw_edge == pytest.approx(0.53 - 0.5125)


def test_raw_edge_exists_for_passes_of_every_kind():
    wide = evaluate(quote(book(0.30, 0.42)), 0.45)
    assert wide.action == "pass" and "价差" in wide.reasons[0]
    assert wide.raw_edge == pytest.approx(0.45 - (0.42 + 0.05 * 0.42 * 0.58))
    no_bids = evaluate(quote(OrderBook(bids=(), asks=[Level(0.40, 100)])), 0.45)
    assert no_bids.final_prob is None and no_bids.raw_edge is not None
    bet = evaluate(quote(book(0.44, 0.45)), 0.60)
    assert bet.action == "bet" and bet.raw_edge > bet.edge  # shrinking only ever costs edge here


def test_a_few_shares_at_a_stale_price_do_not_count():
    # Two shares at 0.30, the real offer at 0.50: the smallest order is 5 shares.
    dusty = book(0.29, 0.30, ask_size=2, more_asks=[Level(0.50, 1_000)])
    rec = evaluate(quote(dusty), 0.50)
    blended = (2 * 0.30 + 3 * 0.50) / 5
    fees = (2 * 0.05 * 0.30 * 0.70 + 3 * 0.05 * 0.50 * 0.50) / 5
    assert rec.entry_cost() == pytest.approx(blended + fees)
    assert rec.raw_edge == pytest.approx(0.50 - blended - fees)
    assert rec.entry_cost(shares=2) == pytest.approx(0.30 + 0.05 * 0.30 * 0.70)


def test_no_raw_edge_when_a_minimum_order_cannot_be_filled():
    thin = evaluate(quote(book(0.49, 0.50, ask_size=4)), 0.60)
    assert thin.entry_cost() is None and thin.raw_edge is None
    empty = evaluate(quote(OrderBook(bids=[Level(0.49, 100)], asks=())), 0.60)
    assert empty.raw_edge is None
