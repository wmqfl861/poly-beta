import pytest

from nbapoly import NO_FEE, SPORTS, Level, OrderBook


def test_book_is_sorted_best_first_whatever_order_the_api_sends(over_book):
    assert [lv.price for lv in over_book.asks] == [0.52, 0.53, 0.54, 0.55, 0.56, 0.57]
    assert [lv.price for lv in over_book.bids] == [0.51, 0.50, 0.49, 0.48, 0.47, 0.46]
    assert over_book.best_bid == 0.51
    assert over_book.best_ask == 0.52
    assert over_book.spread == pytest.approx(0.01)
    assert over_book.mid == pytest.approx(0.515)


def test_buying_shares_at_the_best_ask(over_book):
    fill = over_book.buy(shares=100)
    assert fill.shares == pytest.approx(100)
    assert fill.notional == pytest.approx(52.0)
    assert fill.fees == pytest.approx(100 * 0.05 * 0.52 * 0.48)  # 1.248
    assert fill.avg_price == pytest.approx(0.52)
    assert fill.cost_per_share == pytest.approx(0.53248)
    assert fill.worst_price == 0.52


def test_a_large_order_walks_up_the_book(over_book):
    fill = over_book.buy(shares=3171.68 + 1000)
    assert fill.shares == pytest.approx(4171.68)
    assert fill.notional == pytest.approx(3171.68 * 0.52 + 1000 * 0.53)
    assert fill.worst_price == 0.53
    assert 0.52 < fill.avg_price < 0.53


def test_budget_includes_fees(over_book):
    fill = over_book.buy(budget=100)
    assert fill.cost == pytest.approx(100)
    assert fill.shares == pytest.approx(100 / 0.53248)
    assert fill.notional + fill.fees == pytest.approx(100)


def test_budget_spills_into_the_next_level(over_book):
    level_one = 3171.68 * SPORTS.cost_per_share(0.52)
    fill = over_book.buy(budget=level_one + 50)
    assert fill.worst_price == 0.53
    assert fill.shares == pytest.approx(3171.68 + 50 / SPORTS.cost_per_share(0.53))
    assert fill.cost == pytest.approx(level_one + 50)


def test_limit_price_stops_the_walk(over_book):
    fill = over_book.buy(shares=10_000, limit_price=0.52)
    assert fill.shares == pytest.approx(3171.68)
    assert fill.worst_price == 0.52
    assert over_book.buy(shares=10, limit_price=0.51).shares == 0


def test_tighter_of_budget_and_shares_wins(over_book):
    assert over_book.buy(budget=1_000, shares=10).shares == pytest.approx(10)
    assert over_book.buy(budget=10, shares=1_000).cost == pytest.approx(10)


def test_maker_schedule_charges_no_fee(over_book):
    fill = over_book.buy(shares=100, fees=NO_FEE)
    assert fill.fees == 0
    assert fill.cost_per_share == pytest.approx(0.52)


def test_order_larger_than_the_book_fills_what_is_there(over_book):
    everything = 3171.68 + 3839.05 + 4860.15 + 1017 + 185.28 + 912.96
    assert over_book.buy(shares=1e9).shares == pytest.approx(everything)


def test_empty_book():
    book = OrderBook(bids=(), asks=())
    assert book.best_ask is None and book.best_bid is None
    assert book.mid is None and book.spread is None
    fill = book.buy(budget=100)
    assert fill.shares == 0 and fill.cost == 0
    assert fill.avg_price is None and fill.cost_per_share is None


def test_one_sided_book_has_no_mid():
    book = OrderBook(bids=(), asks=[Level(0.6, 10)])
    assert book.best_ask == 0.6
    assert book.mid is None


def test_zero_size_levels_are_dropped():
    book = OrderBook(bids=[Level(0.4, 0)], asks=[Level(0.5, 0), Level(0.6, 7)])
    assert book.best_bid is None
    assert book.best_ask == 0.6


def test_ask_size_up_to(over_book):
    assert over_book.ask_size_up_to(0.54) == pytest.approx(3171.68 + 3839.05 + 4860.15)
    assert over_book.ask_size_up_to(0.51) == 0


def test_buy_needs_a_budget_or_a_share_count(over_book):
    with pytest.raises(ValueError):
        over_book.buy()
    with pytest.raises(ValueError):
        over_book.buy(budget=-1)
    with pytest.raises(ValueError):
        over_book.buy(shares=-1)


@pytest.mark.parametrize("price", [0.0, 1.0, 1.5])
def test_level_price_must_be_a_probability(price):
    with pytest.raises(ValueError):
        Level(price, 1)
