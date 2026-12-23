import pytest

from nbapoly import NO_FEE, SPORTS, FeeSchedule


@pytest.mark.parametrize(
    "price, fee_per_100",
    # The Sports column of the fee table at docs.polymarket.com/trading/fees,
    # which rounds to cents: 0.05 -> $0.24, 0.25 -> $0.94, 0.50 -> $1.25,
    # 0.75 -> $0.94, 0.99 -> $0.05.
    [(0.05, 0.2375), (0.25, 0.9375), (0.50, 1.25), (0.75, 0.9375), (0.99, 0.0495)],
)
def test_sports_fee_matches_documented_table(price, fee_per_100):
    assert SPORTS.total(price, 100) == pytest.approx(fee_per_100)


def test_cost_per_share_is_the_breakeven_probability():
    # Buying at 0.50 costs 0.5125 all in, so the bet needs 51.25% to break even.
    assert SPORTS.cost_per_share(0.50) == pytest.approx(0.5125)


def test_fee_is_symmetric_and_peaks_at_even_odds():
    assert SPORTS.per_share(0.3) == pytest.approx(SPORTS.per_share(0.7))
    assert SPORTS.per_share(0.5) > SPORTS.per_share(0.4) > SPORTS.per_share(0.1)


def test_maker_orders_pay_nothing():
    assert NO_FEE.per_share(0.5) == 0.0
    assert NO_FEE.cost_per_share(0.37) == pytest.approx(0.37)


def test_schedule_is_read_from_the_market_object():
    market = {
        "feesEnabled": True,
        "feeSchedule": {"exponent": 1, "rate": 0.05, "takerOnly": True, "rebateRate": 0.15},
    }
    assert FeeSchedule.from_gamma(market) == FeeSchedule(rate=0.05, exponent=1.0)


def test_only_a_market_that_says_so_trades_free():
    market = {"feesEnabled": False, "feeSchedule": {"exponent": 1, "rate": 0.05}}
    assert FeeSchedule.from_gamma(market) == NO_FEE


@pytest.mark.parametrize(
    "market",
    [
        {},
        {"feesEnabled": True},
        {"feesEnabled": True, "feeSchedule": None},
        {"feesEnabled": True, "feeSchedule": {"takerOnly": True}},
        {"feeSchedule": {"exponent": 1, "rate": None}},
    ],
)
def test_a_market_that_leaves_its_fees_out_is_charged_the_sports_rate(market):
    # A field missing from the answer used to read as "free", 1.25 points of edge at 0.50.
    assert FeeSchedule.from_gamma(market) == SPORTS


def test_a_market_with_its_own_rate_is_charged_that():
    market = {"feesEnabled": True, "feeSchedule": {"exponent": 1, "rate": 0.03}}
    assert FeeSchedule.from_gamma(market) == FeeSchedule(rate=0.03)


@pytest.mark.parametrize("price", [0.0, 1.0, -0.1, 1.2])
def test_price_outside_the_open_unit_interval_is_rejected(price):
    with pytest.raises(ValueError):
        SPORTS.per_share(price)


def test_invalid_schedule_is_rejected():
    with pytest.raises(ValueError):
        FeeSchedule(rate=-0.01)
    with pytest.raises(ValueError):
        FeeSchedule(exponent=0)
    with pytest.raises(ValueError):
        SPORTS.total(0.5, -1)
