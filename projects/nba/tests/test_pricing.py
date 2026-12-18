import numpy as np
import pytest

from nbapoly import (
    Level,
    OrderBook,
    ScoreModel,
    ScoreSample,
    evaluate_market,
    outcome_probability,
    parse_market,
    simulate,
)
from nbapoly.polymarket import Outcome


@pytest.fixture
def four_games() -> ScoreSample:
    # Home margins: +10, -4, -1, +9. Totals: 210, 204, 241, 207.
    return ScoreSample(
        home=np.array([110, 100, 120, 108]),
        away=np.array([100, 104, 121, 99]),
        overtime=np.zeros(4, dtype=bool),
    )


@pytest.fixture(scope="module")
def high_scoring() -> ScoreSample:
    # Expected total 226 against a 220.5 line: the model likes the over.
    return simulate(ScoreModel(mu_home=114.5, mu_away=111.5), n=200_000, seed=5)


def tight_book(bid: float, ask: float) -> OrderBook:
    return OrderBook(bids=[Level(bid, 10_000)], asks=[Level(ask, 10_000)])


def test_spread_outcomes_are_priced_from_each_team_s_side(four_games, spread_away):
    # Lakers are the away team giving 2.5; they win by 3 or more in one game of four.
    lakers, thunder = parse_market(spread_away).outcomes
    assert outcome_probability(four_games, lakers).win == pytest.approx(0.25)
    assert outcome_probability(four_games, thunder).win == pytest.approx(0.75)


def test_home_favourite_spread(four_games, spread_home):
    spread_home.update(
        slug="nba-sas-mem-2026-12-08-spread-home-2pt5",
        question="Spread: Grizzlies (-2.5)",
        line=-2.5,
    )
    grizzlies, spurs = parse_market(spread_home).outcomes
    # The home team wins by 3 or more in two games of four.
    assert outcome_probability(four_games, grizzlies).win == pytest.approx(0.5)
    assert outcome_probability(four_games, spurs).win == pytest.approx(0.5)


def test_total_outcomes(four_games, total):
    total.update(slug="nba-phx-hou-2026-12-06-total-206pt5", line=206.5)
    over, under = parse_market(total).outcomes
    assert outcome_probability(four_games, over).win == pytest.approx(0.75)
    assert outcome_probability(four_games, under).win == pytest.approx(0.25)


def test_team_total_outcomes_use_that_team_s_points(four_games, team_total_away, team_total_home):
    team_total_away.update(slug="nba-mem-por-2026-12-05-team-total-mem-100pt5", line=100.5)
    team_total_home.update(slug="nba-mem-por-2026-12-05-team-total-por-109pt5", line=109.5)
    away_over, away_under = parse_market(team_total_away).outcomes
    home_over, home_under = parse_market(team_total_home).outcomes
    # Away scored 100, 104, 121, 99; home scored 110, 100, 120, 108.
    assert outcome_probability(four_games, away_over).win == pytest.approx(0.5)
    assert outcome_probability(four_games, away_under).win == pytest.approx(0.5)
    assert outcome_probability(four_games, home_over).win == pytest.approx(0.5)
    assert outcome_probability(four_games, home_under).win == pytest.approx(0.5)
    assert outcome_probability(four_games, away_over).win == pytest.approx(
        four_games.team_total_over("away", 100.5).win
    )


def test_outcome_missing_its_side_or_direction_is_an_error(four_games):
    def outcome(**changes) -> Outcome:
        fields = dict(
            token_id="1", name="x", kind="spread", team="home", line=-2.5, direction=None, label="x"
        )
        fields.update(changes)
        return Outcome(**fields)

    with pytest.raises(ValueError):
        outcome_probability(four_games, outcome(team=None))
    with pytest.raises(ValueError):
        outcome_probability(four_games, outcome(kind="total", team=None, line=220.5))
    with pytest.raises(ValueError):
        outcome_probability(four_games, outcome(kind="team_total", team=None, direction="over"))
    with pytest.raises(ValueError):
        outcome_probability(four_games, outcome(kind="moneyline", direction="over"))


def test_market_is_evaluated_side_by_side(high_scoring, total):
    market = parse_market(total)
    # Over quoted 0.49 / 0.50; the under book is its mirror image.
    books = {"3001": tight_book(0.49, 0.50), "3002": tight_book(0.50, 0.51)}

    over, under = evaluate_market(high_scoring, market, books)

    assert over.quote.game == under.quote.game == "nba-phx-hou-2026-12-06"
    assert (over.quote.kind, over.quote.label) == ("total", "全场大 220.5")
    assert under.quote.label == "全场小 220.5"
    assert over.quote.fees == market.fees
    assert 0.60 < over.model_prob < 0.68
    assert over.model_prob + under.model_prob == pytest.approx(1.0)
    assert over.action == "bet"
    assert over.stake == pytest.approx(20.0)
    assert under.action == "pass"
    assert under.reasons[0].startswith("卖一价 0.51 高于最高买入价")


def test_outcome_without_a_book_is_a_pass_not_an_error(high_scoring, total):
    market = parse_market(total)
    over, under = evaluate_market(high_scoring, market, {"3001": tight_book(0.49, 0.50)})
    assert over.action == "bet"
    assert under.action == "pass"
    assert under.reasons == ("订单簿缺少买单或卖单，没有可参考的市场价",)


def test_market_not_accepting_orders_is_a_pass(high_scoring, total):
    total["acceptingOrders"] = False
    books = {"3001": tight_book(0.49, 0.50), "3002": tight_book(0.50, 0.51)}
    recs = evaluate_market(high_scoring, parse_market(total), books)
    assert [r.action for r in recs] == ["pass", "pass"]
    assert recs[0].reasons == ("盘口暂停接单",)


def test_market_minimum_order_size_is_respected(high_scoring, total):
    # The 20 USDC stake buys about 39 shares, below this market's minimum of 50.
    total["orderMinSize"] = 50
    books = {"3001": tight_book(0.49, 0.50)}
    over, _ = evaluate_market(high_scoring, parse_market(total), books)
    assert over.action == "pass"
    assert over.reasons == ("可成交数量不足 50 份",)


def test_several_views_of_a_game_price_each_outcome_at_the_lowest(total):
    market = parse_market(total)
    books = {"3001": tight_book(0.49, 0.50), "3002": tight_book(0.50, 0.51)}
    high = simulate(ScoreModel(mu_home=114.5, mu_away=111.5), n=100_000, seed=0)
    low = simulate(ScoreModel(mu_home=110.0, mu_away=108.5), n=100_000, seed=0)

    over_high, under_high = evaluate_market(high, market, books)
    over_low, under_low = evaluate_market(low, market, books)
    over, under = evaluate_market([high, low], market, books)

    assert over_high.action == "bet" and under_low.model_prob > 0.5
    # Each side is judged by the view that likes it least, so neither is a bet.
    assert over.model_prob == over_low.model_prob < 0.5
    assert under.model_prob == under_high.model_prob < 0.5
    assert over.model_prob + under.model_prob < 1.0
    assert [over.action, under.action] == ["pass", "pass"]
    # One view in a list is the same as that view on its own.
    assert evaluate_market([high], market, books)[0].model_prob == over_high.model_prob
    with pytest.raises(ValueError):
        evaluate_market([], market, books)
