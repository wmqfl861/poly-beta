import numpy as np

from calcio_edge.model.markets import HOME, Market, fair_value, yes_payoff
from calcio_edge.model.scoreline import score_matrix
from calcio_edge.pricing import MatchInputs, price_match, recommend
from calcio_edge.strategy.edge import evaluate_buy, vwap_fill
from calcio_edge.strategy.fees import all_in_cost, taker_fee_per_share
from calcio_edge.strategy.kelly import BetCandidate, portfolio_kelly, single_kelly

P = score_matrix(1.6, 1.0, -0.05, max_goals=12)
N = P.shape[0] - 1


def test_fee_table_matches_docs():
    assert abs(taker_fee_per_share(0.50) * 100 - 1.25) < 1e-12
    assert abs(taker_fee_per_share(0.25) * 100 - 0.9375) < 1e-12
    assert all_in_cost(0.4, taker=False) == 0.4


def test_single_bet_matches_closed_form():
    q = fair_value(P, Market("home_win"))
    c = q - 0.06
    res = portfolio_kelly(P, [BetCandidate("h", yes_payoff(Market("home_win"), N), c, 1.0)], 1.0, 1.0)
    assert abs(res["full_kelly"][0] - single_kelly(q, c)) < 2e-3


def test_duplicate_bets_do_not_double_size():
    q = fair_value(P, Market("home_win"))
    c = q - 0.06
    Y = yes_payoff(Market("home_win"), N)
    res = portfolio_kelly(P, [BetCandidate("a", Y, c, 1.0), BetCandidate("b", Y, c, 1.0)], 1.0, 1.0)
    assert abs(res["full_kelly"].sum() - single_kelly(q, c)) < 3e-3


def test_negative_ev_gets_zero():
    q = fair_value(P, Market("total", 2.5))
    res = portfolio_kelly(P, [BetCandidate("o", yes_payoff(Market("total", 2.5), N), q + 0.03, 1.0)], 1.0, 1.0)
    assert res["fractions"][0] == 0.0


def test_caps_are_respected():
    q = fair_value(P, Market("home_win"))
    res = portfolio_kelly(P, [BetCandidate("h", yes_payoff(Market("home_win"), N), q - 0.15, 0.02)], 0.5, 0.06)
    assert res["fractions"][0] <= 0.02 + 1e-12


def test_vwap_and_edge():
    px, got = vwap_fill([(0.40, 100), (0.42, 100)], 150)
    assert got == 150 and abs(px - (0.40 * 100 + 0.42 * 50) / 150) < 1e-12
    ev = evaluate_buy(0.50, 0.44, min_edge=0.03)
    assert ev["ok"] and ev["cost"] > 0.44


def test_recommend_end_to_end():
    Pn, board, _ = price_match(MatchInputs("A", "B", (1.7, 0.9), rho=-0.05))
    fair = fair_value(Pn, Market("spread", -1.5, HOME))
    quotes = [{"market": Market("spread", -1.5, HOME), "side": "yes", "ask": round(fair - 0.06, 2), "ask_size": 500.0},
              {"market": Market("draw"), "side": "yes", "ask": 0.40, "ask_size": 500.0}]
    table, res = recommend(Pn, quotes, bankroll=1000)
    assert table.loc[0, "入选"] and not table.loc[1, "入选"]
    assert 0 < table.loc[0, "建议金额"] <= 30.0 + 1e-9
    assert np.isclose(table.loc[1, "建议金额"], 0.0)
