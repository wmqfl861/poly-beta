"""单场定价与下注建议的总装：模型/市场融合 → 新闻调整 → 红牌混合 → 比分矩阵 → 五类盘口 → 比价 → 组合 Kelly。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .model.blend import blend_rates
from .model.markets import Market, fair_value, price_board, yes_payoff
from .model.scoreline import deaverage_rates, red_card_mixture_matrix, score_matrix
from .strategy.edge import evaluate_buy
from .strategy.fees import DEFAULT_SPORTS_FEE_RATE, all_in_cost
from .strategy.kelly import BetCandidate, portfolio_kelly


@dataclass
class MatchInputs:
    home: str
    away: str
    model_rates: tuple[float, float]
    market_rates: tuple[float, float] | None = None
    w_model: float = 0.25
    news_dlog: tuple[float, float] = (0.0, 0.0)  # 市场快照之后的新信息：(主队 Δlog λ, 客队 Δlog μ)
    rho: float = -0.05
    draw_inflation: float = 0.0
    p_red_home: float | None = None
    p_red_away: float | None = None
    league_p_red: float = 0.11
    max_goals: int = 12


def price_match(x: MatchInputs) -> tuple[np.ndarray, pd.DataFrame, dict]:
    lam, mu = blend_rates(x.model_rates, x.market_rates, x.w_model, x.news_dlog)
    if x.p_red_home is not None and x.p_red_away is not None:
        lam11, mu11 = deaverage_rates(lam, mu, x.league_p_red)
        P = red_card_mixture_matrix(
            lam11, mu11, x.p_red_home, x.p_red_away, rho=x.rho, draw_inflation=x.draw_inflation, max_goals=x.max_goals
        )
    else:
        P = score_matrix(lam, mu, x.rho, x.draw_inflation, x.max_goals)
    board = price_board(P, home_name=x.home, away_name=x.away)
    return P, board, {"lam": lam, "mu": mu}


def recommend(
    P: np.ndarray,
    quotes: list[dict],
    bankroll: float,
    home: str = "主队",
    away: str = "客队",
    min_edge: float = 0.03,
    kelly_fraction: float = 0.25,
    max_total: float = 0.06,
    max_per_market: float = 0.03,
    fee_rate: float = DEFAULT_SPORTS_FEE_RATE,
    taker: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """quotes：[{market: Market, side: 'yes'|'no', ask: 卖一价, ask_size: 卖一数量}, ...]"""
    n = P.shape[0] - 1
    rows, cands = [], []
    for qt in quotes:
        m: Market = qt["market"]
        fy = fair_value(P, m)
        fair = fy if qt["side"] == "yes" else 1.0 - fy
        ev = evaluate_buy(fair, qt["ask"], taker=taker, fee_rate=fee_rate, min_edge=min_edge, model_sd=qt.get("model_sd", 0.0))
        label = m.label(home, away) + (" YES" if qt["side"] == "yes" else " NO")
        rows.append({"盘口": label, "公允价": fair, "卖一价": qt["ask"], "含费成本": ev["cost"], "优势": ev["edge_prob"], "每美元EV": ev["ev_per_dollar"], "入选": ev["ok"]})
        if ev["ok"]:
            Y = yes_payoff(m, n)
            cands.append((len(rows) - 1, qt, BetCandidate(label, Y if qt["side"] == "yes" else 1.0 - Y, all_in_cost(qt["ask"], taker, fee_rate), max_per_market)))
    table = pd.DataFrame(rows)
    table["建议金额"] = 0.0
    table["份数"] = 0.0
    result: dict = {}
    if cands:
        result = portfolio_kelly(P, [c for _, _, c in cands], kelly_fraction, max_total)
        for (row_idx, qt, c), f in zip(cands, result["fractions"]):
            shares = min(f * bankroll / c.cost, qt.get("ask_size", np.inf))
            table.loc[row_idx, "份数"] = shares
            table.loc[row_idx, "建议金额"] = shares * c.cost
    return table, result
