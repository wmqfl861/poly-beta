"""优势计算：拿“可成交价格”而不是中间价去比较。"""
from __future__ import annotations

from .fees import DEFAULT_SPORTS_FEE_RATE, all_in_cost


def vwap_fill(levels: list[tuple[float, float]], shares: float) -> tuple[float, float]:
    """沿卖单簿吃 shares 份的成交均价。levels 按价格从低到高：[(price, size), ...]。"""
    got, cost = 0.0, 0.0
    for price, size in levels:
        take = min(size, shares - got)
        if take <= 0:
            break
        got += take
        cost += take * price
    return (cost / got if got else float("nan")), got


def evaluate_buy(
    fair: float,
    price: float,
    taker: bool = True,
    fee_rate: float = DEFAULT_SPORTS_FEE_RATE,
    min_edge: float = 0.03,
    model_sd: float = 0.0,
    z: float = 1.0,
    fee_exponent: float | None = 1.0,
) -> dict:
    """买入一个份额（YES 或 NO）的优势评估。

    fair：该份额的公允价值（概率，含走水 0.5）；price：可成交价；
    model_sd：公允价的不确定度（来自参数自助法等），用 fair − z·sd 做保守判断。
    """
    cost = all_in_cost(price, taker, fee_rate, fee_exponent)
    edge = fair - cost
    conservative = fair - z * model_sd - cost
    return {
        "cost": cost,
        "edge_prob": edge,
        "ev_per_dollar": edge / cost if cost > 0 else float("nan"),
        "conservative_edge": conservative,
        "ok": conservative >= min_edge,
    }
