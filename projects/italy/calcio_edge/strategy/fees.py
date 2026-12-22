"""Polymarket 手续费。

官方文档公式：fee = C × feeRate × p × (1 − p)，C 为成交份数，p 为成交价；
只有吃单（taker）付费，挂单（maker）不付费。体育类 feeRate = 0.05（2026-11-20 调整后仍为 0.05，
50¢ 处每 100 份最多 1.25 USDC）。费率可能再变，实盘请从 Gamma API 市场对象的费率字段读取。
"""
from __future__ import annotations

DEFAULT_SPORTS_FEE_RATE = 0.05


def taker_fee_per_share(price: float, fee_rate: float = DEFAULT_SPORTS_FEE_RATE, exponent: float | None = 1.0) -> float:
    """每份吃单手续费 = feeRate × (p(1 − p))^exponent。Gamma 的 feeSchedule 里有 exponent（2026-12 是 1，
    即官方文档的 feeRate × p × (1 − p)）；没有这个字段时按 1。"""
    e = 1.0 if exponent is None else float(exponent)
    if e == 1.0:
        return fee_rate * price * (1.0 - price)  # 和以前逐位相同的算法（浮点运算顺序不变）
    return fee_rate * (price * (1.0 - price)) ** e


def all_in_cost(price: float, taker: bool = True, fee_rate: float = DEFAULT_SPORTS_FEE_RATE,
                exponent: float | None = 1.0) -> float:
    """买入 1 份的总成本（价格 + 吃单手续费）。"""
    return price + (taker_fee_per_share(price, fee_rate, exponent) if taker else 0.0)
