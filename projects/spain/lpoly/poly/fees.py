"""Polymarket 手续费与订单簿可成交价计算。

文档公式：fee = C × feeRate × p × (1 − p)，C = 成交股数，p = 成交价；
体育类吃单费率 0.05，挂单（maker）不收费；手续费保留 5 位小数。
"""
from __future__ import annotations

from dataclasses import dataclass


def taker_fee(shares: float, price: float, rate: float = 0.05) -> float:
    return round(shares * rate * price * (1.0 - price), 5)


@dataclass
class Fill:
    shares: float
    cost: float            # 含手续费的总花费（USDC）
    fee: float
    avg_price: float       # 不含手续费的成交均价
    eff_price: float       # 含手续费的每股成本
    worst_price: float
    filled_all: bool


def walk_book_buy(asks: list[tuple[float, float]], budget: float, rate: float = 0.05,
                  max_price: float = 1.0) -> Fill:
    """按预算 budget（USDC，含手续费）逐档吃卖单；asks = [(价格, 股数)]。"""
    remaining = budget
    shares = cost = fee = notional = 0.0
    worst = 0.0
    for price, size in sorted(asks, key=lambda x: x[0]):
        if price > max_price or remaining <= 1e-9:
            break
        unit = price + rate * price * (1 - price)
        take = min(size, remaining / unit)
        if take <= 0:
            break
        f = rate * take * price * (1 - price)
        shares += take
        notional += take * price
        fee += f
        cost += take * price + f
        remaining -= take * price + f
        worst = price
    if shares <= 0:
        return Fill(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False)
    return Fill(shares=shares, cost=cost, fee=round(fee, 5), avg_price=notional / shares,
                eff_price=cost / shares, worst_price=worst, filled_all=remaining <= 1e-6)


def depth_until(asks: list[tuple[float, float]], max_price: float) -> float:
    """价格不高于 max_price 的卖单总金额（USDC，不含费）。"""
    return sum(p * s for p, s in asks if p <= max_price)


def round_to_tick(price: float, tick: float, down: bool = True) -> float:
    if tick <= 0:
        return price
    n = price / tick
    n = int(n + 1e-9) if down else int(-(-n // 1))
    return round(n * tick, 6)
