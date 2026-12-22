"""手续费、实际成本与边际。

Polymarket 体育类：只有吃单（taker）付费，fee = 股数 × feeRate × p × (1 − p)，feeRate = 0.05；挂单不收费。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from engpoly.data.polymarket import Book


def taker_fee_per_share(price: float, rate: float = 0.05) -> float:
    return rate * price * (1.0 - price)


def round_to_tick(price: float, tick: float, down: bool = True) -> float:
    n = price / tick
    n = math.floor(n + 1e-9) if down else math.ceil(n - 1e-9)
    return round(n * tick, 6)


@dataclass
class Quote:
    token_id: str
    p_model: float
    best_bid: float | None
    best_ask: float | None
    taker_price: float | None     # 吃单限价 = 吃到目标股数所需的最高价位（保守按它算成本）
    taker_cost: float | None      # 限价 + 手续费
    taker_edge: float | None      # p − 成本
    maker_price: float | None     # 建议挂单价
    maker_edge: float | None
    depth_shares: float           # 目标价位内可吃的股数
    tick: float
    min_size: float

    @property
    def best_edge(self) -> float:
        cands = [e for e in (self.taker_edge, self.maker_edge) if e is not None]
        return max(cands) if cands else -1.0


def quote(token_id: str, p_model: float, book: Book | None, target_usd: float, min_edge: float,
          fee_rate: float = 0.05) -> Quote:
    if book is None:
        return Quote(token_id, p_model, None, None, None, None, None, None, None, 0.0, 0.01, 5.0)
    tick = book.tick_size or 0.01
    ba, bb = book.best_ask, book.best_bid
    taker_price = taker_cost = taker_edge = None
    depth = 0.0
    if ba is not None:
        shares = max(target_usd / max(ba, 0.01), book.min_order_size)
        vwap, got, last = book.ask_vwap(shares)
        if vwap is not None and last is not None:
            taker_price = last
            taker_cost = last + taker_fee_per_share(last, fee_rate)
            taker_edge = p_model - taker_cost
        depth = book.ask_depth_within(p_model - min_edge)
    # 挂单价：比最优买价高一跳，但不超过 (模型概率 − 门槛)，且必须低于最优卖价（post-only 不能吃单）
    maker_price = maker_edge = None
    cap = round_to_tick(p_model - min_edge, tick, down=True)
    candidate = (bb + tick) if bb is not None else cap
    candidate = min(candidate, cap)
    if ba is not None:
        candidate = min(candidate, round_to_tick(ba - tick, tick, down=True))
    if candidate >= tick:
        maker_price = round(candidate, 6)
        maker_edge = p_model - maker_price
    return Quote(token_id, p_model, bb, ba, taker_price, taker_cost, taker_edge, maker_price, maker_edge,
                 depth, tick, book.min_order_size)


def required_edge(family: str, cfg: dict, has_market: bool, uncertain: bool) -> float:
    base = float(cfg.get("min_edge", {}).get(family, 0.03))
    if not has_market:
        base += float(cfg.get("no_market_extra_edge", 0.01))
    if uncertain:
        base += float(cfg.get("uncertainty_extra_edge", 0.015))
    return base
