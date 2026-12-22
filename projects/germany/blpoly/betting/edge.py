"""手续费、订单簿成交成本、期望收益与下注过滤。

Polymarket 手续费（官方文档 docs.polymarket.com/trading/fees）：
    fee = C × feeRate × p × (1 − p)，体育类 feeRate = 0.05，只对吃单方收取，挂单方免费。
市场对象里的 feeSchedule（rate/exponent）若存在，以市场返回为准。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

SPORTS_TAKER_FEE_RATE = 0.05


def taker_fee_per_share(price: float, rate: float = SPORTS_TAKER_FEE_RATE, exponent: float = 1.0) -> float:
    return rate * (price * (1.0 - price)) ** exponent


def effective_cost(price: float, rate: float = SPORTS_TAKER_FEE_RATE, exponent: float = 1.0, taker: bool = True) -> float:
    """每份（到期兑付 1 美元）的实际成本 = 价格 + 吃单手续费。"""
    return price + (taker_fee_per_share(price, rate, exponent) if taker else 0.0)


def ev_per_dollar(q: float, cost: float) -> float:
    return q / cost - 1.0


def kelly_binary(q: float, cost: float) -> float:
    """二元合约的满凯利比例：f* = (q − c) / (1 − c)。"""
    if cost >= 1.0:
        return 0.0
    return max(0.0, (q - cost) / (1.0 - cost))


def walk_book(
    asks: list[tuple[float, float]],
    usd: float,
    rate: float = SPORTS_TAKER_FEE_RATE,
    exponent: float = 1.0,
) -> dict:
    """按卖单价格从低到高吃进 usd 美元（含手续费）。asks: [(价格, 份数), ...]。"""
    remaining, shares, spent, notional = usd, 0.0, 0.0, 0.0
    for p, size in sorted(asks):
        c = effective_cost(p, rate, exponent)
        take = min(remaining, size * c)
        sh = take / c
        shares += sh
        spent += take
        notional += sh * p
        remaining -= take
        if remaining <= 1e-9:
            break
    return {
        "shares": shares,
        "spent": spent,
        "avg_price": notional / shares if shares else math.nan,
        "avg_cost": spent / shares if shares else math.inf,
        "filled": remaining <= 1e-6,
        "unfilled_usd": max(0.0, remaining),
    }


@dataclass
class EdgeConfig:
    min_ev: float = 0.04          # 含费后每 1 美元期望收益门槛
    z_min: float = 2.0            # (q_模型 − 成本) / 模型标准误 的门槛
    min_price: float = 0.05
    max_price: float = 0.95
    w_model: float = 0.5          # q 向市场中间价收缩时模型的权重
    max_mid_spread: float = 0.06  # 买卖价差超过该值时不信任中间价，改用卖一价作市场参考
    fee_rate: float = SPORTS_TAKER_FEE_RATE
    fee_exponent: float = 1.0
    q_min: float = 0.0            # 只买模型概率在 [q_min, q_max] 的结果
    q_max: float = 1.0


@dataclass
class EdgeResult:
    q_model: float
    q_std: float
    q_used: float
    market_ref: float
    cost: float
    ev: float
    z: float
    kelly_full: float
    passed: bool
    reasons: list[str] = field(default_factory=list)


def evaluate_edge(
    q_model: float,
    q_std: float,
    best_ask: float | None,
    best_bid: float | None,
    cfg: EdgeConfig,
    flags: list[str] | None = None,
) -> EdgeResult:
    """用卖一价评估一个结果是否值得买入（深度由 walk_book 另行检查）。"""
    reasons: list[str] = []
    if best_ask is None or not (0 < best_ask < 1):
        return EdgeResult(q_model, q_std, q_model, math.nan, math.nan, -1.0, 0.0, 0.0, False, ["无卖单"])
    if best_bid is not None and 0 < best_bid < best_ask and best_ask - best_bid <= cfg.max_mid_spread:
        ref = 0.5 * (best_ask + best_bid)
    else:
        ref = best_ask
    q = cfg.w_model * q_model + (1 - cfg.w_model) * ref
    cost = effective_cost(best_ask, cfg.fee_rate, cfg.fee_exponent)
    ev = ev_per_dollar(q, cost)
    z = (q_model - cost) / max(q_std, 1e-6)
    if ev < cfg.min_ev:
        reasons.append(f"EV {ev:.1%} 低于门槛 {cfg.min_ev:.0%}")
    if z < cfg.z_min:
        reasons.append(f"优势只有 {z:.1f} 倍标准误")
    if not (cfg.q_min <= q_model <= cfg.q_max):
        reasons.append(f"模型概率 {q_model:.0%} 不在 {cfg.q_min:.0%}–{cfg.q_max:.0%}")
    if not (cfg.min_price <= best_ask <= cfg.max_price):
        reasons.append(f"价格 {best_ask:.2f} 超出 [{cfg.min_price}, {cfg.max_price}]")
    for f in flags or []:
        reasons.append(f"标记: {f}")
    return EdgeResult(q_model, q_std, q, ref, cost, ev, z, kelly_binary(q, cost), not reasons, reasons)
