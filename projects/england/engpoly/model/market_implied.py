"""庄家赔率去水、反推市场隐含 λ、与模型 λ 融合。"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.optimize import brentq, least_squares

from engpoly.model.markets import Selection, one_x_two, prob
from engpoly.model.score_matrix import dc_matrix


def devig_multiplicative(odds: Sequence[float]) -> list[float]:
    inv = np.array([1.0 / o for o in odds], dtype=float)
    return list(inv / inv.sum())


def devig_power(odds: Sequence[float]) -> list[float]:
    """幂函数法：找 k 使 Σ (1/o)^k = 1。对长赔率的“热门-冷门偏差”比比例法处理得好。"""
    inv = np.array([1.0 / o for o in odds], dtype=float)
    if abs(inv.sum() - 1.0) < 1e-9:
        return list(inv)
    f = lambda k: float((inv ** k).sum() - 1.0)
    lo, hi = 0.5, 3.0
    if f(lo) * f(hi) > 0:
        return devig_multiplicative(odds)
    k = brentq(f, lo, hi)
    p = inv ** k
    return list(p / p.sum())


def devig_shin(odds: Sequence[float]) -> list[float]:
    """Shin 方法（适合三项盘）。"""
    inv = np.array([1.0 / o for o in odds], dtype=float)
    booksum = inv.sum()
    n = len(inv)

    def probs(z: float) -> np.ndarray:
        return (np.sqrt(z ** 2 + 4 * (1 - z) * inv ** 2 / booksum) - z) / (2 * (1 - z))

    try:
        z = brentq(lambda z: probs(z).sum() - 1.0, 0.0, 0.4)
    except ValueError:
        return devig_multiplicative(odds)
    p = probs(z)
    return list(p / p.sum())


def devig(odds: Sequence[float], method: str = "power") -> list[float]:
    if method == "shin" and len(odds) >= 3:
        return devig_shin(odds)
    if method == "power":
        return devig_power(odds)
    return devig_multiplicative(odds)


def implied_lambdas(
    p_home: float,
    p_draw: float,
    p_away: float,
    p_over: float | None = None,
    over_line: float = 2.5,
    rho: float = -0.05,
    prior_total: float = 2.7,
    max_goals: int = 12,
) -> tuple[float, float]:
    """找 (λ_H, λ_A) 使 DC 模型的胜平负（和大 L 球概率）最接近市场去水概率。

    没有大小球时，总进球只能靠平局率间接识别，加一个弱先验把总 λ 拉向 prior_total。
    """
    target = np.array([p_home, p_draw, p_away], dtype=float)

    def resid(x: np.ndarray) -> np.ndarray:
        lh, la = math.exp(x[0]), math.exp(x[1])
        m = dc_matrix(lh, la, rho, max_goals)
        h, d, a = one_x_two(m)
        r = [h - target[0], d - target[1], a - target[2]]
        if p_over is not None:
            r.append(2.0 * (prob(m, Selection("total_over", line=over_line)) - p_over))
        else:
            r.append(0.05 * (math.log(lh + la) - math.log(prior_total)))
        return np.array(r)

    x0 = np.log([prior_total * 0.55, prior_total * 0.45])
    sol = least_squares(resid, x0, bounds=([math.log(0.05)] * 2, [math.log(6.0)] * 2))
    return float(math.exp(sol.x[0])), float(math.exp(sol.x[1]))


def blend_lambdas(
    model: tuple[float, float],
    market: tuple[float, float] | None,
    w_model: float,
    fresh_log_adj: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float]:
    """log λ_final = w·log λ_model + (1−w)·(log λ_market + Δ_fresh)。没有市场数据时只用模型。"""
    if market is None:
        return model
    out = []
    for lm, lk, fr in zip(model, market, fresh_log_adj):
        out.append(math.exp(w_model * math.log(lm) + (1 - w_model) * (math.log(lk) + fr)))
    return out[0], out[1]
