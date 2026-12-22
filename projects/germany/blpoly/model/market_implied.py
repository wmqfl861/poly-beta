"""博彩赔率去水，并从去水概率反推一对 λ（市场先验）。"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, minimize

from .markets import MarketSpec, one_x_two, price
from .score_matrix import score_matrix


def devig_proportional(odds) -> np.ndarray:
    inv = 1.0 / np.asarray(odds, dtype=float)
    return inv / inv.sum()


def devig_power(odds) -> np.ndarray:
    """power 法：求 k 使 Σ (1/o_i)^k = 1。对冷门方向的抽水分配比比例法更合理。"""
    inv = 1.0 / np.asarray(odds, dtype=float)
    if abs(inv.sum() - 1.0) < 1e-12:
        return inv
    k = brentq(lambda kk: float((inv**kk).sum() - 1.0), 0.05, 20.0)
    p = inv**k
    return p / p.sum()


def implied_lambdas(
    p_home: float,
    p_away: float,
    p_over: float | None = None,
    total_line: float = 2.5,
    rho: float = -0.05,
    init: tuple[float, float] = (1.5, 1.2),
    max_goals: int = 10,
) -> tuple[float, float, float]:
    """在 DC 矩阵上找一对 (λ_主, λ_客)，使主胜、客胜（及大 total_line）概率与市场最接近。

    返回 (λ_主, λ_客, 均方根误差)。
    """
    over = MarketSpec("total_over", total_line)

    def loss(z: np.ndarray) -> float:
        lh, la = np.exp(z)
        m = score_matrix(lh, la, rho, max_goals)
        ph, _, pa = one_x_two(m)
        err = (ph - p_home) ** 2 + (pa - p_away) ** 2
        if p_over is not None:  # 用剔除走水后的公平概率，四分之一盘（如 2.75）也适用
            err += (price(m, over)["p_fair"] - p_over) ** 2
        return float(err)

    res = minimize(loss, np.log(init), method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-14, "maxiter": 4000})
    k = 3 if p_over is not None else 2
    lh, la = np.exp(res.x)
    return float(lh), float(la), float(np.sqrt(res.fun / k))
