"""仓位：分数凯利 + 同场多盘口联合凯利 + 资金上限。"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from ..model.markets import MarketSpec, settlement


def joint_kelly_full(m: np.ndarray, bets: list[tuple[MarketSpec, float]]) -> np.ndarray:
    """同一场比赛多注的满凯利比例（相对资金）。bets: [(盘口, 每份实际成本 c), ...]。

    在比分矩阵 m 上最大化 Σ M_ij · log(1 + Σ_k f_k R_k(i,j))，
    R_k = 1/c−1（赢）、0（走水）、−1（输）。相关的注会被自动降权。
    """
    if not bets:
        return np.zeros(0)
    n = m.shape[0]
    rets = []
    for spec, c in bets:
        win, push = settlement(spec, n)
        lose = 1.0 - win - push
        rets.append(win * (1.0 / c - 1.0) - lose)
    r = np.stack(rets)
    mask = m > 1e-12
    p = m[mask]
    rk = r[:, mask]  # (k, s)

    def neg(f: np.ndarray) -> float:
        w = 1.0 + f @ rk
        if np.any(w <= 1e-9):
            return 1e9
        return -float(p @ np.log(w))

    def grad(f: np.ndarray) -> np.ndarray:
        w = np.maximum(1.0 + f @ rk, 1e-9)
        return -(rk @ (p / w))

    k = len(bets)
    x0 = np.full(k, 0.01)
    cons = [{"type": "ineq", "fun": lambda f: 0.99 - f.sum(), "jac": lambda f: -np.ones_like(f)}]
    res = minimize(neg, x0, jac=grad, bounds=[(0.0, 0.99)] * k, constraints=cons, method="SLSQP", options={"ftol": 1e-12, "maxiter": 500})
    f = np.clip(res.x, 0.0, None)
    f[f < 1e-6] = 0.0
    return f


def size_match(
    m: np.ndarray,
    bets: list[tuple[MarketSpec, float]],
    fraction: float = 0.25,
    max_single: float = 0.02,
    max_match: float = 0.05,
) -> np.ndarray:
    """分数凯利 + 单注/单场上限。返回每注占资金的比例。"""
    f = joint_kelly_full(m, bets) * fraction
    f = np.minimum(f, max_single)
    tot = f.sum()
    if tot > max_match:
        f *= max_match / tot
    return f


def cap_daily(stakes: np.ndarray, max_day: float = 0.15) -> np.ndarray:
    tot = float(np.sum(stakes))
    return stakes * (max_day / tot) if tot > max_day else stakes
