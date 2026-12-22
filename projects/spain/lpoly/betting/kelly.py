"""Kelly 仓位：单注闭式解，以及同一场多注在比分矩阵上的联合优化。"""
from __future__ import annotations

import logging

import numpy as np
from scipy.optimize import minimize

log = logging.getLogger(__name__)


def effective_price(price: float, fee_rate: float, maker: bool = False) -> float:
    """每股实际成本：吃单 = p + rate·p·(1-p)；挂单不收手续费。"""
    return price if maker else price + fee_rate * price * (1.0 - price)


def kelly_binary(q: float, price_eff: float) -> float:
    """二元合约（成本 price_eff，赢得 1）的全 Kelly 比例：(q - p)/(1 - p)。"""
    if price_eff <= 0 or price_eff >= 1:
        return 0.0
    return max(0.0, (q - price_eff) / (1.0 - price_eff))


def return_matrix(mask: np.ndarray, price_eff: float) -> np.ndarray:
    """每单位本金在每个比分下的回报：兑付时 1/p − 1，否则 −1。"""
    return mask * (1.0 / price_eff) - 1.0


def kelly_joint(P: np.ndarray, returns: list[np.ndarray], max_total: float = 0.99) -> np.ndarray:
    """最大化 Σ P(x,y)·log(1 + Σ_j s_j r_j(x,y))，s_j ≥ 0，Σ s_j ≤ max_total。返回全 Kelly 比例。"""
    if not returns:
        return np.zeros(0)
    p = P.ravel()
    keep = p > 1e-12
    p = p[keep] / p[keep].sum()
    R = np.stack([r.ravel()[keep] for r in returns], axis=1)
    k = R.shape[1]

    def f(s):
        W = 1.0 + R @ s
        if np.any(W <= 1e-9):
            return 1e9, np.zeros(k)
        val = -(p * np.log(W)).sum()
        grad = -(R.T @ (p / W))
        return val, grad

    # 初值：各自单独的 Kelly（按边际概率），再整体缩放到可行域
    s0 = np.full(k, 0.0)
    for j in range(k):
        win = (R[:, j] > 0)
        q = float(p[win].sum())
        if win.any():
            pe = 1.0 / (R[win, j][0] + 1.0)
            s0[j] = kelly_binary(q, pe) * 0.5
    if s0.sum() > max_total * 0.5:
        s0 *= (max_total * 0.5) / s0.sum()
    cons = [{"type": "ineq", "fun": lambda s: max_total - s.sum(), "jac": lambda s: -np.ones(k)}]
    res = minimize(f, s0, jac=True, method="SLSQP", bounds=[(0.0, max_total)] * k, constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-12})
    if not res.success:      # P1-1：求解失败时退回“各自单独的 Kelly × 0.5”（就是初值）
        log.warning("联合 Kelly 求解没有成功（%s），改用各自单独的 Kelly × 0.5", getattr(res, "message", ""))
        s = np.clip(s0, 0.0, None)
        s[s < 1e-6] = 0.0
        return s
    s = np.clip(res.x, 0.0, None)
    s[s < 1e-6] = 0.0
    return s


def expected_log_growth(P: np.ndarray, returns: list[np.ndarray], s: np.ndarray) -> float:
    W = 1.0 + sum(sj * r for sj, r in zip(s, returns))
    return float((P * np.log(np.clip(W, 1e-12, None))).sum())
