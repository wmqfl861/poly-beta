"""同场联合凯利：同一场比赛的多个盘口都按最终比分结算，按比分场景一起优化仓位。

max_f  Σ_{i,j} P(i,j) · log(1 + Σ_k f_k R_k(i,j))，R_k = 结算价/成本 − 1。
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def joint_kelly(
    matrix: np.ndarray,
    payoffs: list[np.ndarray],
    costs: list[float],
    *,
    max_total: float = 0.12,
    max_each: float | None = None,
    fraction: float = 0.25,
    base: np.ndarray | None = None,
) -> np.ndarray:
    """返回每注占资金的比例（已乘分数凯利）。max_total / max_each 是乘分数之前的上限。

    base：已有持仓在每个比分下带来的资金变化（占权益的比例，与 matrix 同形状，已按实际仓位计）。
    优化时把它当作固定项，只求新增部分；因为实际仓位 = 分数 × 全凯利，这里先除以 fraction 换算。
    """
    K = len(payoffs)
    if K == 0:
        return np.zeros(0)
    P = matrix.ravel()
    keep = P > 1e-12
    P = P[keep] / P[keep].sum()
    B = np.zeros(int(keep.sum())) if base is None else np.asarray(base, dtype=float).ravel()[keep] / max(fraction, 1e-9)
    R = np.stack([pay.ravel()[keep] / max(c, 1e-6) - 1.0 for pay, c in zip(payoffs, costs)], axis=1)
    ev = P @ R
    active = ev > 1e-9
    out = np.zeros(K)
    if not active.any():
        return out
    Ra = R[:, active]
    Ka = Ra.shape[1]
    cap_each = max_each if max_each is not None else max_total

    if (1.0 + B <= 1e-9).any():
        return out  # 已有持仓在某些比分下会亏光：不再加仓

    def obj(f: np.ndarray) -> float:
        w = 1.0 + B + Ra @ f
        if (w <= 1e-12).any():
            return 1e6
        return -float((P * np.log(w)).sum())

    def grad(f: np.ndarray) -> np.ndarray:
        w = np.clip(1.0 + B + Ra @ f, 1e-12, None)
        return -(Ra.T @ (P / w))

    cons = [{"type": "ineq", "fun": lambda f: max_total - f.sum(), "jac": lambda f: -np.ones_like(f)}]
    f0 = np.full(Ka, min(0.005, max_total / (2 * Ka)))
    res = minimize(obj, f0, jac=grad, bounds=[(0.0, cap_each)] * Ka, constraints=cons, method="SLSQP",
                   options={"maxiter": 300, "ftol": 1e-12})
    f = np.clip(res.x if res.success or res.x is not None else f0, 0.0, None)
    out[active] = f
    return out * fraction


def single_kelly(p: float, cost: float) -> float:
    """单注凯利：买入成本 c、结算 1 的二元合约，f* = (p − c) / (1 − c)。"""
    if cost <= 0 or cost >= 1:
        return 0.0
    return max(0.0, (p - cost) / (1.0 - cost))
