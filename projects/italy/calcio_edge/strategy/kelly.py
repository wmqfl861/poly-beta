"""基于比分情景的组合 Kelly。

同一场比赛的多个盘口（如“主胜”与“大 2.5”、“主 -1.5”与“主队大 1.5”）高度相关，
不能各自独立算 Kelly。这里把每个比分 (i, j) 当成一个情景，最大化期望对数财富：

    max_f  Σ_ij P_ij · log(1 + Σ_k f_k · (Y_k[i,j] / c_k − 1))

f_k 为投入第 k 个份额的资金占比，c_k 为每份总成本（价格 + 手续费），Y_k 为回报矩阵。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass
class BetCandidate:
    name: str
    payoff: np.ndarray  # 每份回报矩阵，取值 0 / 0.5 / 1，尺寸与比分矩阵一致
    cost: float         # 每份总成本
    max_fraction: float = 0.03  # 单个盘口上限（占资金比例，分数 Kelly 之后再截断）


def single_kelly(q: float, cost: float) -> float:
    """单个二元份额的满 Kelly：f* = (q − c) / (1 − c)。"""
    return max(0.0, (q - cost) / (1.0 - cost))


def portfolio_kelly(
    P: np.ndarray,
    candidates: list[BetCandidate],
    kelly_fraction: float = 0.25,
    max_total: float = 0.06,
) -> dict:
    if not candidates:
        return {"fractions": np.zeros(0), "full_kelly": np.zeros(0)}
    p = P.ravel()
    mask = p > 1e-12
    p = p[mask] / p[mask].sum()
    R = np.array([c.payoff.ravel()[mask] / c.cost - 1.0 for c in candidates])  # K × S
    K = len(candidates)

    def fun(x):
        W = np.maximum(1.0 + x @ R, 1e-12)
        return -float(np.sum(p * np.log(W))), -(R @ (p / W))

    ev = R @ p
    x0 = np.where(ev > 0, 1e-3, 0.0)
    cons = [{"type": "ineq", "fun": lambda x: 0.999 - x.sum(), "jac": lambda x: -np.ones(K)}]
    res = minimize(fun, x0, jac=True, method="SLSQP", bounds=[(0.0, 0.999)] * K, constraints=cons)
    full = np.clip(res.x, 0.0, None)
    full[full < 1e-6] = 0.0

    frac = full * kelly_fraction
    frac = np.minimum(frac, np.array([c.max_fraction for c in candidates]))
    if frac.sum() > max_total:
        frac *= max_total / frac.sum()

    W = 1.0 + frac @ R
    return {
        "fractions": frac,
        "full_kelly": full,
        "expected_return": float(np.sum(p * (W - 1.0))),
        "expected_log_growth": float(np.sum(p * np.log(np.maximum(W, 1e-12)))),
        "prob_loss": float(np.sum(p[W < 1.0 - 1e-12])),
        "worst_case": float(W.min() - 1.0),
        "converged": bool(res.success),
    }
