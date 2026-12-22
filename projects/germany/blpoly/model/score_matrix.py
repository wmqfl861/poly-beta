"""比分概率矩阵：带 Dixon-Coles 低比分修正的双泊松分布。

矩阵约定：M[i, j] = P(主队进 i 球, 客队进 j 球)，行 = 主队进球，列 = 客队进球。
"""
from __future__ import annotations

import numpy as np
from scipy.stats import poisson

DEFAULT_MAX_GOALS = 10


def rho_bounds(lam_h: float, lam_a: float) -> tuple[float, float]:
    """τ 修正保持非负时 ρ 的可行区间（Dixon & Coles, 1997）。"""
    lo = max(-1.0 / lam_h, -1.0 / lam_a)
    hi = min(1.0 / (lam_h * lam_a), 1.0)
    return lo, hi


def dc_tau(hg: np.ndarray, ag: np.ndarray, lam_h: np.ndarray, lam_a: np.ndarray, rho: float) -> np.ndarray:
    """逐场计算 τ(x, y)。hg/ag 为整数进球数组，lam_h/lam_a 为对应 λ。"""
    hg = np.asarray(hg)
    ag = np.asarray(ag)
    tau = np.ones(np.broadcast(hg, ag, lam_h, lam_a).shape, dtype=float)
    lam_h = np.broadcast_to(lam_h, tau.shape)
    lam_a = np.broadcast_to(lam_a, tau.shape)
    hg = np.broadcast_to(hg, tau.shape)
    ag = np.broadcast_to(ag, tau.shape)
    m00 = (hg == 0) & (ag == 0)
    m01 = (hg == 0) & (ag == 1)
    m10 = (hg == 1) & (ag == 0)
    m11 = (hg == 1) & (ag == 1)
    tau[m00] = 1.0 - lam_h[m00] * lam_a[m00] * rho
    tau[m01] = 1.0 + lam_h[m01] * rho
    tau[m10] = 1.0 + lam_a[m10] * rho
    tau[m11] = 1.0 - rho
    return tau


def score_matrix(lam_h: float, lam_a: float, rho: float = 0.0, max_goals: int = DEFAULT_MAX_GOALS) -> np.ndarray:
    """返回 (max_goals+1)×(max_goals+1) 的比分概率矩阵（已截断并归一化）。"""
    if not (lam_h > 0 and lam_a > 0):
        raise ValueError(f"λ 必须为正数: lam_h={lam_h}, lam_a={lam_a}")
    g = np.arange(max_goals + 1)
    m = np.outer(poisson.pmf(g, lam_h), poisson.pmf(g, lam_a))
    if rho:
        lo, hi = rho_bounds(lam_h, lam_a)
        r = float(np.clip(rho, lo, hi))
        m[0, 0] *= 1.0 - lam_h * lam_a * r
        m[0, 1] *= 1.0 + lam_h * r
        m[1, 0] *= 1.0 + lam_a * r
        m[1, 1] *= 1.0 - r
    m = np.clip(m, 0.0, None)
    return m / m.sum()


def expected_goals(m: np.ndarray) -> tuple[float, float]:
    """从矩阵反算两队期望进球（截断后，略小于 λ）。"""
    g = np.arange(m.shape[0])
    return float((m.sum(axis=1) * g).sum()), float((m.sum(axis=0) * g).sum())


def sample_scores(m: np.ndarray, size: int, rng: np.random.Generator) -> np.ndarray:
    """按矩阵抽样比分，返回 shape=(size, 2) 的整数数组。"""
    flat = m.ravel()
    idx = rng.choice(flat.size, size=size, p=flat / flat.sum())
    n = m.shape[1]
    return np.column_stack([idx // n, idx % n])
