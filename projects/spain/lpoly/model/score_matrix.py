"""由进球期望 λ 生成比分概率矩阵 P(x, y)：Dixon-Coles 低比分修正 + 可选平局膨胀 + 西班牙比分形状校正。"""
from __future__ import annotations

import numpy as np
from scipy.stats import poisson


def dc_tau(lh: float, la: float, rho: float, n: int) -> np.ndarray:
    """Dixon & Coles (1997) 的 τ 修正矩阵。rho 通常为负（0:0、1:1 更多）。"""
    tau = np.ones((n, n))
    tau[0, 0] = 1.0 - lh * la * rho
    tau[0, 1] = 1.0 + lh * rho
    tau[1, 0] = 1.0 + la * rho
    tau[1, 1] = 1.0 - rho
    return np.clip(tau, 1e-9, None)


def btts_shape(M: np.ndarray, theta: float) -> np.ndarray:
    """西班牙比分形状校正：在主胜 / 平 / 客胜三类里各自把“双方都进球”的比分乘以 e^θ，再把该类缩放回原来的总概率。

    胜平负概率完全不变，只改变每一类内部的比分形状。θ > 0：双方都进球更常见（落后方压上、领先方回收，
    比赛进程带来的进球相关性）。西甲西乙 2021–26 样本外：独立泊松 + Dixon-Coles 平均把“双方进球”低估约 4 个百分点。
    """
    if not theta:
        return M
    n = M.shape[0]
    i, j = np.indices((n, n))
    t = M * np.where((i > 0) & (j > 0), np.exp(theta), 1.0)
    out = np.zeros_like(M)
    for cls in (i > j, i == j, i < j):
        m0, m1 = M[cls].sum(), t[cls].sum()
        if m1 > 0:
            out[cls] = t[cls] * (m0 / m1)
    return out / out.sum()


def score_matrix(lh: float, la: float, rho: float = 0.0, draw_infl: float = 0.0,
                 max_goals: int = 10, btts_tilt: float = 0.0) -> np.ndarray:
    """返回 (max_goals+1)×(max_goals+1) 矩阵，行 = 主队进球，列 = 客队进球，总和为 1。"""
    n = max_goals + 1
    k = np.arange(n)
    M = np.outer(poisson.pmf(k, lh), poisson.pmf(k, la))
    if rho:
        M *= dc_tau(lh, la, rho, n)
    if draw_infl:
        M[np.diag_indices(n)] *= (1.0 + draw_infl)
    M = np.clip(M, 0.0, None)
    M = M / M.sum()
    if btts_tilt:
        M = btts_shape(M, btts_tilt)
    return M


def score_matrices(lh, la, rho=0.0, draw_infl=0.0, max_goals: int = 10, btts_tilt=0.0) -> np.ndarray:
    """向量化版本：每个参数可以是标量或长度 n 的数组，返回 (n, G, G)，与逐场调用 score_matrix 结果一致。"""
    lh, la = np.atleast_1d(np.asarray(lh, float)), np.atleast_1d(np.asarray(la, float))
    n = max(len(lh), len(la))
    lh, la = np.broadcast_to(lh, (n,)), np.broadcast_to(la, (n,))
    rho = np.broadcast_to(np.asarray(rho, float), (n,))
    di = np.broadcast_to(np.asarray(draw_infl, float), (n,))
    th = np.broadcast_to(np.asarray(btts_tilt, float), (n,))
    g = max_goals + 1
    k = np.arange(g)
    M = poisson.pmf(k[None, :], lh[:, None])[:, :, None] * poisson.pmf(k[None, :], la[:, None])[:, None, :]
    tau = np.ones((n, g, g))
    tau[:, 0, 0] = 1.0 - lh * la * rho
    tau[:, 0, 1] = 1.0 + lh * rho
    tau[:, 1, 0] = 1.0 + la * rho
    tau[:, 1, 1] = 1.0 - rho
    M = np.clip(M * np.clip(tau, 1e-9, None), 0.0, None)
    idx = np.arange(g)
    M[:, idx, idx] *= (1.0 + di)[:, None]
    M = M / M.sum((1, 2), keepdims=True)
    if np.any(th != 0):
        M = btts_shape_many(M, th)
    return M


def btts_shape_many(M: np.ndarray, theta) -> np.ndarray:
    """btts_shape 的向量化版本：M (n,G,G)，theta 标量或 (n,)。"""
    n, g, _ = M.shape
    th = np.broadcast_to(np.asarray(theta, float), (n,))
    i, j = np.indices((g, g))
    both = ((i > 0) & (j > 0)).astype(float)
    t = M * np.exp(th[:, None, None] * both[None])
    out = np.zeros_like(M)
    for cls in (i > j, i == j, i < j):
        m0 = (M * cls).sum((1, 2), keepdims=True)
        m1 = (t * cls).sum((1, 2), keepdims=True)
        out = out + t * cls * (m0 / np.clip(m1, 1e-300, None))
    return out / out.sum((1, 2), keepdims=True)


def expected_goals(M: np.ndarray) -> tuple[float, float]:
    k = np.arange(M.shape[0])
    return float((M.sum(1) * k).sum()), float((M.sum(0) * k).sum())
