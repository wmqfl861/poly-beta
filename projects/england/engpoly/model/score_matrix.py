"""比分矩阵：Dixon–Coles 修正 + 红牌情景混合。

矩阵 M[i, j] = P(主队进 i 球, 客队进 j 球)，i, j = 0..max_goals。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.special import gammaln


def poisson_pmf_vec(lam: float, n: int) -> np.ndarray:
    k = np.arange(n + 1)
    lam = max(float(lam), 1e-9)
    return np.exp(k * np.log(lam) - lam - gammaln(k + 1))


def dc_tau(i: int, j: int, lh: float, la: float, rho: float) -> float:
    if i == 0 and j == 0:
        return 1.0 - lh * la * rho
    if i == 0 and j == 1:
        return 1.0 + lh * rho
    if i == 1 and j == 0:
        return 1.0 + la * rho
    if i == 1 and j == 1:
        return 1.0 - rho
    return 1.0


def dc_matrix(lh: float, la: float, rho: float = 0.0, max_goals: int = 15) -> np.ndarray:
    """Dixon–Coles 比分矩阵（已归一化）。"""
    ph = poisson_pmf_vec(lh, max_goals)
    pa = poisson_pmf_vec(la, max_goals)
    m = np.outer(ph, pa)
    if rho:
        for (i, j) in ((0, 0), (0, 1), (1, 0), (1, 1)):
            m[i, j] *= max(dc_tau(i, j, lh, la, rho), 1e-12)
    m /= m.sum()
    return m


@dataclass
class RedCardParams:
    p_home: float = 0.0          # 主队本场至少一张红牌的概率
    p_away: float = 0.0
    delta_sanctioned: float = 0.35
    delta_opponent: float = 0.45
    time_bin_weights: Sequence[float] = (0.06, 0.10, 0.14, 0.18, 0.24, 0.28)
    baseline_p: float | None = None  # 联赛平均红牌概率；给出时先把 λ 换算成“无红牌”λ


def remaining_fractions(n_bins: int) -> np.ndarray:
    """红牌落在第 k 个时段（均分 90 分钟）时，红牌后剩余比赛时间的比例（取时段中点）。"""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    mids = (edges[:-1] + edges[1:]) / 2.0
    return 1.0 - mids


def expected_remaining(weights: Sequence[float]) -> float:
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    return float((w * remaining_fractions(len(w))).sum())


def clean_lambdas(lh: float, la: float, rc: RedCardParams) -> tuple[float, float]:
    """基础模型的 λ 已含联赛平均红牌风险；换算成“无红牌”的 λ，避免重复计算。"""
    if not rc.baseline_p:
        return lh, la
    p = rc.baseline_p
    r = expected_remaining(rc.time_bin_weights)
    # 一阶近似：E[λ_H] = λ_H_clean × (1 − p·δs·r + p·δc·r)
    f = 1.0 - p * rc.delta_sanctioned * r + p * rc.delta_opponent * r
    return lh / f, la / f


def red_card_mixture(lh: float, la: float, rho: float, rc: RedCardParams, max_goals: int = 15) -> np.ndarray:
    """四种情景（无红牌 / 主队红 / 客队红 / 双方各红）的比分矩阵混合。"""
    lh0, la0 = clean_lambdas(lh, la, rc)
    base = dc_matrix(lh0, la0, rho, max_goals)
    ph, pa = float(np.clip(rc.p_home, 0, 0.9)), float(np.clip(rc.p_away, 0, 0.9))
    if ph <= 0 and pa <= 0 and not rc.baseline_p:
        return base
    w = np.asarray(rc.time_bin_weights, dtype=float)
    w = w / w.sum()
    rem = remaining_fractions(len(w))

    def scenario(home_red: bool) -> np.ndarray:
        acc = np.zeros_like(base)
        for qk, rk in zip(w, rem):
            if home_red:
                l1, l2 = lh0 * (1 - rc.delta_sanctioned * rk), la0 * (1 + rc.delta_opponent * rk)
            else:
                l1, l2 = lh0 * (1 + rc.delta_opponent * rk), la0 * (1 - rc.delta_sanctioned * rk)
            # 红牌后比赛状态改变，低比分修正按原 ρ 近似
            acc += qk * dc_matrix(l1, l2, rho, max_goals)
        return acc

    m = (1 - ph) * (1 - pa) * base + ph * pa * base
    if ph > 0:
        m += ph * (1 - pa) * scenario(True)
    if pa > 0:
        m += (1 - ph) * pa * scenario(False)
    m /= m.sum()
    return m


def matrix_means(m: np.ndarray) -> tuple[float, float]:
    n = m.shape[0]
    g = np.arange(n)
    return float((m.sum(axis=1) * g).sum()), float((m.sum(axis=0) * g).sum())
