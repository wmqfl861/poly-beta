"""比分概率矩阵：Dixon-Coles 低比分修正、平局膨胀、红牌混合。

矩阵约定：P[i, j] = P(主队进 i 球, 客队进 j 球)，只统计常规时间（90 分钟 + 补时），
与 Polymarket 足球盘口 "Reg Time" 的结算口径一致（加时、点球不计）。
"""
from __future__ import annotations

import numpy as np
from scipy.stats import poisson


def default_max_goals(lam: float, mu: float) -> int:
    """截断上限：保证尾部概率可以忽略。"""
    m = max(lam, mu)
    return int(max(10, np.ceil(m + 8.0 * np.sqrt(m) + 2.0)))


def dc_tau(lam: float, mu: float, rho: float, n: int) -> np.ndarray:
    """Dixon-Coles 修正因子 τ：只改变 0-0、0-1、1-0、1-1 四格，且总概率守恒。"""
    tau = np.ones((n + 1, n + 1))
    tau[0, 0] = 1.0 - lam * mu * rho
    tau[0, 1] = 1.0 + lam * rho
    tau[1, 0] = 1.0 + mu * rho
    tau[1, 1] = 1.0 - rho
    return tau


def rho_bounds(lam: float, mu: float) -> tuple[float, float]:
    """保证四个 τ 都非负的 ρ 取值范围。"""
    lo = max(-1.0 / lam, -1.0 / mu)
    hi = min(1.0 / (lam * mu), 1.0)
    return lo, hi


def apply_draw_inflation(P: np.ndarray, theta: float) -> np.ndarray:
    """平局膨胀：把比例 θ 的概率质量按原对角线形状挪到平局格（θ<0 表示平局收缩）。

    P'(i,j) = (1-θ) P(i,j) + θ · 1[i=j] · P(i,i) / ΣP(k,k)
    """
    if theta == 0.0:
        return P
    d = np.diag(P).copy()
    pd = float(d.sum())
    lo = -pd / (1.0 - pd) + 1e-9
    theta = float(np.clip(theta, lo, 0.5))
    Q = (1.0 - theta) * P
    Q[np.diag_indices_from(Q)] += theta * d / pd
    return Q


def score_matrix(
    lam: float,
    mu: float,
    rho: float = 0.0,
    draw_inflation: float = 0.0,
    max_goals: int | None = None,
) -> np.ndarray:
    """独立泊松 + Dixon-Coles 修正 + 可选平局膨胀，返回 (n+1)x(n+1) 的比分概率矩阵。"""
    if lam <= 0 or mu <= 0:
        raise ValueError("进球率必须为正数")
    n = default_max_goals(lam, mu) if max_goals is None else int(max_goals)
    k = np.arange(n + 1)
    P = np.outer(poisson.pmf(k, lam), poisson.pmf(k, mu))
    if rho != 0.0:
        lo, hi = rho_bounds(lam, mu)
        rho = float(np.clip(rho, lo + 1e-9, hi - 1e-9))
        P = P * dc_tau(lam, mu, rho, n)
    P = np.clip(P, 0.0, None)
    P /= P.sum()  # 只修正截断误差，τ 本身不改变总概率
    if draw_inflation:
        P = apply_draw_inflation(P, draw_inflation)
    return P


# ----------------------------------------------------------------------------
# 红牌混合
# ----------------------------------------------------------------------------
# 红牌发生在比赛进度 s ∈ [0,1] 处后，受罚方剩余时间的进球率乘 m_own，对手乘 m_opp。
# 泊松可加：全场进球 ~ Poisson(λ·[s + (1-s)·m])。对 s 按密度 f(s)=0.5+s（下半场更常见）积分。
# m_own、m_opp 的默认值只是起点，必须用意甲/意乙带红牌时间的历史数据重新估计。

DEFAULT_M_OWN = 0.75
DEFAULT_M_OPP = 1.25


def _red_nodes(k: int = 8) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(k)
    s = 0.5 * (x + 1.0)
    w = 0.5 * w * (0.5 + s)  # ∫_0^1 (0.5 + s) ds = 1
    return s, w


def red_card_goal_multiplier(
    p_red_self: float,
    p_red_opp: float,
    m_own: float = DEFAULT_M_OWN,
    m_opp: float = DEFAULT_M_OPP,
    k: int = 8,
) -> float:
    """在给定双方红牌概率下，一支球队全场进球率的期望乘数。"""
    s, w = _red_nodes(k)
    e_own = float(np.sum(w * (s + (1.0 - s) * m_own)))
    e_opp = float(np.sum(w * (s + (1.0 - s) * m_opp)))
    p_self = p_red_self * (1.0 - p_red_opp)
    p_opp = p_red_opp * (1.0 - p_red_self)
    p_rest = 1.0 - p_self - p_opp  # 无红牌 + 双方都有红牌（近似抵消）
    return p_rest + p_self * e_own + p_opp * e_opp


def deaverage_rates(
    lam: float,
    mu: float,
    league_p_red: float,
    m_own: float = DEFAULT_M_OWN,
    m_opp: float = DEFAULT_M_OPP,
) -> tuple[float, float]:
    """历史拟合出的进球率已包含“联赛平均红牌”的影响；先除掉它，得到 11 打 11 的进球率。"""
    g = red_card_goal_multiplier(league_p_red, league_p_red, m_own, m_opp)
    return lam / g, mu / g


def red_card_mixture_matrix(
    lam11: float,
    mu11: float,
    p_red_home: float,
    p_red_away: float,
    m_own: float = DEFAULT_M_OWN,
    m_opp: float = DEFAULT_M_OPP,
    rho: float = 0.0,
    draw_inflation: float = 0.0,
    max_goals: int | None = None,
    k: int = 8,
) -> np.ndarray:
    """按本场双方红牌概率混合出的比分矩阵。lam11/mu11 应是 deaverage_rates 之后的进球率。"""
    n = default_max_goals(lam11 * m_opp, mu11 * m_opp) if max_goals is None else int(max_goals)
    base = score_matrix(lam11, mu11, rho, draw_inflation, n)
    s, w = _red_nodes(k)
    home_red = np.zeros_like(base)
    away_red = np.zeros_like(base)
    for si, wi in zip(s, w):
        g_own = si + (1.0 - si) * m_own
        g_opp = si + (1.0 - si) * m_opp
        home_red += wi * score_matrix(lam11 * g_own, mu11 * g_opp, rho, draw_inflation, n)
        away_red += wi * score_matrix(lam11 * g_opp, mu11 * g_own, rho, draw_inflation, n)
    p_h = p_red_home * (1.0 - p_red_away)
    p_a = p_red_away * (1.0 - p_red_home)
    p_0 = 1.0 - p_h - p_a
    P = p_0 * base + p_h * home_red + p_a * away_red
    return P / P.sum()


# ---- 意大利联赛的比分形状修正 ----
# 2022-08 至 2026-12 样本外：意甲、意乙的 0-0 都比泊松 / Dixon-Coles 预测的少（意甲 9.2% → 7.1%），
# 2-1、1-2、2-2 更多，实力接近时平局更多、悬殊时更少。用对数线性修正：
#   P'(i,j) ∝ P(i,j) · exp(c00·[0-0] + cd·[其他平局] + cdc·[平局]·(接近程度 − 0.5) + c1·[一球差])
# 接近程度 = 1 − |P(主胜) − P(客胜)|。系数按联赛滚动估计（calibrate.wf_calibration）。
TILT_TERMS = ("c00", "cd", "cdc", "c1")


def tilt_features(P: np.ndarray) -> np.ndarray:
    """P：(n, N, N) 或 (N, N) → 逐比分的修正特征 (..., N, N, 4)。"""
    single = P.ndim == 2
    Q = P[None] if single else P
    n = Q.shape[-1]
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    ph, pa = (Q * (i > j)).sum((-2, -1)), (Q * (i < j)).sum((-2, -1))
    close = 1.0 - np.abs(ph - pa) - 0.5
    F = np.zeros(Q.shape + (4,))
    F[..., 0] = (i == 0) & (j == 0)
    F[..., 1] = (i == j) & (i > 0)
    F[..., 2] = (i == j)[None] * close[:, None, None]
    F[..., 3] = np.abs(i - j) == 1
    return F[0] if single else F


def apply_tilt(P: np.ndarray, coef: dict | None) -> np.ndarray:
    """按联赛的修正系数重排比分概率（总和仍为 1）。coef 为空或全 0 时原样返回。"""
    if not coef or not any(coef.get(k, 0.0) for k in TILT_TERMS):
        return P
    c = np.array([float(coef.get(k, 0.0)) for k in TILT_TERMS])
    W = P * np.exp(tilt_features(P) @ c)
    return W / W.sum(axis=(-2, -1), keepdims=True)
