"""赔率去水，以及把 1X2（+大小 2.5）反解为一组进球期望 λ。"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq, minimize

from .markets import prob_1x2, prob_total_over
from .score_matrix import score_matrix

# 反解赔率时用的 Dixon-Coles ρ（无平局膨胀）。用反解出的 λ 算其他盘口概率时必须用同一个 ρ，
# 否则算出来的胜平负就和赔率本身对不上。
IMPLIED_RHO = -0.05


def implied_matrix(lh: float, la: float, max_goals: int = 10, btts_tilt: float = 0.0) -> np.ndarray:
    """反解出的 (λ主, λ客) → 比分矩阵（与反解时同样的 ρ、无平局膨胀）。
    btts_tilt：和模型同一个“双方进球形状校正”（P3-6；只用于显示 Pinnacle 推算的双方进球 / 单队进球和标记，不影响任何决定）。"""
    return score_matrix(lh, la, IMPLIED_RHO, 0.0, max_goals, btts_tilt)


def devig(odds, method: str = "power") -> np.ndarray:
    """小数赔率 → 去水概率。method: 'power'（默认，对冷门偏差处理较好）或 'multiplicative'。"""
    o = np.asarray(odds, dtype=float)
    if np.any(~np.isfinite(o)) or np.any(o <= 1.0):
        raise ValueError(f"bad odds {odds}")
    imp = 1.0 / o
    if method == "multiplicative" or abs(imp.sum() - 1) < 1e-9:
        return imp / imp.sum()
    if method == "power":
        f = lambda k: (imp ** k).sum() - 1.0
        lo, hi = 0.2, 5.0
        if f(lo) * f(hi) > 0:
            return imp / imp.sum()
        k = brentq(f, lo, hi)
        p = imp ** k
        return p / p.sum()
    raise ValueError(method)


def implied_lambdas(p_home: float, p_draw: float, p_away: float, p_over25: float | None = None,
                    rho: float = IMPLIED_RHO, draw_infl: float = 0.0, max_goals: int = 10) -> tuple[float, float]:
    """找一组 (λ_H, λ_A) 使模型 1X2（和大 2.5）最接近给定概率。"""
    target = np.array([p_home, p_draw, p_away])

    def loss(z):
        lh, la = math.exp(z[0]), math.exp(z[1])
        M = score_matrix(lh, la, rho, draw_infl, max_goals)
        e = np.array(prob_1x2(M)) - target
        val = float((e ** 2).sum())
        if p_over25 is not None:
            val += float((prob_total_over(M, 2.5) - p_over25) ** 2)
        return val

    z0 = np.array([math.log(1.4), math.log(1.1)])
    res = minimize(loss, z0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-10, "maxiter": 800})
    return math.exp(res.x[0]), math.exp(res.x[1])


def blend_lambdas(model: tuple[float, float], market: tuple[float, float], w_model: float) -> tuple[float, float]:
    """对数空间加权：log λ = w·log λ_model + (1-w)·log λ_market。"""
    w = min(max(w_model, 0.0), 1.0)
    return tuple(math.exp(w * math.log(m) + (1 - w) * math.log(k)) for m, k in zip(model, market))
