"""去水、由赔率反推 λ、模型与市场在 log λ 上加权融合。"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, least_squares

from .markets import MarketPricer, score_matrix


def _implied(odds) -> np.ndarray:
    o = np.asarray(odds, dtype=float)
    if np.any(~np.isfinite(o)) or np.any(o <= 1.0):
        raise ValueError(f"invalid odds {odds}")
    return 1.0 / o


def devig_multiplicative(odds) -> np.ndarray:
    q = _implied(odds)
    return q / q.sum()


def devig_power(odds) -> np.ndarray:
    """求 k 使 Σ q_i^k = 1（对冷门水位更大的情况比按比例缩放更合理）。"""
    q = _implied(odds)
    s = q.sum()
    if abs(s - 1) < 1e-9:
        return q
    f = lambda k: (q**k).sum() - 1.0
    k = brentq(f, 0.05, 50.0)
    p = q**k
    return p / p.sum()


def devig_shin(odds) -> np.ndarray:
    """Shin (1993) 方法，适合胜平负三项。"""
    q = _implied(odds)
    s = q.sum()
    if s <= 1.0:
        return q / s

    def probs(z):
        return (np.sqrt(z**2 + 4 * (1 - z) * q**2 / s) - z) / (2 * (1 - z))

    z = brentq(lambda z: probs(z).sum() - 1.0, 0.0, 0.4)
    p = probs(z)
    return p / p.sum()


DEVIG = {"multiplicative": devig_multiplicative, "power": devig_power, "shin": devig_shin}


def implied_params(
    p_home: float,
    p_draw: float,
    p_away: float,
    rho: float = -0.06,
    max_goals: int = 10,
    total_line: float | None = None,
    p_over: float | None = None,
    total_prior: float | None = None,
    prior_weight: float = 0.5,
    fit_rho: bool = True,
    rho_bounds: tuple = (-0.3, 0.3),
    init=(1.4, 1.1),
) -> tuple[float, float, float]:
    """由市场价格反解比分矩阵参数 (λ, μ, ρ)。

    - 胜平负（主胜、客胜，平局随之确定）+ 大小球（任意盘口线，p_over 为去水后的"大"公平价）；
    - fit_rho=True 时 ρ 也一起解：两参数泊松在高进球比赛里给不出庄家的平局概率（2026-12 实测 3.0 球盘的法乙比赛
      平局差 3.6 个百分点），不解 ρ 会在平局、让球、双方进球上制造假"优势"；
    - 没有大小球时，只靠胜平负定不住总进球，用 total_prior（通常是模型 λ+μ）做软约束。
    """
    targets = [p_home, p_away]
    has_total = p_over is not None and total_line is not None
    if has_total:
        targets.append(p_over)
    targets = np.array(targets, dtype=float)
    use_prior = not has_total and total_prior is not None and total_prior > 0

    def unpack(x):
        lam, mu = np.exp(x[:2])
        r = float(x[2]) if fit_rho else rho
        # Dixon-Coles τ 必须为正：ρ ≤ 1/(λμ)、ρ ≥ -1/max(λ, μ)
        r = min(r, 0.95 / (lam * mu)) if r > 0 else max(r, -0.95 / max(lam, mu))
        return lam, mu, r

    def resid(x):
        lam, mu, r = unpack(x)
        pr = MarketPricer(score_matrix(lam, mu, r, max_goals))
        out = [pr.home_win, pr.away_win]
        if has_total:
            out.append(pr.total_over_fair(total_line))
        res = np.array(out) - targets
        if use_prior:
            res = np.append(res, prior_weight * (np.log(lam + mu) - np.log(total_prior)))
        if fit_rho:  # 很弱地拉向模型的 ρ，避免无约束方向乱跑
            res = np.append(res, 0.02 * (r - rho))
        return res

    x0 = list(np.log(np.array(init, dtype=float)))
    lo, hi = [-3.0, -3.0], [2.0, 2.0]
    if fit_rho:
        x0.append(float(np.clip(rho, *rho_bounds)))
        lo.append(rho_bounds[0])
        hi.append(rho_bounds[1])
    res = least_squares(resid, np.array(x0), bounds=(lo, hi))
    lam, mu, r = unpack(res.x)
    return float(lam), float(mu), float(r)


def implied_lambdas(
    p_home: float,
    p_draw: float,
    p_away: float,
    p_over25: float | None = None,
    rho: float = -0.06,
    max_goals: int = 10,
    init=(1.4, 1.1),
    total_line: float | None = None,
    p_over: float | None = None,
    total_prior: float | None = None,
    prior_weight: float = 0.5,
) -> tuple[float, float]:
    """固定 ρ 时的 (λ, μ)（兼容旧接口；p_over25 等价于 total_line=2.5）。"""
    if p_over is None and p_over25 is not None:
        total_line, p_over = 2.5, p_over25
    lam, mu, _ = implied_params(p_home, p_draw, p_away, rho, max_goals, total_line, p_over, total_prior,
                                prior_weight, fit_rho=False, init=init)
    return lam, mu


def blend_lambdas(model: tuple[float, float], market: tuple[float, float] | None, w_model: float) -> tuple[float, float]:
    """ln λ_final = w ln λ_model + (1-w) ln λ_market。"""
    if market is None:
        return model
    w = float(np.clip(w_model, 0.0, 1.0))
    lam = np.exp(w * np.log(model[0]) + (1 - w) * np.log(market[0]))
    mu = np.exp(w * np.log(model[1]) + (1 - w) * np.log(market[1]))
    return float(lam), float(mu)


def market_probs_from_odds(odds_1x2, odds_ou25=None, method: str = "power") -> dict:
    """把一组赔率转成去水概率：{'home','draw','away','over25'}。"""
    p = DEVIG[method](odds_1x2)
    out = {"home": float(p[0]), "draw": float(p[1]), "away": float(p[2])}
    if odds_ou25 is not None:
        po = devig_power(odds_ou25)
        out["over25"] = float(po[0])
    return out
