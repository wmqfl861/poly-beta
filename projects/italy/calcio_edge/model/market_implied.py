"""博彩赔率去水，以及从市场价格反推隐含进球率 (λ, μ)。

用途：把流动性最好的主盘（1X2 + 大小 2.5）反推出一对 λ、μ，
再由比分矩阵给冷门的衍生盘（单队大小、双进、非主线让球）定价。
同样的函数也能反推 Polymarket 自身价格隐含的 λ、μ，用来发现盘口之间的不一致。
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, least_squares

from .markets import Market, asian_outcomes, fair_value
from .scoreline import score_matrix


def asian_over_equiv(P: np.ndarray, line: float) -> float:
    """大小球（含 2.25、2.75、3.0 这类亚洲盘）的“去掉走水后的等价概率”。

    两项盘去水后的概率，对应的是 (全赢 + ½赢半) / (全赢 + ½赢半 + 全输 + ½输半)；
    半球盘（如 2.5）没有走水，等价概率就是 P(大)。
    """
    o = asian_outcomes(P, line, kind="total", side="over")
    good = o["win"] + 0.5 * o["half_win"]
    bad = o["loss"] + 0.5 * o["half_loss"]
    return good / (good + bad) if good + bad > 0 else float("nan")


def _value(P: np.ndarray, target) -> float:
    return float(target(P)) if callable(target) else fair_value(P, target)


def devig_multiplicative(odds) -> np.ndarray:
    inv = 1.0 / np.asarray(odds, float)
    return inv / inv.sum()


def devig_power(odds) -> np.ndarray:
    """幂法：p_i = (1/o_i)^k，k 使 Σp=1。对冷门偏差的处理优于等比例法。"""
    inv = 1.0 / np.asarray(odds, float)
    k = brentq(lambda k: np.sum(inv**k) - 1.0, 0.2, 20.0)
    return inv**k


def devig_shin(odds) -> np.ndarray:
    """Shin 法：假设一部分资金来自内幕交易者，常用于 1X2。"""
    pi = 1.0 / np.asarray(odds, float)
    S = pi.sum()
    if S <= 1.0:
        return pi / S

    def probs(z: float) -> np.ndarray:
        return (np.sqrt(z**2 + 4.0 * (1.0 - z) * pi**2 / S) - z) / (2.0 * (1.0 - z))

    try:
        z = brentq(lambda z: probs(z).sum() - 1.0, 0.0, 0.49)
    except ValueError:
        return pi / S
    p = probs(z)
    return p / p.sum()


DEVIG = {"multiplicative": devig_multiplicative, "power": devig_power, "shin": devig_shin}


def fit_rates_to_targets(
    targets: list[tuple[Market, float]],
    rho: float = -0.05,
    free: str | None = None,
    weights: list[float] | None = None,
    x0: tuple[float, float] = (1.4, 1.1),
    max_goals: int = 12,
) -> dict:
    """最小二乘：找到 (λ, μ)（可选再加 ρ 或平局膨胀 θ）使模型价格贴合目标概率。

    targets：[(Market, 目标概率), ...]，目标通常是去水后的博彩概率或 Polymarket 中间价。
    free：None / "rho" / "draw_inflation"，约束数 ≥ 3 时才建议放开第三个参数。
    """
    wts = np.ones(len(targets)) if weights is None else np.asarray(weights, float)

    def unpack(theta):
        lam, mu = float(np.exp(theta[0])), float(np.exp(theta[1]))
        r, th = rho, 0.0
        if free == "rho":
            r = float(theta[2])
        elif free == "draw_inflation":
            th = float(theta[2])
        return lam, mu, r, th

    def resid(theta):
        lam, mu, r, th = unpack(theta)
        P = score_matrix(lam, mu, r, th, max_goals)
        return np.array([wt * (_value(P, m) - p) for (m, p), wt in zip(targets, wts)])

    start = [np.log(x0[0]), np.log(x0[1])]
    lo = [np.log(0.05), np.log(0.05)]
    hi = [np.log(6.0), np.log(6.0)]
    if free == "rho":
        start.append(rho)
        lo.append(-0.25)
        hi.append(0.15)
    elif free == "draw_inflation":
        start.append(0.0)
        lo.append(-0.08)
        hi.append(0.15)
    res = least_squares(resid, np.array(start), bounds=(np.array(lo), np.array(hi)))
    lam, mu, r, th = unpack(res.x)
    return {"lam": lam, "mu": mu, "rho": r, "draw_inflation": th, "max_abs_err": float(np.max(np.abs(res.fun)))}


def implied_rates_from_odds(
    odds_1x2: tuple[float, float, float],
    odds_over_under: tuple[float, float] | None = None,
    ou_line: float = 2.5,
    method: str = "shin",
    rho: float = -0.05,
    free: str | None = None,
) -> dict:
    """从博彩公司（建议用 Pinnacle）的 1X2 和大小球赔率反推 λ、μ。

    ou_line 可以是半球盘（2.5）也可以是亚洲盘（2.25、2.75、3.0 等），Pinnacle 的主盘常是后者。
    """
    ph, pdr, pa = DEVIG[method](odds_1x2)
    targets = [(Market("home_win"), ph), (Market("draw"), pdr), (Market("away_win"), pa)]
    names = ["home_win", "draw", "away_win"]
    if odds_over_under is not None:
        p_over, _ = devig_power(odds_over_under)
        targets.append((lambda P, ln=float(ou_line): asian_over_equiv(P, ln), p_over))
        names.append(f"over{ou_line:g}")
    out = fit_rates_to_targets(targets, rho=rho, free=free if len(targets) >= 4 else None)
    out["targets"] = {n: p for n, (_, p) in zip(names, targets)}
    return out
