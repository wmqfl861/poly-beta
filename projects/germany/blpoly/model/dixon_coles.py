"""时间衰减 Dixon-Coles 模型：带先验收缩（升降级球队）与 xG 混合。

拟合分两步：
1. 攻防强度：加权、带岭惩罚的泊松（准）回归，用牛顿法求解。拟合目标可以是
   进球，也可以是 κ·xG + (1-κ)·进球 的混合（非整数，按准泊松似然处理）。
2. ρ：固定 λ 后，在真实进球上最大化 Dixon-Coles τ 项的加权对数似然。

参数向量 β = [μ, 主场优势 h, 进攻 a_1..a_n, 防守 d_1..d_n]
    log λ_主 = μ + h + a_主 − d_客
    log λ_客 = μ     + a_客 − d_主
防守值越大表示防守越好。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from .score_matrix import DEFAULT_MAX_GOALS, dc_tau, score_matrix

REQUIRED_COLUMNS = ("date", "home", "away", "hg", "ag")


@dataclass
class DCModel:
    teams: list[str]
    mu: float
    home_adv: float
    attack: np.ndarray
    defence: np.ndarray
    rho: float
    cov: np.ndarray | None
    ref_date: pd.Timestamp
    half_life_days: float
    league: str = ""
    n_matches: int = 0
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._idx = {t: k for k, t in enumerate(self.teams)}

    # ---------- 基本查询 ----------
    def has_team(self, team: str) -> bool:
        return team in self._idx

    def beta(self) -> np.ndarray:
        return np.concatenate([[self.mu, self.home_adv], self.attack, self.defence])

    def _x(self, team_for: str, team_against: str, home: bool) -> np.ndarray:
        n = len(self.teams)
        x = np.zeros(2 + 2 * n)
        x[0] = 1.0
        x[1] = 1.0 if home else 0.0
        x[2 + self._idx[team_for]] = 1.0
        x[2 + n + self._idx[team_against]] = -1.0
        return x

    def log_lambdas(self, home: str, away: str, neutral: bool = False) -> tuple[float, float]:
        b = self.beta()
        return float(self._x(home, away, not neutral) @ b), float(self._x(away, home, False) @ b)

    def lambdas(self, home: str, away: str, neutral: bool = False) -> tuple[float, float]:
        lh, la = self.log_lambdas(home, away, neutral)
        return math.exp(lh), math.exp(la)

    def log_lambda_cov(self, home: str, away: str, neutral: bool = False) -> np.ndarray:
        """(log λ_主, log λ_客) 的 2×2 协方差，用于估计模型不确定性。"""
        if self.cov is None:
            return np.zeros((2, 2))
        x = np.vstack([self._x(home, away, not neutral), self._x(away, home, False)])
        return x @ self.cov @ x.T

    def matrix(self, home: str, away: str, max_goals: int = DEFAULT_MAX_GOALS, neutral: bool = False) -> np.ndarray:
        lh, la = self.lambdas(home, away, neutral)
        return score_matrix(lh, la, self.rho, max_goals)

    def ratings(self) -> pd.DataFrame:
        df = pd.DataFrame({"team": self.teams, "attack": self.attack, "defence": self.defence})
        df["overall"] = df["attack"] + df["defence"]
        return df.sort_values("overall", ascending=False).reset_index(drop=True)


# ---------- 工具函数 ----------
def time_weights(dates: pd.Series, ref_date: pd.Timestamp, half_life_days: float) -> np.ndarray:
    age_days = (pd.Timestamp(ref_date) - pd.to_datetime(dates)).dt.total_seconds().to_numpy() / 86400.0
    return np.power(0.5, np.clip(age_days, 0, None) / half_life_days)


def shots_xg_proxy(shots: pd.Series, shots_on_target: pd.Series, a: float = 0.25, b: float = 0.05) -> pd.Series:
    """没有 xG 时的射门代理：射正 × a + 未射正 × b。系数可在德甲上用 Understat xG 回归重估。"""
    return a * shots_on_target + b * (shots - shots_on_target)


def fit_shot_proxy_coefs(df: pd.DataFrame) -> tuple[float, float]:
    """用有 xG 的比赛回归射门代理系数（最小二乘、过原点）。需要列 hs/hst/hxg 与 as_/ast/axg。"""
    sot = np.concatenate([df["hst"], df["ast"]])
    off = np.concatenate([df["hs"] - df["hst"], df["as_"] - df["ast"]])
    xg = np.concatenate([df["hxg"], df["axg"]])
    a, b = np.linalg.lstsq(np.column_stack([sot, off]), xg, rcond=None)[0]
    return float(a), float(b)


def _prepare(matches: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_COLUMNS if c not in matches.columns]
    if missing:
        raise ValueError(f"缺少列: {missing}")
    df = matches.dropna(subset=list(REQUIRED_COLUMNS)).copy()
    df["date"] = pd.to_datetime(df["date"])
    df["hg"] = df["hg"].astype(int)
    df["ag"] = df["ag"].astype(int)
    return df.sort_values("date").reset_index(drop=True)


def fit_dixon_coles(
    matches: pd.DataFrame,
    ref_date=None,
    half_life_days: float = 180.0,
    kappa: float = 3.0,
    priors: dict[str, tuple[float, float]] | None = None,
    extra_teams: Iterable[str] = (),
    xg_weight: float = 0.0,
    fit_rho: bool = True,
    league: str = "",
    min_weight: float = 1e-3,
    max_iter: int = 100,
) -> DCModel:
    """拟合模型。

    matches: 至少含 date/home/away/hg/ag；可选 hxg/axg（xG，缺失时自动只用进球）。
    ref_date: 只使用该日期之前的比赛，权重按距该日期的天数衰减。
    priors:   {球队: (进攻先验, 防守先验)}，用于升降级球队；未给的球队先验为 0（联赛平均）。
    extra_teams: 即使窗口内没有比赛也要纳入的球队（新升级球队），其参数完全来自先验。
    """
    df = _prepare(matches)
    ref_date = pd.Timestamp(ref_date) if ref_date is not None else df["date"].max() + pd.Timedelta(days=1)
    df = df[df["date"] < ref_date]
    w = time_weights(df["date"], ref_date, half_life_days)
    keep = w >= min_weight
    df, w = df[keep].reset_index(drop=True), w[keep]
    if len(df) < 20:
        raise ValueError(f"可用比赛太少（{len(df)} 场），无法拟合")

    teams = sorted(set(df["home"]) | set(df["away"]) | set(extra_teams))
    idx = {t: k for k, t in enumerate(teams)}
    n, m = len(teams), len(df)
    p = 2 + 2 * n
    hi = df["home"].map(idx).to_numpy()
    ai = df["away"].map(idx).to_numpy()

    x = np.zeros((2 * m, p))
    r = np.arange(m)
    x[r, 0] = 1.0
    x[r, 1] = 1.0
    x[r, 2 + hi] = 1.0
    x[r, 2 + n + ai] = -1.0
    x[m + r, 0] = 1.0
    x[m + r, 2 + ai] = 1.0
    x[m + r, 2 + n + hi] = -1.0

    def target(goals: pd.Series, xg_col: str) -> np.ndarray:
        g = goals.to_numpy(dtype=float)
        if xg_weight > 0 and xg_col in df.columns:
            xg = df[xg_col].to_numpy(dtype=float)
            ok = np.isfinite(xg)
            g = np.where(ok, xg_weight * xg + (1 - xg_weight) * g, g)
        return g

    y = np.concatenate([target(df["hg"], "hxg"), target(df["ag"], "axg")])
    ww = np.concatenate([w, w])

    beta0 = np.zeros(p)
    beta0[0] = math.log(max(1e-6, float((ww * y).sum() / ww.sum())))
    for t, (a0, d0) in (priors or {}).items():
        if t in idx:
            beta0[2 + idx[t]] = a0
            beta0[2 + n + idx[t]] = d0
    pen = np.full(p, 2.0 * kappa)
    pen[:2] = 1e-6

    def objective(b: np.ndarray) -> float:
        eta = x @ b
        return float(ww @ (y * eta - np.exp(eta)) - 0.5 * (pen * (b - beta0) ** 2).sum())

    beta = beta0.copy()
    beta[1] = 0.2
    obj = objective(beta)
    for _ in range(max_iter):
        lam = np.exp(x @ beta)
        grad = x.T @ (ww * (y - lam)) - pen * (beta - beta0)
        hess = (x.T * (ww * lam)) @ x + np.diag(pen)
        step = np.linalg.solve(hess, grad)
        t = 1.0
        while True:
            cand = beta + t * step
            cand_obj = objective(cand)
            if cand_obj >= obj - 1e-12 or t < 1e-8:
                break
            t *= 0.5
        beta, obj = cand, cand_obj
        if np.max(np.abs(t * step)) < 1e-9:
            break

    lam = np.exp(x @ beta)
    hess = (x.T * (ww * lam)) @ x + np.diag(pen)
    cov = np.linalg.inv(hess)

    rho = 0.0
    if fit_rho:
        lam_h, lam_a = lam[:m], lam[m:]
        hg, ag = df["hg"].to_numpy(), df["ag"].to_numpy()
        lo, hi_b = -0.4, 0.4
        for mask, bound in (
            ((hg == 0) & (ag == 0), lambda: 1.0 / (lam_h * lam_a)),
            ((hg == 1) & (ag == 1), lambda: np.ones_like(lam_h)),
        ):
            if mask.any():
                hi_b = min(hi_b, float(bound()[mask].min()))
        for mask, lam_ref in (((hg == 0) & (ag == 1), lam_h), ((hg == 1) & (ag == 0), lam_a)):
            if mask.any():
                lo = max(lo, float((-1.0 / lam_ref[mask]).max()))

        def neg_ll(rh: float) -> float:
            tau = dc_tau(hg, ag, lam_h, lam_a, rh)
            if np.any(tau <= 0):
                return 1e12
            return -float((w * np.log(tau)).sum())

        res = minimize_scalar(neg_ll, bounds=(lo + 1e-6, hi_b - 1e-6), method="bounded")
        rho = float(res.x)

    return DCModel(
        teams=teams,
        mu=float(beta[0]),
        home_adv=float(beta[1]),
        attack=beta[2 : 2 + n].copy(),
        defence=beta[2 + n :].copy(),
        rho=rho,
        cov=cov,
        ref_date=ref_date,
        half_life_days=half_life_days,
        league=league,
        n_matches=m,
        meta={"kappa": kappa, "xg_weight": xg_weight, "effective_matches": float(w.sum())},
    )


def priors_for_new_teams(prev: DCModel | None, current_teams: Iterable[str], k: int = 3) -> dict[str, tuple[float, float]]:
    """升降级球队的先验：取它们「替换掉」的那几支球队的平均评分。

    新升入德甲的球队 ≈ 刚从德甲降级的球队；新降入德乙的球队 ≈ 刚从德乙升级的球队。
    prev 为同一联赛上赛季末的模型。离开联赛的球队不足时，退化为 prev 中评分最低/最高的 k 支。
    """
    current = list(current_teams)
    if prev is None:
        return {}
    new = [t for t in current if not prev.has_team(t)]
    if not new:
        return {}
    r = prev.ratings()
    left = r[~r["team"].isin(current)]
    if len(left) == 0:
        left = r.tail(k)
    a0, d0 = float(left["attack"].mean()), float(left["defence"].mean())
    return {t: (a0, d0) for t in new}
