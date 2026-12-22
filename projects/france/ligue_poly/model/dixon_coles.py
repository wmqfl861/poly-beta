"""带时间衰减与岭惩罚的 Dixon-Coles 模型（解析梯度，单次拟合约 0.1–1 秒）。

log λ = c + h + a[home] - d[away]
log μ = c + a[away] - d[home]
P(x, y) = τ_ρ(x, y; λ, μ) · Pois(x; λ) · Pois(y; μ)

泊松部分可使用"有效进球"（进球与 xG 的加权，见 effective_goals），τ 部分始终用真实进球。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize

RHO_BOUNDS = (-0.25, 0.15)


@dataclass
class DCParams:
    league: str
    teams: list[str]
    attack: np.ndarray
    defence: np.ndarray
    home_adv: float
    intercept: float
    rho: float
    ref_date: pd.Timestamp
    n_matches: int = 0
    prior_means: dict = field(default_factory=dict)
    converged: bool = True

    def __post_init__(self):
        self._idx = {t: k for k, t in enumerate(self.teams)}

    def has_team(self, team: str) -> bool:
        return team in self._idx

    def team_rating(self, team: str) -> tuple[float, float]:
        """返回 (进攻, 防守)。未知球队用先验均值（例如升班马先验），没有先验则为 0。"""
        k = self._idx.get(team)
        if k is not None:
            return float(self.attack[k]), float(self.defence[k])
        a0, d0 = self.prior_means.get(team, (0.0, 0.0))
        return float(a0), float(d0)

    def expected_goals(self, home: str, away: str, neutral: bool = False) -> tuple[float, float]:
        ah, dh = self.team_rating(home)
        aa, da = self.team_rating(away)
        h = 0.0 if neutral else self.home_adv
        lam = float(np.exp(self.intercept + h + ah - da))
        mu = float(np.exp(self.intercept + aa - dh))
        return lam, mu

    def ratings_table(self) -> pd.DataFrame:
        df = pd.DataFrame({"team": self.teams, "attack": self.attack, "defence": self.defence})
        df["overall"] = df["attack"] + df["defence"]
        return df.sort_values("overall", ascending=False).reset_index(drop=True)


def effective_goals(
    goals: np.ndarray,
    xg: np.ndarray | None = None,
    sot: np.ndarray | None = None,
    omega: float = 0.5,
    sot_weight: float = 0.3,
    goals_per_sot: float | None = None,
) -> np.ndarray:
    """有效进球 = (1-ω)·进球 + ω·xG；缺 xG 时用射正代理 xG（goals_per_sot × 射正）。"""
    goals = np.asarray(goals, dtype=float)
    out = goals.copy()
    if xg is not None:
        xg = np.asarray(xg, dtype=float)
        has = np.isfinite(xg)
        out[has] = (1 - omega) * goals[has] + omega * xg[has]
    else:
        has = np.zeros_like(goals, dtype=bool)
    if sot is not None and sot_weight > 0:
        sot = np.asarray(sot, dtype=float)
        use = (~has) & np.isfinite(sot)
        if use.any():
            gps = goals_per_sot
            if gps is None:
                ok = np.isfinite(sot) & (sot > 0)
                gps = goals[ok].sum() / max(sot[ok].sum(), 1.0) if ok.any() else 0.3
            out[use] = (1 - sot_weight) * goals[use] + sot_weight * gps * sot[use]
    return out


def _unpack(theta: np.ndarray, n: int):
    c, h, rho = theta[0], theta[1], theta[2]
    a = theta[3 : 3 + n]
    d = theta[3 + n : 3 + 2 * n]
    return c, h, rho, a, d


def _objective(theta, hi, ai, x, y, xe, ye, w, ridge, a0, d0, n):
    """负的加权对数似然 + 岭惩罚，以及解析梯度。"""
    c, h, rho, a, d = _unpack(theta, n)
    eta_h = c + h + a[hi] - d[ai]
    eta_a = c + a[ai] - d[hi]
    lam = np.exp(eta_h)
    mu = np.exp(eta_a)

    m00 = (x == 0) & (y == 0)
    m01 = (x == 0) & (y == 1)
    m10 = (x == 1) & (y == 0)
    m11 = (x == 1) & (y == 1)

    tau = np.ones_like(lam)
    dtau_h = np.zeros_like(lam)
    dtau_a = np.zeros_like(lam)
    dtau_r = np.zeros_like(lam)

    lm = lam * mu
    tau[m00] = 1 - lm[m00] * rho
    dtau_h[m00] = -lm[m00] * rho
    dtau_a[m00] = -lm[m00] * rho
    dtau_r[m00] = -lm[m00]

    tau[m01] = 1 + lam[m01] * rho
    dtau_h[m01] = lam[m01] * rho
    dtau_r[m01] = lam[m01]

    tau[m10] = 1 + mu[m10] * rho
    dtau_a[m10] = mu[m10] * rho
    dtau_r[m10] = mu[m10]

    tau[m11] = 1 - rho
    dtau_r[m11] = -1.0

    tau = np.maximum(tau, 1e-10)
    ll = xe * eta_h - lam + ye * eta_a - mu + np.log(tau)
    if np.ndim(ridge) == 0:
        f = -(w * ll).sum() + ridge * (((a - a0) ** 2).sum() + ((d - d0) ** 2).sum())
    else:  # 每队各自的岭惩罚（审计 E8：没有身价先验的升班马可以用较小的惩罚）
        f = -(w * ll).sum() + (ridge * (a - a0) ** 2).sum() + (ridge * (d - d0) ** 2).sum()

    g_h = xe - lam + dtau_h / tau
    g_a = ye - mu + dtau_a / tau
    g_r = dtau_r / tau
    wg_h = w * g_h
    wg_a = w * g_a

    grad = np.zeros_like(theta)
    grad[0] = -(wg_h.sum() + wg_a.sum())
    grad[1] = -wg_h.sum()
    grad[2] = -(w * g_r).sum()
    ga = np.bincount(hi, weights=wg_h, minlength=n) + np.bincount(ai, weights=wg_a, minlength=n)
    gd = -np.bincount(ai, weights=wg_h, minlength=n) - np.bincount(hi, weights=wg_a, minlength=n)
    grad[3 : 3 + n] = -ga + 2 * ridge * (a - a0)
    grad[3 + n :] = -gd + 2 * ridge * (d - d0)
    return f, grad


def fit_dixon_coles(
    matches: pd.DataFrame,
    ref_date,
    league: str = "",
    xi: float = 0.0019,
    ridge: float = 3.0,
    window_days: int = 1100,
    prior_means: dict | None = None,
    init: DCParams | None = None,
    ridge_by_team: dict | None = None,
    home_col: str = "home",
    away_col: str = "away",
    hg_col: str = "hg",
    ag_col: str = "ag",
    heff_col: str | None = None,
    aeff_col: str | None = None,
) -> DCParams:
    """拟合一个联赛。只使用 ref_date 之前（不含当天）且在窗口内的比赛。

    matches 需要列：date, home, away, hg, ag；可选有效进球列 heff_col/aeff_col。
    prior_means：{球队: (a0, d0)}，岭惩罚把参数拉向这些值（升班马先验）。
    ridge_by_team：{球队: 岭惩罚}，覆盖这些球队的 ridge（其余球队仍用 ridge）；None = 全部用 ridge（原行为，逐位不变）。
    """
    ref_date = pd.Timestamp(ref_date)
    df = matches[(matches["date"] < ref_date) & (matches["date"] >= ref_date - pd.Timedelta(days=window_days))]
    df = df.dropna(subset=[hg_col, ag_col])
    if len(df) < 30:
        raise ValueError(f"{league}: only {len(df)} matches before {ref_date.date()} — not enough to fit")

    teams = sorted(set(df[home_col]) | set(df[away_col]))
    idx = {t: k for k, t in enumerate(teams)}
    n = len(teams)
    hi = df[home_col].map(idx).to_numpy()
    ai = df[away_col].map(idx).to_numpy()
    x = df[hg_col].to_numpy(dtype=float)
    y = df[ag_col].to_numpy(dtype=float)
    xe = df[heff_col].to_numpy(dtype=float) if heff_col and heff_col in df else x
    ye = df[aeff_col].to_numpy(dtype=float) if aeff_col and aeff_col in df else y
    xe = np.where(np.isfinite(xe), xe, x)
    ye = np.where(np.isfinite(ye), ye, y)
    days = (ref_date - df["date"]).dt.days.to_numpy(dtype=float)
    w = np.exp(-xi * days)

    prior_means = prior_means or {}
    a0 = np.array([prior_means.get(t, (0.0, 0.0))[0] for t in teams])
    d0 = np.array([prior_means.get(t, (0.0, 0.0))[1] for t in teams])

    mean_goals = max((x.mean() + y.mean()) / 2, 0.3)
    theta0 = np.concatenate([[np.log(mean_goals), 0.2, -0.05], a0, d0])
    if init is not None:
        theta0[0], theta0[1], theta0[2] = init.intercept, init.home_adv, init.rho
        for t, k in idx.items():
            if init.has_team(t):
                at, dt = init.team_rating(t)
                theta0[3 + k] = at
                theta0[3 + n + k] = dt

    ridge_arg = ridge
    if ridge_by_team:
        rv = np.full(n, float(ridge))
        for t, r in ridge_by_team.items():
            if t in idx:
                rv[idx[t]] = float(r)
        ridge_arg = rv
    bounds = [(None, None), (-1.0, 1.0), RHO_BOUNDS] + [(-3.0, 3.0)] * (2 * n)
    res = minimize(
        _objective,
        theta0,
        args=(hi, ai, x.astype(int), y.astype(int), xe, ye, w, ridge_arg, a0, d0, n),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 2000},
    )
    c, h, rho, a, d = _unpack(res.x, n)
    return DCParams(
        league=league,
        teams=teams,
        attack=np.array(a),
        defence=np.array(d),
        home_adv=float(h),
        intercept=float(c),
        rho=float(rho),
        ref_date=ref_date,
        n_matches=len(df),
        prior_means=dict(prior_means),
        converged=bool(res.success),
    )


def newcomer_priors(all_matches: pd.DataFrame, min_cases: int = 6, shrink: float = 0.7) -> dict:
    """从历史数据估计"新进入某联赛的球队"第一季的平均攻防水平，作为先验均值。

    返回 {(league, origin): (a0, d0)}，origin ∈ {'from_above', 'from_below'}。
    法甲新面孔都来自下级（from_below）；法乙新面孔可能是法甲降级（from_above）或 National 升级（from_below）。
    all_matches 需要列：league, season, home, away, hg, ag。
    """
    defaults = {
        ("F1", "from_below"): (-0.20, -0.15),
        ("F2", "from_above"): (0.12, 0.08),
        ("F2", "from_below"): (-0.08, -0.08),
    }
    rank = {"F1": 1, "F2": 2}
    teams_by = {}
    for (lg, ss), g in all_matches.groupby(["league", "season"]):
        teams_by[(lg, ss)] = set(g["home"]) | set(g["away"])
    cases: dict = {}
    for (lg, ss), g in all_matches.groupby(["league", "season"]):
        prev = teams_by.get((lg, ss - 1))
        if not prev:
            continue
        avg = (g["hg"].sum() + g["ag"].sum()) / (2 * len(g))
        if avg <= 0:
            continue
        # 按队名排序：集合的遍历顺序随进程的字符串哈希种子变化，求均值的加法顺序会跟着变（以前法乙的逐周前推因此
        # 每次运行差 1e-12 级，第 4 批改为确定性）
        for team in sorted(teams_by[(lg, ss)] - prev):
            origin = "from_below"
            for other, r in rank.items():
                if other != lg and team in teams_by.get((other, ss - 1), set()) and r < rank.get(lg, 99):
                    origin = "from_above"
            home = g[g["home"] == team]
            away = g[g["away"] == team]
            n = len(home) + len(away)
            if n < 10:
                continue
            gf = (home["hg"].sum() + away["ag"].sum()) / n
            ga = (home["ag"].sum() + away["hg"].sum()) / n
            a_obs = np.log(max(gf, 0.05) / avg)
            d_obs = -np.log(max(ga, 0.05) / avg)
            cases.setdefault((lg, origin), []).append((a_obs, d_obs))
    out = dict(defaults)
    for key, vals in cases.items():
        if len(vals) >= min_cases:
            arr = np.array(vals)
            out[key] = (float(arr[:, 0].mean() * shrink), float(arr[:, 1].mean() * shrink))
    return out


def team_origins(all_matches: pd.DataFrame, league: str, season: int) -> dict:
    """返回本赛季 league 中"新面孔"球队及其来源：{team: 'from_above' | 'from_below'}。"""
    cur = all_matches[(all_matches["league"] == league) & (all_matches["season"] == season)]
    prev = all_matches[(all_matches["league"] == league) & (all_matches["season"] == season - 1)]
    if prev.empty:
        return {}
    cur_teams = set(cur["home"]) | set(cur["away"])
    prev_teams = set(prev["home"]) | set(prev["away"])
    other = "F2" if league == "F1" else "F1"
    other_prev = all_matches[(all_matches["league"] == other) & (all_matches["season"] == season - 1)]
    other_prev_teams = set(other_prev["home"]) | set(other_prev["away"])
    out = {}
    for t in cur_teams - prev_teams:
        if league == "F2" and t in other_prev_teams:
            out[t] = "from_above"
        else:
            out[t] = "from_below"
    return out
