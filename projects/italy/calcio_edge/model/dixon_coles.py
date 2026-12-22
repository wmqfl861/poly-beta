"""带时间衰减、先验收缩、可选 xG 混合目标的 Dixon-Coles 模型。

log λ_home = c_L + γ_L + a_home + d_away
log μ_away = c_L       + a_away + d_home

a = 进攻（越大越强），d = 防守漏洞（越大越弱），c_L / γ_L = 各联赛截距与主场优势。
加权似然的权重 w = 0.5 ** (距今天数 / 半衰期)；对 a、d 加以 prior_mean 为中心的 L2 先验
（等价于 MAP 估计），用于稳住赛季初和升班马。

目标可以是实际进球，也可以是“进球与 xG 的加权混合”（准泊松似然，对非整数目标同样适用）。
ρ（低比分修正）在主参数拟合后，用实际进球单独做一维极大似然。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from .scoreline import score_matrix

DEFAULT_LEAGUE = "L"


@dataclass
class DCModel:
    teams: list[str]
    attack: np.ndarray
    defence: np.ndarray
    leagues: list[str]
    intercept: np.ndarray
    home_adv: np.ndarray
    rho: dict[str, float]
    ref_date: pd.Timestamp | None = None
    unknown_rating: tuple[float, float] = (-0.15, 0.15)  # 未见过的球队（如升班马）默认偏弱
    info: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._idx = {t: k for k, t in enumerate(self.teams)}

    def rating(self, team: str) -> tuple[float, float]:
        k = self._idx.get(team)
        if k is None:
            return self.unknown_rating
        return float(self.attack[k]), float(self.defence[k])

    def _league_index(self, league: str | None) -> int:
        if league is not None and league in self.leagues:
            return self.leagues.index(league)
        return 0

    def rates(self, home: str, away: str, league: str | None = None) -> tuple[float, float]:
        li = self._league_index(league)
        ah, dh = self.rating(home)
        aa, da = self.rating(away)
        lam = float(np.exp(self.intercept[li] + self.home_adv[li] + ah + da))
        mu = float(np.exp(self.intercept[li] + aa + dh))
        return lam, mu

    def league_rho(self, league: str | None = None) -> float:
        lg = self.leagues[self._league_index(league)]
        return float(self.rho.get(lg, 0.0))

    def score_matrix(self, home: str, away: str, league: str | None = None, **kw) -> np.ndarray:
        lam, mu = self.rates(home, away, league)
        return score_matrix(lam, mu, rho=self.league_rho(league), **kw)

    def ratings_frame(self) -> pd.DataFrame:
        return (
            pd.DataFrame({"team": self.teams, "attack": self.attack, "defence": self.defence})
            .assign(net=lambda d: d.attack - d.defence)
            .sort_values("net", ascending=False)
            .reset_index(drop=True)
        )


def _time_weights(dates: pd.Series, ref_date: pd.Timestamp, half_life_days) -> np.ndarray:
    """half_life_days 可以是一个数，也可以是逐场的数组（按联赛取不同半衰期）。"""
    age = (ref_date - dates).dt.total_seconds().to_numpy() / 86400.0
    return np.power(0.5, np.clip(age, 0.0, None) / np.asarray(half_life_days, float))


def per_league(value, leagues, default=None) -> np.ndarray:
    """参数可以是一个数，也可以是 {联赛: 值}（缺的联赛用 '*' 或 default）。返回和 leagues 对齐的逐场数组。"""
    lg = pd.Series(leagues)
    if isinstance(value, dict):
        fb = value.get("*", default)
        return lg.map(lambda x: value.get(x, fb)).to_numpy(dtype=object)
    return np.full(len(lg), value, dtype=object)


def league_value(value, league, default=None):
    """单个联赛的参数值。"""
    if isinstance(value, dict):
        return value.get(league, value.get("*", default))
    return value


def _fit_rho(hg, ag, lam, mu, w) -> float:
    lo = max(-0.35, float(np.max(np.maximum(-1.0 / lam, -1.0 / mu))))
    hi = min(0.35, float(np.min(1.0 / (lam * mu))))
    m00 = (hg == 0) & (ag == 0)
    m01 = (hg == 0) & (ag == 1)
    m10 = (hg == 1) & (ag == 0)
    m11 = (hg == 1) & (ag == 1)

    def nll(r: float) -> float:
        t = np.ones_like(lam)
        t = np.where(m00, 1.0 - lam * mu * r, t)
        t = np.where(m01, 1.0 + lam * r, t)
        t = np.where(m10, 1.0 + mu * r, t)
        t = np.where(m11, 1.0 - r, t)
        return -float(np.sum(w * np.log(np.clip(t, 1e-12, None))))

    res = minimize_scalar(nll, bounds=(lo + 1e-6, hi - 1e-6), method="bounded")
    return float(res.x)


def fit_dixon_coles(
    df: pd.DataFrame,
    ref_date: str | pd.Timestamp | None = None,
    half_life_days: float | dict = 240.0,
    xg_weight: float | dict = 0.0,
    prior_mean: dict[str, tuple[float, float]] | None = None,
    prior_sd: float | dict = 0.30,
    fit_rho: bool = True,
    min_weight: float = 1e-3,
    unknown_rating: tuple[float, float] = (-0.15, 0.15),
    init: DCModel | None = None,
    level_half_life_days: float | dict | None = None,
    mkt_weight: float | dict = 0.0,
    level_from_goals: bool | dict = False,
) -> DCModel:
    """拟合模型。

    half_life_days、xg_weight、prior_sd、level_half_life_days、mkt_weight、level_from_goals 都可以是一个数，
    也可以是 {联赛: 值}：两个联赛一起拟合（升降级球队的评分能延续），但各自用自己的超参数。
    df 需要列：date, home, away, hg, ag；可选 league、hxg、axg。
    ref_date：只用此日期之前的比赛（回测时防止未来信息），也是时间衰减的基准日。
    xg_weight：目标 = (1-α)·进球 + α·xG；意甲可用 Understat xG，意乙可用射门代理 xG。
    prior_mean：{team: (attack, defence)} 先验中心，可来自上赛季、身价或 Elo；缺省为 0。
    init：上一次拟合的模型，用作优化起点（滚动回测时可显著提速，不改变结果）。
    """
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    if "league" not in d:
        d["league"] = DEFAULT_LEAGUE
    ref = pd.Timestamp(ref_date) if ref_date is not None else d["date"].max() + pd.Timedelta(days=1)
    d = d[d["date"] < ref].dropna(subset=["hg", "ag"])
    if d.empty:
        raise ValueError("ref_date 之前没有可用比赛")

    w = _time_weights(d["date"], ref, per_league(half_life_days, d["league"]).astype(float))
    keep = w >= min_weight
    d, w = d[keep], w[keep]

    hg = d["hg"].to_numpy(float)
    ag = d["ag"].to_numpy(float)
    yh, ya = hg.copy(), ag.copy()
    xw = per_league(xg_weight, d["league"], 0.0).astype(float)
    if np.any(xw > 0) and {"hxg", "axg"} <= set(d.columns):
        hx = d["hxg"].to_numpy(float)
        ax = d["axg"].to_numpy(float)
        ok = ~(np.isnan(hx) | np.isnan(ax))
        yh[ok] = (1 - xw[ok]) * hg[ok] + xw[ok] * hx[ok]
        ya[ok] = (1 - xw[ok]) * ag[ok] + xw[ok] * ax[ok]
    mw = per_league(mkt_weight, d["league"], 0.0).astype(float)
    if np.any(mw > 0) and {"hmk", "amk"} <= set(d.columns):
        # 市场评分：目标里混入收盘价反推的预期进球（只用已经结束的比赛）
        hm, am = d["hmk"].to_numpy(float), d["amk"].to_numpy(float)
        ok = ~(np.isnan(hm) | np.isnan(am))
        yh[ok] = (1 - mw[ok]) * yh[ok] + mw[ok] * hm[ok]
        ya[ok] = (1 - mw[ok]) * ya[ok] + mw[ok] * am[ok]

    teams = sorted(set(d["home"]) | set(d["away"]))
    tix = {t: k for k, t in enumerate(teams)}
    leagues = sorted(d["league"].unique())
    lix = {lg: k for k, lg in enumerate(leagues)}
    hi_ = d["home"].map(tix).to_numpy()
    ai_ = d["away"].map(tix).to_numpy()
    li_ = d["league"].map(lix).to_numpy()
    n, L = len(teams), len(leagues)

    a0 = np.zeros(n)
    d0 = np.zeros(n)
    if prior_mean:
        for t, (pa, pdf) in prior_mean.items():
            if t in tix:
                a0[tix[t]], d0[tix[t]] = pa, pdf
    if isinstance(prior_sd, dict):  # 每支球队按它最近一场比赛所在的联赛取先验标准差
        last = pd.concat([d[["date", "home", "league"]].rename(columns={"home": "team"}),
                          d[["date", "away", "league"]].rename(columns={"away": "team"})]).sort_values("date")
        team_lg = last.groupby("team")["league"].last()
        s2 = np.array([float(league_value(prior_sd, team_lg.get(t), 0.3)) ** 2 for t in teams])
    else:
        s2 = float(prior_sd) ** 2

    mean_goals = max(float(np.average((yh + ya) / 2.0, weights=w)), 0.2)
    theta0 = np.concatenate([a0, d0, np.full(L, np.log(mean_goals)), np.full(L, 0.2)])
    if init is not None:
        for t, k in tix.items():
            if t in init._idx:
                theta0[k], theta0[n + k] = init.attack[init._idx[t]], init.defence[init._idx[t]]
        for lg, k in lix.items():
            if lg in init.leagues:
                j = init.leagues.index(lg)
                theta0[2 * n + k], theta0[2 * n + L + k] = init.intercept[j], init.home_adv[j]

    def obj(theta: np.ndarray):
        a = theta[:n]
        dd = theta[n : 2 * n]
        c = theta[2 * n : 2 * n + L]
        g = theta[2 * n + L :]
        ll = c[li_] + g[li_] + a[hi_] + dd[ai_]
        lm = c[li_] + a[ai_] + dd[hi_]
        lam = np.exp(ll)
        mu = np.exp(lm)
        nll = -np.sum(w * (yh * ll - lam + ya * lm - mu))
        pen = 0.5 * (np.sum((a - a0) ** 2 / s2) + np.sum((dd - d0) ** 2 / s2))  # s2 可以是逐队的数组
        rh = w * (yh - lam)
        ra = w * (ya - mu)
        ga = np.bincount(hi_, weights=rh, minlength=n) + np.bincount(ai_, weights=ra, minlength=n)
        gd = np.bincount(ai_, weights=rh, minlength=n) + np.bincount(hi_, weights=ra, minlength=n)
        gc = np.bincount(li_, weights=rh + ra, minlength=L)
        gg = np.bincount(li_, weights=rh, minlength=L)
        grad = -np.concatenate([ga, gd, gc, gg])
        grad[:n] += (a - a0) / s2
        grad[n : 2 * n] += (dd - d0) / s2
        return nll + pen, grad

    res = minimize(obj, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    th = res.x
    a, dd = th[:n], th[n : 2 * n]
    c, g = th[2 * n : 2 * n + L], th[2 * n + L :]

    # 联赛进球水平单独用更短的半衰期重估（闭式解）：赛季之间进球水平可能突变（如 2026/27 意甲场均 +0.6 球），
    # 球队评分需要长窗口才稳，联赛水平却应该跟得快。按联赛各自的设定；没设的联赛保留优化器给的截距
    bh, ba = np.exp(g[li_] + a[hi_] + dd[ai_]), np.exp(a[ai_] + dd[hi_])
    mean_total = {}
    for lg, k in lix.items():
        m = li_ == k
        lh = league_value(level_half_life_days, lg)
        from_goals = bool(league_value(level_from_goals, lg, False))
        lv = (hg[m] + ag[m]) if from_goals else (yh[m] + ya[m])
        if lh:
            ws = _time_weights(d["date"][m], ref, float(lh))
            num, den = float(np.sum(ws * lv)), float(np.sum(ws * (bh[m] + ba[m])))
            if num > 0 and den > 0:
                c[k] = np.log(num / den)
        else:
            ws = w[m]
        if ws.sum() > 0:
            mean_total[lg] = float(np.sum(ws * lv) / ws.sum())  # 联赛场均总进球（加权）

    rho: dict[str, float] = {}
    lam_all = np.exp(c[li_] + g[li_] + a[hi_] + dd[ai_])
    mu_all = np.exp(c[li_] + a[ai_] + dd[hi_])
    for lg, k in lix.items():
        m = li_ == k
        rho[lg] = _fit_rho(hg[m], ag[m], lam_all[m], mu_all[m], w[m]) if fit_rho else 0.0

    return DCModel(
        teams=teams,
        attack=a,
        defence=dd,
        leagues=leagues,
        intercept=c,
        home_adv=g,
        rho=rho,
        ref_date=ref,
        unknown_rating=unknown_rating,
        info={"converged": bool(res.success), "n_matches": int(len(d)), "nll": float(res.fun),
              "mean_total": mean_total},
    )
