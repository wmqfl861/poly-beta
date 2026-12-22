"""带时间衰减、先验收缩、xG 混合的 Dixon-Coles 比分模型。

    log λ_H = μ + h + a_H − d_A,   log λ_A = μ + a_A − d_H

第 1 步：用 Poisson 准似然拟合 μ、h、a、d（目标可混入 xG，非整数也可以），
        每场比赛按 0.5^(天数/半衰期) 加权，攻防向先验做 L2 收缩。
第 2 步：固定 λ，用真实比分拟合 Dixon-Coles 的 ρ 和平局膨胀 δ。
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from .score_matrix import score_matrix


@dataclass
class DCModel:
    division: str
    attack: dict[str, float]
    defence: dict[str, float]
    mu: float
    home_adv: float
    rho: float = 0.0
    draw_infl: float = 0.0
    fit_date: str | None = None
    eff_matches: dict[str, float] = field(default_factory=dict)
    priors: dict[str, list[float]] = field(default_factory=dict)
    default_prior: list[float] = field(default_factory=lambda: [-0.10, -0.08])
    meta: dict = field(default_factory=dict)
    # 强弱差距放大系数：每场保持 log λ主、log λ客 的平均不变，把两者之差（含主场优势）乘以 stretch
    stretch: float = 1.0
    # 各队自己的主场优势偏差 ψ（log 尺度，主队进球 +ψ/2、客队进球 −ψ/2）；空 = 不用
    team_home: dict[str, float] = field(default_factory=dict)
    # 西班牙比分形状校正 θ（见 score_matrix.btts_shape）；0 = 不校正
    btts_tilt: float = 0.0

    @property
    def teams(self) -> list[str]:
        return sorted(self.attack)

    def rating(self, team: str) -> tuple[float, float]:
        if team in self.attack:
            return self.attack[team], self.defence[team]
        p = self.priors.get(team, self.default_prior)
        return float(p[0]), float(p[1])

    def lambdas(self, home: str, away: str) -> tuple[float, float]:
        ah, dh = self.rating(home)
        aa, da = self.rating(away)
        eh, ea = self.mu + self.home_adv + ah - da, self.mu + aa - dh
        psi = self.team_home.get(home, 0.0) if self.team_home else 0.0
        eh, ea = eh + 0.5 * psi, ea - 0.5 * psi
        if self.stretch != 1.0:
            c, sup = (eh + ea) / 2, (eh - ea) * self.stretch
            eh, ea = c + sup / 2, c - sup / 2
        return (math.exp(eh), math.exp(ea))

    def matrix(self, home: str, away: str, max_goals: int = 10,
               lh: float | None = None, la: float | None = None) -> np.ndarray:
        if lh is None or la is None:
            lh, la = self.lambdas(home, away)
        return score_matrix(lh, la, self.rho, self.draw_infl, max_goals, self.btts_tilt)

    # ---------- 持久化 ----------
    def save(self, path: str | Path) -> None:
        from ..util.io import atomic_write_text
        atomic_write_text(path, json.dumps(asdict(self), ensure_ascii=False, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "DCModel":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def _blend_target(goals: np.ndarray, xg: np.ndarray | None, b: float) -> np.ndarray:
    if xg is None or b <= 0:
        return goals
    ok = ~np.isnan(xg)
    out = goals.astype(float).copy()
    out[ok] = (1 - b) * goals[ok] + b * xg[ok]
    return out


def fit_dc(matches: pd.DataFrame, ref_date, division: str = "", half_life_days: float = 150,
           ridge: float = 1.0, xg_blend: float = 0.0, priors: dict[str, tuple[float, float]] | None = None,
           default_prior: tuple[float, float] = (-0.10, -0.08), fit_rho: bool = True,
           fit_draw: bool = False, window_days: float = 1100, min_matches: int = 30,
           team_ha_ridge: float | None = None) -> DCModel:
    """matches 需要列：date, home, away, hg, ag；可选 hxg, axg。只用 ref_date 之前的比赛。"""
    ref = pd.Timestamp(ref_date)
    d = matches[(matches["date"] < ref) & (matches["date"] >= ref - pd.Timedelta(days=window_days))]
    d = d.dropna(subset=["hg", "ag"])
    if len(d) < min_matches:
        raise ValueError(f"{division}: 训练数据只有 {len(d)} 场，不足以拟合")
    age = (ref - d["date"]).dt.total_seconds().to_numpy() / 86400.0
    w = np.power(0.5, age / half_life_days)
    if "w_mult" in d:       # 额外的逐场权重（例如往季比赛打折）
        w = w * np.nan_to_num(d["w_mult"].to_numpy(dtype=float), nan=1.0)

    teams = sorted(set(d["home"]) | set(d["away"]))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    hi = d["home"].map(idx).to_numpy()
    ai = d["away"].map(idx).to_numpy()
    hg = d["hg"].to_numpy(dtype=float)
    ag = d["ag"].to_numpy(dtype=float)
    hx = d["hxg"].to_numpy(dtype=float) if "hxg" in d else None
    ax = d["axg"].to_numpy(dtype=float) if "axg" in d else None
    yh = _blend_target(hg, hx, xg_blend)
    ya = _blend_target(ag, ax, xg_blend)
    # 已知的单场修正（例如当场缺阵）：拟合时作为固定偏移，评分就代表“满员”时的水平
    oh = np.nan_to_num(d["h_off"].to_numpy(dtype=float)) if "h_off" in d else np.zeros(len(d))
    oa = np.nan_to_num(d["a_off"].to_numpy(dtype=float)) if "a_off" in d else np.zeros(len(d))

    priors = priors or {}
    pa = np.array([priors.get(t, (0.0, 0.0))[0] for t in teams], dtype=float)
    pdf = np.array([priors.get(t, (0.0, 0.0))[1] for t in teams], dtype=float)

    use_psi = team_ha_ridge is not None and team_ha_ridge > 0

    def nll(theta: np.ndarray):
        mu, h = theta[0], theta[1]
        a = theta[2:2 + n]
        de = theta[2 + n:2 + 2 * n]
        psi = theta[2 + 2 * n:] if use_psi else np.zeros(n)
        eh = mu + h + a[hi] - de[ai] + oh + 0.5 * psi[hi]
        ea = mu + a[ai] - de[hi] + oa - 0.5 * psi[hi]
        lh = np.exp(eh)
        la = np.exp(ea)
        ll = w * (yh * eh - lh + ya * ea - la)
        f = -ll.sum() + ridge * (((a - pa) ** 2).sum() + ((de - pdf) ** 2).sum())
        gh = w * (yh - lh)
        ga = w * (ya - la)
        g = np.empty_like(theta)
        g[0] = -(gh.sum() + ga.sum())
        g[1] = -gh.sum()
        g[2:2 + n] = -(np.bincount(hi, gh, n) + np.bincount(ai, ga, n)) + 2 * ridge * (a - pa)
        g[2 + n:2 + 2 * n] = (np.bincount(ai, gh, n) + np.bincount(hi, ga, n)) + 2 * ridge * (de - pdf)
        if use_psi:
            f += team_ha_ridge * (psi ** 2).sum()
            g[2 + 2 * n:] = -0.5 * (np.bincount(hi, gh, n) - np.bincount(hi, ga, n)) + 2 * team_ha_ridge * psi
        return f, g

    mean_h = max(np.average(yh, weights=w), 0.1)
    mean_a = max(np.average(ya, weights=w), 0.1)
    x0 = np.concatenate([[math.log(mean_a), math.log(mean_h / mean_a)], pa, pdf] + ([np.zeros(n)] if use_psi else []))
    res = minimize(nll, x0, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    theta = res.x
    mu, h = float(theta[0]), float(theta[1])
    a = theta[2:2 + n]
    de = theta[2 + n:2 + 2 * n]
    psi = theta[2 + 2 * n:] if use_psi else np.zeros(n)

    lh = np.exp(mu + h + a[hi] - de[ai] + oh + 0.5 * psi[hi])
    la = np.exp(mu + a[ai] - de[hi] + oa - 0.5 * psi[hi])
    rho, delta = _fit_rho_draw(hg, ag, lh, la, w, fit_rho, fit_draw)

    eff = np.bincount(hi, w, n) + np.bincount(ai, w, n)
    return DCModel(
        division=division,
        attack={t: float(a[i]) for t, i in idx.items()},
        defence={t: float(de[i]) for t, i in idx.items()},
        mu=mu, home_adv=h, rho=rho, draw_infl=delta,
        fit_date=str(ref.date()),
        eff_matches={t: float(eff[i]) for t, i in idx.items()},
        priors={t: [float(v[0]), float(v[1])] for t, v in priors.items()},
        default_prior=[float(default_prior[0]), float(default_prior[1])],
        meta={"n_matches": int(len(d)), "converged": bool(res.success),
              "half_life_days": half_life_days, "ridge": ridge, "xg_blend": xg_blend},
        team_home={t: float(psi[i]) for t, i in idx.items()} if use_psi else {},
    )


def _fit_rho_draw(hg, ag, lh, la, w, fit_rho: bool, fit_draw: bool) -> tuple[float, float]:
    if not fit_rho and not fit_draw:
        return 0.0, 0.0
    hgi = hg.astype(int)
    agi = ag.astype(int)
    base = poisson.logpmf(hgi, lh) + poisson.logpmf(agi, la)
    m00 = (hgi == 0) & (agi == 0)
    m01 = (hgi == 0) & (agi == 1)
    m10 = (hgi == 1) & (agi == 0)
    m11 = (hgi == 1) & (agi == 1)
    isdraw = hgi == agi
    K = np.arange(11)
    pdiag = poisson.pmf(K[None, :], lh[:, None]) * poisson.pmf(K[None, :], la[:, None])
    sdiag = pdiag.sum(1)

    def unpack(p):
        rho = p[0] if fit_rho else 0.0
        delta = p[-1] if fit_draw else 0.0
        return rho, delta

    def nll(p):
        rho, delta = unpack(p)
        tau = np.ones_like(lh)
        tau = np.where(m00, 1 - lh * la * rho, tau)
        tau = np.where(m01, 1 + lh * rho, tau)
        tau = np.where(m10, 1 + la * rho, tau)
        tau = np.where(m11, 1 - rho, tau)
        if np.any(tau <= 1e-9):
            return 1e12
        ll = base + np.log(tau)
        if fit_draw:
            pdraw = sdiag - pdiag[:, 0] * lh * la * rho - pdiag[:, 1] * rho
            ll = ll + np.where(isdraw, np.log1p(delta), 0.0) - np.log1p(delta * pdraw)
        return float(-(w * ll).sum())

    x0, bounds = [], []
    if fit_rho:
        x0.append(-0.05)
        bounds.append((-0.25, 0.20))
    if fit_draw:
        x0.append(0.05)
        bounds.append((-0.30, 0.60))
    res = minimize(nll, np.array(x0), method="L-BFGS-B", bounds=bounds)
    rho, delta = unpack(res.x)
    return float(rho), float(delta)


# ---------------------------------------------------------------------------
# 新面孔（升级/降级/新军）先验：按历史赛季估计
# ---------------------------------------------------------------------------
def newcomer_type(team: str, season: int, div: str, members: dict[tuple[int, str], set]) -> str | None:
    """返回 team 在 (season, div) 是否是新面孔，以及哪一类。members[(season, div)] = 该季该级别球队集合。"""
    prev_same = members.get((season - 1, div))
    if prev_same is None:
        return None
    if team in prev_same:
        return None
    other = "SP2" if div == "SP1" else "SP1"
    prev_other = members.get((season - 1, other), set())
    if div == "SP1":
        return "promoted_to_SP1" if team in prev_other else "unknown"
    return "relegated_to_SP2" if team in prev_other else "promoted_to_SP2"


def estimate_newcomer_priors(results: pd.DataFrame, members: dict[tuple[int, str], set],
                             min_season_matches: int = 200) -> dict[str, dict[str, float]]:
    """对每个历史赛季、每个级别单独拟合（不衰减、弱收缩），取新面孔第一季评分的平均值。"""
    acc: dict[str, list[tuple[float, float]]] = {}
    for (season, div), grp in results.groupby(["season", "div"]):
        if len(grp) < min_season_matches:
            continue
        end = grp["date"].max() + pd.Timedelta(days=1)
        try:
            m = fit_dc(grp, end, div, half_life_days=1e6, ridge=0.05, fit_rho=False)
        except ValueError:
            continue
        for team in set(grp["home"]) | set(grp["away"]):
            typ = newcomer_type(team, int(season), div, members)
            if typ:
                acc.setdefault(typ, []).append(m.rating(team))
    out = {}
    for typ, vals in acc.items():
        arr = np.array(vals)
        out[typ] = {"att": round(float(arr[:, 0].mean()), 3), "def": round(float(arr[:, 1].mean()), 3),
                    "n": int(len(arr))}
    return out
