"""带时间衰减、xG 混合目标和岭先验的 Dixon–Coles 模型。

log λ_H = μ + η + a_home − d_away
log λ_A = μ + a_away − d_home
目标 y = goals_weight × 进球 + (1 − goals_weight) × xG（没有 xG 时只用进球）。
第一步用加权准泊松似然 + 岭惩罚拟合 μ、η、a、d；第二步固定 λ，用整数比分拟合 ρ。
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from engpoly.model.score_matrix import dc_matrix


@dataclass
class DCParams:
    league: str
    mu: float
    home_adv: float
    attack: dict[str, float]
    defence: dict[str, float]
    rho: float
    ref_date: str
    half_life_days: float
    goals_weight: float
    ridge: float
    n_matches: int
    prior_attack: dict[str, float] = field(default_factory=dict)
    prior_defence: dict[str, float] = field(default_factory=dict)
    default_prior: tuple[float, float] = (0.0, 0.0)
    team_matches: dict[str, int] = field(default_factory=dict)      # 评分窗口内每队的比赛场数
    verified_new_teams: list[str] = field(default_factory=list)     # 在相邻联赛上赛季数据里核实过的升降级球队
    train_cutoff: str | None = None                                  # 训练数据里最后一场比赛的开球时间（英国当地）
    shots_weight: float = 0.0          # 目标里射门预期进球的份额（模型改进计划 M2；0 = 不用射门）
    off_ratio: float = 0.0             # 射偏相对射正的权重
    total_shrink: float = 1.0          # 每场总进球期望向联赛平均线性收缩（M4；1 = 不收缩，两队比例不变）
    mean_total: float | None = None    # 收缩的中心：本季球队两两对阵的平均总进球期望（拟合时算好）

    def tradeable(self, team: str, min_matches: int = 5) -> bool:
        """下单前的核验：评分窗口里有足够比赛，或是核实过的升降级球队。

        不能只看 `known()`：当季名单里的队都会进参数表（0 场的队拿升班马先验），
        队名在某个数据源里写法不同时，会被当成升班马定价。
        """
        return int(self.team_matches.get(team, 0)) >= min_matches or team in set(self.verified_new_teams)

    def team_params(self, team: str) -> tuple[float, float]:
        if team in self.attack:
            return self.attack[team], self.defence[team]
        return (
            self.prior_attack.get(team, self.default_prior[0]),
            self.prior_defence.get(team, self.default_prior[1]),
        )

    def lambdas(self, home: str, away: str, neutral: bool = False) -> tuple[float, float]:
        ah, dh = self.team_params(home)
        aa, da = self.team_params(away)
        eta = 0.0 if neutral else self.home_adv
        lh, la = math.exp(self.mu + eta + ah - da), math.exp(self.mu + aa - dh)
        return shrink_total(lh, la, self.mean_total, self.total_shrink)

    def known(self, team: str) -> bool:
        return team in self.attack

    def to_json(self, path: str | Path) -> None:
        d = asdict(self)
        d["default_prior"] = list(self.default_prior)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(d, fh, ensure_ascii=False, indent=1)

    @classmethod
    def from_json(cls, path: str | Path) -> "DCParams":
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        d["default_prior"] = tuple(d.get("default_prior", (0.0, 0.0)))
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def ratings_table(self) -> pd.DataFrame:
        rows = []
        for t in self.attack:
            rows.append({"team": t, "attack": self.attack[t], "defence": self.defence[t],
                         "strength": self.attack[t] + self.defence[t]})
        return pd.DataFrame(rows).sort_values("strength", ascending=False).reset_index(drop=True)


def shrink_total(lh: float, la: float, mean_total: float | None, shrink: float) -> tuple[float, float]:
    """总进球期望 λh + λa 围绕联赛平均线性收缩，两队比例不变（模型改进计划 M4）。"""
    if shrink == 1.0 or not mean_total:
        return lh, la
    tot = lh + la
    new = max(mean_total + shrink * (tot - mean_total), 0.2)
    return lh * new / tot, la * new / tot


def blended_targets(df: pd.DataFrame, goals_weight: float, shots_weight: float = 0.0,
                    off_ratio: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """拟合目标。先（可选）混入射门预期进球：射正 + off_ratio × 射偏，按这批训练数据的进球总量缩放；
    再在有 xG 的比赛里按 goals_weight 混合 xG。与模型实验室 model_lab.targets 同一口径。"""
    hg = df["hg"].to_numpy(dtype=float)
    ag = df["ag"].to_numpy(dtype=float)
    yh, ya = hg, ag
    if shots_weight > 0 and {"hs", "hst", "as_", "ast"} <= set(df.columns):
        hsx = df["hst"].to_numpy(float) + off_ratio * (df["hs"] - df["hst"]).to_numpy(float)
        asx = df["ast"].to_numpy(float) + off_ratio * (df["as_"] - df["ast"]).to_numpy(float)
        ok = np.isfinite(hsx) & np.isfinite(asx)
        scale = (hg[ok].sum() + ag[ok].sum()) / max(hsx[ok].sum() + asx[ok].sum(), 1e-9)
        yh = np.where(ok, (1 - shots_weight) * hg + shots_weight * scale * np.nan_to_num(hsx), hg)
        ya = np.where(ok, (1 - shots_weight) * ag + shots_weight * scale * np.nan_to_num(asx), ag)
    if "hxg" in df.columns and "axg" in df.columns:
        hx = df["hxg"].to_numpy(dtype=float)
        ax = df["axg"].to_numpy(dtype=float)
        yh = np.where(np.isfinite(hx), goals_weight * yh + (1 - goals_weight) * hx, yh)
        ya = np.where(np.isfinite(ax), goals_weight * ya + (1 - goals_weight) * ax, ya)
    return yh, ya


def time_weights(dates: pd.Series, ref_date: pd.Timestamp, half_life_days: float) -> np.ndarray:
    dt = (ref_date - pd.to_datetime(dates)).dt.total_seconds().to_numpy() / 86400.0
    dt = np.clip(dt, 0, None)
    return np.power(0.5, dt / float(half_life_days))


def _fit_rho(hg: np.ndarray, ag: np.ndarray, lh: np.ndarray, la: np.ndarray, w: np.ndarray,
             bounds: tuple[float, float]) -> float:
    m00 = (hg == 0) & (ag == 0)
    m01 = (hg == 0) & (ag == 1)
    m10 = (hg == 1) & (ag == 0)
    m11 = (hg == 1) & (ag == 1)

    def nll(rho: float) -> float:
        t = np.ones_like(lh)
        t[m00] = 1 - lh[m00] * la[m00] * rho
        t[m01] = 1 + lh[m01] * rho
        t[m10] = 1 + la[m10] * rho
        t[m11] = 1 - rho
        return -float((w * np.log(np.clip(t, 1e-10, None))).sum())

    res = minimize_scalar(nll, bounds=bounds, method="bounded")
    return float(res.x)


def fit_dixon_coles(
    matches: pd.DataFrame,
    ref_date: pd.Timestamp | str,
    league: str,
    *,
    half_life_days: float = 240.0,
    goals_weight: float = 0.4,
    ridge: float = 3.0,
    lookback_days: float = 1100.0,
    priors: dict[str, tuple[float, float]] | None = None,
    extra_teams: Iterable[str] = (),
    rho_bounds: tuple[float, float] = (-0.25, 0.25),
    target_cols: tuple[str, str] | None = None,
    shots_weight: float = 0.0,
    off_ratio: float = 0.0,
    total_shrink: float = 1.0,
) -> DCParams:
    """matches 需要列：date, home, away, hg, ag，可选 hxg, axg、hs, as_, hst, ast。只用 ref_date 之前的比赛。
    target_cols：给出时用这两列作拟合目标（研究用），否则按 blended_targets 的口径。
    total_shrink ≠ 1 时：联赛平均 = 本季球队（extra_teams）两两对阵的平均总进球期望，ρ 在收缩后的 λ 下估。"""
    ref = pd.Timestamp(ref_date)
    if ref.tzinfo is not None:
        ref = ref.tz_convert(None)
    df = matches.copy()
    df["date"] = pd.to_datetime(df["date"])
    if df["date"].dt.tz is not None:
        df["date"] = df["date"].dt.tz_convert(None)
    df = df[(df["date"] < ref) & (df["date"] >= ref - pd.Timedelta(days=lookback_days))]
    df = df.dropna(subset=["hg", "ag"])
    if len(df) < 30:
        raise ValueError(f"{league}: {ref.date()} 之前可用比赛只有 {len(df)} 场，无法拟合")

    priors = dict(priors or {})
    teams = sorted(set(df["home"]) | set(df["away"]) | set(priors) | set(extra_teams))
    idx = {t: k for k, t in enumerate(teams)}
    n = len(teams)
    hi = df["home"].map(idx).to_numpy()
    ai = df["away"].map(idx).to_numpy()
    if target_cols:
        yh = df[target_cols[0]].to_numpy(dtype=float)
        ya = df[target_cols[1]].to_numpy(dtype=float)
    else:
        yh, ya = blended_targets(df, goals_weight, shots_weight, off_ratio)
    w = time_weights(df["date"], ref, half_life_days)
    pa = np.array([priors.get(t, (0.0, 0.0))[0] for t in teams])
    pd_ = np.array([priors.get(t, (0.0, 0.0))[1] for t in teams])

    mean_goals = max(float(np.average((yh + ya) / 2.0, weights=w)), 0.3)
    x0 = np.concatenate([[math.log(mean_goals), 0.2], pa.copy(), pd_.copy()])

    def obj(x: np.ndarray) -> tuple[float, np.ndarray]:
        mu, eta = x[0], x[1]
        a, d = x[2:2 + n], x[2 + n:]
        eh = mu + eta + a[hi] - d[ai]
        ea = mu + a[ai] - d[hi]
        lh, la = np.exp(eh), np.exp(ea)
        ll = float((w * (yh * eh - lh + ya * ea - la)).sum())
        pen = 0.5 * ridge * (float(((a - pa) ** 2).sum()) + float(((d - pd_) ** 2).sum()))
        rh, ra = w * (yh - lh), w * (ya - la)
        g = np.empty_like(x)
        g[0] = -(rh.sum() + ra.sum())
        g[1] = -rh.sum()
        g[2:2 + n] = -(np.bincount(hi, rh, n) + np.bincount(ai, ra, n)) + ridge * (a - pa)
        g[2 + n:] = (np.bincount(ai, rh, n) + np.bincount(hi, ra, n)) + ridge * (d - pd_)
        return -ll + pen, g

    res = minimize(obj, x0, jac=True, method="L-BFGS-B", options={"maxiter": 2000})
    x = res.x
    mu, eta = float(x[0]), float(x[1])
    a, d = x[2:2 + n], x[2 + n:]
    lh = np.exp(mu + eta + a[hi] - d[ai])
    la = np.exp(mu + a[ai] - d[hi])
    mean_total = None
    if total_shrink != 1.0:
        cur = [t for t in extra_teams if t in idx] or teams
        tots = [math.exp(mu + eta + a[idx[h]] - d[idx[t2]]) + math.exp(mu + a[idx[t2]] - d[idx[h]])
                for h in cur for t2 in cur if h != t2]
        mean_total = float(np.mean(tots)) if tots else None
        sh = np.array([shrink_total(x, y, mean_total, total_shrink) for x, y in zip(lh, la)])
        lh, la = sh[:, 0], sh[:, 1]
    rho = _fit_rho(df["hg"].to_numpy(), df["ag"].to_numpy(), lh, la, w, rho_bounds)

    return DCParams(
        league=league,
        mu=mu,
        home_adv=eta,
        attack={t: float(a[k]) for t, k in idx.items()},
        defence={t: float(d[k]) for t, k in idx.items()},
        rho=rho,
        ref_date=str(ref.date()),
        half_life_days=half_life_days,
        goals_weight=goals_weight,
        ridge=ridge,
        n_matches=int(len(df)),
        prior_attack={t: float(v[0]) for t, v in priors.items()},
        prior_defence={t: float(v[1]) for t, v in priors.items()},
        team_matches={str(t): int(c) for t, c in pd.concat([df["home"], df["away"]]).value_counts().items()},
        shots_weight=float(shots_weight),
        off_ratio=float(off_ratio),
        total_shrink=float(total_shrink),
        mean_total=mean_total,
    )


def promotion_priors(
    league: str,
    current_teams: Iterable[str],
    prev_same_league: Iterable[str],
    prev_upper_league: Iterable[str] = (),
    cfg_priors: dict | None = None,
) -> dict[str, tuple[float, float]]:
    """按升降级给本赛季新面孔设先验。

    英超：上赛季不在英超的球队 → promoted。
    英冠：上赛季在英超的 → relegated；上赛季也不在英冠的 → promoted（从英甲升上来）。
    """
    cfg_priors = cfg_priors or {}
    prev_same = set(prev_same_league)
    prev_upper = set(prev_upper_league)
    out: dict[str, tuple[float, float]] = {}
    for t in current_teams:
        if t in prev_same:
            continue
        if t in prev_upper and "relegated" in cfg_priors:
            p = cfg_priors["relegated"]
        elif "promoted" in cfg_priors:
            p = cfg_priors["promoted"]
        else:
            continue
        out[t] = (float(p.get("attack", 0.0)), float(p.get("defence", 0.0)))
    return out


def simulate_league(teams: list[str], seasons: int = 2, seed: int = 7, start: str = "2023-08-12",
                    with_xg: bool = True) -> tuple[pd.DataFrame, dict[str, tuple[float, float]]]:
    """生成模拟联赛数据（测试与 demo 用）：返回比赛表和真实 (attack, defence)。"""
    rng = np.random.default_rng(seed)
    truth = {t: (float(rng.normal(0, 0.25)), float(rng.normal(0, 0.25))) for t in teams}
    mu, eta, rho = math.log(1.35), 0.22, -0.08
    rows = []
    day = pd.Timestamp(start)
    pairs = [(h, a) for h in teams for a in teams if h != a]
    for s in range(seasons):
        order = rng.permutation(len(pairs))
        for k, idx in enumerate(order):
            h, a = pairs[idx]
            lh = math.exp(mu + eta + truth[h][0] - truth[a][1])
            la = math.exp(mu + truth[a][0] - truth[h][1])
            # 用 DC 矩阵抽样，保证低比分相关性
            m = dc_matrix(lh, la, rho, 10)
            flat = rng.choice(m.size, p=m.ravel())
            hg, ag = divmod(int(flat), m.shape[1])
            date = day + pd.Timedelta(days=int(k // (len(teams) // 2)) * 7 + s * 365)
            row = {"date": date, "home": h, "away": a, "hg": hg, "ag": ag}
            if with_xg:
                row["hxg"] = max(0.05, rng.normal(lh, 0.45))
                row["axg"] = max(0.05, rng.normal(la, 0.40))
            rows.append(row)
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True), truth
