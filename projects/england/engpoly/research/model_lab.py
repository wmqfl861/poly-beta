"""模型实验室（docs/模型改进计划.md 第 4 版，审核已通过）。

- 拟合时点 = e1.decision_time(开球)（英国时间周五 / 周二 16:00）；只用开球早于拟合时点 2 小时的比赛。
- 空场比赛（2020-03-01 至 2021-05-31）不剔除，单独一个主场优势参数；训练窗口里没有空场比赛时不估这个参数。
- A 段（2021-08-01 至 2024-06-30）开发、选参数；`run_a` 只算 A 段。B、C 段只在冻结后用 `run_frozen` 一次性跑。
- 指标：每场胜平负三分类对数损失 + 大 2.5 二分类对数损失（合并 = 两者之和），另报衍生盘；
  候选与基准逐场配对，按比赛日聚类自助法给区间。
模型里不使用任何赔率。
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar

from engpoly.model.dixon_coles import promotion_priors
from engpoly.model.score_matrix import dc_matrix

log = logging.getLogger(__name__)

SEG_A = ("2021-08-01", "2024-07-01")
SEG_B = ("2024-07-01", "2025-10-24")
SEG_C = ("2025-10-24", "2026-12-07")
EMPTY = (pd.Timestamp("2020-03-01"), pd.Timestamp("2021-06-01"))
LAB_SEASONS = ["1011", "1112", "1213", "1314", "1415", "1516", "1617", "1718", "1819", "1920", "2021", "2122",
               "2223", "2324", "2425", "2526", "2627"]
MAXG = 10


@dataclass(frozen=True)
class Variant:
    name: str = "基准"
    half_life_days: float = 240.0
    ridge: float = 3.0
    lookback_days: float = 1100.0
    xg_weight: float = 0.6            # 有 xG 的比赛：xG 在目标里的份额（与现有模型一致）
    shots_weight: float = 0.0         # M2：非 xG 部分里射门预期进球的份额
    off_ratio: float = 0.0            # M2：射偏相对射正的权重 r
    total_shrink: float = 1.0         # M4：每场总进球期望向联赛平均收缩（1 = 不收缩）
    level_half_life: float | None = None   # M1：联赛截距单独的半衰期（None = 不单独重估）
    ha_half_life: float | None = None      # M1：主场优势单独的半衰期
    dyn: bool = False                 # M6：动态评分（逐场更新的状态空间模型；先验方差 = 1/κ）
    q_day: float = 0.0                # M6：球队评分每天的过程噪声方差
    q_season: float = 0.0             # M6：休赛期额外的过程噪声方差
    reg_season: float = 0.0           # M6：新赛季开始时评分向 0 回归的比例
    q_glob: float = 2e-6              # M6：截距、主场优势每天的过程噪声方差
    promo_map: bool = False           # M5：升降级球队的先验用“上季评分 → 换联赛后首季”的线性映射

    def label(self) -> str:
        base = Variant()
        diff = [f"{k}={v}" for k, v in asdict(self).items() if k != "name" and v != getattr(base, k)]
        return " ".join([self.name] + diff)

    def simplicity(self) -> tuple:
        """一倍标准误规则里的“更简单”：静态模型、固定先验、不单独重估、射门 / 射偏 / xG 权重为 0、收缩更接近 1、
        半衰期更长、κ 更大、过程噪声更小。非零权重的具体取值没有简单之分，由 one_se_choice 按 A 段损失定。"""
        return (self.dyn, self.promo_map, self.level_half_life is not None, self.ha_half_life is not None,
                self.shots_weight > 0, self.off_ratio > 0, self.xg_weight > 0, round(abs(1 - self.total_shrink), 6),
                -self.half_life_days, -self.ridge, self.q_day + self.q_season, self.reg_season, self.q_glob)


# ---------------------------------------------------------------- 数据
def lab_matches(ctx, league: str) -> pd.DataFrame:
    """研究用：2010/11 起的全部赛季（football-data），加空场标记；老赛季没有开球时间的按当天 22:00 处理。"""
    from engpoly.data.football_data_uk import load_league

    lc = ctx.league_cfg(league)
    m = load_league(lc["fd_code"], LAB_SEASONS, ctx.cfg.data_dir, current_season=ctx.cfg.get("current_season"),
                    resolver=ctx.resolver, offline=True)
    m = m.dropna(subset=["hg", "ag"]).copy()
    m["date"] = pd.to_datetime(m["date"])
    no_time = (m["date"].dt.hour == 0) & (m["date"].dt.minute == 0)
    m.loc[no_time, "date"] = m.loc[no_time, "date"] + pd.Timedelta(hours=22)
    m["empty"] = ((m["date"] >= EMPTY[0]) & (m["date"] < EMPTY[1])).astype(float)
    return m.sort_values("date").reset_index(drop=True)


def add_fpl_xg(m: pd.DataFrame, fpl_xg: pd.DataFrame | None) -> pd.DataFrame:
    """英超：用 FPL 球员逐场 xG 按队加总的球队 xG 填 hxg / axg（所有段统一用这个来源）。
    FPL 数据还没更新到的最近几轮，用 football-data 的 xG 补（2026/27 两者逐场相关 0.997，同一数据商）。"""
    if fpl_xg is None or fpl_xg.empty:
        return m
    out = m.copy()
    for c in ("hxg", "axg"):
        if c not in out:
            out[c] = np.nan
    out["day"] = out["date"].dt.normalize()
    x = fpl_xg.copy()
    x["day"] = pd.to_datetime(x["date"]).dt.normalize()
    x = x[["home", "away", "day", "hxg", "axg"]].drop_duplicates(["home", "away", "day"])
    out = out.merge(x, on=["home", "away", "day"], how="left", suffixes=("_fd", ""))
    covered = out["day"] <= x["day"].max()
    for c in ("hxg", "axg"):
        out[c] = out[c].where(out[c].notna() | covered, out[f"{c}_fd"])
    return out.drop(columns=["day", "hxg_fd", "axg_fd"])


def decision_times(dates_local: pd.Series) -> pd.Series:
    """每场比赛的拟合时点（英国当地时间，不带时区）。"""
    from engpoly.research.e1 import decision_time

    cache: dict = {}
    out = []
    for d in dates_local:
        d = pd.Timestamp(d)
        if d not in cache:
            ko = d.tz_localize("Europe/London", ambiguous=True, nonexistent="shift_forward")
            cache[d] = decision_time(ko.tz_convert("UTC")).tz_convert("Europe/London").tz_localize(None)
        out.append(cache[d])
    return pd.Series(out, index=dates_local.index)


# ---------------------------------------------------------------- 目标
def targets(train: pd.DataFrame, v: Variant) -> tuple[np.ndarray, np.ndarray]:
    hg, ag = train["hg"].to_numpy(float), train["ag"].to_numpy(float)
    if v.shots_weight > 0 and {"hs", "hst", "as_", "ast"} <= set(train.columns):
        hsx = train["hst"].to_numpy(float) + v.off_ratio * (train["hs"] - train["hst"]).to_numpy(float)
        asx = train["ast"].to_numpy(float) + v.off_ratio * (train["as_"] - train["ast"]).to_numpy(float)
        ok = np.isfinite(hsx) & np.isfinite(asx)
        scale = (hg[ok].sum() + ag[ok].sum()) / max(hsx[ok].sum() + asx[ok].sum(), 1e-9)   # 只用训练数据缩放
        hb = np.where(ok, (1 - v.shots_weight) * hg + v.shots_weight * scale * np.nan_to_num(hsx), hg)
        ab = np.where(ok, (1 - v.shots_weight) * ag + v.shots_weight * scale * np.nan_to_num(asx), ag)
    else:
        hb, ab = hg, ag
    if "hxg" in train and "axg" in train:
        hx, ax = train["hxg"].to_numpy(float), train["axg"].to_numpy(float)
        hb = np.where(np.isfinite(hx), (1 - v.xg_weight) * hb + v.xg_weight * hx, hb)
        ab = np.where(np.isfinite(ax), (1 - v.xg_weight) * ab + v.xg_weight * ax, ab)
    return hb, ab


# ---------------------------------------------------------------- 拟合
@dataclass
class Fit:
    mu: float
    eta: float
    att: dict
    dfn: dict
    rho: float
    mean_total: float
    shrink: float

    def lambdas(self, h: str, a: str) -> tuple[float, float]:
        ah, dh = self.att.get(h, 0.0), self.dfn.get(h, 0.0)
        aa, da = self.att.get(a, 0.0), self.dfn.get(a, 0.0)
        lh = math.exp(self.mu + self.eta + ah - da)
        la = math.exp(self.mu + aa - dh)
        if self.shrink != 1.0:
            tot = lh + la
            new = max(self.mean_total + self.shrink * (tot - self.mean_total), 0.2)
            lh, la = lh * new / tot, la * new / tot
        return lh, la


def _rho(hg, ag, lh, la, w, bounds=(-0.25, 0.25)) -> float:
    m00, m01, m10, m11 = (hg == 0) & (ag == 0), (hg == 0) & (ag == 1), (hg == 1) & (ag == 0), (hg == 1) & (ag == 1)

    def nll(r):
        t = np.ones_like(lh)
        t[m00] = 1 - lh[m00] * la[m00] * r
        t[m01] = 1 + lh[m01] * r
        t[m10] = 1 + la[m10] * r
        t[m11] = 1 - r
        return -float((w * np.log(np.clip(t, 1e-10, None))).sum())

    return float(minimize_scalar(nll, bounds=bounds, method="bounded").x)


def fit(train: pd.DataFrame, ref: pd.Timestamp, v: Variant, priors: dict, teams: list[str]) -> Fit:
    """加权准泊松 + 岭惩罚。log λH = μ + η(1 − e) + ηe·e + aH − dA，log λA = μ + aA − dH（e = 空场）。"""
    d = train[(train["date"] <= ref - pd.Timedelta(hours=2)) & (train["date"] >= ref - pd.Timedelta(days=v.lookback_days))]
    if len(d) < 50:
        raise ValueError("训练数据太少")
    tl = sorted(set(d["home"]) | set(d["away"]) | set(teams) | set(priors))
    idx = {t: k for k, t in enumerate(tl)}
    n = len(tl)
    hi, ai = d["home"].map(idx).to_numpy(), d["away"].map(idx).to_numpy()
    yh, ya = targets(d, v)
    age = (ref - d["date"]).dt.total_seconds().to_numpy() / 86400
    w = np.power(0.5, age / v.half_life_days)
    e = d["empty"].to_numpy(float) if "empty" in d else np.zeros(len(d))
    has_e = bool(e.any())
    pa = np.array([priors.get(t, (0.0, 0.0))[0] for t in tl])
    pd_ = np.array([priors.get(t, (0.0, 0.0))[1] for t in tl])
    k = 3 if has_e else 2
    x0 = np.concatenate([[math.log(max(np.average((yh + ya) / 2, weights=w), 0.3)), 0.2, 0.1][:k], pa, pd_])
    kappa = v.ridge

    def obj(x):
        mu, eta = x[0], x[1]
        eta_e = x[2] if has_e else 0.0
        a, dd = x[k:k + n], x[k + n:]
        home = eta * (1 - e) + eta_e * e
        eh = mu + home + a[hi] - dd[ai]
        ea = mu + a[ai] - dd[hi]
        lh, la = np.exp(eh), np.exp(ea)
        ll = (w * (yh * eh - lh + ya * ea - la)).sum()
        pen = 0.5 * kappa * (((a - pa) ** 2).sum() + ((dd - pd_) ** 2).sum())
        rh, ra = w * (yh - lh), w * (ya - la)
        g = np.empty_like(x)
        g[0] = -(rh.sum() + ra.sum())
        g[1] = -(rh * (1 - e)).sum()
        if has_e:
            g[2] = -(rh * e).sum()
        g[k:k + n] = -(np.bincount(hi, rh, n) + np.bincount(ai, ra, n)) + kappa * (a - pa)
        g[k + n:] = (np.bincount(ai, rh, n) + np.bincount(hi, ra, n)) + kappa * (dd - pd_)
        return -ll + pen, g

    x = minimize(obj, x0, jac=True, method="L-BFGS-B", options={"maxiter": 3000}).x
    mu, eta = float(x[0]), float(x[1])
    eta_e = float(x[2]) if has_e else 0.0
    a, dd = x[k:k + n], x[k + n:]
    off_h, off_a = a[hi] - dd[ai], a[ai] - dd[hi]
    # M1：截距、主场优势各自用更短的半衰期重估（球队实力固定）；空场比赛的主场项照旧单独处理
    for which, hl in (("mu", v.level_half_life), ("eta", v.ha_half_life)):
        if not hl:
            continue
        w2 = np.power(0.5, age / hl)

        def obj2(z, which=which, w2=w2, mu=mu, eta=eta):
            m_, et = (z[0], eta) if which == "mu" else (mu, z[0])
            eh = m_ + et * (1 - e) + eta_e * e + off_h
            ea = m_ + off_a
            lh, la = np.exp(eh), np.exp(ea)
            ll = (w2 * (yh * eh - lh + ya * ea - la)).sum()
            if which == "mu":
                gr = -((w2 * (yh - lh)).sum() + (w2 * (ya - la)).sum())
            else:
                gr = -(w2 * (yh - lh) * (1 - e)).sum()
            return -ll, np.array([gr])

        z = float(minimize(obj2, np.array([mu if which == "mu" else eta]), jac=True, method="L-BFGS-B").x[0])
        if which == "mu":
            mu = z
        else:
            eta = z
    att = {t: float(a[i]) for t, i in idx.items()}
    dfn = {t: float(dd[i]) for t, i in idx.items()}
    # 联赛平均总进球期望：只用拟合时点已知的信息（本季在册球队两两对阵的平均）
    cur = [t for t in teams if t in idx] or tl
    tots = [math.exp(mu + eta + att[h] - dfn[a_]) + math.exp(mu + att[a_] - dfn[h]) for h in cur for a_ in cur if h != a_]
    f = Fit(mu, eta, att, dfn, 0.0, float(np.mean(tots)) if tots else 2.6, v.total_shrink)
    # ρ 在（收缩后的）λ 下重估，只用非空场比赛的整数比分
    ne = e == 0
    if ne.sum() >= 50:
        lam = np.array([f.lambdas(h, a_) for h, a_ in zip(d["home"].to_numpy()[ne], d["away"].to_numpy()[ne])])
        f.rho = _rho(d["hg"].to_numpy()[ne], d["ag"].to_numpy()[ne], lam[:, 0], lam[:, 1], w[ne])
    return f


# ---------------------------------------------------------------- 逐场预测
OVER = np.add.outer(np.arange(MAXG + 1), np.arange(MAXG + 1)) > 2.5
DIFF = np.subtract.outer(np.arange(MAXG + 1), np.arange(MAXG + 1))


def _prev_season(season: str) -> str:
    return f"{(int(season[:2]) - 1) % 100:02d}{int(season[:2]):02d}"


def _row(r, ref, season, f: "Fit") -> dict:
    lh, la = f.lambdas(r["home"], r["away"])
    M = dc_matrix(lh, la, f.rho, MAXG)
    return {"date": r["date"], "fit_at": ref, "season": season, "home": r["home"], "away": r["away"],
            "hg": int(r["hg"]), "ag": int(r["ag"]), "lam_h": lh, "lam_a": la, "rho": f.rho,
            "p_home_win": float(np.tril(M, -1).sum()), "p_draw": float(np.trace(M)),
            "p_away_win": float(np.triu(M, 1).sum()), "p_over_2.5": float(M[OVER].sum()),
            "p_btts": float(M[1:, 1:].sum()), "p_home_o15": float(M[2:, :].sum()),
            "p_away_o15": float(M[:, 2:].sum()), "p_home_m15": float(M[DIFF >= 2].sum())}


def targets_rolling(data: pd.DataFrame, v: Variant) -> tuple[np.ndarray, np.ndarray]:
    """动态模型用的逐场目标：射门缩放比例只用之前赛季的数据（第一季用它自己）。"""
    hg, ag = data["hg"].to_numpy(float), data["ag"].to_numpy(float)
    hb, ab = hg.copy(), ag.copy()
    if v.shots_weight > 0 and {"hs", "hst", "as_", "ast"} <= set(data.columns):
        hsx = data["hst"].to_numpy(float) + v.off_ratio * (data["hs"] - data["hst"]).to_numpy(float)
        asx = data["ast"].to_numpy(float) + v.off_ratio * (data["as_"] - data["ast"]).to_numpy(float)
        ok = np.isfinite(hsx) & np.isfinite(asx)
        seasons = data["season"].astype(str).to_numpy()
        scale = np.ones(len(data))
        cg = cs = 0.0
        for ss in sorted(set(seasons)):
            msk = seasons == ss
            g_s = hg[msk & ok].sum() + ag[msk & ok].sum()
            s_s = hsx[msk & ok].sum() + asx[msk & ok].sum()
            scale[msk] = cg / cs if cs > 0 else (g_s / s_s if s_s > 0 else 1.0)
            cg, cs = cg + g_s, cs + s_s
        hb = np.where(ok, (1 - v.shots_weight) * hg + v.shots_weight * scale * np.nan_to_num(hsx), hg)
        ab = np.where(ok, (1 - v.shots_weight) * ag + v.shots_weight * scale * np.nan_to_num(asx), ag)
    if "hxg" in data and "axg" in data:
        hx, ax = data["hxg"].to_numpy(float), data["axg"].to_numpy(float)
        hb = np.where(np.isfinite(hx), (1 - v.xg_weight) * hb + v.xg_weight * hx, hb)
        ab = np.where(np.isfinite(ax), (1 - v.xg_weight) * ab + v.xg_weight * ax, ab)
    return hb, ab


_RATINGS: dict = {}


def season_ratings(m: pd.DataFrame, key: str, season: str) -> dict[str, tuple[float, float]]:
    """某联赛某赛季整季的球队评分（只用该季比赛、不衰减、κ = 3、先验为 0、只用进球），M5 映射用。"""
    ck = (key, season)
    if ck not in _RATINGS:
        d = m[m["season"].astype(str) == season]
        res: dict = {}
        if len(d) >= 100:
            teams = sorted(set(d["home"]) | set(d["away"]))
            ref = d["date"].max() + pd.Timedelta(hours=3)
            f = fit(d, ref, Variant(half_life_days=1e6, ridge=3.0, lookback_days=400, xg_weight=0.0), {}, teams)
            res = {t: (f.att[t], f.dfn[t]) for t in teams}
        _RATINGS[ck] = res
    return _RATINGS[ck]


def promo_map_priors(league: str, season: str, m_same: pd.DataFrame, m_other: pd.DataFrame, cur: list[str],
                     priors_cfg: dict, min_pairs: int = 15) -> dict[str, tuple[float, float]]:
    """M5：在两个联赛之间换联赛的球队，先验 = 线性映射(上季在另一个联赛的整季评分)。
    映射只用之前已经踢完的赛季拟合（“上季另一联赛评分 → 换联赛后首季评分”）；配对太少时退回固定先验。
    从英甲升上来的球队（没有上季评分）仍用固定先验。"""
    other_key = "ELC" if league == "EPL" else "EPL"
    prev = _prev_season(season)
    same_seasons = {str(s): set(g["home"]) | set(g["away"]) for s, g in m_same.groupby("season")}
    other_seasons = {str(s): set(g["home"]) | set(g["away"]) for s, g in m_other.groupby("season")}
    fixed = promotion_priors(league, cur, same_seasons.get(prev, set()), other_seasons.get(prev, set()), priors_cfg or {})
    X, Y = [], []
    for s2 in sorted(same_seasons):
        if s2 > prev:
            continue
        p2 = _prev_season(s2)
        if p2 not in same_seasons or p2 not in other_seasons:
            continue
        r_new, r_old = season_ratings(m_same, league, s2), season_ratings(m_other, other_key, p2)
        for t, rn in r_new.items():
            if t not in same_seasons[p2] and t in r_old:
                X.append(r_old[t])
                Y.append(rn)
    if len(X) < min_pairs or prev not in other_seasons:
        return fixed
    X, Y = np.array(X), np.array(Y)
    coef = [np.polyfit(X[:, c], Y[:, c], 1) for c in (0, 1)]
    r_now = season_ratings(m_other, other_key, prev)
    out = dict(fixed)
    for t in cur:
        if t not in same_seasons.get(prev, set()) and t in r_now:
            out[t] = (float(np.polyval(coef[0], r_now[t][0])), float(np.polyval(coef[1], r_now[t][1])))
    return out


def predict_segment_dyn(data: pd.DataFrame, league: str, seg: tuple[str, str], v: Variant, priors_cfg: dict,
                        upper: pd.DataFrame | None, prior_fn=None) -> pd.DataFrame:
    """M6 动态评分：状态 = (截距, 主场优势, 空场主场优势, 各队进攻, 各队防守)，按场做泊松观测的一步牛顿（扩展卡尔曼）更新。
    比赛之间球队评分加过程噪声 q_day × 天数；新赛季开始时留下的球队评分向 0 回归 reg_season 并加 q_season；
    新进入本联赛的球队按升降级先验重置，方差 1/κ。预测用拟合时点（开球前 2 小时以前的比赛）时的状态均值。"""
    data = data.sort_values("date").reset_index(drop=True)
    s0, s1 = pd.Timestamp(seg[0]), pd.Timestamp(seg[1])
    test = data[(data["date"] >= s0) & (data["date"] < s1)].copy()
    if test.empty:
        return pd.DataFrame()
    test["fit_at"] = decision_times(test["date"])
    yh_all, ya_all = targets_rolling(data, v)
    teams = sorted(set(data["home"]) | set(data["away"]))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    K = 3 + 2 * n
    x = np.zeros(K)
    P = np.zeros((K, K))
    g0 = data.head(200)
    x[0] = math.log(max(float((g0["hg"] + g0["ag"]).mean()) / 2, 0.3))
    x[1], x[2] = 0.25, 0.1
    P[0, 0], P[1, 1], P[2, 2] = 0.01, 0.01, 0.04
    season_teams = {ss: sorted(set(g["home"]) | set(g["away"])) for ss, g in data.groupby("season")}
    upper_teams = {ss: sorted(set(g["home"]) | set(g["away"])) for ss, g in upper.groupby("season")} if upper is not None else {}
    state = {"season": None, "day": None, "k": 0}
    cur_idx: list[int] = []
    hist = {"date": [], "lh": [], "la": [], "hg": [], "ag": []}
    dates = data["date"].to_numpy()
    H_, A_ = data["home"].map(idx).to_numpy(), data["away"].map(idx).to_numpy()
    E_ = data["empty"].to_numpy(float) if "empty" in data else np.zeros(len(data))
    HG, AG = data["hg"].to_numpy(float), data["ag"].to_numpy(float)
    S_ = data["season"].astype(str).to_numpy()

    def ensure_season(ss: str):
        nonlocal cur_idx
        if state["season"] == ss:
            return
        prev = _prev_season(ss)
        cur = season_teams.get(ss, [])
        prev_set = set(season_teams.get(prev, []))
        if prev in season_teams:
            pri = (prior_fn(ss, cur) if prior_fn else
                   promotion_priors(league, cur, season_teams.get(prev, []), upper_teams.get(prev, []), priors_cfg or {}))
        else:
            pri = {}
        first = state["season"] is None
        for t in cur:
            ia, idf = 3 + idx[t], 3 + n + idx[t]
            if (t in prev_set) and not first:
                c = 1.0 - v.reg_season
                for j in (ia, idf):
                    x[j] *= c
                    P[j, :] *= c
                    P[:, j] *= c
                    P[j, j] += v.q_season
            else:
                pa, pdf = pri.get(t, (0.0, 0.0))
                x[ia], x[idf] = pa, pdf
                for j in (ia, idf):
                    P[j, :] = 0.0
                    P[:, j] = 0.0
                    P[j, j] = 1.0 / v.ridge
        # 重新居中：本季球队的进攻、防守均值并入截距
        ai = np.array([3 + idx[t] for t in cur])
        di = np.array([3 + n + idx[t] for t in cur])
        T = np.eye(K)
        T[ai[:, None], ai[None, :]] -= 1.0 / len(cur)
        T[di[:, None], di[None, :]] -= 1.0 / len(cur)
        T[0, ai] += 1.0 / len(cur)
        T[0, di] -= 1.0 / len(cur)
        x[:] = T @ x
        P[:, :] = T @ P @ T.T
        cur_idx = list(ai) + list(di)
        state["season"] = ss

    def advance(until: pd.Timestamp):
        k = state["k"]
        while k < len(data) and dates[k] <= np.datetime64(until):
            ensure_season(S_[k])
            day = pd.Timestamp(dates[k]).normalize()
            if state["day"] is not None and day > state["day"]:
                dt = (day - state["day"]).days
                if v.q_day > 0 and cur_idx:
                    P[cur_idx, cur_idx] += v.q_day * dt
                P[0, 0] += v.q_glob * dt
                P[1, 1] += v.q_glob * dt
            state["day"] = day
            i, j, e = H_[k], A_[k], E_[k]
            ch = [0, 1, 2, 3 + i, 3 + n + j]
            vh = np.array([1.0, 1.0 - e, e, 1.0, -1.0])
            ca = [0, 3 + j, 3 + n + i]
            va = np.array([1.0, 1.0, -1.0])
            zh, za = float(x[ch] @ vh), float(x[ca] @ va)
            lh, la = math.exp(zh), math.exp(za)
            if e == 0:
                hist["date"].append(dates[k]); hist["lh"].append(lh); hist["la"].append(la)
                hist["hg"].append(HG[k]); hist["ag"].append(AG[k])
            PH = np.stack([P[:, ch] @ vh, P[:, ca] @ va], axis=1)          # K × 2
            HPH = np.array([[PH[ch, 0] @ vh, PH[ca, 0] @ va], [PH[ch, 1] @ vh, PH[ca, 1] @ va]])
            S = np.diag([1.0 / lh, 1.0 / la]) + HPH
            G = PH @ np.linalg.inv(S)
            r = np.array([(yh_all[k] - lh) / lh, (ya_all[k] - la) / la])
            x[:] = x + G @ r
            P[:, :] = P - G @ PH.T
            k += 1
        state["k"] = k

    rows = []
    for ref, win in test.groupby("fit_at"):
        season = str(win["season"].iloc[0])
        advance(ref - pd.Timedelta(hours=2))
        ensure_season(season)
        cur = season_teams.get(season, [])
        att = {t: float(x[3 + idx[t]]) for t in teams}
        dfn = {t: float(x[3 + n + idx[t]]) for t in teams}
        mu, eta = float(x[0]), float(x[1])
        tots = [math.exp(mu + eta + att[h] - dfn[a_]) + math.exp(mu + att[a_] - dfn[h]) for h in cur for a_ in cur if h != a_]
        f = Fit(mu, eta, att, dfn, 0.0, float(np.mean(tots)) if tots else 2.6, v.total_shrink)
        hd = np.array(hist["date"], dtype="datetime64[ns]")
        sel = hd >= np.datetime64(ref - pd.Timedelta(days=v.lookback_days))
        if sel.sum() >= 50:
            lh, la = np.array(hist["lh"])[sel], np.array(hist["la"])[sel]
            if f.shrink != 1.0:
                tot = lh + la
                new = np.maximum(f.mean_total + f.shrink * (tot - f.mean_total), 0.2)
                lh, la = lh * new / tot, la * new / tot
            age = (np.datetime64(ref) - hd[sel]) / np.timedelta64(1, "D")
            f.rho = _rho(np.array(hist["hg"])[sel], np.array(hist["ag"])[sel], lh, la, np.power(0.5, age / 365.0))
        for _, r in win.iterrows():
            rows.append(_row(r, ref, season, f))
    return pd.DataFrame(rows)


def predict_segment(m: pd.DataFrame, league: str, seg: tuple[str, str], v: Variant, priors_cfg: dict,
                    upper: pd.DataFrame | None, fpl_xg: pd.DataFrame | None = None) -> pd.DataFrame:
    """一段时间内每场比赛在它自己的决策时点的预测。"""
    data = add_fpl_xg(m, fpl_xg) if league == "EPL" else m
    prior_fn = None
    if v.promo_map and upper is not None:
        def prior_fn(season, cur):
            return promo_map_priors(league, season, m, upper, cur, priors_cfg)
    if v.dyn:
        return predict_segment_dyn(data, league, seg, v, priors_cfg, upper, prior_fn)
    s, e = pd.Timestamp(seg[0]), pd.Timestamp(seg[1])
    test = data[(data["date"] >= s) & (data["date"] < e)].copy()
    if test.empty:
        return pd.DataFrame()
    test["fit_at"] = decision_times(test["date"])
    rows = []
    season_teams = {ss: sorted(set(g["home"]) | set(g["away"])) for ss, g in data.groupby("season")}
    upper_teams = {ss: sorted(set(g["home"]) | set(g["away"])) for ss, g in upper.groupby("season")} if upper is not None else {}
    for ref, win in test.groupby("fit_at"):
        season = str(win["season"].iloc[0])
        prev = f"{(int(season[:2]) - 1) % 100:02d}{int(season[:2]):02d}"
        cur = season_teams.get(season, [])
        if prior_fn is not None:
            priors = prior_fn(season, cur)
        else:
            priors = promotion_priors(league, cur, season_teams.get(prev, []), upper_teams.get(prev, []), priors_cfg or {})
        try:
            f = fit(data[data["date"] < ref], ref, v, priors, cur)
        except ValueError:
            continue
        for _, r in win.iterrows():
            rows.append(_row(r, ref, season, f))
    return pd.DataFrame(rows)


def losses(p: pd.DataFrame) -> pd.DataFrame:
    """逐场：胜平负三分类、大 2.5、合并（两者之和）、衍生盘（双进、主客队大 1.5、主队 −1.5 的平均二分类损失）。"""
    hw, dr = (p["hg"] > p["ag"]).to_numpy(), (p["hg"] == p["ag"]).to_numpy()
    p1 = np.where(hw, p["p_home_win"], np.where(dr, p["p_draw"], p["p_away_win"])).clip(1e-6, 1)
    ov = ((p["hg"] + p["ag"]) > 2.5).to_numpy()
    po = np.where(ov, p["p_over_2.5"], 1 - p["p_over_2.5"]).clip(1e-6, 1)

    def bl(prob, y):
        prob = np.clip(np.asarray(prob, float), 1e-6, 1 - 1e-6)
        y = np.asarray(y, float)
        return -(y * np.log(prob) + (1 - y) * np.log(1 - prob))

    der = (bl(p["p_btts"], (p["hg"] > 0) & (p["ag"] > 0)) + bl(p["p_home_o15"], p["hg"] >= 2)
           + bl(p["p_away_o15"], p["ag"] >= 2) + bl(p["p_home_m15"], (p["hg"] - p["ag"]) >= 2)) / 4
    return pd.DataFrame({"date": p["date"].to_numpy(), "home": p["home"].to_numpy(), "away": p["away"].to_numpy(),
                         "ll_1x2": -np.log(p1), "ll_ou": -np.log(po), "ll": -np.log(p1) - np.log(po), "ll_der": der})


def paired(cand: pd.DataFrame, base: pd.DataFrame, col: str = "ll", n_boot: int = 2000, seed: int = 11) -> dict:
    """候选 − 基准的逐场配对差：均值、按比赛日聚类自助法的标准误和 95% 区间。"""
    if cand.empty or base.empty:
        return {"n": 0}
    j = losses(cand).merge(losses(base), on=["date", "home", "away"], suffixes=("_c", "_b"))
    if j.empty:
        return {"n": 0}
    d = j[f"{col}_c"] - j[f"{col}_b"]
    day = pd.to_datetime(j["date"]).dt.normalize()
    sums = pd.DataFrame({"d": d.to_numpy(), "day": day.to_numpy()}).groupby("day")["d"].agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    boots = sums["sum"].to_numpy()[idx].sum(1) / sums["count"].to_numpy()[idx].sum(1)
    return {"n": int(len(j)), "diff": float(d.mean()), "se": float(boots.std()),
            "lo": float(np.quantile(boots, 0.025)), "hi": float(np.quantile(boots, 0.975))}


# ---------------------------------------------------------------- 运行
def _inputs(ctx, league):
    """(本联赛比赛, 另一个联赛的比赛, 固定先验配置)。英冠用英超数据识别降级队；M5 两个联赛都要用对方的数据。"""
    m = lab_matches(ctx, league)
    other = lab_matches(ctx, "ELC" if league == "EPL" else "EPL")
    return m, other, ctx.cfg.get(f"model.priors.{league}", {})


def run_a(ctx, variants: list[Variant], leagues=("EPL", "ELC"), fpl_xg: dict | None = None,
          base: Variant | None = None, inputs: dict | None = None, preds_out: dict | None = None) -> pd.DataFrame:
    """只算 A 段：每个方案相对基准的逐场配对差。B、C 段不在这里算（防止开发时看到）。
    preds_out 给出时，把每个方案的逐场预测存进去（键：(联赛, 方案)），供一倍标准误规则用。"""
    base = base or Variant()
    rows = []
    for lg in leagues:
        m, upper, pri = (inputs or {}).get(lg) or _inputs(ctx, lg)
        fx = (fpl_xg or {}).get(lg)
        pb = predict_segment(m, lg, SEG_A, base, pri, upper, fx)
        for v in variants:
            pc = pb if v == base else predict_segment(m, lg, SEG_A, v, pri, upper, fx)
            if preds_out is not None:
                preds_out[(lg, v)] = pc
            lc = losses(pc)
            row = {"league": lg, "variant": v.label(), "n": len(lc), "ll": lc["ll"].mean(), "ll_1x2": lc["ll_1x2"].mean(),
                   "ll_ou": lc["ll_ou"].mean(), "ll_der": lc["ll_der"].mean(),
                   "goals_model": float((pc["lam_h"] + pc["lam_a"]).mean()),
                   "goals_actual": float((pc["hg"] + pc["ag"]).mean())}
            for col in ("ll", "ll_1x2", "ll_ou", "ll_der"):
                pr = paired(pc, pb, col)
                row[f"d_{col}"] = pr.get("diff")
                if col == "ll":
                    row["se"] = pr.get("se")
            rows.append(row)
    return pd.DataFrame(rows)


def one_se_choice(res: pd.DataFrame, variants: list[Variant], league: str, preds: dict | None = None) -> Variant:
    """一倍标准误规则：找 A 段合并损失最低的方案；与它的逐场配对差不超过一个配对标准误的方案里，选最简单的。
    没给逐场预测时，退而用各方案相对基准的标准误（较宽）。"""
    r = res[res["league"] == league].reset_index(drop=True)
    best = int(r["ll"].idxmin())
    vb = variants[best]
    ok = []
    for i, v in enumerate(variants):
        if preds is not None and (league, v) in preds and (league, vb) in preds:
            pr = paired(preds[(league, v)], preds[(league, vb)])
            if pr.get("diff", 1.0) <= pr.get("se", 0.0):
                ok.append((v.simplicity(), float(r.loc[i, "ll"]), i))
        elif r.loc[i, "ll"] <= r.loc[best, "ll"] + float(r.loc[best, "se"] or 0.0):
            ok.append((v.simplicity(), float(r.loc[i, "ll"]), i))
    return variants[sorted(ok)[0][2]]                    # 先比简单程度，一样简单的取 A 段损失最低的


def run_step(ctx, step: str, grids: dict[str, list[Variant]], out_dir: Path, fpl_xg: dict | None = None,
             inputs: dict | None = None) -> dict[str, Variant]:
    """A 段的一步：每个联赛跑一组方案，按一倍标准误规则选，结果和选择记到 out_dir（choices.json 追加）。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    allres, choice = [], {}
    for lg, vs in grids.items():
        preds: dict = {}
        res = run_a(ctx, vs, leagues=(lg,), fpl_xg=fpl_xg, inputs=inputs, preds_out=preds)
        ch = one_se_choice(res, vs, lg, preds)
        best = vs[int(res.reset_index(drop=True)["ll"].idxmin())]
        pr = paired(preds[(lg, ch)], preds[(lg, best)])
        prs = [paired(preds[(lg, v)], preds[(lg, best)]) for v in vs]
        res["vs_best"] = [x.get("diff") for x in prs]
        res["se_vs_best"] = [x.get("se") for x in prs]
        res["one_se"] = res["variant"] == ch.label()
        res["best"] = res["variant"] == best.label()
        allres.append(res)
        choice[lg] = ch
        preds[(lg, ch)].to_csv(out_dir / f"A_{step}_{lg}_choice.csv", index=False)
        log.info("%s %s：最优 %s；一倍标准误选择 %s（比最优差 %.4f，配对标准误 %.4f）", step, lg, best.label(),
                 ch.label(), pr.get("diff", float("nan")), pr.get("se", float("nan")))
    res = pd.concat(allres, ignore_index=True)
    res.to_csv(out_dir / f"A_{step}.csv", index=False)
    p = out_dir / "choices.json"
    js = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    js[step] = {lg: asdict(v) for lg, v in choice.items()}
    p.write_text(json.dumps(js, ensure_ascii=False, indent=1), encoding="utf-8")
    return choice


def run_frozen(ctx, frozen: dict[str, Variant], out_dir: Path, fpl_xg: dict | None = None) -> pd.DataFrame:
    """冻结后的一次性运行：B、C 段的配对判定，保存配置快照、逐场预测和结果。"""
    from engpoly.research.model_vs_pm import accuracy, information, join_model

    out_dir.mkdir(parents=True, exist_ok=True)
    snap = {lg: asdict(v) for lg, v in frozen.items()}
    (out_dir / "frozen_config.json").write_text(json.dumps(snap, ensure_ascii=False, indent=1), encoding="utf-8")
    panel = pd.read_csv(ctx.cfg.data_dir / "research" / "e1" / "panel.csv")
    rows = []
    for lg, v in frozen.items():
        m, upper, pri = _inputs(ctx, lg)
        fx = (fpl_xg or {}).get(lg)
        for seg_name, seg in (("B", SEG_B), ("C", SEG_C)):
            pb = predict_segment(m, lg, seg, Variant(), pri, upper, None)    # 基准 = 现有模型，只有 football-data 的 xG
            pc = predict_segment(m, lg, seg, v, pri, upper, fx)
            pb.to_csv(out_dir / f"{lg}_{seg_name}_base.csv", index=False)
            pc.to_csv(out_dir / f"{lg}_{seg_name}_cand.csv", index=False)
            row = {"league": lg, "segment": seg_name, "variant": v.label(), "n": paired(pc, pb).get("n")}
            for col in ("ll", "ll_1x2", "ll_ou", "ll_der"):
                pr = paired(pc, pb, col)
                row.update({f"{col}_diff": pr.get("diff"), f"{col}_se": pr.get("se"), f"{col}_lo": pr.get("lo"),
                            f"{col}_hi": pr.get("hi")})
            if seg_name == "C":
                for tag, pp in (("cand", pc), ("base", pb)):
                    jj = join_model(panel, {lg: pp})
                    acc = accuracy(jj, "dec")
                    inf = information(jj, "dec")
                    if len(acc):
                        row[f"{tag}_minus_pm"] = float(acc["model_minus_pm"].iloc[0])
                    if len(inf):
                        row[f"{tag}_b_dev"] = float(inf["b_model_dev"].iloc[0])
                        row[f"{tag}_b_dev_se"] = float(inf["se_model_dev"].iloc[0])
            rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "frozen_results.csv", index=False)
    return res
