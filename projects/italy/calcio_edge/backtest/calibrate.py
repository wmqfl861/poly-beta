"""模型后处理参数的滚动校准：强弱拉伸 β、总进球收缩 k、平局膨胀 θ（按联赛）。

问题（2026-12 诊断）：
  - 模型把强弱差压扁了：意甲 2026/27 模型给热门 0.60，实际赢 0.70；意乙两个赛季热门都被低估 7–10 个点。
  - 总进球的分散度偏大（k < 1 更准），平局膨胀 θ 的生产默认值是很久以前拟合的。
做法：每周用“此前全部滚动预测”在网格上选 (β, k, θ)，目标 = 胜平负 + 大小 2.5 + 双方进球 的对数损失之和。
只用过去的数据，回测和实盘一致。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

from ..model.scoreline import TILT_TERMS, tilt_features

BETAS = (-0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
KS = (0.4, 0.6, 0.8, 1.0, 1.2)
THETAS = (-0.02, 0.0, 0.02, 0.04, 0.06)
MIN_MATCHES = 150
TILT_MIN = 300        # 比分形状修正至少要多少场（按联赛）
TILT_EVERY_WEEKS = 4  # 比分形状修正每 4 周重估一次（其间沿用）
TILT_SD = 0.3
_N = 11


def fast_matrices(lam, mu, rho, theta=0.0) -> np.ndarray:
    """向量化比分矩阵 (n, 11, 11)：独立泊松 + DC 修正 + 平局膨胀，和 scoreline.score_matrix 一致。"""
    lam, mu, rho = (np.asarray(x, float) for x in (lam, mu, rho))
    theta = np.broadcast_to(np.asarray(theta, float), lam.shape)
    k = np.arange(_N)
    P = poisson.pmf(k[None, :], lam[:, None])[:, :, None] * poisson.pmf(k[None, :], mu[:, None])[:, None, :]
    lo, hi = np.maximum(-1 / lam, -1 / mu), np.minimum(1 / (lam * mu), 1.0)
    r = np.clip(rho, lo + 1e-9, hi - 1e-9)
    P[:, 0, 0] *= 1 - lam * mu * r
    P[:, 0, 1] *= 1 + lam * r
    P[:, 1, 0] *= 1 + mu * r
    P[:, 1, 1] *= 1 - r
    P = np.clip(P, 0, None)
    P /= P.sum(axis=(1, 2), keepdims=True)
    d = np.einsum("nii->ni", P).copy()
    pdr = d.sum(1)
    th = np.clip(theta, -pdr / (1 - pdr) + 1e-9, 0.5)
    P = (1 - th)[:, None, None] * P
    idx = np.arange(_N)
    P[:, idx, idx] += (th / pdr)[:, None] * d
    return P


def fit_tilt(P: np.ndarray, hg, ag, sd: float = TILT_SD) -> dict:
    """比分形状修正系数：按实际比分的似然估（高斯先验，往 0 收缩）。P：修正前的比分矩阵 (n, N, N)。"""
    hg = np.minimum(np.asarray(hg, int), P.shape[-1] - 1)
    ag = np.minimum(np.asarray(ag, int), P.shape[-1] - 1)
    F = tilt_features(P)
    n = np.arange(len(hg))
    Fo, lP = F[n, hg, ag], np.log(np.clip(P[n, hg, ag], 1e-12, None))

    def f(c):
        W = P * np.exp(F @ c)
        Z = W.sum((1, 2))
        Q = W / Z[:, None, None]
        ll = np.sum(lP + Fo @ c - np.log(Z)) - 0.5 * np.sum((c / sd) ** 2)
        g = Fo.sum(0) - np.einsum("nij,nijk->k", Q, F) - c / sd**2
        return -ll, -g

    c = minimize(f, np.zeros(len(TILT_TERMS)), jac=True, method="L-BFGS-B").x
    return dict(zip(TILT_TERMS, (float(x) for x in c)))


def fast_probs(lam, mu, rho, theta=0.0):
    """向量化比分矩阵（独立泊松 + DC 修正 + 平局膨胀，和 scoreline.score_matrix 一致）→ 主胜、平、客胜、大 2.5、双方进球。"""
    lam, mu, rho = (np.asarray(x, float) for x in (lam, mu, rho))
    theta = np.broadcast_to(np.asarray(theta, float), lam.shape)
    k = np.arange(_N)
    P = poisson.pmf(k[None, :], lam[:, None])[:, :, None] * poisson.pmf(k[None, :], mu[:, None])[:, None, :]
    lo, hi = np.maximum(-1 / lam, -1 / mu), np.minimum(1 / (lam * mu), 1.0)
    r = np.clip(rho, lo + 1e-9, hi - 1e-9)
    P[:, 0, 0] *= 1 - lam * mu * r
    P[:, 0, 1] *= 1 + lam * r
    P[:, 1, 0] *= 1 + mu * r
    P[:, 1, 1] *= 1 - r
    P = np.clip(P, 0, None)
    P /= P.sum(axis=(1, 2), keepdims=True)
    d = np.einsum("nii->ni", P).copy()
    pdr = d.sum(1)
    th = np.clip(theta, -pdr / (1 - pdr) + 1e-9, 0.5)
    P = (1 - th)[:, None, None] * P
    idx = np.arange(_N)
    P[:, idx, idx] += (th / pdr)[:, None] * d
    i, j = np.meshgrid(idx, idx, indexing="ij")
    return ((P * (i > j)).sum((1, 2)), np.einsum("nii->n", P), (P * (i < j)).sum((1, 2)),
            (P * ((i + j) > 2.5)).sum((1, 2)), (P * ((i > 0) & (j > 0))).sum((1, 2)))


def stretch_arr(lam, mu, beta):
    t, r = lam + mu, (lam / mu) ** (1.0 + beta)
    return t * r / (1 + r), t / (1 + r)


def shrink_arr(lam, mu, tbar, k):
    t = lam + mu
    f = np.exp(np.log(tbar) + k * (np.log(t) - np.log(tbar))) / t
    return lam * f, mu * f


def _loss(pred: pd.DataFrame, beta, k, theta) -> np.ndarray:
    lam, mu = stretch_arr(pred["lam"].to_numpy(), pred["mu"].to_numpy(), beta)
    lam, mu = shrink_arr(lam, mu, pred["t_bar"].to_numpy(), k)
    ph, pdw, pa, po, pb = fast_probs(lam, mu, pred["rho"].to_numpy(), theta)
    hg, ag = pred["hg"].to_numpy(), pred["ag"].to_numpy()
    P3 = np.stack([ph, pdw, pa], 1)
    y = np.select([hg > ag, hg == ag], [0, 1], 2)
    l1 = -np.log(np.clip(P3[np.arange(len(y)), y], 1e-12, None))
    lo = -np.where(hg + ag > 2.5, np.log(po), np.log(1 - po))
    lb = -np.where((hg > 0) & (ag > 0), np.log(pb), np.log(1 - pb))
    return l1 + lo + lb


def wf_calibration(pred: pd.DataFrame, betas=BETAS, ks=KS, thetas=THETAS, min_matches: int = MIN_MATCHES,
                   tilt: bool = True) -> pd.DataFrame:
    """输入 walk_forward_predict 的输出（含 lam、mu、rho、t_bar、hg、ag）。
    返回每个联赛每周（周一起）选出的参数：只用该周之前已结束的比赛的预测。
    tilt=True 时再估比分形状修正（c00、cd、cdc、c1），用的是各场当时的 β / k / θ 之后的比分矩阵。"""
    table = _wf_bkt(pred, betas, ks, thetas, min_matches)
    if tilt and not table.empty:
        table = _wf_tilt(pred, table)
    return table


def _stage1_matrices(pred: pd.DataFrame, table: pd.DataFrame) -> np.ndarray:
    """每场比赛按它那一周的 (β, k, θ) 算出比分矩阵（还没加比分形状修正）。"""
    p = pred[["date", "league"]].copy()
    p["week_start"] = p["date"].dt.to_period("W-SUN").dt.start_time.dt.normalize()
    p = p.merge(table[["league", "week_start", "beta", "k", "theta"]], on=["league", "week_start"], how="left")
    b, k, t = (p[c].fillna(v).to_numpy() for c, v in (("beta", 0.0), ("k", 1.0), ("theta", 0.0)))
    lam, mu = stretch_arr(pred["lam"].to_numpy(), pred["mu"].to_numpy(), b)
    lam, mu = shrink_arr(lam, mu, pred["t_bar"].to_numpy(), k)
    return fast_matrices(lam, mu, pred["rho"].to_numpy(), t)


def _wf_tilt(pred: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    pred = pred.dropna(subset=["t_bar"]).sort_values("date", kind="stable").reset_index(drop=True)
    P = _stage1_matrices(pred, table)
    hg, ag = pred["hg"].to_numpy(), pred["ag"].to_numpy()
    table = table.sort_values(["league", "week_start"]).reset_index(drop=True).copy()
    for c in TILT_TERMS:
        table[c] = 0.0
    for lg, g in table.groupby("league"):
        m_lg = (pred["league"] == lg).to_numpy()
        cur, last_fit = {c: 0.0 for c in TILT_TERMS}, None
        for idx, r in g.iterrows():
            ws = r["week_start"]
            if last_fit is None or (ws - last_fit).days >= 7 * TILT_EVERY_WEEKS:
                tr = m_lg & (pred["date"] < ws).to_numpy()
                if tr.sum() >= TILT_MIN:
                    cur, last_fit = fit_tilt(P[tr], hg[tr], ag[tr]), ws
            for c in TILT_TERMS:
                table.at[idx, c] = cur[c]
    return table


def _wf_bkt(pred: pd.DataFrame, betas, ks, thetas, min_matches) -> pd.DataFrame:
    pred = pred.dropna(subset=["t_bar"]).sort_values("date").reset_index(drop=True)
    combos = [(b, k, t) for b in betas for k in ks for t in thetas]
    L = np.column_stack([_loss(pred, *c) for c in combos])
    week = pred["date"].dt.to_period("W-SUN")
    rows = []
    for lg in sorted(pred["league"].unique()):
        m = (pred["league"] == lg).to_numpy()
        cum, cnt = np.zeros(len(combos)), 0
        by_week = {wk: np.where(m & (week == wk).to_numpy())[0] for wk in sorted(week[m].unique())}
        weeks = sorted(by_week)
        if not weeks:
            continue
        # 选完本周参数后再把本周比赛加进累计（下一周才用得到）
        all_weeks = pd.period_range(weeks[0], weeks[-1] + 1, freq="W-SUN")
        for wk in all_weeks:
            if cnt >= min_matches:
                b, k, t = combos[int(np.argmin(cum / cnt))]
                rows.append({"league": lg, "week_start": wk.start_time.normalize(), "beta": b, "k": k, "theta": t, "n": cnt})
            idx = by_week.get(wk)
            if idx is not None and len(idx):
                cum += L[idx].sum(0)
                cnt += len(idx)
    return pd.DataFrame(rows)


def params_on(table: pd.DataFrame, day, league: str) -> dict | None:
    """某天可用的参数（周一起算，本周参数只用了上周日及以前的比赛）。"""
    if table is None or table.empty:
        return None
    t = table[(table["league"] == league) & (table["week_start"] <= pd.Timestamp(day))]
    if t.empty:
        return None
    r = t.iloc[-1]
    out = {"beta": float(r["beta"]), "k": float(r["k"]), "theta": float(r["theta"]), "n": int(r["n"]),
           "week_start": str(pd.Timestamp(r["week_start"]).date())}
    if all(c in r for c in TILT_TERMS):
        out["tilt"] = {c: float(r[c]) for c in TILT_TERMS}
    return out


def latest(table: pd.DataFrame) -> dict:
    return {lg: params_on(table, table["week_start"].max(), lg) for lg in sorted(table["league"].unique())}


def save(params: dict, path: str | Path, meta: dict | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"params": params, **(meta or {})}, ensure_ascii=False, indent=2), "utf-8")
    tmp.replace(p)


def load(path: str | Path) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text("utf-8")).get("params")
    except ValueError:
        return None
