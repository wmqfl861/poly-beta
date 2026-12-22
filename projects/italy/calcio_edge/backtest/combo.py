"""模型 × Polymarket 融合定价（Benter 1994 的做法）。

问题（2026-12 回测）：把模型价当真实概率、和 Polymarket 卖价比，意甲大幅亏损——模型和 PM 意见不一致的时候，
大多数是模型错了。正确的问题不是“模型说便宜吗”，而是“模型说便宜的时候，历史上 PM 真的便宜吗”。

做法：对每个（联赛, 盘口类型），用已经结束的 Polymarket 盘口拟合
    P(YES) = σ( c + a·logit(PM 中间价) + b·[logit(模型价) − logit(PM 中间价)] )
  b = 0：模型和 PM 的分歧不含信息（等于只信 PM，不会有下注）；b = 1 且 a = 1：完全信模型。
  先验 c≈0、a≈1、b≈0（默认相信市场，数据证明模型有用才给权重），岭回归式收缩，样本少时自动保守。
只用比 Polymarket 自己的价格，不用任何博彩公司赔率。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

KIND = {"home_win": "1x2", "draw": "1x2", "away_win": "1x2", "btts": "btts", "total": "total", "spread": "spread",
        "team_total": "team_total"}
PRIOR_MEAN = (0.0, 1.0, 0.0)   # c, a, b
PRIOR_SD = 0.3
MIN_ROWS = 60
SETTLE_LAG = pd.Timedelta(hours=3)  # 开球后多久算“已经知道结果”


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_logit(X: np.ndarray, y: np.ndarray, prior_mean=PRIOR_MEAN, prior_sd=PRIOR_SD) -> tuple[np.ndarray, np.ndarray]:
    """带高斯先验的逻辑回归（MAP）。X 不含常数列。返回 (系数, 近似标准误)。"""
    X = np.column_stack([np.ones(len(y)), np.asarray(X, float).reshape(len(y), -1)])
    y = np.asarray(y, float)
    m0 = np.asarray(prior_mean, float)
    s0 = np.broadcast_to(np.asarray(prior_sd, float), m0.shape)

    def f(b):
        z = X @ b
        ll = np.sum(y * z - np.logaddexp(0, z)) - 0.5 * np.sum(((b - m0) / s0) ** 2)
        g = X.T @ (y - 1 / (1 + np.exp(-z))) - (b - m0) / s0**2
        return -ll, -g

    b = minimize(f, m0.copy(), jac=True, method="BFGS").x
    p = 1 / (1 + np.exp(-(X @ b)))
    H = (X * (p * (1 - p))[:, None]).T @ X + np.diag(1 / s0**2)
    try:
        se = np.sqrt(np.diag(np.linalg.inv(H)))
    except np.linalg.LinAlgError:
        se = np.full(len(b), np.nan)
    return b, se


def fit_coef(mid, model, y, prior_sd: float = PRIOR_SD) -> dict:
    lm, lq = logit(model), logit(mid)
    b, se = fit_logit(np.column_stack([lq, lm - lq]), np.asarray(y, float), PRIOR_MEAN, prior_sd)
    return {"c": float(b[0]), "a": float(b[1]), "b": float(b[2]), "b_se": float(se[2]), "n": int(len(y))}


def combo_prob(coef: dict, mid, model):
    lq = logit(mid)
    z = coef["c"] + coef["a"] * lq + coef["b"] * (logit(model) - lq)
    return 1 / (1 + np.exp(-z))


def fit_table(rows: pd.DataFrame, prior_sd: float = PRIOR_SD, min_rows: int = MIN_ROWS) -> dict:
    """rows：YES 一侧的历史盘口，列 联赛、类型、中间价、公允价（模型）、YES结果。返回 {联赛: {类型: 系数}}。"""
    out: dict = {}
    r = rows.dropna(subset=["中间价", "公允价", "YES结果"])
    r = r[(r["中间价"] > 0.02) & (r["中间价"] < 0.98) & r["YES结果"].isin([0.0, 1.0])]
    for (lg, kind), g in r.groupby(["联赛", "类型"]):
        if len(g) >= min_rows:
            out.setdefault(lg, {})[kind] = fit_coef(g["中间价"], g["公允价"], g["YES结果"], prior_sd)
    return out


def tables_by_day(rows: pd.DataFrame, days, prior_sd: float = PRIOR_SD, min_rows: int = MIN_ROWS) -> dict:
    """每个决策日只用当天之前已经结束的盘口拟合（滚动、不偷看）。"""
    ko = pd.to_datetime(rows["开球"])
    out, last_n, last = {}, -1, {}
    for day in sorted(days):
        past = rows[ko < pd.Timestamp(day) - SETTLE_LAG]
        if len(past) != last_n:  # 新增了已结束的盘口才重拟合
            last, last_n = fit_table(past, prior_sd, min_rows), len(past)
        out[pd.Timestamp(day)] = last
    return out


def pick(combo: dict | None, league: str, kind: str, hours_to_ko: float | None) -> dict | None:
    """combo = {开赛前小时数(字符串): {联赛: {类型: 系数}}}；选离当前最近的那个时点的系数。"""
    if not combo:
        return None
    hs = sorted(combo, key=lambda h: abs(float(h) - (hours_to_ko if hours_to_ko is not None else float(h))))
    for h in hs:
        c = (combo.get(h) or {}).get(league, {}).get(kind)
        if c:
            return c
    return None


def save(combo: dict, path: str | Path, meta: dict | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps({"combo": combo, **(meta or {})}, ensure_ascii=False, indent=2), "utf-8")
    tmp.replace(p)


def load(path: str | Path) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text("utf-8")).get("combo")
    except ValueError:
        return None
