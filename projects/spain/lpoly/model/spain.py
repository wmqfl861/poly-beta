"""西班牙联赛专项的模型部件（2026-12 针对西甲、西乙的数据重新检验后保留的部分）。

1. 比分形状校正（btts_tilt，见 score_matrix.btts_shape）：
   在主胜 / 平 / 客胜三类里各自提高“双方都进球”比分的概率，胜平负不变。θ 按联赛、只用本模型过去的
   样本外预测估计（滚动回测得到的 λ），时间衰减加权，每次拟合重估。
2. 射门 → 进球的转化率主客队分开（shot_models.combine_models 的 split_conversion）。

检验过但没有保留的（样本外没有稳定改善，见 README 第 6 节）：客场距离、海岛（加那利、巴利阿里、休达）、
海拔、同城德比、休息天数、欧战 / 国王杯周中比赛、开球时间、天气（高温、低温、降雨、大风）、主场上座人数、
各队自己的主场优势、升降级球队带着上季评分、往季比赛打折、联赛进球水平的快速校正。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .score_matrix import btts_shape_many, score_matrices

COVID_NO_FANS = (pd.Timestamp("2020-06-01"), pd.Timestamp("2021-06-30"))   # 空场比赛：主场优势和比赛形态都不一样，不用来估计


def fit_btts_tilt(lh, la, rho, draw_infl, hg, ag, weights, ridge: float = 0.5, max_goals: int = 10) -> float:
    """在给定的比分矩阵上，按加权对数似然估计形状参数 θ（带 L2 收缩，向 0 收缩）。"""
    M = score_matrices(lh, la, rho, draw_infl, max_goals)
    g = max_goals + 1
    hg = np.minimum(np.asarray(hg).astype(int), g - 1)
    ag = np.minimum(np.asarray(ag).astype(int), g - 1)
    w = np.asarray(weights, float)
    idx = np.arange(len(M))

    def nll(x):
        Mt = btts_shape_many(M, x[0])
        return -(w * np.log(np.clip(Mt[idx, hg, ag], 1e-300, None))).sum() + ridge * x[0] ** 2

    r = minimize(nll, np.zeros(1), method="L-BFGS-B", bounds=[(-1.0, 1.0)])
    return float(r.x[0])


def _weights(dates: pd.Series, ref: pd.Timestamp, half_life: float) -> np.ndarray:
    age = (ref - dates).dt.total_seconds().to_numpy() / 86400.0
    w = np.power(0.5, age / half_life)
    covid = ((dates >= COVID_NO_FANS[0]) & (dates <= COVID_NO_FANS[1])).to_numpy()
    return np.where(covid, 0.0, w)


def tilt_from_preds(preds: pd.DataFrame, ref, half_life: float = 365, window_days: float = 1100,
                    ridge: float = 0.5, min_matches: int = 300) -> float | None:
    """preds：样本外预测（date, lh, la, rho, draw_infl, hg, ag）。返回 ref 之前数据估计的 θ；数据不够返回 None。"""
    ref = pd.Timestamp(ref)
    d = preds[(preds["date"] < ref) & (preds["date"] >= ref - pd.Timedelta(days=window_days))].dropna(subset=["hg", "ag"])
    w = _weights(d["date"], ref, half_life)
    if (w > 0).sum() < min_matches:
        return None
    di = d["draw_infl"] if "draw_infl" in d else d.get("di", 0.0)
    return fit_btts_tilt(d["lh"], d["la"], d["rho"], di, d["hg"], d["ag"], w, ridge)


def rolling_tilt(preds: pd.DataFrame, half_life: float = 365, window_days: float = 1100, ridge: float = 0.5,
                 min_matches: int = 300) -> pd.Series:
    """回测用：每个月初只用之前的样本外预测估计 θ，用于当月的比赛（按联赛分别做）。数据不够的月份 θ = 0。"""
    out = pd.Series(0.0, index=preds.index)
    for div, X in preds.groupby("div") if "div" in preds else [(None, preds)]:
        months = pd.date_range(X["date"].min().normalize() - pd.offsets.MonthBegin(1),
                               X["date"].max() + pd.offsets.MonthBegin(1), freq="MS")
        for m0, m1 in zip(months[:-1], months[1:]):
            sel = (X["date"] >= m0) & (X["date"] < m1)
            if not sel.any():
                continue
            th = tilt_from_preds(X, m0, half_life, window_days, ridge, min_matches)
            out.loc[X.index[sel.to_numpy()]] = th or 0.0
    return out
