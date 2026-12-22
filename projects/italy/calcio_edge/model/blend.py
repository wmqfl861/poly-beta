"""模型与市场的融合。

log λ_final = log λ_market + w · (log λ_model − log λ_market) + Δ_news_fresh

w 由历史数据学出（通常很小，市场很有效）；Δ_news_fresh 只包含“市场快照之后”才出现的
信息（如刚公布的首发），避免把市场已经消化的消息重复计算。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .scoreline import score_matrix


def blend_rates(
    model_rates: tuple[float, float],
    market_rates: tuple[float, float] | None,
    w_model: float = 0.25,
    news_dlog: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float]:
    lm = np.log(np.asarray(model_rates, float))
    if market_rates is None:
        out = lm + np.asarray(news_dlog, float)
    else:
        lk = np.log(np.asarray(market_rates, float))
        out = lk + w_model * (lm - lk) + np.asarray(news_dlog, float)
    lam, mu = np.exp(out)
    return float(lam), float(mu)


def fit_blend_weight(
    frame: pd.DataFrame,
    grid: np.ndarray | None = None,
    rho: float = -0.05,
) -> tuple[float, pd.DataFrame]:
    """用历史比分的对数似然选 w。

    frame 需要列：lam_model, mu_model, lam_mkt, mu_mkt, hg, ag。
    """
    grid = np.linspace(0.0, 1.0, 21) if grid is None else grid
    rows = []
    for w in grid:
        ll = 0.0
        for r in frame.itertuples(index=False):
            lam, mu = blend_rates((r.lam_model, r.mu_model), (r.lam_mkt, r.mu_mkt), w)
            P = score_matrix(lam, mu, rho, max_goals=12)
            i, j = min(int(r.hg), 12), min(int(r.ag), 12)
            ll += np.log(max(P[i, j], 1e-12))
        rows.append({"w_model": float(w), "loglik": ll})
    res = pd.DataFrame(rows)
    return float(res.loc[res.loglik.idxmax(), "w_model"]), res


def shrink_totals(lam: float, mu: float, t_bar: float | None, k: float | None) -> tuple[float, float]:
    """把模型的总进球 λ+μ 在对数尺度上向联赛均值收缩：log T' = log T̄ + k·(log T − log T̄)，主客比例不变。

    回测发现模型的大小球预测比实际分散得多（说 37% 的场次实际 47% 打出大球），k < 1 把它拉回来；
    k 在校准期按大 2.5 的对数损失拟合，k = 1 等于不收缩。
    """
    if k is None or t_bar is None or not (t_bar > 0) or k == 1.0:
        return lam, mu
    t = lam + mu
    f = float(np.exp(np.log(t_bar) + k * (np.log(t) - np.log(t_bar)))) / t
    return lam * f, mu * f
