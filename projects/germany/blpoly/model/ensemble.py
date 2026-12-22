"""λ 融合与调整：模型 λ ⊕ 市场 λ，再叠加伤停/红黄牌/赛程/新闻等有上限的修正。"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .markets import MarketSpec, price
from .score_matrix import score_matrix


@dataclass
class Adjustment:
    """对某一方进球期望 λ 的对数乘性修正。side='home' 表示修正主队的 λ（主队进球）。"""

    side: str
    log_mult: float
    source: str
    reason: str
    asof: pd.Timestamp | None = None
    meta: dict = field(default_factory=dict)

    def pct(self) -> float:
        return math.exp(self.log_mult) - 1.0


def blend_lambdas(
    model: tuple[float, float], market: tuple[float, float] | None, w_model: float
) -> tuple[float, float]:
    """对数线性融合：log λ = w·log λ_模型 + (1−w)·log λ_市场。没有市场数据时直接用模型。"""
    if market is None:
        return model
    w = float(np.clip(w_model, 0.0, 1.0))
    return tuple(float(math.exp(w * math.log(a) + (1 - w) * math.log(b))) for a, b in zip(model, market))  # type: ignore[return-value]


def apply_adjustments(
    lam_h: float, lam_a: float, adjustments: list[Adjustment], cap: float = 0.30
) -> tuple[float, float, pd.DataFrame]:
    """把所有修正按方向累加（对数尺度），每一方总修正限制在 ±cap 以内。"""
    tot = {"home": 0.0, "away": 0.0}
    rows = []
    for adj in adjustments:
        if adj.side not in tot:
            raise ValueError(f"side 必须是 home/away: {adj.side}")
        tot[adj.side] += adj.log_mult
        rows.append({"side": adj.side, "source": adj.source, "reason": adj.reason, "pct": adj.pct()})
    lo, hi = math.log(1 - cap), math.log(1 + cap)
    th = float(np.clip(tot["home"], lo, hi))
    ta = float(np.clip(tot["away"], lo, hi))
    table = pd.DataFrame(rows, columns=["side", "source", "reason", "pct"])
    return lam_h * math.exp(th), lam_a * math.exp(ta), table


def probability_std(
    lam_h: float,
    lam_a: float,
    cov_log: np.ndarray,
    rho: float,
    specs: list[MarketSpec],
    n: int = 200,
    seed: int = 0,
    max_goals: int = 10,
) -> dict[str, float]:
    """按 log λ 的协方差蒙特卡洛抽样，估计每个盘口概率的标准误（模型参数不确定性）。"""
    if cov_log is None or not np.any(cov_log):
        return {s.key(): 0.0 for s in specs}
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal([math.log(lam_h), math.log(lam_a)], cov_log, size=n)
    out = {s.key(): [] for s in specs}
    for lh, la in np.exp(draws):
        m = score_matrix(float(lh), float(la), rho, max_goals)
        for s in specs:
            out[s.key()].append(price(m, s)["p_win"])
    return {k: float(np.std(v)) for k, v in out.items()}
