"""评估指标：RPS、对数损失、Brier、校准表、CLV。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rps(probs: np.ndarray, outcome_idx: np.ndarray) -> np.ndarray:
    """有序三分类（主胜 / 平 / 客胜）的 Ranked Probability Score，越小越好。"""
    probs = np.asarray(probs, float)
    o = np.zeros_like(probs)
    o[np.arange(len(probs)), np.asarray(outcome_idx)] = 1.0
    cp, co = np.cumsum(probs, 1)[:, :-1], np.cumsum(o, 1)[:, :-1]
    return np.sum((cp - co) ** 2, axis=1) / (probs.shape[1] - 1)


def log_loss(probs: np.ndarray, outcome_idx: np.ndarray) -> np.ndarray:
    probs = np.clip(np.asarray(probs, float), 1e-12, 1.0)
    return -np.log(probs[np.arange(len(probs)), np.asarray(outcome_idx)])


def brier_binary(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (np.asarray(p, float) - np.asarray(y, float)) ** 2


def calibration_table(p: np.ndarray, y: np.ndarray, bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"p": p, "y": y})
    df["bin"] = pd.cut(df.p, np.linspace(0, 1, bins + 1), include_lowest=True)
    t = df.groupby("bin", observed=True).agg(n=("y", "size"), mean_p=("p", "mean"), freq=("y", "mean"))
    return t.reset_index()


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    t = calibration_table(p, y, bins)
    return float(np.sum(t.n * np.abs(t.mean_p - t.freq)) / t.n.sum())


def clv(price_taken: np.ndarray, closing_fair: np.ndarray) -> np.ndarray:
    """收盘线价值：收盘时的公允概率 − 成交价。长期为正是策略有效的最好信号。"""
    return np.asarray(closing_fair, float) - np.asarray(price_taken, float)


def outcome_index(hg, ag) -> np.ndarray:
    hg, ag = np.asarray(hg), np.asarray(ag)
    return np.where(hg > ag, 0, np.where(hg == ag, 1, 2))
