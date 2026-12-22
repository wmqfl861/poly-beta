"""球员状态收缩与赛程密度。"""
from __future__ import annotations

import math
from datetime import datetime

import pandas as pd


def shrink_rate(season_rate: float, recent_rate: float | None, recent_minutes: float, k_minutes: float = 900.0) -> float:
    """近期每 90 分钟产出向赛季值收缩：权重 = 近期分钟 / (近期分钟 + k)。"""
    if recent_rate is None or recent_minutes <= 0:
        return season_rate
    w = recent_minutes / (recent_minutes + k_minutes)
    return season_rate + w * (recent_rate - season_rate)


def rest_days(last_match: datetime | pd.Timestamp | None, kickoff: datetime | pd.Timestamp) -> float | None:
    if last_match is None or (isinstance(last_match, float) and math.isnan(last_match)):
        return None
    return (pd.Timestamp(kickoff) - pd.Timestamp(last_match)).total_seconds() / 86400.0


def rest_adjustment(days_home: float | None, days_away: float | None, cfg: dict) -> tuple[float, float, list[str]]:
    """返回 (主队 λ 的 log 调整, 客队 λ 的 log 调整, 说明)。

    休息不足阈值的一方：本队进攻 short_rest_attack，对手进攻 short_rest_opp_attack。
    """
    th = float(cfg.get("rest_days_threshold", 4))
    att = float(cfg.get("short_rest_attack", -0.03))
    opp = float(cfg.get("short_rest_opp_attack", 0.02))
    dh = da = 0.0
    notes: list[str] = []
    if days_home is not None and days_home < th:
        dh += math.log(1 + att)
        da += math.log(1 + opp)
        notes.append(f"主队只休息 {days_home:.1f} 天")
    if days_away is not None and days_away < th:
        da += math.log(1 + att)
        dh += math.log(1 + opp)
        notes.append(f"客队只休息 {days_away:.1f} 天")
    return dh, da, notes
