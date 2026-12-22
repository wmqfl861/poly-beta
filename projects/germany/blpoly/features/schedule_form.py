"""调整层③：休息天数（赛程密度）与球队状态残差。两者默认幅度很小，需回测后才放大。"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ..model.dixon_coles import DCModel
from ..model.ensemble import Adjustment


def rest_days(team: str, kickoff: pd.Timestamp, all_matches: pd.DataFrame) -> float | None:
    """距本队上一场正式比赛的天数。all_matches 可包含联赛、杯赛、欧战（需 date/home/away）。"""
    d = pd.to_datetime(all_matches["date"])
    prev = d[((all_matches["home"] == team) | (all_matches["away"] == team)) & (d < pd.Timestamp(kickoff))]
    if prev.empty:
        return None
    return float((pd.Timestamp(kickoff) - prev.max()).total_seconds() / 86400.0)


def rest_adjustments(side: str, team: str, days: float | None, threshold: float = 3.5, pct: float = 0.015) -> list[Adjustment]:
    """间隔不超过 threshold 天：本队进球 −pct、对手进球 +pct（初值，待校准）。"""
    if days is None or days > threshold or pct <= 0:
        return []
    other = "away" if side == "home" else "home"
    why = f"{team} 距上一场仅 {days:.1f} 天"
    return [Adjustment(side, math.log(1 - pct), "schedule", why), Adjustment(other, math.log(1 + pct), "schedule", why)]


def form_adjustments(
    side: str,
    team: str,
    model: DCModel,
    history: pd.DataFrame,
    ref_date: pd.Timestamp,
    n: int = 6,
    shrink: float = 0.0,
    cap: float = 0.05,
) -> list[Adjustment]:
    """最近 n 场 xG（无 xG 用进球）相对模型预期的偏离，乘以 shrink 后计入。shrink=0 即关闭。"""
    if shrink <= 0:
        return []
    df = history[pd.to_datetime(history["date"]) < pd.Timestamp(ref_date)]
    df = df[(df["home"] == team) | (df["away"] == team)].sort_values("date").tail(n)
    df = df[df["home"].map(model.has_team) & df["away"].map(model.has_team)]
    if len(df) < 3:
        return []
    f_obs = f_exp = a_obs = a_exp = 0.0
    for _, r in df.iterrows():
        lh, la = model.lambdas(r["home"], r["away"])
        hx = r["hxg"] if "hxg" in r and pd.notna(r.get("hxg")) else r["hg"]
        ax = r["axg"] if "axg" in r and pd.notna(r.get("axg")) else r["ag"]
        if r["home"] == team:
            f_obs, f_exp, a_obs, a_exp = f_obs + hx, f_exp + lh, a_obs + ax, a_exp + la
        else:
            f_obs, f_exp, a_obs, a_exp = f_obs + ax, f_exp + la, a_obs + hx, a_exp + lh
    lo, hi = math.log(1 - cap), math.log(1 + cap)
    att = float(np.clip(shrink * math.log(max(f_obs, 0.1) / max(f_exp, 0.1)), lo, hi))
    dfn = float(np.clip(shrink * math.log(max(a_obs, 0.1) / max(a_exp, 0.1)), lo, hi))
    other = "away" if side == "home" else "home"
    return [
        Adjustment(side, att, "form", f"{team} 近 {len(df)} 场进攻表现 {f_obs:.1f} vs 预期 {f_exp:.1f}"),
        Adjustment(other, dfn, "form", f"{team} 近 {len(df)} 场防守表现 {a_obs:.1f} vs 预期 {a_exp:.1f}"),
    ]
