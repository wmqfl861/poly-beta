"""调整层②：红黄牌。

1. 累计黄牌停赛：德甲/德乙第 5、10（及此后每 5）张黄牌停赛 1 场；两黄变红停 1 场；
   直红由 DFB 体育法庭判，默认按最少 1 场处理，并以 DFB 停赛公告覆盖。
2. 比赛内红牌风险：只用球队红牌率相对联赛均值的偏离修正 λ（量级约 1%）。
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..model.ensemble import Adjustment


@dataclass
class CardEvent:
    date: pd.Timestamp
    team: str
    player: str
    card: str  # 'Y' 黄牌, 'YR' 两黄变红, 'R' 直红


@dataclass
class Suspension:
    player: str
    team: str
    matches_left: int
    reason: str
    source: str = "黄牌累计推算"


def compute_suspensions(
    events: list[CardEvent],
    team_match_dates: dict[str, list[pd.Timestamp]],
    as_of: pd.Timestamp,
    threshold: int = 5,
    yr_ban: int = 1,
    red_ban: int = 1,
    yr_first_yellow_counts: bool = False,
) -> tuple[list[Suspension], pd.DataFrame]:
    """根据本赛季联赛的牌面事件，推算 as_of 那场比赛的停赛名单和「停赛边缘」名单。

    team_match_dates: 每队本赛季的联赛比赛日期（含已赛与未赛），用来判断停赛是否已服完。
    yr_first_yellow_counts: 两黄变红那场的第一张黄牌是否计入累计（按 DFB 惯例默认不计，可配置）。
    """
    as_of = pd.Timestamp(as_of)
    by_player: dict[tuple[str, str], list[CardEvent]] = defaultdict(list)
    for e in events:
        by_player[(e.team, e.player)].append(e)

    suspended: list[Suspension] = []
    risk_rows = []
    for (team, player), evs in by_player.items():
        evs = sorted(evs, key=lambda e: pd.Timestamp(e.date))
        dates = sorted(pd.Timestamp(d) for d in team_match_dates.get(team, []))
        yellows = 0
        bans: list[tuple[pd.Timestamp, int, str]] = []
        by_date: dict[pd.Timestamp, list[str]] = defaultdict(list)
        for e in evs:
            by_date[pd.Timestamp(e.date).normalize()].append(e.card)
        for d in sorted(by_date):
            if d >= as_of.normalize():
                continue
            cards = by_date[d]
            if "YR" in cards:
                bans.append((d, yr_ban, "两黄变红"))
                if yr_first_yellow_counts:
                    yellows += 1
            if "R" in cards:
                bans.append((d, red_ban, "直接红牌"))
            for c in cards:
                if c == "Y" and "YR" not in cards:
                    yellows += 1
                    if yellows % threshold == 0:
                        bans.append((d, 1, f"第 {yellows} 张黄牌"))
        for d, length, reason in bans:
            served = sum(1 for md in dates if d.normalize() < md.normalize() < as_of.normalize())
            if served < length:
                suspended.append(Suspension(player, team, length - served, reason))
        if yellows % threshold == threshold - 1:
            risk_rows.append({"team": team, "player": player, "yellows": yellows})
    return suspended, pd.DataFrame(risk_rows, columns=["team", "player", "yellows"])


def team_red_rate(
    history: pd.DataFrame, team: str, ref_date: pd.Timestamp, half_life_days: float = 365.0, prior_matches: float = 20.0
) -> tuple[float, float]:
    """球队每场吃红牌的概率（时间加权 + 向联赛均值收缩）。history 需含 date/home/away/hr/ar。"""
    df = history[(pd.to_datetime(history["date"]) < pd.Timestamp(ref_date))].dropna(subset=["hr", "ar"])
    if df.empty:
        return 0.06, 0.06
    age = (pd.Timestamp(ref_date) - pd.to_datetime(df["date"])).dt.days.to_numpy()
    w = np.power(0.5, age / half_life_days)
    league_rate = float((w * (np.minimum(df["hr"], 1) + np.minimum(df["ar"], 1))).sum() / (2 * w.sum()))
    is_h = (df["home"] == team).to_numpy()
    is_a = (df["away"] == team).to_numpy()
    reds = np.where(is_h, np.minimum(df["hr"], 1), 0) + np.where(is_a, np.minimum(df["ar"], 1), 0)
    n = float((w * (is_h | is_a)).sum())
    r = float(((w * reds).sum() + prior_matches * league_rate) / (n + prior_matches))
    return r, league_rate


def red_card_adjustments(
    side: str,
    team: str,
    r_team: float,
    r_league: float,
    referee_factor: float = 1.0,
    remaining_frac: float = 0.35,
    down: float = 0.65,
    up: float = 1.30,
) -> list[Adjustment]:
    excess = r_team * referee_factor - r_league
    if abs(excess) < 1e-6:
        return []
    other = "away" if side == "home" else "home"
    own = math.log(max(1e-6, 1 - excess * remaining_frac * (1 - down)))
    opp = math.log(max(1e-6, 1 + excess * remaining_frac * (up - 1)))
    why = f"{team} 红牌率 {r_team:.3f} vs 联赛 {r_league:.3f}"
    return [Adjustment(side, own, "red_card", why), Adjustment(other, opp, "red_card", why)]


def suspensions_from_dfb_text(verdict: str) -> int | None:
    """把 DFB 停赛公告里的「Urteil」文字换成联赛停赛场数（只认 Meisterschaftsspiel）。"""
    t = verdict.lower()
    if "meisterschaftsspiel" not in t:
        return None
    words = {"ein": 1, "einem": 1, "eins": 1, "zwei": 2, "drei": 3, "vier": 4, "fünf": 5, "fuenf": 5, "sechs": 6}
    for w, n in words.items():
        if f"{w} meisterschaftsspiel" in t:
            return n
    digits = [int(x) for x in __import__("re").findall(r"(\d+)\s*meisterschaftsspiel", t)]
    return digits[0] if digits else 1
