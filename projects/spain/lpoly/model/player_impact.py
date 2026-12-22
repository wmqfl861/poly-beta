"""球员重要度：每名球员占全队进攻 / 防守贡献的份额（全队合计为 1）。

西甲：Understat 赛季数据（出场分钟 + 每 90 分钟 npxG+xA）。
西乙或缺数据时：ESPN 近期首发记录估计出场占比；再不行就用 AI 判断的角色给默认份额。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..util.text import norm, ratio


def pos_category(pos: str | None) -> str:
    """把各数据源的位置写法归为 GK / D / M / F / S（替补）。"""
    p = str(pos or "").strip().upper()
    if not p:
        return "M"
    p = p.split()[0]
    if p in ("S", "SUB"):
        return "S"
    if p.startswith("G"):
        return "GK"
    if p.startswith("F") or p in ("ST", "CF", "LW", "RW", "SS"):
        return "F"
    if (p.startswith("D") and not p.startswith("DM")) or p.startswith("CD") or p in ("CB", "LB", "RB", "LWB", "RWB", "WB"):
        return "D"
    return "M"


def _shares(df: pd.DataFrame, att_w: dict, def_w: dict, quality: pd.Series | None) -> pd.DataFrame:
    df = df.copy()
    df["pos"] = df["pos"].map(pos_category)
    q = quality if quality is not None else pd.Series(1.0, index=df.index)
    df["att_raw"] = df["minutes_share"] * df["pos"].map(att_w).fillna(0.8) * (0.5 + 0.5 * q)
    df["def_raw"] = df["minutes_share"] * df["pos"].map(def_w).fillna(0.8)
    ta, td = df["att_raw"].sum(), df["def_raw"].sum()
    df["att_imp"] = df["att_raw"] / ta if ta > 0 else 0.0
    df["def_imp"] = df["def_raw"] / td if td > 0 else 0.0
    return df[["player", "pos", "minutes_share", "att_imp", "def_imp"]].sort_values("att_imp", ascending=False)


def from_understat(players: pd.DataFrame, team: str, att_w: dict, def_w: dict) -> pd.DataFrame:
    t = players[players["team"] == team].copy()
    if t.empty:
        return pd.DataFrame(columns=["player", "pos", "minutes_share", "att_imp", "def_imp"])
    games = max(float(t["games"].max()), 1.0)
    t["minutes_share"] = (t["time"] / (games * 90.0)).clip(0, 1)
    per90 = (t["npxG"].fillna(0) + t["xA"].fillna(0)) / (t["time"].clip(lower=1) / 90.0)
    regular = t["time"] >= 270
    base = per90[regular].mean() if regular.any() else per90.mean()
    quality = (per90 / base).clip(0.2, 3.0) if base and base > 0 else None
    t = t.rename(columns={"player_name": "player", "position": "pos"})
    return _shares(t[["player", "pos", "minutes_share"]], att_w, def_w, quality)


def from_lineups(lineups: pd.DataFrame, team: str, att_w: dict, def_w: dict) -> pd.DataFrame:
    """lineups：近期多场比赛的名单（ESPN），列 event_id, team, player, starter, subbed_in, subbed_out, position。"""
    t = lineups[lineups["team"] == team].copy()
    if t.empty:
        return pd.DataFrame(columns=["player", "pos", "minutes_share", "att_imp", "def_imp"])
    n = max(t["event_id"].nunique(), 1)
    t["mins"] = np.where(t["starter"], np.where(t["subbed_out"], 65.0, 90.0), np.where(t["subbed_in"], 25.0, 0.0))
    g = t.groupby("player").agg(mins=("mins", "sum"), pos=("position", "first")).reset_index()
    g["minutes_share"] = (g["mins"] / (n * 90.0)).clip(0, 1)
    return _shares(g[["player", "pos", "minutes_share"]], att_w, def_w, None)


def lookup(table: pd.DataFrame | None, player: str) -> dict | None:
    if table is None or table.empty:
        return None
    p = norm(player)
    best, best_r = None, 0.0
    for _, row in table.iterrows():
        n = norm(row["player"])
        if not n:
            continue
        if n == p or set(p.split()) <= set(n.split()) or set(n.split()) <= set(p.split()):
            r = 1.0
        else:
            r = ratio(n, p)
        if r > best_r:
            best, best_r = row, r
    if best is not None and best_r >= 0.85:
        return {"player": best["player"], "att_imp": float(best["att_imp"]), "def_imp": float(best["def_imp"]),
                "pos": best["pos"], "minutes_share": float(best["minutes_share"])}
    return None
