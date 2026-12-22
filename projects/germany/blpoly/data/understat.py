"""Understat（仅德甲）：比赛 xG 与球员赛季数据（出场时间、xG、xA、黄牌）。非官方数据源。

网站改版可能导致解析失败：本模块会先尝试页面内嵌 JSON，再尝试 AJAX 接口，都失败时抛出 UnderstatError，
上层捕获后自动退化为「只用进球」。请控制访问频率（结果有本地缓存）。
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import pandas as pd
import requests

from ..features.availability import Player
from ..textutil import best_match, team_key

BASE = "https://understat.com"
UA = {"User-Agent": "Mozilla/5.0 (blpoly research)"}


class UnderstatError(RuntimeError):
    pass


def _embedded(html_text: str, var: str):
    m = re.search(rf"{var}\s*=\s*JSON\.parse\('(.+?)'\)", html_text)
    if not m:
        return None
    return json.loads(m.group(1).encode("utf-8").decode("unicode_escape"))


def league_data(season: int, cache_dir: str | Path = "data/cache/understat", max_age_hours: float = 12,
                session: requests.Session | None = None) -> dict:
    """返回 {"dates": [...], "players": [...]}。season 为赛季起始年。"""
    cache = Path(cache_dir) / f"bundesliga_{season}.json"
    if cache.exists() and time.time() - cache.stat().st_mtime < max_age_hours * 3600:
        return json.loads(cache.read_text(encoding="utf-8"))
    s = session or requests.Session()
    out = None
    r = s.get(f"{BASE}/league/Bundesliga/{season}", headers=UA, timeout=30)
    if r.ok:
        dates, players = _embedded(r.text, "datesData"), _embedded(r.text, "playersData")
        if dates is not None:
            out = {"dates": dates, "players": players or []}
    if out is None:
        r2 = s.get(f"{BASE}/getLeagueData/Bundesliga/{season}", headers={**UA, "X-Requested-With": "XMLHttpRequest"}, timeout=30)
        if r2.ok:
            j = r2.json()
            out = {"dates": j.get("dates") or j.get("datesData") or [], "players": j.get("players") or j.get("playersData") or []}
    if not out or not out["dates"]:
        raise UnderstatError("Understat 解析失败（可能已改版）")
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def matches_xg(data: dict) -> pd.DataFrame:
    rows = []
    for d in data["dates"]:
        if not d.get("isResult"):
            continue
        rows.append({"date": pd.Timestamp(d["datetime"]).normalize(), "home": d["h"]["title"], "away": d["a"]["title"],
                     "hxg": float(d["xG"]["h"]), "axg": float(d["xG"]["a"])})
    return pd.DataFrame(rows)


def attach_xg(history: pd.DataFrame, xg: pd.DataFrame, league: str = "BL1") -> pd.DataFrame:
    """按 (日期±1天, 主客队规范名) 把 xG 合并进 football-data 历史表。"""
    if xg.empty:
        return history
    h = history.copy()
    if "hxg" not in h.columns:
        h["hxg"], h["axg"] = float("nan"), float("nan")
    key = {(d.date(), team_key(a), team_key(b)): (x, y) for d, a, b, x, y in xg[["date", "home", "away", "hxg", "axg"]].itertuples(index=False)}
    for i, r in h[h["league"] == league].iterrows():
        k0 = (team_key(r["home"]), team_key(r["away"]))
        for off in (0, -1, 1):
            hit = key.get(((r["date"] + pd.Timedelta(days=off)).date(), *k0))
            if hit:
                h.at[i, "hxg"], h.at[i, "axg"] = hit
                break
    return h


_POS = {"G": "GK", "D": "DEF", "M": "MID", "F": "FWD"}


def squads_from_players(data: dict, team_names: list[str]) -> dict[str, list[Player]]:
    """用球员赛季数据构造名单：首发率≈出场分钟/(球队场次×90)，质量分=0.5+首发率，进攻份额=(npxG+xA)/全队。"""
    df = pd.DataFrame(data.get("players") or [])
    if df.empty:
        return {}
    for c in ("time", "games", "npxG", "xA", "yellow_cards"):
        df[c] = pd.to_numeric(df.get(c), errors="coerce").fillna(0.0)
    out: dict[str, list[Player]] = {}
    for team_title, g in df.groupby("team_title"):
        name = best_match(team_title.split(",")[-1], team_names, key=team_key)
        if name is None:
            continue
        team_games = max(1.0, float(g["games"].max()))
        att_total = float((g["npxG"] + g["xA"]).sum()) or 1.0
        players = []
        for _, p in g.iterrows():
            start = min(1.0, float(p["time"]) / (team_games * 90.0))
            pos = _POS.get(str(p.get("position", "M")).split()[0][:1], "MID")
            players.append(Player(p["player_name"], name, pos, quality=0.5 + start, att_share=float(p["npxG"] + p["xA"]) / att_total,
                                  start_rate=start))
        out[name] = players
    return out
