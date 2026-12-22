"""football-data.org：德甲赛程备援 + 德甲球队名单（免费档 12 项赛事含德甲、欧冠，不含德乙；每分钟 10 次）。

注册：https://www.football-data.org/client/register → 环境变量 FOOTBALL_DATA_ORG_KEY
主赛程来源仍是 OpenLigaDB；只有它取不到德甲赛程时才用这里。
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd
import requests

BASE = "https://api.football-data.org/v4"
COMPETITIONS = {"BL1": "BL1"}


def to_frame(matches: list[dict], league: str) -> pd.DataFrame:
    rows = []
    for m in matches:
        rows.append({
            "match_id": m.get("id"),
            "league": league,
            "matchday": m.get("matchday"),
            "kickoff": pd.Timestamp(m["utcDate"]) if m.get("utcDate") else pd.NaT,
            "home": (m.get("homeTeam") or {}).get("name"),
            "away": (m.get("awayTeam") or {}).get("name"),
            "finished": m.get("status") == "FINISHED",
        })
    return pd.DataFrame(rows, columns=["match_id", "league", "matchday", "kickoff", "home", "away", "finished"])


def upcoming(league: str, days: float = 8, key: str | None = None, now: pd.Timestamp | None = None,
             session: requests.Session | None = None) -> pd.DataFrame:
    if league not in COMPETITIONS:
        raise ValueError("football-data.org 免费档只含德甲（BL1）")
    key = key or os.getenv("FOOTBALL_DATA_ORG_KEY")
    if not key:
        raise ValueError("缺少 FOOTBALL_DATA_ORG_KEY")
    now = now or pd.Timestamp.now(tz="UTC")
    s = session or requests.Session()
    r = s.get(f"{BASE}/competitions/{COMPETITIONS[league]}/matches", headers={"X-Auth-Token": key}, timeout=20,
              params={"dateFrom": f"{now:%Y-%m-%d}", "dateTo": f"{now + pd.Timedelta(days=days):%Y-%m-%d}"})
    r.raise_for_status()
    df = to_frame(r.json().get("matches", []), league)
    if df.empty:
        return df
    df = df[(~df["finished"]) & (df["kickoff"] >= now - pd.Timedelta(hours=2))]
    return df.sort_values("kickoff").reset_index(drop=True)


POSITIONS = {"goalkeeper": "GK", "defence": "DEF", "defender": "DEF", "midfield": "MID", "midfielder": "MID",
             "offence": "FWD", "attacker": "FWD", "forward": "FWD"}


def _pos(p: str | None) -> str:
    p = (p or "").lower()
    if p in POSITIONS:
        return POSITIONS[p]
    if "keeper" in p:
        return "GK"
    if "back" in p or "defen" in p:
        return "DEF"
    if "wing" in p or "forward" in p or "striker" in p:
        return "FWD"
    return "MID"


def squads(league: str = "BL1", season: int | None = None, key: str | None = None, cache_dir: str | Path | None = None,
           max_age_hours: float = 24 * 3, session: requests.Session | None = None) -> dict[str, list[tuple[str, str]]]:
    """各队当前名单：队名 → [(球员, GK/DEF/MID/FWD)]。一次请求拿全联赛，默认缓存 3 天。"""
    if league not in COMPETITIONS:
        raise ValueError("football-data.org 免费档只含德甲（BL1）")
    f = Path(cache_dir) / f"fdo_teams_{league}_{season}.json" if cache_dir else None
    if f is not None and f.exists() and time.time() - f.stat().st_mtime < max_age_hours * 3600:
        data = json.loads(f.read_text(encoding="utf-8"))
    else:
        key = key or os.getenv("FOOTBALL_DATA_ORG_KEY")
        if not key:
            raise ValueError("缺少 FOOTBALL_DATA_ORG_KEY")
        s = session or requests.Session()
        r = s.get(f"{BASE}/competitions/{COMPETITIONS[league]}/teams", headers={"X-Auth-Token": key}, timeout=20,
                  params={"season": season} if season else None)
        r.raise_for_status()
        data = r.json()
        if f is not None:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return {t["name"]: [(p["name"], _pos(p.get("position"))) for p in t.get("squad", []) if p.get("name")]
            for t in data.get("teams", [])}
