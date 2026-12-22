"""DFB-Pokal 赛程（OpenLigaDB，免费）：用来算德甲 / 德乙球队的杯赛体能消耗和轮换。

OpenLigaDB 的杯赛数据由社区维护，不同赛季的联赛代码不一样（2010–2022 用当年单独的条目），这里按赛季列好。
赛季 s = s 年 8 月到 s+1 年 5 月，和联赛赛季对齐。加时、点球的记录在部分赛季缺失，所以只用比赛日期。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

from ..textutil import best_match

BASE = "https://api.openligadb.de"
SHORTCUTS = {2010: "dfb10", 2011: "dfb11", 2012: "dfb12", 2013: "dfb2013", 2014: "dfb2014", 2015: "dfb2015",
             2016: "dfb2016", 2017: "dfb2017", 2018: "dfb2018", 2019: "dfb2019", 2020: "dfb2020", 2021: "dfb2021",
             2022: "dfb2022"}  # 其余赛季（2007–2009、2023 起）用 dfb


def shortcut(season: int) -> str:
    return SHORTCUTS.get(season, "dfb")


def fetch_season(season: int, session: requests.Session | None = None) -> pd.DataFrame:
    s = session or requests.Session()
    r = s.get(f"{BASE}/getmatchdata/{shortcut(season)}/{season}", timeout=30, headers={"Accept": "application/json"})
    r.raise_for_status()
    rows = []
    for m in r.json():
        ko = m.get("matchDateTimeUTC") or m.get("matchDateTime")
        rows.append({"season": season, "round": (m.get("group") or {}).get("groupName"), "kickoff": ko,
                     "home": (m.get("team1") or {}).get("teamName"), "away": (m.get("team2") or {}).get("teamName"),
                     "finished": bool(m.get("matchIsFinished"))})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["kickoff"] = pd.to_datetime(df["kickoff"], utc=True, errors="coerce")
    return df


def load(seasons, cache_dir: str | Path, refresh: tuple[int, ...] = (), session=None) -> pd.DataFrame:
    """按赛季读取（有缓存就用缓存；refresh 里的赛季重新下载，一般是当前赛季）。"""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for s in seasons:
        f = cache_dir / f"pokal_{s}.csv"
        if f.exists() and s not in refresh:
            d = pd.read_csv(f, parse_dates=["kickoff"])
        else:
            d = fetch_season(s, session)
            d.to_csv(f, index=False)
        parts.append(d)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if not out.empty:
        out["kickoff"] = pd.to_datetime(out["kickoff"], utc=True, errors="coerce")
    return out


def team_dates(pokal: pd.DataFrame, league_teams: dict[tuple[str, int], set[str]]) -> pd.DataFrame:
    """把杯赛双方映射成联赛数据里的队名：每支德甲 / 德乙球队每场杯赛一行（team, date, season）。

    league_teams：{(联赛, 赛季): 队名集合}。先在当季德甲里找，再找德乙，避免同城球队串号；对不上的（业余队等）丢掉。
    """
    rows = []
    cache: dict[tuple[str, int], str | None] = {}
    for r in pokal.itertuples(index=False):
        if pd.isna(r.kickoff):
            continue
        day = r.kickoff.tz_convert("Europe/Berlin").tz_localize(None).normalize()
        for name in (r.home, r.away):
            if not isinstance(name, str):
                continue
            key = (name, r.season)
            if key not in cache:
                hit = None
                for lg in ("BL1", "BL2"):
                    hit = best_match(name, sorted(league_teams.get((lg, r.season), set())))
                    if hit:
                        break
                cache[key] = hit
            if cache[key]:
                rows.append({"team": cache[key], "date": day, "season": r.season})
    return pd.DataFrame(rows, columns=["team", "date", "season"]).drop_duplicates()
