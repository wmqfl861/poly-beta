"""football-data.org v4（免费档：10 次/分钟，含法甲 FL1，不含法乙）。

用途：football-data.co.uk 的 CSV 大约每周更新，最近一两轮的比分可能还没进去；
这里用 football-data.org 补上当前赛季已完赛的法甲比分（只有比分，没有射门/xG/红黄牌）。
鉴权：请求头 X-Auth-Token。
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import pandas as pd
import requests

from ..teams import canonical_team

log = logging.getLogger(__name__)


class FootballDataOrg:
    def __init__(self, token: str, base_url: str = "https://api.football-data.org/v4", min_interval: float = 6.5,
                 cache_dir: str | Path = "data/cache/football_data_org", session=None):
        if not token:
            raise ValueError("football-data.org token 未配置（config.yaml → football_data_org.token）")
        self.token = token
        self.base = base_url.rstrip("/")
        self.min_interval = min_interval
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.s = session or requests.Session()
        self._last = 0.0

    def get(self, path: str, params: dict | None = None, cache_minutes: float = 0) -> dict:
        params = params or {}
        ckey = self.cache_dir / (path.strip("/").replace("/", "_") + "_" +
                                 "_".join(f"{k}-{v}" for k, v in sorted(params.items())) + ".json")
        if cache_minutes > 0 and ckey.exists() and (time.time() - ckey.stat().st_mtime) / 60 < cache_minutes:
            return json.loads(ckey.read_text())
        wait = self.min_interval - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        r = self.s.get(f"{self.base}/{path.strip('/')}", params=params, headers={"X-Auth-Token": self.token},
                       timeout=30)
        self._last = time.time()
        r.raise_for_status()
        data = r.json()
        if cache_minutes > 0:
            ckey.write_text(json.dumps(data))
        return data

    def competition(self, code: str = "FL1") -> dict:
        return self.get(f"competitions/{code}")

    def matches(self, code: str = "FL1", season: int | None = None, status: str | None = None,
                cache_minutes: float = 180) -> list:
        params = {}
        if season is not None:
            params["season"] = season
        if status:
            params["status"] = status
        return self.get(f"competitions/{code}/matches", params, cache_minutes).get("matches", [])


def matches_to_df(matches: list, league: str) -> pd.DataFrame:
    """只保留已完赛（FINISHED）且有全场比分的比赛；日期按巴黎时间，与 football-data.co.uk 对齐。"""
    rows = []
    for m in matches:
        if m.get("status") != "FINISHED":
            continue
        ft = ((m.get("score") or {}).get("fullTime") or {})
        if ft.get("home") is None or ft.get("away") is None:
            continue
        ht, at = m.get("homeTeam") or {}, m.get("awayTeam") or {}
        home = canonical_team(ht.get("shortName") or "") or canonical_team(ht.get("name") or "")
        away = canonical_team(at.get("shortName") or "") or canonical_team(at.get("name") or "")
        if not home or not away:
            log.warning("football-data.org 球队名未匹配：%s / %s", ht.get("name"), at.get("name"))
            continue
        when = pd.to_datetime(m.get("utcDate"), utc=True, errors="coerce")
        if pd.isna(when):
            continue
        local = when.tz_convert("Europe/Paris")
        start = (m.get("season") or {}).get("startDate") or ""
        season = int(start[:4]) if start[:4].isdigit() else (local.year if local.month >= 7 else local.year - 1)
        refs = [r.get("name") for r in m.get("referees") or [] if r.get("type") == "REFEREE"]
        rows.append({"league": league, "season": season, "date": pd.Timestamp(local.date()),
                     "home": home, "away": away, "hg": int(ft["home"]), "ag": int(ft["away"]),
                     "referee": refs[0] if refs else None, "source": "football-data.org"})
    return pd.DataFrame(rows)


def merge_recent(history: pd.DataFrame, recent: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """把 history 里还没有的比赛（按 联赛+赛季+主队+客队 判断）补进去，统计列留空。"""
    if recent is None or recent.empty:
        return history, 0
    if history is None or history.empty:
        return recent.copy(), len(recent)
    played = history.dropna(subset=["hg", "ag"])
    have = set(zip(played["league"], played["season"], played["home"], played["away"]))
    add = recent[[(lg, ss, h, a) not in have for lg, ss, h, a in
                  zip(recent["league"], recent["season"], recent["home"], recent["away"])]]
    if add.empty:
        return history, 0
    # 若 history 里有同一场但比分为空（赛程占位），先去掉占位行
    keys = set(zip(add["league"], add["season"], add["home"], add["away"]))
    keep = [(lg, ss, h, a) not in keys for lg, ss, h, a in
            zip(history["league"], history["season"], history["home"], history["away"])]
    merged = pd.concat([history[keep], add], ignore_index=True).sort_values(["date", "league"]).reset_index(drop=True)
    return merged, len(add)
