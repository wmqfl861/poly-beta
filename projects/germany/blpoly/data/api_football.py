"""API-Football（api-sports.io）：伤停、首发、比赛事件（红黄牌）、球员统计。免费档每天 100 次。

注册：https://dashboard.api-football.com  → 环境变量 API_FOOTBALL_KEY
联赛 ID：德甲 78，德乙 79。season 参数为赛季起始年（2026 = 2026/27）。
免费档覆盖「近几个赛季」，注册后先用当季请求确认是否可用；不可用时本模块会抛出明确错误。
所有响应缓存在本地，并有每日额度保护（默认最多 95 次）。
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import pandas as pd
import requests

from ..features.availability import Absence, Player
from ..features.discipline import CardEvent

BASE = "https://v3.football.api-sports.io"
LEAGUE_IDS = {"BL1": 78, "BL2": 79}


class BudgetExceeded(RuntimeError):
    pass


class APIFootball:
    def __init__(self, key: str | None = None, cache_dir: str | Path = "data/cache/api_football",
                 daily_budget: int = 95, cache_hours: float = 6.0, session: requests.Session | None = None):
        self.key = key or os.getenv("API_FOOTBALL_KEY")
        if not self.key:
            raise ValueError("缺少 API_FOOTBALL_KEY")
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.budget = daily_budget
        self.cache_hours = cache_hours
        self.s = session or requests.Session()

    def _usage_file(self) -> Path:
        return self.cache / f"usage_{pd.Timestamp.now(tz='UTC'):%Y%m%d}.txt"

    def _used(self) -> int:
        f = self._usage_file()
        return int(f.read_text()) if f.exists() else 0

    def get(self, path: str, params: dict | None = None, max_age_hours: float | None = None) -> dict:
        params = params or {}
        h = hashlib.md5(f"{path}?{sorted(params.items())}".encode()).hexdigest()[:16]
        cf = self.cache / f"{h}.json"
        age = max_age_hours if max_age_hours is not None else self.cache_hours
        if cf.exists() and time.time() - cf.stat().st_mtime < age * 3600:
            return json.loads(cf.read_text(encoding="utf-8"))
        if self._used() >= self.budget:
            raise BudgetExceeded(f"今日 API-Football 额度已用到 {self.budget} 次")
        r = self.s.get(f"{BASE}{path}", params=params, headers={"x-apisports-key": self.key}, timeout=30)
        self._usage_file().write_text(str(self._used() + 1))
        r.raise_for_status()
        data = r.json()
        if data.get("errors"):
            raise RuntimeError(f"API-Football 错误: {data['errors']}")
        cf.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        return data

    # ---- 端点 ----
    def fixtures(self, league: str, season: int, **kw) -> list[dict]:
        return self.get("/fixtures", {"league": LEAGUE_IDS[league], "season": season, **kw})["response"]

    def injuries(self, league: str, season: int, fixture: int | None = None) -> list[dict]:
        p = {"fixture": fixture} if fixture else {"league": LEAGUE_IDS[league], "season": season}
        return self.get("/injuries", p)["response"]

    def lineups(self, fixture: int) -> list[dict]:
        return self.get("/fixtures/lineups", {"fixture": fixture}, max_age_hours=0.2)["response"]

    def events(self, fixture: int) -> list[dict]:
        return self.get("/fixtures/events", {"fixture": fixture}, max_age_hours=24 * 30)["response"]

    def squad(self, team_id: int) -> list[dict]:
        return self.get("/players/squads", {"team": team_id}, max_age_hours=24 * 7)["response"]

    def account_error(self) -> str | None:
        """/status 不计入额度：账号被停用或 key 无效时返回错误信息，正常返回 None。"""
        r = self.s.get(f"{BASE}/status", headers={"x-apisports-key": self.key}, timeout=20)
        r.raise_for_status()
        err = r.json().get("errors")
        return str(err) if err else None

    def season_available(self, league: str, season: int) -> bool:
        """免费档是否能取当季数据（结果缓存 7 天，避免每次浪费一次请求）。"""
        marker = self.cache / f"season_access_{league}_{season}.txt"
        if marker.exists() and time.time() - marker.stat().st_mtime < 7 * 86400:
            return marker.read_text().strip() == "yes"
        try:
            self.injuries(league, season)
            ok = True
        except RuntimeError as e:
            if "access" not in str(e).lower():
                raise
            ok = False
        marker.write_text("yes" if ok else "no")
        return ok

    def german_team_ids(self) -> dict[str, int]:
        resp = self.get("/teams", {"country": "Germany"}, max_age_hours=24 * 30)["response"]
        return {t["team"]["name"]: int(t["team"]["id"]) for t in resp}


# ---- 解析 ----
def injuries_to_absences(resp: list[dict]) -> list[Absence]:
    """type='Missing Fixture' → 确定缺阵；'Questionable' → 0.5。"""
    out = []
    for it in resp:
        p, t = it.get("player") or {}, it.get("team") or {}
        typ = (p.get("type") or "").lower()
        prob = 1.0 if "missing" in typ else 0.5 if "question" in typ or "doubt" in typ else 0.8
        date = (it.get("fixture") or {}).get("date")
        out.append(Absence(p.get("name", ""), t.get("name", ""), prob, f"{p.get('type')}: {p.get('reason')}",
                           "api-football", pd.Timestamp(date) if date else None))
    return out


def events_to_cards(resp: list[dict], match_date) -> list[CardEvent]:
    out = []
    for e in resp:
        if (e.get("type") or "").lower() != "card":
            continue
        d = (e.get("detail") or "").lower()
        card = "YR" if "second" in d else "R" if "red" in d else "Y" if "yellow" in d else None
        if card:
            out.append(CardEvent(pd.Timestamp(match_date), (e.get("team") or {}).get("name", ""),
                                 (e.get("player") or {}).get("name", ""), card))
    return out


def lineups_to_starters(resp: list[dict]) -> dict[str, list[str]]:
    return {(x.get("team") or {}).get("name", ""): [(p.get("player") or {}).get("name", "") for p in x.get("startXI", [])]
            for x in resp}


def squad_to_players(resp: list[dict], quality: dict[str, float] | None = None, team_name: str | None = None) -> list[Player]:
    out = []
    for blk in resp:
        team = team_name or (blk.get("team") or {}).get("name", "")
        for p in blk.get("players", []):
            out.append(Player(p.get("name", ""), team, p.get("position", "MID"), (quality or {}).get(p.get("name", ""))))
    return out


def squads_for(api: "APIFootball", teams: dict[str, list[str]]) -> tuple[dict[str, list[Player]], dict[str, str]]:
    """按队取当前名单与位置：/teams 一次（缓存 30 天）+ 每队 /players/squads 一次（缓存 7 天）。

    teams: 模型队名 → 可用来匹配的别名（如赛程源里的队名）。返回 (名单, 模型队名→API-Football 队名)。
    """
    from ..textutil import best_match, team_key

    ids = api.german_team_ids()
    names = list(ids)
    out: dict[str, list[Player]] = {}
    matched: dict[str, str] = {}
    for t, aliases in teams.items():
        hit = next((h for h in (best_match(a, names, key=team_key, cutoff=0.9) for a in [*aliases, t]) if h), None)
        if hit is None:
            continue
        matched[t] = hit
        out[t] = squad_to_players(api.squad(ids[hit]), team_name=t)
    return out, matched
