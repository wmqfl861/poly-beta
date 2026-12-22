"""API-Football（api-sports.io）：伤病、首发、球员数据。免费档每天 100 次，这里做了配额保护。

免费档可访问的赛季范围以账户的 /status 与实际返回为准；如当季不可用，英冠伤病改由 AI 新闻抽取补位。
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path

import pandas as pd

from engpoly.storage import DB
from engpoly.utils.http import get_json
from engpoly.utils.teams import TeamResolver, default_resolver

log = logging.getLogger(__name__)

BASE = "https://v3.football.api-sports.io"


class QuotaExceeded(RuntimeError):
    pass


class ApiFootball:
    def __init__(self, key: str | None, db: DB | None = None, daily_limit: int = 95,
                 resolver: TeamResolver | None = None, cache_dir: Path | None = None):
        self.key = key
        self.db = db
        self.daily_limit = daily_limit
        self.resolver = resolver or default_resolver()
        self.cache_dir = cache_dir

    @property
    def enabled(self) -> bool:
        return bool(self.key)

    def _get(self, path: str, params: dict, cache_ttl: float = 0.0) -> dict:
        """cache_ttl > 0 时先读本地缓存，命中缓存不消耗每日 100 次的配额。"""
        if not self.key:
            raise RuntimeError("缺少 API_FOOTBALL_KEY")
        cp = None
        if self.cache_dir is not None and cache_ttl > 0:
            ck = json.dumps([path, sorted(params.items())], default=str)
            cp = Path(self.cache_dir) / "api_football" / f"{hashlib.sha1(ck.encode('utf-8')).hexdigest()}.json"
            if cp.exists() and time.time() - cp.stat().st_mtime < cache_ttl:
                return json.loads(cp.read_text(encoding="utf-8"))
        if self.db is not None and self.db.quota_used("api_football") >= self.daily_limit:
            raise QuotaExceeded("API-Football 今日配额已用完（保护阈值）")
        data = get_json(f"{BASE}{path}", params=params, headers={"x-apisports-key": self.key})
        if self.db is not None:
            self.db.quota_add("api_football")
        errs = data.get("errors")
        if errs and (isinstance(errs, dict) and errs or isinstance(errs, list) and errs):
            raise RuntimeError(f"API-Football 返回错误：{errs}")
        if cp is not None:
            cp.parent.mkdir(parents=True, exist_ok=True)
            cp.write_text(json.dumps(data), encoding="utf-8")
        return data

    def status(self) -> dict:
        return self._get("/status", {})

    def fixtures(self, league_id: int, season: int, date_from: str, date_to: str) -> pd.DataFrame:
        data = self._get("/fixtures", {"league": league_id, "season": season, "from": date_from, "to": date_to},
                         cache_ttl=6 * 3600)
        rows = []
        for f in data.get("response", []):
            fx, teams = f.get("fixture", {}), f.get("teams", {})
            rows.append({
                "af_fixture_id": fx.get("id"),
                "kickoff_utc": pd.to_datetime(fx.get("date"), utc=True),
                "referee": fx.get("referee"),
                "home": self.resolver.resolve((teams.get("home") or {}).get("name")),
                "away": self.resolver.resolve((teams.get("away") or {}).get("name")),
                "home_id": (teams.get("home") or {}).get("id"),
                "away_id": (teams.get("away") or {}).get("id"),
            })
        return pd.DataFrame(rows)

    def injuries(self, league_id: int, season: int, fixture_id: int | None = None) -> pd.DataFrame:
        params = {"league": league_id, "season": season}
        if fixture_id:
            params = {"fixture": fixture_id}
        data = self._get("/injuries", params, cache_ttl=3 * 3600)
        rows = []
        for r in data.get("response", []):
            p, t, fx = r.get("player", {}), r.get("team", {}), r.get("fixture", {})
            rows.append({
                "player": p.get("name"),
                "type": p.get("type"),          # Missing Fixture / Questionable
                "reason": p.get("reason"),
                "team": self.resolver.resolve(t.get("name")),
                "fixture_id": fx.get("id"),
                "date": pd.to_datetime(fx.get("date"), utc=True, errors="coerce"),
            })
        return pd.DataFrame(rows)

    def lineups(self, fixture_id: int) -> pd.DataFrame:
        data = self._get("/fixtures/lineups", {"fixture": fixture_id})
        rows = []
        for side in data.get("response", []):
            team = self.resolver.resolve((side.get("team") or {}).get("name"))
            for p in side.get("startXI", []) or []:
                rows.append({"team": team, "player": (p.get("player") or {}).get("name"),
                             "pos": (p.get("player") or {}).get("pos"), "is_starter": 1})
            for p in side.get("substitutes", []) or []:
                rows.append({"team": team, "player": (p.get("player") or {}).get("name"),
                             "pos": (p.get("player") or {}).get("pos"), "is_starter": 0})
        return pd.DataFrame(rows)

    def team_players(self, team_id: int, season: int, max_pages: int = 3) -> pd.DataFrame:
        """球员赛季数据（英冠球员价值的来源）：上场分钟、进球、助攻、位置。"""
        rows, page = [], 1
        while page <= max_pages:
            data = self._get("/players", {"team": team_id, "season": season, "page": page})
            for r in data.get("response", []):
                p = r.get("player", {})
                for st in r.get("statistics", [])[:1]:
                    g = st.get("games", {}) or {}
                    goals = st.get("goals", {}) or {}
                    rows.append({
                        "player": p.get("name"),
                        "position": {"Goalkeeper": "GK", "Defender": "DEF", "Midfielder": "MID",
                                     "Attacker": "FWD"}.get(g.get("position"), "UNK"),
                        "minutes": g.get("minutes") or 0,
                        "appearances": g.get("appearences") or 0,
                        "goals": goals.get("total") or 0,
                        "assists": goals.get("assists") or 0,
                    })
            paging = data.get("paging", {}) or {}
            if page >= int(paging.get("total", 1)):
                break
            page += 1
        return pd.DataFrame(rows)
