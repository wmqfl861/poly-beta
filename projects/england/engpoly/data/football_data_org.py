"""football-data.org v4：赛程、比分、裁判（免费 token，每分钟 10 次，免费档含 PL 与 ELC）。"""
from __future__ import annotations

import logging
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from engpoly.utils.http import get_json
from engpoly.utils.teams import TeamResolver, default_resolver

log = logging.getLogger(__name__)

BASE = "https://api.football-data.org/v4"


class FootballDataOrg:
    def __init__(self, token: str | None, resolver: TeamResolver | None = None):
        self.token = token
        self.resolver = resolver or default_resolver()

    @property
    def enabled(self) -> bool:
        return bool(self.token)

    def _get(self, path: str, params: dict | None = None) -> dict:
        if not self.token:
            raise RuntimeError("缺少 FOOTBALL_DATA_ORG_TOKEN")
        return get_json(f"{BASE}{path}", params=params, headers={"X-Auth-Token": self.token})

    def matches(self, competition: str, date_from: date | None = None, date_to: date | None = None,
                status: str | None = None) -> pd.DataFrame:
        params: dict = {}
        if date_from:
            params["dateFrom"] = date_from.isoformat()
        if date_to:
            params["dateTo"] = date_to.isoformat()
        if status:
            params["status"] = status
        data = self._get(f"/competitions/{competition}/matches", params)
        rows = []
        for m in data.get("matches", []):
            refs = [r.get("name") for r in (m.get("referees") or []) if (r.get("type") in (None, "REFEREE"))]
            ft = (m.get("score") or {}).get("fullTime") or {}
            rows.append({
                "fdorg_id": m.get("id"),
                "kickoff_utc": pd.to_datetime(m.get("utcDate"), utc=True),
                "status": m.get("status"),
                "matchday": m.get("matchday"),
                "home": self.resolver.resolve((m.get("homeTeam") or {}).get("name")),
                "away": self.resolver.resolve((m.get("awayTeam") or {}).get("name")),
                "referee": refs[0] if refs else None,
                "hg": ft.get("home"),
                "ag": ft.get("away"),
            })
        return pd.DataFrame(rows)

    def upcoming(self, competition: str, days: int = 7) -> pd.DataFrame:
        today = datetime.now(timezone.utc).date()
        return self.matches(competition, today, today + timedelta(days=days))

    def team_recent_matches(self, team_id: int, days: int = 14) -> pd.DataFrame:
        """某队所有赛事（含欧冠等免费档覆盖的赛事）最近比赛，用于计算休息天数。"""
        today = datetime.now(timezone.utc).date()
        data = self._get(f"/teams/{team_id}/matches", {"dateFrom": (today - timedelta(days=days)).isoformat(),
                                                        "dateTo": today.isoformat(), "status": "FINISHED"})
        return pd.DataFrame([{"kickoff_utc": pd.to_datetime(m.get("utcDate"), utc=True),
                              "competition": (m.get("competition") or {}).get("code")} for m in data.get("matches", [])])
