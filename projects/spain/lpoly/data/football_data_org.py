"""football-data.org（免费层：西甲 PD、当前赛季、每分钟 10 次；不含西乙）。

用途：ESPN 不可用时的西甲赛程/赛果备用来源；并提供官方轮次 matchday，
让 RFEF 停赛（“第 J 轮公告 → 下一轮停赛”）的轮次计算更准确。
"""
from __future__ import annotations

import logging
from datetime import date

import pandas as pd

from ..teams import TeamRegistry
from ..util.http import Http, HttpError

log = logging.getLogger(__name__)


class FootballDataOrg:
    def __init__(self, http: Http, registry: TeamRegistry, api_key: str | None,
                 base: str = "https://api.football-data.org/v4"):
        self.http = http
        self.reg = registry
        self.key = api_key
        self.base = base.rstrip("/")
        http.set_min_interval("api.football-data.org", 6.5)   # 免费层 10 次/分钟

    def available(self) -> bool:
        return bool(self.key)

    def _team(self, t: dict) -> str:
        t = t or {}
        for name in (t.get("name"), t.get("shortName")):
            c = self.reg.canon(name, strict=True) if name else None
            if c:
                return c
        return self.reg.canon_or_raw(t.get("name") or t.get("shortName") or "")

    def matches(self, competition: str, date_from: date, date_to: date, ttl: float = 600) -> pd.DataFrame:
        if not self.key:
            return pd.DataFrame()
        try:
            data = self.http.get_json(f"{self.base}/competitions/{competition}/matches",
                                      params={"dateFrom": f"{date_from:%Y-%m-%d}", "dateTo": f"{date_to:%Y-%m-%d}"},
                                      headers={"X-Auth-Token": self.key}, ttl=ttl)
        except HttpError as e:
            log.warning("football-data.org %s 失败：%s", competition, e)
            return pd.DataFrame()
        rows = []
        for m in data.get("matches", []) or []:
            try:
                ft = (m.get("score") or {}).get("fullTime") or {}
                done = m.get("status") == "FINISHED"
                rows.append({
                    "fdo_id": m.get("id"), "kickoff": pd.to_datetime(m["utcDate"], utc=True),
                    "home": self._team(m.get("homeTeam")), "away": self._team(m.get("awayTeam")),
                    "status": m.get("status"), "matchday": m.get("matchday"),
                    "hg": float(ft["home"]) if done and ft.get("home") is not None else None,
                    "ag": float(ft["away"]) if done and ft.get("away") is not None else None,
                    "completed": done,
                })
            except (KeyError, TypeError, ValueError):
                continue
        return pd.DataFrame(rows)
