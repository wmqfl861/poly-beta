"""ESPN 公开接口（无 key，非官方，结构可能变化）：赛程、赛果、首发名单、红黄牌事件、裁判。

联赛代码：esp.1 西甲、esp.2 西乙；欧冠 uefa.champions 等用于计算休息天数。
"""
from __future__ import annotations

import logging
import re
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from ..teams import TeamRegistry
from ..util.http import Http, HttpError

log = logging.getLogger(__name__)


def _minute(s: str | None) -> float | None:
    if not s:
        return None
    m = re.match(r"(\d+)(?:'?\+(\d+))?", str(s))
    if not m:
        return None
    return float(m.group(1)) + (float(m.group(2)) if m.group(2) else 0.0)


class ESPN:
    def __init__(self, http: Http, registry: TeamRegistry,
                 base: str = "https://site.api.espn.com/apis/site/v2/sports/soccer"):
        self.http = http
        self.reg = registry
        self.base = base.rstrip("/")
        self.last_error: str | None = None

    def scoreboard(self, league: str, start: date, end: date, ttl: float = 900) -> list[dict]:
        """start..end（含两端）之间的比赛。

        ESPN 现在拒绝 dates=YYYYMMDD-YYYYMMDD 区间查询（HTTP 400），只接受单月 YYYYMM 或单日 YYYYMMDD：
        按月取，本地按日期过滤；某个月取不到时退回逐日查询。
        """
        url = f"{self.base}/{league}/scoreboard"
        events, errors = {}, []
        months = sorted({(d.year, d.month) for d in (start + timedelta(days=i) for i in range((end - start).days + 1))})
        for y, m in months:
            try:
                got = self.http.get_json(url, params={"dates": f"{y}{m:02d}", "limit": 500}, ttl=ttl).get("events") or []
            except HttpError as e:
                errors.append(str(e))
                got = []
                days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
                for d in (d for d in days if (d.year, d.month) == (y, m)):
                    try:
                        got += self.http.get_json(url, params={"dates": f"{d:%Y%m%d}"}, ttl=ttl).get("events") or []
                    except HttpError as e2:
                        errors.append(str(e2))
            for ev in got:
                try:
                    day = pd.to_datetime(ev["date"], utc=True).date()
                except (KeyError, ValueError, TypeError):
                    continue
                if start <= day <= end:
                    events[str(ev.get("id"))] = ev
        if errors and not events:
            log.warning("ESPN scoreboard %s 失败：%s", league, errors[0])
            self.last_error = errors[0]
            return []
        self.last_error = None
        return list(events.values())

    def events_df(self, league: str, start: date, end: date, ttl: float = 900) -> pd.DataFrame:
        rows = []
        # 杯赛 / 欧战里有大量低级别或外国球队：只做精确匹配，匹配不上也不报警
        other = league not in ("esp.1", "esp.2")
        for ev in self.scoreboard(league, start, end, ttl):
            try:
                comp = ev["competitions"][0]
                teams = {c["homeAway"]: c for c in comp["competitors"]}
                h, a = teams["home"], teams["away"]
                status = ev.get("status", {}).get("type", {})
                rows.append({
                    "event_id": str(ev["id"]), "league": league,
                    "kickoff": pd.to_datetime(ev["date"], utc=True),
                    "home": self.reg.canon_or_raw(h["team"]["displayName"], strict=other, quiet=other),
                    "away": self.reg.canon_or_raw(a["team"]["displayName"], strict=other, quiet=other),
                    "home_raw": h["team"]["displayName"], "away_raw": a["team"]["displayName"],
                    "hg": float(h["score"]) if status.get("completed") and h.get("score") not in (None, "") else None,
                    "ag": float(a["score"]) if status.get("completed") and a.get("score") not in (None, "") else None,
                    "completed": bool(status.get("completed")),
                    "state": status.get("state"),
                })
            except (KeyError, IndexError, TypeError, ValueError):
                continue
        return pd.DataFrame(rows)

    def summary(self, league: str, event_id: str, ttl: float = 600) -> dict:
        return self.http.get_json(f"{self.base}/{league}/summary", params={"event": event_id}, ttl=ttl)

    def event_info(self, league: str, event_id: str, ttl: float = 1800) -> dict | None:
        """按事件号查一场比赛现在的状态：开球时间（改期后会变）、是否完赛、比分。取不到返回 None（P1-6）。"""
        try:
            s = self.summary(league, str(event_id), ttl)
            comp = (s.get("header") or {}).get("competitions", [{}])[0]
            st = (comp.get("status") or {}).get("type") or {}
            teams = {c.get("homeAway"): c for c in comp.get("competitors") or []}
            done = bool(st.get("completed"))

            def score(side):
                v = (teams.get(side) or {}).get("score")
                return float(v) if done and v not in (None, "") else None
            return {"event_id": str(event_id), "kickoff": pd.to_datetime(comp.get("date"), utc=True) if comp.get("date") else None,
                    "completed": done, "state": st.get("state"), "detail": st.get("detail") or st.get("description"),
                    "home": self.reg.canon_or_raw(((teams.get("home") or {}).get("team") or {}).get("displayName", ""), quiet=True),
                    "away": self.reg.canon_or_raw(((teams.get("away") or {}).get("team") or {}).get("displayName", ""), quiet=True),
                    "hg": score("home"), "ag": score("away")}
        except (HttpError, KeyError, IndexError, TypeError, ValueError, AttributeError):
            return None

    def lineups(self, league: str, event_id: str, ttl: float = 600) -> pd.DataFrame:
        """首发与替补。首发公布前通常为空。"""
        try:
            s = self.summary(league, event_id, ttl)
        except HttpError:
            return pd.DataFrame()
        rows = []
        for team_block in s.get("rosters", []) or []:
            side = team_block.get("homeAway")
            tname = self.reg.canon_or_raw(team_block.get("team", {}).get("displayName", ""))
            for p in team_block.get("roster", []) or []:
                ath = p.get("athlete", {}) or {}
                rows.append({
                    "team": tname, "side": side,
                    "player": ath.get("displayName"), "player_id": ath.get("id"),
                    "starter": bool(p.get("starter")),
                    "position": (p.get("position") or {}).get("abbreviation"),
                    "subbed_in": bool(p.get("subbedIn")), "subbed_out": bool(p.get("subbedOut")),
                })
        return pd.DataFrame(rows)

    def card_events(self, league: str, event_id: str, ttl: float = -1) -> pd.DataFrame:
        try:
            s = self.summary(league, event_id, ttl)
        except HttpError:
            return pd.DataFrame()
        rows = []
        for e in s.get("keyEvents", []) or []:
            typ = ((e.get("type") or {}).get("text") or "").lower()
            if "card" not in typ:
                continue
            parts = e.get("participants") or []
            player = parts[0].get("athlete", {}).get("displayName") if parts else None
            rows.append({
                "event_id": event_id,
                "team": self.reg.canon_or_raw((e.get("team") or {}).get("displayName", "")),
                "player": player,
                "card": "red" if "red" in typ else "yellow",
                "second_yellow": "second" in typ or "yellow/red" in typ,
                "minute": _minute((e.get("clock") or {}).get("displayValue")),
            })
        return pd.DataFrame(rows)

    def referee(self, league: str, event_id: str, ttl: float = 3600) -> str | None:
        try:
            s = self.summary(league, event_id, ttl)
        except HttpError:
            return None
        for o in (s.get("gameInfo") or {}).get("officials", []) or []:
            pos = ((o.get("position") or {}).get("name") or "").lower()
            if "referee" in pos and "assistant" not in pos and "video" not in pos:
                return o.get("displayName") or o.get("fullName")
        return None

    def recent_matches(self, leagues: list[str], days_back: int = 21, days_fwd: int = 10) -> pd.DataFrame:
        """多个赛事的近期比赛（算休息天数、赛程密度用）。"""
        today = datetime.now(timezone.utc).date()
        frames = [self.events_df(lg, today - timedelta(days=days_back), today + timedelta(days=days_fwd))
                  for lg in leagues]
        frames = [f for f in frames if not f.empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
