"""API-Football（api-sports.io）免费档客户端：100 次/天、约 10 次/分钟，开放全部端点。

用到的端点：
  /fixtures?league=&season=&from=&to=     赛程
  /fixtures?ids=a-b-c（最多 20 个）        赛后详情：事件（红黄牌时刻）、首发、统计
  /injuries?league=&season=&date=          伤停（type: Missing Fixture / Questionable；reason 含 Suspended）
  /fixtures/lineups?fixture=               首发（开球前约 20–40 分钟才有）
  /players?team=&season=&page=             球员赛季数据（出场分钟、评分、进球、助攻、射正、关键传球、黄红牌）
法甲 league=61，法乙 league=62；season 用赛季开始年份（2026 = 2026-27）。
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from ..teams import canonical_team

log = logging.getLogger(__name__)


class BudgetExceeded(RuntimeError):
    pass


class ApiFootball:
    def __init__(self, key: str, base_url: str = "https://v3.football.api-sports.io", daily_limit: int = 100,
                 reserve: int = 5, min_interval: float = 6.5, state_file: str | Path = "data/api_football_budget.json",
                 cache_dir: str | Path = "data/cache/api_football", session=None):
        if not key:
            raise ValueError("API-Football key 未配置（config.yaml → api_football.key）")
        self.key = key
        self.base = base_url.rstrip("/")
        self.daily_limit = daily_limit
        self.reserve = reserve
        self.min_interval = min_interval
        self.state_file = Path(state_file)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.s = session or requests.Session()
        self._last = 0.0

    # ---------- 额度 ----------
    def _state(self) -> dict:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        try:
            st = json.loads(self.state_file.read_text())
        except (OSError, ValueError):
            st = {}
        if st.get("date") != today:
            st = {"date": today, "used": 0}
        return st

    def remaining(self) -> int:
        return self.daily_limit - self._state()["used"]

    def _consume(self):
        st = self._state()
        if st["used"] >= self.daily_limit - self.reserve:
            raise BudgetExceeded(f"API-Football 今日已用 {st['used']}/{self.daily_limit} 次（保留 {self.reserve} 次）")
        st["used"] += 1
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        self.state_file.write_text(json.dumps(st))

    # ---------- 请求 ----------
    def get(self, endpoint: str, params: dict | None = None, cache_minutes: float = 0) -> dict:
        params = params or {}
        ckey = self.cache_dir / (endpoint.strip("/").replace("/", "_") + "_" +
                                 "_".join(f"{k}-{v}" for k, v in sorted(params.items())) + ".json")
        if cache_minutes > 0 and ckey.exists():
            age = (time.time() - ckey.stat().st_mtime) / 60
            if age < cache_minutes:
                return json.loads(ckey.read_text())
        self._consume()
        wait = self.min_interval - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        r = self.s.get(f"{self.base}/{endpoint.strip('/')}", params=params,
                       headers={"x-apisports-key": self.key}, timeout=30)
        self._last = time.time()
        r.raise_for_status()
        data = r.json()
        errs = data.get("errors")
        if errs:
            raise RuntimeError(f"API-Football 返回错误: {errs}")
        if cache_minutes > 0:
            ckey.write_text(json.dumps(data))
        return data

    def status(self) -> dict:
        r = self.s.get(f"{self.base}/status", headers={"x-apisports-key": self.key}, timeout=30)
        r.raise_for_status()
        return r.json()

    # ---------- 业务方法 ----------
    def fixtures(self, league_id: int, season: int, date_from: str, date_to: str, tz: str = "Europe/Paris") -> list:
        return self.get("fixtures", {"league": league_id, "season": season, "from": date_from, "to": date_to,
                                     "timezone": tz}, cache_minutes=180)["response"]

    def fixtures_by_ids(self, ids: list[int]) -> list:
        out = []
        for k in range(0, len(ids), 20):
            chunk = "-".join(str(i) for i in ids[k:k + 20])
            out += self.get("fixtures", {"ids": chunk}, cache_minutes=60 * 24 * 30)["response"]
        return out

    def injuries(self, league_id: int, season: int, date: str) -> list:
        return self.get("injuries", {"league": league_id, "season": season, "date": date}, cache_minutes=120)["response"]

    def lineups(self, fixture_id: int) -> list:
        return self.get("fixtures/lineups", {"fixture": fixture_id}, cache_minutes=10)["response"]

    def recent_league_fixtures(self, league_id: int, season: int, last: int = 20) -> list:
        """联赛最近 N 场（含比分）。配合 fixtures_by_ids 取球员单场数据，用于状态系数。"""
        return self.get("fixtures", {"league": league_id, "season": season, "last": last},
                        cache_minutes=60 * 12)["response"]

    def fixtures_on_date(self, date: str) -> list:
        """某一天全球所有比赛（含欧战、杯赛），用于计算休息天数。过去的日期长期缓存。"""
        past = date < datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return self.get("fixtures", {"date": date}, cache_minutes=60 * 24 * 60 if past else 120)["response"]

    def team_players(self, team_id: int, season: int, max_pages: int = 4) -> list:
        out, page = [], 1
        while page <= max_pages:
            data = self.get("players", {"team": team_id, "season": season, "page": page}, cache_minutes=60 * 24 * 6)
            out += data["response"]
            total = (data.get("paging") or {}).get("total", 1)
            if page >= total:
                break
            page += 1
        return out


# ---------- 解析为表格 ----------
def fixtures_to_df(fixtures: list, league: str) -> pd.DataFrame:
    rows = []
    for f in fixtures:
        fx, teams, goals = f.get("fixture", {}), f.get("teams", {}), f.get("goals", {})
        h, a = teams.get("home", {}), teams.get("away", {})
        rows.append({
            "league": league,
            "fixture_id": fx.get("id"),
            "kickoff": pd.to_datetime(fx.get("date"), utc=True, errors="coerce"),
            "status": (fx.get("status") or {}).get("short"),
            "referee": fx.get("referee"),
            "home_id": h.get("id"), "away_id": a.get("id"),
            "home_api": h.get("name"), "away_api": a.get("name"),
            "home": canonical_team(h.get("name", "")) or h.get("name"),
            "away": canonical_team(a.get("name", "")) or a.get("name"),
            "hg": goals.get("home"), "ag": goals.get("away"),
        })
    return pd.DataFrame(rows)


def injuries_to_availability(injuries: list) -> pd.DataFrame:
    """伤停 → 每名球员的状态与出场概率。"""
    rows = []
    for it in injuries:
        p, t, fx = it.get("player", {}), it.get("team", {}), it.get("fixture", {})
        typ = (p.get("type") or "").lower()
        reason = p.get("reason") or ""
        if "suspend" in reason.lower() or "card" in reason.lower():
            status = "suspended"
        elif "missing" in typ:
            status = "out"
        elif "question" in typ or "doubt" in typ:
            status = "doubtful"
        else:
            status = "doubtful"
        rows.append({
            "fixture_id": fx.get("id"),
            "team": canonical_team(t.get("name", "")) or t.get("name"),
            "player_id": p.get("id"),
            "name": p.get("name"),
            "status": status,
            "reason": reason,
            "source": "api-football",
        })
    return pd.DataFrame(rows)


def lineups_to_dict(lineups: list) -> dict:
    """{标准队名: {'starting': [player_id], 'bench': [player_id], 'formation': str}}"""
    out = {}
    for lu in lineups:
        team = canonical_team((lu.get("team") or {}).get("name", "")) or (lu.get("team") or {}).get("name")
        out[team] = {
            "starting": [x["player"]["id"] for x in lu.get("startXI") or [] if x.get("player")],
            "bench": [x["player"]["id"] for x in lu.get("substitutes") or [] if x.get("player")],
            "formation": lu.get("formation"),
        }
    return out


def players_to_df(players: list, team_id: int, league_id: int, team_matches: int) -> pd.DataFrame:
    rows = []
    for it in players:
        pl = it.get("player", {})
        for st in it.get("statistics") or []:
            if (st.get("team") or {}).get("id") != team_id or (st.get("league") or {}).get("id") != league_id:
                continue
            g = st.get("games") or {}
            shots = st.get("shots") or {}
            goals = st.get("goals") or {}
            passes = st.get("passes") or {}
            cards = st.get("cards") or {}
            try:
                rating = float(g.get("rating")) if g.get("rating") else None
            except (TypeError, ValueError):
                rating = None
            rows.append({
                "team": canonical_team((st.get("team") or {}).get("name", "")) or (st.get("team") or {}).get("name"),
                "player_id": pl.get("id"),
                "name": pl.get("name"),
                "position": g.get("position"),
                "minutes": g.get("minutes") or 0,
                "appearances": g.get("appearences") or g.get("appearances") or 0,
                "rating": rating,
                "goals": goals.get("total") or 0,
                "assists": goals.get("assists") or 0,
                "shots_on": shots.get("on") or 0,
                "key_passes": passes.get("key") or 0,
                "yellow": cards.get("yellow") or 0,
                "red": (cards.get("red") or 0) + (cards.get("yellowred") or 0),
                "injured_flag": pl.get("injured"),
                "team_matches": team_matches,
            })
    df = pd.DataFrame(rows)
    if not df.empty:
        # 同一球员可能有多条（转会等），按分钟取最大的一条
        df = df.sort_values("minutes", ascending=False).drop_duplicates("player_id")
    return df


def yellow_card_risk(players_df: pd.DataFrame) -> pd.DataFrame:
    """LFP 自 2025-26 起：累计 5 张黄牌自动停赛 1 场。返回"再吃一张黄牌就停赛"的球员（仅提示用）。"""
    if players_df.empty or "yellow" not in players_df:
        return players_df.iloc[0:0]
    return players_df[(players_df["yellow"] % 5) == 4][["team", "player_id", "name", "yellow"]]


def red_card_minutes(fixtures_detail: list) -> list[int]:
    """从赛事事件中提取红牌（含两黄变红）发生的分钟，用于重估红牌时刻分布。"""
    out = []
    for f in fixtures_detail:
        for ev in f.get("events") or []:
            detail = (ev.get("detail") or "").lower()
            if ev.get("type") == "Card" and ("red" in detail or "second yellow" in detail):
                t = (ev.get("time") or {}).get("elapsed")
                if t is not None:
                    out.append(int(t))
    return out


def player_match_stats(fixtures_detail: list) -> pd.DataFrame:
    """fixtures?ids= 返回的单场球员数据 → 每名球员每场一行。"""
    rows = []
    for f in fixtures_detail:
        fx = f.get("fixture") or {}
        for block in f.get("players") or []:
            team = canonical_team((block.get("team") or {}).get("name", "")) or (block.get("team") or {}).get("name")
            for p in block.get("players") or []:
                st = (p.get("statistics") or [{}])[0] or {}
                g = st.get("games") or {}
                try:
                    rating = float(g.get("rating")) if g.get("rating") else None
                except (TypeError, ValueError):
                    rating = None
                rows.append({
                    "player_id": (p.get("player") or {}).get("id"),
                    "name": (p.get("player") or {}).get("name"),
                    "team": team,
                    "fixture_id": fx.get("id"),
                    "date": pd.to_datetime(fx.get("date"), utc=True, errors="coerce"),
                    "minutes": g.get("minutes") or 0,
                    "rating": rating,
                    "goals": (st.get("goals") or {}).get("total") or 0,
                    "assists": (st.get("goals") or {}).get("assists") or 0,
                    "shots_on": (st.get("shots") or {}).get("on") or 0,
                    "key_passes": (st.get("passes") or {}).get("key") or 0,
                })
    return pd.DataFrame(rows)


def last_match_times(day_fixtures: list, team_ids: set, before: datetime) -> dict:
    """在若干天的全部赛程里找每支球队 before 之前最近一场比赛的开球时间（任何赛事）。"""
    out: dict = {}
    for f in day_fixtures:
        fx = f.get("fixture") or {}
        when = pd.to_datetime(fx.get("date"), utc=True, errors="coerce")
        if pd.isna(when) or when.to_pydatetime() >= before:
            continue
        status = (fx.get("status") or {}).get("short")
        if status in ("PST", "CANC", "ABD", "TBD", "NS"):
            continue
        for side in ("home", "away"):
            tid = ((f.get("teams") or {}).get(side) or {}).get("id")
            if tid in team_ids and (tid not in out or when.to_pydatetime() > out[tid]):
                out[tid] = when.to_pydatetime()
    return out
