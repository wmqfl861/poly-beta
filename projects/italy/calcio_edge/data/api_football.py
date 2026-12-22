"""API-Football（api-sports.io v3）免费档客户端：赛程（含裁判）、伤停名单、官方首发、球员赛季数据。

- key 放在请求头 x-apisports-key（环境变量 API_FOOTBALL_KEY）。免费档每天 100 次，另有每分钟上限，
  这里默认每次请求间隔 6.5 秒、每次运行最多 90 次。
- 免费档能查哪些赛季以官方说明为准。查不到时接口照样返回 200，但 errors 字段非空（例如套餐限制），
  这里会原样抛出 ApiFootballError，不会静默返回空结果。
- /injuries 只给“当前”的伤停，不保留历史：要想以后回测新闻层，就得从现在起每天存一份（cli news 会自动存）。
- 本文件按官方文档的返回格式编写，测试用的是模拟数据；首次使用先跑一次 cli news 看看输出是否合理。
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Callable

import pandas as pd
import requests

BASE = "https://v3.football.api-sports.io"
LEAGUE_IDS = {"serie_a": 135, "serie_b": 136}
POSITION = {"Goalkeeper": "G", "Defender": "D", "Midfielder": "M", "Attacker": "F", "G": "G", "D": "D", "M": "M", "F": "F"}
SUSPENSION_WORDS = ("suspen", "red card", "yellow card", "squalific")

Getter = Callable[[str, dict, dict, float], tuple[dict, dict]]


class ApiFootballError(RuntimeError):
    pass


def season_of(date) -> int:
    """API-Football 的赛季参数是赛季开始的年份：2026/27 赛季 = 2026。"""
    d = pd.Timestamp(date)
    return d.year if d.month >= 7 else d.year - 1


def _requests_get(url: str, params: dict, headers: dict, timeout: float) -> tuple[dict, dict]:
    r = requests.get(url, params=params, headers=headers, timeout=timeout)
    r.raise_for_status()
    return r.json(), {k.lower(): v for k, v in r.headers.items()}


class ApiFootball:
    def __init__(self, key: str, budget: int = 90, min_interval: float = 6.5, timeout: float = 20.0, getter: Getter | None = None) -> None:
        if not key:
            raise ApiFootballError("没有 API_FOOTBALL_KEY")
        self.key, self.budget, self.min_interval, self.timeout = key, budget, min_interval, timeout
        self._get = getter or _requests_get
        self.used = 0
        self.remaining: str | None = None
        self._last = 0.0

    def get(self, path: str, **params) -> tuple[list, dict]:
        if self.used >= self.budget:
            raise ApiFootballError(f"本次运行的请求预算 {self.budget} 次已用完（免费档每天 100 次）")
        wait = self.min_interval - (time.time() - self._last)
        if wait > 0 and self.used:
            time.sleep(wait)
        self._last = time.time()
        js, headers = self._get(f"{BASE}/{path.lstrip('/')}", params, {"x-apisports-key": self.key}, self.timeout)
        self.used += 1
        self.remaining = headers.get("x-ratelimit-requests-remaining", self.remaining)
        if js.get("errors"):
            raise ApiFootballError(f"{path} {params}: {js['errors']}")
        return js.get("response") or [], js.get("paging") or {}

    def get_all(self, path: str, **params) -> list:
        out, page = [], 1
        while True:
            resp, paging = self.get(path, page=page, **params)
            out.extend(resp)
            if page >= int(paging.get("total") or 1):
                return out
            page += 1

    # ---- 业务接口 ------------------------------------------------------------
    def fixtures(self, league: str, date_from, date_to, season: int | None = None) -> pd.DataFrame:
        season = season or season_of(date_from)
        resp, _ = self.get("fixtures", league=LEAGUE_IDS[league], season=season,
                           **{"from": str(pd.Timestamp(date_from).date()), "to": str(pd.Timestamp(date_to).date())})
        return parse_fixtures(resp).assign(league=league)

    def injuries(self, league: str, date, season: int | None = None) -> pd.DataFrame:
        resp, _ = self.get("injuries", league=LEAGUE_IDS[league], season=season or season_of(date), date=str(pd.Timestamp(date).date()))
        return parse_injuries(resp)

    def lineups(self, fixture_id: int) -> dict:
        resp, _ = self.get("fixtures/lineups", fixture=int(fixture_id))
        return parse_lineups(resp)

    def player_stats(self, league: str, team_id: int, season: int, cache_dir: str | Path | None = None, max_age_days: float = 7.0) -> pd.DataFrame:
        """球员本赛季联赛数据（分页，每队约 2–3 次请求），按队缓存 max_age_days 天。"""
        cache = Path(cache_dir) / f"players_{league}_{season}_{team_id}.json" if cache_dir else None
        if cache and cache.exists() and time.time() - cache.stat().st_mtime < max_age_days * 86400:
            resp = json.loads(cache.read_text("utf-8"))
        else:
            resp = self.get_all("players", team=int(team_id), league=LEAGUE_IDS[league], season=season)
            if cache:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(resp, ensure_ascii=False), "utf-8")
        return parse_player_stats(resp, LEAGUE_IDS[league], int(team_id))


# ----------------------------------------------------------------------------
# 解析
# ----------------------------------------------------------------------------

def _utc(value):
    if not value:
        return pd.NaT
    t = pd.Timestamp(value)
    return t.tz_convert(None) if t.tzinfo is not None else t


FIXTURE_COLUMNS = ["fixture_id", "kickoff", "status", "referee", "round", "home_id", "home", "away_id", "away"]


def parse_fixtures(resp: list) -> pd.DataFrame:
    rows = []
    for it in resp:
        fx, lg, tm = it.get("fixture") or {}, it.get("league") or {}, it.get("teams") or {}
        h, a = tm.get("home") or {}, tm.get("away") or {}
        rows.append({
            "fixture_id": fx.get("id"), "kickoff": _utc(fx.get("date")), "status": (fx.get("status") or {}).get("short"),
            "referee": fx.get("referee"), "round": lg.get("round"),
            "home_id": h.get("id"), "home": h.get("name"), "away_id": a.get("id"), "away": a.get("name"),
        })
    return pd.DataFrame(rows, columns=FIXTURE_COLUMNS)


INJURY_COLUMNS = ["fixture_id", "kickoff", "team_id", "team", "player_id", "player", "type", "reason", "suspended"]


def parse_injuries(resp: list) -> pd.DataFrame:
    rows = []
    for it in resp:
        p, t, fx = it.get("player") or {}, it.get("team") or {}, it.get("fixture") or {}
        reason = p.get("reason") or ""
        rows.append({
            "fixture_id": fx.get("id"), "kickoff": _utc(fx.get("date")), "team_id": t.get("id"), "team": t.get("name"),
            "player_id": p.get("id"), "player": p.get("name"), "type": p.get("type") or "", "reason": reason,
            "suspended": any(w in reason.lower() for w in SUSPENSION_WORDS),
        })
    return pd.DataFrame(rows, columns=INJURY_COLUMNS)


def parse_lineups(resp: list) -> dict:
    """{team_id: {'team', 'formation', 'starters': [(player_id, name, pos)], 'subs': [...]}}"""
    out = {}
    for it in resp:
        t = it.get("team") or {}

        def plist(key):
            return [((x.get("player") or {}).get("id"), (x.get("player") or {}).get("name"), (x.get("player") or {}).get("pos"))
                    for x in it.get(key) or []]

        out[t.get("id")] = {"team": t.get("name"), "formation": it.get("formation"), "starters": plist("startXI"), "subs": plist("substitutes")}
    return out


STATS_COLUMNS = ["player_id", "player", "team_id", "team", "position", "apps", "starts", "minutes", "goals", "assists", "shots"]


def parse_player_stats(resp: list, league_id: int | None = None, team_id: int | None = None) -> pd.DataFrame:
    """每名球员取该联赛、该队的那条统计（赛季中转会的球员会有多条）。"""
    rows = []
    for it in resp:
        p = it.get("player") or {}
        for st in it.get("statistics") or []:
            lg, tm = st.get("league") or {}, st.get("team") or {}
            if (league_id and lg.get("id") not in (None, league_id)) or (team_id and tm.get("id") not in (None, team_id)):
                continue
            g, gl, sh = st.get("games") or {}, st.get("goals") or {}, st.get("shots") or {}
            rows.append({
                "player_id": p.get("id"), "player": p.get("name"), "team_id": tm.get("id"), "team": tm.get("name"),
                "position": POSITION.get(g.get("position") or "", "M"),
                "apps": g.get("appearences") or 0,  # 官方字段名就是这个拼写
                "starts": g.get("lineups") or 0, "minutes": g.get("minutes") or 0,
                "goals": gl.get("total") or 0, "assists": gl.get("assists") or 0, "shots": sh.get("total") or 0,
            })
    df = pd.DataFrame(rows, columns=STATS_COLUMNS)
    return df.drop_duplicates("player_id", keep="first").reset_index(drop=True)


PRIOR_ATT_PER90 = {"G": 0.0, "D": 0.06, "M": 0.15, "F": 0.35}
DEF_VALUE = {"G": 1.0, "D": 0.7, "M": 0.4, "F": 0.1}


def player_values(stats: pd.DataFrame, prior_minutes: float = 900.0, assist_weight: float = 0.7) -> pd.DataFrame:
    """把一队球员的赛季数据变成阵容强度要用的三项：

    start_share：首发占比（= 首发概率的先验）
    att_value：每 90 分钟 (进球 + 0.7·助攻)，向位置均值收缩（出场少的球员不会因一两个进球被高估）
    def_value：按位置给的防守权重（免费数据里没有可靠的个人防守指标，先用位置近似）
    """
    df = stats.copy()
    if df.empty:
        return df.assign(start_share=[], att_value=[], def_value=[])
    matches = max(1, int(df["starts"].max()), math.ceil(df["minutes"].max() / 90))
    df["start_share"] = (df["starts"] / matches).clip(0.0, 1.0)
    prior = df["position"].map(PRIOR_ATT_PER90).fillna(0.15)
    n90, k = df["minutes"] / 90.0, prior_minutes / 90.0
    df["att_value"] = (df["goals"] + assist_weight * df["assists"] + prior * k) / (n90 + k)
    df["def_value"] = df["position"].map(DEF_VALUE).fillna(0.4)
    return df


__all__ = [
    "ApiFootball", "ApiFootballError", "LEAGUE_IDS", "season_of", "parse_fixtures", "parse_injuries",
    "parse_lineups", "parse_player_stats", "player_values",
]
