"""Understat（仅西甲）：比赛 xG、球员赛季数据、单场名单（出场分钟、黄红牌、xG、xA）。

新版网站用 /getLeagueData/{联赛}/{赛季} 这类 JSON 接口（需要 X-Requested-With 与 Referer 头）；
旧版把数据写在页面脚本里（JSON.parse('...')）。两种都支持，先试新接口。
请控制频率（默认每 3 秒一次），并只抓自己需要的数据。
"""
from __future__ import annotations

import codecs
import json
import logging
import re

import numpy as np
import pandas as pd

from ..teams import TeamRegistry
from ..util.http import Http, HttpError

log = logging.getLogger(__name__)

_VAR_RE = r"var\s+{name}\s*=\s*JSON\.parse\('(.*?)'\)"


def _decode_js_json(s: str):
    raw = codecs.escape_decode(s.encode("utf-8"))[0].decode("utf-8", errors="replace")
    return json.loads(raw)


class Understat:
    def __init__(self, http: Http, registry: TeamRegistry, base: str = "https://understat.com",
                 league: str = "La_liga", min_interval: float = 3.0):
        self.http = http
        self.reg = registry
        self.base = base.rstrip("/")
        self.league = league
        host = self.base.split("//", 1)[-1].split("/", 1)[0]
        http.set_min_interval(host, min_interval)
        self.fails = 0                    # 连续失败次数
        self.down: str | None = None      # 连续失败两次后记下原因，本次运行不再请求

    def _xhr_headers(self, referer: str) -> dict:
        return {"X-Requested-With": "XMLHttpRequest", "Referer": referer,
                "Accept": "application/json, text/javascript, */*; q=0.01"}

    def _page_vars(self, url: str, names: list[str], ttl: float) -> dict:
        r = self.http.get(url, ttl=ttl)
        if r is None or r.status_code != 200:
            raise HttpError(f"understat page {url} failed")
        html = r.text
        out = {}
        for n in names:
            m = re.search(_VAR_RE.format(name=n), html, flags=re.S)
            if m:
                out[n] = _decode_js_json(m.group(1))
        if not out:
            self.http.forget(url)         # 页面改版或验证页：不要缓存
            raise HttpError(f"understat: no data vars in {url}")
        return out

    # ---------- 联赛 ----------
    def league_data(self, season: int, current: bool = False) -> dict:
        if self.down:
            raise HttpError(self.down)
        ttl = 6 * 3600 if current else -1
        api = f"{self.base}/getLeagueData/{self.league}/{season}"
        page = f"{self.base}/league/{self.league}/{season}"
        try:
            data = self.http.get_json(api, headers=self._xhr_headers(page), ttl=ttl)
            if isinstance(data, dict) and ("dates" in data or "players" in data):
                self.fails = 0
                return data
        except HttpError as e:
            log.debug("understat API 不可用，改用页面解析：%s", e)
        try:
            v = self._page_vars(page, ["datesData", "teamsData", "playersData"], ttl)
        except HttpError as e:
            self.fails += 1
            if self.fails >= 2:
                self.down = f"Understat 连续 {self.fails} 次取不到数据（网站可能改版或限制了自动访问）：{e}"
                log.warning("%s。本次运行不再请求 Understat：模型只用进球拟合，球员重要性改用 ESPN 首发记录。", self.down)
            raise
        self.fails = 0
        return {"dates": v.get("datesData", []), "teams": v.get("teamsData", {}),
                "players": v.get("playersData", [])}

    def matches(self, season: int, current: bool = False) -> pd.DataFrame:
        data = self.league_data(season, current)
        rows = []
        for m in data.get("dates", []):
            try:
                rows.append({
                    "us_id": int(m["id"]),
                    "datetime": pd.to_datetime(m["datetime"]),
                    "home": self.reg.canon_or_raw(m["h"]["title"]),
                    "away": self.reg.canon_or_raw(m["a"]["title"]),
                    "is_result": bool(m.get("isResult")),
                    "hg": float(m["goals"]["h"]) if m.get("isResult") else np.nan,
                    "ag": float(m["goals"]["a"]) if m.get("isResult") else np.nan,
                    "hxg": float(m["xG"]["h"]) if m.get("isResult") and m["xG"]["h"] is not None else np.nan,
                    "axg": float(m["xG"]["a"]) if m.get("isResult") and m["xG"]["a"] is not None else np.nan,
                })
            except (KeyError, TypeError, ValueError):
                continue
        df = pd.DataFrame(rows)
        if not df.empty:
            df["date"] = df["datetime"].dt.normalize()
            df["season"] = season
        return df

    def players(self, season: int, current: bool = False) -> pd.DataFrame:
        data = self.league_data(season, current)
        df = pd.DataFrame(data.get("players", []))
        if df.empty:
            return df
        num = ["games", "time", "goals", "xG", "assists", "xA", "shots", "key_passes",
               "yellow_cards", "red_cards", "npg", "npxG", "xGChain", "xGBuildup"]
        for c in num:
            if c in df:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        # team_title 可能是 "Team A,Team B"（赛季中转会），取最后一个
        df["team"] = df["team_title"].astype(str).str.split(",").str[-1].map(self.reg.canon_or_raw)
        df["season"] = season
        return df

    # ---------- 单场名单 ----------
    def match_rosters(self, match_id: int) -> pd.DataFrame:
        page = f"{self.base}/match/{match_id}"
        data = None
        try:
            js = self.http.get_json(f"{self.base}/getMatchData/{match_id}",
                                    headers=self._xhr_headers(page), ttl=-1)
            data = js.get("rosters") if isinstance(js, dict) else None
        except HttpError:
            data = None
        if not data:
            data = self._page_vars(page, ["rostersData"], ttl=-1).get("rostersData")
        rows = []
        for side in ("h", "a"):
            for p in (data or {}).get(side, {}).values():
                rows.append({
                    "us_match_id": match_id, "side": side,
                    "player_id": int(p.get("player_id", 0) or 0), "player": p.get("player"),
                    "position": p.get("position"), "minutes": float(p.get("time", 0) or 0),
                    "goals": float(p.get("goals", 0) or 0), "assists": float(p.get("assists", 0) or 0),
                    "xg": float(p.get("xG", 0) or 0), "xa": float(p.get("xA", 0) or 0),
                    "yellow": int(p.get("yellow_card", 0) or 0), "red": int(p.get("red_card", 0) or 0),
                    "subbed_in": int(p.get("roster_in", 0) or 0) > 0,
                })
        return pd.DataFrame(rows)


def attach_xg(results: pd.DataFrame, us: pd.DataFrame) -> pd.DataFrame:
    """把 Understat 的 xG 按（日期±1 天, 主队, 客队）并入 football-data 赛果。"""
    if us is None or us.empty:
        return results
    res = results.copy().reset_index(drop=True)
    for c in ("hxg", "axg"):
        if c not in res:
            res[c] = np.nan
    u = (us.dropna(subset=["hxg"])[["date", "home", "away", "hxg", "axg"]]
         .rename(columns={"date": "us_date", "hxg": "u_hxg", "axg": "u_axg"}))
    m = res[["date", "home", "away"]].reset_index().merge(u, on=["home", "away"], how="inner")
    if m.empty:
        return res
    m["dd"] = (m["us_date"] - m["date"]).abs()
    m = m[m["dd"] <= pd.Timedelta(days=1)].sort_values("dd").drop_duplicates("index")
    res.loc[m["index"].to_numpy(), "hxg"] = m["u_hxg"].to_numpy()
    res.loc[m["index"].to_numpy(), "axg"] = m["u_axg"].to_numpy()
    return res
