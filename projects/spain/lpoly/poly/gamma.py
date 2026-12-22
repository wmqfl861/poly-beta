"""Polymarket Gamma API：找到西甲（lal）/ 西乙（es2）的比赛事件和盘口（只读，无需 key）。

发现顺序：config 里手填的 tag_id → /sports 里该联赛的 series / 专属 tag → 按事件 slug 前缀过滤。
同一场比赛的附属事件（如 -more-markets，单队大小、正确比分等）按 gameId 一并抓取。
"""
from __future__ import annotations

import json
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import pandas as pd
from dateutil import parser as dtparser

from ..teams import TeamRegistry
from ..util.http import Http, HttpError

log = logging.getLogger(__name__)

_SPLIT = re.compile(r"\s+(?:vs\.?|v\.?|–|—|-)\s+", flags=re.I)
_BASE = re.compile(r"^(.+?-\d{4}-\d{2}-\d{2})")
# 附属事件标题的尾巴（“A vs. B - More Markets”“… - First to Score” 等），解析队名前去掉
_TITLE_TAIL = re.compile(r"\s+[-–—]\s+(?:more markets|first to score|total corners|corners|halftime result|half[- ]time result|"
                         r"exact score|correct score|player props|cards|team totals?)\b.*$", flags=re.I)


def base_slug_of(slug: str) -> str:
    """同一场比赛的所有事件（主事件、-more-markets、-total-corners、-first-to-score、-halftime-result……）
    共用日期之前的部分：日期之后的任何后缀都算同一场（P0-2）。"""
    m = _BASE.match(str(slug or ""))
    return m.group(1) if m else str(slug or "")


def _loads(x):
    if isinstance(x, str):
        try:
            return json.loads(x)
        except ValueError:
            return []
    return x or []


def _ts(x) -> datetime | None:
    if not x:
        return None
    try:
        d = dtparser.parse(str(x))
    except (ValueError, OverflowError):
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return d.astimezone(timezone.utc)


@dataclass
class PMGame:
    div: str
    title: str
    home_raw: str
    away_raw: str
    home: str | None
    away: str | None
    kickoff: datetime | None
    game_id: str | None
    slugs: list[str] = field(default_factory=list)
    markets: list[dict] = field(default_factory=list)
    home_abbr: str | None = None      # 事件 teams[].abbreviation（胜负盘 slug 以缩写结尾，用来判断盘口归属，P0-1）
    away_abbr: str | None = None


class Gamma:
    def __init__(self, http: Http, registry: TeamRegistry, base: str = "https://gamma-api.polymarket.com"):
        self.http = http
        self.reg = registry
        self.base = base.rstrip("/")

    def sports(self) -> list[dict]:
        return self.http.get_json(f"{self.base}/sports", ttl=24 * 3600)

    def _events_by_tag(self, tag_id: int, pages: int = 10) -> list[dict]:
        out = []
        for p in range(pages):
            batch = self.http.get_json(f"{self.base}/events", params={
                "tag_id": tag_id, "closed": "false", "limit": 100, "offset": 100 * p}, ttl=300)
            batch = batch if isinstance(batch, list) else batch.get("data", [])
            out += batch
            if len(batch) < 100:
                break
        return out

    def _events_keyset(self, pages: int = 10, **params) -> list[dict]:
        out, cursor = [], None
        for _ in range(pages):
            q = dict(params, limit=100)
            if cursor:
                q["after_cursor"] = cursor
            data = self.http.get_json(f"{self.base}/events/keyset", params=q, ttl=300)
            if isinstance(data, list):
                return out + data
            out += data.get("events") or data.get("data") or []
            cursor = data.get("next_cursor")
            if not cursor:
                break
        return out

    def league_events(self, code: str, tag_id: int | None = None) -> list[dict]:
        events: list[dict] = []
        if tag_id:
            events = self._events_by_tag(int(tag_id))
        else:
            try:
                sports = self.sports()
            except HttpError as e:
                log.warning("Gamma /sports 失败：%s", e)
                sports = []
            entry = next((s for s in sports if str(s.get("sport", "")).lower() == code), None)
            if entry and entry.get("series"):
                for sid in str(entry["series"]).split(","):
                    try:
                        events += self._events_keyset(series_id=int(sid), closed="false")
                    except (HttpError, ValueError) as e:
                        log.info("series %s 查询失败：%s", sid, e)
            if not events and entry and entry.get("tags"):
                freq = Counter(t for s in sports for t in str(s.get("tags", "")).split(",") if t)
                own = [t for t in str(entry["tags"]).split(",") if t and freq[t] == 1]
                for t in own or str(entry["tags"]).split(",")[-1:]:
                    events += self._events_by_tag(int(t))
            if not entry:
                log.warning("Gamma /sports 里没找到联赛代码 %s；请用 dump-sports 查 tag_id 并写进 config", code)
        return [e for e in events if str(e.get("slug", "")).startswith(f"{code}-")]

    def market_by_token(self, token_id: str) -> dict | None:
        """按代币号查盘口（已结束的盘口要加 closed=true 才查得到）。取不到返回 None。"""
        for extra in ({"closed": "true"}, {}):
            try:
                data = self.http.get_json(f"{self.base}/markets", params={"clob_token_ids": str(token_id), **extra},
                                          ttl=24 * 3600)
            except HttpError:
                continue
            for m in data if isinstance(data, list) else []:
                toks = [str(t) for t in _loads(m.get("clobTokenIds"))]
                if str(token_id) in toks:
                    return m
        return None

    def companion_events(self, game_id: str | None, slug: str) -> list[dict]:
        if game_id:
            try:
                return self._events_keyset(pages=2, game_id=int(game_id))
            except (HttpError, ValueError):
                pass
        out = []
        for suffix in ("-more-markets",):
            try:
                data = self.http.get_json(f"{self.base}/events", params={"slug": slug + suffix}, ttl=300)
                out += data if isinstance(data, list) else []
            except HttpError:
                continue
        return out

    def games(self, div: str, code: str, tag_id: int | None = None, lookahead_days: int = 8,
              with_companions: bool = True) -> list[PMGame]:
        now = datetime.now(timezone.utc)
        horizon = now + timedelta(days=lookahead_days)
        by_key: dict[str, PMGame] = {}
        for ev in self.league_events(code, tag_id):
            slug = str(ev.get("slug", ""))
            base_slug = base_slug_of(slug)
            markets = ev.get("markets") or []
            if not markets or not re.search(r"\d{4}-\d{2}-\d{2}", slug + " " + str(ev.get("title", ""))) \
                    and not any(m.get("gameStartTime") or m.get("gameId") for m in markets):
                continue   # 冠军、射手榜等长期盘口，不是单场比赛
            # gameId 现在只在事件级有值（盘口级是 null）
            game_id = str(ev["gameId"]) if ev.get("gameId") else \
                next((str(m.get("gameId")) for m in markets if m.get("gameId")), None)
            kickoff = None
            for m in markets:
                kickoff = _ts(m.get("gameStartTime")) or _ts(m.get("eventStartTime"))
                if kickoff:
                    break
            kickoff = kickoff or _ts(ev.get("startTime")) or _ts(ev.get("endDate"))
            if kickoff and not (now - timedelta(hours=3) <= kickoff <= horizon):
                continue
            key = base_slug
            g = by_key.get(key)
            title = _TITLE_TAIL.sub("", str(ev.get("title", "")))
            has_teams = self._has_teams(ev)
            if g is None:
                home_raw, away_raw = self._teams_from_event(ev, title)
                if not away_raw:
                    continue
                h_ab, a_ab = self._abbrs(ev)
                g = PMGame(div=div, title=title, home_raw=home_raw, away_raw=away_raw,
                           home=self.reg.canon(home_raw), away=self.reg.canon(away_raw),
                           kickoff=kickoff, game_id=game_id, home_abbr=h_ab, away_abbr=a_ab)
                g._from_teams = has_teams
                by_key[key] = g
            elif has_teams and not getattr(g, "_from_teams", False):
                # 第一次遇到带 teams 的事件时再填原名和缩写（标题解析出来的不可靠）
                g.home_raw, g.away_raw = self._teams_from_event(ev, title)
                g.home, g.away = self.reg.canon(g.home_raw), self.reg.canon(g.away_raw)
                g.home_abbr, g.away_abbr = self._abbrs(ev)
                g._from_teams = True
            g.game_id = g.game_id or game_id
            g.kickoff = g.kickoff or kickoff
            g.slugs.append(slug)
            g.markets += markets
        if with_companions:
            for g in by_key.values():
                seen = set(g.slugs)
                for ev in self.companion_events(g.game_id, g.slugs[0]):
                    if ev.get("slug") in seen:
                        continue
                    seen.add(ev.get("slug"))
                    g.slugs.append(ev.get("slug"))
                    g.markets += ev.get("markets") or []
        for g in by_key.values():   # 去重
            uniq = {}
            for m in g.markets:
                uniq[str(m.get("id") or m.get("conditionId") or m.get("question"))] = m
            g.markets = list(uniq.values())
        return list(by_key.values())

    @staticmethod
    def _has_teams(ev: dict) -> bool:
        teams = ev.get("teams") or []
        return isinstance(teams, list) and len(teams) == 2 and all(isinstance(t, dict) for t in teams)

    @staticmethod
    def _abbrs(ev: dict) -> tuple[str | None, str | None]:
        teams = ev.get("teams") or []
        if not (isinstance(teams, list) and len(teams) == 2 and all(isinstance(t, dict) for t in teams)):
            return None, None
        h = next((t for t in teams if t.get("ordering") == "home"), teams[0])
        a = next((t for t in teams if t.get("ordering") == "away"), teams[1])
        return (str(h.get("abbreviation")).lower() if h.get("abbreviation") else None,
                str(a.get("abbreviation")).lower() if a.get("abbreviation") else None)

    @staticmethod
    def _teams_from_event(ev: dict, title: str) -> tuple[str, str]:
        teams = ev.get("teams") or []
        if isinstance(teams, list) and len(teams) == 2 and all(isinstance(t, dict) for t in teams):
            h = next((t for t in teams if t.get("ordering") == "home"), teams[0])
            a = next((t for t in teams if t.get("ordering") == "away"), teams[1])
            return str(h.get("name", "")), str(a.get("name", ""))
        clean = _TITLE_TAIL.sub("", title)
        clean = re.sub(r"\s*(odds|&|predictions).*$", "", clean, flags=re.I)
        parts = _SPLIT.split(clean, maxsplit=1)
        if len(parts) == 2:
            return parts[0].strip(), parts[1].strip()
        return title, ""


def games_to_frame(games: list[PMGame]) -> pd.DataFrame:
    return pd.DataFrame([{"div": g.div, "home": g.home, "away": g.away, "home_raw": g.home_raw,
                          "away_raw": g.away_raw, "kickoff": g.kickoff, "n_markets": len(g.markets),
                          "slug": g.slugs[0] if g.slugs else None} for g in games])
