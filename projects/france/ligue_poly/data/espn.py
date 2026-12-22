"""ESPN 公开 JSON 接口（免 key、免注册）—— 当前赛季的球员层数据来源。

为什么用它：API-Football 免费版不开放当前赛季（实测返回 "Free plans do not have access to this season"），
所以伤停 / 首发 / 球员数据改由这里提供：

  1. 法甲 fra.1、法乙 fra.2 的赛程与 ESPN 赛事 id；
  2. 每场比赛的大名单（首发 / 替补 / 换人分钟）与球员单场数据（进球、助攻、射正、黄红牌）
     → 球员价值、近期状态；
  3. 规则推断的停赛：红牌 → 下一场自动停赛；第 5/10/15 张黄牌 → 周三纪律委员会、次周二生效后的第一场；
  4. "主力上一场不在大名单" → 缺阵信号（多为伤病，π 由本赛季数据估计）；
  5. 赛前约 1 小时公布的首发；
  6. 法国杯、欧冠、欧联、欧协联赛程 → 休息天数。

这是非官方接口：字段可能变化，解析处处容错；请求间隔 ≥ 0.35 秒，已完赛数据长期缓存。
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from ..teams import canonical_team

log = logging.getLogger(__name__)

BASE_URL = "https://site.api.espn.com/apis/site/v2/sports/soccer"
LEAGUE_SLUGS = {"F1": "fra.1", "F2": "fra.2"}
CUP_SLUGS = ("fra.coupe_de_france", "fra.super_cup")  # 法国国内赛事：红黄牌停赛与联赛互通
EURO_SLUGS = ("uefa.champions", "uefa.europa", "uefa.europa.conf")
USER_AGENT = "Mozilla/5.0 (compatible; ligue-poly/1.0; personal research)"


class CacheMiss(requests.RequestException):
    """只读缓存模式（Espn(cache_only=True)）下缓存里没有这个请求：不联网，按请求失败处理。"""


class Espn:
    def __init__(self, base_url: str = BASE_URL, min_interval: float = 0.35, cache_dir: str | Path | None = None,
                 session: requests.Session | None = None, timeout: int = 30, cache_only: bool = False):
        """cache_only=True：只读已缓存的文件（不看缓存时限）、从不联网；缓存里没有的请求抛 CacheMiss。
        给离线回测（evaluate --full --offline）和离线扫描用。"""
        self.base = base_url.rstrip("/")
        self.s = session or requests.Session()
        self.s.headers.setdefault("User-Agent", USER_AGENT)
        self.min_interval = min_interval
        self.timeout = timeout
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_only = bool(cache_only)
        self._last = 0.0
        self.calls = 0

    def _cache_path(self, path: str, params: dict) -> Path | None:
        if self.cache_dir is None:
            return None
        name = path.strip("/") + "_" + "_".join(f"{k}-{v}" for k, v in sorted(params.items()))
        return self.cache_dir / (re.sub(r"[^A-Za-z0-9_.-]", "_", name) + ".json")

    def get(self, path: str, params: dict | None = None, cache_minutes: float = 0, cache_if=None,
            refresh: bool = False, cache_valid=None) -> dict:
        """cache_if：只有 cache_if(data) 为真才写缓存（例如赛前 summary 两队首发都在才缓存，空的不缓存）；
        refresh=True：不读缓存、直接请求（照常按 cache_if 写缓存，给首发轮询用）；
        cache_valid：联网模式下缓存里的数据要满足它才直接用，否则重新请求（例如"已完赛"的 summary 不能是赛前快照）。
        只读缓存模式（cache_only）不检查 cache_valid：不能联网时，旧数据也比没有好。"""
        params = params or {}
        ckey = self._cache_path(path, params)
        if self.cache_only:
            if ckey is not None and ckey.exists():
                try:
                    return json.loads(ckey.read_text())
                except ValueError:
                    pass
            raise CacheMiss(f"ESPN 缓存里没有 {path} {params}（只读缓存模式，不联网）")
        if ckey is not None and not refresh:
            if cache_minutes > 0 and ckey.exists() and (time.time() - ckey.stat().st_mtime) / 60 < cache_minutes:
                try:
                    data = json.loads(ckey.read_text())
                    if cache_valid is None or cache_valid(data):
                        return data
                except ValueError:
                    pass
        wait = self.min_interval - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        r = self.s.get(f"{self.base}/{path.strip('/')}", params=params, timeout=self.timeout)
        self._last = time.time()
        self.calls += 1
        r.raise_for_status()
        data = r.json()
        if ckey is not None and cache_minutes > 0 and (cache_if is None or cache_if(data)):
            ckey.write_text(json.dumps(data))
        return data

    def scoreboard(self, slug: str, day: date | None = None) -> dict:
        if day is None:
            return self.get(f"{slug}/scoreboard", cache_minutes=60)
        old = day < datetime.now(timezone.utc).date() - timedelta(days=1)
        return self.get(f"{slug}/scoreboard", {"dates": day.strftime("%Y%m%d")},
                        cache_minutes=60 * 24 * 60 if old else 20)

    def year_events(self, slug: str, year: int) -> dict:
        """某赛事一个自然年的全部比赛（dates=YYYY，一次请求）。往年长期缓存，今年/明年缓存 12 小时。"""
        cur = datetime.now(timezone.utc).year
        return self.get(f"{slug}/scoreboard", {"dates": str(year), "limit": 1000},
                        cache_minutes=60 * 24 * 365 if year < cur else 60 * 12)

    def calendar(self, slug: str, season_day: date | None = None) -> list[date]:
        """某赛季有比赛的日期（scoreboard 自带的 calendar 字段）。season_day = 该赛季里任意一天，默认本赛季。"""
        sb = self.scoreboard(slug, season_day) if season_day is not None else self.scoreboard(slug)
        cal = ((sb.get("leagues") or [{}])[0]).get("calendar") or []
        out = set()
        for c in cal:
            s = c if isinstance(c, str) else (c.get("startDate") or c.get("value") if isinstance(c, dict) else None)
            ts = pd.to_datetime(s, utc=True, errors="coerce") if s else pd.NaT
            if pd.notna(ts):
                out.add(ts.date())
        return sorted(out)

    def summary(self, slug: str, event_id, final: bool = False, refresh: bool = False) -> dict:
        """final=True：已完赛（长期缓存）。赛前：只有两队首发都已公布才缓存 10 分钟——以前空的赛前数据也缓存
        10 分钟，开球前约 40 分钟首发公布后，扫描还在用 10 分钟前的空结果。refresh=True：不读缓存（首发轮询）。"""
        if final:
            # 赛前 summary（首发）与赛后 summary 是同一个缓存文件：以前赛前抓过的比赛，赛后按"已完赛"读到的一直是
            # 赛前快照（没有进球、黄红牌、出场时间），最近一轮的停赛推断与球员数据因此缺失（第 4 批发现）。
            # 现在：缓存里不是已完赛的数据就重新请求；只有已完赛的才长期缓存
            return self.get(f"{slug}/summary", {"event": event_id}, cache_minutes=60 * 24 * 365, refresh=refresh,
                            cache_if=summary_completed, cache_valid=summary_completed)
        return self.get(f"{slug}/summary", {"event": event_id}, cache_minutes=10, refresh=refresh,
                        cache_if=lambda d: len(summary_lineups(d)) >= 2)

    def cached_scoreboard_days(self, slug: str) -> list[date]:
        """缓存里已有的单日赛程（文件名 <slug>_scoreboard_dates-YYYYMMDD.json）的日期：离线补比分时代替 calendar。"""
        if self.cache_dir is None:
            return []
        out = set()
        for f in self.cache_dir.glob(f"{slug}_scoreboard_dates-*.json"):
            m = re.match(rf"{re.escape(slug)}_scoreboard_dates-(\d{{8}})\.json$", f.name)
            if m:
                try:
                    out.add(datetime.strptime(m.group(1), "%Y%m%d").date())
                except ValueError:
                    continue
        return sorted(out)

    def teams(self, slug: str) -> list[dict]:
        j = self.get(f"{slug}/teams", cache_minutes=60 * 24 * 7)
        try:
            return [t["team"] for t in j["sports"][0]["leagues"][0]["teams"]]
        except (KeyError, IndexError, TypeError):
            return []


# ---------------- 解析 ----------------
def summary_completed(summary: dict) -> bool:
    """summary 里这场比赛是否已完赛（header.competitions[0].status.type.completed）。"""
    if not isinstance(summary, dict):
        return False
    comps = (summary.get("header") or {}).get("competitions") or [{}]
    comp = comps[0] or {}
    return bool(((comp.get("status") or {}).get("type") or {}).get("completed"))


def _canon(team: dict, strict: bool = False) -> str | None:
    """ESPN 球队 → 标准队名。strict=True（欧战、杯赛）：只用 displayName 精确匹配别名表——以前匹配不上就依次退到
    shortDisplayName / name / location 并做模糊匹配，Red Star Belgrade 经 shortDisplayName 成了法乙的 Red Star。"""
    if strict:
        return canonical_team(team.get("displayName") or "", strict=True)
    for k in ("displayName", "shortDisplayName", "name", "location"):
        c = canonical_team(team.get(k) or "")
        if c:
            return c
    return None


def _num(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


EVENT_COLS = ["event_id", "league", "kickoff", "state", "completed", "status", "home", "away", "home_espn",
              "away_espn", "home_id", "away_id", "hg", "ag"]


def events_to_df(sb: dict, league: str | None = None, strict_names: bool = False) -> pd.DataFrame:
    """strict_names=True：非联赛赛事（欧战、杯赛），队名只认 displayName 的精确别名（见 _canon）。"""
    rows = []
    for e in sb.get("events") or []:
        comp = (e.get("competitions") or [{}])[0]
        st = ((e.get("status") or comp.get("status") or {}).get("type")) or {}
        sides = {c.get("homeAway"): c for c in comp.get("competitors") or []}
        h, a = sides.get("home") or {}, sides.get("away") or {}
        ht, at = h.get("team") or {}, a.get("team") or {}
        done = bool(st.get("completed"))
        rows.append({
            "event_id": str(e.get("id")), "league": league,
            "kickoff": pd.to_datetime(e.get("date"), utc=True, errors="coerce"),
            "state": st.get("state"), "completed": done, "status": st.get("name"),
            "home": _canon(ht, strict_names), "away": _canon(at, strict_names),
            "home_espn": ht.get("displayName"), "away_espn": at.get("displayName"),
            "home_id": str(ht.get("id")) if ht.get("id") else None, "away_id": str(at.get("id")) if at.get("id") else None,
            "hg": _num(h.get("score")) if done else np.nan, "ag": _num(a.get("score")) if done else np.nan,
        })
    return pd.DataFrame(rows, columns=EVENT_COLS)


def _minute(clock: dict | None, cap: float | None = 90.0) -> float | None:
    """比赛时钟 → 分钟（默认封顶 90，用来算上场时间；cap=None 保留补时，用来排进球先后）。"""
    clock = clock or {}
    v = clock.get("value")
    out = None
    if v is not None:
        try:
            out = float(v) / 60.0
        except (TypeError, ValueError):
            out = None
    if out is None:
        m = re.match(r"\s*(\d+)'?(?:\s*\+\s*(\d+))?", str(clock.get("displayValue") or ""))
        if m:
            out = float(m.group(1)) + float(m.group(2) or 0)
    if out is None:
        return None
    return min(out, cap) if cap is not None else out


def espn_position(abbr: str | None, name: str | None) -> str | None:
    """ESPN 位置 → G / D / M / F；替补（SUB）返回 None。"""
    n = (name or "").lower()
    a = (abbr or "").upper()
    if a == "SUB" or "substitute" in n:
        return None
    if a in ("G", "GK") or "goalkeeper" in n:
        return "G"
    if "defender" in n or "back" in n or a.startswith(("CD", "CB", "LB", "RB", "SW")) or "WB" in a:
        return "D"
    if "midfielder" in n or a.startswith(("DM", "CM", "AM", "LM", "RM")):
        return "M"
    if "forward" in n or "striker" in n or "wing" in n or a in ("F", "CF", "ST", "LF", "RF", "LW", "RW", "FW"):
        return "F"
    return None


PLAYER_COLS = ["event_id", "league", "date", "team", "team_id", "player_id", "name", "position", "starter",
               "subbed_in", "subbed_out", "minutes", "goals", "assists", "shots_on", "shots", "yellow", "red",
               "saves", "key_passes", "gf_on", "ga_on", "team_gf", "team_ga", "opponent"]


def summary_player_rows(summary: dict, league: str | None = None, event_id=None, kickoff=None) -> pd.DataFrame:
    """一场比赛的大名单 → 每名球员一行（只有已公布名单的比赛才有数据）。"""
    header = summary.get("header") or {}
    if event_id is None:
        event_id = header.get("id")
    if kickoff is None:
        kickoff = ((header.get("competitions") or [{}])[0]).get("date")
    when = pd.to_datetime(kickoff, utc=True, errors="coerce")
    sub_in, sub_out, red_at = {}, {}, {}
    goals_tl = []  # (分钟含补时, 得分球队 id)：ESPN 的 team 字段就是得分方（乌龙球记在受益方）
    for k in summary.get("keyEvents") or []:
        typ = json.dumps(k.get("type") or {}).lower()
        parts = [str(((p.get("athlete") or {}).get("id"))) for p in k.get("participants") or []]
        raw = _minute(k.get("clock"), cap=None)
        if k.get("scoringPlay") and not k.get("shootout") and raw is not None:
            goals_tl.append((raw, str((k.get("team") or {}).get("id"))))
            continue
        if raw is None:
            continue
        if "substitution" in typ:
            if len(parts) >= 1:
                sub_in[parts[0]] = raw
            if len(parts) >= 2:
                sub_out[parts[1]] = raw
        elif "red" in typ and parts:
            red_at[parts[0]] = raw
    team_ids = [str((ro.get("team") or {}).get("id")) for ro in summary.get("rosters") or []]
    tot = {tid: sum(1 for _, g in goals_tl if g == tid) for tid in team_ids}
    names = {str((ro.get("team") or {}).get("id")): (_canon(ro.get("team") or {}) or (ro.get("team") or {}).get("displayName"))
             for ro in summary.get("rosters") or []}
    rows = []
    for ro in summary.get("rosters") or []:
        team_obj = ro.get("team") or {}
        team = _canon(team_obj) or team_obj.get("displayName")
        tid = str(team_obj.get("id"))
        opp_id = next((t for t in team_ids if t != tid), None)
        for p in ro.get("roster") or []:
            ath = p.get("athlete") or {}
            pid = str(ath.get("id") or "")
            if not pid.isdigit():
                continue
            stats = {s.get("name"): s.get("value") for s in p.get("stats") or []}
            starter, s_in, s_out = bool(p.get("starter")), bool(p.get("subbedIn")), bool(p.get("subbedOut"))
            if starter:
                start = 0.0
            elif s_in:
                start = sub_in.get(pid, 70.0)
            else:
                start = None
            gf_on = ga_on = 0
            if start is None:
                minutes = 0.0
            else:
                end = min(sub_out.get(pid, 1e9 if not s_out else 65.0), red_at.get(pid, 1e9))  # 1e9 = 踢到终场
                minutes = max(0.0, min(end, 90.0) - min(start, 90.0))
                for m, g in goals_tl:
                    if start < m <= end or (start == 0 and m == 0):
                        gf_on += g == tid
                        ga_on += g == opp_id
            pos = p.get("position") or {}
            rows.append({
                "event_id": str(event_id), "league": league, "date": when, "team": team,
                "team_id": str(team_obj.get("id")) if team_obj.get("id") else None, "player_id": int(pid),
                "name": ath.get("displayName") or ath.get("fullName"),
                "position": espn_position(pos.get("abbreviation"), pos.get("name")),
                "starter": starter, "subbed_in": s_in, "subbed_out": s_out, "minutes": round(minutes, 1),
                "goals": _num(stats.get("totalGoals")) if stats.get("totalGoals") is not None else 0.0,
                "assists": _num(stats.get("goalAssists")) if stats.get("goalAssists") is not None else 0.0,
                "shots_on": _num(stats.get("shotsOnTarget")) if stats.get("shotsOnTarget") is not None else 0.0,
                "shots": _num(stats.get("totalShots")) if stats.get("totalShots") is not None else 0.0,
                "yellow": _num(stats.get("yellowCards")) if stats.get("yellowCards") is not None else 0.0,
                "red": _num(stats.get("redCards")) if stats.get("redCards") is not None else 0.0,
                "saves": _num(stats.get("saves")) if stats.get("saves") is not None else 0.0,
                "key_passes": 0.0,
                "gf_on": float(gf_on), "ga_on": float(ga_on),
                "team_gf": float(tot.get(tid, 0)), "team_ga": float(tot.get(opp_id, 0)) if opp_id else 0.0,
                "opponent": names.get(opp_id),
            })
    df = pd.DataFrame(rows, columns=PLAYER_COLS)
    for c in ("goals", "assists", "shots_on", "shots", "yellow", "red", "saves"):
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    return df


def summary_lineups(summary: dict, fetched_at: str | None = None) -> dict:
    """赛前首发：{标准队名: {'starting': [player_id], 'bench': [...], 'formation': str, 'fetched_at'}}。
    还没公布时返回 {}。"""
    out = {}
    for ro in summary.get("rosters") or []:
        team_obj = ro.get("team") or {}
        team = _canon(team_obj) or team_obj.get("displayName")
        roster = ro.get("roster") or []
        start = [int(p["athlete"]["id"]) for p in roster if p.get("starter") and str((p.get("athlete") or {}).get("id", "")).isdigit()]
        if len(start) < 11:
            continue
        bench = [int(p["athlete"]["id"]) for p in roster if not p.get("starter") and str((p.get("athlete") or {}).get("id", "")).isdigit()]
        out[team] = {"starting": start, "bench": bench, "formation": ro.get("formation"),
                     "fetched_at": fetched_at or datetime.now(timezone.utc).isoformat()}
    return out


# ESPN 赛后 summary 的球队统计 → football-data.co.uk 的列名（主队 / 客队）
TEAM_STAT_COLS = {"totalShots": ("hs", "as_"), "shotsOnTarget": ("hst", "ast"), "wonCorners": ("hc", "ac")}


def summary_team_stats(summary: dict) -> dict | None:
    """已完赛比赛的 summary → {date（开球时间，UTC）, home, away, hg, ag, hs, as_, hst, ast, hc, ac}（标准队名）。

    用来在 CSV 还没更新时补"只有比分"的比赛的射门、射正、角球（审计 P1-3 第 2 步，E9；xG 没有）。
    没完赛、认不出队名时返回 None；某项统计缺失时那一项为 NaN（不报错）。"""
    if not isinstance(summary, dict):
        return None
    comp = (((summary.get("header") or {}).get("competitions")) or [{}])[0]
    st = ((comp.get("status") or {}).get("type")) or {}
    if not st.get("completed"):
        return None
    sides = {c.get("homeAway"): c for c in comp.get("competitors") or []}
    h, a = sides.get("home") or {}, sides.get("away") or {}
    home, away = _canon(h.get("team") or {}), _canon(a.get("team") or {})
    if not home or not away:
        return None
    out = {"date": comp.get("date"), "home": home, "away": away, "hg": _num(h.get("score")), "ag": _num(a.get("score"))}
    for c in TEAM_STAT_COLS.values():
        out[c[0]] = out[c[1]] = float("nan")
    for t in ((summary.get("boxscore") or {}).get("teams")) or []:
        side = t.get("homeAway")
        if side not in ("home", "away"):
            continue
        k = 0 if side == "home" else 1
        for stat in t.get("statistics") or []:
            cols = TEAM_STAT_COLS.get(stat.get("name"))
            if cols:
                out[cols[k]] = _num(stat.get("displayValue", stat.get("value")))
    return out


# ---------------- 赛季数据 ----------------
def season_data(espn: Espn, league: str, season_start: date, until: date | None = None,
                max_summaries: int = 500, season_day: date | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """某赛季联赛的全部赛程 + 已完赛比赛的球员单场数据（增量：已缓存的不会重复请求）。

    season_day：取往季时传该赛季里的任意一天（例如 2025-09-01 取 2025-26 赛季）。"""
    slug = LEAGUE_SLUGS[league]
    until = until or datetime.now(timezone.utc).date() + timedelta(days=14)
    days = [d for d in espn.calendar(slug, season_day) if season_start <= d <= until]
    frames = []
    for d in days:
        try:
            frames.append(events_to_df(espn.scoreboard(slug, d), league))
        except requests.RequestException as e:
            log.warning("ESPN scoreboard %s %s 失败：%s", slug, d, e)
    events = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=EVENT_COLS)
    events = events.drop_duplicates("event_id")
    rows, n = [], 0
    for ev in events[events["completed"]].sort_values("kickoff").itertuples():
        if n >= max_summaries:
            log.warning("ESPN：本次最多抓 %d 场比赛详情，其余下次继续", max_summaries)
            break
        try:
            s = espn.summary(slug, ev.event_id, final=True)
        except requests.RequestException as e:
            log.warning("ESPN summary %s 失败：%s", ev.event_id, e)
            continue
        n += 1
        pr = summary_player_rows(s, league, ev.event_id, ev.kickoff)
        if not pr.empty:
            rows.append(pr)
    players = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=PLAYER_COLS)
    return events, players


def season_squads(players: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """球员单场数据 → 每队赛季表（compute_player_values 需要的列）。"""
    out = {}
    if players is None or players.empty:
        return out
    for team, g in players.groupby("team"):
        tm = g["event_id"].nunique()
        pos = (g.dropna(subset=["position"]).groupby("player_id")["position"]
               .agg(lambda s: s.value_counts().index[0]))
        agg = g.groupby("player_id").agg(
            name=("name", "last"), minutes=("minutes", "sum"), appearances=("minutes", lambda s: int((s > 0).sum())),
            starts=("starter", "sum"), goals=("goals", "sum"), assists=("assists", "sum"),
            shots_on=("shots_on", "sum"), shots=("shots", "sum"), yellow=("yellow", "sum"), red=("red", "sum"),
            key_passes=("key_passes", "sum"), last_date=("date", "max"))
        agg["position"] = pos.reindex(agg.index)
        agg["team"] = team
        agg["team_matches"] = tm
        out[team] = agg.reset_index()
    return out


def recent_rows(players: pd.DataFrame, team: str, n_matches: int = 5, before=None) -> pd.DataFrame:
    """某队最近 n 场联赛的球员单场数据（用于状态系数 form_factors）。"""
    g = players[players["team"] == team]
    if before is not None:
        g = g[g["date"] < pd.Timestamp(before)]
    ev = g.drop_duplicates("event_id").sort_values("date")["event_id"].tail(n_matches)
    return g[g["event_id"].isin(ev)]


# ---------------- 停赛与缺阵推断 ----------------
@dataclass
class AvailabilityRules:
    regular_presence: float = 0.5   # 出场占比 ≥ 此值算主力
    absent_pi: float = 0.45         # 主力上一场不在大名单 → 本场出场概率（可用 estimate_absent_pi 重估）
    absent2_pi: float = 0.25        # 连续两场不在大名单
    yellow_pi: float = 0.05         # 黄牌累计停赛（规则推断，时点可能有误差）
    red_pi: float = 0.0             # 红牌后的自动停赛
    yellow_threshold: int = 5       # LFP 自 2025-26 起：每累计 5 张黄牌停赛 1 场（不限场次区间）


def _next_weekday(d: date, weekday: int) -> date:
    """d 之后（不含 d）第一个星期 weekday（周一=0）。"""
    k = (weekday - d.weekday()) % 7
    return d + timedelta(days=k or 7)


def yellow_suspension_start(card_day: date) -> date:
    """第 5 张黄牌 → 之后的周三纪律委员会登记 → 再之后的周二 0 点生效。"""
    return _next_weekday(_next_weekday(card_day, 2), 1)


def _team_matches(players: pd.DataFrame, team: str, before) -> pd.DataFrame:
    g = players[(players["team"] == team) & (players["date"] < pd.Timestamp(before))]
    return g.drop_duplicates("event_id").sort_values("date")[["event_id", "date"]]


def infer_availability(players: pd.DataFrame, team: str, kickoff, squad: pd.DataFrame | None = None,
                       rules: AvailabilityRules | None = None, domestic_extra: list | None = None) -> dict:
    """返回 {player_id: {'pi','status','reason','source'}}。

    domestic_extra：该队在联赛之外的法国国内比赛（法国杯等）的开球时间列表，用来判断停赛是否已在杯赛中执行。
    """
    rules = rules or AvailabilityRules()
    out: dict = {}
    if players is None or players.empty or kickoff is None:
        return out
    kickoff = pd.Timestamp(kickoff)
    if kickoff.tzinfo is None:
        kickoff = kickoff.tz_localize("UTC")
    tm = _team_matches(players, team, kickoff)
    if tm.empty:
        return out
    g = players[(players["team"] == team) & (players["event_id"].isin(tm["event_id"]))]
    match_days = list(tm["date"])
    extra = sorted(pd.Timestamp(x) for x in (domestic_extra or []) if pd.Timestamp(x) < kickoff)
    last_id, last_day = tm.iloc[-1]["event_id"], tm.iloc[-1]["date"]

    def played_between(a, b) -> bool:
        """a 与 b 之间（不含端点）该队是否还踢过国内正式比赛。"""
        return any(a < d < b for d in match_days) or any(a < d < b for d in extra)

    # 1) 红牌：上一场被罚下 → 自动停赛 1 场（中间若踢过法国杯则视为已执行）
    for r in g[(g["event_id"] == last_id) & (g["red"] > 0)].itertuples():
        if not played_between(last_day, kickoff):
            out[int(r.player_id)] = {"pi": rules.red_pi, "status": "suspended", "source": "rule",
                                     "reason": f"{last_day:%m-%d} 红牌，自动停赛"}
    # 2) 黄牌累计：每满 5 张，周三纪律委员会登记，次周二生效后的第一场停赛
    yel = g[g["yellow"] > 0].sort_values("date")
    for pid, h in yel.groupby("player_id"):
        cum = h["yellow"].cumsum()
        prev = cum.shift(fill_value=0)
        hit = h[(cum // rules.yellow_threshold) > (prev // rules.yellow_threshold)]
        for row in hit.itertuples():
            eff = pd.Timestamp(yellow_suspension_start(row.date.date()), tz="UTC")
            if eff <= kickoff and not played_between(eff - pd.Timedelta(seconds=1), kickoff) and int(pid) not in out:
                out[int(pid)] = {"pi": rules.yellow_pi, "status": "suspended", "source": "rule",
                                 "reason": f"第 {int(cum.loc[row.Index])} 张黄牌，{eff:%m-%d} 起停赛 1 场（规则推断）"}
    # 3) 主力上一场不在大名单
    if squad is not None and not squad.empty and "presence" in squad:
        regulars = squad[squad["presence"] >= rules.regular_presence]
        in_last = set(g.loc[g["event_id"] == last_id, "player_id"].astype(int))
        prev_id = tm.iloc[-2]["event_id"] if len(tm) >= 2 else None
        in_prev = set(g.loc[g["event_id"] == prev_id, "player_id"].astype(int)) if prev_id else set()
        for r in regulars.itertuples():
            pid = int(r.player_id)
            if pid in out or pid in in_last:
                continue
            # 上一场缺席是因为停赛（再上一场红牌）→ 本场已复出
            if prev_id is not None and not g[(g["event_id"] == prev_id) & (g["player_id"] == pid) & (g["red"] > 0)].empty:
                continue
            two = prev_id is not None and pid not in in_prev
            out[pid] = {"pi": rules.absent2_pi if two else rules.absent_pi, "status": "absent", "source": "absence",
                        "reason": "连续两场不在大名单" if two else "上一场不在大名单"}
    return out


def estimate_absent_pi(players: pd.DataFrame, squads: dict[str, pd.DataFrame], regular_presence: float = 0.5,
                       min_obs: int = 30) -> dict:
    """用本赛季数据估计：主力在第 k 场不在大名单时，第 k+1 场回到大名单的比例。"""
    hit1 = n1 = hit2 = n2 = 0
    for team, sq in squads.items():
        if "presence" not in sq:
            continue
        regs = set(sq.loc[sq["presence"] >= regular_presence, "player_id"].astype(int))
        g = players[players["team"] == team]
        evs = g.drop_duplicates("event_id").sort_values("date")["event_id"].tolist()
        rosters = [set(g.loc[g["event_id"] == e, "player_id"].astype(int)) for e in evs]
        for k in range(1, len(rosters) - 1):
            for pid in regs:
                if pid in rosters[k]:
                    continue
                if pid in rosters[k - 1]:
                    n1 += 1
                    hit1 += pid in rosters[k + 1]
                else:
                    n2 += 1
                    hit2 += pid in rosters[k + 1]
    res = {"n1": n1, "n2": n2}
    if n1 >= min_obs:
        res["absent_pi"] = round(hit1 / n1, 3)
    if n2 >= min_obs:
        res["absent2_pi"] = round(hit2 / n2, 3)
    return res


# ---------------- 休息天数 ----------------
def last_match_before(events: pd.DataFrame, team_ids: set[str], before) -> dict:
    """在（任意赛事的）赛程表里找每支球队 before 之前最近一场比赛的开球时间。键为 ESPN 球队 id。

    包括还没踢、但排在 before 之前的比赛（例如周中欧战）：扫描时它们还是"未开赛"，但到联赛开球时已经踢完。
    """
    out: dict = {}
    if events is None or events.empty:
        return out
    before = pd.Timestamp(before)
    bad = events["status"].fillna("").str.upper().str.contains("POSTPONED|CANCEL|SUSPENDED|ABANDON")
    # 开球前 6 小时之内的不算（那就是这场比赛本身：不同来源的开球时间可能差几分钟）
    ev = events[(events["kickoff"] < before - pd.Timedelta(hours=6)) & events["state"].isin(["pre", "in", "post"]) & ~bad]
    for r in ev.itertuples():
        for tid in (r.home_id, r.away_id):
            if tid in team_ids and (tid not in out or r.kickoff > out[tid]):
                out[tid] = r.kickoff
    return out


def other_competition_events(espn: Espn, days: list[date], slugs=CUP_SLUGS + EURO_SLUGS) -> pd.DataFrame:
    frames = []
    for slug in slugs:
        for d in days:
            try:
                df = events_to_df(espn.scoreboard(slug, d), slug, strict_names=True)
            except requests.RequestException as e:
                log.debug("ESPN %s %s: %s", slug, d, e)
                continue
            if not df.empty:
                frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=EVENT_COLS)


OTHER_SLUGS = ("uefa.champions", "uefa.europa", "uefa.europa.conf", "uefa.champions_qual", "uefa.europa_qual",
               "uefa.europa.conf_qual", "fra.coupe_de_france", "fra.super_cup")  # 联赛杯 2020 年已取消，ESPN 无此赛事


def other_competitions(espn: Espn, years, slugs=OTHER_SLUGS) -> pd.DataFrame:
    """法国球队在联赛以外的比赛（欧战、杯赛），含已赛与未赛，用来算赛程密度。"""
    frames = []
    for slug in slugs:
        for y in years:
            try:
                df = events_to_df(espn.year_events(slug, int(y)), slug, strict_names=True)
            except CacheMiss as e:  # 只读缓存模式：没缓存的年份跳过（不是故障）
                log.info("%s", e)
                continue
            except requests.RequestException as e:
                log.warning("ESPN %s %s 失败：%s", slug, y, e)
                continue
            if len(df):
                frames.append(df)
    if not frames:
        return pd.DataFrame(columns=EVENT_COLS)
    return pd.concat(frames, ignore_index=True).drop_duplicates("event_id")
