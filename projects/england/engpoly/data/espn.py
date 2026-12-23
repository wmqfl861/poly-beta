"""ESPN 公开接口（免费、无需 key）：英超（eng.1）、英冠（eng.2）的赛程和首发。

API-Football 免费档只开放 2022–2024 赛季，拿不到本赛季的首发，所以首发改从这里取。
ESPN 的足球接口不提供伤病数据（实测各队球员的 injuries 字段都为空），英冠伤病只能靠新闻抽取。
首发一般在开球前约 60 分钟公布；之前的 rosters 为空或不到 11 名首发，按“未公布”处理。
"""
from __future__ import annotations

import logging

import pandas as pd

from engpoly.utils.http import get_json
from engpoly.utils.teams import TeamResolver, default_resolver

log = logging.getLogger(__name__)

BASE = "https://site.api.espn.com/apis/site/v2/sports/soccer"


def _team_names(comp: dict) -> tuple[str | None, str | None]:
    home = away = None
    for c in comp.get("competitors", []) or []:
        name = (c.get("team") or {}).get("displayName") or (c.get("team") or {}).get("name")
        if c.get("homeAway") == "home":
            home = name
        elif c.get("homeAway") == "away":
            away = name
    return home, away


def fixtures(league_code: str, day: str, resolver: TeamResolver | None = None) -> pd.DataFrame:
    """某天（YYYYMMDD 或 YYYY-MM-DD）的比赛：event_id、主客队（标准名）、开球时间、状态。"""
    resolver = resolver or default_resolver()
    body = get_json(f"{BASE}/{league_code}/scoreboard", params={"dates": day.replace("-", "")})
    rows = []
    for ev in body.get("events", []) or []:
        comp = (ev.get("competitions") or [{}])[0]
        h, a = _team_names(comp)
        rows.append({"event_id": str(ev.get("id")), "home": resolver.resolve(h), "away": resolver.resolve(a),
                     "home_raw": h, "away_raw": a,
                     "kickoff_utc": pd.to_datetime(ev.get("date"), utc=True, errors="coerce"),
                     "status": ((comp.get("status") or {}).get("type") or {}).get("name")})
    return pd.DataFrame(rows, columns=["event_id", "home", "away", "home_raw", "away_raw", "kickoff_utc", "status"])


def lineups(league_code: str, event_id: str, resolver: TeamResolver | None = None) -> pd.DataFrame:
    """首发与替补：team（标准名）、player、is_starter。首发未公布（任一队首发不足 11 人）时返回空表。"""
    resolver = resolver or default_resolver()
    body = get_json(f"{BASE}/{league_code}/summary", params={"event": event_id})
    rows, starters = [], {}
    for r in body.get("rosters", []) or []:
        team = resolver.resolve((r.get("team") or {}).get("displayName"))
        n = 0
        for p in r.get("roster", []) or []:
            name = (p.get("athlete") or {}).get("displayName")
            if not name:
                continue
            st = bool(p.get("starter"))
            n += st
            rows.append({"team": team, "player": name, "is_starter": int(st)})
        starters[team] = n
    if len(starters) < 2 or any(v < 11 for v in starters.values()):
        return pd.DataFrame(columns=["team", "player", "is_starter"])
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 球员赛季数据（英冠没有 FPL，用它估计球员分量）
POS = {"G": "GK", "D": "DEF", "M": "MID", "F": "FWD"}


def _cached(url: str, params: dict | None, cache_dir, ttl: float, settled=None, retry_ttl: float = 900) -> dict:
    """settled(内容, 存盘时刻) 为 False 时，这份缓存只算 retry_ttl 秒有效，不按 ttl 长期使用。"""
    import hashlib
    import json
    import time
    from pathlib import Path

    if cache_dir is None:
        return get_json(url, params=params)
    key = hashlib.sha1(f"{url}|{sorted((params or {}).items())}".encode()).hexdigest()
    p = Path(cache_dir) / "espn" / f"{key}.json"
    if p.exists():
        saved = p.stat().st_mtime
        if time.time() - saved < ttl:
            old = json.loads(p.read_text(encoding="utf-8"))
            if settled is None or time.time() - saved < retry_ttl or settled(old, pd.Timestamp(saved, unit="s", tz="UTC")):
                return old
    body = get_json(url, params=params)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(body), encoding="utf-8")
    return body


def team_ids(league_code: str, resolver: TeamResolver | None = None, cache_dir=None) -> dict[str, str]:
    resolver = resolver or default_resolver()
    body = _cached(f"{BASE}/{league_code}/teams", None, cache_dir, 24 * 3600)
    out = {}
    for t in ((body.get("sports") or [{}])[0].get("leagues") or [{}])[0].get("teams", []) or []:
        team = t.get("team") or {}
        name = resolver.resolve(team.get("displayName"))
        if name:
            out[name] = str(team.get("id"))
    return out


def roster_stats(league_code: str, team_id: str, cache_dir=None) -> pd.DataFrame:
    """本赛季球员数据：出场、替补出场、进球、助攻、射门。"""
    body = _cached(f"{BASE}/{league_code}/teams/{team_id}/roster", None, cache_dir, 6 * 3600)
    rows = []
    for a in body.get("athletes", []) or []:
        st = {}
        for c in ((a.get("statistics") or {}).get("splits") or {}).get("categories", []) or []:
            for s in c.get("stats", []) or []:
                st[s.get("name")] = s.get("value")
        apps = float(st.get("appearances") or 0)
        subs = float(st.get("subIns") or 0)
        rows.append({"name": a.get("displayName"), "position": POS.get(((a.get("position") or {}).get("abbreviation") or "")[:1], "UNK"),
                     "apps": apps, "sub_ins": subs, "starts": max(apps - subs, 0.0),
                     "goals": float(st.get("totalGoals") or 0), "assists": float(st.get("goalAssists") or 0),
                     "shots": float(st.get("totalShots") or 0)})
    return pd.DataFrame(rows, columns=["name", "position", "apps", "sub_ins", "starts", "goals", "assists", "shots"])


def games_played(league_code: str, resolver: TeamResolver | None = None, cache_dir=None) -> dict[str, int]:
    """积分榜里的本赛季已赛场次（和 roster_stats 的出场数同一来源，口径一致）。"""
    resolver = resolver or default_resolver()
    body = _cached(f"https://site.api.espn.com/apis/v2/sports/soccer/{league_code}/standings", None, cache_dir, 6 * 3600)
    out: dict[str, int] = {}
    for ch in body.get("children", []) or []:
        for e in ((ch.get("standings") or {}).get("entries") or []):
            name = resolver.resolve(((e.get("team") or {}).get("displayName")))
            gp = next((s.get("value") for s in e.get("stats", []) or [] if s.get("name") == "gamesPlayed"), None)
            if name and gp is not None:
                out[name] = int(gp)
    return out


def league_player_stats(league_code: str, resolver: TeamResolver | None = None, cache_dir=None,
                        start_minutes: float = 82.0, sub_minutes: float = 20.0) -> tuple[pd.DataFrame, dict[str, int]]:
    """整个联赛的球员表（team, name, full_name, position, minutes, goals, assists）和各队已赛场次。
    ESPN 没有出场分钟，按 首发×start_minutes + 替补×sub_minutes 估算。"""
    resolver = resolver or default_resolver()
    frames = []
    for team, tid in team_ids(league_code, resolver, cache_dir).items():
        try:
            df = roster_stats(league_code, tid, cache_dir)
        except Exception as exc:  # 单队失败不影响其他队
            log.warning("ESPN 名单失败 %s：%s", team, exc)
            continue
        frames.append(df.assign(team=team))
    if not frames:
        return pd.DataFrame(), {}
    players = pd.concat(frames, ignore_index=True)
    players["full_name"] = players["name"]
    players["minutes"] = players["starts"] * start_minutes + players["sub_ins"] * sub_minutes
    return players, games_played(league_code, resolver, cache_dir)


# ---------------------------------------------------------------- 最近赛果（football-data 有延迟时补齐）
def _int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def match_stats(league_code: str, event_id: str, cache_dir=None) -> dict:
    """比赛摘要里的射门、射正：{'home': (射门, 射正), 'away': (...)}。拿不到时返回空字典。"""
    body = _cached(f"{BASE}/{league_code}/summary", {"event": event_id}, cache_dir, 30 * 86400)
    sides = {}
    comp = ((body.get("header") or {}).get("competitions") or [{}])[0]
    home_id = next((str((c.get("team") or {}).get("id")) for c in comp.get("competitors", []) or []
                    if c.get("homeAway") == "home"), None)
    for t in (body.get("boxscore") or {}).get("teams", []) or []:
        st = {s.get("name"): s.get("displayValue") for s in t.get("statistics", []) or []}
        side = "home" if str((t.get("team") or {}).get("id")) == home_id else "away"
        sides[side] = (_int(st.get("totalShots")), _int(st.get("shotsOnTarget")))
    return sides if len(sides) == 2 else {}


def _day_settled(body: dict, saved: pd.Timestamp, day: pd.Timestamp) -> bool:
    """这一天的赛程页能不能长期用：第二天中午以后存的，而且页上没有还没踢或正在踢的比赛。
    开球前存下的页面也会在一天后变成“过去的日期”，以前会被当成 30 天有效，那天的赛果就一直补不进来。"""
    if saved < day.tz_localize("UTC") + pd.Timedelta(hours=36):
        return False
    for ev in body.get("events", []) or []:
        st = ((ev.get("competitions") or [{}])[0].get("status") or {}).get("type") or {}
        if not st.get("completed") and st.get("state") != "post":
            return False
    return True


def recent_results(league_code: str, since, until, resolver: TeamResolver | None = None, cache_dir=None,
                   with_shots: bool = True) -> pd.DataFrame:
    """since 到 until（含）之间已完赛的比赛，列与 football-data 一致：date（英国当地时间，不带时区）、
    home、away、hg、ag、hs、as_、hst、ast，另加 kickoff_utc、event_id。"""
    resolver = resolver or default_resolver()
    today = pd.Timestamp.now(tz="UTC").normalize()
    rows = []
    for day in pd.date_range(pd.Timestamp(since).normalize(), pd.Timestamp(until).normalize(), freq="D"):
        ttl = 30 * 86400 if day.tz_localize("UTC") < today - pd.Timedelta(days=1) else 900
        body = _cached(f"{BASE}/{league_code}/scoreboard", {"dates": day.strftime("%Y%m%d")}, cache_dir, ttl,
                       settled=lambda b, saved, d=day: _day_settled(b, saved, d))
        for ev in body.get("events", []) or []:
            comp = (ev.get("competitions") or [{}])[0]
            st = (comp.get("status") or {}).get("type") or {}
            if not (st.get("completed") or st.get("name") in ("STATUS_FULL_TIME", "STATUS_FINAL")):
                continue
            h, a = _team_names(comp)
            score = {c.get("homeAway"): _int(c.get("score")) for c in comp.get("competitors", []) or []}
            if score.get("home") is None or score.get("away") is None:
                continue
            ko = pd.to_datetime(ev.get("date"), utc=True, errors="coerce")
            row = {"event_id": str(ev.get("id")), "kickoff_utc": ko,
                   "date": ko.tz_convert("Europe/London").tz_localize(None) if ko is not pd.NaT else pd.NaT,
                   "home": resolver.resolve(h), "away": resolver.resolve(a), "hg": score["home"], "ag": score["away"],
                   "hs": None, "as_": None, "hst": None, "ast": None}
            if with_shots:
                try:
                    s = match_stats(league_code, row["event_id"], cache_dir)
                except Exception as exc:
                    log.warning("ESPN 比赛统计失败 %s：%s", row["event_id"], exc)
                    s = {}
                if s:
                    row.update(hs=s["home"][0], hst=s["home"][1], as_=s["away"][0], ast=s["away"][1])
            rows.append(row)
    cols = ["event_id", "kickoff_utc", "date", "home", "away", "hg", "ag", "hs", "as_", "hst", "ast"]
    return pd.DataFrame(rows, columns=cols).drop_duplicates("event_id")
