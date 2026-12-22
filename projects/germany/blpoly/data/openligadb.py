"""OpenLigaDB：德甲(bl1)/德乙(bl2) 赛程与赛果。免费、无需 key。

GET https://api.openligadb.de/getmatchdata/{联赛}/{赛季起始年}[/{轮次}]
GET https://api.openligadb.de/getcurrentgroup/{联赛}

欧战（F12）：getmatchdata/ucl/2026、uel2026/2026、uecl2026/2026（2026/27 实测可用，踢完的和没踢的都在），只用来算休息天数。
以前欧战赛程来自 The Odds API 的 /events，只有没踢的比赛：欧战一踢完就从列表里消失，开球前 24 小时和 1 小时的扫描里
「休息不足 3.5 天」这层修正反而没了。
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import requests

BASE = "https://api.openligadb.de"
LEAGUE_CODES = {"BL1": "bl1", "BL2": "bl2", "DFB": "dfb"}


def _get(path: str, session: requests.Session | None = None):
    """GET 并解析 JSON；连接错误、超时、429 / 5xx 重试两次（F14：以前只试一次，24 小时扫描时失败一次这一批就没有纸面记录）。"""
    from ..httputil import get_json

    return get_json(session or requests.Session(), f"{BASE}{path}", headers={"Accept": "application/json"}, timeout=20)


def get_matchdata(league: str, season: int, matchday: int | None = None, session=None) -> list[dict]:
    code = LEAGUE_CODES.get(league, league)
    path = f"/getmatchdata/{code}/{season}" + (f"/{matchday}" if matchday else "")
    return _get(path, session)


def current_matchday(league: str, session=None) -> int:
    return int(_get(f"/getcurrentgroup/{LEAGUE_CODES.get(league, league)}", session)["groupOrderID"])


def to_frame(raw: list[dict], league: str) -> pd.DataFrame:
    rows = []
    for m in raw:
        final = next((r for r in m.get("matchResults", []) if r.get("resultTypeID") == 2), None)
        half = next((r for r in m.get("matchResults", []) if r.get("resultTypeID") == 1), None)
        rows.append({
            "match_id": m.get("matchID"),
            "league": league,
            "season": m.get("leagueSeason"),
            "matchday": (m.get("group") or {}).get("groupOrderID"),
            "kickoff": pd.Timestamp(m.get("matchDateTimeUTC")) if m.get("matchDateTimeUTC") else pd.NaT,
            "home": (m.get("team1") or {}).get("teamName"),
            "away": (m.get("team2") or {}).get("teamName"),
            "finished": bool(m.get("matchIsFinished")),
            "hg": final.get("pointsTeam1") if final else None,
            "ag": final.get("pointsTeam2") if final else None,
            "hthg": half.get("pointsTeam1") if half else None,
            "htag": half.get("pointsTeam2") if half else None,
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["date"] = df["kickoff"].dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    return df


def upcoming(league: str, season: int, days: float = 8, now: pd.Timestamp | None = None, session=None) -> pd.DataFrame:
    """未来 days 天内尚未开赛的比赛。"""
    now = now or pd.Timestamp.now(tz="UTC")
    df = to_frame(get_matchdata(league, season, session=session), league)
    if df.empty:
        return df
    mask = (~df["finished"]) & (df["kickoff"] >= now - pd.Timedelta(hours=2)) & (df["kickoff"] <= now + pd.Timedelta(days=days))
    return df[mask].sort_values("kickoff").reset_index(drop=True)


# 欧冠 / 欧联 / 欧协联在 OpenLigaDB 的代码（{season} 换成赛季起始年）。以后赛季代码变了，在配置 adjustments.rest.euro_shortcuts 里改
EURO_SHORTCUTS = ("ucl", "uel{season}", "uecl{season}")
EURO_COLS = ["kickoff", "home", "away", "comp"]


def european_fixtures(season: int, shortcuts=EURO_SHORTCUTS, session=None) -> pd.DataFrame:
    """德国球队参加的欧战的全部赛程（踢完的和没踢的都在）。列：kickoff（UTC）, home, away, comp。
    某个代码取不到（404、出错）就跳过，跳过的代码记在 attrs["failed"]。"""
    rows, failed = [], []
    for sc in shortcuts:
        code = str(sc).format(season=season)
        try:
            raw = get_matchdata(code, season, session=session)
        except Exception:  # noqa: BLE001 — 某个赛事取不到不影响别的
            failed.append(code)
            continue
        for m in raw if isinstance(raw, list) else []:
            ko = m.get("matchDateTimeUTC")
            h, a = (m.get("team1") or {}).get("teamName"), (m.get("team2") or {}).get("teamName")
            if ko and h and a:
                rows.append({"kickoff": pd.Timestamp(ko).tz_convert("UTC") if pd.Timestamp(ko).tzinfo else pd.Timestamp(ko, tz="UTC"),
                             "home": h, "away": a, "comp": code})
    out = pd.DataFrame(rows, columns=EURO_COLS)
    out.attrs["failed"] = failed
    return out


def cached_european_fixtures(season: int, cache_dir, max_age_hours: float = 6.0, shortcuts=EURO_SHORTCUTS, session=None,
                             now: pd.Timestamp | None = None) -> pd.DataFrame:
    """european_fixtures() 带缓存：cache_dir/euro_{season}.json，max_age_hours 小时内（代码列表也相同）不重复取
    （3 个请求，每个 0.2–0.6 MB）。取到空结果不写缓存；缓存读不了当作没有。attrs["source"] 是 cache / api。"""
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    path = Path(cache_dir) / f"euro_{season}.json"
    codes = [str(c) for c in shortcuts]
    if max_age_hours > 0 and path.exists():
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            fetched = pd.Timestamp(d["fetched_at"])
            fetched = fetched.tz_localize("UTC") if fetched.tzinfo is None else fetched
            if d.get("shortcuts") == codes and pd.Timedelta(0) <= now - fetched < pd.Timedelta(hours=max_age_hours):
                out = pd.DataFrame(d["rows"], columns=EURO_COLS)
                out["kickoff"] = pd.to_datetime(out["kickoff"], utc=True)
                out.attrs.update(source="cache", failed=list(d.get("failed") or []), age_hours=(now - fetched).total_seconds() / 3600)
                return out
        except (OSError, ValueError, KeyError, TypeError):
            pass
    out = european_fixtures(season, codes, session=session)
    out.attrs["source"] = "api"
    if not out.empty:
        from ..iosafe import atomic_write_text

        rows = out.assign(kickoff=out["kickoff"].map(lambda t: t.isoformat())).to_dict("records")
        atomic_write_text(path, json.dumps({"v": 1, "season": season, "fetched_at": now.isoformat(), "shortcuts": codes,
                                            "failed": out.attrs.get("failed", []), "rows": rows}, ensure_ascii=False))
    return out
