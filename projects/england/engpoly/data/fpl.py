"""Fantasy Premier League 公共接口（英超球员伤病、停赛、xG、上场时间）。

无需 key；Premier League 条款只允许个人使用。
状态 status：a 可出场，d 存疑，i 伤病，s 停赛，u 不可用（如已转会/外租），n 不符合资格。
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from engpoly.utils.http import get_json
from engpoly.utils.teams import TeamResolver, default_resolver

log = logging.getLogger(__name__)

BASE = "https://fantasy.premierleague.com/api"
POS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}


def _num(x, default=np.nan) -> float:
    try:
        if x is None or x == "":
            return default
        return float(x)
    except (TypeError, ValueError):
        return default


def fetch_bootstrap(cache_dir: Path | None = None) -> dict:
    return get_json(f"{BASE}/bootstrap-static/", cache_dir=cache_dir, cache_ttl=1800 if cache_dir else 0)


def fetch_fixtures(cache_dir: Path | None = None) -> list[dict]:
    return get_json(f"{BASE}/fixtures/", cache_dir=cache_dir, cache_ttl=1800 if cache_dir else 0)


def fetch_element_summary(player_id: int, cache_dir: Path | None = None) -> dict:
    return get_json(f"{BASE}/element-summary/{player_id}/", cache_dir=cache_dir, cache_ttl=6 * 3600 if cache_dir else 0)


def team_map(bootstrap: dict, resolver: TeamResolver | None = None) -> dict[int, str]:
    resolver = resolver or default_resolver()
    return {int(t["id"]): resolver.resolve(t.get("name") or t.get("short_name")) for t in bootstrap.get("teams", [])}


def players_df(bootstrap: dict, resolver: TeamResolver | None = None) -> pd.DataFrame:
    tm = team_map(bootstrap, resolver)
    rows = []
    for e in bootstrap.get("elements", []):
        rows.append({
            "fpl_id": int(e["id"]),
            "name": e.get("web_name") or f"{e.get('first_name', '')} {e.get('second_name', '')}".strip(),
            "full_name": f"{e.get('first_name', '')} {e.get('second_name', '')}".strip(),
            "team": tm.get(int(e.get("team", 0))),
            "position": POS.get(int(e.get("element_type", 0)), "UNK"),
            "status": e.get("status", "a"),
            "chance_next": _num(e.get("chance_of_playing_next_round")),
            "news": e.get("news") or "",
            "news_added": e.get("news_added"),
            "minutes": _num(e.get("minutes"), 0.0),
            "starts": _num(e.get("starts"), np.nan),
            "xg": _num(e.get("expected_goals"), np.nan),
            "xa": _num(e.get("expected_assists"), np.nan),
            "goals": _num(e.get("goals_scored"), 0.0),
            "assists": _num(e.get("assists"), 0.0),
            "yellow_cards": _num(e.get("yellow_cards"), 0.0),
            "red_cards": _num(e.get("red_cards"), 0.0),
            "form": _num(e.get("form"), np.nan),
        })
    return pd.DataFrame(rows)


def fixtures_df(fixtures: list[dict], bootstrap: dict, resolver: TeamResolver | None = None) -> pd.DataFrame:
    tm = team_map(bootstrap, resolver)
    rows = []
    for f in fixtures:
        rows.append({
            "fpl_fixture_id": f.get("id"),
            "event": f.get("event"),
            "kickoff_utc": pd.to_datetime(f.get("kickoff_time"), utc=True, errors="coerce"),
            "home": tm.get(int(f.get("team_h", 0))),
            "away": tm.get(int(f.get("team_a", 0))),
            "finished": bool(f.get("finished")),
            "hg": f.get("team_h_score"),
            "ag": f.get("team_a_score"),
        })
    return pd.DataFrame(rows)


def team_matches_played(fixtures: pd.DataFrame) -> dict[str, int]:
    done = fixtures[fixtures["finished"]]
    counts = pd.concat([done["home"], done["away"]]).value_counts()
    return {str(k): int(v) for k, v in counts.items()}


def recent_minutes_share(summary: dict, n: int = 6) -> tuple[float | None, float, float]:
    """element-summary → (最近 n 场上场份额, 最近 n 场分钟数, 最近 n 场 xGI)。"""
    hist = summary.get("history", []) or []
    if not hist:
        return None, 0.0, 0.0
    last = hist[-n:]
    mins = sum(_num(h.get("minutes"), 0.0) for h in last)
    xgi = sum(_num(h.get("expected_goals"), 0.0) + _num(h.get("expected_assists"), 0.0) for h in last)
    return mins / (90.0 * len(last)), mins, xgi
