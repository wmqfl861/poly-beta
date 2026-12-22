"""football-data.org v4 免费档：只用来取意甲各队的一线队名单（核对新闻里的球员属于哪一队）。

- key 放在请求头 X-Auth-Token（环境变量 FOOTBALL_DATA_ORG_KEY），免费档每分钟 10 次，不含意乙。
- /competitions/SA/teams 一次返回 20 支球队及其名单（2026-12-07 实测），按 7 天缓存。
"""
from __future__ import annotations

import json
import time
from pathlib import Path

BASE = "https://api.football-data.org/v4"


def fetch_squads(key: str, competition: str = "SA", cache_dir: str | Path | None = None, max_age_days: float = 7.0,
                 getter=None) -> dict[str, list[str]]:
    """{球队名: [球员名, …]}。"""
    cache = Path(cache_dir) / f"squads_{competition}.json" if cache_dir else None
    if cache and cache.exists() and time.time() - cache.stat().st_mtime < max_age_days * 86400:
        data = json.loads(cache.read_text("utf-8"))
    else:
        if getter is None:
            import requests

            r = requests.get(f"{BASE}/competitions/{competition}/teams", headers={"X-Auth-Token": key}, timeout=30)
            r.raise_for_status()
            data = r.json()
        else:
            data = getter(f"{BASE}/competitions/{competition}/teams", {"X-Auth-Token": key})
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(data, ensure_ascii=False), "utf-8")
    return {t["name"]: [p["name"] for p in t.get("squad") or [] if p.get("name")] for t in data.get("teams", [])}


__all__ = ["fetch_squads"]
