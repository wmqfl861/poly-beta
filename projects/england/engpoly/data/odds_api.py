"""The Odds API：庄家赔率（EU 区含 Pinnacle）。免费档每月 500 credits，每次消耗 = 盘口数 × 地区数。"""
from __future__ import annotations

import logging

import pandas as pd

from engpoly.storage import DB, utcnow_iso
from engpoly.utils.http import request
from engpoly.utils.teams import TeamResolver, default_resolver

log = logging.getLogger(__name__)

BASE = "https://api.the-odds-api.com/v4"


class OddsApi:
    def __init__(self, key: str | None, resolver: TeamResolver | None = None):
        self.key = key
        self.resolver = resolver or default_resolver()
        self.remaining: str | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.key)

    def odds(self, sport: str, regions: str = "eu", markets: str = "h2h,totals",
             bookmakers: str | None = "pinnacle") -> list[dict]:
        params = {"apiKey": self.key, "regions": regions, "markets": markets, "oddsFormat": "decimal"}
        if bookmakers:
            params["bookmakers"] = bookmakers  # 同时给出时以 bookmakers 为准
        body, headers = request("GET", f"{BASE}/sports/{sport}/odds", params=params)
        self.remaining = headers.get("x-requests-remaining")
        log.info("The Odds API 剩余 credits：%s", self.remaining)
        return body

    def to_frame(self, events: list[dict], league: str) -> pd.DataFrame:
        rows = []
        snap = utcnow_iso()
        for ev in events:
            home = self.resolver.resolve(ev.get("home_team"))
            away = self.resolver.resolve(ev.get("away_team"))
            for bk in ev.get("bookmakers", []):
                for mk in bk.get("markets", []):
                    for oc in mk.get("outcomes", []):
                        name = oc.get("name")
                        if name == ev.get("home_team"):
                            name = "home"
                        elif name == ev.get("away_team"):
                            name = "away"
                        rows.append({
                            "snapshot_utc": snap, "league": league,
                            "commence_utc": ev.get("commence_time"), "home": home, "away": away,
                            "bookmaker": bk.get("key"), "market": mk.get("key"),
                            "outcome": str(name).lower(), "point": oc.get("point"), "price": oc.get("price"),
                        })
        return pd.DataFrame(rows)

    def snapshot(self, db: DB, league: str, sport: str, regions: str, markets: str, bookmakers: str | None) -> pd.DataFrame:
        df = self.to_frame(self.odds(sport, regions, markets, bookmakers), league)
        if not df.empty:
            db.insert_rows("odds_snapshots", df.to_dict("records"))
        return df


def latest_market_probs(db: DB, home: str, away: str, max_age_hours: float = 12.0,
                        bookmaker: str = "pinnacle", method: str = "power") -> dict | None:
    """数据库里这场比赛最新的庄家快照 → 去水后的 1X2 与大 2.5 概率。"""
    from engpoly.model.market_implied import devig

    df = db.query(
        "SELECT * FROM odds_snapshots WHERE home=? AND away=? AND bookmaker=? "
        "ORDER BY snapshot_utc DESC LIMIT 60", (home, away, bookmaker))
    if df.empty:
        return None
    snap = df["snapshot_utc"].iloc[0]
    age_h = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(snap)).total_seconds() / 3600
    if age_h > max_age_hours:
        return None
    d = df[df["snapshot_utc"] == snap]
    h2h = d[d["market"] == "h2h"].set_index("outcome")["price"].to_dict()
    if not {"home", "draw", "away"} <= set(h2h):
        return None
    ph, pd_, pa = devig([h2h["home"], h2h["draw"], h2h["away"]], method)
    out = {"snapshot_utc": snap, "p_home": ph, "p_draw": pd_, "p_away": pa, "p_over": None, "over_line": None}
    tot = d[d["market"] == "totals"]
    if not tot.empty:
        # 选最接近 2.5 的线
        tot = tot.assign(dist=(tot["point"].astype(float) - 2.5).abs()).sort_values("dist")
        line = float(tot["point"].iloc[0])
        t = tot[tot["point"].astype(float) == line].set_index("outcome")["price"].to_dict()
        if "over" in t and "under" in t:
            po, _ = devig([t["over"], t["under"]], "multiplicative")
            out["p_over"], out["over_line"] = po, line
    return out
