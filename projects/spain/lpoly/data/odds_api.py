"""The Odds API：拉取 Pinnacle 等博彩公司赔率，作为尖锐盘口参照和 CLV 基准。

免费额度每月 500 credits；一次调用花费 = 盘口数 × 地区数（指定 bookmakers 时每 10 家算 1 个地区）。
"""
from __future__ import annotations

import logging

import pandas as pd

from ..model.market_implied import devig
from ..teams import TeamRegistry
from ..util.http import Http, redact_text

log = logging.getLogger(__name__)


class OddsAPI:
    base = "https://api.the-odds-api.com/v4"

    def __init__(self, http: Http, registry: TeamRegistry, api_key: str | None):
        self.http = http
        self.reg = registry
        self.key = api_key
        self.remaining: str | None = None
        self.used: str | None = None

    def available(self) -> bool:
        return bool(self.key)

    def odds(self, sport_key: str, markets=("h2h", "totals", "spreads"), bookmakers: str | None = "pinnacle",
             regions: str = "eu", ttl: float = 1800) -> list[dict]:
        if not self.key:
            return []
        params = {"apiKey": self.key, "markets": ",".join(markets), "oddsFormat": "decimal", "dateFormat": "iso"}
        if bookmakers:
            params["bookmakers"] = bookmakers
        else:
            params["regions"] = regions
        r = self.http.get(f"{self.base}/sports/{sport_key}/odds", params=params, ttl=ttl)
        if r is None or r.status_code != 200:
            log.warning("The Odds API %s 失败：%s", sport_key,
                        None if r is None else f"HTTP {r.status_code} " + redact_text(r.text[:200], [self.key]))
            return []
        self.remaining = r.headers.get("x-requests-remaining", self.remaining)
        self.used = r.headers.get("x-requests-used", self.used)
        if self.remaining:
            log.info("The Odds API 剩余 credits：%s", self.remaining)
        return r.json()

    def consensus(self, events: list[dict], method: str = "power") -> pd.DataFrame:
        """每场：去水 1X2、主盘大小线的去水概率、让球线。优先 Pinnacle，否则取各家中位数。"""
        rows = []
        for ev in events:
            home = self.reg.canon_or_raw(ev.get("home_team", ""))
            away = self.reg.canon_or_raw(ev.get("away_team", ""))
            books = ev.get("bookmakers", []) or []
            books = sorted(books, key=lambda b: 0 if b.get("key") == "pinnacle" else 1)
            row = {"commence": pd.to_datetime(ev.get("commence_time"), utc=True), "home": home, "away": away,
                   "book": books[0]["key"] if books else None}
            for b in books[:1]:
                for mk in b.get("markets", []):
                    oc = mk.get("outcomes", [])
                    try:
                        if mk["key"] == "h2h":
                            price = {o["name"]: o["price"] for o in oc}
                            h = price.get(ev.get("home_team"))
                            a = price.get(ev.get("away_team"))
                            d = price.get("Draw")
                            if h and d and a:
                                p = devig([h, d, a], method)
                                row.update(p_home=p[0], p_draw=p[1], p_away=p[2])
                        elif mk["key"] == "totals":
                            over = [o for o in oc if o["name"] == "Over"]
                            under = [o for o in oc if o["name"] == "Under"]
                            if over and under:
                                p = devig([over[0]["price"], under[0]["price"]], method)
                                row.update(total_line=over[0].get("point"), p_over=p[0])
                        elif mk["key"] == "spreads":
                            hs = [o for o in oc if o["name"] == ev.get("home_team")]
                            as_ = [o for o in oc if o["name"] == ev.get("away_team")]
                            if hs and as_:
                                p = devig([hs[0]["price"], as_[0]["price"]], method)
                                row.update(spread_line_home=hs[0].get("point"), p_spread_home=p[0])
                    except (KeyError, ValueError):
                        continue
            rows.append(row)
        return pd.DataFrame(rows)
