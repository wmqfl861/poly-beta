"""The Odds API（免费 500 credits/月）：实时 1X2 与大小球赔率，优先取 Pinnacle。

请求花费 = 市场数 × 地区数；只拉 h2h + totals、只用 eu 区，每次 2 credits/联赛。
返回格式（v4）：[{id, commence_time, home_team, away_team, bookmakers: [{key, markets: [{key, outcomes}]}]}]
"""
from __future__ import annotations

import statistics

SPORT_KEYS = {"serie_a": "soccer_italy_serie_a", "serie_b": "soccer_italy_serie_b"}
BASE = "https://api.the-odds-api.com/v4"


def fetch_odds(league: str, api_key: str, regions: str = "eu", markets: str = "h2h,totals", timeout: float = 20.0) -> tuple[list[dict], dict]:
    import requests

    r = requests.get(
        f"{BASE}/sports/{SPORT_KEYS[league]}/odds",
        params={"apiKey": api_key, "regions": regions, "markets": markets, "oddsFormat": "decimal", "dateFormat": "iso"},
        timeout=timeout,
    )
    r.raise_for_status()
    usage = {k: r.headers.get(k) for k in ("x-requests-remaining", "x-requests-used", "x-requests-last")}
    return r.json(), usage


def fetch_events(league: str, api_key: str, timeout: float = 20.0) -> list[dict]:
    """未来赛程（/events 接口不消耗额度）：[{id, commence_time, home_team, away_team}, …]"""
    import requests

    r = requests.get(f"{BASE}/sports/{SPORT_KEYS[league]}/events", params={"apiKey": api_key, "dateFormat": "iso"}, timeout=timeout)
    r.raise_for_status()
    return r.json()


def events_frame(events: list[dict], league: str):
    """转成和 API-Football 赛程同样的列（没有裁判和球队 id）。"""
    import pandas as pd

    rows = [{"fixture_id": e.get("id"), "kickoff": pd.Timestamp(e["commence_time"]).tz_convert(None), "status": "NS",
             "referee": None, "round": None, "home_id": None, "home": e.get("home_team"), "away_id": None,
             "away": e.get("away_team"), "league": league} for e in events if e.get("commence_time")]
    cols = ["fixture_id", "kickoff", "status", "referee", "round", "home_id", "home", "away_id", "away", "league"]
    out = pd.DataFrame(rows, columns=cols)  # 一场都没有时也有这些列
    out["kickoff"] = pd.to_datetime(out["kickoff"])
    return out


def _book_markets(book: dict) -> dict:
    return {m.get("key"): m.get("outcomes", []) for m in book.get("markets", [])}


def parse_event(ev: dict, prefer: tuple[str, ...] = ("pinnacle",), total_line: float | None = None) -> dict:
    """返回 {home, away, commence, source, h2h: (主, 平, 客), over_under: (大, 小), total_line}。

    优先用 prefer 里的博彩公司；没有时取所有公司的中位数（标记 source='median'）。
    total_line=None 时取该公司的主盘（Pinnacle 常开 2.25 / 2.75 / 3.0 这类亚洲盘）；
    取中位数时只能合并同一盘口线，默认 2.5。
    """
    home, away = ev.get("home_team", ""), ev.get("away_team", "")
    books = ev.get("bookmakers", [])
    out = {"home": home, "away": away, "commence": ev.get("commence_time"), "source": None,
           "h2h": None, "over_under": None, "total_line": None}

    def h2h_of(book):
        oc = {o.get("name"): o.get("price") for o in _book_markets(book).get("h2h", [])}
        trip = (oc.get(home), oc.get("Draw"), oc.get(away))
        return trip if all(isinstance(x, (int, float)) and x > 1 for x in trip) else None

    def ou_of(book, line):
        lines: dict[float, dict] = {}
        for o in _book_markets(book).get("totals", []):
            pt = o.get("point")
            if pt is None:
                continue
            lines.setdefault(float(pt), {})[o.get("name")] = o.get("price")
        full = {pt: (d["Over"], d["Under"]) for pt, d in lines.items() if d.get("Over") and d.get("Under")}
        if not full:
            return None
        if line is not None:
            return (line, *full[line]) if line in full else None
        pt = min(full, key=lambda p: abs(full[p][0] - full[p][1]))  # 主盘 = 大小赔率最接近的一条
        return (pt, *full[pt])

    for key in prefer:
        b = next((b for b in books if b.get("key") == key), None)
        if b is not None and h2h_of(b):
            ou = ou_of(b, total_line)
            out.update(source=key, h2h=h2h_of(b), over_under=ou[1:] if ou else None, total_line=ou[0] if ou else None,
                       last_update=b.get("last_update"))
            return out
    trips = [t for t in (h2h_of(b) for b in books) if t]
    line = 2.5 if total_line is None else total_line
    ous = [t for t in (ou_of(b, line) for b in books) if t]
    if trips:
        out["source"] = "median"
        out["h2h"] = tuple(statistics.median(t[k] for t in trips) for k in range(3))
        if ous:
            out["over_under"] = tuple(statistics.median(t[k] for t in ous) for k in (1, 2))
            out["total_line"] = line
    return out
