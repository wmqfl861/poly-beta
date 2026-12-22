"""The Odds API：Pinnacle 等锐利赔率（市场先验）。免费档每月 500 credits。

一次 /odds 请求消耗 = 市场数 × 地区数；指定 bookmakers 时每 10 家算 1 个地区。
注册：https://the-odds-api.com → 环境变量 ODDS_API_KEY
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
import requests

BASE = "https://api.the-odds-api.com/v4"
SPORT_KEYS = {"BL1": "soccer_germany_bundesliga", "BL2": "soccer_germany_bundesliga2"}
SHARP_BOOKS = ("pinnacle", "betfair_ex_eu", "matchbook", "marathonbet", "onexbet")


class OddsAPIError(RuntimeError):
    """The Odds API 请求失败。异常文本里只有状态码和接口的错误说明，绝不带 URL（key 在 URL 的查询串里）。"""


def _get(session, url: str, params: dict, timeout: float, allow_404: bool = False):
    """GET 并自己判断状态码；异常里不带 URL，并用 from None 切断异常链（否则 traceback 里还会带出原始异常和 URL）。"""
    try:
        r = session.get(url, params=params, timeout=timeout)
    except requests.RequestException as e:
        raise OddsAPIError(f"The Odds API 请求失败：{type(e).__name__}") from None
    if allow_404 and r.status_code == 404:
        return r
    if r.status_code != 200:
        msg = ""
        try:
            msg = str((r.json() or {}).get("message", ""))[:80]
        except (ValueError, AttributeError):
            pass
        raise OddsAPIError(f"The Odds API HTTP {r.status_code} {msg}（剩余额度 {r.headers.get('x-requests-remaining')}）")
    return r


class OddsAPI:
    def __init__(self, key: str | None = None, session: requests.Session | None = None):
        self.key = key or os.getenv("ODDS_API_KEY")
        if not self.key:
            raise ValueError("缺少 ODDS_API_KEY")
        self.s = session or requests.Session()
        self.remaining: str | None = None

    def odds(self, league: str, markets: str = "h2h,totals", bookmakers: str = ",".join(SHARP_BOOKS)) -> list[dict]:
        """bookmakers 不超过 10 家时按 1 个地区计费：本调用消耗 = 市场数（默认 2）。"""
        r = _get(self.s, f"{BASE}/sports/{SPORT_KEYS[league]}/odds", timeout=30, params={
            "apiKey": self.key, "markets": markets, "bookmakers": bookmakers, "oddsFormat": "decimal"})
        self.remaining = r.headers.get("x-requests-remaining")
        try:
            return r.json()
        except ValueError:
            raise OddsAPIError("The Odds API 返回的不是 JSON") from None


def _read_cache(path: Path) -> dict | None:
    """读不了、结构不对，一律当作没有缓存。"""
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(d, dict) or not isinstance(d.get("events"), list):
            return None
        d["_fetched"] = pd.Timestamp(d["fetched_at"])
        if d["_fetched"].tzinfo is None:
            d["_fetched"] = d["_fetched"].tz_localize("UTC")
        return d
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _as_int(v) -> int | None:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def cached_odds(oa: "OddsAPI", league: str, cache_dir, cache_minutes: float = 0.0, min_remaining: int = 0,
                now: pd.Timestamp | None = None, markets: str = "h2h,totals", bookmakers: str = ",".join(SHARP_BOOKS)
                ) -> tuple[list[dict], dict]:
    """带缓存地取一个联赛的赔率（O4 第 1、3 项）。返回 (events, info)，info["source"] 是 cache / api / skipped。

    - cache_minutes > 0：返回存到 cache_dir/odds_<联赛>.json（带取回时间和当时的剩余额度），没过期就不请求。
      0（默认）= 和以前一样每次都请求，也不写缓存文件。
    - min_remaining > 0：上次记下的剩余额度低于它就不再请求（返回空列表，把额度留给别的项目）。0（默认）= 不限制。
    """
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    path = Path(cache_dir) / f"odds_{league}.json"
    cached = _read_cache(path) if (cache_minutes > 0 or min_remaining > 0) else None
    if cached is not None and (cached.get("markets"), cached.get("bookmakers")) != (markets, bookmakers):
        cached = None
    if cache_minutes > 0 and cached is not None:
        age = (now - cached["_fetched"]).total_seconds() / 60
        if 0 <= age < cache_minutes:
            return cached["events"], {"source": "cache", "age_min": age, "remaining": cached.get("remaining"),
                                      "fetched_at": cached["fetched_at"]}
    if min_remaining > 0:
        last = _as_int(oa.remaining) if oa.remaining is not None else (_as_int(cached.get("remaining")) if cached else None)
        if last is not None and last < min_remaining:
            return [], {"source": "skipped", "remaining": last}
    events = oa.odds(league, markets=markets, bookmakers=bookmakers)
    if (cache_minutes > 0 or min_remaining > 0) and isinstance(events, list) and events:  # 空结果不缓存，下次重新取
        from ..iosafe import atomic_write_text

        atomic_write_text(path, json.dumps({"v": 1, "league": league, "fetched_at": pd.Timestamp.now(tz="UTC").isoformat(),
                                            "remaining": oa.remaining, "markets": markets, "bookmakers": bookmakers,
                                            "events": events}, ensure_ascii=False))
    return events, {"source": "api", "remaining": oa.remaining}


def odds_frame(events: list[dict], prefer=SHARP_BOOKS) -> pd.DataFrame:
    """每场取最锐利的一家：胜平负与大小球各自按 prefer 顺序找第一家有报价的（通常是 Pinnacle）。

    大小球优先 2.5 线，没有就取最接近 2.5 的线（2.75 这类四分之一盘由 implied_lambdas 按剔除走水的公平概率处理）。
    """
    rows = []
    for ev in events:
        row = {"home": ev.get("home_team"), "away": ev.get("away_team"), "kickoff": pd.Timestamp(ev.get("commence_time"))}
        books = {b.get("key"): b for b in ev.get("bookmakers", [])}
        for key in ("h2h", "totals"):
            for name in prefer:
                mk = next((m for m in (books.get(name) or {}).get("markets", []) if m.get("key") == key), None)
                if mk is None:
                    continue
                outs = mk.get("outcomes", [])
                if key == "h2h":
                    price = {o["name"]: o["price"] for o in outs}
                    if not all(price.get(n) for n in (row["home"], "Draw", row["away"])):
                        continue
                    row.update(h=price[row["home"]], d=price["Draw"], a=price[row["away"]], book_1x2=name,
                               asof=pd.Timestamp(mk.get("last_update") or books[name].get("last_update") or pd.Timestamp.now(tz="UTC")))
                else:
                    lines: dict = {}
                    for o in outs:
                        lines.setdefault(o.get("point"), {})[o["name"].lower()] = o["price"]
                    lines = {k: v for k, v in lines.items() if k is not None and v.get("over") and v.get("under")}
                    if not lines:
                        continue
                    pt = 2.5 if 2.5 in lines else min(lines, key=lambda x: abs(float(x) - 2.5))
                    row.update(total_line=float(pt), over=lines[pt]["over"], under=lines[pt]["under"], book_ou=name)
                break
        if "h" in row:
            rows.append(row)
    return pd.DataFrame(rows)


def pinnacle_frame(events: list[dict], book: str = "pinnacle") -> pd.DataFrame:
    """只用一家（默认 Pinnacle）的报价。"""
    return odds_frame(events, prefer=(book,))


EURO_SPORTS = ("soccer_uefa_champs_league", "soccer_uefa_europa_league", "soccer_uefa_europa_conference_league")


def european_fixtures(api_key: str | None = None, sports=EURO_SPORTS, session=None) -> pd.DataFrame:
    """欧战未来赛程（/events 端点不消耗额度），只用来算休息天数。列：kickoff, home, away, comp。"""
    key = api_key or os.getenv("ODDS_API_KEY")
    s = session or requests.Session()
    rows = []
    for sp in sports:
        r = _get(s, f"{BASE}/sports/{sp}/events", params={"apiKey": key}, timeout=20, allow_404=True)
        if r.status_code == 404:
            continue
        try:
            events = r.json()
        except ValueError:
            raise OddsAPIError("The Odds API 返回的不是 JSON") from None
        for e in events:
            rows.append({"kickoff": pd.Timestamp(e["commence_time"]), "home": e["home_team"], "away": e["away_team"], "comp": sp})
    return pd.DataFrame(rows, columns=["kickoff", "home", "away", "comp"])
