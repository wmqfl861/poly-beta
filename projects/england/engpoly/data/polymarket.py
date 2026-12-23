"""Polymarket：发现英超/英冠比赛市场、解析盘口、读取订单簿。

- Gamma API（市场发现，无需 key）：/events/keyset?tag_id=…&closed=false&version=v1|v2
  英超 epl 主标签 306；英冠 elc 主标签 102643。每场有一个主事件（胜平负）和一个 “…-more-markets”
  子事件（让球、大小球、双进等）。
- CLOB（订单簿，无需 key）：POST /books，body [{"token_id": …}]；V2 市场用 positionIds 作 token_id。
- 2026-12-02 起主要联赛的新比赛上 Protocol V2，所以两种版本都要查。
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

import pandas as pd

from engpoly.model.markets import Selection
from engpoly.utils.http import get_json, post_json
from engpoly.utils.teams import TeamResolver, default_resolver

log = logging.getLogger(__name__)

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
DATA_API = "https://data-api.polymarket.com"
GEOBLOCK_URL = "https://polymarket.com/api/geoblock"

TEAM_TOTAL_TYPES = {"team_totals", "soccer_team_totals", "soccer_home_team_totals", "soccer_away_team_totals",
                    "game_team_totals"}
SUPPORTED_TYPES = {"moneyline", "spreads", "totals", "both_teams_to_score"} | TEAM_TOTAL_TYPES
GAME_SLUG = re.compile(r"^(?P<sport>[a-z0-9]+)-(?P<a>[a-z0-9]+)-(?P<b>[a-z0-9]+)-(?P<date>\d{4}-\d{2}-\d{2})(?P<more>-more-markets)?$")


# ---------------------------------------------------------------- 数据结构
class PolymarketUnavailable(RuntimeError):
    """Polymarket 接口读不到。和“读到了、但没有比赛”是两回事。"""


@dataclass
class PolyOutcome:
    label: str
    token_id: str
    selection: Selection | None = None


@dataclass
class PolyMarket:
    market_id: str
    condition_id: str
    slug: str
    event_slug: str
    question: str
    group_item_title: str
    market_type: str
    line: float | None
    outcomes: list[PolyOutcome]
    version: str = "v1"
    neg_risk: bool = False
    tick_size: float | None = None
    min_size: float | None = None
    accepting_orders: bool = True
    closed: bool = False
    gamma_prices: list[float] = field(default_factory=list)


@dataclass
class PolyGame:
    base_slug: str
    sport: str
    title: str
    home: str | None
    away: str | None
    kickoff_utc: pd.Timestamp | None
    markets: list[PolyMarket] = field(default_factory=list)
    referee: str | None = None
    kickoff_source: str = "unknown"     # fixtures（赛程校正）/ gamma（gameStartTime）/ slug_fallback（兜底）
    fixture_status: str = "unchecked"   # matched / reversed（主客颠倒）/ missing / unchecked

    @property
    def match_key(self) -> str:
        return self.base_slug


@dataclass
class Book:
    token_id: str
    bids: list[tuple[float, float]]   # 价格从高到低
    asks: list[tuple[float, float]]   # 价格从低到高
    tick_size: float = 0.01
    min_order_size: float = 5.0
    neg_risk: bool = False
    last_trade: float | None = None

    @property
    def best_bid(self) -> float | None:
        return self.bids[0][0] if self.bids else None

    @property
    def best_ask(self) -> float | None:
        return self.asks[0][0] if self.asks else None

    def ask_vwap(self, shares: float) -> tuple[float | None, float, float | None]:
        """按卖单簿吃 shares 股：返回 (加权均价, 实际可吃股数, 吃到的最高价位)。"""
        need, cost, got, last = shares, 0.0, 0.0, None
        for p, s in self.asks:
            take = min(need - got, s)
            if take <= 0:
                break
            cost += take * p
            got += take
            last = p
            if got >= need - 1e-9:
                break
        return (cost / got if got > 0 else None), got, last

    def ask_depth_within(self, max_price: float) -> float:
        return sum(s for p, s in self.asks if p <= max_price + 1e-12)

    def without_own(self, own_bids: dict[float, float] | None) -> "Book":
        """扣掉自己在各价位的买单后的订单簿（避免把自己的挂单当成别人的买一再加价）。"""
        if not own_bids:
            return self
        bids = []
        for p, s in self.bids:
            mine = sum(v for k, v in own_bids.items() if abs(k - p) < 1e-9)
            if s - mine > 1e-9:
                bids.append((p, s - mine))
        return Book(self.token_id, bids, list(self.asks), self.tick_size, self.min_order_size, self.neg_risk,
                    self.last_trade)


# ---------------------------------------------------------------- 工具
def _json_list(v: Any) -> list:
    if v is None:
        return []
    if isinstance(v, list):
        return v
    if isinstance(v, str):
        try:
            out = json.loads(v)
            return out if isinstance(out, list) else []
        except json.JSONDecodeError:
            return []
    return []


def _to_float(v: Any) -> float | None:
    try:
        return None if v is None or v == "" else float(v)
    except (TypeError, ValueError):
        return None


def base_slug(slug: str) -> str:
    return slug[: -len("-more-markets")] if slug.endswith("-more-markets") else slug


def parse_line(market: dict) -> float | None:
    v = _to_float(market.get("line"))
    if v is not None:
        return v
    text = f"{market.get('question') or ''} {market.get('groupItemTitle') or ''}"
    m = re.search(r"\(([+-]?\d+(?:\.\d+)?)\)", text)
    if m:
        return float(m.group(1))
    m = re.search(r"O/U\s*([0-9]+(?:\.[0-9]+)?)", text, flags=re.I)
    if m:
        return float(m.group(1))
    return None


def market_type_of(market: dict) -> str:
    t = market.get("sportsMarketType") or (market.get("sports") or {}).get("sportsMarketType") or ""
    return str(t).lower()


# ---------------------------------------------------------------- 发现市场
def _unpack(body: Any) -> tuple[list[dict], str | None]:
    if isinstance(body, list):
        return body, None
    if isinstance(body, dict):
        items = body.get("events") or body.get("data") or body.get("items") or body.get("markets") or []
        cursor = body.get("next_cursor") or body.get("nextCursor") or body.get("after_cursor")
        return items, cursor
    return [], None


def list_events(tag_id: int, *, closed: bool = False, versions: Iterable[str] = ("v1", "v2"),
                limit: int = 100, max_pages: int = 30) -> list[dict]:
    """这个标签下的全部事件。每个版本的接口都没能从头读到尾时抛 PolymarketUnavailable：
    以前读不到就返回空列表，看上去和“今天没有比赛”一样，决策批次漏记了也不会报警。"""
    seen: dict[str, dict] = {}
    complete, errors = 0, []
    for ver in versions:
        cursor: str | None = None
        ok = True
        for page in range(max_pages):
            params: dict[str, Any] = {"tag_id": tag_id, "closed": str(closed).lower(), "limit": limit, "version": ver}
            if cursor:
                params["after_cursor"] = cursor
            try:
                body = get_json(f"{GAMMA}/events/keyset", params=params)
            except Exception as exc:
                ok = False
                errors.append(f"{ver}：{exc}")
                if page == 0:
                    log.warning("events/keyset(%s) 失败：%s；改用 /events 分页", ver, exc)
                    legacy, ok = _list_events_legacy(tag_id, closed, ver, limit, max_pages)
                    for ev in legacy:
                        seen[str(ev.get("id"))] = ev
                else:
                    log.warning("events/keyset(%s) 读到第 %d 页中断：%s", ver, page + 1, exc)
                break
            items, cursor = _unpack(body)
            for ev in items:
                seen[str(ev.get("id"))] = ev
            if not cursor or not items:
                break
        complete += ok
    if not complete:
        raise PolymarketUnavailable(f"Polymarket 赛事列表读取失败（标签 {tag_id}）：" + "；".join(errors))
    return list(seen.values())


def _list_events_legacy(tag_id: int, closed: bool, ver: str, limit: int, max_pages: int) -> tuple[list[dict], bool]:
    """(事件, 是否读到了最后一页)。"""
    out, ok = [], True
    for page in range(max_pages):
        params = {"tag_id": tag_id, "closed": str(closed).lower(), "limit": limit, "offset": page * limit}
        if ver != "v1":
            params["version"] = ver
        try:
            items, _ = _unpack(get_json(f"{GAMMA}/events", params=params))
        except Exception as exc:
            log.warning("/events(%s) 失败：%s", ver, exc)
            ok = False
            break
        out.extend(items)
        if len(items) < limit:
            break
    return out, ok


def list_closed_events_recent(tag_id: int, since: pd.Timestamp, limit: int = 100, max_pages: int = 20,
                              window_days: float = 10.0, now: pd.Timestamp | None = None) -> list[dict]:
    """已结束的事件（since 以后开球的比赛）。

    /events 的 offset 上限是 2000，整段从新到旧翻页会丢掉较早的比赛；/events/keyset 从旧到新排、要翻很多页。
    所以按事件创建时间（startDate，一般在开球前一两周）切成若干时间窗，每个窗内分页。
    """
    seen: dict[str, dict] = {}
    now = now or pd.Timestamp.now(tz="UTC")
    a = pd.Timestamp(since) - pd.Timedelta(days=30)
    a = a.tz_localize("UTC") if a.tzinfo is None else a
    iso = lambda t: t.strftime("%Y-%m-%dT%H:%M:%SZ")
    while a < now:
        b = min(a + pd.Timedelta(days=window_days), now + pd.Timedelta(days=1))
        for ver in (None, "v2"):
            for page in range(max_pages):
                params: dict[str, Any] = {"tag_id": tag_id, "closed": "true", "order": "startDate",
                                          "ascending": "false", "limit": limit, "offset": page * limit,
                                          "start_date_min": iso(a), "start_date_max": iso(b)}
                if ver:
                    params["version"] = ver
                try:
                    items, _ = _unpack(get_json(f"{GAMMA}/events", params=params))
                except Exception as exc:
                    log.warning("已结束事件（%s，%s 起，第 %d 页）读取失败：%s", ver or "默认", iso(a), page, exc)
                    break
                for ev in items:
                    seen[str(ev.get("id"))] = ev
                if len(items) < limit:
                    break
        a = b
    return list(seen.values())


def event_by_slug(slug: str) -> dict:
    return get_json(f"{GAMMA}/events/slug/{slug}")


# ---------------------------------------------------------------- 解析
def parse_market(m: dict, event: dict) -> PolyMarket | None:
    labels = [str(x) for x in _json_list(m.get("outcomes"))]
    version = str(m.get("version") or event.get("version") or "v1").lower()
    ids_v2 = _json_list(m.get("positionIds"))
    ids_v1 = _json_list(m.get("clobTokenIds"))
    ids = ids_v2 if (version == "v2" and ids_v2) else (ids_v1 or ids_v2)
    if len(labels) != 2 or len(ids) != 2:
        return None
    prices = [_to_float(x) for x in _json_list(m.get("outcomePrices"))]
    return PolyMarket(
        market_id=str(m.get("id")),
        condition_id=str(m.get("conditionId") or ""),
        slug=str(m.get("slug") or ""),
        event_slug=str(event.get("slug") or ""),
        question=str(m.get("question") or ""),
        group_item_title=str(m.get("groupItemTitle") or ""),
        market_type=market_type_of(m),
        line=parse_line(m),
        outcomes=[PolyOutcome(label=l, token_id=str(t)) for l, t in zip(labels, ids)],
        version=version,
        neg_risk=bool(m.get("negRisk") or event.get("negRisk")),
        tick_size=_to_float(m.get("orderPriceMinTickSize")),
        min_size=_to_float(m.get("orderMinSize")),
        accepting_orders=bool(m.get("acceptingOrders", True)),
        closed=bool(m.get("closed", False)),
        gamma_prices=[p for p in prices if p is not None],
    )


def _teams_from_event(ev: dict, resolver: TeamResolver) -> tuple[str | None, str | None]:
    home = away = None
    for t in ev.get("teams") or []:
        name = resolver.resolve(t.get("name") or t.get("alias"))
        if t.get("ordering") == "home":
            home = name
        elif t.get("ordering") == "away":
            away = name
    if home and away:
        return home, away
    title = str(ev.get("title") or "")
    title = re.sub(r"\s*-\s*More Markets\s*$", "", title, flags=re.I)
    parts = re.split(r"\s+vs\.?\s+", title, maxsplit=1, flags=re.I)
    if len(parts) == 2:
        # Polymarket 英超/英冠的 ordering 为 home：标题里主队在前
        return resolver.resolve(parts[0]), resolver.resolve(parts[1])
    return home, away


def group_games(events: list[dict], sport: str, resolver: TeamResolver | None = None,
                include_closed: bool = False) -> list[PolyGame]:
    """把事件按比赛归组。include_closed=True 时保留已结束的市场（研究导出、结算检查用）。"""
    resolver = resolver or default_resolver()
    games: dict[str, PolyGame] = {}
    for ev in events:
        slug = str(ev.get("slug") or "")
        mm = GAME_SLUG.match(slug)
        if not mm or mm.group("sport") != sport:
            continue
        bslug = base_slug(slug)
        home, away = _teams_from_event(ev, resolver)
        g = games.get(bslug)
        if g is None:
            g = PolyGame(base_slug=bslug, sport=sport, title=str(ev.get("title") or ""), home=home, away=away,
                         kickoff_utc=None)
            games[bslug] = g
        if not mm.group("more") and ev.get("title"):
            g.title = str(ev.get("title"))
        g.home = g.home or home
        g.away = g.away or away
        for m in ev.get("markets") or []:
            pm = parse_market(m, ev)
            if pm is None or (pm.closed and not include_closed):
                continue
            if g.kickoff_utc is None:
                ks = m.get("gameStartTime") or ev.get("startTime") or ev.get("eventDate")
                if ks:
                    try:
                        g.kickoff_utc = pd.Timestamp(ks).tz_localize("UTC") if pd.Timestamp(ks).tzinfo is None \
                            else pd.Timestamp(ks).tz_convert("UTC")
                        g.kickoff_source = "gamma"
                    except Exception:
                        pass
            g.markets.append(pm)
    # 开球时间以 slug 日期做健全性检查（gameStartTime 偶尔是旧值）；最终以赛程数据为准
    for g in games.values():
        mm = GAME_SLUG.match(g.base_slug)
        slug_day = pd.Timestamp(mm.group("date")).tz_localize("UTC") if mm else None
        if slug_day is None:
            continue
        lo, hi = slug_day - pd.Timedelta(hours=6), slug_day + pd.Timedelta(hours=30)
        if g.kickoff_utc is None or not (lo <= g.kickoff_utc <= hi):
            g.kickoff_utc = slug_day + pd.Timedelta(hours=14)
            g.kickoff_source = "slug_fallback"
    return list(games.values())


def _after_colon(q: str) -> str:
    """“主队 vs 客队: 主队 O/U 1.5” → “主队 O/U 1.5”。"""
    return q.rsplit(":", 1)[-1] if ":" in (q or "") else (q or "")


def _single_team(resolver: TeamResolver, texts: list[str], home: str, away: str) -> str | None:
    """依次在越来越宽的文字里找“只提到一支球队”的那一段，返回那支队。

    市场问题常以“主队 vs 客队:”开头，两队都会出现；在整段里找会选中名字更长的那队
    （曾把伊普斯维奇的单队大小球标成纽卡斯尔的）。两队都出现或都没出现的文字不作数。"""
    for t in texts:
        if not t:
            continue
        hits = [c for c in (home, away) if resolver.find_in_text(t, [c]) == c]
        if len(hits) == 1:
            return hits[0]
    return None


def assign_selections(game: PolyGame, resolver: TeamResolver | None = None) -> None:
    """把每个代币映射到比分矩阵上的 Selection（无法可靠映射的保持 None，不交易）。"""
    resolver = resolver or default_resolver()
    if not game.home or not game.away:
        return
    home, away = game.home, game.away
    for pm in game.markets:
        t = pm.market_type
        if t not in SUPPORTED_TYPES:
            continue
        if t == "moneyline":
            if "draw" in pm.question.lower() or pm.group_item_title.lower().startswith("draw"):
                yes, no = Selection("draw", label="平局"), Selection("not_draw", label="非平局")
            else:
                team = _single_team(resolver, [pm.group_item_title, _after_colon(pm.question), pm.question],
                                    home, away)
                if team == home:
                    yes, no = Selection("home_win", label=f"{home} 胜"), Selection("not_home_win", label=f"{home} 不胜")
                elif team == away:
                    yes, no = Selection("away_win", label=f"{away} 胜"), Selection("not_away_win", label=f"{away} 不胜")
                else:
                    continue
            for o in pm.outcomes:
                o.selection = yes if o.label.lower() == "yes" else no if o.label.lower() == "no" else None
        elif t == "spreads":
            if pm.line is None:
                continue
            q0 = pm.question.split("(")[0]
            named = _single_team(resolver, [pm.group_item_title, _after_colon(q0), q0], home, away)
            if named not in (home, away):
                continue
            n_side = "home" if named == home else "away"
            o_side = "away" if n_side == "home" else "home"
            for o in pm.outcomes:
                who = resolver.find_in_text(o.label, [home, away])
                if who == named:
                    o.selection = Selection("spread", side=n_side, line=pm.line, label=f"{named} {pm.line:+g}")
                elif who is not None:
                    o.selection = Selection("spread", side=o_side, line=-pm.line,
                                            label=f"{who} {-pm.line:+g}")
        elif t == "totals":
            if pm.line is None:
                continue
            for o in pm.outcomes:
                lab = o.label.lower()
                if lab.startswith("over"):
                    o.selection = Selection("total_over", line=pm.line, label=f"大 {pm.line:g}")
                elif lab.startswith("under"):
                    o.selection = Selection("total_under", line=pm.line, label=f"小 {pm.line:g}")
        elif t in TEAM_TOTAL_TYPES:
            if pm.line is None:
                continue
            if t == "soccer_home_team_totals":
                side, team = "home", home
            elif t == "soccer_away_team_totals":
                side, team = "away", away
            else:
                team = _single_team(resolver, [pm.group_item_title, _after_colon(pm.question)], home, away)
                if team not in (home, away):
                    continue
                side = "home" if team == home else "away"
            for o in pm.outcomes:
                lab = o.label.lower()
                if lab.startswith("over"):
                    o.selection = Selection("team_over", side=side, line=pm.line, label=f"{team} 大 {pm.line:g}")
                elif lab.startswith("under"):
                    o.selection = Selection("team_under", side=side, line=pm.line, label=f"{team} 小 {pm.line:g}")
        elif t == "both_teams_to_score":
            for o in pm.outcomes:
                lab = o.label.lower()
                o.selection = Selection("btts_yes", label="双进：是") if lab == "yes" else \
                    Selection("btts_no", label="双进：否") if lab == "no" else None


def discover_games(tag_id: int, sport: str, resolver: TeamResolver | None = None,
                   hours_ahead: float = 72.0) -> list[PolyGame]:
    resolver = resolver or default_resolver()
    games = group_games(list_events(tag_id), sport, resolver)
    now = pd.Timestamp.now(tz="UTC")
    out = []
    for g in games:
        if g.kickoff_utc is not None and not (now - pd.Timedelta(minutes=5) <= g.kickoff_utc <= now + pd.Timedelta(hours=hours_ahead)):
            continue
        assign_selections(g, resolver)
        out.append(g)
    return sorted(out, key=lambda g: (g.kickoff_utc or now))


# ---------------------------------------------------------------- 订单簿
def parse_book(b: dict) -> Book:
    bids = sorted(((float(x["price"]), float(x["size"])) for x in b.get("bids", []) or []), key=lambda t: -t[0])
    asks = sorted(((float(x["price"]), float(x["size"])) for x in b.get("asks", []) or []), key=lambda t: t[0])
    return Book(
        token_id=str(b.get("asset_id") or b.get("token_id") or ""),
        bids=bids,
        asks=asks,
        tick_size=_to_float(b.get("tick_size")) or 0.01,
        min_order_size=_to_float(b.get("min_order_size")) or 5.0,
        neg_risk=bool(b.get("neg_risk", False)),
        last_trade=_to_float(b.get("last_trade_price")),
    )


def fetch_books(token_ids: Iterable[str]) -> dict[str, Book]:
    ids = [t for t in dict.fromkeys(token_ids) if t]
    out: dict[str, Book] = {}
    for k in range(0, len(ids), 500):
        chunk = ids[k:k + 500]
        body = post_json(f"{CLOB}/books", [{"token_id": t} for t in chunk])
        for b in body or []:
            bk = parse_book(b)
            out[bk.token_id] = bk
    return out


def token_payout(market_id: str, token_id: str) -> float | None:
    """市场已结算时返回该代币的结算价（1 / 0 / 0.5），未结算返回 None。"""
    try:
        m = get_json(f"{GAMMA}/markets/{market_id}")
    except Exception as exc:
        log.warning("读取市场 %s 失败：%s", market_id, exc)
        return None
    if isinstance(m, list):
        m = m[0] if m else {}
    prices = [_to_float(x) for x in _json_list(m.get("outcomePrices"))]
    # V1 市场往往同时带 positionIds 和 clobTokenIds：我们下单用的是哪一个，就在哪一个里找位置
    ids = next((lst for lst in ([str(x) for x in _json_list(m.get("clobTokenIds"))],
                                [str(x) for x in _json_list(m.get("positionIds"))]) if str(token_id) in lst), [])
    if not m.get("closed") or not ids or len(prices) != len(ids):
        return None
    p = prices[ids.index(str(token_id))]
    if p is None or not (p <= 0.001 or p >= 0.999 or abs(p - 0.5) < 1e-6):
        return None
    return float(round(p * 2) / 2)


def geoblock() -> dict:
    return get_json(GEOBLOCK_URL)


def _normalize_history(body: Any) -> pd.DataFrame:
    """把不同格式的价格历史统一成 time（UTC）/ price 两列；认不出格式时抛 ValueError。"""
    data = body
    if isinstance(body, dict):
        data = next((body[k] for k in ("history", "data", "prices", "items") if isinstance(body.get(k), list)), None)
        if data is None:
            raise ValueError(f"价格历史格式无法识别：{list(body)[:6]}")
    if not isinstance(data, list):
        raise ValueError("价格历史格式无法识别")
    df = pd.DataFrame(data)
    if df.empty:
        return pd.DataFrame({"time": pd.Series(dtype="datetime64[ns, UTC]"), "price": pd.Series(dtype=float)})
    tcol = next((c for c in ("t", "timestamp", "time", "ts") if c in df.columns), None)
    pcol = next((c for c in ("p", "price", "value") if c in df.columns), None)
    if tcol is None or pcol is None:
        raise ValueError(f"价格历史缺少时间或价格字段：{list(df.columns)[:8]}")
    t = df[tcol]
    if pd.api.types.is_numeric_dtype(t):
        unit = "ms" if float(t.max()) > 1e11 else "s"
        time = pd.to_datetime(t, unit=unit, utc=True)
    else:
        time = pd.to_datetime(t, utc=True, errors="coerce")
    out = pd.DataFrame({"time": time, "price": pd.to_numeric(df[pcol], errors="coerce")}).dropna()
    return out.sort_values("time").reset_index(drop=True)


def price_history(token_id: str, start_ts: int | None = None, end_ts: int | None = None,
                  interval: str | None = None, bucket_seconds: int = 60) -> pd.DataFrame:
    """代币价格历史（time, price）。先用 Data API，失败或格式不符时改用 CLOB /prices-history。

    两个接口都失败时抛出异常，由调用方决定“留待下次”，不要把失败当成“没有成交”。
    """
    errors = []
    params: dict[str, Any] = {"token_id": token_id, "bucket_seconds": bucket_seconds}
    if interval:
        params["interval"] = interval
    else:
        params["start"] = start_ts
        if end_ts:
            params["end"] = end_ts
    first = None
    try:
        first = _normalize_history(get_json(f"{DATA_API}/v2/prices-history", params=params))
        if len(first):
            return first
        errors.append("data-api: 空")          # 较早的市场 Data API 返回空，CLOB 仍有数据
    except Exception as exc:
        errors.append(f"data-api: {exc}")
    cp: dict[str, Any] = {"market": token_id, "fidelity": max(1, int(bucket_seconds // 60))}
    if interval:
        cp["interval"] = interval
    else:
        cp["startTs"] = start_ts
        if end_ts:
            cp["endTs"] = end_ts
    try:
        return _normalize_history(get_json(f"{CLOB}/prices-history", params=cp))
    except Exception as exc:
        errors.append(f"clob: {exc}")
    if first is not None:
        return first
    raise RuntimeError("价格历史获取失败：" + "；".join(errors))
