"""Polymarket 只读接口：发现意甲 / 意乙比赛盘口、读取订单簿、历史价格。

- Gamma API（https://gamma-api.polymarket.com）：赛事 / 盘口发现，免 key。
  /sports 返回各联赛元数据（意甲队页路径前缀 sea，意乙 itsb）；/sports/market-types 列出盘口类型，
  足球相关包括 moneyline、spreads、totals、both_teams_to_score、soccer_team_totals 等。
- CLOB API（https://clob.polymarket.com）：/book 订单簿。
- Data API（https://data-api.polymarket.com）：/v2/prices-history 历史价格（CLOB 的 /prices-history 2026-12 停用，返回 410）、
  /v2/trades 成交记录。
- 下单请用官方 py-clob-client-v2 或新的统一 SDK（Polymarket/py-sdk），需要钱包签名，本模块不含下单。

注意：本文件未在联网环境中测试。Gamma 返回字段名（如 sportsMarketType、line、clobTokenIds、
outcomes）请先打印一条真实返回核对后再依赖。
"""
from __future__ import annotations

import json
import re

import requests

from polybeta.core import Fee

from ..model.markets import AWAY, HOME, Market
from ..news.entity import club_key

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
DATA_API = "https://data-api.polymarket.com"


# 取不到 /sports 时用的 series id（2026-12 实测：意甲 10203、意乙 10676）
SERIES_FALLBACK = {"serie_a": "10203", "serie_b": "10676"}
RETRY_WAITS = (1.0, 2.0, 4.0)  # 超时、连接错误、429、5xx 重试 3 次，分别等 1、2、4 秒


def _retryable(e: Exception) -> bool:
    if isinstance(e, (requests.Timeout, requests.ConnectionError)):
        return True
    resp = getattr(e, "response", None)
    code = getattr(resp, "status_code", None)
    return code is not None and (code == 429 or code >= 500)


def _get(url: str, params: dict | None = None, timeout: float = 15.0, waits: tuple = RETRY_WAITS, sleep=None,
         http_get=None):
    """GET 一个只读接口。网络超时、连接错误、429、5xx 按 waits 退避重试；其他错误（4xx）直接抛出。"""
    import time

    sleep = sleep or time.sleep
    http_get = http_get or requests.get
    for k in range(len(waits) + 1):
        try:
            r = http_get(url, params=params, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001
            if k >= len(waits) or not _retryable(e):
                raise
            sleep(waits[k])


def get_sports() -> list[dict]:
    return _get(f"{GAMMA}/sports")


def _iso_utc(t) -> str:
    import pandas as pd

    ts = pd.Timestamp(t)
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def list_events(
    series_id: str | int | None = None,
    tag_id: str | int | None = None,
    limit: int = 50,
    end_date_min=None,
    end_date_max=None,
    max_pages: int = 20,
) -> list[dict]:
    """列出未关闭的赛事（自动翻页）。

    一定要给 end_date_min：不给时 Gamma 会先返回几个月前仍未关闭的“球员道具”赛事（2026-12 实测），
    真正要扫的比赛排在后面。比赛类赛事的 endDate 就是开球时间，所以 end_date_min=现在 即“尚未开球”。
    """
    params = {"active": "true", "closed": "false", "limit": limit}
    if series_id is not None:
        params["series_id"] = series_id
    if tag_id is not None:
        params["tag_id"] = tag_id
    if end_date_min is not None:
        params["end_date_min"] = _iso_utc(end_date_min)
    if end_date_max is not None:
        params["end_date_max"] = _iso_utc(end_date_max)
    out: list[dict] = []
    for page in range(max_pages):
        batch = _get(f"{GAMMA}/events", {**params, "offset": page * limit})
        out.extend(batch)
        if len(batch) < limit:
            break
    return out


def get_book(token_id: str) -> dict:
    """返回 {'bids': [(p, size)...] 由高到低, 'asks': [(p, size)...] 由低到高}。"""
    raw = _get(f"{CLOB}/book", {"token_id": token_id})
    bids = sorted(((float(x["price"]), float(x["size"])) for x in raw.get("bids", [])), reverse=True)
    asks = sorted((float(x["price"]), float(x["size"])) for x in raw.get("asks", []))
    return {"bids": bids, "asks": asks}


def event_tokens(events: list[dict]) -> list[str]:
    return list(dict.fromkeys(str(t) for e in events for m in e.get("markets") or []
                              for t in _as_list(m.get("clobTokenIds"))))


def prefetched_book_fn(events: list[dict], workers: int = 6, fetch=None, only_events: list[dict] | None = None):
    """先并发读好这些赛事所有盘口的订单簿，返回给 scan 用的 book_fn（读不到的再现读一次）。
    一轮意甲 + 意乙约 1,400 个 token，逐个读要 8–9 分钟，并发读 1–2 分钟。
    only_events 给了（scan --books window）：只读这些赛事（下单时段内的比赛）的 CLOB 订单簿，其余 token 的 book_fn
    返回 None，scan 改用 Gamma 自带的买一卖一（不再联网）。"""
    from concurrent.futures import ThreadPoolExecutor

    fetch = fetch or get_book
    window = only_events is not None
    tokens = event_tokens(only_events if window else events)

    def one(tok):
        try:
            return tok, fetch(tok)
        except Exception:  # noqa: BLE001 —— 读不到的留给 scan 时再试
            return tok, None

    with ThreadPoolExecutor(max_workers=workers) as ex:
        books = dict(ex.map(one, tokens))

    def book_fn(token):
        if window and str(token) not in books:
            return None  # 时段外：用 Gamma 报价
        b = books.get(str(token))
        return b if b is not None else fetch(token)

    book_fn.n_clob = len(tokens)
    return book_fn


def price_points(token_id: str, start: int, end: int, bucket_seconds: int = 600, get=None,
                 max_pages: int = 20) -> list[tuple[int, float]]:
    """一个结果 token 从 start 到 end（Unix 秒）的显示价，每 bucket_seconds 秒一个点，按时间排好：[(时间戳秒, 价格), ...]。
    每个点是那一格开始时的价格。CLOB 的 /prices-history 在 2026-12 停用了（HTTP 410），改用 data-api 的 /v2/prices-history
    （参数 token_id、start、end、bucket_seconds，按 cursor 翻页）。区间两端附带的快照点（resolution_seconds 为 0）不要：
    结束那一刻的快照有时是结算后的 0 / 1；只有快照、没有正常的点时，才用结束之前的快照。"""
    get = get or _get
    params = {"token_id": str(token_id), "start": int(start), "end": int(end), "bucket_seconds": int(bucket_seconds)}
    pts, snaps = [], []
    for _ in range(max_pages):
        r = get(f"{DATA_API}/v2/prices-history", params) or {}
        for x in r.get("data") or []:
            p = (int(x["timestamp"]), float(x["price"]))
            (pts if (x.get("resolution_seconds") or 0) > 0 else snaps).append(p)
        page = r.get("pagination") or {}
        if not (page.get("has_more") and page.get("next_cursor")):
            break
        params = {**params, "cursor": page["next_cursor"]}
    return sorted(set(pts or [s for s in snaps if s[0] < int(end)]))


def price_history(token_id: str, interval: str = "1w", fidelity: int = 60) -> list[dict]:
    """最近一段时间（interval，例如 1d、1w）的显示价，fidelity 分钟一个点：[{"t": 时间戳秒, "p": 价格}, ...]。"""
    r = _get(f"{DATA_API}/v2/prices-history", {"token_id": str(token_id), "interval": interval,
                                               "bucket_seconds": int(fidelity * 60)})
    return [{"t": int(x["timestamp"]), "p": float(x["price"])} for x in r.get("data") or []
            if (x.get("resolution_seconds") or 0) > 0]


# ----------------------------------------------------------------------------
# 把 Gamma 的市场对象映射成 Market
# ----------------------------------------------------------------------------

_SPREAD = re.compile(r"spread:\s*(.+?)\s*\(([-+]?\d+(?:\.\d+)?)\)", re.I)
_OU = re.compile(r"o/u\s*(\d+(?:\.\d+)?)", re.I)


def _as_list(v) -> list:
    if isinstance(v, str):
        try:
            return json.loads(v)
        except json.JSONDecodeError:
            return [v]
    return list(v or [])


def _side_of(team_text: str, home: str, away: str) -> str | None:
    """先找完全相同的队名，再看包含关系，两边都包含时取匹配更长的一边。
    米兰德比：'FC Internazionale Milano' 里含 'milan'，只看包含关系会把国米的让球当成 AC 米兰的。"""
    t = club_key(team_text)
    hk, ak = club_key(home), club_key(away)
    if not t:
        return None
    if t == hk or t == ak:
        return HOME if t == hk else AWAY
    h_ok = bool(hk) and (hk in t or t in hk)
    a_ok = bool(ak) and (ak in t or t in ak)
    if h_ok and a_ok:
        # 两边都沾边：取和 t 重合更多的那一边
        return HOME if min(len(hk), len(t)) > min(len(ak), len(t)) else AWAY
    return HOME if h_ok else AWAY if a_ok else None


def _as_dict(v) -> dict:
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            return {}
    return v if isinstance(v, dict) else {}


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


TEAM_TOTAL_TYPES = {"soccer_team_totals", "team_totals", "soccer_home_team_totals", "soccer_away_team_totals", "team_totals_home", "team_totals_away"}


def parse_market(mkt: dict, home: str, away: str) -> dict | None:
    """把 Gamma 市场对象映射成 Market；只认全场盘口（半场、球员等类型一律跳过）。

    已用 2026-12 的真实返回核对过：问题文本如 'Will ACF Fiorentina win on 2026-12-07?'、
    'Spread: ACF Fiorentina (-1.5)'、'X vs. Y: O/U 2.5'、'X vs. Y: Both Teams to Score'、
    'X vs. Y: Cagliari Calcio O/U 1.5'；sportsMarketType 为 moneyline / spreads / totals /
    both_teams_to_score / soccer_team_totals；bestBid、bestAsk 对应 outcomes 的第一项。
    返回 {'market', 'yes_token', 'no_token', 'question', 'neg_risk', 'tick', 'fee_rate', 'fee_exponent', 'min_size',
    'yes_bid', 'yes_ask'}（fee_exponent：手续费公式 rate × (p(1−p))^exponent 的指数；min_size：最小下单份数 orderMinSize）。
    """
    q = mkt.get("question") or mkt.get("groupItemTitle") or ""
    mtype = (mkt.get("sportsMarketType") or mkt.get("sports_market_type") or "").lower()
    outcomes = [str(o) for o in _as_list(mkt.get("outcomes"))]
    tokens = [str(t) for t in _as_list(mkt.get("clobTokenIds"))]
    if len(tokens) != 2 or len(outcomes) != 2:
        return None
    ql = q.lower()
    if not mtype:  # 没有类型字段时才靠问题文本猜，且排除半场
        if "half" in ql:
            return None
        mtype = ("moneyline" if ql.startswith("will ") else "spreads" if ql.startswith("spread")
                 else "both_teams_to_score" if "both teams to score" in ql else "")
    line = _num(mkt.get("line"))
    tail = q.split(":")[-1]  # 'X vs. Y: Cagliari Calcio O/U 1.5' → 'Cagliari Calcio O/U 1.5'

    market: Market | None = None
    yes_idx = 0
    if mtype == "moneyline":
        sel = str(_as_dict(mkt.get("marketMetadata")).get("opticOddsSelectionLine", "")).lower()
        if sel == "draw" or (not sel and "draw" in ql):
            market = Market("draw")
        else:
            side = {"home": HOME, "away": AWAY}.get(sel) or _side_of(q, home, away)
            market = Market("home_win" if side == HOME else "away_win") if side else None
    elif mtype == "spreads":
        m = _SPREAD.search(q)
        if m:
            side = _side_of(m.group(1), home, away)
            market = Market("spread", float(m.group(2)), side) if side else None
            yes_idx = next((k for k, o in enumerate(outcomes) if _side_of(o, home, away) == side), 0)
    elif mtype in {"totals", "total_goals"}:
        ln = line if line is not None else (float(_OU.search(tail).group(1)) if _OU.search(tail) else None)
        market = Market("total", ln) if ln is not None else None
        yes_idx = next((k for k, o in enumerate(outcomes) if o.lower() in {"over", "yes"}), 0)
    elif mtype in TEAM_TOTAL_TYPES:
        ln = line if line is not None else (float(_OU.search(tail).group(1)) if _OU.search(tail) else None)
        side = HOME if "home" in mtype else AWAY if "away" in mtype else _side_of(_OU.split(tail)[0], home, away)
        market = Market("team_total", ln, side) if (ln is not None and side) else None
        yes_idx = next((k for k, o in enumerate(outcomes) if o.lower() in {"over", "yes"}), 0)
    elif mtype == "both_teams_to_score":
        market = Market("btts")
        yes_idx = next((k for k, o in enumerate(outcomes) if o.lower() == "yes"), 0)
    if market is None:
        return None
    bid, ask = _num(mkt.get("bestBid")), _num(mkt.get("bestAsk"))
    if yes_idx == 1:  # Gamma 的 bestBid/bestAsk 对应 outcomes[0]，YES 在第二位时要翻转
        bid, ask = (None if ask is None else 1 - ask), (None if bid is None else 1 - bid)
    return {
        "market": market,
        "yes_token": tokens[yes_idx],
        "no_token": tokens[1 - yes_idx],
        "condition_id": mkt.get("conditionId"),
        "question": q,
        "neg_risk": bool(mkt.get("negRisk", False)),
        "tick": float(mkt.get("orderPriceMinTickSize") or 0.01),
        "fee_rate": Fee.of(mkt).rate,          # feesEnabled = False 的盘口是 0；没写费率的按体育类 0.05
        "fee_exponent": Fee.of(mkt).exponent,
        "min_size": _num(mkt.get("orderMinSize")),
        "yes_bid": bid,
        "yes_ask": ask,
    }


def book_from_gamma(pm: dict, side: str) -> dict:
    """不调 CLOB 时，用 Gamma 自带的最优买卖价近似订单簿（数量未知，记为无穷大）。"""
    inf = float("inf")
    if side == "YES":
        bid, ask = pm.get("yes_bid"), pm.get("yes_ask")
    else:
        bid = None if pm.get("yes_ask") is None else 1 - pm["yes_ask"]
        ask = None if pm.get("yes_bid") is None else 1 - pm["yes_bid"]
    return {"bids": [(bid, inf)] if bid else [], "asks": [(ask, inf)] if ask else []}


_MORE = re.compile(r"\s*[-–]\s*more markets\s*$", re.I)
LEAGUE_SPORT_CODES = {"serie_a": "sea", "serie_b": "itsb"}


def series_ids(get_sports_fn=None, log=print) -> dict[str, str]:
    """意甲 / 意乙的 series id：先查 /sports，查不到（网络错误或字段变了）就用 SERIES_FALLBACK。"""
    try:
        found = series_ids_from_sports((get_sports_fn or get_sports)())
    except Exception as e:  # noqa: BLE001
        if log:
            log(f"Polymarket /sports 取不到（{type(e).__name__}），用内置的 series id {SERIES_FALLBACK}")
        found = {}
    return {**SERIES_FALLBACK, **found}


def series_ids_from_sports(sports: list[dict]) -> dict[str, str]:
    """从 /sports 的返回里找意甲（sea）、意乙（itsb）的 series id。字段名未联网核对，可用命令行参数覆盖。"""
    out = {}
    for s in sports or []:
        code = str(s.get("sport", "")).lower()
        for lg, c in LEAGUE_SPORT_CODES.items():
            if code == c and s.get("series") not in (None, ""):
                out[lg] = str(s["series"]).split(",")[0].strip()
    return out


def _naive_utc(value):
    import pandas as pd

    t = pd.Timestamp(value)
    return t.tz_convert(None) if t.tzinfo is not None else t


def event_kickoff(event: dict):
    """开球时间（UTC，无时区）。优先用盘口的 gameStartTime，其次用赛事的时间字段。"""
    for m in event.get("markets", []):
        for k in ("gameStartTime", "game_start_time"):
            if m.get(k):
                return _naive_utc(m[k])
    for k in ("startTime", "eventDate", "startDate", "endDate"):
        if event.get(k):
            return _naive_utc(event[k])
    return None


_MATCH_SLUG = re.compile(r"-\d{4}-\d{2}-\d{2}(?:-more-markets)?$")
_SIDE_TITLE = re.compile(r"\s+[-–]\s+(?!more markets\s*$)[^-–]+$", re.I)


def is_side_event(event: dict) -> bool:
    """'… - Total Corners'、'… - Player Props' 这类附属赛事（角球、球员道具等）不是进球盘，必须跳过：
    角球大小的 sportsMarketType 也可能叫 totals，混进来会被当成进球大小定价。"""
    slug = event.get("slug") or ""
    if slug and not _MATCH_SLUG.search(slug):
        return True
    return bool(_SIDE_TITLE.search(event.get("title") or ""))


def parse_event(event: dict) -> tuple[str, str, list[dict]]:
    """从赛事标题 'Home vs. Away'（可带 ' - More Markets' 后缀）取出主客队，再解析其下全部盘口。附属赛事返回空列表。"""
    title = _MORE.sub("", event.get("title", ""))
    side = is_side_event(event)
    if side:
        title = _SIDE_TITLE.sub("", title)
    parts = re.split(r"\s+vs\.?\s+|\s+–\s+|\s+-\s+", title, maxsplit=1)
    home, away = (parts + [""])[:2] if len(parts) == 2 else (title, "")
    if side:
        return home.strip(), away.strip(), []
    parsed = [p for m in event.get("markets", []) if (p := parse_market(m, home, away))]
    return home.strip(), away.strip(), parsed
