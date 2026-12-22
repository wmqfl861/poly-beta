"""Polymarket Gamma API：发现德甲/德乙比赛盘口，并把每个结果代币映射成 MarketSpec。

要点（docs.polymarket.com/market-data/fetching-markets）：
- GET /sports 给出每个联赛的 tag id；比赛事件 slug 形如 bun-bay-hof-2026-02-08（德甲）、bl2-mun-fcm-2026-03-22（德乙）。
- 一场比赛的盘口分布在主事件和同 slug 加后缀的伴随事件里（如 -more-markets），也可用 gameId 查全部事件。
- 市场的 sportsMarketType：moneyline / spreads / totals / both_teams_to_score / soccer_team_totals / first_half_totals …
- outcomes、outcomePrices、clobTokenIds 是 JSON 编码的字符串。
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import pandas as pd
import requests

from ..model.markets import MarketSpec
from ..textutil import best_match, team_key

GAMMA_BASE = "https://gamma-api.polymarket.com"
SPORT_CODES = {"BL1": "bun", "BL2": "bl2"}
TAG_SLUG_GUESSES = {"BL1": ["bundesliga"], "BL2": ["bundesliga-2", "2-bundesliga"]}
COMPANION_SUFFIXES = ("-more-markets",)


def _jlist(v) -> list:
    if isinstance(v, list):
        return v
    if isinstance(v, str):
        try:
            out = json.loads(v)
            return out if isinstance(out, list) else []
        except json.JSONDecodeError:
            return []
    return []


def _f(v, default=None):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


@dataclass
class PMToken:
    token_id: str
    outcome: str
    spec: MarketSpec
    question: str
    market_id: str
    sports_market_type: str
    tick_size: float = 0.01
    min_size: float = 5.0
    fee_rate: float = 0.05
    fee_exponent: float = 1.0
    fees_enabled: bool = True
    neg_risk: bool = False
    is_first_outcome: bool = True
    best_bid_first: float | None = None
    best_ask_first: float | None = None


@dataclass
class PMGame:
    league: str
    slug: str
    title: str
    home: str
    away: str
    kickoff: pd.Timestamp | None
    game_id: str | None
    tokens: list[PMToken] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)   # F14：题目里的线和 line 字段对不上而跳过的盘口


def _side(name: str, home: str, away: str) -> str | None:
    hit = best_match(name, [home, away], key=team_key, cutoff=0.75)
    if hit is None:
        k = team_key(name)
        if team_key(home) and team_key(home) in k:
            return "home"
        if team_key(away) and team_key(away) in k:
            return "away"
        return None
    return "home" if hit == home else "away"


def _fee(m: dict) -> tuple[float, float, bool]:
    fs = m.get("feeSchedule") or {}
    rate = _f(fs.get("rate"), 0.05)
    if rate is not None and rate > 1:  # 若以基点给出
        rate = rate / 10000.0
    return float(rate or 0.0), float(_f(fs.get("exponent"), 1.0) or 1.0), bool(m.get("feesEnabled", True))


def infer_market_type(m: dict) -> str:
    smt = (m.get("sportsMarketType") or (m.get("sports") or {}).get("sportsMarketType") or "").strip().lower()
    if smt:
        return smt
    q = (m.get("question") or "").lower()
    if q.startswith("spread"):
        return "spreads"
    if "both teams to score" in q:
        return "both_teams_to_score"
    if "o/u" in q:
        return "soccer_team_totals" if re.search(r"^[^:]*?\b(?!vs\b)\w+\s+o/u", q) and " vs" not in q.split("o/u")[0] else "totals"
    if " win" in q or "draw" in q:
        return "moneyline"
    return ""


def _same_line(a: float, b: float) -> bool:
    return abs(a - b) < 1e-9


def parse_market(m: dict, home: str, away: str, problems: list | None = None) -> list[PMToken]:
    """把一个 Gamma 市场解析成两个结果代币（各带 MarketSpec）。无法识别的返回 []。

    F14：题目里的线和 line 字段都有时交叉核对——让球盘绝对值必须相等、符号以题目为准，题目没写正负号时用 line 的符号；
    总进球、单队进球必须相等。对不上就返回 []，并把说明追加到 problems（给运行状态计数）。"""
    def bad(why: str) -> list:
        if problems is not None:
            problems.append(f"{m.get('question') or m.get('id')}：{why}")
        return []

    outcomes = [str(o) for o in _jlist(m.get("outcomes"))]
    tokens = [str(t) for t in _jlist(m.get("clobTokenIds"))]
    if len(outcomes) != 2 or len(tokens) != 2:
        return []
    q = m.get("question") or ""
    git = m.get("groupItemTitle") or ""
    smt = infer_market_type(m)
    low = [o.lower() for o in outcomes]
    first: MarketSpec | None = None

    if smt == "moneyline":
        if "draw" in q.lower() or "draw" in git.lower():
            yes = MarketSpec("draw")
        else:
            mt = re.search(r"will (.+?) win", q, flags=re.I)
            side = _side(git or (mt.group(1) if mt else q), home, away)
            if side is None:
                return []
            yes = MarketSpec("home_win" if side == "home" else "away_win")
        first = yes if low[0] == "yes" else yes.complement()
    elif smt == "spreads":
        mt = re.search(r"spread:\s*(.+?)\s*\(([-+]?\d+(?:\.\d+)?)\)", q, flags=re.I) or re.search(
            r"(.+?)\s*\(([-+]?\d+(?:\.\d+)?)\)", git)
        if not mt:
            return []
        side = _side(mt.group(1), home, away)
        if side is None:
            return []
        num, ln_q = mt.group(2), float(mt.group(2))
        ln_f = _f(m.get("line"))
        if ln_f is not None:
            if not _same_line(abs(ln_q), abs(ln_f)):
                return bad(f"题目里的让球 {num} 和 line 字段 {ln_f:g} 对不上")
            if num[0] not in "+-":                      # 题目没写正负号：用 line 的符号
                ln_q = abs(ln_q) if ln_f >= 0 else -abs(ln_q)
        spec = MarketSpec("spread", ln_q, side)
        o0 = _side(outcomes[0], home, away)
        first = spec if (o0 is None or o0 == side) else spec.complement()
    elif smt == "totals":
        ln = _f(m.get("line"))
        mt = re.search(r"o/u\s*(\d+(?:\.\d+)?)", q, flags=re.I)
        if ln is not None and mt and not _same_line(abs(ln), float(mt.group(1))):
            return bad(f"题目里的总进球线 {mt.group(1)} 和 line 字段 {ln:g} 对不上")
        ln = abs(ln) if ln is not None else (float(mt.group(1)) if mt else None)
        if ln is None:
            return []
        first = MarketSpec("total_over" if low[0].startswith("over") else "total_under", ln)
    elif smt == "soccer_team_totals":
        tail = q.split(":")[-1]
        mt = re.search(r"(.+?)\s*o/u\s*(\d+(?:\.\d+)?)", tail, flags=re.I)
        if not mt:
            return []
        side = _side(mt.group(1), home, away)
        if side is None:
            return []
        ln = float(mt.group(2))
        ln_f = _f(m.get("line"))
        if ln_f is not None and not _same_line(abs(ln_f), ln):
            return bad(f"题目里的进球线 {mt.group(2)} 和 line 字段 {ln_f:g} 对不上")
        first = MarketSpec("team_over" if low[0].startswith("over") else "team_under", ln, side)
    elif smt == "both_teams_to_score":
        yes = MarketSpec("btts_yes")
        first = yes if low[0] == "yes" else yes.complement()
    else:
        return []

    rate, expo, enabled = _fee(m)
    common = dict(
        question=q, market_id=str(m.get("id", "")), sports_market_type=smt,
        tick_size=_f(m.get("orderPriceMinTickSize"), 0.01) or 0.01, min_size=_f(m.get("orderMinSize"), 5.0) or 5.0,
        fee_rate=rate, fee_exponent=expo, fees_enabled=enabled, neg_risk=bool(m.get("negRisk", False)),
        best_bid_first=_f(m.get("bestBid")), best_ask_first=_f(m.get("bestAsk")),
    )
    return [
        PMToken(tokens[0], outcomes[0], first, is_first_outcome=True, **common),
        PMToken(tokens[1], outcomes[1], first.complement(), is_first_outcome=False, **common),
    ]


def teams_of_event(ev: dict) -> tuple[str, str] | None:
    teams = ev.get("teams") or []
    h = next((t.get("name") for t in teams if (t.get("ordering") or "").lower() == "home"), None)
    a = next((t.get("name") for t in teams if (t.get("ordering") or "").lower() == "away"), None)
    if h and a:
        return h, a
    mt = re.match(r"\s*(.+?)\s+vs\.?\s+(.+?)\s*$", ev.get("title") or "")
    return (mt.group(1), mt.group(2)) if mt else None


def build_game(league: str, main: dict, companions: list[dict]) -> PMGame | None:
    ha = teams_of_event(main)
    if ha is None:
        return None
    home, away = ha
    markets = {}
    for ev in [main, *companions]:
        for m in ev.get("markets") or []:
            markets[str(m.get("id"))] = m
    kick = None
    for m in markets.values():
        if m.get("gameStartTime"):
            kick = pd.Timestamp(m["gameStartTime"])
            break
    if kick is None and (main.get("startTime") or main.get("endDate")):
        kick = pd.Timestamp(main.get("startTime") or main.get("endDate"))
    if kick is not None:
        kick = kick.tz_localize("UTC") if kick.tzinfo is None else kick.tz_convert("UTC")
    g = PMGame(league, main.get("slug", ""), main.get("title", ""), home, away, kick, str(main.get("gameId") or "") or None)
    for m in markets.values():
        toks = parse_market(m, home, away, g.problems)
        if toks:
            g.tokens.extend(toks)
        else:
            g.skipped.append(m.get("question") or str(m.get("id")))
    return g


class GammaClient:
    def __init__(self, base: str = GAMMA_BASE, session: requests.Session | None = None, timeout: float = 20.0):
        self.base = base.rstrip("/")
        self.s = session or requests.Session()
        self.timeout = timeout

    def get(self, path: str, params: dict | None = None):
        """GET 并解析 JSON；404 返回 None；连接错误、超时、429 / 5xx 重试两次（F14：以前只试一次）。"""
        from ..httputil import get_json

        return get_json(self.s, f"{self.base}{path}", params=params, timeout=self.timeout, allow_404=True)

    def sports(self) -> list[dict]:
        return self.get("/sports") or []

    def tag_ids_for(self, code: str) -> list[str]:
        """联赛专属标签：/sports 里只出现在这个联赛下的标签（通用的「体育」「比赛」「足球」标签被排除）。"""
        sports = self.sports()
        count: dict[str, int] = {}
        for s in sports:
            for t in str(s.get("tags", "")).split(","):
                if t.strip():
                    count[t.strip()] = count.get(t.strip(), 0) + 1
        for s in sports:
            if str(s.get("sport", "")).lower() == code:
                tags = [t.strip() for t in str(s.get("tags", "")).split(",") if t.strip() and t.strip() != "1"]
                own = [t for t in tags if count.get(t, 0) == 1]
                return own or tags
        return []

    def open_events(self, tag_id: str, page_size: int = 100, max_pages: int = 10) -> list[dict]:
        out = []
        for page in range(max_pages):
            batch = self.get("/events", {"tag_id": tag_id, "closed": "false", "limit": page_size, "offset": page * page_size}) or []
            out.extend(batch)
            if len(batch) < page_size:
                break
        return out

    def event_by_slug(self, slug: str) -> dict | None:
        return self.get(f"/events/slug/{slug}")

    def resolved_payouts(self, token_ids, chunk: int = 20) -> dict[str, float]:
        """已结算市场里每个结果代币的兑付（0 / 0.5 / 1），用来核对我们的结算、给延期 / 取消的比赛兜底（F2）。

        GET /markets?clob_token_ids=<id>&clob_token_ids=<id>…&closed=true（不加 closed=true 查不到已结束的市场；
        审核时实测一次查 3 个 token 可用）。只收 closed 为真、outcomePrices 之和为 1、每个值都是 0 / 0.5 / 1 的市场，
        按 clobTokenIds 的顺序对应到 token；还没结算完（价格是 0.9995 这种）的不收。"""
        toks = list(dict.fromkeys(str(t) for t in token_ids if t is not None and str(t) and str(t) != "nan"))
        out: dict[str, float] = {}
        for i in range(0, len(toks), max(1, int(chunk))):
            part = toks[i:i + max(1, int(chunk))]
            ms = self.get("/markets", {"clob_token_ids": part, "closed": "true", "limit": max(20, 2 * len(part))}) or []
            for m in ms if isinstance(ms, list) else []:
                if not m.get("closed"):
                    continue
                ids = [str(t) for t in _jlist(m.get("clobTokenIds"))]
                px = [_f(x) for x in _jlist(m.get("outcomePrices"))]
                if not ids or len(ids) != len(px) or any(p is None for p in px):
                    continue
                if abs(sum(px) - 1.0) > 1e-6 or any(min(abs(p - v) for v in (0.0, 0.5, 1.0)) > 1e-6 for p in px):
                    continue
                for t, p in zip(ids, px):
                    if t in part:
                        out[t] = min((0.0, 0.5, 1.0), key=lambda v: abs(v - p))
        return out

    def discover_games(self, league: str, horizon_days: float = 10, now: pd.Timestamp | None = None,
                       extra_tag_ids: list[str] | None = None) -> list[PMGame]:
        code = SPORT_CODES[league]
        pat = re.compile(rf"^{code}-[a-z0-9]+-[a-z0-9]+-\d{{4}}-\d{{2}}-\d{{2}}$")
        now = now or pd.Timestamp.now(tz="UTC")
        events: dict[str, dict] = {}
        for tag in (extra_tag_ids or []) + self.tag_ids_for(code):
            for ev in self.open_events(tag):
                if pat.match(ev.get("slug", "")):
                    events[ev["slug"]] = ev
        if not events:  # /sports 里没找到标签时，按常见 tag_slug 再试一次
            for ts in TAG_SLUG_GUESSES.get(league, []):
                for ev in self.get("/events", {"tag_slug": ts, "closed": "false", "limit": 500}) or []:
                    if pat.match(ev.get("slug", "")):
                        events[ev["slug"]] = ev
        games = []
        for slug, ev in sorted(events.items()):
            day = pd.Timestamp(slug[-10:], tz="UTC")
            if not (now - pd.Timedelta(days=1) <= day <= now + pd.Timedelta(days=horizon_days)):
                continue
            comps = [c for c in (self.event_by_slug(slug + suf) for suf in COMPANION_SUFFIXES) if c]
            g = build_game(league, ev, comps)
            if g:
                games.append(g)
        return games
