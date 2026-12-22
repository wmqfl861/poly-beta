"""Polymarket Gamma 接口：发现法甲/法乙比赛盘口，并把每个结果份额映射到比分网格上的兑付区域。

结构（2026-12 核实）：
  主事件  slug = fl1-<主>-<客>-YYYY-MM-DD    → 3 个 moneyline Yes/No 市场（negRisk）
  附属事件 slug = <主事件 slug>-more-markets → spreads / totals / both_teams_to_score / soccer_team_totals 等
所有盘口按 90 分钟 + 补时结算。
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import requests

from ..teams import canonical_team

log = logging.getLogger(__name__)

MAIN_SLUG_RE = re.compile(r"^(fl1|fr2)-[a-z0-9]+-[a-z0-9]+-(\d{4}-\d{2}-\d{2})$")
LEAGUE_BY_CODE = {"fl1": "F1", "fr2": "F2"}


@dataclass
class PMOutcome:
    """一个可买入的结果份额（Yes/No、Over/Under、某队 等）。"""

    match_key: str
    market_id: str
    question: str
    kind: str  # '1x2' | 'spread' | 'total' | 'team_total' | 'btts'
    selection: dict  # 传给 staking.win_mask 的参数
    outcome_label: str
    label_zh: str
    token_id: str
    tick: float = 0.01
    min_size: float = 5.0
    fee_rate: float = 0.05
    fee_exponent: float = 1.0
    accepting_orders: bool = True
    neg_risk: bool = False
    gamma_best_bid: float | None = None
    gamma_best_ask: float | None = None


@dataclass
class PMMatch:
    league: str
    slug: str
    title: str
    home_pm: str
    away_pm: str
    home: str | None
    away: str | None
    kickoff: datetime | None
    outcomes: list = field(default_factory=list)
    # 解析时丢弃的市场 {原因: 个数}（type:<类型> = 不支持的盘口类型，如半场；non_half_line = 非半球线；
    # spread_unknown_outcome = 让球市场的两个份额都认不出是哪队；closed；bad_shape）与告警 {fee_default, spread_swapped}
    skipped: dict = field(default_factory=dict)
    warnings: dict = field(default_factory=dict)

    @property
    def match_key(self) -> str:
        d = self.kickoff.strftime("%Y-%m-%d") if self.kickoff else self.slug[-10:]
        return f"{self.league}:{d}:{self.home or self.home_pm}-{self.away or self.away_pm}"


def _loads(v, default=None):
    if v is None:
        return default
    if isinstance(v, (list, dict)):
        return v
    try:
        return json.loads(v)
    except (TypeError, ValueError):
        return default


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def parse_title(title: str) -> tuple[str, str]:
    t = re.sub(r"\s+-\s+More Markets$", "", title or "").strip()
    parts = re.split(r"\s+vs\.?\s+", t, maxsplit=1)
    if len(parts) != 2:
        return "", ""
    return parts[0].strip(), parts[1].strip()


def parse_kickoff(market: dict) -> datetime | None:
    raw = market.get("gameStartTime") or market.get("eventStartTime") or market.get("endDate")
    if not raw:
        return None
    raw = str(raw).replace(" ", "T")
    if raw.endswith("+00"):
        raw += ":00"
    raw = raw.replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _market_type(m: dict) -> str | None:
    t = m.get("sportsMarketType")
    if not t and isinstance(m.get("sports"), dict):
        t = m["sports"].get("sportsMarketType")
    if t:
        return t
    q = m.get("question", "")
    if re.search(r"half|corner", q, re.I):
        return None
    if "end in a draw" in q or re.match(r"^Will .+ win on \d{4}-\d{2}-\d{2}\?$", q):
        return "moneyline"
    if q.startswith("Spread:"):
        return "spreads"
    if re.search(r"Both Teams to Score$", q):
        return "both_teams_to_score"
    if re.search(r":\s*O/U\s*[\d.]+$", q):
        return "totals"
    if re.search(r":\s*(\S.*?)\s+O/U\s*[\d.]+$", q):
        return "soccer_team_totals"
    return None


def _side_from_slug(slug: str, key: str) -> str | None:
    m = re.search(rf"{key}-(home|away)", slug or "")
    return m.group(1) if m else None


def _team_side(name: str, home_pm: str, away_pm: str) -> str | None:
    n = (name or "").strip().lower()
    if n == home_pm.lower():
        return "home"
    if n == away_pm.lower():
        return "away"
    ch, ca, cn = canonical_team(home_pm), canonical_team(away_pm), canonical_team(name)
    if cn and cn == ch:
        return "home"
    if cn and cn == ca:
        return "away"
    return None


SUPPORTED_TYPES = {"moneyline", "spreads", "totals", "both_teams_to_score", "soccer_team_totals"}
# 已知、有意不用的类型（半场、精确比分等）：只计数，不告警
IGNORED_TYPES = {"first_half_totals", "first_half_spreads", "first_half_moneyline", "soccer_halftime_result",
                 "soccer_exact_score", "first_half_both_teams_to_score", "corners", "total_corners"}


def _bump(d: dict | None, key: str) -> None:
    if d is not None:
        d[key] = d.get(key, 0) + 1


def is_half_line(line: float | None) -> bool:
    """半球线（…, 0.5, 1.5, 2.5, …）。Polymarket 二元合约在整数线/四分之一线上的走盘规则未知，这类市场不用。"""
    if line is None:
        return False
    return abs((abs(float(line)) * 2) % 2 - 1) < 1e-9


def classify_market(m: dict, home_pm: str, away_pm: str, match_key: str, names_zh=("主队", "客队"),
                    skipped: dict | None = None, warnings: dict | None = None) -> list[PMOutcome]:
    """把一个 Gamma 市场拆成若干 PMOutcome。不认识或不需要的市场返回空列表（原因计入 skipped）。

    校验（审计 P1-8）：让球市场核对 outcomes[0] 是不是问题里点名的那队（反了就交换两个份额的含义，两个名字都认不出
    就丢弃）；让球/大小球/单队大小只用半球线；没有 feeSchedule 时按 0.05 计费并记告警。"""
    mtype = _market_type(m)
    if mtype not in SUPPORTED_TYPES:
        _bump(skipped, f"type:{mtype or 'unknown'}")
        if mtype and mtype not in IGNORED_TYPES:
            log.warning("Polymarket 出现不支持的盘口类型 %s（%s），跳过", mtype, m.get("question", "")[:80])
        return []
    if m.get("closed") is True:
        _bump(skipped, "closed")
        return []
    outcomes = _loads(m.get("outcomes"), []) or []
    if str(m.get("version", "")).lower() == "v2" and m.get("positionIds"):
        tokens = _loads(m.get("positionIds"), []) or []
    else:
        tokens = _loads(m.get("clobTokenIds"), []) or []
    if len(outcomes) != 2 or len(tokens) != 2:
        _bump(skipped, "bad_shape")
        return []
    fee = m.get("feeSchedule") or {}
    if fee.get("rate") is None and m.get("feesEnabled") is not False:
        _bump(warnings, "fee_default")
        log.warning("Polymarket 市场没有 feeSchedule（%s）：按默认吃单费率 0.05 计", m.get("question", "")[:80])
    common = dict(
        match_key=match_key,
        market_id=str(m.get("id", "")),
        question=m.get("question", ""),
        tick=_f(m.get("orderPriceMinTickSize")) or 0.01,
        min_size=_f(m.get("orderMinSize")) or 5.0,
        fee_rate=_f(fee.get("rate")) if fee.get("rate") is not None else (0.0 if m.get("feesEnabled") is False else 0.05),
        fee_exponent=_f(fee.get("exponent")) or 1.0,
        accepting_orders=bool(m.get("acceptingOrders", True)),
        neg_risk=bool(m.get("negRisk", False)),
    )
    hz, az = names_zh
    slug = m.get("slug", "")
    line = _f(m.get("line"))
    q = m.get("question", "")
    out: list[PMOutcome] = []

    def add(k, kind, sel, label_zh, bid=None, ask=None):
        out.append(PMOutcome(kind=kind, selection=sel, outcome_label=str(outcomes[k]), label_zh=label_zh,
                             token_id=str(tokens[k]), gamma_best_bid=bid, gamma_best_ask=ask, **common))

    if mtype == "moneyline":
        meta = m.get("marketMetadata") or {}
        sel_line = meta.get("opticOddsSelectionLine")
        if sel_line not in ("home", "draw", "away"):
            if "end in a draw" in q:
                sel_line = "draw"
            else:
                mm = re.match(r"^Will (.+) win on", q)
                sel_line = _team_side(mm.group(1), home_pm, away_pm) if mm else None
        if sel_line is None:
            return []
        name = {"home": f"{hz}胜", "draw": "平局", "away": f"{az}胜"}[sel_line]
        bid, ask = _f(m.get("bestBid")), _f(m.get("bestAsk"))
        for k, o in enumerate(outcomes):
            yes = str(o).lower() == "yes"
            add(k, "1x2", {"result": sel_line, "negate": not yes}, f"胜平负·{name}·{'是' if yes else '否'}",
                bid if yes else None, ask if yes else None)
    elif mtype == "spreads":
        side = _side_from_slug(slug, "spread")
        if side is None:
            mm = re.match(r"^Spread:\s*(.+?)\s*\(", q)
            side = _team_side(mm.group(1), home_pm, away_pm) if mm else None
        if side is None or line is None:
            mm = re.search(r"\(([-+]?\d+(?:\.\d+)?)\)", q)
            line = line if line is not None else (_f(mm.group(1)) if mm else None)
        if side is None or line is None:
            _bump(skipped, "unparsed")
            return []
        if not is_half_line(line):
            _bump(skipped, "non_half_line")
            return []
        # 哪个份额是"点名的那队赢盘"：核对 outcomes 的队名（2026-12 实测 outcomes[0] 就是点名的队，但接口不保证）
        o0, o1 = str(outcomes[0]).strip().lower(), str(outcomes[1]).strip().lower()
        if {o0, o1} == {"yes", "no"}:
            named = 0 if o0 == "yes" else 1
        else:
            s0, s1 = _team_side(outcomes[0], home_pm, away_pm), _team_side(outcomes[1], home_pm, away_pm)
            if s0 == side or (s0 is None and s1 is not None and s1 != side):
                named = 0
            elif s1 == side or (s0 is not None and s0 != side):
                named = 1
            else:
                _bump(skipped, "spread_unknown_outcome")
                log.warning("让球市场的份额认不出是哪队，跳过：%s %s", q[:80], outcomes)
                return []
        if named == 1:
            _bump(warnings, "spread_swapped")
        team_zh = hz if side == "home" else az
        opp_zh = az if side == "home" else hz
        add(named, "spread", {"side": side, "line": line}, f"让球·{team_zh} {line:+g}")
        add(1 - named, "spread", {"side": side, "line": line, "negate": True}, f"让球·{opp_zh} {-line:+g}")
    elif mtype == "totals":
        if line is None:
            mm = re.search(r"O/U\s*([\d.]+)", q)
            line = _f(mm.group(1)) if mm else None
        if line is None:
            _bump(skipped, "unparsed")
            return []
        if not is_half_line(line):
            _bump(skipped, "non_half_line")
            return []
        for k, o in enumerate(outcomes):
            d = "over" if str(o).lower().startswith("over") else "under"
            add(k, "total", {"direction": d, "line": line}, f"总进球·{'大' if d == 'over' else '小'} {line:g}")
    elif mtype == "soccer_team_totals":
        side = _side_from_slug(slug, "team-total")
        if side is None:
            mm = re.search(r":\s*(\S.*?)\s+O/U", q)
            side = _team_side(mm.group(1), home_pm, away_pm) if mm else None
        if line is None:
            mm = re.search(r"O/U\s*([\d.]+)", q)
            line = _f(mm.group(1)) if mm else None
        if side is None or line is None:
            _bump(skipped, "unparsed")
            return []
        if not is_half_line(line):
            _bump(skipped, "non_half_line")
            return []
        team_zh = hz if side == "home" else az
        for k, o in enumerate(outcomes):
            d = "over" if str(o).lower().startswith("over") else "under"
            add(k, "team_total", {"side": side, "direction": d, "line": line},
                f"单队·{team_zh} {'大' if d == 'over' else '小'} {line:g}")
    elif mtype == "both_teams_to_score":
        if re.search(r"half", q, re.I):
            return []
        for k, o in enumerate(outcomes):
            yes = str(o).lower() == "yes"
            add(k, "btts", {"answer": "yes" if yes else "no"}, f"双方进球·{'是' if yes else '否'}")
    return out


class GammaClient:
    def __init__(self, base_url: str = "https://gamma-api.polymarket.com", timeout: int = 20, session=None):
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        self.s = session or requests.Session()

    def _get(self, path: str, params=None):
        r = self.s.get(f"{self.base}{path}", params=params, timeout=self.timeout)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()

    def sports(self) -> list[dict]:
        return self._get("/sports") or []

    def event_by_slug(self, slug: str) -> dict | None:
        return self._get(f"/events/slug/{slug}")

    def list_upcoming_main_events(self, tag_id: int | str | None = None, days: int = 4, series_id: str | None = None,
                                  page_size: int = 50, max_pages: int = 20) -> list[dict]:
        """列出某联赛未来 N 天的主事件（不含 -more-markets 等附属事件）。

        按文档化参数过滤：tag_id（法甲 102070、法乙 102871）、closed=false、end_date_min/max；
        series_id 不在文档里，只作为附加条件传入。结果再按 slug 日期做一次本地过滤。
        """
        now = datetime.now(timezone.utc)
        params = {
            "closed": "false",
            "limit": page_size,
            "end_date_min": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end_date_max": (now + timedelta(days=days + 1)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        if tag_id is not None:
            params["tag_id"] = tag_id
        if series_id:
            params["series_id"] = series_id
        found, seen = [], set()
        for page in range(max_pages):
            params["offset"] = page * page_size
            batch = self._get("/events", params) or []
            if not batch:
                break
            for ev in batch:
                slug = ev.get("slug", "")
                m = MAIN_SLUG_RE.match(slug)
                if not m or slug in seen:
                    continue
                d = datetime.strptime(m.group(2), "%Y-%m-%d").replace(tzinfo=timezone.utc)
                if now - timedelta(days=1) <= d <= now + timedelta(days=days + 1):
                    seen.add(slug)
                    found.append(ev)
            if len(batch) < page_size:
                break
        return found

    def load_match(self, main_event: dict, names_zh: tuple | None = None) -> PMMatch | None:
        slug = main_event.get("slug", "")
        m = MAIN_SLUG_RE.match(slug)
        if not m:
            return None
        league = LEAGUE_BY_CODE.get(m.group(1), m.group(1))
        home_pm, away_pm = parse_title(main_event.get("title", ""))
        markets = list(main_event.get("markets") or [])
        if not markets:
            full = self.event_by_slug(slug) or {}
            markets = list(full.get("markets") or [])
        more = self.event_by_slug(f"{slug}-more-markets")
        if more:
            markets += list(more.get("markets") or [])
        kickoff = next((parse_kickoff(x) for x in markets if parse_kickoff(x)), None)
        match = PMMatch(league, slug, main_event.get("title", ""), home_pm, away_pm,
                        canonical_team(home_pm), canonical_team(away_pm), kickoff)
        nz = names_zh or (match.home or home_pm, match.away or away_pm)
        for mk in markets:
            match.outcomes.extend(classify_market(mk, home_pm, away_pm, match.match_key, nz,
                                                  skipped=match.skipped, warnings=match.warnings))
        return match
