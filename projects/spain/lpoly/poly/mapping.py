"""把 Polymarket 的每个盘口、每个结果代币映射成模型里的 Outcome（在哪些比分下兑付）。

映射不确定时宁可跳过：返回的 skipped 列表会写进报告，方便用 dump-markets 人工核对。
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass

import numpy as np

from ..model.markets import Outcome
from ..teams import TeamRegistry
from ..util.text import norm

_NUM = r"([+-]?\d+(?:\.\d+)?)"

# 只做全场（常规时间）进球类盘口。Polymarket 同一场比赛还挂着半场 / 下半场 / 角球 / 球员 / 先进球等盘口，
# 它们的标题和全场盘口几乎一样（如 "1st Half O/U 0.5"、"O/U 7.5 Total Corners"），
# 用全场比分矩阵去定价会算出完全错误的“优势”，所以按类型白名单 + 标题关键词双重排除。
FULL_TIME_TYPES = {"moneyline", "spreads", "totals", "soccer_team_totals", "both_teams_to_score", "soccer_exact_score"}
_NOT_FULL_TIME = re.compile(
    r"\b(?:1st|2nd|first|second)[\s-]+half\b|half[\s-]?time|\bcorners?\b|\bcards?\b|\bbookings?\b|"
    r"\bshots?\b|\bassists?\b|goalscorer|\bsaves?\b|score first|first to score|"
    r"primera parte|segunda parte|descanso|c[oó]rners?|tarjetas?", re.I)


@dataclass
class PMOutcome:
    token_id: str
    outcome: Outcome
    market_type: str
    question: str
    outcome_name: str
    market_id: str
    tick: float
    min_size: float
    fee_rate: float
    fee_exponent: float
    best_ask: float | None
    best_bid: float | None
    accepting: bool
    neg_risk: bool
    volume: float | None = None      # 这个盘口的累计成交额（USDC）
    first: bool = False              # 盘口的第一个代币（是 / 大球 / 第一个队的让球方向）
    condition_id: str | None = None  # 盘口的 conditionId（成交记录接口按它查，P0-4）
    opp_token_id: str | None = None  # 同一盘口的另一个代币


def payoff_key(outcome: Outcome | dict, n: int = 11) -> str:
    """兑付掩码（在哪些比分下兑付）的指纹：sha1 前 16 位。同一个结果不管来自哪个盘口，键都一样（P0-1）。"""
    o = Outcome.from_dict(outcome) if isinstance(outcome, dict) else outcome
    return hashlib.sha1(o.mask(n).astype(np.uint8).tobytes()).hexdigest()[:16]


def _loads(x):
    if isinstance(x, str):
        try:
            return json.loads(x)
        except ValueError:
            return []
    return x or []


def _fee(m: dict, default_rate: float) -> tuple[float, float]:
    if m.get("feesEnabled") is False:
        return 0.0, 1.0
    fs = m.get("feeSchedule") or {}
    try:
        rate = float(fs.get("rate")) if fs.get("rate") is not None else default_rate
    except (TypeError, ValueError):
        rate = default_rate
    try:
        exp = float(fs.get("exponent")) if fs.get("exponent") is not None else 1.0
    except (TypeError, ValueError):
        exp = 1.0
    return rate, exp


def _side_in(text: str, home: str, away: str, reg: TeamRegistry) -> str | None:
    hits = reg.find_in_text(text, [home, away])
    if len(hits) == 1:
        return "home" if hits[0] == home else "away"
    return None


_SLUG_SIDE = re.compile(r"-(?:team-total|spread)-(home|away)-")


def _strip_vs_prefix(q: str) -> str:
    """去掉 “A vs. B:” 前缀（单队盘口的标题前面是两队名，不能拿来判断盘口属于哪一队）。"""
    return re.sub(r"^.*?\bvs\.?\s+[^:]*:\s*", "", q or "", count=1)


def _side_from_raw(text: str, home_raw: str | None, away_raw: str | None) -> str | None:
    """标题里出现的是事件 teams[] 里哪一队的原名。两队原名都出现时（如 “Real Sociedad de Fútbol” 是 “…B” 的前缀）
    取更长的那个；仍分不出返回 None。"""
    if not text or not (home_raw or away_raw):
        return None
    t = f" {norm(text)} "
    h, a = norm(home_raw or ""), norm(away_raw or "")
    hit_h, hit_a = bool(h) and f" {h} " in t, bool(a) and f" {a} " in t
    if hit_h and hit_a:
        if f" {h} " in f" {a} " and len(a) > len(h):
            return "away"
        if f" {a} " in f" {h} " and len(h) > len(a):
            return "home"
        return None
    return "home" if hit_h else "away" if hit_a else None


def _side_by_alias(text: str, home: str, away: str, reg: TeamRegistry) -> str | None:
    """标题里出现的是哪一队的别名（整词）。两队都出现时，如果一队找到的最长别名包含另一队的（名字嵌套），取更长的。"""
    t = f" {norm(text)} "
    best = {}
    for side, team in (("home", home), ("away", away)):
        names = {a for a, c in reg.aliases.items() if c == team} | {norm(team)}
        hits = [n for n in names if len(n) >= 4 and f" {n} " in t]
        if hits:
            best[side] = max(hits, key=len)
    if len(best) == 1:
        return next(iter(best))
    if len(best) == 2:
        h, a = best["home"], best["away"]
        if f" {h} " in f" {a} " and len(a) > len(h):
            return "away"
        if f" {a} " in f" {h} " and len(h) > len(a):
            return "home"
    return None


def _resolve_side(m: dict, home: str, away: str, reg: TeamRegistry, home_raw: str | None = None,
                  away_raw: str | None = None, home_abbr: str | None = None, away_abbr: str | None = None,
                  text: str | None = None, moneyline: bool = False) -> tuple[str | None, str | None]:
    """盘口属于哪一队（P0-1）。三种判断：a. slug 标记（-team-total-home- / -spread-away-；胜负盘看 slug 是否以 -缩写 结尾）；
    b. 标题里的原名；c. 标题里的别名。标题只看 groupItemTitle（为空时看去掉 “A vs. B:” 前缀的 question），
    不再用完整的 question——前缀里两队都有，以前认不出本队名时会被判给前缀里的对手。
    有结果的必须一致，否则跳过（“盘口归属冲突”）；都没有结果也跳过。返回 (side, 跳过原因)。"""
    slug = str(m.get("slug") or "").lower()
    a = None
    if moneyline:
        if home_abbr and slug.endswith("-" + str(home_abbr).lower()):
            a = "home"
        elif away_abbr and slug.endswith("-" + str(away_abbr).lower()):
            a = "away"
    else:
        mm = _SLUG_SIDE.search(slug)
        a = mm.group(1) if mm else None
        mtype = str(m.get("sportsMarketType") or "").lower()
        if a is None and "team_total" in mtype:
            a = "home" if "home" in mtype else "away" if "away" in mtype else None
    if text is None:
        git = str(m.get("groupItemTitle") or "")
        text = git if git.strip() else _strip_vs_prefix(str(m.get("question") or ""))
    b = _side_from_raw(text, home_raw, away_raw)
    c = _side_by_alias(text, home, away, reg)
    vals = {x for x in (a, b, c) if x}
    if len(vals) == 1:
        return vals.pop(), None
    if len(vals) > 1:
        return None, "盘口归属冲突（slug / 原名 / 别名判断不一致）"
    return None, "盘口归属不明（标题里认不出是哪一队）"


def _outcome_side(name: str, home: str, away: str, reg: TeamRegistry, home_raw: str | None, away_raw: str | None) -> str | None:
    """让球盘 outcomes 是队名时：先按原名对，再按别名对。"""
    return _side_from_raw(name, home_raw, away_raw) or _side_by_alias(name, home, away, reg)


def check_unique_payoffs(outs: list["PMOutcome"], n: int = 11) -> tuple[list["PMOutcome"], list["PMOutcome"]]:
    """同一场比赛里，两个不同盘口（market_id）的代币兑付完全相同（同一盘口类型、同一兑付掩码）→ 疑似映射错误，
    两个盘口的代币都拿掉（P0-1）。返回 (保留, 丢弃)。不同类型的盘口本来就可能兑付相同（总进球小 0.5 与比分 0-0），不算。"""
    by_key: dict[tuple[str, str], set[str]] = {}
    for o in outs:
        by_key.setdefault((market_family(o.outcome), payoff_key(o.outcome, n)), set()).add(o.market_id)
    bad = set()
    for ms in by_key.values():
        if len(ms) > 1:
            bad |= ms
    return [o for o in outs if o.market_id not in bad], [o for o in outs if o.market_id in bad]


def _first_team_side(text: str, home: str, away: str, reg: TeamRegistry) -> str | None:
    """文字里先出现的是哪一队（用于 “球队名 (−1.5)” 这类写法）。"""
    t = f" {norm(text)} "
    pos = {}
    for side, team in (("home", home), ("away", away)):
        names = [a for a, c in reg.aliases.items() if c == team and len(a) >= 4] + [norm(team)]
        idx = [t.find(f" {n} ") for n in names if t.find(f" {n} ") >= 0]
        if idx:
            pos[side] = min(idx)
    if not pos:
        return None
    return min(pos, key=pos.get)


def map_market(m: dict, home: str, away: str, reg: TeamRegistry, default_fee: float = 0.05,
               home_raw: str | None = None, away_raw: str | None = None, home_abbr: str | None = None,
               away_abbr: str | None = None) -> tuple[list[PMOutcome], str | None]:
    """返回 (映射成功的代币列表, 跳过原因)。home_raw / away_raw / 缩写 = Polymarket 事件里两队的原名和缩写（可选）。"""
    if m.get("closed") or m.get("active") is False:
        return [], "closed"
    outcomes = [str(o) for o in _loads(m.get("outcomes"))]
    tokens = [str(t) for t in (_loads(m.get("clobTokenIds")) or _loads(m.get("positionIds")))]
    if len(outcomes) != len(tokens) or len(outcomes) < 2:
        return [], "outcomes/tokens mismatch"
    mtype = str(m.get("sportsMarketType") or "").lower()
    q = str(m.get("question") or "")
    git = str(m.get("groupItemTitle") or "")
    text = f"{q} {git}"
    low = text.lower()
    line = m.get("line")
    try:
        line = float(line) if line is not None and line != "" else None
    except (TypeError, ValueError):
        line = None
    if mtype and mtype not in FULL_TIME_TYPES:
        return [], f"非全场进球盘口（{mtype}）"
    if _NOT_FULL_TIME.search(text):
        return [], "非全场进球盘口（半场 / 角球 / 球员等）"
    names = [o.strip().lower() for o in outcomes]
    yes_no = names[:2] == ["yes", "no"]
    over_under = names[:2] == ["over", "under"]

    specs: list[Outcome | None] = []

    def yes_no_pair(base: Outcome) -> list[Outcome]:
        return [base, Outcome(**{**base.to_dict(), "negate": True})]

    # ---- 双方进球 ----
    if mtype == "both_teams_to_score" or "both teams to score" in low or "ambos equipos marcan" in low:
        if not yes_no:
            return [], "btts outcomes not yes/no"
        specs = [Outcome("btts_yes"), Outcome("btts_no")]
    # ---- 单队大小 ----
    elif "team_total" in mtype or "team total" in low:
        side, why = _resolve_side(m, home, away, reg, home_raw, away_raw, home_abbr, away_abbr)
        L = line if line is not None else _parse_ou(text)
        if side is None:
            return [], f"team total: {why}"
        if L is None or abs(L * 2) % 2 != 1:
            return [], "team total: line unknown or not a half line"
        if over_under:
            specs = [Outcome("team_over", team=side, line=L), Outcome("team_under", team=side, line=L)]
        elif yes_no:
            specs = yes_no_pair(Outcome("team_over", team=side, line=L))
        else:
            return [], "team total outcomes"
    # ---- 让球 ----
    elif mtype == "spreads" or "spread" in low or "handicap" in low:
        team_txt, h = _parse_spread_text(q, git)
        if h is None and line is not None:
            h = line
        if team_txt is not None:
            side, why = _resolve_side(m, home, away, reg, home_raw, away_raw, home_abbr, away_abbr, text=team_txt)
        elif not yes_no:     # 标题里没有 “球队 (−1.5)”：看第一个结果的队名，再和 slug 标记核对
            side, why = _resolve_side(m, home, away, reg, home_raw, away_raw, home_abbr, away_abbr, text=outcomes[0])
        else:
            side, why = _resolve_side(m, home, away, reg, home_raw, away_raw, home_abbr, away_abbr)
        if side is None:
            return [], f"spread: {why}"
        if h is None or abs(h * 2) % 2 != 1:
            return [], "spread: team/line unknown or not a half line"
        base = Outcome("spread", team=side, line=h)
        other = Outcome("spread", team="away" if side == "home" else "home", line=-h)
        if yes_no:
            specs = yes_no_pair(base)
        else:
            for o in outcomes[:2]:
                s = _outcome_side(o, home, away, reg, home_raw, away_raw)
                specs.append(base if s == side else other if s else None)
            if None in specs or specs[0] == specs[1]:
                return [], "spread outcomes not matched to teams"
    # ---- 总进球大小 ----
    elif mtype == "totals" or "o/u" in low or "over/under" in low or "total goals" in low:
        L = line if line is not None else _parse_ou(text)
        if L is None or abs(L * 2) % 2 != 1:
            return [], "total: line unknown or not a half line"
        # 没有明确类型、文字里只出现一支球队 → 其实是单队大小
        side = None if mtype == "totals" else _side_in(text, home, away, reg)
        if over_under:
            specs = ([Outcome("team_over", team=side, line=L), Outcome("team_under", team=side, line=L)] if side
                     else [Outcome("total_over", line=L), Outcome("total_under", line=L)])
        elif yes_no:
            specs = yes_no_pair(Outcome("team_over", team=side, line=L) if side else Outcome("total_over", line=L))
        else:
            return [], "total outcomes"
    # ---- 正确比分 ----
    elif mtype == "soccer_exact_score" or "exact score" in low or "correct score" in low:
        mm = re.search(r"(\d+)\s*[-–:]\s*(\d+)", git or q)
        if not mm or not yes_no:
            return [], "exact score unparsed"
        x, y = int(mm.group(1)), int(mm.group(2))
        if _first_team_side(q, home, away, reg) == "away":
            x, y = y, x
        specs = yes_no_pair(Outcome("exact", x=x, y=y))
    # ---- 胜平负 ----
    elif mtype == "moneyline" or (yes_no and (" win" in f" {low}" or "draw" in low or "empate" in low)):
        if not yes_no:
            return [], "moneyline outcomes not yes/no"
        if "draw" in low or "empate" in low:
            base = Outcome("draw")
        else:
            side, why = _resolve_side(m, home, away, reg, home_raw, away_raw, home_abbr, away_abbr, moneyline=True)
            if side is None:
                return [], f"moneyline: {why}"
            base = Outcome(side)
        specs = yes_no_pair(base)
    else:
        return [], f"unsupported market type '{mtype}'"

    rate, exp = _fee(m, default_fee)
    # Gamma 的 bestBid / bestAsk 是第一个代币的报价；第二个代币的卖价 = 1 − 第一个的买价，买价 = 1 − 第一个的卖价
    ba, bb = _f(m.get("bestAsk")), _f(m.get("bestBid"))
    quotes = [(ba, bb), (round(1 - bb, 4) if bb is not None else None, round(1 - ba, 4) if ba is not None else None)]
    out = []
    cond = str(m.get("conditionId") or "") or None
    for i, (name, tok, spec) in enumerate(zip(outcomes, tokens, specs)):
        if spec is None:
            continue
        q_ask, q_bid = quotes[min(i, 1)]
        opp = tokens[1 - i] if len(tokens) == 2 else None
        out.append(PMOutcome(
            token_id=tok, outcome=spec, market_type=mtype or "unknown", question=q, outcome_name=name,
            market_id=str(m.get("id") or m.get("conditionId") or ""),
            tick=float(m.get("orderPriceMinTickSize") or 0.01), min_size=float(m.get("orderMinSize") or 5),
            fee_rate=rate, fee_exponent=exp,
            best_ask=q_ask, best_bid=q_bid,
            accepting=m.get("acceptingOrders") is not False, neg_risk=bool(m.get("negRisk")),
            volume=_f(m.get("volumeNum") if m.get("volumeNum") not in (None, "") else m.get("volume")),
            first=(i == 0), condition_id=cond, opp_token_id=opp))
    return out, None


# 回测（pm_hist / pm-backtest）覆盖的盘口线：总进球 2.5、让球 ±1.5、单队进球 1.5；胜平负、双方进球不分线（P1-4）
BT_LINES = {"totals": (2.5,), "spreads": (1.5,), "team_totals": (1.5,)}


def bt_universe(outcome: Outcome | dict) -> int:
    """1 = 这个结果所在的盘口线在回测范围内；0 = 不在（例如单队进球 0.5、总进球 3.5）。"""
    o = Outcome.from_dict(outcome) if isinstance(outcome, dict) else outcome
    fam = market_family(o)
    if fam in ("moneyline", "btts"):
        return 1
    if fam in BT_LINES:
        return int(o.line is not None and any(abs(abs(o.line) - x) < 1e-9 for x in BT_LINES[fam]))
    return 0


def market_family(o: Outcome) -> str:
    return {"home": "moneyline", "draw": "moneyline", "away": "moneyline", "spread": "spreads",
            "total_over": "totals", "total_under": "totals", "team_over": "team_totals",
            "team_under": "team_totals", "btts_yes": "btts", "btts_no": "btts", "exact": "exact_score"}[o.kind]


def _f(x):
    try:
        return float(x) if x not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _parse_ou(text: str) -> float | None:
    m = re.search(r"(?:o/u|over/under|over|under|más de|menos de)\s*" + _NUM, text, flags=re.I)
    return float(m.group(1)) if m else None


def _parse_spread_text(q: str, git: str) -> tuple[str | None, float | None]:
    """“球队名 (−1.5)” → (球队那段文字, −1.5)。先看 groupItemTitle，再看 question。"""
    for t in (git, q):
        m = re.search(r"([^():]+?)\s*\(\s*" + _NUM + r"\s*\)", t or "")
        if m:
            return re.sub(r"^\s*spread\s*", "", m.group(1), flags=re.I), float(m.group(2))
    return None, None


def _parse_spread(q: str, git: str, home: str, away: str, reg: TeamRegistry) -> tuple[str | None, float | None]:
    for t in (git, q):
        m = re.search(r"([^():]+?)\s*\(\s*" + _NUM + r"\s*\)", t)
        if m:
            team_txt = re.sub(r"^\s*spread\s*", "", m.group(1), flags=re.I)
            side = _side_in(team_txt, home, away, reg)
            if side:
                return side, float(m.group(2))
    return None, None
