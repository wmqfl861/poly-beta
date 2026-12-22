"""比赛日主流程：模型 λ → 市场先验融合 → 各调整层 → 比分矩阵 → 与 Polymarket 比价 → 仓位 → 报告。

数据获取（网络）放在 scripts/run_matchday.py；这里只做计算，方便离线测试与回放。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .betting.edge import EdgeConfig, effective_cost, evaluate_edge, ev_per_dollar
from .betting.kelly import cap_daily, joint_kelly_full
from .features.availability import Absence, Player, availability_adjustments, lineup_loss
from .features.discipline import red_card_adjustments, team_red_rate
from .features.schedule_form import form_adjustments, rest_adjustments
from .iosafe import atomic_to_csv, atomic_write_text
from .logutil import redact
from .model.dixon_coles import DCModel
from .model.ensemble import Adjustment, apply_adjustments, blend_lambdas, probability_std
from .model.market_implied import devig_power, implied_lambdas
from .model.markets import MarketSpec, market_table, price
from .model.score_matrix import score_matrix
from .polymarket.clob import Book
from .polymarket.gamma import PMToken
from .textutil import person_key

BEIJING = "Asia/Shanghai"


@dataclass
class MatchInput:
    league: str
    home: str                      # 与模型一致的队名
    away: str
    kickoff: pd.Timestamp          # UTC
    odds: dict | None = None       # Pinnacle 十进制赔率：h/d/a，可选 total_line/over/under
    absences: dict[str, list[Absence]] = field(default_factory=dict)
    squads: dict[str, list[Player]] = field(default_factory=dict)
    news: dict[str, dict] = field(default_factory=dict)     # 队名 → events_to_signals() 的输出
    rest_days: dict[str, float | None] = field(default_factory=dict)
    referee_factor: float = 1.0
    flags: list[str] = field(default_factory=list)
    labels: dict[str, str] = field(default_factory=dict)    # 模型队名 → 报告里显示的队名
    lam_override: tuple[float, float] | None = None          # 特征模型给出的 (λ主, λ客)；为空时用 DC
    lam_dc: tuple[float, float] | None = None                # DC 模型的 (λ主, λ客)，只用于报告对照
    model_kind: str = "dc"                                   # 这场实际用的进球模型：glm（特征模型）/ dc（F11）

    def __post_init__(self) -> None:
        if self.lam_override is not None and self.model_kind == "dc":
            self.model_kind = "glm"

    def label(self, team: str) -> str:
        return self.labels.get(team, team)


@dataclass
class MatchPricing:
    inp: MatchInput
    lam_model: tuple[float, float]
    lam_market: tuple[float, float] | None
    lam_base: tuple[float, float]
    lam_final: tuple[float, float]
    rho: float
    adjustments: pd.DataFrame
    availability: dict[str, pd.DataFrame]
    matrix: np.ndarray
    cov_log: np.ndarray
    flags: list[str]
    ref_matrix: np.ndarray | None = None      # 锐利赔率（Pinnacle 优先）反推的比分矩阵，只作参考
    gap_flag: float = 0.08                    # 模型与参考相差这么多个百分点以上就标注
    ref_book: str | None = None               # 参考赔率来自哪家（pinnacle / matchbook … / fdcouk_avg）；没有参考时为空

    def prob(self, spec: MarketSpec) -> float:
        return price(self.matrix, spec)["p_win"]

    def ref_prob(self, spec: MarketSpec) -> float:
        return price(self.ref_matrix, spec)["p_win"] if self.ref_matrix is not None else float("nan")


def price_match(inp: MatchInput, model: DCModel, cfg, history: pd.DataFrame | None = None) -> MatchPricing:
    a = cfg.adjustments
    lam_model = tuple(inp.lam_override) if inp.lam_override else model.lambdas(inp.home, inp.away)
    lam_market = None
    o = inp.odds or {}
    if cfg.market_prior.enabled and all(o.get(k) for k in ("h", "d", "a")):
        ph, _, pa = devig_power([o["h"], o["d"], o["a"]])
        p_over = devig_power([o["over"], o["under"]])[0] if o.get("over") and o.get("under") else None
        mh, ma, _ = implied_lambdas(ph, pa, p_over, float(o.get("total_line") or 2.5), model.rho)
        lam_market = (mh, ma)
    w = float(cfg.market_prior.w_model) if lam_market else 1.0
    lam_base = blend_lambdas(lam_model, lam_market, w)
    # 已被赔率吸收的信息（赔率时间 − priced_in_hours 之前公开的伤停、赛程、红牌倾向等）只修正模型那一份；
    # 更新的消息同时修正市场那一份。否则市场权重很大时会把同一条伤病算两次。
    odds_asof = None
    if lam_market is not None:
        odds_asof = pd.Timestamp(o["asof"]) if o.get("asof") is not None else pd.Timestamp.now(tz="UTC")
        odds_asof = odds_asof.tz_localize("UTC") if odds_asof.tzinfo is None else odds_asof
    lag = pd.Timedelta(hours=float(getattr(cfg.market_prior, "priced_in_hours", 2.0) or 0.0))

    def fresh(ts) -> bool:
        if odds_asof is None or ts is None:
            return False
        ts = pd.Timestamp(ts)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts
        return ts > odds_asof - lag

    adjs: list[Adjustment] = []          # 作用于模型
    adjs_fresh: list[Adjustment] = []    # 作用于市场（新消息）
    flags = list(inp.flags)
    avail: dict[str, pd.DataFrame] = {}
    hist_league = history[history["league"] == inp.league] if history is not None and "league" in history else history
    for side, team in (("home", inp.home), ("away", inp.away)):
        news = inp.news.get(team, {})
        cleared = {person_key(n) for n in news.get("cleared", [])}
        absn = [x for x in inp.absences.get(team, []) if not (person_key(x.player) in cleared and x.source not in ("dfb", "lineup", "cards"))]
        absn += list(news.get("absences", []))
        if absn:
            av = a.availability
            squad = inp.squads.get(team, [])
            d_att, d_def, det = lineup_loss(squad, absn, av.default_start_rate)
            avail[team] = det
            adjs += availability_adjustments(side, team, d_att, d_def, k_att=av.k_att, k_def=av.k_def, cap=av.cap)
            new_absn = [x for x in absn if fresh(x.asof)]
            if new_absn:
                fa, fd, _ = lineup_loss(squad, new_absn, av.default_start_rate)
                adjs_fresh += [Adjustment(x.side, x.log_mult, x.source, x.reason + "（新消息）", x.asof, x.meta)
                               for x in availability_adjustments(side, team, fa, fd, k_att=av.k_att, k_def=av.k_def, cap=av.cap)]
        if a.red_card.enabled and hist_league is not None and {"hr", "ar"} <= set(hist_league.columns):
            r_t, r_l = team_red_rate(hist_league, team, inp.kickoff.tz_localize(None) if inp.kickoff.tzinfo else inp.kickoff)
            rc = a.red_card
            adjs += red_card_adjustments(side, team, r_t, r_l, inp.referee_factor, rc.remaining_frac, rc.down, rc.up)
        adjs += rest_adjustments(side, team, inp.rest_days.get(team), a.rest.threshold_days, a.rest.pct)
        if a.form.shrink > 0 and hist_league is not None:
            ref = inp.kickoff.tz_localize(None) if inp.kickoff.tzinfo else inp.kickoff
            adjs += form_adjustments(side, team, model, hist_league, ref, a.form.n, a.form.shrink, a.form.cap)
        if a.news.enabled:
            for x in news.get("adjustments", []):
                adjs.append(x)
                if fresh(x.asof):
                    adjs_fresh.append(x)
            flags += list(news.get("flags", []))

    mh_, ma_, _ = apply_adjustments(lam_model[0], lam_model[1], adjs, a.cap_total)
    reference_only = w >= 1.0
    if lam_market is not None and not reference_only:
        kh_, ka_, _ = apply_adjustments(lam_market[0], lam_market[1], adjs_fresh, a.cap_total)
        lh, la = blend_lambdas((mh_, ma_), (kh_, ka_), w)
    else:
        lh, la = mh_, ma_
        adjs_fresh = []
    target = "模型" if lam_market is not None and not reference_only else "模型（赔率只作参考）" if lam_market is not None else "模型（无赔率）"
    rows = [{"side": x.side, "source": x.source, "reason": x.reason, "pct": x.pct(), "target": target,
             "eff_pct": math.exp(w * x.log_mult) - 1} for x in adjs]
    rows += [{"side": x.side, "source": x.source, "reason": x.reason, "pct": x.pct(), "target": "市场（新消息）",
              "eff_pct": math.exp((1 - w) * x.log_mult) - 1} for x in adjs_fresh]
    table = pd.DataFrame(rows, columns=["side", "source", "reason", "pct", "target", "eff_pct"])
    m = score_matrix(lh, la, model.rho)
    cov = model.log_lambda_cov(inp.home, inp.away) * (w**2)
    ref = score_matrix(lam_market[0], lam_market[1], model.rho) if lam_market is not None else None
    gap = float(getattr(cfg.market_prior, "gap_flag", 0.08) or 0.08)
    ref_book = (o.get("book_1x2") or None) if lam_market is not None else None
    return MatchPricing(inp, lam_model, lam_market, lam_base, (lh, la), model.rho, table, avail, m, cov, flags, ref, gap, ref_book)


def _quote(t: PMToken, books: dict[str, Book]) -> tuple[float | None, float | None, list[tuple[float, float]]]:
    """该代币的 (卖一, 买一, 卖单列表)。没有订单簿时用 Gamma 市场上的 bestBid/bestAsk 推出。"""
    b = books.get(t.token_id)
    if b is not None and (b.asks or b.bids):
        return b.best_ask, b.best_bid, b.asks
    if t.is_first_outcome:
        return t.best_ask_first, t.best_bid_first, []
    ask = 1 - t.best_bid_first if t.best_bid_first else None
    bid = 1 - t.best_ask_first if t.best_ask_first else None
    return ask, bid, []


FOCUS_MIN_EV = 0.08   # 试验性清单 / 纸面记录的 EV 门槛（paper.MIN_EV）；depth_usd 按它算
REVIEW_PREFIX = "需复核"


def blocking_flags(flags: list[str], mode: str = "all") -> list[str]:
    """哪些 flag 会拦住正式建议（F23 第 2 行）：all（默认，现状）= 全部都拦；review_only = 只有「需复核：…」开头的拦，
    「新闻把对手球员 X 记到了 Y 名下，已去掉」「没有取到外部赔率」这类说明性的只显示。正式建议门槛是用户规则，D10 没答复，默认 all。"""
    if mode == "review_only":
        return [f for f in flags if str(f).startswith(REVIEW_PREFIX)]
    if mode != "all":
        raise ValueError(f"edge.flags_block 只能是 all / review_only，现在是 {mode!r}")
    return list(flags)


def evaluate_tokens(p: MatchPricing, tokens: list[PMToken], books: dict[str, Book], cfg) -> pd.DataFrame:
    e = cfg.edge
    specs = list({t.spec.key(): t.spec for t in tokens}.values())
    stds = probability_std(*p.lam_final, p.cov_log, p.rho, specs) if specs else {}
    blocking = blocking_flags(p.flags, getattr(e, "flags_block", "all"))
    base_m = score_matrix(p.lam_model[0], p.lam_model[1], p.rho)   # O1：不带任何调整层的特征模型（回测里验证过的那个）
    rows = []
    for t in tokens:
        ask, bid, asks = _quote(t, books)
        b = books.get(t.token_id)
        src = "book" if b is not None and (b.asks or b.bids) else "gamma"   # F14：报价来自订单簿还是 Gamma 摘要（没有挂单量）
        q = p.prob(t.spec)
        ecfg = EdgeConfig(min_ev=e.min_ev, z_min=e.z_min, min_price=e.min_price, max_price=e.max_price, w_model=e.w_model,
                          max_mid_spread=e.max_mid_spread, fee_rate=t.fee_rate if t.fees_enabled else 0.0, fee_exponent=t.fee_exponent,
                          q_min=getattr(e, "q_min", 0.0), q_max=getattr(e, "q_max", 1.0))
        r = evaluate_edge(q, stds.get(t.spec.key(), 0.0), ask, bid, ecfg, blocking)
        q_ref = p.ref_prob(t.spec)
        rows.append({
            "league": p.inp.league, "home": p.inp.home, "away": p.inp.away, "kickoff_utc": p.inp.kickoff,
            "home_label": p.inp.label(p.inp.home), "away_label": p.inp.label(p.inp.away),
            "market": t.spec.label(p.inp.label(p.inp.home), p.inp.label(p.inp.away)), "spec": t.spec, "pm_type": t.sports_market_type,
            "outcome": t.outcome, "token_id": t.token_id, "tick": t.tick_size, "min_size": t.min_size, "neg_risk": t.neg_risk,
            "fee_rate": ecfg.fee_rate, "fee_exp": ecfg.fee_exponent, "q_model": q, "q_std": r.q_std, "q_used": r.q_used,
            "best_bid": bid, "best_ask": ask, "cost": r.cost, "ev": r.ev, "z": r.z, "kelly_full": r.kelly_full,
            "passed": r.passed, "why_not": "; ".join(r.reasons), "_asks": asks,
            # 没有参考赔率时 gap_big 为空（不是 False）：「不知道」不能算进「差距不大」
            "q_ref": q_ref, "gap": q - q_ref, "gap_big": bool(abs(q - q_ref) >= p.gap_flag) if q_ref == q_ref else None,
            "ref_book": p.ref_book, "model_kind": p.inp.model_kind,
            # 盘口本身（F15：gap_check_weekend.py 等不用再从中文盘口名反解析）
            "kind": t.spec.kind, "line": t.spec.line, "team": t.spec.team, "negate": t.spec.negate,
            # F14：报价来源；卖一档的份数；含费 EV 仍 ≥ 8% 的档位合计可成交美元（Gamma 摘要报价没有挂单量，两者为空）
            "quote_src": src, "ask_size": float(asks[0][1]) if asks else float("nan"),
            "depth_usd": _depth_cap_usd(asks, q, FOCUS_MIN_EV, ecfg.fee_rate, ecfg.fee_exponent)[0] if asks else float("nan"),
            "q_base": price(base_m, t.spec)["p_win"],
        })
    return pd.DataFrame(rows)


def _depth_cap_usd(asks: list[tuple[float, float]], q: float, min_ev: float, rate: float, expo: float) -> tuple[float, float]:
    """沿卖单逐档累加，直到该档含费 EV 低于门槛。返回 (可投入美元, 最高限价)。"""
    usd, limit = 0.0, 0.0
    for px, size in sorted(asks):
        c = effective_cost(px, rate, expo)
        if ev_per_dollar(q, c) < min_ev:
            break
        usd += size * c
        limit = px
    return usd, limit


def size_match(p: MatchPricing, cands: pd.DataFrame, cfg, bankroll: float) -> pd.DataFrame:
    """对通过过滤的注做同场联合凯利，再按收缩比例、分数凯利、单注/单场上限和订单簿深度裁剪。"""
    st = cfg.staking
    ok = cands[cands["passed"]].copy()
    if ok.empty:
        return ok
    full = joint_kelly_full(p.matrix, [(s, c) for s, c in zip(ok["spec"], ok["cost"])])
    shrink = np.clip((ok["q_used"] - ok["cost"]) / np.maximum(ok["q_model"] - ok["cost"], 1e-9), 0, 1).to_numpy()
    f = np.minimum(full * shrink * st.kelly_fraction, st.max_single)
    if f.sum() > st.max_match:
        f *= st.max_match / f.sum()
    ok["stake_frac"] = f
    usd, limits = [], []
    for (_, r), fi in zip(ok.iterrows(), f):
        want = fi * bankroll
        if r["_asks"]:
            cap, lim = _depth_cap_usd(r["_asks"], r["q_used"], cfg.edge.min_ev, r["fee_rate"], r["fee_exp"])
            want, lim = min(want, cap), (lim or r["best_ask"])
        else:
            lim = r["best_ask"]
        usd.append(want)
        limits.append(lim)
    ok["stake_usd"] = usd
    ok["limit_price"] = limits
    ok["shares"] = [u / effective_cost(l, fr, fe) if l else 0.0 for u, l, fr, fe in zip(usd, limits, ok["fee_rate"], ok["fee_exp"])]
    ok = ok[(ok["stake_usd"] >= st.min_stake_usd) & (ok["shares"] >= ok["min_size"])]
    return ok


def finalize_day(recs: pd.DataFrame, cfg, bankroll: float) -> pd.DataFrame:
    if recs.empty:
        return recs
    recs = recs.copy()
    recs["stake_frac"] = cap_daily(recs["stake_frac"].to_numpy(), cfg.staking.max_day)
    scale = np.where(recs["stake_usd"] > 0, recs["stake_frac"] * bankroll / recs["stake_usd"].replace(0, np.nan), 1.0)
    scale = np.minimum(np.nan_to_num(scale, nan=1.0), 1.0)
    recs["stake_usd"] *= scale
    recs["shares"] *= scale
    return recs


# ---------------- 报告 ----------------
REF_NAMES = {"pinnacle": "Pinnacle", "fdcouk_avg": "市场平均"}


def ref_name(book) -> str | None:
    """参考赔率来源的显示名：pinnacle → Pinnacle，fdcouk_avg → 市场平均（football-data.co.uk），其他照写；没有 → None。"""
    if not isinstance(book, str) or not book:
        return None
    return REF_NAMES.get(book, book)


def ref_title(book) -> str:
    """「Pinnacle 参考」或「参考（市场平均）」「参考（matchbook）」。不知道来源时沿用「Pinnacle 参考」。"""
    n = ref_name(book)
    return "Pinnacle 参考" if n in (None, "Pinnacle") else f"参考（{n}）"


def truthy(x) -> bool:
    """True / numpy True / 字符串 "True" 为真；False、空值（None、NaN）、其他字符串为假。"""
    if x is None:
        return False
    if isinstance(x, str):
        return x.strip().lower() == "true"
    try:
        return bool(x) and x == x
    except (TypeError, ValueError):
        return False


def _ref_cell(q_ref, gap_big, book, mark: str = " ⚠") -> str:
    """表格里参考概率那一格：不是 Pinnacle 时注明来源。"""
    if q_ref is None or q_ref != q_ref:
        return "—"
    n = ref_name(book)
    src = f"（{n}）" if n not in (None, "Pinnacle") else ""
    return f"{q_ref:.1%}{src}" + (mark if truthy(gap_big) else "")


def _ref_note(books) -> list[str]:
    """表里出现了 Pinnacle 以外的参考时，在表下说明一句。"""
    names = sorted({ref_name(b) for b in books if ref_name(b) not in (None, "Pinnacle")})
    if not names:
        return []
    txt = "、".join(names)
    extra = "；「市场平均」是取不到 Pinnacle 时用的 football-data.co.uk 多家平均赔率" if "市场平均" in names else ""
    return ["", f"「Pinnacle 参考」一列里注明（{txt}）的，参考概率不是来自 Pinnacle{extra}。"]


def _bj(ts: pd.Timestamp) -> str:
    t = ts if ts.tzinfo else ts.tz_localize("UTC")
    return t.tz_convert(BEIJING).strftime("%m-%d %H:%M")


_EVENT_ZH = {"injury": "伤病", "illness": "生病", "suspension": "停赛", "doubtful": "出战成疑", "return": "复出",
             "lineup_hint": "首发线索", "rotation": "轮换", "coach_change": "换帅", "motivation": "战意", "other": "其他"}
_STATUS_ZH = {"out": "缺阵", "doubtful": "成疑", "available": "可出场", "probable_starter": "大概率首发", "bench": "替补"}


FOCUS_TYPES = ("both_teams_to_score", "soccer_team_totals")


def focus_table(cands: pd.DataFrame, min_ev: float = 0.08, q_band: tuple[float, float] = (0.0, 1.0)) -> list[str]:
    """试验性清单：双方都进球、单队进球数里模型 EV ≥ 8% 的结果（不受第二道门槛限制）。

    对照 Polymarket 2025/26 至今的历史价格，这两类盘口在开球前约 24 小时按此规则买，收益为正；离开球越近越弱。尚未证实，只作参考。
    """
    if cands.empty or "pm_type" not in cands:
        return []
    d = cands[cands["pm_type"].isin(FOCUS_TYPES) & (cands["ev"] >= min_ev) & cands["best_ask"].between(0.05, 0.95)
              & cands["q_model"].between(*q_band)].copy()
    band = "" if q_band == (0.0, 1.0) else f"，模型概率 {q_band[0]:.0%}–{q_band[1]:.0%}"
    head = ["", f"## 试验性：双方都进球、单队进球数（模型 EV ≥ {min_ev:.0%}{band}）", "",
            "回测（对照 Polymarket 2025/26 至今的历史价格）里，只在这两类盘口、开球前约 24 小时按这个规则买，收益为正，"
            "但样本还小、尚未证实；离开球越近效果越弱。不受「优势 ≥ 2 倍标准误」那道门槛限制，所以不算正式建议。", ""]
    if d.empty:
        return head + ["本次没有符合条件的盘口。"]
    now = pd.Timestamp.now(tz="UTC")
    d["hrs"] = [(pd.Timestamp(k) - now).total_seconds() / 3600 for k in d["kickoff_utc"]]
    d = d.sort_values(["kickoff_utc", "ev"], ascending=[True, False])
    rows = ["| 比赛 | 距开球（小时） | 盘口 | 模型概率 | Pinnacle 参考 | 卖一 | 含费成本 | EV |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in d.itertuples():
        ref = _ref_cell(r.q_ref, r.gap_big, getattr(r, "ref_book", None))
        rows.append(f"| {r.home_label} vs {r.away_label} | {r.hrs:.0f} | {r.market} | {r.q_model:.1%} | {ref} | {r.best_ask:.2f} | "
                    f"{r.cost:.3f} | {r.ev:+.1%} |")
    return head + rows + _ref_note(d["ref_book"] if "ref_book" in d else [])


TOTALS_TYPES = ("totals",)


def totals_table(cands: pd.DataFrame, min_ev: float = 0.08, q_band: tuple[float, float] = (0.0, 1.0)) -> list[str]:
    """试验性（只展示）：单场总进球里模型 EV ≥ 8% 的结果。用户 12-18 要求列出来。

    选法和上面的试验性清单一样（含费 EV ≥ 8%、卖一 0.05–0.95、模型概率在区间内），但不进纸面记录、不进模拟账户，
    所以不影响转正检验（那两道关只看双进 / 单队进球）。回测（开球前 24 小时、EV ≥ 8%）里总进球 +7%，弱于另外两类。
    """
    if cands.empty or "pm_type" not in cands:
        return []
    d = cands[cands["pm_type"].isin(TOTALS_TYPES) & (cands["ev"] >= min_ev) & cands["best_ask"].between(0.05, 0.95)
              & cands["q_model"].between(*q_band)].copy()
    band = "" if q_band == (0.0, 1.0) else f"，模型概率 {q_band[0]:.0%}–{q_band[1]:.0%}"
    head = ["", f"## 试验性：单场总进球（模型 EV ≥ {min_ev:.0%}{band}，只展示）", "",
            "用户 12-18 要求加上。选法和上面的清单相同，但只列出来，不进纸面记录、不进模拟账户。"
            "回测（开球前 24 小时、EV ≥ 8%）里总进球的收益是 +7%，弱于双进和单队进球；不受「优势 ≥ 2 倍标准误」那道门槛限制，所以不算正式建议。", ""]
    if d.empty:
        return head + ["本次没有符合条件的盘口。"]
    now = pd.Timestamp.now(tz="UTC")
    d["hrs"] = [(pd.Timestamp(k) - now).total_seconds() / 3600 for k in d["kickoff_utc"]]
    d = d.sort_values(["kickoff_utc", "ev"], ascending=[True, False])
    rows = ["| 比赛 | 联赛 | 距开球（小时） | 盘口 | 模型概率 | Pinnacle 参考 | 卖一 | 含费成本 | EV |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in d.itertuples():
        ref = _ref_cell(r.q_ref, r.gap_big, getattr(r, "ref_book", None))
        rows.append(f"| {r.home_label} vs {r.away_label} | {'德甲' if r.league == 'BL1' else '德乙'} | {r.hrs:.0f} | {r.market} | "
                    f"{r.q_model:.1%} | {ref} | {r.best_ask:.2f} | {r.cost:.3f} | {r.ev:+.1%} |")
    return head + rows + _ref_note(d["ref_book"] if "ref_book" in d else [])


CATEGORY_OF = {  # 用户 12-19：每场每类只给一个推荐
    "both_teams_to_score": "进球类", "soccer_team_totals": "进球类", "totals": "进球类",
    "spreads": "让球", "moneyline": "胜平负",
}
CATEGORY_ORDER = {"胜平负": 0, "让球": 1, "进球类": 2}


def best_per_category(cands: pd.DataFrame, min_ev: float = 0.08,
                      q_band: tuple[float, float] = (0.0, 1.0)) -> pd.DataFrame:
    """每场比赛、每一类（胜平负 / 让球 / 进球类）只留含费 EV 最高的一个结果。

    门槛同试验性清单：含费 EV ≥ min_ev、卖一 0.05–0.95、模型概率在区间内、还没开球。
    """
    if cands.empty or "pm_type" not in cands:
        return cands.iloc[0:0]
    d = cands[cands["pm_type"].isin(CATEGORY_OF) & (cands["ev"] >= min_ev) & cands["best_ask"].between(0.05, 0.95)
              & cands["q_model"].between(*q_band)].copy()
    if d.empty:
        return d
    now = pd.Timestamp.now(tz="UTC")
    d = d[pd.to_datetime(d["kickoff_utc"], utc=True, format="ISO8601") > now]
    d["category"] = d["pm_type"].map(CATEGORY_OF)
    d = d.sort_values("ev", ascending=False).drop_duplicates(["league", "home", "away", "kickoff_utc", "category"])
    d["_c"] = d["category"].map(CATEGORY_ORDER)
    return d.sort_values(["kickoff_utc", "home", "_c"]).drop(columns="_c")


def best_per_category_table(cands: pd.DataFrame, min_ev: float = 0.08,
                            q_band: tuple[float, float] = (0.0, 1.0)) -> list[str]:
    d = best_per_category(cands, min_ev=min_ev, q_band=q_band)
    band = "" if q_band == (0.0, 1.0) else f"、模型概率 {q_band[0]:.0%}–{q_band[1]:.0%}"
    head = ["", f"## 推荐：每场每类只取一个（含费 EV ≥ {min_ev:.0%}{band}）", "",
            "用户 12-19 要求：每场比赛分三类——胜平负、让球、进球类（全场总进球、单队进球数、双方是否都进球），"
            "每类只列含费 EV 最高的一个。都是试验性的，不受「优势 ≥ 2 倍标准误」那道门槛限制，不算正式建议。"
            "回测（开球前 24 小时、EV ≥ 8%）：胜平负 −21%、让球 −10%，进球类里双进 +27%、单队进球 +28%、总进球 +7%。"
            "纸面记录和模拟账户仍按下面的「试验性：双方都进球、单队进球数」清单记账。", ""]
    if d.empty:
        return head + ["本次没有符合条件的盘口。"]
    rows = ["| 开球（北京） | 比赛 | 联赛 | 类别 | 盘口 | 模型概率 | Pinnacle 参考 | 卖一 | 含费成本 | EV |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in d.itertuples():
        ko = pd.Timestamp(r.kickoff_utc).tz_convert("Asia/Shanghai").strftime("%m-%d %H:%M")
        ref = _ref_cell(r.q_ref, r.gap_big, getattr(r, "ref_book", None))
        cat = r.category + ("（回测亏）" if r.category in ("胜平负", "让球") else "")
        rows.append(f"| {ko} | {r.home_label} vs {r.away_label} | {'德甲' if r.league == 'BL1' else '德乙'} | {cat} | "
                    f"{r.market} | {r.q_model:.1%} | {ref} | {r.best_ask:.2f} | {r.cost:.3f} | {r.ev:+.1%} |")
    return head + rows + _ref_note(d["ref_book"] if "ref_book" in d else [])


def maker_table(cands: pd.DataFrame, min_ev: float, w_model: float = 0.5, q_band: tuple[float, float] = (0.0, 1.0)) -> list[str]:
    """挂单参考：主要盘口的公允概率、当前买一/卖一，以及挂买单（免手续费）时 EV≥min_ev 的最高限价。

    与吃单一样先把概率向 Polymarket 中间价收缩（模型占 w_model）；德乙「双方都进球」回测里被高估约 2 个百分点，不列。
    """
    if cands.empty:
        return []

    def main(spec) -> bool:
        k, line = spec.kind, spec.line
        if k in ("home_win", "draw", "away_win"):
            return not spec.negate
        return (k == "btts_yes" or (k in ("total_over", "total_under") and line == 2.5)
                or (k == "spread" and line is not None and abs(line) == 1.5) or k in ("team_over", "team_under"))

    df = cands[cands["spec"].map(main) & cands["q_model"].between(*q_band)].copy()
    if df.empty:
        return []
    fmt = lambda x: "—" if x is None or x != x else f"{x:.2f}"  # noqa: E731
    rows = []
    for r in df.itertuples():
        if r.league == "BL2" and r.spec.kind == "btts_yes" and not r.spec.negate:
            continue
        tick = float(r.tick) if r.tick and r.tick == r.tick else 0.01
        bid = r.best_bid if r.best_bid is not None and r.best_bid == r.best_bid else 0.0
        ask = r.best_ask if r.best_ask is not None and r.best_ask == r.best_ask else 1.0
        q = w_model * r.q_model + (1 - w_model) * 0.5 * (bid + ask) if bid > 0 and ask < 1 else r.q_model
        q = min(q, r.q_model)  # 中间价高于公允价时不跟着往上调：挂单价不能高过模型自己认可的价格
        lim = math.floor(q / (1 + min_ev) / tick + 1e-9) * tick
        # 只列挂上去会成为最高买价、又不会立刻和卖单成交（那就成了吃单，要付手续费）的
        if 0.05 <= lim <= 0.95 and bid + 1e-9 < lim < ask - 1e-9 and ask - bid <= 0.12:  # 只看双边都有报价的盘口
            ref = _ref_cell(getattr(r, "q_ref", float("nan")), getattr(r, "gap_big", False), getattr(r, "ref_book", None))
            rows.append((getattr(r, "ref_book", None), r.away_label, f"| {r.home_label} vs {r.away_label} | {r.market} | {r.q_model:.1%} | {ref} | "
                                                                     f"{fmt(r.best_bid)} | {fmt(r.best_ask)} | **{lim:.2f}** |"))
    if not rows:
        return []
    return ["", "## 挂单参考（Polymarket 挂单不收手续费）", "",
            f"吃单没有达到门槛时，可以挂限价买单等别人来卖：成交价不高于「挂单上限」时，按公允概率（先向中间价收缩一半）算 EV ≥ {min_ev:.0%}。"
            "下表只列买卖双边都有报价（价差 ≤ 0.12）、挂上去会成为当前最高买价、又不会立刻成交的盘口（胜平负、大小 2.5、双进、让 1.5 球、单队进球大小）。挂单可能在出伤停或首发消息后被抢先成交，"
            "出消息时要及时撤单。", "",
            "| 比赛 | 盘口 | 模型概率 | Pinnacle 参考 | 买一 | 卖一 | 挂单上限 |", "| --- | --- | --- | --- | --- | --- | --- |"] + [x[2] for x in rows] \
        + _ref_note([x[0] for x in rows])


def pricing_summary(p: MatchPricing) -> str:
    i = p.inp
    lines = [f"### {i.label(i.home)} vs {i.label(i.away)}（{i.league}，北京时间 {_bj(i.kickoff)}）", ""]
    mk = f"{p.lam_market[0]:.2f} / {p.lam_market[1]:.2f}" if p.lam_market else "无"
    if p.lam_market is None or tuple(p.lam_base) == tuple(p.lam_model):  # 赔率只作参考（或没有赔率）
        dc = f"（DC {i.lam_dc[0]:.2f} / {i.lam_dc[1]:.2f}）" if i.lam_dc and i.lam_override else ""
        lines.append(f"- 预期进球（主 / 客）：模型 {p.lam_model[0]:.2f} / {p.lam_model[1]:.2f}{dc}；{ref_title(p.ref_book)} {mk}（不参与计算）；"
                     f"修正后 **{p.lam_final[0]:.2f} / {p.lam_final[1]:.2f}**（ρ={p.rho:.3f}）")
    else:
        lines.append(f"- λ 模型 {p.lam_model[0]:.2f} / {p.lam_model[1]:.2f}；λ 市场 {mk}；融合 {p.lam_base[0]:.2f} / {p.lam_base[1]:.2f}；"
                     f"最终 **{p.lam_final[0]:.2f} / {p.lam_final[1]:.2f}**（ρ={p.rho:.3f}）")
    if not p.adjustments.empty:
        for r in p.adjustments.itertuples():
            if abs(r.pct) < 0.001:  # 小于 0.1% 的修正不列出
                continue
            lines.append(f"  - 修正[{r.source}] {'主' if r.side == 'home' else '客'}队 λ {r.pct:+.1%}（作用于{r.target}，"
                         f"对最终 λ 约 {r.eff_pct:+.1%}）：{r.reason}")
    for team, det in p.availability.items():
        if not det.empty:
            who = "，".join(f"{x.player}({x.pos}, 缺阵{x.prob_out:.0%})" for x in det.itertuples())
            lines.append(f"  - {i.label(team)} 缺阵：{who}")
    for f in p.flags:
        lines.append(f"  - ⚠ {f}")
    for team in (i.home, i.away):  # 新闻没读成的只在这里提示，不进 flags（flags 会拦正式建议）
        unread = int((i.news.get(team) or {}).get("unread", 0) or 0)
        if unread:
            lines.append(f"  - ⚠ {i.label(team)} 的新闻有 {unread} 篇没读成（超时 / 失败 / 时间用完），这一队的新闻修正可能不完整")
    counts = [(team, i.news[team]) for team in (i.home, i.away) if isinstance(i.news.get(team), dict) and "cached" in i.news[team]]
    if counts:  # F6：每队相关几篇、几篇用缓存、几篇新读、几篇没读成（按文章缓存之后是真实计数）
        lines.append("  - 新闻读取：" + "；".join(
            f"{i.label(t)} 相关 {int(n.get('cached', 0)) + int(n.get('read', 0)) + int(n.get('unread', 0))} 篇"
            f"（缓存 {int(n.get('cached', 0))}、新读 {int(n.get('read', 0))}、没读成 {int(n.get('unread', 0))}）" for t, n in counts))
    for team in (i.home, i.away):
        evs = (i.news.get(team) or {}).get("events") or []
        for e in evs[:6]:
            who = e.player or "球队"
            what = e.notes or e.evidence
            lines.append(f"  - 新闻（AI）{i.label(team)}：{who} · {_EVENT_ZH.get(e.event_type, e.event_type)}"
                         f"{'/' + _STATUS_ZH.get(e.status, e.status) if e.status and e.status != 'unknown' else ''}"
                         f"（把握 {e.certainty:.0%}）：{what[:90]}")
    t = market_table(p.matrix, i.label(i.home), i.label(i.away))
    keep = t[t["kind"].isin(["home_win", "draw", "away_win", "btts_yes"]) | ((t["kind"] == "total_over") & (t["line"] == 2.5))]
    lines.append("- 关键概率：" + "；".join(f"{r.market} {r.p_win:.1%}" for r in keep.itertuples()))
    if p.ref_matrix is not None:
        refs, big = [], []
        for r in keep.itertuples():
            spec = MarketSpec(r.kind, r.line if r.line == r.line else None, r.team if isinstance(r.team, str) else None)
            q_ref = p.ref_prob(spec)
            refs.append(f"{r.market} {q_ref:.1%}")
            if abs(r.p_win - q_ref) >= p.gap_flag:
                big.append(f"{r.market}（模型 {r.p_win:.1%}，{ref_name(p.ref_book) or 'Pinnacle'} {q_ref:.1%}）")
        lines.append(f"- {ref_title(p.ref_book)}（不参与计算）：" + "；".join(refs))
        if big:
            who = ref_name(p.ref_book) or "Pinnacle"
            against = " Pinnacle " if who == "Pinnacle" else f"参考（{who}）"
            lines.append(f"- ⚠ 与{against}差距 ≥ {p.gap_flag:.0%}：" + "；".join(big))
    return "\n".join(lines)


# 报价表（*_all_quotes.csv）在原有 22 列之后追加的列
QUOTE_EXTRA_COLS = ["kind", "line", "team", "negate", "model_kind", "ref_book",
                    "quote_src", "ask_size", "depth_usd",          # F14（第二批）：报价来源、卖一档份数、可成交金额
                    "q_base"]                                       # O1：不带调整层的特征模型概率


def _part(fn, *a, **k) -> list[str]:
    """报告里的一段：出错时写一行说明，不连累整份报告（F18）。"""
    try:
        return list(fn(*a, **k) or [])
    except Exception as e:  # noqa: BLE001
        import logging

        logging.getLogger("matchday").warning("报告的一段（%s）生成失败：%s", getattr(fn, "__name__", "?"), e)
        return ["", "（这一段生成失败，见日志）"]


def write_minimal_report(out_dir: str | Path, tag: str, status_lines: list[str], exc_name: str) -> Path:
    """整次运行在写出完整报告之前出错时的最小报告：只有运行状态和异常类型（F18）。文件名和完整报告相同。"""
    path = Path(out_dir) / f"{tag}_report.md"
    md = [f"# 比赛日报告 {tag}", ""] + list(status_lines) + [
        "", f"本次运行在生成完整报告之前出错（{exc_name}），只留下这份最小报告：没有建议、没有报价表、"
        "纸面记录和模拟账户可能没有更新。详情见日志。"]
    atomic_write_text(path, redact("\n".join(md)))
    return path


Z_NOTE = ("（门槛里「优势 ≥ 2 倍标准误」的标准误来自 DC 模型的参数协方差，套在特征模型的 λ 上，只是近似；"
          "改这个口径涉及正式建议的门槛，属于用户规则，没有改。）")


def write_report(pricings: list[MatchPricing], cands: pd.DataFrame, recs: pd.DataFrame, out_dir: str | Path, tag: str,
                 min_ev: float = 0.04, w_model: float = 0.5, extra: list[str] | None = None,
                 q_band: tuple[float, float] = (0.0, 1.0), status_lines: list[str] | None = None,
                 show_totals: bool = False, show_best: bool = False, z_note: bool = False) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["league", "home_label", "away_label", "home", "away", "kickoff_utc", "market", "pm_type", "outcome", "token_id", "q_model", "q_used",
            "best_bid", "best_ask", "cost", "ev", "z", "q_ref", "gap", "gap_big", "passed", "why_not"]
    if not cands.empty:
        qcols = cols + [c for c in QUOTE_EXTRA_COLS if c in cands.columns]   # 新列只加在末尾，已有列的名字和顺序不动
        atomic_to_csv(cands[qcols], out / f"{tag}_all_quotes.csv", index=False, float_format="%.4f")
    rcols = cols[:-2] + ["stake_frac", "stake_usd", "limit_price", "shares"]
    if not recs.empty:
        # F19：下单要用的 tick / min_size / neg_risk 追加在末尾（scripts/place_orders.py 传给下单请求）
        rcols += [c for c in ("tick", "min_size", "neg_risk") if c in recs.columns]
        atomic_to_csv(recs[rcols], out / f"{tag}_recommendations.csv", index=False, float_format="%.4f")
    md = [f"# 比赛日报告 {tag}"] + (list(status_lines) if status_lines else []) + ["", "## 下注建议", ""]
    if recs.empty:
        md.append("本轮没有同时满足全部门槛的注。")
    else:
        md += ["| 比赛 | 盘口 | 模型概率 | Pinnacle 参考 | 卖一 | 含费成本 | EV | 金额(USD) | 限价 |",
               "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in recs.itertuples():
            ref = _ref_cell(r.q_ref, r.gap_big, getattr(r, "ref_book", None), mark=" ⚠差距大")
            md.append(f"| {r.home_label} vs {r.away_label} | {r.market} | {r.q_model:.1%} | {ref} | {r.best_ask:.3f} | "
                      f"{r.cost:.3f} | {r.ev:+.1%} | {r.stake_usd:.2f} | {r.limit_price:.3f} |")
        if (recs["gap_big"] == True).any():  # noqa: E712 — 列里可能有空值
            md += ["", "标「⚠差距大」的注，模型概率和 Pinnacle 赔率推出的概率相差 8 个百分点以上：可能是模型发现了市场没注意到的东西，"
                   "也可能是模型漏掉了信息（比如没读到的伤停）。下注前建议人工看一眼。"]
        md += _ref_note(recs["ref_book"] if "ref_book" in recs else [])
    if z_note:                                       # F23 第 4 行：只在报告里注明
        md += ["", Z_NOTE]
    if show_best:  # 用户 12-19：每场每类只取一个，放在试验性清单前面
        md += _part(best_per_category_table, cands, q_band=q_band)
    md += _part(focus_table, cands, q_band=q_band)
    if show_totals:  # 用户 12-18：总进球也列出来（只展示）
        md += _part(totals_table, cands, q_band=q_band)
    md += list(extra or [])
    md += ["", "## 每场定价明细", ""]
    for p in pricings:
        try:
            md.append(pricing_summary(p) + "\n")
        except Exception as e:  # noqa: BLE001
            md.append(f"### {p.inp.label(p.inp.home)} vs {p.inp.label(p.inp.away)}\n\n（这一场的明细生成失败：{type(e).__name__}，见日志）\n")
    md += _part(maker_table, cands, min_ev, w_model, q_band)
    path = out / f"{tag}_report.md"
    atomic_write_text(path, redact("\n".join(md)))  # flags、原因里可能带异常文本：整份过一遍脱敏
    return path
