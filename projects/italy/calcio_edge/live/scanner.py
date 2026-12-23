"""Polymarket 纸面扫描器：拟合模型（+ 新闻调整）→ 给 Polymarket 每个盘口两边定价 → 读订单簿
→ 吃单信号（组合 Kelly）与挂单建议 → 写信号日志。默认只记录、不下单（纸面交易）。

命令行默认只用自己的模型和 Polymarket 比较（不传博彩赔率）；传了博彩赔率时，可以只用市场价（w_model=0）
或和模型融合。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from ..backtest.combo import KIND as MARKET_GROUP
from ..backtest.combo import combo_prob, pick as pick_combo
from ..backtest.real import FitParams, stretch_rates
from ..data.odds_api import parse_event as parse_odds_event
from ..data.polymarket import book_from_gamma, event_kickoff, parse_event as parse_pm_event
from ..data.teams import TeamMapper
from ..model.blend import blend_rates, shrink_totals
from ..model.dixon_coles import fit_dixon_coles
from ..model.market_implied import implied_rates_from_odds
from ..model.markets import fair_value, yes_payoff
from ..model.scoreline import apply_tilt, score_matrix
from ..strategy.edge import evaluate_buy
from ..strategy.fees import DEFAULT_SPORTS_FEE_RATE, all_in_cost
from ..strategy.kelly import BetCandidate, portfolio_kelly, single_kelly


@dataclass
class LeagueRules:
    edge_min: float
    max_per_market: float
    max_per_match: float
    allow_taker: bool


DEFAULT_RULES = {
    "serie_a": LeagueRules(edge_min=0.03, max_per_market=0.03, max_per_match=0.06, allow_taker=True),
    "serie_b": LeagueRules(edge_min=0.05, max_per_market=0.015, max_per_match=0.03, allow_taker=False),  # 意乙只挂限价单
}


@dataclass
class ScanConfig:
    bankroll: float = 1000.0
    kelly_fraction: float = 0.25
    w_model: float = 0.0           # 传了博彩赔率时模型在 log 进球率上的权重（0 = 只用市场价）
    model_only_extra_edge: float = 0.02  # 传了博彩赔率、但这场没有时，用模型定价额外提高的门槛；只用模型时命令行设为 0
    fee_rate: float = DEFAULT_SPORTS_FEE_RATE
    days_ahead: int = 7
    max_goals: int = 12
    tick: float = 0.01
    draw_theta: dict = field(default_factory=dict)
    total_shrink: dict = field(default_factory=dict)  # 回测报告里的总进球收缩 k（按联赛）
    rules: dict = field(default_factory=lambda: dict(DEFAULT_RULES))
    default_rho: dict = field(default_factory=lambda: {"serie_a": -0.05, "serie_b": -0.06})
    fair_band: tuple = (0.08, 0.92)    # 任一边概率低于 8% 的尾部盘口不做：模型尾部误差大、占资金、回报小
    price_band: tuple = (0.05, 0.95)   # 买入价也限制在这个区间
    # 优势上限：模型和 Polymarket 差得太多（> 12 个点），多半是模型漏了信息（伤停、轮换……）而不是市场错了。
    # 2025-08 至 2026-12 回测里优势 > 12% 的注，新旧模型、两个赛季、两个决策时点全部亏（平注 −23% 到 −43%）
    edge_max: float = 0.12
    max_makers_per_match: int = 3      # 每场最多挂几张单：优先价格接近 0.5 的（尾部模型误差大），再看优势
    max_total_frac: float = 0.15       # 一次扫描（≈ 一天）全部建议金额合计不超过本金的 15%，超出按比例缩小
    news_on_market: str = "fresh"      # 新闻调整是否加到市场价上：fresh = 只有新闻比赔率更新时才加；always；never
    market_free_param: str | None = "rho"  # 纯市场模式下让 ρ 也由博彩价格决定（1X2 + 大小共 3 个约束）
    # 融合定价（pm-backtest 拟合的系数）：{开赛前小时数: {联赛: {类型: {c, a, b}}}}。
    # 设了就用 σ(c + a·logit(PM 中间价) + b·[logit(模型) − logit(PM)]) 当公允价；没有系数或没有中间价的盘口不下
    combo: dict | None = None
    # 意大利联赛的比分形状修正：{联赛: {c00, cd, cdc, c1}}（calibrate 估计，见 scoreline.apply_tilt）
    tilt: dict = field(default_factory=dict)
    # 只做这些盘口类型（1x2、total、btts、spread、team_total）；None = 全部。其余盘口照样定价、记录，但不下单
    kinds: tuple | None = None
    # 只对离开球还有这么多小时的比赛下单（下限, 上限）；None = 不限。挑剔规则是开赛前 2 小时左右（回测里 24 小时前下单两季都亏）
    act_hours: tuple | None = None
    # ---- 以下是第二代规则（v2）用的参数；默认值 = 和以前完全一样（回测、v1 规则都不受影响） ----
    # 跨轮次的仓位：同一规则族在这场比赛已经占用的金额 {(主队, 客队): 金额}、已持有的盘口（condition_id 或 token，
    # 任一方向都算）、全部未结算合计。单场预算、合计上限都要先扣掉这些
    committed: dict = field(default_factory=dict)
    held: set = field(default_factory=set)
    open_total: float = 0.0
    maker_edge_cap: bool = False       # 优势上限也管挂单：有双边报价看 |公允价 − 中间价|，没有买一看 公允价 − 挂单价
    min_shares: bool = False           # 份数不到盘口的最小下单量（orderMinSize，没有就按 5）改成观望
    makers: bool = True                # False：不挂单（吃单对照那一份只吃单）
    taker_fixed_stake: float | None = None  # 吃单每注固定金额（吃单对照）；None = 组合 Kelly
    require_official: bool = False     # 阵容调整表里没确认官方首发（official_home / official_away）的比赛不下单


def _best(levels: list) -> tuple[float | None, float]:
    return (float(levels[0][0]), float(levels[0][1])) if levels else (None, 0.0)


MIN_SHARES_DEFAULT = 5.0  # Polymarket 体育盘的 orderMinSize（2026-12 实测都是 5 份）


def _finite(x) -> float | None:
    return float(x) if x is not None and math.isfinite(float(x)) else None


def _mid_yes(books: dict) -> float | None:
    """YES 的中间价：YES 订单簿两边都有报价就用它，否则用 NO 订单簿换算；只有一边报价的不算（旧价 / 空盘）。"""
    for side in ("YES", "NO"):
        b = books.get(side)
        if not b:
            continue
        ask, _ = _best(b.get("asks", []))
        bid, _ = _best(b.get("bids", []))
        if ask is not None and bid is not None and 0 < bid <= ask < 1:
            m = (ask + bid) / 2
            return m if side == "YES" else 1.0 - m
    return None


def group_pm_events(pm_events: list[dict], mapper: TeamMapper) -> dict[tuple[str, str], dict]:
    """把同一场比赛的主赛事和 'More Markets' 赛事合并。"""
    groups: dict[tuple[str, str], dict] = {}
    for ev in pm_events:
        h_raw, a_raw, parsed = parse_pm_event(ev)
        h, a = mapper.map(h_raw), mapper.map(a_raw)
        if not h or not a or not parsed:
            continue
        g = groups.setdefault((h, a), {"kickoff": None, "markets": [], "titles": []})
        g["markets"].extend(parsed)
        g["titles"].append(ev.get("title", ""))
        k = event_kickoff(ev)
        if k is not None and (g["kickoff"] is None or k < g["kickoff"]):
            g["kickoff"] = k
    return groups


def scan(
    history: pd.DataFrame | None,
    pm_events: dict[str, list[dict]],
    book_fn=None,
    odds_events: dict[str, list[dict]] | None = None,
    cfg: ScanConfig | None = None,
    fit: FitParams | None = None,
    now: pd.Timestamp | None = None,
    adjust: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """扫描 Polymarket 盘口。

    history=None 为“纯市场模式”：不用自己的模型，只用 Pinnacle 等博彩价格反推比分矩阵，
    给 Polymarket 的衍生盘（让球、大小、单队、双进）定价，找它和锐利盘口不一致的地方。
    book_fn=None 时直接用 Gamma 返回的最优买卖价（不知道挂单数量）；传 polymarket.get_book 则读 CLOB 订单簿。
    adjust：cli news 产出的阵容调整表（home, away, dlog_home, dlog_away），只作用在模型那部分的进球率上。
    """
    cfg, fit = cfg or ScanConfig(), fit or FitParams()
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC").tz_convert(None)
    if history is not None:
        model = fit_dixon_coles(history, ref_date=now, half_life_days=fit.half_life_days, xg_weight=fit.xg_weight,
                                prior_sd=fit.prior_sd, level_half_life_days=fit.level_half_life_days, mkt_weight=fit.mkt_weight,
                                level_from_goals=fit.level_from_goals)
        canonical = set(history["home"]) | set(history["away"])
    else:
        model = None
        canonical = {ev.get(k, "") for evs in (odds_events or {}).values() for ev in evs for k in ("home_team", "away_team")}
    mapper = TeamMapper(canonical)
    n = cfg.max_goals
    adj, news_time, official = {}, {}, {}
    if adjust is not None and not adjust.empty:
        for r in adjust.itertuples():
            if str(getattr(r, "news_ok", True)).strip().lower() in ("false", "0"):
                continue  # 有一队 AI 量化失败：这场按没有新闻处理（不加调整、不算“+新闻”）
            h, a = mapper.map(str(r.home)), mapper.map(str(r.away))
            if h and a:
                adj[(h, a)] = (float(r.dlog_home), float(r.dlog_away))
                t = getattr(r, "newest_news_utc", None)
                news_time[(h, a)] = pd.Timestamp(t).tz_localize(None) if isinstance(t, str) and t else None
                official[(h, a)] = all(str(getattr(r, c, "")).strip().lower() in ("true", "1")
                                       for c in ("official_home", "official_away"))
    rows = []
    for league, events in pm_events.items():
        rules = cfg.rules.get(league, DEFAULT_RULES["serie_a"])
        odds_map = {}
        for ev in (odds_events or {}).get(league, []):
            o = parse_odds_event(ev)
            h, a = mapper.map(o["home"]), mapper.map(o["away"])
            if h and a and o["h2h"]:
                odds_map[(h, a)] = o
        for (home, away), grp in group_pm_events(events, mapper).items():
            ko = grp["kickoff"]
            if ko is not None and not (now <= ko <= now + pd.Timedelta(days=cfg.days_ahead)):
                continue
            rho = model.league_rho(league) if model is not None else cfg.default_rho.get(league, -0.05)
            src, edge_min, mkt = "模型", rules.edge_min + cfg.model_only_extra_edge, None
            if (home, away) in odds_map:
                o = odds_map[(home, away)]
                market_only = model is None or cfg.w_model <= 0
                imp = implied_rates_from_odds(o["h2h"], o["over_under"], o.get("total_line") or 2.5, rho=rho,
                                              free=cfg.market_free_param if market_only else None)
                mkt, edge_min = (imp["lam"], imp["mu"]), rules.edge_min
                if market_only:
                    rho, src = imp["rho"], f"市场({o['source']})"
                else:
                    src = f"融合({o['source']})"
            elif model is None:
                continue  # 纯市场模式下没有博彩赔率的比赛无法定价
            else:
                market_only = False
            dh, da = adj.get((home, away), (0.0, 0.0))
            news_used = model is not None and not (mkt is not None and market_only)
            if mkt is not None and market_only:
                (lam, mu), theta = mkt, 0.0
                # 新闻调整加到市场价上：只有新闻比这份赔率更新（市场可能还没消化）才加，避免重复计算
                lu = pd.Timestamp(o["last_update"]).tz_convert(None) if o.get("last_update") else None
                nt = news_time.get((home, away))
                fresh = nt is not None and (lu is None or nt > lu)
                news_used = (home, away) in adj and (cfg.news_on_market == "always" or (cfg.news_on_market == "fresh" and fresh))
                if news_used:
                    lam, mu = lam * math.exp(dh), mu * math.exp(da)
                    src += "+新闻"
            else:
                lm, mm = stretch_rates(*model.rates(home, away, league), (fit.stretch or {}).get(league, 0.0))
                lm, mm = shrink_totals(lm, mm, model.info.get("mean_total", {}).get(league), cfg.total_shrink.get(league))
                lam, mu = blend_rates((lm * math.exp(dh), mm * math.exp(da)), mkt, cfg.w_model)
                theta = cfg.draw_theta.get(league, 0.0)
            P = apply_tilt(score_matrix(lam, mu, rho, theta, n), cfg.tilt.get(league))
            cands, cand_rows, makers, first = [], [], [], len(rows)
            hours_to_ko = None if ko is None else (ko - now).total_seconds() / 3600.0
            committed = float(cfg.committed.get((home, away), 0.0) or 0.0)
            match_note = ""
            if cfg.require_official and not official.get((home, away), False):
                match_note = "没有确认官方首发，这一轮不下单"
            for pm in grp["markets"]:
                fy = fair_value(P, pm["market"])
                tick = pm.get("tick", cfg.tick)
                fee_rate = cfg.fee_rate if pm.get("fee_rate") is None else pm["fee_rate"]
                fee_exp = pm.get("fee_exponent")
                books, srcs = {}, {}
                for side, token in (("YES", pm["yes_token"]), ("NO", pm["no_token"])):
                    try:
                        b = None if book_fn is None else book_fn(token)
                        # book_fn 返回 None（scan --books window 时段外的比赛）：用 Gamma 自带的最优买卖价
                        books[side], srcs[side] = (book_from_gamma(pm, side), "gamma") if b is None else (b, b.get("src", "clob"))
                    except Exception:  # noqa: BLE001 —— 单个盘口读不到就跳过
                        books[side] = None
                mid = _mid_yes(books)
                held = bool(cfg.held) and bool({str(pm.get("condition_id")), str(pm["yes_token"]), str(pm["no_token"])} & cfg.held)
                fy_used, combo_note = fy, ""
                if cfg.combo is not None:
                    coef = pick_combo(cfg.combo, league, MARKET_GROUP.get(pm["market"].kind, ""), hours_to_ko)
                    if coef is None or mid is None:
                        fy_used, combo_note = None, "（没有融合系数）" if coef is None else "（没有双边报价，不定价）"
                    else:
                        fy_used = float(combo_prob(coef, mid, fy))
                for side, token in (("YES", pm["yes_token"]), ("NO", pm["no_token"])):
                    book = books[side]
                    if book is None:
                        continue
                    model_fair = fy if side == "YES" else 1.0 - fy
                    fair = None if fy_used is None else (fy_used if side == "YES" else 1.0 - fy_used)
                    ask, ask_size = _best(book.get("asks", []))
                    bid, bid_size = _best(book.get("bids", []))
                    row = {
                        "扫描时间": now, "联赛": league, "主队": home, "客队": away, "开球": ko,
                        "盘口": pm["market"].label(home, away), "方向": side, "token": token,
                        "condition_id": pm.get("condition_id"), "盘口类型": pm["market"].kind, "盘线": pm["market"].line,
                        "球队": pm["market"].team,
                        "公允价": fair if fair is not None else model_fair, "模型价": model_fair,
                        "PM中间价": None if mid is None else (mid if side == "YES" else 1.0 - mid),
                        "买一": bid, "卖一": ask, "卖一数量": ask_size,
                        "λ": lam, "μ": mu, "定价来源": src + ("+融合" if cfg.combo is not None else "") + combo_note,
                        "阵容调整": (f"{dh:+.3f}/{da:+.3f}" + ("" if news_used else "（市场已消化，未加）")) if (home, away) in adj else "", "动作": "观望", "挂单价": None,
                        "含费成本": None, "优势": None, "建议金额": 0.0, "份数": 0.0,
                        # 2026-12-14 起新加的列（放在最后，旧日志的列不变）
                        "买一数量": _finite(bid_size) if bid is not None else None, "报价来源": srcs.get(side, ""),
                        "备注": "",
                    }
                    if fair is None:  # 融合模式下没有系数 / 没有中间价：只记录模型价，不下单
                        rows.append(row)
                        continue
                    in_band = cfg.fair_band[0] <= fair <= cfg.fair_band[1] and (
                        cfg.kinds is None or MARKET_GROUP.get(pm["market"].kind) in cfg.kinds) and (
                        cfg.act_hours is None or (hours_to_ko is not None and cfg.act_hours[0] <= hours_to_ko <= cfg.act_hours[1]))
                    if in_band and (held or match_note):
                        row["备注"] = "已有仓位" if held else match_note
                        in_band = False  # v2：已持有这个盘口（任一方向）/ 没有官方首发：照样定价记录，不下单
                    min_sz = (pm.get("min_size") or MIN_SHARES_DEFAULT) if cfg.min_shares else 0.0
                    if ask is not None:
                        ev_ = evaluate_buy(fair, ask, taker=True, fee_rate=fee_rate, min_edge=edge_min, fee_exponent=fee_exp)
                        row.update({"含费成本": ev_["cost"], "优势": ev_["edge_prob"]})
                        if (ev_["ok"] and ev_["edge_prob"] <= cfg.edge_max and rules.allow_taker and in_band
                                and cfg.price_band[0] <= ask <= cfg.price_band[1]):
                            row["动作"] = "吃单"
                            Y = yes_payoff(pm["market"], n)
                            cands.append(BetCandidate(row["盘口"] + side, Y if side == "YES" else 1.0 - Y,
                                                      all_in_cost(ask, True, fee_rate, fee_exp), rules.max_per_market))
                            cand_rows.append(len(rows))
                        elif cfg.maker_edge_cap and ev_["ok"] and ev_["edge_prob"] > cfg.edge_max:
                            in_band = False  # v2：吃单因优势太大被拒的，也不改成挂单（多半是模型漏了信息）
                            row["备注"] = row["备注"] or "优势超过上限"
                    if row["动作"] == "观望" and in_band and cfg.makers:
                        # 挂单（免手续费）：限价 = 公允价 − 门槛，向下取到最小价位；不越过卖一，不低于买一
                        limit = math.floor((fair - edge_min) / tick + 1e-9) * tick
                        if ask is not None and limit >= ask:
                            limit = ask - tick
                        far = bid is not None and fair - bid > cfg.edge_max  # 买一都比公允价低 12 个点以上：模型多半错了
                        if cfg.maker_edge_cap:
                            # v2：有双边报价时看公允价离中间价多远；没有买一时看公允价比挂单价高多少
                            pm_mid = row["PM中间价"]
                            far = (abs(fair - pm_mid) > cfg.edge_max) if (pm_mid is not None and bid is not None and ask is not None) \
                                else (fair - limit > cfg.edge_max)
                            if far:
                                row["备注"] = row["备注"] or "优势超过上限"
                        if not far and cfg.price_band[0] <= limit <= cfg.price_band[1] and (bid is None or limit > bid - 1e-12):
                            f = min(single_kelly(fair, limit) * cfg.kelly_fraction, rules.max_per_market)
                            if f > 0:
                                makers.append(((-abs(fair - 0.5), fair - limit), f, len(rows), round(limit, 4)))
                    row["_min"] = min_sz
                    rows.append(row)
            for _, f, i, limit in sorted(makers, reverse=True)[: cfg.max_makers_per_match]:
                rows[i].update({"动作": "挂单", "挂单价": limit, "含费成本": limit, "优势": rows[i]["公允价"] - limit,
                                "建议金额": f * cfg.bankroll, "份数": f * cfg.bankroll / limit})
            if cands and cfg.combo is not None:
                # 融合价不再是同一个比分矩阵给出的，组合 Kelly 不适用：逐个盘口分数 Kelly，再按单场上限等比缩小
                fr = [min(single_kelly(rows[ri]["公允价"], c.cost) * cfg.kelly_fraction, c.max_fraction) for ri, c in zip(cand_rows, cands)]
                tot = sum(fr)
                if tot > rules.max_per_match:
                    fr = [f * rules.max_per_match / tot for f in fr]
                for ri, c, f in zip(cand_rows, cands, fr):
                    shares = min(f * cfg.bankroll / c.cost, rows[ri]["卖一数量"])
                    rows[ri]["份数"], rows[ri]["建议金额"] = shares, shares * c.cost
                    if shares <= 0:
                        rows[ri]["动作"] = "观望"
            elif cands and cfg.taker_fixed_stake is not None:
                # 吃单对照（v2）：每注固定金额，不按 Kelly；份数不超过卖一数量
                for ri, c in zip(cand_rows, cands):
                    shares = min(cfg.taker_fixed_stake / c.cost, rows[ri]["卖一数量"])
                    rows[ri]["份数"], rows[ri]["建议金额"] = shares, shares * c.cost
                    if shares <= 0:
                        rows[ri]["动作"] = "观望"
            elif cands:
                # 单场预算要先扣掉同一规则族在这场已经占用的金额（v2 跨轮次；v1 时 committed 为 0，和以前一样）
                budget = rules.max_per_match - committed / cfg.bankroll if committed else rules.max_per_match
                res = portfolio_kelly(P, cands, cfg.kelly_fraction, max(budget, 0.0))
                for ri, c, f in zip(cand_rows, cands, res["fractions"]):
                    shares = min(f * cfg.bankroll / c.cost, rows[ri]["卖一数量"])
                    rows[ri]["份数"], rows[ri]["建议金额"] = shares, shares * c.cost
                    if shares <= 0:
                        rows[ri]["动作"] = "观望"
            # 挂单可能全部成交：和吃单一起受单场上限约束，超出时按比例缩小
            makers = [i for i in range(first, len(rows)) if rows[i]["动作"] == "挂单"]
            taken = sum(rows[i]["建议金额"] for i in cand_rows if rows[i]["动作"] == "吃单")
            room = max(rules.max_per_match * cfg.bankroll - taken - committed, 0.0)
            total = sum(rows[i]["建议金额"] for i in makers)
            if total > room:
                for i in makers:
                    rows[i]["建议金额"] *= room / total
                    rows[i]["份数"] *= room / total
    out = pd.DataFrame(rows)
    if not out.empty:
        cap = cfg.max_total_frac * cfg.bankroll - cfg.open_total if cfg.open_total else cfg.max_total_frac * cfg.bankroll
        cap = max(cap, 0.0)
        total = out["建议金额"].sum()
        if total > cap:  # 挂单可能同时成交：整体敞口受单日上限约束
            out["建议金额"] *= cap / total if total else 0.0
            out["份数"] *= cap / total if total else 0.0
        if cfg.min_shares and "_min" in out:
            # v2：份数不到最小下单量（Polymarket 下不了）的改成观望
            small = out["动作"].isin(["吃单", "挂单"]) & (out["份数"] < out["_min"].fillna(0.0) - 1e-9)
            out.loc[small, "备注"] = "不到最小下单量"
            out.loc[small, ["动作", "建议金额", "份数"]] = ["观望", 0.0, 0.0]
            out.loc[small, "挂单价"] = None
        out = out.drop(columns=["_min"], errors="ignore")
        out = out.sort_values(["动作", "优势"], ascending=[True, False], na_position="last").reset_index(drop=True)
    return out


def append_log(signals: pd.DataFrame, path: str | Path) -> Path:
    """追加到信号日志。列变了（新版本多了列）就把旧记录读出来、按新旧列的并集重写，避免新旧格式混在一起。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        with p.open(encoding="utf-8") as f:
            header = f.readline().rstrip("\r\n").split(",")
        if header != list(signals.columns):
            old = pd.read_csv(p, dtype=str)
            cols = list(signals.columns) + [c for c in old.columns if c not in signals.columns]
            tmp = p.with_suffix(".tmp")
            pd.concat([old.reindex(columns=cols), signals.reindex(columns=cols)], ignore_index=True).to_csv(tmp, index=False)
            tmp.replace(p)
            return p
    signals.to_csv(p, mode="a", header=not p.exists(), index=False)
    return p


__all__ = ["ScanConfig", "LeagueRules", "DEFAULT_RULES", "scan", "append_log", "group_pm_events"]
