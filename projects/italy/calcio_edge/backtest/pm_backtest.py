"""自己的模型 vs Polymarket 当时的价格：逐个比赛日回测，全程不用博彩公司赔率。

做法（和实盘的 `scan --pricing model` 一样）：
1. 决策时刻 = 开赛前 N 小时（默认 24）。只用决策日之前已经结束的比赛拟合模型（每个决策日重拟合一次）。
2. Polymarket 当时的价格取 CLOB 小时级价格历史（YES、NO 两边相加 = 1，是中间价）；买入价 = 中间价 + 半个买卖价差。
   买卖价差没有历史数据，用 2026-12-08 实盘报价里各类盘口的中位数（见 HALF_SPREAD）；中位价差超过 10 个百分点的
   盘口类型（意甲单队进球、意乙让球）中间价不能成交，不参与回测（Polymarket 自己在价差超过 10 美分时也不显示中间价）。
3. 直接调用扫描器 `scan()`：同样的门槛（含手续费后比公允价低 3 / 5 个百分点）、同样的组合 Kelly 和仓位上限。
4. 只算“吃单”（直接买卖一）；挂单是否成交无法从小时级价格判断，不计。
5. 结算用 Polymarket 自己的结算结果；另算“买入后到开赛前 Polymarket 价格往哪边走”（以 Polymarket 收盘价衡量的 CLV）。
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ..data.polymarket import event_kickoff, parse_event
from ..live.scanner import DEFAULT_RULES, LeagueRules, ScanConfig, scan
from . import calibrate as calib_mod
from .combo import KIND, tables_by_day
from .pm_history import price_at
from .real import FitParams

# 2026-12-08 实盘报价（19 场、价格在 0.08–0.92 之间的盘口）里各类盘口买卖价差的中位数的一半；None = 不能按中间价成交，不回测
HALF_SPREAD = {
    ("serie_a", "1x2"): 0.005, ("serie_a", "btts"): 0.005, ("serie_a", "total"): 0.015, ("serie_a", "spread"): 0.015,
    ("serie_a", "team_total"): None,
    ("serie_b", "1x2"): 0.005, ("serie_b", "btts"): 0.02, ("serie_b", "total"): 0.015, ("serie_b", "spread"): None,
    ("serie_b", "team_total"): 0.03,
}
# 75 分位价差的一半（悲观情形）
HALF_SPREAD_WIDE = {
    ("serie_a", "1x2"): 0.01, ("serie_a", "btts"): 0.01, ("serie_a", "total"): 0.02, ("serie_a", "spread"): 0.02,
    ("serie_a", "team_total"): None,
    ("serie_b", "1x2"): 0.01, ("serie_b", "btts"): 0.02, ("serie_b", "total"): 0.02, ("serie_b", "spread"): None,
    ("serie_b", "team_total"): 0.03,
}
KIND_CN = {"1x2": "胜平负", "spread": "让球", "total": "总进球大小", "team_total": "单队进球大小", "btts": "双方进球"}


@dataclass
class PMBacktestConfig:
    hours_before: float = 24.0
    half_spread: dict | None = None      # None = HALF_SPREAD；也可以传一个数字（所有类型都用它，仍排除不能成交的类型）
    edge_a: float = 0.03
    edge_b: float = 0.05
    bankroll: float = 1000.0
    theta: tuple = (0.025, 0.045)        # 平局膨胀（意甲、意乙）
    shrink: tuple = (0.85, 0.45)         # 总进球收缩
    max_age_hours: float = 3.0           # 决策时刻前最近一个价格最多多旧


def token_table(events_by_league: dict[str, list[dict]]) -> dict[str, dict]:
    """token → {yes_token, is_no, league, kind, kickoff, yes_result}。"""
    out = {}
    for lg, events in events_by_league.items():
        for ev in events:
            ko = event_kickoff(ev)
            home, away, parsed = parse_event(ev)
            if ko is None or not parsed:
                continue
            res, cond = {}, {}
            for m in ev.get("markets", []):
                toks = m.get("clobTokenIds")
                prices = m.get("outcomePrices")
                toks = json.loads(toks) if isinstance(toks, str) else (toks or [])
                prices = json.loads(prices) if isinstance(prices, str) else (prices or [])
                for t, p in zip(toks, prices):
                    cond[str(t)] = m.get("conditionId")
                    try:
                        res[str(t)] = float(p)
                    except (TypeError, ValueError):
                        pass
            for p in parsed:
                kind = KIND.get(p["market"].kind)
                y, n = p["yes_token"], p["no_token"]
                base = {"yes_token": y, "league": lg, "kind": kind, "kickoff": ko, "yes_result": res.get(y),
                        "condition_id": cond.get(y)}
                out[y] = {**base, "is_no": False}
                out[n] = {**base, "is_no": True}
    return out


def calib_overrides(table: pd.DataFrame | None):
    """滚动校准表 → 每个决策日的 (β, k, θ)；表里还没有的联赛 / 日期就用默认值。"""
    def f(day):
        out = {"stretch": {}, "draw_theta": {}, "total_shrink": {}, "tilt": {}}
        if table is None or table.empty:
            return out
        for lg in table["league"].unique():
            p = calib_mod.params_on(table, day, lg)
            if p:
                out["stretch"][lg], out["draw_theta"][lg], out["total_shrink"][lg] = p["beta"], p["theta"], p["k"]
                if p.get("tilt"):
                    out["tilt"][lg] = p["tilt"]
        return out
    return f


def run_pm_backtest(history: pd.DataFrame, events_by_league: dict[str, list[dict]], histories: dict,
                    fit: FitParams, cfg: PMBacktestConfig | None = None, start=None, end=None, log=print,
                    adjust_by_day: dict | None = None, scan_cfg_extra: dict | None = None,
                    rule: str = "model", calib_table: pd.DataFrame | None = None,
                    combo_rows: pd.DataFrame | None = None, combo_prior_sd: float = 0.3, combo_min_rows: int = 60,
                    ) -> pd.DataFrame:
    """rule = model：模型价直接和卖价比（旧规则）；combo：模型 × PM 融合价（系数每天用此前已结束的盘口拟合）。
    calib_table：calibrate.wf_calibration 的输出，每天用当时可用的 (β, k, θ)。
    combo_rows：拟合融合系数用的历史盘口（YES 一侧，可以包含回测开始之前的赛季）；不传就在本区间里滚动积累。"""
    cfg = cfg or PMBacktestConfig()
    cal = calib_overrides(calib_table)
    if rule == "combo":
        if combo_rows is None:
            combo_rows = diag_rows(history, events_by_league, histories, fit, cfg, start, end, calib_table)
        days = decision_days(events_by_league, cfg.hours_before, start, end)
        tables = tables_by_day(combo_rows, days, combo_prior_sd, combo_min_rows)
        key = f"{cfg.hours_before:g}"

        def ov(day):
            return {**cal(day), "combo": {key: tables.get(pd.Timestamp(day), {})}}
    else:
        ov = cal
    allsig = scan_days(history, events_by_league, histories, fit, cfg, start, end, log, adjust_by_day, scan_cfg_extra,
                       day_overrides=ov)
    return settle(allsig, token_table(events_by_league), histories, cfg)


def diag_rows(history, events_by_league, histories, fit, cfg, start=None, end=None, calib_table=None) -> pd.DataFrame:
    """每个盘口 YES 一侧在决策时刻的模型价、PM 中间价和结果（拟合融合系数、诊断用；所有类型都定价）。"""
    t = scan_days(history, events_by_league, histories, fit, cfg, start, end, None, all_kinds=True,
                  day_overrides=calib_overrides(calib_table))
    if t.empty:
        return t
    t = t[t["方向"] == "YES"].copy()
    return t


def decision_days(events_by_league: dict[str, list[dict]], hours_before: float, start=None, end=None) -> list:
    h = pd.Timedelta(hours=hours_before)
    out = set()
    for evs in events_by_league.values():
        for ev in evs:
            ko = event_kickoff(ev)
            if ko is None or (start is not None and ko < pd.Timestamp(start)) or (end is not None and ko > pd.Timestamp(end)):
                continue
            out.add((ko - h).normalize())
    return sorted(out)


def scan_days(history: pd.DataFrame, events_by_league: dict[str, list[dict]], histories: dict,
              fit: FitParams, cfg: PMBacktestConfig | None = None, start=None, end=None, log=print,
              adjust_by_day: dict | None = None, scan_cfg_extra: dict | None = None,
              all_kinds: bool = False, day_overrides=None, odds_by_day: dict | None = None,
              market_only: bool = False) -> pd.DataFrame:
    """逐个决策日调用扫描器，返回全部盘口两边的定价（含“观望”）。
    all_kinds=True：所有盘口类型都按中间价定价（诊断用：看模型和 Polymarket 谁更准，不管能不能成交）。
    adjust_by_day：{决策日: 阵容 / 新闻调整表}；scan_cfg_extra：传给 ScanConfig 的其他参数。
    odds_by_day：{决策日: {联赛: [The Odds API 格式的赛事]}}，例如用 football-data 里的 Pinnacle 赔率拼出来的；
    market_only=True 时不用自己的模型，只用这些赔率反推比分矩阵定价（没有赔率的比赛跳过）。"""
    cfg = cfg or PMBacktestConfig()
    tokens = token_table(events_by_league)
    if all_kinds:
        hs_table = {k: 0.0 for k in HALF_SPREAD}
    else:
        hs_table = HALF_SPREAD if cfg.half_spread is None else (
            cfg.half_spread if isinstance(cfg.half_spread, dict) else
            {k: (None if v is None else float(cfg.half_spread)) for k, v in HALF_SPREAD.items()})
    h = pd.Timedelta(hours=cfg.hours_before)
    # 每场比赛（主赛事 + More Markets）按决策日分组
    by_day: dict[pd.Timestamp, dict[str, list[dict]]] = {}
    for lg, events in events_by_league.items():
        for ev in events:
            ko = event_kickoff(ev)
            if ko is None:
                continue
            if (start is not None and ko < pd.Timestamp(start)) or (end is not None and ko > pd.Timestamp(end)):
                continue
            day = (ko - h).normalize()
            by_day.setdefault(day, {}).setdefault(lg, []).append(ev)

    def book_fn(token):
        info = tokens.get(str(token))
        if info is None:
            raise KeyError(token)
        hs = hs_table.get((info["league"], info["kind"]))
        if hs is None:
            raise KeyError("不能按中间价成交的盘口类型")
        ts = int((info["kickoff"] - h).tz_localize("UTC").timestamp())
        mid = price_at(histories.get(info["yes_token"]), ts, cfg.max_age_hours)
        if mid is None:
            raise KeyError("决策时刻没有价格")
        mid = 1.0 - mid if info["is_no"] else mid
        ask, bid = round(mid + hs, 4), round(mid - hs, 4)
        if not (0.0 < ask < 1.0):
            raise KeyError("价格越界")
        inf = float("inf")
        return {"asks": [(ask, inf)], "bids": [(bid, inf)] if bid > 0 else []}

    rules = {"serie_a": LeagueRules(cfg.edge_a, DEFAULT_RULES["serie_a"].max_per_market, DEFAULT_RULES["serie_a"].max_per_match, True),
             "serie_b": LeagueRules(cfg.edge_b, DEFAULT_RULES["serie_b"].max_per_market, DEFAULT_RULES["serie_b"].max_per_match, True)}
    base = dict(bankroll=cfg.bankroll, w_model=0.0, model_only_extra_edge=0.0, days_ahead=2, rules=rules,
                draw_theta={"serie_a": cfg.theta[0], "serie_b": cfg.theta[1]},
                total_shrink={"serie_a": cfg.shrink[0], "serie_b": cfg.shrink[1]}, **(scan_cfg_extra or {}))
    rows = []
    days = sorted(by_day)
    for k, day in enumerate(days, 1):
        # 决策日之前已经结束的比赛（同一天更早的比赛也不用，避免偷看）；只用博彩赔率定价时不需要
        hist_t = None if market_only else history[history["date"] < day]
        adj = (adjust_by_day or {}).get(day)
        kw, fit_d = dict(base), fit
        ov = day_overrides(day) if day_overrides else {}
        if ov.get("stretch"):
            fit_d = replace(fit, stretch={**(fit.stretch or {}), **ov["stretch"]})
        for key in ("draw_theta", "total_shrink"):
            if ov.get(key):
                kw[key] = {**kw[key], **ov[key]}
        if ov.get("tilt"):
            kw["tilt"] = {**kw.get("tilt", {}), **ov["tilt"]}
        if "combo" in ov:
            kw["combo"] = ov["combo"]
        sig = scan(None if market_only else hist_t, by_day[day], book_fn, (odds_by_day or {}).get(day),
                   ScanConfig(**kw), fit_d, now=day, adjust=adj)
        if sig.empty:
            continue
        sig["决策日"] = day
        rows.append(sig)
        if log and k % 10 == 0:
            log(f"  决策日 {k}/{len(days)}（{day.date()}）")
    allsig = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not allsig.empty:
        info = allsig["token"].astype(str).map(tokens)
        allsig["类型"] = info.map(lambda x: x["kind"] if x else None)
        allsig["是NO"] = info.map(lambda x: x["is_no"] if x else None)
        allsig["YES结果"] = info.map(lambda x: x["yes_result"] if x else None)
        allsig["中间价"] = (allsig["卖一"] + allsig["买一"]) / 2
    return allsig


def settle(sig: pd.DataFrame, tokens: dict, histories: dict, cfg: PMBacktestConfig) -> pd.DataFrame:
    """吃单信号按 Polymarket 结算结果算盈亏，并记下开赛前 Polymarket 价格的变化。"""
    if sig.empty:
        return sig
    bets = sig[sig["动作"] == "吃单"].copy()
    h = pd.Timedelta(hours=cfg.hours_before)
    out = []
    for r in bets.itertuples():
        info = tokens[str(r.token)]
        y = info["yes_result"]
        if y is None or (y not in (0.0, 1.0) and not 0 < y < 1):
            continue
        payoff = (1.0 - y) if info["is_no"] else y
        hist = histories.get(info["yes_token"])
        t_dec = int((info["kickoff"] - h).tz_localize("UTC").timestamp())
        t_ko = int(info["kickoff"].tz_localize("UTC").timestamp()) - 60
        m_dec, m_ko = price_at(hist, t_dec, cfg.max_age_hours), price_at(hist, t_ko, 3.0)
        if info["is_no"]:
            m_dec = None if m_dec is None else 1 - m_dec
            m_ko = None if m_ko is None else 1 - m_ko
        cost = float(r.含费成本)
        out.append({"决策日": r.决策日, "开球": info["kickoff"], "联赛": r.联赛, "主队": r.主队, "客队": r.客队,
                    "token": str(r.token), "condition_id": info.get("condition_id"),
                    "类型": KIND_CN[info["kind"]], "盘口": r.盘口, "方向": r.方向, "公允价": r.公允价,
                    "决策时中间价": m_dec, "含费成本": cost, "优势": r.优势, "金额": r.建议金额, "份数": r.份数,
                    "结算": payoff, "盈亏": r.份数 * payoff - r.建议金额,
                    "平注盈亏": payoff / cost - 1.0,
                    "开赛前中间价": m_ko, "价格变化": None if (m_ko is None or m_dec is None) else m_ko - m_dec})
    return pd.DataFrame(out)


def _t(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / (x.std(ddof=1) / math.sqrt(len(x)))) if len(x) > 2 and x.std(ddof=1) > 0 else float("nan")


def summarize(b: pd.DataFrame, by: list[str] | None = None) -> pd.DataFrame:
    def agg(g):
        return pd.Series({"注数": len(g), "下注金额": g["金额"].sum(), "盈亏": g["盈亏"].sum(),
                          "回报率%": 100 * g["盈亏"].sum() / g["金额"].sum() if g["金额"].sum() > 0 else np.nan,
                          "平注回报率%": 100 * g["平注盈亏"].mean(), "平注 t": _t(g["平注盈亏"]),
                          "模型胜率%": 100 * g["公允价"].mean(), "实际胜率%": 100 * g["结算"].mean(),
                          "买入价%": 100 * g["含费成本"].mean(),
                          "开赛前价格变化(点)": 100 * g["价格变化"].mean(), "价格变化 t": _t(g["价格变化"])})
    if not by:
        return agg(b).to_frame().T
    return b.groupby(by).apply(agg).reset_index()


def mark_executable(b: pd.DataFrame, trades: dict, hours_before: float, window_hours: float = 3.0,
                    after_hours: float = 0.0) -> pd.DataFrame:
    """决策时刻之前 window_hours 内（after_hours > 0 时也看之后）有没有真实成交、成交价不差于我们的买入成本。
    没有的话，价格历史里的那个价多半是没人挂单时的旧价，实际买不到。
    默认只看决策之前：决策之后的成交和结果相关（价格跌了才会有更低的成交），会把输的注偏多地算成“能买到”。"""
    b = b.copy()
    h = pd.Timedelta(hours=hours_before)
    n_win, good = [], []
    for r in b.itertuples():
        tr = trades.get(r.condition_id) or []
        ko = int(pd.Timestamp(r.开球).tz_localize("UTC").timestamp())
        dec = int((pd.Timestamp(r.开球) - h).tz_localize("UTC").timestamp())
        win = [(tok, p, sz) for t, tok, p, sz in tr if dec - window_hours * 3600 <= t <= min(dec + after_hours * 3600, ko - 60)]
        eq = [(p if tok == str(r.token) else 1.0 - p, sz) for tok, p, sz in win]
        n_win.append(len(win))
        good.append(sum(sz for p, sz in eq if p <= r.含费成本 + 1e-9))
    b["窗口内成交笔数"] = n_win
    b["不差于买入价的成交量"] = good
    b["有真实成交"] = b["不差于买入价的成交量"] > 0
    return b


def write_pm_report(results: dict[str, pd.DataFrame], out_dir: str | Path, meta: dict) -> Path:
    """results：{设定名: 下注明细（已标好“有真实成交”，有“赛季”列）}。meta 里可以有 combo（融合系数）、calib（最新校准）。"""
    from pathlib import Path as _P

    from .real import _md

    out = _P(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["注数", "下注金额", "盈亏", "回报率%", "平注回报率%", "平注 t", "模型胜率%", "实际胜率%", "买入价%", "开赛前价格变化(点)"]
    lg_cn = {"serie_a": "意甲", "serie_b": "意乙"}

    def tidy(t, keys):
        t = t[keys + [c for c in cols if c in t.columns]].copy()
        t["注数"] = t["注数"].astype(int)
        if "联赛" in t:
            t["联赛"] = t["联赛"].map(lg_cn).fillna(t["联赛"])
        for c in cols[1:]:
            if c in t:
                t[c] = t[c].map(lambda v: "" if pd.isna(v) else f"{v:.1f}")
        return t

    edges = meta.get("edges") or (0.03, 0.05, 0.02)
    lines = ["# 自己的模型 vs Polymarket：历史回测", "",
             f"比赛：{meta.get('period', '')}，{meta.get('matches', '')}。只用自己的模型和 Polymarket 自己的价格，不用任何博彩公司赔率；"
             "每个决策日只用此前已结束的比赛重拟合模型，模型校准参数和融合系数也只用此前的数据。", "",
             "- **模型规则**：含手续费的买入成本比模型价低 "
             f"{100 * edges[0]:g} 个百分点（意乙 {100 * edges[1]:g} 个）就买；优势超过 12 个点不买（多半是模型漏了信息）。",
             *(["- **融合规则**（对照）：公允价 = σ(c + a·logit(PM 中间价) + b·[logit(模型) − logit(PM)])，系数每天用此前已结束的"
                f" Polymarket 盘口拟合，门槛 {100 * edges[2]:g} 个百分点。"] if any("融合" in k for k in results) else []),
             *(["- **加了意大利联赛的比分形状修正**（0-0 更少、一球差和接近比赛的平局更多，系数按联赛滚动估计）。"]
               if meta.get("tilt") else []),
             *([f"- **只做这些盘口：{'、'.join(KIND_CN.get(k, k) for k in meta['kinds'])}**（旧版本对照不受影响）。"]
               if meta.get("kinds") else []),
             *([f"- **只做模型算出的胜率在 {100 * meta['prob_band'][0]:g}%–{100 * meta['prob_band'][1]:g}% 之间的注**"
                "（这一注所押结果的模型概率；旧版本对照不受影响）。"] if meta.get("prob_band") else []),
             "- 四分之一 Kelly，单盘口 3%（意乙 1.5%）、单场 6%（意乙 3%）、每天合计不超过 15%，本金按 1000 计、不复利。",
             "- 买入价 = 历史中间价 + 半个买卖价差（价差用 2026-12-08 实盘报价的中位数）。"
             "**只算真能买到的注**：决策之前 3 小时内（开赛前）有成交价不差于我们买入成本的真实成交；"
             "没有的多半是没人挂单时的旧价（让球、单队进球这类薄盘口尤其多），纸面上赚钱、实际买不到。", ""]
    # 总览
    rows = []
    for name, b in results.items():
        ex = b[b["有真实成交"]]
        for s_, g in [("合计", ex)] + ([(k, v) for k, v in ex.groupby("赛季")] if "赛季" in ex else []):
            if g.empty:
                continue
            r = summarize(g).iloc[0]
            rows.append({"设定": name, "赛季": s_, **{c: r[c] for c in cols[:6]}})
    if rows:
        t = pd.DataFrame(rows)
        t["注数"] = t["注数"].astype(int)
        for c in cols[1:6]:
            t[c] = t[c].map(lambda v: "" if pd.isna(v) else f"{v:.1f}")
        lines += ["## 总览（只算能买到的注）", "", _md(t), ""]
    for name, b in results.items():
        ex = b[b["有真实成交"]]
        lines += [f"## {name}", "",
                  f"全部信号 {len(b)} 注；能买到的 {len(ex)} 注，盈亏 {ex['盈亏'].sum():+.1f}"
                  f"（回报率 {100 * ex['盈亏'].sum() / max(ex['金额'].sum(), 1e-9):+.1f}%）。", ""]
        if not ex.empty:
            by = ["赛季", "联赛", "类型"] if "赛季" in ex else ["联赛", "类型"]
            lines += ["### 能买到的注", "", _md(tidy(summarize(ex, by), by)), ""]
        lines += ["### 全部信号（含买不到的旧价，仅供对照）", "", _md(tidy(summarize(b, ["联赛", "类型"]), ["联赛", "类型"])), ""]
        b.to_csv(out / f"bets_{name}.csv", index=False)
    combo = meta.get("combo")
    if combo:
        rows = []
        for h, tab in combo.items():
            for lg, kinds in tab.items():
                for k, c in kinds.items():
                    rows.append({"开赛前(小时)": h, "联赛": lg_cn.get(lg, lg), "类型": KIND_CN.get(k, k), "盘口数": c["n"],
                                 "b（模型权重）": f"{c['b']:+.2f} ± {c['b_se']:.2f}", "a（PM 斜率）": f"{c['a']:.2f}",
                                 "c": f"{c['c']:+.2f}"})
        lines += ["## 模型比 Polymarket 多知道多少（全部历史盘口拟合的融合系数）", "",
                  "b = 0：模型和 PM 的分歧不含信息，PM 说了算；b = 1：分歧全是 PM 的错。b 显著大于 0 的地方才可能有优势。"
                  "让球 / 单队进球的 b 很大，是因为这些薄盘口的中间价经常是旧价，那里的分歧买不到。", "",
                  _md(pd.DataFrame(rows)), ""]
    cal = meta.get("calib")
    if cal:
        lines += ["## 最新模型校准（scan 默认读取 data/calibration.json）", "",
                  "；".join(f"{lg_cn.get(lg, lg)}：强弱拉伸 β {c['beta']:+.2f}、总进球收缩 k {c['k']:.2f}、平局膨胀 θ {c['theta']:+.3f}"
                           for lg, c in cal.items() if c) + "。", ""]
    p = out / "report.md"
    p.write_text("\n".join(lines), encoding="utf-8")
    return p


__all__ = ["PMBacktestConfig", "run_pm_backtest", "scan_days", "summarize", "token_table", "mark_executable", "write_pm_report",
           "HALF_SPREAD", "HALF_SPREAD_WIDE"]
