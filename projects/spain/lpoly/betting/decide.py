"""价值判断与仓位：模型概率 vs 可成交价格（含手续费）→ 候选注 → 同场联合 Kelly → 各级限额。"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from ..model.markets import Outcome
from ..poly.fees import round_to_tick, walk_book_buy
from ..poly.mapping import PMOutcome, market_family
from .kelly import kelly_joint, return_matrix


@dataclass
class Candidate:
    match_key: str
    div: str
    kickoff: str
    home: str
    away: str
    token_id: str
    outcome: dict
    label: str
    market_type: str
    question: str
    q: float
    best_ask: float | None
    best_bid: float | None
    maker: bool
    price: float          # 挂单价或吃单（最优卖价）
    eff_price: float      # 含手续费成本
    ev: float             # q / eff − 1
    edge_pts: float       # q − eff
    tick: float
    min_size: float
    fee_rate: float
    fee_exp: float
    asks: list
    stake: float = 0.0
    shares: float = 0.0
    fee: float = 0.0
    kelly_full: float = 0.0
    notes: str = ""
    mid: float | None = None      # 下单时的中间价
    gap: float = 0.0              # 模型概率 − 中间价
    flag: str = ""                # "review" = 大分歧，需要复核后才可能记为模拟单
    tag: str = ""                 # 记单时的标记（大分歧模拟单为 "disagree"）
    market_id: str = ""
    volume: float | None = None
    q_pin: float | None = None    # Pinnacle 去水赔率推出的同一结果概率（只作参照；没有赔率时为 None）
    flags: str = ""               # "pin_gap" = 模型比 Pinnacle 高出 pinnacle_flag_pts 以上（只标注）
    model_base: str = ""          # 基础评分来源："own" = 自建模型（只用比赛数据），"market"/"blend" = 历史收盘赔率
    strategy: str = ""            # 下注规则版本（config betting.strategy）
    condition_id: str | None = None   # P0-4：盘口 conditionId（结算时按成交记录判断挂单是否成交）
    opp_token_id: str | None = None   # 同一盘口的另一个代币
    queue_ahead: float = 0.0          # 挂单：下单时买盘里价格不低于挂单价的股数合计（挂在价差里面时为 0）
    spread: float | None = None       # 下单时买卖价差
    event_id: str | None = None       # P1-6：ESPN 事件号（比赛改期时用它找新的开球时间）

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("asks", None)
        return d


def fee_per_share(price: float, rate: float, exp: float = 1.0) -> float:
    return rate * (price * (1 - price)) ** exp


def max_price_for_ev(q: float, min_ev: float, rate: float, exp: float = 1.0) -> float:
    """满足 q / (p + fee(p)) − 1 ≥ min_ev 的最高价格 p（二分）。"""
    lo, hi = 0.0, 1.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if q / (mid + fee_per_share(mid, rate, exp)) - 1 >= min_ev:
            lo = mid
        else:
            hi = mid
    return lo


def evaluate(match: dict, M: np.ndarray, pm_outcomes: list[PMOutcome], books: dict[str, dict],
             cfg: dict, minutes_to_kickoff: float | None = None,
             review_cfg: dict | None = None, quotes: list | None = None) -> tuple[list[Candidate], list[dict]]:
    """review_cfg 打开时，模型比市场高出 threshold_pts 以上的候选注不拦截，标记 flag="review" 交给复核。
    quotes 给一个列表时（P1-10），通过“盘口类型 + 时间窗 + 方向”过滤的每个代币都记一行决策时刻的盘口快照。"""
    import json as _json
    allowed = set(cfg.get("markets", []))
    review_on = bool(review_cfg and review_cfg.get("enabled"))
    review_thr = (review_cfg or {}).get("threshold_pts", 0.10)
    cands, rejected = [], []
    taker_window = cfg.get("taker_window_minutes", 120)
    for pmo in pm_outcomes:
        fam = market_family(pmo.outcome)
        if fam not in allowed:
            continue
        q = pmo.outcome.prob(M)
        book = books.get(pmo.token_id)
        if book is not None:          # 订单簿是实时的，以它为准（一边没有挂单就是没有，不再用 Gamma 的旧报价补）
            asks, bids = book.get("asks", []), book.get("bids", [])
            best_ask = asks[0][0] if asks else None
            best_bid = bids[0][0] if bids else None
        else:
            book, asks, bids = {}, [], []
            best_ask, best_bid = pmo.best_ask, pmo.best_bid
        tick = book.get("tick", pmo.tick) or 0.01
        min_size = book.get("min_size", pmo.min_size) or 5
        label = pmo.outcome.label(match["home"], match["away"])
        info = {"label": label, "q": round(q, 4), "ask": best_ask, "bid": best_bid}
        if not pmo.accepting:
            rejected.append({**info, "reason": "not accepting orders"})
            continue
        # P1-5：不可关闭的保护。kickoff_window_hours 设成 null 时，已开球的比赛也不能进候选
        if minutes_to_kickoff is not None and minutes_to_kickoff < float(cfg.get("min_minutes_to_kickoff", 5)):
            rejected.append({**info, "reason": "已开球或即将开球"})
            continue
        win = cfg.get("kickoff_window_hours")
        if win and minutes_to_kickoff is not None and not win[0] * 60 <= minutes_to_kickoff <= win[1] * 60:
            rejected.append({**info, "reason": f"离开球 {minutes_to_kickoff / 60:.0f} 小时，不在 {win[0]}–{win[1]} 小时（下单时点）"})
            continue
        if cfg.get("sides", "both") == "first" and not getattr(pmo, "first", True):
            rejected.append({**info, "reason": "只买“是 / 大球 / 第一个队方向”那一边"})
            continue
        qrow = None
        if quotes is not None:
            qrow = {"token_id": pmo.token_id, "condition_id": getattr(pmo, "condition_id", None), "market": fam,
                    "line": pmo.outcome.line, "label": label, "outcome": _json.dumps(pmo.outcome.to_dict()),
                    "is_first": int(bool(getattr(pmo, "first", False))), "q": q, "bid": best_bid, "ask": best_ask,
                    "mid": (best_ask + best_bid) / 2 if best_ask is not None and best_bid is not None else None,
                    "bid_size": bids[0][1] if bids else None, "ask_size": asks[0][1] if asks else None,
                    "volume": pmo.volume, "fee_rate": pmo.fee_rate, "fee_exp": pmo.fee_exponent,
                    "decision": "rejected", "reason": ""}
            quotes.append(qrow)

        def reject(reason: str) -> None:
            rejected.append({**info, "reason": reason})
            if qrow is not None:
                qrow["reason"] = reason
        lo, hi = (cfg.get("model_prob_range") or (0.0, 1.0))[:2]
        if not lo - 1e-9 <= q <= hi + 1e-9:
            reject(f"模型概率 {q:.0%} 不在 {lo:.0%}–{hi:.0%}（只下这个区间）")
            continue
        mid = (best_ask + best_bid) / 2 if best_ask and best_bid else best_ask
        if mid is None:
            reject("没有报价")
            continue
        # 单边盘口或买卖价差过大：中间价没有参考意义，不论差距大小都不下注（也不算“和市场有分歧”）
        max_spread = cfg.get("max_spread", 0.10)
        if review_on:
            max_spread = min(max_spread, review_cfg.get("junk_spread", max_spread))
        if best_bid is None or best_ask is None or best_ask - best_bid > max_spread + 1e-9:
            reject("单边盘口或买卖价差过大，没有可参考的市场价")
            continue
        if not review_on and abs(q - mid) > cfg.get("mapping_sanity_max_diff", 0.25):
            reject(f"模型与市场差 {abs(q - mid):.2f}，疑似映射错误，跳过")
            continue
        # 只在市场中间价已经明显低于模型概率的一侧下单（同一盘口不会两边都挂）
        if q - mid < cfg["min_edge_pts"]:
            reject("市场价已接近或高于模型概率")
            continue
        base = dict(match_key=match["match_key"], div=match["div"], kickoff=match["kickoff"],
                    home=match["home"], away=match["away"], token_id=pmo.token_id,
                    outcome=pmo.outcome.to_dict(), label=label, market_type=fam, question=pmo.question, q=q,
                    best_ask=best_ask, best_bid=best_bid, tick=tick, min_size=min_size,
                    fee_rate=pmo.fee_rate, fee_exp=pmo.fee_exponent, asks=asks,
                    mid=mid, gap=q - mid, flag="review" if review_on and q - mid >= review_thr else "",
                    market_id=pmo.market_id, volume=pmo.volume,
                    condition_id=getattr(pmo, "condition_id", None), opp_token_id=getattr(pmo, "opp_token_id", None),
                    spread=round(best_ask - best_bid, 4), event_id=match.get("event_id"))
        # 吃单
        taker_ok = False
        if best_ask is not None and cfg["min_price"] <= best_ask <= cfg["max_price"]:
            eff = best_ask + fee_per_share(best_ask, pmo.fee_rate, pmo.fee_exponent)
            ev, edge = q / eff - 1, q - eff
            near = minutes_to_kickoff is not None and minutes_to_kickoff <= taker_window
            taker_ok = ev >= cfg["min_ev"] and edge >= cfg["min_edge_pts"]
            if taker_ok and (not cfg.get("prefer_maker", True) or near or ev >= 2 * cfg["min_ev"]):
                cands.append(Candidate(**base, maker=False, price=best_ask, eff_price=eff, ev=ev, edge_pts=edge))
                if qrow is not None:
                    qrow["decision"] = "candidate"
                continue
        # 挂单（post-only，必须低于最优卖价）
        if cfg.get("prefer_maker", True):
            limit = round_to_tick(q / (1 + cfg["min_ev"]) - cfg.get("maker_offset", 0.01), tick, down=True)
            if best_ask is not None and limit >= best_ask:
                limit = round_to_tick(best_ask - tick, tick, down=True)
            ev, edge = q / limit - 1 if limit > 0 else -1, q - limit
            if cfg["min_price"] <= limit <= cfg["max_price"] and ev >= cfg["min_ev"] and edge >= cfg["min_edge_pts"]:
                # P0-4：“排在最优买价”和“低于最优买价”分开写
                if best_bid is None or limit > best_bid + 1e-9:
                    note = ""
                elif abs(limit - best_bid) <= 1e-9:
                    note = "排在最优买价（排队）"
                else:
                    note = "低于最优买价，成交机会较低"
                queue = float(sum(sz for px, sz in bids if px >= limit - 1e-9))
                cands.append(Candidate(**base, maker=True, price=limit, eff_price=limit, ev=ev, edge_pts=edge,
                                       notes=note, queue_ahead=queue))
                if qrow is not None:
                    qrow["decision"] = "candidate"
                continue
        reject("无足够价值")
    return cands, rejected


def _drop(dropped: list | None, c: Candidate, reason: str) -> None:
    if dropped is not None:
        dropped.append({"cand": c, "label": c.label, "q": round(c.q, 4), "ask": c.best_ask, "bid": c.best_bid,
                        "match": c.match_key, "reason": reason})


def size_match(M: np.ndarray, cands: list[Candidate], bankroll: float, cfg: dict, used_match: float = 0.0,
               dropped: list | None = None) -> list[Candidate]:
    """同一场比赛的候选注一起做联合 Kelly，再按限额与订单簿深度裁剪。
    P1-1：每场上限 = max_stake_frac_match × 资金 − 这场已有的未结算金额（used_match）；
    被丢掉的候选连同原因放进 dropped（不再静默 continue）。"""
    if not cands:
        return []
    n = M.shape[0]
    R = [return_matrix(Outcome.from_dict(c.outcome).mask(n), c.eff_price) for c in cands]
    s = kelly_joint(M, R)
    frac = cfg.get("kelly_fraction", 0.25)
    out = []
    for c, sj in zip(cands, s):
        c.kelly_full = float(sj)
        c.stake = float(min(sj * frac, cfg["max_stake_frac_bet"]) * bankroll)
    total = sum(c.stake for c in cands)
    cap = cfg["max_stake_frac_match"] * bankroll - max(float(used_match or 0.0), 0.0)
    if cap <= 0:
        for c in cands:
            _drop(dropped, c, f"这场已有未结算注单 {used_match:.2f} USDC，每场上限已用完")
        return []
    if total > cap:
        for c in cands:
            c.stake *= cap / total
    for c in cands:
        if c.stake <= 0:
            _drop(dropped, c, "联合 Kelly 分到 0（和同场其他候选高度相关）")
            continue
        if c.maker:
            c.shares = c.stake / c.price
            c.fee = 0.0
        else:
            pmax = max_price_for_ev(c.q, cfg["min_ev"], c.fee_rate, c.fee_exp)
            fill = walk_book_buy(c.asks, c.stake, rate=c.fee_rate, max_price=pmax)
            if fill.shares <= 0:
                _drop(dropped, c, "订单簿没有可成交的深度")
                continue
            if fill.cost < cfg.get("min_liquidity_usdc", 0) and fill.cost < c.stake * 0.5:
                c.notes = (c.notes + " 深度不足").strip()
            c.stake, c.shares, c.fee = fill.cost, fill.shares, fill.fee
            c.price, c.eff_price = fill.avg_price, fill.eff_price
            c.ev, c.edge_pts = c.q / c.eff_price - 1, c.q - c.eff_price
        if c.shares < c.min_size:
            _drop(dropped, c, f"金额不足最小下单量（{c.shares:.1f} < {c.min_size:g} 股）")
            continue
        c.stake, c.shares = round(c.stake, 2), round(c.shares, 2)
        out.append(c)
    return out


def kickoff_day(kickoff: str) -> str:
    """开球日（马德里时间的日期），每日上限按它分桶。"""
    import pandas as pd
    return pd.Timestamp(kickoff).tz_convert("Europe/Madrid").strftime("%Y-%m-%d")


def apply_day_cap(cands: list[Candidate], bankroll: float, cfg: dict, used_by_day: dict[str, float] | None = None,
                  dropped: list | None = None) -> list[Candidate]:
    """P1-1：每日上限按开球日（马德里时间）分桶：每桶额度 = max_stake_frac_day × 资金 − 该开球日已有的未结算金额。"""
    used_by_day = used_by_day or {}
    cap_total = cfg["max_stake_frac_day"] * bankroll
    buckets: dict[str, list[Candidate]] = {}
    for c in cands:
        buckets.setdefault(kickoff_day(c.kickoff), []).append(c)
    out = []
    for day, cs in buckets.items():
        cap = cap_total - max(float(used_by_day.get(day, 0.0)), 0.0)
        total = sum(c.stake for c in cs)
        if cap <= 0:
            for c in cs:
                _drop(dropped, c, f"开球日 {day} 已有未结算注单 {used_by_day.get(day, 0.0):.2f} USDC，每日上限已用完")
            continue
        if total > cap:
            k = cap / total
            for c in cs:
                c.stake = round(c.stake * k, 2)
                c.shares = round(c.shares * k, 2)
                c.fee = round(c.fee * k, 5)
        for c in cs:
            if c.shares >= c.min_size:
                out.append(c)
            else:
                _drop(dropped, c, "每日上限缩减后不足最小下单量")
    return out
