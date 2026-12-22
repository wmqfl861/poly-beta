"""对一场比赛：给每个 Polymarket 代币算概率与边际 → 同场联合凯利 → 风控 → 订单计划。"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from engpoly.betting.edge import Quote, quote, required_edge, taker_fee_per_share
from engpoly.betting.executor import OrderPlan
from engpoly.betting.kelly import joint_kelly
from engpoly.betting.ledger import _num
from engpoly.betting.risk import RiskManager
from engpoly.data.polymarket import Book, PolyGame, PolyMarket, PolyOutcome
from engpoly.model.calibration import IsotonicCalibrator
from engpoly.model.markets import payoff_matrix, prob
from engpoly.model.pipeline import MatchForecast
from engpoly.model.score_matrix import dc_matrix


@dataclass
class Candidate:
    market: PolyMarket
    outcome: PolyOutcome
    family: str
    p: float
    p_book: float | None
    q: Quote
    required: float
    order_kind: str          # maker / taker / none
    price: float | None
    cost: float | None
    edge: float | None
    ev: float | None
    note: str = ""                  # 只用于显示：⚠ 与 Pinnacle 的差距 + skip
    skip: str = ""                  # 现在不能交易的原因（单边盘口、价差过宽、与盘口差距过大、价格过于极端、无庄家数据）
    p_cal: float | None = None      # 校准后的概率：只进报告，不参与门槛和凯利
    queue_ahead: float | None = None        # 挂单价位上已有的买量（比买一高一跳时为 0）；纸面成交按成交记录判定时用
    complement_token: str | None = None     # 同一市场的另一个代币

    @property
    def actionable(self) -> bool:
        return self.order_kind != "none"


def evaluate_game(game: PolyGame, fc: MatchForecast, books: dict[str, Book], bet_cfg: dict,
                  calibrator: IsotonicCalibrator | None = None, bankroll: float = 1000.0) -> list[Candidate]:
    fee_rate = float(bet_cfg.get("taker_fee_rate", 0.05))
    min_ev = float(bet_cfg.get("min_ev", 0.04))
    lo_px, hi_px = bet_cfg.get("price_range", [0.05, 0.95])
    max_gap = float(bet_cfg.get("max_model_gap", 0.15))
    max_spread = float(bet_cfg.get("max_spread", 0.10))
    need_book = bool(bet_cfg.get("require_bookmaker", True))   # 模型定价时庄家价只作参考，不要求有
    flag_lo, flag_hi = [float(x) for x in (bet_cfg.get("flag_gap_vs_book") or [0.05, 0.10])[:2]]
    mode = bet_cfg.get("order_mode", "maker")
    target_usd = bankroll * float(bet_cfg.get("max_bet_frac", 0.02))
    m_book = None
    if fc.lam_market is not None:
        m_book = dc_matrix(fc.lam_market[0], fc.lam_market[1], fc.rho, fc.matrix.shape[0] - 1)
    out: list[Candidate] = []
    for pm in game.markets:
        for o in pm.outcomes:
            if o.selection is None:
                continue
            fam = o.selection.family
            # 门槛和凯利都用同一个未校准的矩阵（P23）。校准表是在“纯模型”回测上拟合的，
            # 校准后的概率只放进报告（没有庄家数据时），不参与下单。
            p = fc.prob(o.selection)
            p_cal = None
            if calibrator is not None and getattr(calibrator, "maps", None) and not fc.has_market:
                p_cal = fc.prob(o.selection, calibrator)
            p_book = prob(m_book, o.selection) if m_book is not None else None
            req = required_edge(fam, bet_cfg, fc.has_market or not need_book, fc.uncertain)
            q = quote(o.token_id, p, books.get(o.token_id), target_usd, req, fee_rate)
            kind, price, cost, edge, ev = "none", None, None, None, None
            mid = None
            if q.best_bid is not None and q.best_ask is not None:
                mid = (q.best_bid + q.best_ask) / 2
            # 单边盘口（没有买价或卖价）和价差过宽的盘口不交易：没有对手方报价，中间价和下面的检查都无从谈起
            # （曾在只有 0.02 买价、没有卖价的“小 7.5 球”上算出 96 个点的“边际”）
            one_sided = mid is None
            wide = not one_sided and (q.best_ask - q.best_bid) > max_spread + 1e-9
            # 极端价格（长赔率）和与市场差得离谱的概率，更可能是模型或数据出错，不自动下单
            suspicious = mid is not None and abs(p - mid) > max_gap
            extreme = mid is not None and not (float(lo_px) <= mid <= float(hi_px))
            no_market = need_book and not fc.has_market
            if pm.accepting_orders and not one_sided and not wide and not suspicious and not extreme and not no_market:
                taker_ok = q.taker_edge is not None and q.taker_edge >= req and q.taker_cost and p / q.taker_cost - 1 >= min_ev
                maker_ok = (q.maker_price is not None and q.maker_edge is not None and q.maker_edge >= req
                            and p / q.maker_price - 1 >= min_ev
                            and (q.best_bid is None or q.maker_price >= q.best_bid))
                if mode == "taker" and taker_ok:
                    kind, price, cost = "taker", q.taker_price, q.taker_cost
                elif taker_ok and (not maker_ok or (q.taker_edge or 0) >= (q.maker_edge or 0)):
                    kind, price, cost = "taker", q.taker_price, q.taker_cost
                elif maker_ok:
                    kind, price, cost = "maker", q.maker_price, q.maker_price
            if cost:
                edge, ev = p - cost, p / cost - 1
            skip = ("单边盘口，跳过" if one_sided else "买卖价差过宽，跳过" if wide
                    else "与盘口差距过大，请人工核对" if suspicious else "价格过于极端，跳过" if extreme
                    else "无庄家数据，只出报告" if no_market else "")
            note = skip
            if p_book is not None and abs(p - p_book) >= flag_lo:
                # ⚠ 只是提示：Pinnacle 只作参考，不影响下单，也不触发撤单
                flag = ("⚠⚠" if abs(p - p_book) >= flag_hi else "⚠") + f" 与 Pinnacle 相差 {100 * (p - p_book):+.1f} 点"
                note = "；".join(x for x in (flag, skip) if x)
            queue = None
            book = books.get(o.token_id)
            if kind == "maker" and price is not None and book is not None:
                queue = float(sum(s for bp, s in book.bids if abs(bp - float(price)) < 1e-9))
            comp = next((x.token_id for x in pm.outcomes if x.token_id != o.token_id), None)
            out.append(Candidate(pm, o, fam, p, p_book, q, req, kind, price, cost, edge, ev, note, skip=skip,
                                 p_cal=p_cal, queue_ahead=queue, complement_token=comp))
    return out


def review_open_orders(open_rows: pd.DataFrame, cands: list[Candidate], bet_cfg: dict,
                       blocked: str | None = None) -> tuple[list[tuple[pd.Series, str]], set[str]]:
    """T5：用本次定价复核这场比赛的未成交挂单。返回 (要撤的单及原因, 保留挂单的代币)。

    结果未知的 live 单（live_submitting / live_error）没有订单号，不在这里处理，由对账处理。
    """
    cancels: list[tuple[pd.Series, str]] = []
    kept: set[str] = set()
    if open_rows is None or open_rows.empty:
        return cancels, kept
    min_ev = float(bet_cfg.get("min_ev", 0.04))
    by_token = {c.outcome.token_id: c for c in cands}
    for _, r in open_rows.iterrows():
        if r["status"] not in ("paper_open", "live_open"):
            kept.add(str(r["token_id"]))
            continue
        tok = str(r["token_id"])
        c = by_token.get(tok)
        if blocked:
            cancels.append((r, blocked))
            continue
        if c is None or not c.market.accepting_orders:
            cancels.append((r, "盘口已下架或不再接受订单"))
            continue
        price = float(r["price"])
        cost = price + (_num(r.get("fee_per_share")) or 0.0)
        if c.skip:        # 现在不能交易（单边、价差过宽、差距过大、价格极端、无庄家数据）。⚠ 标记不在这里
            cancels.append((r, c.skip))
            continue
        if c.p - cost < c.required - 1e-12 or c.p / cost - 1 < min_ev - 1e-12:
            cancels.append((r, f"按现价 {price:.2f} 已不满足门槛（模型 {c.p:.3f}）"))
            continue
        tick = c.q.tick or 0.01
        if c.order_kind == "maker" and c.price is not None and abs(float(c.price) - price) >= tick - 1e-9:
            cancels.append((r, f"挂单价应改为 {float(c.price):.2f}"))
            continue
        if c.order_kind == "taker":
            cancels.append((r, "可以直接吃单，撤掉挂单后重下"))
            continue
        kept.add(tok)
    return cancels, kept


def plan_orders(game: PolyGame, fc: MatchForecast, cands: list[Candidate], bet_cfg: dict,
                risk: RiskManager | None, equity: float,
                positions: dict[str, list[tuple[float, float]]] | None = None,
                skip_tokens: set[str] | frozenset = frozenset(), league: str = "") -> list[OrderPlan]:
    """同场联合凯利（已有持仓作为固定项）→ 风控截断 → 订单计划。已有挂单的代币不再加单。"""
    act = [c for c in cands if c.actionable and c.outcome.token_id not in skip_tokens]
    if not act:
        return []
    n = fc.matrix.shape[0]
    fee_rate = float(bet_cfg.get("taker_fee_rate", 0.05))
    base = None
    if positions:
        sel_by_token = {c.outcome.token_id: c.outcome.selection for c in cands}
        base = np.zeros_like(fc.matrix)
        for tok, lots in positions.items():
            sel = sel_by_token.get(tok)
            if sel is None:
                continue
            pay = payoff_matrix(sel, n)
            for shares, cost in lots:
                base += shares * (pay - cost) / max(equity, 1e-9)
    pays = [payoff_matrix(c.outcome.selection, n) for c in act]
    costs = [float(c.cost) for c in act]
    frac = float(bet_cfg.get("kelly_fraction", 0.25))
    max_match = float(bet_cfg.get("max_match_frac", 0.03))
    max_bet = float(bet_cfg.get("max_bet_frac", 0.02))
    f = joint_kelly(fc.matrix, pays, costs, max_total=max_match / frac, max_each=max_bet / frac, fraction=frac,
                    base=base)
    stakes = [float(x) * equity for x in f]
    items = []
    for c, s in zip(act, stakes):
        depth = c.q.depth_shares * float(c.price) if (c.order_kind == "taker" and c.q.depth_shares > 0) else 0.0
        items.append((c.outcome.token_id, s, depth))
    if risk is not None:
        stakes = risk.clip(game.match_key, items)
    plans: list[OrderPlan] = []
    for c, s in zip(act, stakes):
        if s <= 0 or not c.price:
            continue
        fee = taker_fee_per_share(float(c.price), fee_rate) if c.order_kind == "taker" else 0.0
        unit = float(c.price) + fee
        size = float(np.floor(s / unit * 100) / 100)
        if size < max(c.q.min_size, 1.0):
            continue
        plans.append(OrderPlan(
            match_key=game.match_key, kickoff_utc=game.kickoff_utc or pd.Timestamp.now(tz="UTC"),
            market_id=c.market.market_id, condition_id=c.market.condition_id, token_id=c.outcome.token_id,
            market_type=c.family, label=c.outcome.selection.label or c.outcome.label, price=float(c.price),
            size=size, p_model=c.p, edge=float(c.edge or 0), post_only=(c.order_kind == "maker"), league=league,
            fee_per_share=fee, extra={"question": c.market.question, "neg_risk": c.market.neg_risk,
                                      # 纸面成交按成交记录判定时用（A4）：同一市场的另一个代币、下单价位上排在前面的买量
                                      "complement_token": c.complement_token, "queue_ahead": c.queue_ahead},
            p_book=c.p_book, pricing=getattr(fc, "pricing", "")))
    return plans
