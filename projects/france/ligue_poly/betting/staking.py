"""期望收益、凯利、同场组合凯利与风控。

Polymarket 合约：买入价 a（0–1），结算时赢得 1 USDC/份。
吃单手续费（每份）= rate × (a(1-a))^exponent（体育当前 rate=0.05, exponent=1），挂单不收费。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize


@dataclass
class RiskConfig:
    bankroll: float = 1000.0
    kelly_mult: float = 0.25
    max_bet_frac: float = 0.02
    max_match_frac: float = 0.04
    max_day_frac: float = 0.10
    min_edge: float = 0.03
    min_ev: float = 0.05
    shrink: float = 0.6
    max_spread: float = 0.04
    max_slippage: float = 0.02
    # 只下"模型自己算出的概率"在 [min_prob, max_prob] 之间的注（例如 0.35–0.65 = 我方赔率 1.54–2.86）；
    # 低赔率高概率、高赔率低概率的注一律不下。0 / 1 = 不限制
    min_prob: float = 0.0
    max_prob: float = 1.0
    # 以下三项是"策略开关"，默认都不生效（信号与以前逐项相同）。被它们拦下的份额 accepted=False，但照常定价、入库，
    # 并标为影子（shadow）记进账本，供前向比较（审计 P2-2、P2-3、P2-4）：
    # markets_allow：只推荐这些盘口，如 ("total:2.5", "btts")；None = 不限制
    markets_allow: tuple | None = None
    # max_edge：优势（折扣后概率 − 含费价）超过它就不下（"好得不像真的"）；None = 不启用。只用我方概率与 Polymarket 价格
    max_edge: float | None = None
    # flag_policy：与博彩参考差距过大（flag）的份额怎么办："none"（默认，只标注）/"skip"/"half"，或按联赛的字典。
    # 非 none 时博彩赔率会影响下注决策（硬约束 1），报告顶部写明"本次信号受博彩参考影响"
    flag_policy: object = "none"


MARKET_KINDS = ("1x2", "spread", "total", "team_total", "btts")
FLAG_POLICIES = ("none", "skip", "half")


def tier_of(kind: str, selection: dict) -> str:
    """盘口分层（审计 P2-2）：A = 大小 2.5、双方进球；B = 其它线的大小球、胜平负；C = 单队大小、让球。"""
    if kind == "btts" or (kind == "total" and abs(float((selection or {}).get("line", 0)) - 2.5) < 1e-9):
        return "A"
    if kind in ("total", "1x2"):
        return "B"
    return "C" if kind in ("team_total", "spread") else "-"


def parse_markets_allow(v) -> tuple | None:
    """配置 risk.markets_allow → ((kind, line 或 None), ...)。写法："total:2.5"、"btts"、"1x2"、"team_total:1.5"、
    "spread:1.5"（让球按线的绝对值）。None = 不限制；空列表 = 什么都不推荐。认不出的项丢弃并告警。"""
    import logging

    if v is None:
        return None
    items = v if isinstance(v, (list, tuple)) else [v]
    out = []
    for it in items:
        pairs = list(it.items()) if isinstance(it, dict) else [str(it).partition(":")[::2]]
        for kind, line in pairs:
            kind = str(kind).strip().lower()
            try:
                ln = None if line in (None, "") else float(line)
            except (TypeError, ValueError):
                ln = float("nan")
            if kind not in MARKET_KINDS or (ln is not None and not math.isfinite(ln)):
                logging.getLogger(__name__).warning("risk.markets_allow 里认不出的项 %r，忽略", it)
                continue
            out.append((kind, ln))
    return tuple(out)


def market_allowed(kind: str, selection: dict, allow: tuple | None) -> bool:
    if allow is None:
        return True
    line = (selection or {}).get("line")
    for k, ln in allow:
        if k != kind:
            continue
        if ln is None or (line is not None and abs(abs(float(line)) - abs(ln)) < 1e-9):
            return True
    return False


def parse_flag_policy(v) -> object:
    """"none" / "skip" / "half" 或 {联赛: 其中之一}。写错的值按 "none"（不让博彩赔率意外进入决策）并告警。"""
    import logging

    def one(x):
        s = str(x or "none").strip().lower()
        if s not in FLAG_POLICIES:
            logging.getLogger(__name__).warning("risk.flag_policy 的值 %r 不认识，按 none（只标注、不改变信号）", x)
            return "none"
        return s

    if isinstance(v, dict):
        return {str(k): one(x) for k, x in v.items()}
    return one(v)


def flag_policy_for(policy, league: str | None) -> str:
    if isinstance(policy, dict):
        return policy.get(league or "", "none")
    return policy if policy in FLAG_POLICIES else "none"


def bookmaker_influenced(policy) -> bool:
    """flag_policy 是否会让博彩参考影响下注决策（报告顶部的提示与 last_scan.json["risk_policy"] 用）。"""
    vals = policy.values() if isinstance(policy, dict) else [policy]
    return any(v in ("skip", "half") for v in vals)


def taker_fee_per_share(price: float, rate: float = 0.05, exponent: float = 1.0) -> float:
    p = min(max(price, 0.0), 1.0)
    return rate * (p * (1 - p)) ** exponent


def effective_price(price: float, rate: float = 0.05, exponent: float = 1.0, maker: bool = False) -> float:
    return price if maker else price + taker_fee_per_share(price, rate, exponent)


def shrink_prob(p_model: float, p_market: float | None, s: float) -> float:
    """模型误差折扣：把模型概率向市场中间价拉回。"""
    if p_market is None or not math.isfinite(p_market):
        return p_model
    return p_market + s * (p_model - p_market)


def kelly_binary(p: float, a_eff: float) -> float:
    """二元合约（花 a_eff 买一份、赢得 1）的凯利比例。"""
    if a_eff <= 0 or a_eff >= 1:
        return 0.0
    return max(0.0, (p - a_eff) / (1 - a_eff))


def walk_book(asks: list[tuple[float, float]], usdc: float) -> dict:
    """按卖单从优到劣逐档吃单，返回平均价、份数、最差价、实际花费。asks: [(price, size_shares)] 最优在前。"""
    remaining = usdc
    shares = 0.0
    cost = 0.0
    worst = None
    for price, size in asks:
        if remaining <= 1e-9:
            break
        level_cost = price * size
        take = min(remaining, level_cost)
        shares += take / price
        cost += take
        remaining -= take
        worst = price
    avg = cost / shares if shares > 0 else float("nan")
    return {"avg_price": avg, "shares": shares, "cost": cost, "worst_price": worst, "filled": remaining <= 1e-6}


def max_usdc_within_slippage(asks: list[tuple[float, float]], max_slip: float) -> float:
    """在平均成交价不超过 最优价+max_slip 的前提下最多能买多少 USDC。"""
    if not asks:
        return 0.0
    best = asks[0][0]
    cost = shares = 0.0
    for price, size in asks:
        # 加上这一整档后的平均价
        new_cost, new_shares = cost + price * size, shares + size
        if new_cost / new_shares <= best + max_slip:
            cost, shares = new_cost, new_shares
            continue
        # 只吃这一档的一部分，使平均价恰好等于 best+max_slip
        target = best + max_slip
        if price > target:
            x = (target * shares - cost) / (price - target)  # 份数
            if x > 0:
                cost += price * x
        break
    return cost


def max_usdc_at_avg(asks: list[tuple[float, float]], target: float) -> float:
    """逐档吃单、平均成交价不超过 target 时最多能花多少 USDC（max_usdc_within_slippage 的一般形式）。"""
    cost = shares = 0.0
    for price, size in asks:
        if price <= target + 1e-12:
            cost, shares = cost + price * size, shares + size
            continue
        x = (target * shares - cost) / (price - target)  # 这一档只吃 x 份，使平均价恰好等于 target
        if x > 0:
            cost += price * x
        break
    return cost


def max_avg_price_keeping_edge(p_used: float, min_edge: float, min_ev: float, rate: float = 0.05,
                               exponent: float = 1.0) -> float:
    """平均成交价的上限：含手续费后仍满足 优势 ≥ min_edge 且 EV ≥ min_ev（含费价随成交价单调上升，二分）。"""
    cap = min(p_used - min_edge, p_used / (1 + min_ev))
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if effective_price(mid, rate, exponent) <= cap:
            lo = mid
        else:
            hi = mid
    return lo


def deep_fill_usdc(asks: list[tuple[float, float]], p_used: float, risk: "RiskConfig", rate: float = 0.05,
                   exponent: float = 1.0) -> float:
    """在逐档累计均价（含费）仍满足优势与 EV 门槛的前提下最多能吃多少 USDC（审计 P1-10 后半）。"""
    if not asks:
        return 0.0
    target = max_avg_price_keeping_edge(p_used, risk.min_edge, risk.min_ev, rate, exponent)
    return max_usdc_at_avg(asks, target - 1e-9) if target >= asks[0][0] else 0.0


def win_mask(n: int, kind: str, **sel) -> np.ndarray:
    """在 (n x n) 比分网格上，合约兑付 1 USDC 的比分区域。

    kind:
      '1x2'        sel: result ∈ {'home','draw','away'}
      'spread'     sel: side ∈ {'home','away'}, line（如 -1.5，指该队让 1.5）
      'total'      sel: direction ∈ {'over','under'}, line
      'team_total' sel: side, direction, line
      'btts'       sel: answer ∈ {'yes','no'}
    sel 可带 negate=True（买 No 份额）。
    """
    i = np.arange(n)[:, None]
    j = np.arange(n)[None, :]
    margin = i - j
    if kind == "1x2":
        r = sel["result"]
        m = margin > 0 if r == "home" else (margin == 0 if r == "draw" else margin < 0)
    elif kind == "spread":
        mg = margin if sel["side"] == "home" else -margin
        m = (mg + sel["line"]) > 1e-9
    elif kind == "total":
        tot = i + j
        m = tot > sel["line"] + 1e-9 if sel["direction"] == "over" else tot < sel["line"] - 1e-9
    elif kind == "team_total":
        goals = (i + 0 * j) if sel["side"] == "home" else (j + 0 * i)
        m = goals > sel["line"] + 1e-9 if sel["direction"] == "over" else goals < sel["line"] - 1e-9
    elif kind == "btts":
        m = (i >= 1) & (j >= 1)
        if sel.get("answer", "yes") == "no":
            m = ~m
    else:
        raise ValueError(f"unknown contract kind {kind}")
    m = np.broadcast_to(m, (n, n)).copy()
    if sel.get("negate"):
        m = ~m
    return m


@dataclass
class Candidate:
    match_key: str
    label: str
    token_id: str
    mask: np.ndarray = field(repr=False)
    p_model: float
    best_bid: float | None
    best_ask: float | None
    tick: float = 0.01
    min_size: float = 5.0
    fee_rate: float = 0.05
    fee_exponent: float = 1.0
    asks: list = field(default_factory=list, repr=False)
    # 计算结果
    p_used: float = float("nan")
    a_eff: float = float("nan")
    ev: float = float("nan")
    edge: float = float("nan")
    liquidity_usdc: float = 0.0
    stake: float = 0.0
    shares: float = 0.0
    limit_price: float | None = None
    maker_price: float | None = None
    accepted: bool = False
    reason: str = ""
    kind: str = ""  # 盘口类型与选项（赛后结算、算 CLV 用）
    selection: dict = field(default_factory=dict)
    p_ref: float | None = None  # 博彩参考（Pinnacle 反推）概率：只作对照，不参与计算
    flag: bool = False  # 模型与参考差距过大（特别标注，不拦截）
    day_scale: float = 1.0  # 单日限额对该注所在开球日的缩放系数（1.0 = 未缩放）
    # 有没有和博彩参考对照过："ok" / "missing"（没有参考价：flag 恒为 False，不代表没有分歧）
    ref_status: str = "missing"
    # 影子：通过了模型的全部筛选（概率区间、价差、优势、EV、深度、定额），只因策略开关（白名单 / max_edge /
    # flag_policy=skip）不推荐；照常入库、记账（账本的"影子组"）。shadow_stake = 单独定额时的假想金额（不计单日上限）
    shadow: bool = False
    shadow_stake: float = 0.0

    @property
    def tier(self) -> str:
        return tier_of(self.kind, self.selection)

    def as_dict(self) -> dict:
        return {
            "match": self.match_key,
            "market": self.label,
            "token_id": self.token_id,
            "p_model": round(self.p_model, 4),
            "p_used": round(self.p_used, 4) if math.isfinite(self.p_used) else None,
            "best_bid": self.best_bid,
            "best_ask": self.best_ask,
            "eff_price": round(self.a_eff, 4) if math.isfinite(self.a_eff) else None,
            "ev": round(self.ev, 4) if math.isfinite(self.ev) else None,
            "edge": round(self.edge, 4) if math.isfinite(self.edge) else None,
            "stake_usdc": round(self.stake, 2),
            "shares": round(self.shares, 2),
            "taker_limit": self.limit_price,
            "maker_price": self.maker_price,
            "accepted": self.accepted,
            "reason": self.reason,
            "outcome": {"kind": self.kind, "selection": self.selection},
            "p_ref": round(self.p_ref, 4) if self.p_ref is not None else None,
            "divergence": round(self.p_model - self.p_ref, 4) if self.p_ref is not None else None,
            "flag": bool(self.flag),
            "day_scale": round(self.day_scale, 4),
            "ref_status": self.ref_status,
            "tier": self.tier,
            "shadow": bool(self.shadow),
            "shadow_stake": round(self.shadow_stake, 2),
        }


def _round_up(x: float, tick: float) -> float:
    return round(math.ceil(x / tick - 1e-9) * tick, 6)


def _round_down(x: float, tick: float) -> float:
    return round(math.floor(x / tick + 1e-9) * tick, 6)


def evaluate_candidate(c: Candidate, risk: RiskConfig) -> Candidate:
    """单个合约：价差/深度检查、模型折扣、手续费后的 EV 与优势。"""
    if c.best_ask is None or not c.asks:
        c.reason = "无卖单"
        return c
    mid = (c.best_ask + c.best_bid) / 2 if c.best_bid is not None else c.best_ask
    spread = c.best_ask - c.best_bid if c.best_bid is not None else 1.0
    c.p_used = shrink_prob(c.p_model, mid, risk.shrink)
    c.a_eff = effective_price(c.best_ask, c.fee_rate, c.fee_exponent)
    c.ev = c.p_used / c.a_eff - 1
    c.edge = c.p_used - c.a_eff
    c.liquidity_usdc = max_usdc_within_slippage(c.asks, risk.max_slippage)
    # 挂单建议价：公平价减去优势阈值，且不高于最优卖价减一个 tick
    maker = _round_down(c.p_used - risk.min_edge, c.tick)
    if c.best_ask is not None:
        maker = min(maker, _round_down(c.best_ask - c.tick, c.tick))
    c.maker_price = maker if maker > 0 else None
    if not (risk.min_prob - 1e-9 <= c.p_model <= risk.max_prob + 1e-9):
        odds = f"{1 / c.p_model:.2f}" if c.p_model > 0 else "∞"
        c.reason = (f"模型概率 {c.p_model:.0%}（我方赔率 {odds}）不在 {risk.min_prob:.0%}–{risk.max_prob:.0%}，按规则不下")
        return c
    if spread > risk.max_spread:
        c.reason = f"买卖价差 {spread:.3f} 过大"
        return c
    if c.edge < risk.min_edge or c.ev < risk.min_ev:
        c.reason = f"优势不足（edge {c.edge:+.3f}，EV {c.ev:+.1%}）"
        return c
    if c.liquidity_usdc < c.min_size * c.best_ask:
        c.reason = "深度不足"
        return c
    c.accepted = True
    c.reason = "通过"
    return c


def portfolio_kelly(P: np.ndarray, masks: list[np.ndarray], a_effs: list[float], cap_total: float = 0.95) -> np.ndarray:
    """同场多注的组合凯利：max Σ P(i,j) ln(1 + Σ_k f_k r_k(i,j))。返回完整凯利比例。"""
    K = len(masks)
    if K == 0:
        return np.zeros(0)
    p = P.ravel()
    keep = p > 1e-12
    p = p[keep]
    R = np.stack([np.where(m.ravel()[keep], 1.0 / a - 1.0, -1.0) for m, a in zip(masks, a_effs)], axis=1)

    def obj(f):
        wealth = 1.0 + R @ f
        wealth = np.maximum(wealth, 1e-12)
        val = -(p * np.log(wealth)).sum()
        grad = -(R * (p / wealth)[:, None]).sum(axis=0)
        return val, grad

    x0 = np.array([kelly_binary(float(p[m.ravel()[keep]].sum()), a) for m, a in zip(masks, a_effs)]) * 0.5
    x0 = np.clip(x0, 0, cap_total / max(K, 1))
    cons = [{"type": "ineq", "fun": lambda f: cap_total - f.sum(), "jac": lambda f: -np.ones_like(f)}]
    res = minimize(obj, x0, jac=True, method="SLSQP", bounds=[(0.0, cap_total)] * K, constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-12})
    f = np.clip(res.x, 0, None)
    f[f < 1e-6] = 0.0
    return f


def size_match_bets(P: np.ndarray, cands: list[Candidate], risk: RiskConfig) -> list[Candidate]:
    """对同一场已通过筛选的候选做组合凯利并应用各项上限。"""
    acc = [c for c in cands if c.accepted]
    if not acc:
        return cands
    p_used_matrix = P  # 组合凯利使用模型比分矩阵；单注折扣已体现在筛选里
    # 用折扣后的概率重新加权比分矩阵会破坏一致性，这里改为把有效价格按折扣等价上调：
    # a_adj = a_eff + (p_model - p_used)，使每注的边际优势与 p_used 一致。
    a_adj = [min(0.999, c.a_eff + (c.p_model - c.p_used)) for c in acc]
    f = portfolio_kelly(p_used_matrix, [c.mask for c in acc], a_adj)
    stakes = f * risk.kelly_mult * risk.bankroll
    stakes = np.minimum(stakes, risk.max_bet_frac * risk.bankroll)
    stakes = np.array([min(s, c.liquidity_usdc) for s, c in zip(stakes, acc)])
    total = stakes.sum()
    cap = risk.max_match_frac * risk.bankroll
    if total > cap > 0:
        stakes *= cap / total
    for s, c in zip(stakes, acc):
        if s <= 0:
            c.accepted = False
            c.reason = "组合凯利分配为 0（与同场其他注重叠）"
            continue
        fill = walk_book(c.asks, float(s))
        # 按逐档成交的平均价重新检查优势；不够就吃到"累计均价仍满足门槛"为止（以前只吃最优一档）
        a_avg = effective_price(fill["avg_price"], c.fee_rate, c.fee_exponent)
        if c.p_used - a_avg < risk.min_edge or c.p_used / a_avg - 1 < risk.min_ev:
            deep = deep_fill_usdc(c.asks, c.p_used, risk, c.fee_rate, c.fee_exponent)
            # 候选在卖一价上已通过门槛，所以 deep ≥ 最优一档的金额；万一为 0（数值边界）就退回只吃最优一档
            fill = walk_book(c.asks, float(min(s, deep if deep > 0 else c.asks[0][0] * c.asks[0][1])))
            a_avg = effective_price(fill["avg_price"], c.fee_rate, c.fee_exponent)
        c.stake = float(fill["cost"])
        c.shares = float(fill["shares"])
        c.a_eff = a_avg
        c.ev = c.p_used / a_avg - 1
        c.edge = c.p_used - a_avg
        c.limit_price = _round_up(fill["worst_price"], c.tick) if fill["worst_price"] else None
        if c.shares < c.min_size:
            c.accepted = False
            c.reason = f"份数 {c.shares:.1f} 低于最小下单量 {c.min_size}"
            c.stake = c.shares = 0.0
    return cands


def apply_daily_cap(cands: list[Candidate], risk: RiskConfig, day_of: dict | None = None) -> list[Candidate]:
    """单日上限 max_day_frac × bankroll。

    day_of：match_key → 开球日（巴黎时间，如 "2026-12-12"）。按开球日分组、各组分别缩放（缺开球日的归入 "na" 组）；
    缩放后份数低于最小下单量的注取消，释放出的额度不再二次分配（保持简单、可复现）。
    day_of=None：旧行为——整个扫描窗口（常跨 2–3 个开球日）共用一个上限，也不复核最小下单量（demo、回滚用）。"""
    cap = risk.max_day_frac * risk.bankroll
    groups: dict[str, list[Candidate]] = {}
    for c in cands:
        if c.accepted and c.stake > 0:
            day = "all" if day_of is None else (day_of.get(c.match_key) or "na")
            groups.setdefault(day, []).append(c)
    for acc in groups.values():
        total = sum(c.stake for c in acc)
        if not total > cap > 0:
            continue
        scale = cap / total
        for c in acc:
            c.stake *= scale
            c.shares *= scale
            c.day_scale = scale
            if day_of is not None and c.shares < c.min_size:
                c.accepted = False
                c.reason = f"日限额缩放后低于最小下单量（{c.shares:.1f} 份 < {c.min_size:g}）"
                c.stake = c.shares = 0.0
    return cands
