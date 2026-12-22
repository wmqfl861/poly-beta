"""纸面成交判定（T6；v1.2 起默认按公开成交记录判定，A4）。

- 吃单：下单即成交（股数不超过当时卖单深度），由执行器在下单时处理。
- 挂单（买单，价格 X），规则 trade（默认，`betting.paper_fill_rule: trade`），窗口 [下单, 窗口终点]：
  1. 当前订单簿的卖一 ≤ X：卖方已经愿意按 X 或更低成交 → 成交，股数不超过 X 及以下的卖单深度（v1.2）；
  2. 本代币有成交价 < X 的成交，或同一市场另一个代币有成交价 > 1 − X 的成交 → 这些成交量算我们的；
  3. 本代币成交价正好等于 X 的成交：累计股数超过“下单时排在我们前面的买量”（queue_ahead）的部分算我们的；
  4. 成交股数不超过上面这些成交量之和，也不超过挂单股数（可以是部分成交）；
  5. 成交记录取到了、以上都没有 → 未成交；成交记录取不到 → 待定（敞口按全额，下次再判）。
  判定不用 side 字段（它是主动方还是该用户的方向没有核实）。
- 规则 through / touch（v1.1，旧订单）：价格历史在窗口内严格低于 X（through）或 ≤ X（touch）→ 成交；
  价格历史已覆盖窗口终点（或已过终点 2 小时）仍未满足 → 未成交；否则待定。
  价格历史是中间价，买盘撤走也会把它拉低，所以会有“窗口内一笔成交都没有却判成交”的假成交（审核 P04）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

FILLED, UNFILLED, PENDING, PARTIAL = "filled", "unfilled", "pending", "partial"
PRICE_EPS = 1e-6     # 成交价是浮点数（如 0.0599999988），按价位比较时留一点容差


def paper_fill_status(price: float, created: pd.Timestamp, window_end: pd.Timestamp, *,
                      best_ask: float | None = None, hist: pd.DataFrame | None = None,
                      rule: str = "through", now: pd.Timestamp | None = None) -> str:
    now = now or pd.Timestamp.now(tz="UTC")
    if best_ask is not None and best_ask <= price + 1e-9:
        return FILLED
    if hist is None or "time" not in hist.columns or "price" not in hist.columns:
        return PENDING
    win = hist[(hist["time"] >= created) & (hist["time"] <= window_end)]
    if len(win):
        hit = (win["price"] < price - 1e-9).any() if rule == "through" else (win["price"] <= price + 1e-9).any()
        if hit:
            return FILLED
    covered = (len(hist) > 0 and hist["time"].max() >= window_end) or now >= window_end + pd.Timedelta(hours=2)
    return UNFILLED if covered else PENDING


@dataclass
class TradeFill:
    status: str          # filled / partial / unfilled / pending
    shares: float        # 判定成交的股数（≤ 挂单股数）
    detail: str = ""


def trade_fill_status(price: float, size: float, created: pd.Timestamp, window_end: pd.Timestamp, *,
                      token_id: str, trades: pd.DataFrame | None, complement_token: str | None = None,
                      queue_ahead: float | None = None, best_ask: float | None = None,
                      ask_depth: float | None = None, now: pd.Timestamp | None = None) -> TradeFill:
    """按公开成交记录判定一笔纸面买单（规则 trade）。

    返回 filled（全部成交）/ partial（部分成交，窗口已结束才是最终结果）/ unfilled（窗口已结束、没有成交）/
    pending（成交记录取不到；或窗口还没结束、暂时没有足够的成交）。queue_ahead 未知时按“排在最后”处理：
    正好等于挂单价的成交都不算我们的（偏保守）。
    卖一 ≤ 挂单价时，能成交的股数不超过当时挂单价及以下的卖单深度 ask_depth（不知道深度时按全部成交，和 v1.1 一样）。
    """
    now = now or pd.Timestamp.now(tz="UTC")
    size = float(size)
    book_vol = 0.0
    if best_ask is not None and best_ask <= price + 1e-9:
        book_vol = size if ask_depth is None else max(0.0, float(ask_depth))
        if book_vol >= size - 1e-9:
            return TradeFill(FILLED, size, "卖一 ≤ 挂单价，深度够")
    if trades is None or not {"time", "token_id", "price", "size"} <= set(trades.columns):
        return TradeFill(PENDING, 0.0, "成交记录取不到")
    win = trades[(trades["time"] >= created) & (trades["time"] <= window_end)]
    own = win[win["token_id"].astype(str) == str(token_id)]
    below = float(own.loc[own["price"] < price - PRICE_EPS, "size"].sum())
    at = float(own.loc[(own["price"] - price).abs() <= PRICE_EPS, "size"].sum())
    q = math.inf if queue_ahead is None or pd.isna(queue_ahead) else max(0.0, float(queue_ahead))
    from_queue = max(0.0, at - q) if math.isfinite(q) else 0.0
    comp = 0.0
    if complement_token:
        other = win[win["token_id"].astype(str) == str(complement_token)]
        comp = float(other.loc[other["price"] > 1.0 - price + PRICE_EPS, "size"].sum())
    shares = round(min(size, book_vol + below + from_queue + comp), 6)
    detail = (f"订单簿卖单 {book_vol:g} 股、低于挂单价 {below:g} 股、挂单价上排队之后 {from_queue:g} 股、"
              f"另一代币高于 1−X {comp:g} 股")
    if shares >= size - 1e-9:
        return TradeFill(FILLED, size, detail)
    ended = now >= window_end
    if shares > 0:
        return TradeFill(PARTIAL, shares, detail)
    return TradeFill(UNFILLED if ended else PENDING, 0.0, detail)
