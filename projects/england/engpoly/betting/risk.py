"""风控（T2）：按模式（paper / live）分开计算权益、回撤和敞口。

上限（都按本模式权益的比例）：单代币累计 max_bet_frac、单场 max_match_frac、单日新下单 max_day_frac、
所有未结算订单 max_open_frac；吃单不超过价位深度的 max_book_share；回撤达到 drawdown_stop 熔断。
live 另外受钱包余额限制：新下单总额 ≤ 余额 − 挂单占用。
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from engpoly.betting import ledger
from engpoly.storage import DB, utcnow

log = logging.getLogger(__name__)


@dataclass
class RiskState:
    mode: str
    bankroll: float
    equity: float
    peak: float
    open_exposure: float
    today_exposure: float
    halted: bool
    reason: str = ""
    cash: float | None = None


class RiskManager:
    def __init__(self, db: DB, cfg: dict, mode: str = "paper", wallet_balance: float | None = None):
        self.db = db
        self.cfg = cfg
        self.mode = mode
        self.wallet_balance = wallet_balance
        self._df: pd.DataFrame | None = None
        self._allocated = 0.0

    # ------------------------------------------------------------ 数据
    def orders(self) -> pd.DataFrame:
        if self._df is None:
            self._df = ledger.load_orders(self.db, self.mode)
        return self._df

    def refresh(self) -> None:
        """重新读订单。刚下的单已经写进数据库、计入挂单占用，所以本轮已分配的现金额度清零，避免重复扣。"""
        self._df = None
        self._allocated = 0.0

    def bankroll(self) -> float:
        if self.mode == "live" and self.cfg.get("live_bankroll") is not None:
            return float(self.cfg["live_bankroll"])
        return float(self.cfg.get("bankroll", 1000))

    def state(self) -> RiskState:
        bankroll = self.bankroll()
        df = self.orders()
        equity = peak = bankroll
        if not df.empty:
            settled = df[df["pnl"].notna()].sort_values("settled_utc")
            if len(settled):
                cum = bankroll + settled["pnl"].astype(float).cumsum()
                equity = float(cum.iloc[-1])
                peak = float(max(bankroll, cum.max()))
        dd = (peak - equity) / peak if peak > 0 else 0.0
        halted = dd >= float(self.cfg.get("drawdown_stop", 0.2))
        cash = None
        if self.mode == "live" and self.wallet_balance is not None:
            unsettled = df[df["settled_utc"].isna()] if not df.empty else df
            reserved = float(ledger.resting(unsettled)["exposure"].sum()) if not unsettled.empty else 0.0
            held = float(unsettled["exposure"].sum()) - reserved if not unsettled.empty else 0.0
            # live 资金 = min(配置资金 + 已实现盈亏, 钱包现金 + 未结算持仓成本)；比例上限都按它算。
            # 钱包现金不含已买入持仓的成本，所以加回；已结算未赎回的奖金不在里面，请及时赎回。
            equity = min(equity, float(self.wallet_balance) + max(held, 0.0))
            cash = max(0.0, float(self.wallet_balance) - reserved)
        return RiskState(self.mode, bankroll, equity, peak, ledger.open_exposure(df),
                         ledger.day_exposure(df, utcnow().strftime("%Y-%m-%d")), halted,
                         f"回撤 {dd:.1%} 达到熔断线" if halted else "", cash)

    # ------------------------------------------------------------ 截断
    def clip(self, match_key: str, items: list[tuple[str, float, float]]) -> list[float]:
        """items = [(token_id, 想下的金额, 吃单可用深度金额；挂单填 0)] → 实际金额。"""
        st = self.state()
        if st.halted:
            log.warning("风控熔断（%s）：%s", self.mode, st.reason)
            return [0.0] * len(items)
        df = self.orders()
        eq = st.equity
        c = self.cfg
        room_match = float(c.get("max_match_frac", 0.03)) * eq - ledger.match_exposure(df, match_key)
        room_day = float(c.get("max_day_frac", 0.10)) * eq - st.today_exposure
        room_open = float(c.get("max_open_frac", 0.25)) * eq - st.open_exposure
        room_cash = (st.cash * 0.95 - self._allocated) if st.cash is not None else float("inf")
        share = float(c.get("max_book_share", 0.3))
        min_usd = float(c.get("min_order_usd", 2))
        out = []
        for token_id, usd, depth in items:
            room_token = float(c.get("max_bet_frac", 0.02)) * eq - ledger.token_exposure(df, match_key, token_id)
            s = min(float(usd), room_token, room_match, room_day, room_open, room_cash)
            if depth > 0:
                s = min(s, share * depth)
            s = s if s >= min_usd else 0.0
            s = round(max(s, 0.0), 2)
            room_match -= s
            room_day -= s
            room_open -= s
            room_cash -= s
            self._allocated += s
            out.append(s)
        return out
