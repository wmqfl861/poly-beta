"""比分矩阵与五类盘口定价。

所有盘口都由同一张比分矩阵 P[i, j]（主队 i 球、客队 j 球）求和得到：
胜平负、让球（Polymarket 半球线 + 亚洲盘整数/四分之一线）、全场总进球大小、
全场单队大小、双方是否都进球。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import poisson

DEFAULT_MAX_GOALS = 10


def dc_tau_matrix(lam: float, mu: float, rho: float, n: int) -> np.ndarray:
    """Dixon-Coles 低比分修正因子 τ，形状 (n+1, n+1)。"""
    tau = np.ones((n + 1, n + 1))
    tau[0, 0] = 1.0 - lam * mu * rho
    tau[0, 1] = 1.0 + lam * rho
    tau[1, 0] = 1.0 + mu * rho
    tau[1, 1] = 1.0 - rho
    return np.clip(tau, 1e-10, None)


def score_matrix(lam: float, mu: float, rho: float = 0.0, max_goals: int = DEFAULT_MAX_GOALS) -> np.ndarray:
    """Dixon-Coles 比分概率矩阵，已归一化。"""
    if lam <= 0 or mu <= 0:
        raise ValueError(f"expected goals must be positive, got {lam}, {mu}")
    goals = np.arange(max_goals + 1)
    ph = poisson.pmf(goals, lam)
    pa = poisson.pmf(goals, mu)
    mat = np.outer(ph, pa) * dc_tau_matrix(lam, mu, rho, max_goals)
    return mat / mat.sum()


def _is_half_line(line: float) -> bool:
    return abs((line * 2) % 2 - 1) < 1e-9  # x.5


def _is_quarter_line(line: float) -> bool:
    frac = abs(line * 4) % 2
    return abs(frac - 1) < 1e-9  # x.25 / x.75


@dataclass
class OutcomeSplit:
    """一个盘口在全部比分上的 赢/走/输 概率。"""

    win: float
    push: float
    lose: float


class MarketPricer:
    """从比分矩阵计算各类盘口概率。"""

    def __init__(self, matrix: np.ndarray):
        mat = np.asarray(matrix, dtype=float)
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
            raise ValueError("score matrix must be square")
        s = mat.sum()
        if s <= 0:
            raise ValueError("score matrix has no mass")
        self.P = mat / s
        n = mat.shape[0]
        self.i = np.arange(n)[:, None]
        self.j = np.arange(n)[None, :]
        self._margin = self.i - self.j  # 主队净胜球
        self._total = self.i + self.j

    # ---------- 胜平负 ----------
    @property
    def home_win(self) -> float:
        return float(self.P[self._margin > 0].sum())

    @property
    def draw(self) -> float:
        return float(self.P[self._margin == 0].sum())

    @property
    def away_win(self) -> float:
        return float(self.P[self._margin < 0].sum())

    # ---------- 期望进球 ----------
    @property
    def exp_home_goals(self) -> float:
        return float((self.P * self.i).sum())

    @property
    def exp_away_goals(self) -> float:
        return float((self.P * self.j).sum())

    # ---------- 双方进球 ----------
    @property
    def btts_yes(self) -> float:
        return float(self.P[1:, 1:].sum())

    # ---------- 大小球 ----------
    def _split(self, values: np.ndarray, line: float) -> OutcomeSplit:
        win = float(self.P[values > line + 1e-9].sum())
        push = float(self.P[np.abs(values - line) < 1e-9].sum())
        return OutcomeSplit(win=win, push=push, lose=max(0.0, 1.0 - win - push))

    def total_over(self, line: float) -> float:
        """全场总进球 > line 的概率（半球线时就是"大"赢的概率）。"""
        return self._split(self._total, line).win

    def total_over_fair(self, line: float) -> float:
        """亚洲大小球"大"的公平价（= 1/公平赔率 = 赢 /（赢 + 输），走盘不计；四分之一线拆成两半）。

        半球线时等于 total_over(line)。用来把任意盘口线（2.75、3.0 ……）的去水价格变成拟合目标。
        """
        if _is_quarter_line(line):
            a, b = self._split(self._total, line - 0.25), self._split(self._total, line + 0.25)
            w, lo = a.win + b.win, a.lose + b.lose
        else:
            sp = self._split(self._total, line)
            w, lo = sp.win, sp.lose
        return float(w / (w + lo)) if w + lo > 0 else 0.5

    def total_under(self, line: float) -> float:
        return float(self.P[self._total < line - 1e-9].sum())

    def team_over(self, side: str, line: float) -> float:
        goals = self.i + 0 * self.j if side == "home" else self.j + 0 * self.i
        return self._split(goals, line).win

    def team_under(self, side: str, line: float) -> float:
        goals = self.i + 0 * self.j if side == "home" else self.j + 0 * self.i
        return float(self.P[goals < line - 1e-9].sum())

    # ---------- 让球 ----------
    def margin_for(self, side: str) -> np.ndarray:
        return self._margin if side == "home" else -self._margin

    def spread_cover(self, side: str, line: float) -> float:
        """Polymarket 二元让球：该队 (净胜球 + line) > 0 的概率。

        "Spread: X (-1.5)" → spread_cover(X, -1.5) = P(X 净胜 ≥ 2)。
        对整数线，走盘部分不计入（二元合约没有走盘，调用方应避免整数线）。
        """
        return self._split(self.margin_for(side) + line, 0.0).win

    def handicap_split(self, side: str, line: float) -> OutcomeSplit:
        return self._split(self.margin_for(side) + line, 0.0)

    def asian_handicap_ev(self, side: str, line: float, odds: float) -> float:
        """亚洲让球盘每 1 元投注的期望回报（含走盘、四分之一线半赢半输）。"""
        if _is_quarter_line(line):
            return 0.5 * self.asian_handicap_ev(side, line - 0.25, odds) + 0.5 * self.asian_handicap_ev(
                side, line + 0.25, odds
            )
        sp = self.handicap_split(side, line)
        return sp.win * (odds - 1.0) - sp.lose

    def asian_total_ev(self, over: bool, line: float, odds: float) -> float:
        """亚洲大小球每 1 元的期望回报。"""
        if _is_quarter_line(line):
            return 0.5 * self.asian_total_ev(over, line - 0.25, odds) + 0.5 * self.asian_total_ev(over, line + 0.25, odds)
        sp = self._split(self._total, line)
        if over:
            return sp.win * (odds - 1.0) - sp.lose
        return sp.lose * (odds - 1.0) - sp.win

    def fair_ah_odds(self, side: str, line: float) -> float:
        """使亚盘期望回报为 0 的公平赔率。"""
        lo, hi = 1.0001, 1000.0
        if self.asian_handicap_ev(side, line, hi) < 0:
            return math.inf
        for _ in range(100):
            mid = (lo + hi) / 2
            if self.asian_handicap_ev(side, line, mid) > 0:
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2

    # ---------- 汇总 ----------
    def summary(
        self,
        total_lines=(0.5, 1.5, 2.5, 3.5, 4.5),
        team_lines=(0.5, 1.5, 2.5),
        spread_lines=(1.5, 2.5),
    ) -> dict:
        out = {
            "1x2": {"home": self.home_win, "draw": self.draw, "away": self.away_win},
            "xg": {"home": self.exp_home_goals, "away": self.exp_away_goals},
            "btts_yes": self.btts_yes,
            "totals": {line: self.total_over(line) for line in total_lines},
            "team_totals": {
                side: {line: self.team_over(side, line) for line in team_lines} for side in ("home", "away")
            },
            "spreads": {
                side: {-line: self.spread_cover(side, -line) for line in spread_lines} for side in ("home", "away")
            },
        }
        return out

    def most_likely_scores(self, k: int = 5) -> list[tuple[int, int, float]]:
        flat = np.argsort(self.P, axis=None)[::-1][:k]
        n = self.P.shape[1]
        return [(int(f // n), int(f % n), float(self.P.flat[f])) for f in flat]


def consistency_flags(pm_prices: dict, fee_buffer: float = 0.02) -> list[str]:
    """检查 Polymarket 自身报价是否自相矛盾（不依赖模型）。

    pm_prices 键示例：'btts_yes_ask', 'home_o0.5_bid', 'away_o0.5_bid', 'total_o0.5_ask', ...
    规则：BTTS=是 的概率不可能高于任何一队"进球数大于 0.5"的概率。
    """
    flags = []
    btts_bid = pm_prices.get("btts_yes_bid")
    for side in ("home", "away"):
        ask = pm_prices.get(f"{side}_o0.5_ask")
        if btts_bid is not None and ask is not None and btts_bid > ask + fee_buffer:
            flags.append(
                f"BTTS 是 的买价 {btts_bid:.3f} 高于 {side} 队 O0.5 的卖价 {ask:.3f}：可卖 BTTS 是 / 买 {side} O0.5"
            )
    return flags
