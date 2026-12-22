"""从比分矩阵给五类盘口定价。

每个可交易的结果（Polymarket 的一个代币）用一个 Selection 描述；
`payoff_matrix(sel, n)` 给出每个比分 (i, j) 下每股的回报（1=赢，0=输，0.5=走盘/半赢等），
概率 = sum(M * payoff)，同一张 payoff 矩阵也直接用于联合凯利。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

Side = Literal["home", "away"]


@dataclass(frozen=True)
class Selection:
    kind: str                 # home_win / draw / away_win / not_home_win / not_draw / not_away_win
                              # spread / total_over / total_under / team_over / team_under / btts_yes / btts_no
    side: Side | None = None  # spread、team_over/team_under 用
    line: float | None = None
    label: str = field(default="", compare=False)

    @property
    def family(self) -> str:
        if self.kind in {"home_win", "draw", "away_win", "not_home_win", "not_draw", "not_away_win"}:
            return "moneyline"
        if self.kind == "spread":
            return "spreads"
        if self.kind in {"total_over", "total_under"}:
            return "totals"
        if self.kind in {"team_over", "team_under"}:
            return "team_totals"
        if self.kind in {"btts_yes", "btts_no"}:
            return "both_teams_to_score"
        return "other"


def _grids(n: int) -> tuple[np.ndarray, np.ndarray]:
    i = np.arange(n)[:, None] * np.ones((1, n))
    j = np.ones((n, 1)) * np.arange(n)[None, :]
    return i, j


def _handicap_payoff(margin: np.ndarray, line: float) -> np.ndarray:
    """亚洲让球：margin = 本方进球 − 对方进球，line = 本方让/受让的球数（−1.5 表示让 1.5）。

    半球线：赢 1 / 输 0；整数线：走盘 0.5（Polymarket 二元市场按 50/50 结算时也等价）；
    四分之一线：拆成两条相邻线各半注。这里返回“每股回报”，对 1 元成本的二元代币就是结算价。
    """
    frac = round((line * 4) % 4) / 4  # 0, 0.25, 0.5, 0.75
    if abs(frac - 0.25) < 1e-9 or abs(frac - 0.75) < 1e-9:
        lo, hi = line - 0.25, line + 0.25
        return 0.5 * _handicap_payoff(margin, lo) + 0.5 * _handicap_payoff(margin, hi)
    adj = margin + line
    out = np.where(adj > 1e-9, 1.0, 0.0)
    out = np.where(np.abs(adj) <= 1e-9, 0.5, out)
    return out


def _over_payoff(total: np.ndarray, line: float) -> np.ndarray:
    frac = round((line * 4) % 4) / 4
    if abs(frac - 0.25) < 1e-9 or abs(frac - 0.75) < 1e-9:
        return 0.5 * _over_payoff(total, line - 0.25) + 0.5 * _over_payoff(total, line + 0.25)
    out = np.where(total > line + 1e-9, 1.0, 0.0)
    out = np.where(np.abs(total - line) <= 1e-9, 0.5, out)
    return out


def payoff_matrix(sel: Selection, n: int) -> np.ndarray:
    i, j = _grids(n)
    k = sel.kind
    if k == "home_win":
        return (i > j).astype(float)
    if k == "draw":
        return (i == j).astype(float)
    if k == "away_win":
        return (i < j).astype(float)
    if k == "not_home_win":
        return (i <= j).astype(float)
    if k == "not_draw":
        return (i != j).astype(float)
    if k == "not_away_win":
        return (i >= j).astype(float)
    if k == "spread":
        assert sel.side in ("home", "away") and sel.line is not None
        margin = i - j if sel.side == "home" else j - i
        return _handicap_payoff(margin, float(sel.line))
    if k == "total_over":
        return _over_payoff(i + j, float(sel.line))
    if k == "total_under":
        return 1.0 - _over_payoff(i + j, float(sel.line))
    if k in ("team_over", "team_under"):
        goals = i if sel.side == "home" else j
        over = _over_payoff(goals, float(sel.line))
        return over if k == "team_over" else 1.0 - over
    if k == "btts_yes":
        return ((i >= 1) & (j >= 1)).astype(float)
    if k == "btts_no":
        return 1.0 - ((i >= 1) & (j >= 1)).astype(float)
    raise ValueError(f"未知的选择类型：{k}")


def prob(m: np.ndarray, sel: Selection) -> float:
    """选择的“期望结算价”（半球线即赢的概率）。"""
    return float((m * payoff_matrix(sel, m.shape[0])).sum())


def _is_quarter(line: float) -> bool:
    frac = round((line * 4) % 4) / 4
    return abs(frac - 0.25) < 1e-9 or abs(frac - 0.75) < 1e-9


def win_push_lose(m: np.ndarray, sel: Selection) -> tuple[float, float, float]:
    """整数线或半球线的赢 / 走 / 输概率（四分之一线请用 asian_expected_return）。"""
    if sel.line is not None and _is_quarter(float(sel.line)):
        raise ValueError("四分之一线请用 asian_expected_return")
    pay = payoff_matrix(sel, m.shape[0])
    win = float((m * (pay >= 1 - 1e-9)).sum())
    lose = float((m * (pay <= 1e-9)).sum())
    return win, 1.0 - win - lose, lose


def asian_expected_return(m: np.ndarray, sel: Selection, decimal_odds: float) -> float:
    """庄家亚洲盘（让球 / 大小球）每 1 元本金的期望净收益，正确处理走盘与四分之一盘。"""
    line = float(sel.line)
    if _is_quarter(line):
        lo = Selection(sel.kind, sel.side, line - 0.25)
        hi = Selection(sel.kind, sel.side, line + 0.25)
        return 0.5 * asian_expected_return(m, lo, decimal_odds) + 0.5 * asian_expected_return(m, hi, decimal_odds)
    win, push, lose = win_push_lose(m, sel)
    return win * (decimal_odds - 1.0) - lose


# ---- 常用汇总 ----
def one_x_two(m: np.ndarray) -> tuple[float, float, float]:
    return (
        prob(m, Selection("home_win")),
        prob(m, Selection("draw")),
        prob(m, Selection("away_win")),
    )


def summary(m: np.ndarray, totals=(0.5, 1.5, 2.5, 3.5, 4.5), spreads=(-1.5, -2.5), team_lines=(0.5, 1.5, 2.5)) -> dict[str, float]:
    h, d, a = one_x_two(m)
    out = {"home": h, "draw": d, "away": a, "btts": prob(m, Selection("btts_yes"))}
    for L in totals:
        out[f"over_{L}"] = prob(m, Selection("total_over", line=L))
    for s in spreads:
        out[f"home_{s}"] = prob(m, Selection("spread", side="home", line=s))
        out[f"away_{s}"] = prob(m, Selection("spread", side="away", line=s))
    for L in team_lines:
        out[f"home_over_{L}"] = prob(m, Selection("team_over", side="home", line=L))
        out[f"away_over_{L}"] = prob(m, Selection("team_over", side="away", line=L))
    return out


def fair_odds(p: float) -> float:
    return math.inf if p <= 0 else 1.0 / p
