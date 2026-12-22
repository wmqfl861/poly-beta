"""从比分矩阵给五类盘口定价。

Polymarket 每个盘口都是 YES/NO 二元合约，YES 份额到期价值为 1 或 0。
这里把每个盘口表示成一张与比分矩阵同尺寸的“YES 回报矩阵” Y[i, j]，
公允价格 = Σ P[i,j] · Y[i,j]；NO 的公允价格 = 1 - YES。
同一场比赛的所有盘口共享一张 P，所以天然互相一致，也方便做相关盘口的组合 Kelly。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

HOME = "home"
AWAY = "away"
_EPS = 1e-9


def is_quarter_line(line: float) -> bool:
    """亚盘四分之一盘（如 -0.25、-0.75、2.25）。"""
    return int(round(abs(line) * 4)) % 2 == 1


@dataclass(frozen=True)
class Market:
    """一个二元盘口（对应 Polymarket 一个 YES 份额）。

    kind:
      home_win / draw / away_win  胜平负（Polymarket 拆成三个独立的 YES/NO 市场）
      spread      team + line     让球：该队净胜球 + line > 0 为 YES（如 team=home, line=-1.5）
      total       line            全场总进球 > line 为 YES（大球）
      team_total  team + line     单队进球 > line 为 YES（大球）
      btts                         双方都进球为 YES
    整数盘（如 -1、2.0）走水时 YES、NO 各按 0.5 计价；Polymarket 实际是否开整数盘以其规则为准。
    """

    kind: str
    line: float | None = None
    team: str | None = None

    def label(self, home_name: str = "主队", away_name: str = "客队") -> str:
        name = {HOME: home_name, AWAY: away_name}.get(self.team or "", "")
        if self.kind == "home_win":
            return f"{home_name} 胜"
        if self.kind == "draw":
            return "平局"
        if self.kind == "away_win":
            return f"{away_name} 胜"
        if self.kind == "spread":
            return f"让球 {name} {self.line:+g}"
        if self.kind == "total":
            return f"总进球 大{self.line:g}"
        if self.kind == "team_total":
            return f"{name}进球 大{self.line:g}"
        if self.kind == "btts":
            return "双方进球"
        return self.kind


def _binary(score: np.ndarray) -> np.ndarray:
    """score>0 → 1，score==0（走水）→ 0.5，score<0 → 0。"""
    return np.where(score > _EPS, 1.0, np.where(np.abs(score) <= _EPS, 0.5, 0.0))


def yes_payoff(m: Market, n: int) -> np.ndarray:
    """返回 (n+1)x(n+1) 的 YES 回报矩阵。"""
    I, J = np.indices((n + 1, n + 1))
    if m.kind == "home_win":
        return (I > J).astype(float)
    if m.kind == "draw":
        return (I == J).astype(float)
    if m.kind == "away_win":
        return (I < J).astype(float)
    if m.kind == "btts":
        return ((I >= 1) & (J >= 1)).astype(float)
    if m.line is None:
        raise ValueError(f"{m.kind} 需要 line")
    if is_quarter_line(m.line):
        lo = Market(m.kind, m.line - 0.25, m.team)
        hi = Market(m.kind, m.line + 0.25, m.team)
        return 0.5 * (yes_payoff(lo, n) + yes_payoff(hi, n))
    if m.kind == "spread":
        margin = (I - J) if m.team == HOME else (J - I)
        return _binary(margin + m.line)
    if m.kind == "total":
        return _binary((I + J) - m.line)
    if m.kind == "team_total":
        goals = I if m.team == HOME else J
        return _binary(goals - m.line)
    raise ValueError(f"未知盘口类型: {m.kind}")


def fair_value(P: np.ndarray, m: Market) -> float:
    """YES 份额的公允价格（= 概率，整数盘含走水的 0.5 价值）。"""
    return float(np.sum(P * yes_payoff(m, P.shape[0] - 1)))


def one_x_two(P: np.ndarray) -> tuple[float, float, float]:
    return float(np.tril(P, -1).sum()), float(np.trace(P)), float(np.triu(P, 1).sum())


STANDARD_MARKETS: list[Market] = (
    [Market("home_win"), Market("draw"), Market("away_win")]
    + [Market("spread", ln, t) for t in (HOME, AWAY) for ln in (-2.5, -1.5, -0.5, 0.5, 1.5)]
    + [Market("total", ln) for ln in (0.5, 1.5, 2.5, 3.5, 4.5)]
    + [Market("team_total", ln, t) for t in (HOME, AWAY) for ln in (0.5, 1.5, 2.5)]
    + [Market("btts")]
)


def price_board(
    P: np.ndarray,
    markets: list[Market] | None = None,
    home_name: str = "主队",
    away_name: str = "客队",
) -> pd.DataFrame:
    """把一张比分矩阵换算成全部标准盘口的公允价格表。"""
    rows = []
    for m in markets or STANDARD_MARKETS:
        q = fair_value(P, m)
        rows.append(
            {
                "market": m,
                "盘口": m.label(home_name, away_name),
                "YES公允价": q,
                "NO公允价": 1.0 - q,
                "YES公允赔率": (1.0 / q) if q > 0 else np.inf,
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 亚盘（博彩公司让球 / 大小球赔率）结算，用于和博彩赔率比较、回测
# ----------------------------------------------------------------------------

def _settle(score: np.ndarray) -> np.ndarray:
    return np.where(score > _EPS, 1.0, np.where(score < -_EPS, -1.0, 0.0))


def _asian_r(score_fn, line: float) -> np.ndarray:
    if is_quarter_line(line):
        return 0.5 * (_settle(score_fn(line - 0.25)) + _settle(score_fn(line + 0.25)))
    return _settle(score_fn(line))


def asian_outcomes(P: np.ndarray, line: float, kind: str = "handicap", side: str = HOME) -> dict[str, float]:
    """亚盘五种结果的概率：全赢 / 赢半 / 走水 / 输半 / 全输。

    kind="handicap"：side 为受让/让球方（home/away），line 为该方的让球数（如 -0.75）。
    kind="total"：side 为 "over" 或 "under"，line 为大小球盘口（如 2.25）。
    """
    n = P.shape[0] - 1
    I, J = np.indices((n + 1, n + 1))
    if kind == "handicap":
        margin = (I - J) if side == HOME else (J - I)
        fn = lambda ln: margin + ln  # noqa: E731
    elif kind == "total":
        tot = I + J
        fn = (lambda ln: tot - ln) if side == "over" else (lambda ln: ln - tot)  # noqa: E731
    else:
        raise ValueError(kind)
    r = _asian_r(fn, line)
    return {
        "win": float(P[r == 1.0].sum()),
        "half_win": float(P[r == 0.5].sum()),
        "push": float(P[r == 0.0].sum()),
        "half_loss": float(P[r == -0.5].sum()),
        "loss": float(P[r == -1.0].sum()),
    }


def asian_ev(P: np.ndarray, line: float, odds: float, kind: str = "handicap", side: str = HOME) -> float:
    """以欧赔 odds 下注 1 单位的期望收益。"""
    o = asian_outcomes(P, line, kind, side)
    return (
        o["win"] * (odds - 1.0)
        + o["half_win"] * (odds - 1.0) / 2.0
        - o["half_loss"] * 0.5
        - o["loss"]
    )


def asian_fair_odds(P: np.ndarray, line: float, kind: str = "handicap", side: str = HOME) -> float:
    """使期望收益为 0 的公允欧赔。"""
    o = asian_outcomes(P, line, kind, side)
    good = o["win"] + 0.5 * o["half_win"]
    bad = o["loss"] + 0.5 * o["half_loss"]
    return 1.0 + bad / good if good > 0 else np.inf
