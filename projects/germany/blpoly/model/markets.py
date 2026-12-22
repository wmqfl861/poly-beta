"""五类盘口的统一定价：胜平负、让球、全场总进球大小、单队进球大小、双方是否都进球。

所有盘口都由同一个比分矩阵 M 结算，因此彼此一致。每个盘口用 MarketSpec 描述，
settlement() 给出每个比分格子上「赢 / 走水」的比例（亚洲盘的四分之一盘口拆成两半）。
Polymarket 的盘口都是半球盘（x.5），不会走水；整数盘和四分之一盘用于与博彩公司对照。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

MONEYLINE_KINDS = ("home_win", "draw", "away_win")
LINE_KINDS = ("spread", "total_over", "total_under", "team_over", "team_under")
KINDS = MONEYLINE_KINDS + LINE_KINDS + ("btts_yes",)
_EPS = 1e-9


@dataclass(frozen=True)
class MarketSpec:
    """一个可下注的结果。

    kind:   home_win / draw / away_win / spread / total_over / total_under /
            team_over / team_under / btts_yes
    line:   盘口线。spread 的 line 指该队让/受让的球数（-1.5 表示让 1.5 球）。
    team:   'home' 或 'away'，用于 spread 与单队大小球。
    negate: True 表示取反（Polymarket 的 No 代币、或让球盘的另一方）。
    """

    kind: str
    line: float | None = None
    team: str | None = None
    negate: bool = False

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"未知盘口类型: {self.kind}")
        if self.kind in LINE_KINDS and self.line is None:
            raise ValueError(f"{self.kind} 需要盘口线 line")
        if self.kind in ("spread", "team_over", "team_under") and self.team not in ("home", "away"):
            raise ValueError(f"{self.kind} 需要 team='home'/'away'")
        if self.line is not None and abs(self.line * 4 - round(self.line * 4)) > 1e-9:
            raise ValueError(f"盘口线必须是 0.25 的整数倍: {self.line}")

    def complement(self) -> "MarketSpec":
        return replace(self, negate=not self.negate)

    def label(self, home: str = "主队", away: str = "客队") -> str:
        t = {"home": home, "away": away}.get(self.team or "", "")
        k, ln = self.kind, self.line
        if k == "home_win":
            base = f"{home} 胜"
        elif k == "draw":
            base = "平局"
        elif k == "away_win":
            base = f"{away} 胜"
        elif k == "btts_yes":
            base = "双方都进球"
        elif k == "spread":
            base = f"{t} {ln:+g}"
        elif k == "total_over":
            base = f"总进球 大 {ln:g}"
        elif k == "total_under":
            base = f"总进球 小 {ln:g}"
        elif k == "team_over":
            base = f"{t} 进球 大 {ln:g}"
        else:
            base = f"{t} 进球 小 {ln:g}"
        if self.negate:
            # 让球盘取反 = 对方受让；半球线的大小取反 = 另一边；双进取反 = 不都进球；其余用「非」表示
            half = ln is not None and abs(ln * 2 - round(ln * 2)) < 1e-9 and abs(ln - round(ln)) > 1e-9
            if k == "spread":
                other = away if self.team == "home" else home
                return f"{other} {-ln:+g}"
            if k == "btts_yes":
                return "双方不都进球"
            if half and k in ("total_over", "total_under", "team_over", "team_under"):
                flip = {"total_over": f"总进球 小 {ln:g}", "total_under": f"总进球 大 {ln:g}",
                        "team_over": f"{t} 进球 小 {ln:g}", "team_under": f"{t} 进球 大 {ln:g}"}
                return flip[k]
            return f"非（{base}）"
        return base

    def key(self) -> str:
        return f"{self.kind}|{self.line}|{self.team}|{int(self.negate)}"


def _component_lines(line: float) -> list[float]:
    """四分之一盘拆成相邻两个半盘/整盘，其余保持不变。"""
    if abs(line * 2 - round(line * 2)) < 1e-9:
        return [line]
    return [line - 0.25, line + 0.25]


def settlement(spec: MarketSpec, n: int) -> tuple[np.ndarray, np.ndarray]:
    """返回 (win, push) 两个 n×n 矩阵：每个比分下该注赢的比例和退本的比例。"""
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    win = np.zeros((n, n))
    push = np.zeros((n, n))
    k = spec.kind
    if k == "home_win":
        win = (i > j).astype(float)
    elif k == "draw":
        win = (i == j).astype(float)
    elif k == "away_win":
        win = (i < j).astype(float)
    elif k == "btts_yes":
        win = ((i > 0) & (j > 0)).astype(float)
    else:
        own = i if spec.team == "home" else j
        opp = j if spec.team == "home" else i
        comps = _component_lines(float(spec.line))
        for ln in comps:
            if k == "spread":
                v = own - opp + ln
            elif k == "total_over":
                v = i + j - ln
            elif k == "total_under":
                v = ln - (i + j)
            elif k == "team_over":
                v = own - ln
            else:  # team_under
                v = ln - own
            win += (v > _EPS) / len(comps)
            push += (np.abs(v) <= _EPS) / len(comps)
    if spec.negate:
        lose = 1.0 - win - push
        win = lose
    return win, push


def price(m: np.ndarray, spec: MarketSpec) -> dict[str, float]:
    """该注的赢、走水、输概率，以及剔除走水后的公平概率。"""
    win, push = settlement(spec, m.shape[0])
    p_win = float((m * win).sum())
    p_push = float((m * push).sum())
    p_lose = max(0.0, 1.0 - p_win - p_push)
    denom = p_win + p_lose
    return {
        "p_win": p_win,
        "p_push": p_push,
        "p_lose": p_lose,
        "p_fair": p_win / denom if denom > 0 else float("nan"),
    }


def standard_specs(
    spread_lines: tuple[float, ...] = (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5),
    total_lines: tuple[float, ...] = (0.5, 1.5, 2.5, 3.5, 4.5, 5.5),
    team_lines: tuple[float, ...] = (0.5, 1.5, 2.5, 3.5),
) -> list[MarketSpec]:
    """一场比赛常用的全部盘口（用于报告与和 Polymarket 对照）。"""
    specs = [MarketSpec(k) for k in MONEYLINE_KINDS]
    specs += [MarketSpec("spread", ln, "home") for ln in spread_lines]
    specs += [MarketSpec("total_over", ln) for ln in total_lines]
    specs += [MarketSpec(f"team_over", ln, t) for t in ("home", "away") for ln in team_lines]
    specs.append(MarketSpec("btts_yes"))
    return specs


def market_table(m: np.ndarray, home: str = "主队", away: str = "客队", specs: list[MarketSpec] | None = None) -> pd.DataFrame:
    """把一场比赛的全部盘口定价整理成表格（含公平赔率）。"""
    rows = []
    for s in specs or standard_specs():
        p = price(m, s)
        rows.append(
            {
                "market": s.label(home, away),
                "kind": s.kind,
                "line": s.line,
                "team": s.team,
                "p_win": p["p_win"],
                "p_push": p["p_push"],
                "fair_odds": (1.0 / p["p_fair"]) if p["p_fair"] > 0 else np.inf,
            }
        )
    return pd.DataFrame(rows)


def one_x_two(m: np.ndarray) -> tuple[float, float, float]:
    return float(np.tril(m, -1).sum()), float(np.trace(m)), float(np.triu(m, 1).sum())
