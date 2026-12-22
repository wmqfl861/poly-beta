"""从比分矩阵推导五类盘口（以及正确比分）的概率。

所有 Polymarket 足球盘口都是二元合约，按常规时间结算，线是半球，没有走水。
这里用 Outcome 描述“某个代币在什么比分下兑付 1 美元”，概率 = 矩阵与兑付掩码的内积。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

KINDS = {
    "home", "draw", "away",            # 胜平负（Yes 方）
    "spread",                          # team 让/受让 line 后赢盘
    "total_over", "total_under",       # 全场总进球大小
    "team_over", "team_under",         # 单队进球大小
    "btts_yes", "btts_no",             # 双方都进球
    "exact",                           # 正确比分
}


@dataclass(frozen=True)
class Outcome:
    kind: str
    team: str | None = None        # 'home' / 'away'（让球、单队大小）
    line: float | None = None      # 让球数或大小球线
    x: int | None = None           # 正确比分
    y: int | None = None
    negate: bool = False           # “否”方代币：兑付掩码取反

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown outcome kind {self.kind}")
        if self.kind in ("spread", "team_over", "team_under") and self.team not in ("home", "away"):
            raise ValueError(f"{self.kind} needs team='home'|'away'")
        if self.kind in ("spread", "total_over", "total_under", "team_over", "team_under") and self.line is None:
            raise ValueError(f"{self.kind} needs line")

    def mask(self, n: int) -> np.ndarray:
        X = np.arange(n)[:, None] * np.ones((1, n))
        Y = np.ones((n, 1)) * np.arange(n)[None, :]
        k = self.kind
        if k == "home":
            m = X > Y
        elif k == "draw":
            m = X == Y
        elif k == "away":
            m = X < Y
        elif k == "spread":
            margin = (X - Y) if self.team == "home" else (Y - X)
            m = margin + self.line > 0
        elif k == "total_over":
            m = X + Y > self.line
        elif k == "total_under":
            m = X + Y < self.line
        elif k == "team_over":
            m = (X if self.team == "home" else Y) > self.line
        elif k == "team_under":
            m = (X if self.team == "home" else Y) < self.line
        elif k == "btts_yes":
            m = (X >= 1) & (Y >= 1)
        elif k == "btts_no":
            m = ~((X >= 1) & (Y >= 1))
        elif k == "exact":
            m = (X == self.x) & (Y == self.y)
        else:  # pragma: no cover
            raise ValueError(k)
        m = m.astype(float)
        return 1.0 - m if self.negate else m

    def prob(self, M: np.ndarray) -> float:
        return float((M * self.mask(M.shape[0])).sum())

    def label(self, home: str = "主队", away: str = "客队") -> str:
        t = {"home": home, "away": away}.get(self.team or "", "")
        neg = "（否）" if self.negate else ""
        k = self.kind
        if k == "home":
            return f"{home} 胜{neg}"
        if k == "draw":
            return f"平局{neg}"
        if k == "away":
            return f"{away} 胜{neg}"
        if k == "spread":
            return f"{t} {self.line:+g}{neg}"
        if k == "total_over":
            return f"总进球 大 {self.line:g}{neg}"
        if k == "total_under":
            return f"总进球 小 {self.line:g}{neg}"
        if k == "team_over":
            return f"{t} 进球 大 {self.line:g}{neg}"
        if k == "team_under":
            return f"{t} 进球 小 {self.line:g}{neg}"
        if k == "btts_yes":
            return f"双方都进球 是{neg}"
        if k == "btts_no":
            return f"双方都进球 否{neg}"
        return f"比分 {self.x}-{self.y}{neg}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Outcome":
        return cls(**d)


# ---------- 便捷函数 ----------
def prob_1x2(M: np.ndarray) -> tuple[float, float, float]:
    return (float(np.tril(M, -1).sum()), float(np.trace(M)), float(np.triu(M, 1).sum()))


def prob_btts(M: np.ndarray) -> float:
    return float(1.0 - M[0, :].sum() - M[:, 0].sum() + M[0, 0])


def prob_total_over(M: np.ndarray, line: float) -> float:
    return Outcome("total_over", line=line).prob(M)


def prob_team_over(M: np.ndarray, team: str, line: float) -> float:
    return Outcome("team_over", team=team, line=line).prob(M)


def asian_handicap(M: np.ndarray, team: str, line: float) -> dict:
    """一般亚洲让球（含整数线和 1/4 线）：返回赢、走水、输的概率（1/4 线按两半拆分）。"""
    frac = round(line * 4) % 2  # 1 表示 0.25/0.75 线
    if frac == 1:
        lo, hi = line - 0.25, line + 0.25
        a, b = asian_handicap(M, team, lo), asian_handicap(M, team, hi)
        return {k: (a[k] + b[k]) / 2 for k in a}
    n = M.shape[0]
    X = np.arange(n)[:, None]
    Y = np.arange(n)[None, :]
    margin = (X - Y) if team == "home" else (Y - X)
    v = margin + line
    return {"win": float(M[v > 0].sum()), "push": float(M[v == 0].sum()), "lose": float(M[v < 0].sum())}


def market_table(M: np.ndarray) -> dict:
    """常用盘口一览（报告用）。"""
    h, d, a = prob_1x2(M)
    out = {"home": h, "draw": d, "away": a, "btts": prob_btts(M)}
    for L in (0.5, 1.5, 2.5, 3.5, 4.5):
        out[f"over_{L}"] = prob_total_over(M, L)
    for team in ("home", "away"):
        for L in (0.5, 1.5, 2.5):
            out[f"{team}_over_{L}"] = prob_team_over(M, team, L)
    for L in (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5):
        out[f"home_spread_{L:+g}"] = Outcome("spread", team="home", line=L).prob(M)
    return out
