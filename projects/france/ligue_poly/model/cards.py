"""红黄牌：球队纪律率（收缩估计）、本场红牌概率、红牌情景混合的比分矩阵。

思路：
1. 红牌少、黄牌多 → 纪律系数同时参考两者，并向联赛均值收缩。
2. 比分分布 = 无红 / 仅主红 / 仅客红 / 双红 四种情景（含红牌时刻分布）的混合。
3. 基线模型的 λ 已包含联赛平均红牌影响 → 先按联赛平均风险还原"无红牌"进球率，再按本场风险混合，
   两队风险等于联赛均值时预期进球不变（防止重复计算）。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .markets import score_matrix


@dataclass
class RedCardParams:
    k_own: float = 0.85  # 吃红牌一方之后的进球率倍数
    k_opp: float = 1.45  # 对手之后的进球率倍数
    # 红牌发生时刻分布：6 个 15 分钟区间的权重（下半场更多），可用 API-Football 事件数据重估
    time_weights: tuple = (0.04, 0.08, 0.13, 0.17, 0.25, 0.33)
    goal_time_beta: float = 0.4  # 进球强度随时间线性上升：g(f) ∝ 1 + β f
    prior_matches_red: float = 30.0  # 红牌率收缩强度（场次）
    prior_matches_yellow: float = 10.0
    clip: tuple = (0.5, 2.0)

    def time_points(self) -> np.ndarray:
        k = len(self.time_weights)
        return (np.arange(k) + 0.5) / k  # 各区间中点（比赛进程比例）

    def weights(self) -> np.ndarray:
        w = np.asarray(self.time_weights, dtype=float)
        return w / w.sum()

    def G(self, f):
        """到比赛进程 f 为止的进球份额（0→0，1→1）。"""
        b = self.goal_time_beta
        f = np.asarray(f, dtype=float)
        return (f + b * f**2 / 2) / (1 + b / 2)


@dataclass
class TeamDiscipline:
    team: str
    matches: float
    red_rate: float  # 收缩后的每场红牌数
    yellow_rate: float
    red_drawn_rate: float  # 对手对阵该队时的每场红牌数（"造牌"）
    league_red_rate: float
    league_yellow_rate: float
    extra: dict = field(default_factory=dict)

    @property
    def discipline_mult(self) -> float:
        r = (self.red_rate / self.league_red_rate) ** 0.5 if self.league_red_rate > 0 else 1.0
        y = (self.yellow_rate / self.league_yellow_rate) ** 0.5 if self.league_yellow_rate > 0 else 1.0
        return r * y

    @property
    def draws_reds_mult(self) -> float:
        return self.red_drawn_rate / self.league_red_rate if self.league_red_rate > 0 else 1.0


def discipline_table(
    matches: pd.DataFrame,
    ref_date,
    window_days: int = 730,
    xi: float = 0.0015,
    params: RedCardParams | None = None,
) -> tuple[dict, float, float]:
    """按时间加权统计各队纪律。需要列：date, home, away, hy, ay, hr, ar。

    返回 ({team: TeamDiscipline}, 联赛每队每场红牌率, 联赛每队每场黄牌率)。
    """
    params = params or RedCardParams()
    ref_date = pd.Timestamp(ref_date)
    df = matches[(matches["date"] < ref_date) & (matches["date"] >= ref_date - pd.Timedelta(days=window_days))]
    df = df.dropna(subset=["hr", "ar", "hy", "ay"])
    if df.empty:
        return {}, 0.0, 0.0
    w = np.exp(-xi * (ref_date - df["date"]).dt.days.to_numpy(dtype=float))
    league_red = float((w * (df["hr"] + df["ar"])).sum() / (2 * w.sum()))
    league_yel = float((w * (df["hy"] + df["ay"])).sum() / (2 * w.sum()))
    stats: dict = {}
    for side, opp in (("home", "away"), ("away", "home")):
        own_r = "hr" if side == "home" else "ar"
        own_y = "hy" if side == "home" else "ay"
        opp_r = "ar" if side == "home" else "hr"
        tmp = pd.DataFrame(
            {"team": df[side].to_numpy(), "w": w, "r": df[own_r].to_numpy() * w, "y": df[own_y].to_numpy() * w,
             "rd": df[opp_r].to_numpy() * w}
        )
        agg = tmp.groupby("team")[["w", "r", "y", "rd"]].sum()
        for team, row in agg.iterrows():
            s = stats.setdefault(team, np.zeros(4))
            s += row[["w", "r", "y", "rd"]].to_numpy()
    out = {}
    kr, ky = params.prior_matches_red, params.prior_matches_yellow
    lo, hi = params.clip
    for team, (n, r, y, rd) in stats.items():
        rr = (r + kr * league_red) / (n + kr)
        yr = (y + ky * league_yel) / (n + ky)
        rdr = (rd + kr * league_red) / (n + kr)
        rr = float(np.clip(rr, lo * league_red, hi * league_red))
        rdr = float(np.clip(rdr, lo * league_red, hi * league_red))
        out[team] = TeamDiscipline(team, float(n), rr, float(yr), rdr, league_red, league_yel)
    return out, league_red, league_yel


def match_red_probs(
    home: str,
    away: str,
    table: dict,
    league_red_rate: float,
    referee_mult: float = 1.0,
    derby_mult: float = 1.0,
    clip: tuple = (0.5, 2.0),
) -> tuple[float, float]:
    """本场两队各自至少一张红牌的概率。"""
    lo, hi = clip

    def rate(team, opp):
        t = table.get(team)
        o = table.get(opp)
        m = (t.discipline_mult if t else 1.0) * (o.draws_reds_mult if o else 1.0) * referee_mult * derby_mult
        return league_red_rate * float(np.clip(m, lo, hi))

    rh = rate(home, away)
    ra = rate(away, home)
    return 1 - np.exp(-rh), 1 - np.exp(-ra)


def _scenario_list(p_home: float, p_away: float, params: RedCardParams):
    """枚举 (概率, 主队进球率倍数, 客队进球率倍数)。"""
    ts = params.time_points()
    ws = params.weights()
    G = params.G
    ko, kp = params.k_own, params.k_opp
    out = [((1 - p_home) * (1 - p_away), 1.0, 1.0)]
    for t, wt in zip(ts, ws):
        g = float(G(t))
        # 仅主队红牌
        out.append((p_home * (1 - p_away) * wt, g + ko * (1 - g), g + kp * (1 - g)))
        # 仅客队红牌
        out.append(((1 - p_home) * p_away * wt, g + kp * (1 - g), g + ko * (1 - g)))
    for th, wh in zip(ts, ws):
        for ta, wa in zip(ts, ws):
            g1 = float(G(min(th, ta)))
            g2 = float(G(max(th, ta)))
            if th <= ta:  # 主队先红
                mh = g1 + ko * (g2 - g1) + ko * kp * (1 - g2)
                ma = g1 + kp * (g2 - g1) + ko * kp * (1 - g2)
            else:
                mh = g1 + kp * (g2 - g1) + ko * kp * (1 - g2)
                ma = g1 + ko * (g2 - g1) + ko * kp * (1 - g2)
            out.append((p_home * p_away * wh * wa, mh, ma))
    return out


def expected_multipliers(p_home: float, p_away: float, params: RedCardParams) -> tuple[float, float]:
    sc = _scenario_list(p_home, p_away, params)
    tot = sum(s[0] for s in sc)
    eh = sum(s[0] * s[1] for s in sc) / tot
    ea = sum(s[0] * s[2] for s in sc) / tot
    return eh, ea


def red_card_mixture_matrix(
    lam: float,
    mu: float,
    rho: float,
    p_home: float,
    p_away: float,
    league_p: float,
    params: RedCardParams | None = None,
    max_goals: int = 10,
) -> np.ndarray:
    """红牌情景混合后的比分矩阵。lam/mu 是"联赛平均红牌风险下"的预期进球（即基线模型输出）。"""
    params = params or RedCardParams()
    base_h, base_a = expected_multipliers(league_p, league_p, params)
    lam0, mu0 = lam / base_h, mu / base_a
    mat = np.zeros((max_goals + 1, max_goals + 1))
    total = 0.0
    for prob, mh, ma in _scenario_list(p_home, p_away, params):
        if prob <= 0:
            continue
        mat += prob * score_matrix(lam0 * mh, mu0 * ma, rho, max_goals)
        total += prob
    return mat / total
