"""比赛级调整：阵容/伤停、赛程体能、裁判、红牌倾向、意乙射门型 xG 代理。

所有调整都作用在 log 进球率上，系数默认值只是起点，必须用滚动回测重新估计。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


# ----------------------------------------------------------------------------
# 阵容 / 伤停
# ----------------------------------------------------------------------------

@dataclass
class PlayerAvail:
    """一名球员对本场的可用性。

    att_value / def_value：球员对进攻 / 防守的贡献分（可用 xG+xA 每90分钟、身价、评分等构造），
    replacement_*：他缺阵时替补的贡献分（缺省按 replacement_ratio 折算）。
    p_start：首发概率（官方首发公布后为 0 或 1）。
    """

    name: str
    position: str
    att_value: float
    def_value: float
    p_start: float
    replacement_att: float | None = None
    replacement_def: float | None = None


def strength_index(players: list[PlayerAvail], which: str = "att", replacement_ratio: float = 0.6) -> float:
    total = 0.0
    for p in players:
        v = p.att_value if which == "att" else p.def_value
        rep = p.replacement_att if which == "att" else p.replacement_def
        rep = v * replacement_ratio if rep is None else rep
        total += p.p_start * v + (1.0 - p.p_start) * rep
    return total


def availability_dlog(
    players: list[PlayerAvail],
    ref_att: float,
    ref_def: float,
    beta_att: float = 1.0,
    beta_def: float = 0.8,
    replacement_ratio: float = 0.6,
) -> tuple[float, float]:
    """返回 (本队进球率的 Δlog, 对手进球率的 Δlog)。

    ref_att / ref_def：评分窗口内该队“平均可用阵容”的强度指数。基础评分已包含平均伤停，
    所以只能按“相对平均阵容”的偏离来调整，否则会重复计算。
    """
    s_att = strength_index(players, "att", replacement_ratio)
    s_def = strength_index(players, "def", replacement_ratio)
    d_own = beta_att * np.log(s_att / ref_att)
    d_opp = -beta_def * np.log(s_def / ref_def)
    return float(d_own), float(d_opp)


# ----------------------------------------------------------------------------
# 赛程、裁判、红牌倾向
# ----------------------------------------------------------------------------

def rest_dlog(rest_days: float, opp_rest_days: float, coef: float = 0.015, cap: float = 0.05) -> float:
    """休息天数差对本队进球率的 Δlog（只在 ≤ 4 天的密集赛程里显著）。"""
    eff = lambda x: min(x, 5.0)  # noqa: E731
    return float(np.clip(coef * (eff(rest_days) - eff(opp_rest_days)), -cap, cap))


def shrink_rate(events: float, matches: float, prior_rate: float, prior_matches: float) -> float:
    """经验贝叶斯收缩：样本少时向联赛均值靠拢。"""
    return (events + prior_rate * prior_matches) / (matches + prior_matches)


def red_card_probability(
    team_reds: float,
    team_matches: float,
    ref_reds: float,
    ref_matches: float,
    league_rate_per_team: float,
    derby: bool = False,
    team_prior: float = 30.0,
    ref_prior: float = 20.0,
    derby_mult: float = 1.3,
) -> float:
    """本场某队吃到至少一张红牌的概率（球队倾向 × 裁判尺度，均经收缩）。"""
    t = shrink_rate(team_reds, team_matches, league_rate_per_team, team_prior)
    r = shrink_rate(ref_reds, ref_matches, 2 * league_rate_per_team, ref_prior) / 2.0
    rate = t * (r / league_rate_per_team)
    if derby:
        rate *= derby_mult
    return float(1.0 - np.exp(-rate))


def referee_penalty_mult(
    ref_pens: float,
    ref_matches: float,
    league_pens_per_match: float,
    league_goals_per_team: float = 1.35,
    goals_per_pen: float = 0.76,
    prior: float = 20.0,
) -> float:
    """裁判判罚点球的倾向 → 双方进球率的共同乘数（通常只有 ±1~2%）。"""
    rate = shrink_rate(ref_pens, ref_matches, league_pens_per_match, prior)
    extra_goals_per_team = (rate - league_pens_per_match) / 2.0 * goals_per_pen
    return float(1.0 + extra_goals_per_team / league_goals_per_team)


# ----------------------------------------------------------------------------
# 意乙：射门型 xG 代理（没有公开 xG 时使用）
# ----------------------------------------------------------------------------

DEFAULT_SOT_COEF = 0.26
DEFAULT_OFF_COEF = 0.03


def shot_proxy_xg(shots, shots_on_target, a_sot: float = DEFAULT_SOT_COEF, b_off: float = DEFAULT_OFF_COEF):
    shots = np.asarray(shots, float)
    sot = np.asarray(shots_on_target, float)
    return a_sot * sot + b_off * np.clip(shots - sot, 0.0, None)


def fit_shot_proxy(shots, shots_on_target, goals) -> tuple[float, float]:
    """goals ~ Poisson(a·射正 + b·非射正射门)，恒等连接、系数非负。"""
    S = np.asarray(shots, float)
    T = np.asarray(shots_on_target, float)
    G = np.asarray(goals, float)
    O = np.clip(S - T, 0.0, None)

    def nll(x):
        m = np.clip(x[0] * T + x[1] * O, 1e-9, None)
        return float(np.sum(m - G * np.log(m)))

    res = minimize(nll, x0=[DEFAULT_SOT_COEF, DEFAULT_OFF_COEF], bounds=[(0.0, 1.0), (0.0, 0.3)])
    return float(res.x[0]), float(res.x[1])
