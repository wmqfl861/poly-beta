"""射正、射门评分：和进球模型同样的 Dixon-Coles 结构，只是把目标换成射正数 / 射门数。

进球的运气成分很大，射正和射门稳定得多，可以用更短的记忆（更快跟上球队状态），而且同样按对手强弱校正。
三套评分在参数上加权（log λ 是参数的线性函数，所以等价于对每场的 log λ 加权）：

    log λ = w_进球·log λ_进球 + w_射正·log(λ_射正 × 转化率) + w_射门·log(λ_射门 × 转化率)

转化率 = 训练窗口内联赛的 进球 / 射正（或 / 射门），按一年半衰期加权。最后把强弱差距放大 stretch 倍。
2026-12 滚动回测（2022-08 至今）：胜平负 RPS 西甲 0.1977→0.1965、西乙 0.2137→0.2123，大小 2.5 球的对数损失也明显下降。
只用比赛数据，不用任何博彩赔率。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dixon_coles import DCModel, fit_dc

STAT_COLS = {"sot": ("h_sot", "a_sot"), "shots": ("h_shots", "a_shots")}


def has_shot_data(matches: pd.DataFrame, min_rows: int = 100) -> bool:
    return all(c in matches for cols in STAT_COLS.values() for c in cols) and \
        int(matches[["h_sot", "a_sot"]].notna().all(axis=1).sum()) >= min_rows


def fit_stat_model(matches: pd.DataFrame, ref_date, division: str, stat: str, half_life_days: float,
                   ridge: float = 2.0, priors: dict | None = None, default_prior=(-0.10, -0.08),
                   window_days: float = 1100) -> tuple[DCModel, float]:
    """返回 (射正或射门的评分模型, 转化率)。只用 ref_date 之前的比赛。"""
    hcol, acol = STAT_COLS[stat]
    ref = pd.Timestamp(ref_date)
    d = matches.dropna(subset=[hcol, acol, "hg", "ag"])
    m = fit_dc(d.assign(hg=d[hcol], ag=d[acol]), ref, division, half_life_days=half_life_days, ridge=ridge,
               priors=priors, default_prior=default_prior, fit_rho=False, fit_draw=False, window_days=window_days)
    tr = d[(d["date"] < ref) & (d["date"] >= ref - pd.Timedelta(days=window_days))]
    w = np.power(0.5, (ref - tr["date"]).dt.days.to_numpy() / 365.0)
    k = float(((tr["hg"] + tr["ag"]) * w).sum() / max(((tr[hcol] + tr[acol]) * w).sum(), 1e-9))
    # 主客队分开的转化率：西乙主队每次射门的进球率比客队高约 6%（西甲约 3%），合在一起会低估主场优势
    k_h = float((tr["hg"] * w).sum() / max((tr[hcol] * w).sum(), 1e-9))
    k_a = float((tr["ag"] * w).sum() / max((tr[acol] * w).sum(), 1e-9))
    m.meta.update({"stat": stat, "conversion": k, "conv_home": k_h, "conv_away": k_a})
    return m, k


def combine_models(goals: DCModel, parts: list[tuple[DCModel, float, float]], stretch: float = 1.0,
                   split_conversion: bool = False) -> DCModel:
    """parts = [(评分模型, 转化率, 权重)]；进球模型的权重 = 1 − 其余权重之和。
    split_conversion：主客队用各自的转化率（射门 → 进球），主场优势里加上 log(主队转化率 / 客队转化率)。"""
    wg = 1.0 - sum(w for _, _, w in parts)
    if wg < -1e-9:
        raise ValueError("射正/射门权重之和不能超过 1")
    teams = set(goals.attack).union(*[set(m.attack) for m, _, _ in parts])
    att, de = {}, {}
    for t in teams:
        a, d = goals.rating(t)
        a, d = wg * a, wg * d
        for m, _, w in parts:
            a2, d2 = m.rating(t)
            a, d = a + w * a2, d + w * d2
        att[t], de[t] = a, d
    def conv(m, k):
        kh, ka = m.meta.get("conv_home"), m.meta.get("conv_away")
        if split_conversion and kh and ka:
            return float(np.log(ka)), float(np.log(kh / ka))
        return float(np.log(k)), 0.0

    mu = wg * goals.mu + sum(w * (m.mu + conv(m, k)[0]) for m, k, w in parts)
    home = wg * goals.home_adv + sum(w * (m.home_adv + conv(m, k)[1]) for m, k, w in parts)
    pri = {}
    for t, p in goals.priors.items():
        a, d = wg * p[0], wg * p[1]
        for m, _, w in parts:
            q = m.priors.get(t, p)
            a, d = a + w * q[0], d + w * q[1]
        pri[t] = [a, d]
    dp = [wg * goals.default_prior[0] + sum(w * m.default_prior[0] for m, _, w in parts),
          wg * goals.default_prior[1] + sum(w * m.default_prior[1] for m, _, w in parts)]
    return DCModel(division=goals.division, attack=att, defence=de, mu=float(mu), home_adv=float(home),
                   rho=goals.rho, draw_infl=goals.draw_infl, fit_date=goals.fit_date,
                   eff_matches=dict(goals.eff_matches), priors=pri, default_prior=dp,
                   team_home={t: wg * v for t, v in (goals.team_home or {}).items()},
                   meta={**goals.meta, "base": "own", "w_goals": round(wg, 3), "split_conversion": bool(split_conversion),
                         "parts": [{"stat": m.meta.get("stat"), "w": w, "conversion": round(k, 4),
                                    "half_life_days": m.meta.get("half_life_days")} for m, k, w in parts]},
                   stretch=float(stretch))


def fit_own_model(matches: pd.DataFrame, ref_date, division: str, goals: DCModel, cfg: dict,
                  priors: dict | None = None, default_prior=(-0.10, -0.08), window_days: float = 1100) -> DCModel:
    """cfg = model.shot_models。没有射门数据（或关闭）时只用进球模型。"""
    sc = (cfg or {}).get(division) or {}
    if not (cfg or {}).get("enabled", False) or not sc or not has_shot_data(matches):
        return goals
    parts = []
    for stat, wkey, hkey in (("sot", "w_sot", "hl_sot"), ("shots", "w_shots", "hl_shots")):
        w = float(sc.get(wkey, 0.0))
        if w > 0:
            m, k = fit_stat_model(matches, ref_date, division, stat, float(sc.get(hkey, 90)),
                                  ridge=float(cfg.get("ridge", 2.0)), priors=priors, default_prior=default_prior,
                                  window_days=window_days)
            parts.append((m, k, w))
    return combine_models(goals, parts, float(sc.get("stretch", 1.0)), bool(cfg.get("split_conversion", False)))
