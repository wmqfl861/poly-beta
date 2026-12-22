"""调整层：把伤病/停赛、红牌风险、休息天数、新闻里的球队事件变成对 log λ 的修正。

    log λ_H' = log λ_H − β_a·M^att_H + β_d·M^def_A + Δred_H + Δrest_H + Δevent_H + Δform_H
客队对称。每队总修正截断在 ±cap_log。所有分项都会写进报告，便于事后检查。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class TeamContext:
    team: str
    missing: list[dict] = field(default_factory=list)   # {player, p_out, att_imp, def_imp, status, source}
    red_q: float | None = None                          # 本场被罚下概率
    rest_days: float | None = None
    event_effect: float = 0.0
    events: list[dict] = field(default_factory=list)
    form: float = 0.0
    lineup_confirmed: bool = False
    priced_in: list[dict] = field(default_factory=list)  # 缺阵早已反映在市场评分里、不再调整的球员

    def missing_shares(self, cap: float = 0.6) -> tuple[float, float]:
        att = sum(min(1.0, m["p_out"]) * m.get("att_imp", 0.0) for m in self.missing)
        de = sum(min(1.0, m["p_out"]) * m.get("def_imp", 0.0) for m in self.missing)
        return min(att, cap), min(de, cap)


def adjust_lambdas(lh: float, la: float, home: TeamContext, away: TeamContext, cfg: dict) -> tuple[float, float, dict]:
    if not cfg.get("enabled", True):
        return lh, la, {}
    ba, bd = cfg["beta_att"], cfg["beta_def"]
    att_h, def_h = home.missing_shares()
    att_a, def_a = away.missing_shares()
    parts = {"home": {}, "away": {}}
    parts["home"]["lineup"] = -ba * att_h + bd * def_a
    parts["away"]["lineup"] = -ba * att_a + bd * def_h

    rc = cfg.get("red_card", {})
    if rc.get("enabled", True):
        qbar = rc.get("league_rate", 0.10)
        qh = home.red_q if home.red_q is not None else qbar
        qa = away.red_q if away.red_q is not None else qbar
        f = rc.get("remaining_frac", 0.35)
        parts["home"]["red_card"] = f * ((qa - qbar) * rc.get("up", 0.25) - (qh - qbar) * rc.get("down", 0.35))
        parts["away"]["red_card"] = f * ((qh - qbar) * rc.get("up", 0.25) - (qa - qbar) * rc.get("down", 0.35))

    rest = cfg.get("rest", {})
    if home.rest_days is not None and away.rest_days is not None and rest.get("coef_per_day"):
        cap = rest.get("max_days", 4)
        diff = max(-cap, min(cap, home.rest_days - away.rest_days))
        parts["home"]["rest"] = rest["coef_per_day"] * diff
        parts["away"]["rest"] = -rest["coef_per_day"] * diff

    parts["home"]["news_events"] = home.event_effect
    parts["away"]["news_events"] = away.event_effect
    fc = cfg.get("form_coef", 0.0)
    if fc:
        parts["home"]["form"] = fc * home.form
        parts["away"]["form"] = fc * away.form

    cap_log = cfg.get("cap_log", 0.25)
    dh = max(-cap_log, min(cap_log, sum(parts["home"].values())))
    da = max(-cap_log, min(cap_log, sum(parts["away"].values())))
    parts["home"]["total"] = dh
    parts["away"]["total"] = da
    return lh * math.exp(dh), la * math.exp(da), parts


# ---------------------------------------------------------------------------
# 从数据计算各项输入
# ---------------------------------------------------------------------------
def red_card_rates(results: pd.DataFrame, as_of, shrink_matches: float = 20.0,
                   last_n: int = 38) -> tuple[dict[str, float], float]:
    """每队最近 last_n 场的红牌率，向联赛均值收缩。返回 (各队 q, 联赛均值 q̄)。"""
    cut = pd.Timestamp(as_of)
    if cut.tzinfo is not None:          # 赛果日期是无时区的
        cut = cut.tz_convert(None)
    if "h_red" not in results:
        return {}, 0.10
    d = results[(results["date"] < cut)].dropna(subset=["h_red", "a_red"])
    if d.empty:
        return {}, 0.10
    long = pd.concat([
        pd.DataFrame({"team": d["home"], "date": d["date"], "red": (d["h_red"] > 0).astype(float)}),
        pd.DataFrame({"team": d["away"], "date": d["date"], "red": (d["a_red"] > 0).astype(float)}),
    ])
    qbar = float(long["red"].mean())
    out = {}
    for team, g in long.sort_values("date").groupby("team"):
        g = g.tail(last_n)
        out[team] = float((g["red"].sum() + qbar * shrink_matches) / (len(g) + shrink_matches))
    return out, qbar


def estimate_lineup_betas(y: np.ndarray, lam_base: np.ndarray, m_att_own: np.ndarray,
                          m_def_opp: np.ndarray, ridge: float = 2.0) -> tuple[float, float]:
    """用历史比赛估计 β_a、β_d：y ~ Poisson(λ_base·exp(−β_a·M_att + β_d·M_def_opp))，带 L2 收缩。"""
    from scipy.optimize import minimize

    def nll(b):
        eta = np.log(lam_base) - b[0] * m_att_own + b[1] * m_def_opp
        lam = np.exp(eta)
        return -(y * eta - lam).sum() + ridge * (b ** 2).sum()

    res = minimize(nll, np.array([0.3, 0.3]), method="L-BFGS-B", bounds=[(0, 2), (0, 2)])
    return float(res.x[0]), float(res.x[1])
