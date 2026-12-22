"""市场评分：用历史收盘赔率给球队打分。

每场有收盘赔率的比赛，先把去水后的胜平负（和大小 2.5 球）反解成这场的 (λ主, λ客)，
再用和 Dixon-Coles 相同的结构拟合各队攻防评分：
    log λ主 = μ + h + a主 − d客,   log λ客 = μ + a客 − d主
带时间衰减（越近的比赛权重越大）和向先验的收缩。这是加权线性最小二乘，几乎瞬间算完。

它只用“这场之前”的收盘赔率，所以回测里没有偷看未来。收盘赔率集中了大量资金和信息
（伤病、状态、转会、主帅变化……），用它做底比只看进球数稳定得多；本场的伤停和新闻再由调整层叠加。
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .dixon_coles import DCModel
from .market_implied import devig, implied_lambdas

log = logging.getLogger(__name__)


def add_implied_lambdas(results: pd.DataFrame) -> pd.DataFrame:
    """给每场有收盘赔率的比赛加上 imp_lh、imp_la。已经算过的不重算（每场约 10 毫秒）。"""
    df = results.copy()
    for c in ("imp_lh", "imp_la"):
        if c not in df:
            df[c] = np.nan
    cols = ["odds_h", "odds_d", "odds_a"]
    need = df["imp_lh"].isna() & df[cols].notna().all(axis=1)
    if need.any():
        log.info("用收盘赔率反解 %d 场比赛的期望进球……", int(need.sum()))
    for i in df.index[need]:
        r = df.loc[i]
        o3 = np.array([r["odds_h"], r["odds_d"], r["odds_a"]], dtype=float)
        if not (np.all(np.isfinite(o3)) and np.all(o3 > 1)):
            continue
        try:
            p = devig(o3)
        except ValueError:
            continue
        po = None
        o2 = np.array([r.get("odds_o25", np.nan), r.get("odds_u25", np.nan)], dtype=float)
        if np.all(np.isfinite(o2)) and np.all(o2 > 1):
            try:
                po = float(devig(o2)[0])
            except ValueError:
                po = None
        lh, la = implied_lambdas(float(p[0]), float(p[1]), float(p[2]), po)
        df.at[i, "imp_lh"], df.at[i, "imp_la"] = lh, la
    return df


def fit_market_ratings(matches: pd.DataFrame, ref_date, division: str = "", half_life_days: float = 90.0,
                       ridge: float = 2.0, window_days: float = 500,
                       priors: dict[str, tuple[float, float]] | None = None,
                       default_prior: tuple[float, float] = (-0.10, -0.08), min_matches: int = 30) -> DCModel | None:
    """matches 需要列 date, home, away, imp_lh, imp_la；只用 ref_date 之前的比赛。"""
    ref = pd.Timestamp(ref_date)
    d = matches[(matches["date"] < ref) & (matches["date"] >= ref - pd.Timedelta(days=window_days))]
    d = d.dropna(subset=["imp_lh", "imp_la"])
    if len(d) < min_matches:
        return None
    priors = priors or {}
    teams = sorted(set(d["home"]) | set(d["away"]) | set(priors))
    n = len(teams)
    ix = {t: i for i, t in enumerate(teams)}
    m = len(d)
    age = (ref - d["date"]).dt.days.to_numpy(dtype=float)
    w = 0.5 ** (age / half_life_days)
    hi = d["home"].map(ix).to_numpy()
    ai = d["away"].map(ix).to_numpy()
    rows = np.arange(m)
    P = 2 + 2 * n                                  # [μ, h, a_0..a_{n-1}, d_0..d_{n-1}]
    X = np.zeros((2 * m, P))
    X[rows, 0] = 1.0
    X[rows, 1] = 1.0
    X[rows, 2 + hi] = 1.0
    X[rows, 2 + n + ai] = -1.0
    X[m + rows, 0] = 1.0
    X[m + rows, 2 + ai] = 1.0
    X[m + rows, 2 + n + hi] = -1.0
    y = np.concatenate([np.log(d["imp_lh"].to_numpy(dtype=float)), np.log(d["imp_la"].to_numpy(dtype=float))])
    W = np.concatenate([w, w])
    prior = np.zeros(P)
    R = np.zeros(P)
    for t in teams:
        pa, pdf = priors.get(t, (0.0, 0.0))        # 新军向它的先验收缩，其他队向联赛平均（0）收缩
        prior[2 + ix[t]], prior[2 + n + ix[t]] = pa, pdf
        R[2 + ix[t]] = R[2 + n + ix[t]] = ridge
    A = X.T @ (X * W[:, None]) + np.diag(R)
    b = X.T @ (W * y) + R * prior
    beta = np.linalg.solve(A, b)
    eff = {t: float(w[hi == ix[t]].sum() + w[ai == ix[t]].sum()) for t in teams}
    return DCModel(division=division, attack={t: float(beta[2 + ix[t]]) for t in teams},
                   defence={t: float(beta[2 + n + ix[t]]) for t in teams}, mu=float(beta[0]),
                   home_adv=float(beta[1]), rho=0.0, draw_infl=0.0, fit_date=str(ref.date()), eff_matches=eff,
                   priors={t: list(v) for t, v in priors.items()}, default_prior=list(default_prior),
                   meta={"kind": "market", "half_life_days": half_life_days, "ridge": ridge, "n_matches": m})


def stretch_model(m: DCModel, k: float) -> DCModel:
    """把强弱差距按 k 放大（k>1）或缩小，平均进球水平不变。

    等价于把每场的 log λ 围绕联赛平均水平 m 拉伸：log λ' = m + k·(log λ − m)。
    回测显示市场评分对大热门偏保守，k≈1.1 时校准和 RPS 都更好。
    """
    if abs(k - 1.0) < 1e-9:
        return m
    ab = float(np.mean(list(m.attack.values()))) if m.attack else 0.0
    db = float(np.mean(list(m.defence.values()))) if m.defence else 0.0
    mu0 = m.mu + ab - db
    return DCModel(division=m.division, attack={t: k * (v - ab) for t, v in m.attack.items()},
                   defence={t: k * (v - db) for t, v in m.defence.items()},
                   mu=mu0 + (1 - k) * m.home_adv / 2, home_adv=k * m.home_adv, rho=m.rho, draw_infl=m.draw_infl,
                   fit_date=m.fit_date, eff_matches=dict(m.eff_matches),
                   priors={t: [k * v[0], k * v[1]] for t, v in m.priors.items()},
                   default_prior=[k * m.default_prior[0], k * m.default_prior[1]], meta={**m.meta, "stretch": k})


def build_final_model(dc: DCModel, mk: DCModel | None, mrc: dict) -> DCModel:
    """生产用模型：市场评分（拉伸后）与进球模型在参数上按 dc_weight 融合（log λ 线性 ⇔ 参数线性）。

    没有市场评分（缺赔率）时直接用进球模型。eff_matches 沿用进球模型的样本量（衡量球队在本级联赛的数据是否充足）。
    """
    if mk is None or not mrc.get("enabled", True):
        return dc
    mk = stretch_model(mk, float(mrc.get("stretch", 1.0)))
    w = min(max(float(mrc.get("dc_weight", 0.0)), 0.0), 1.0)
    teams = set(dc.attack) | set(mk.attack)
    att, de = {}, {}
    for t in teams:
        a1, d1 = dc.rating(t)
        a2, d2 = mk.rating(t)
        att[t], de[t] = w * a1 + (1 - w) * a2, w * d1 + (1 - w) * d2
    pri = {t: [w * p[0] + (1 - w) * mk.priors.get(t, p)[0], w * p[1] + (1 - w) * mk.priors.get(t, p)[1]]
           for t, p in dc.priors.items()}
    rho = mrc.get("rho")
    return DCModel(division=dc.division, attack=att, defence=de, mu=w * dc.mu + (1 - w) * mk.mu,
                   home_adv=w * dc.home_adv + (1 - w) * mk.home_adv,
                   rho=dc.rho if rho is None or w >= 1 else float(rho),
                   draw_infl=dc.draw_infl if w >= 1 else float(mrc.get("draw_infl", 0.0)),
                   fit_date=dc.fit_date, eff_matches=dict(dc.eff_matches), priors=pri,
                   default_prior=list(dc.default_prior),
                   meta={**dc.meta, "base": "market" if w == 0 else "blend", "dc_weight": w,
                         "market": {k: v for k, v in mk.meta.items()}})
