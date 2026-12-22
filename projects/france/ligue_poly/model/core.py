"""统计核心 v2（2026-12）：强弱与总进球分开估计。

- 强弱（λ/μ 的比值）来自"真实进球为主"的 Dixon-Coles：终结能力是可持续的球队特质，胜平负用真实进球最准；
- 总进球（λ+μ）来自"射正/射门/角球代理为主"的 Dixon-Coles：机会数量比进球稳定，大小球明显更准；
- 两个模型都可以加"身价先验"：岭惩罚不再把球队拉向联赛平均，而是拉向 β × 相对 log 身价（Transfermarkt）；
- 总进球模型在拟合后用近期实际进球校准整体水平（修正系统性少算进球）。

逐周前推回测（2013-2026，检验期 2022-23 起）：法甲胜平负 log loss 0.9966 → 0.9938，大小 2.5 0.6835 → 0.6797；
法乙大小 2.5 0.6927 → 0.6901。参数在 config.yaml 的 model.split 下，按联赛设置。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .dixon_coles import DCParams, fit_dixon_coles

STAT_COLS = {"xg": ("hxg", "axg"), "sot": ("hst", "ast"), "shots": ("hs", "as_"), "corners": ("hc", "ac")}


@dataclass
class CoreSpec:
    weights: dict = field(default_factory=lambda: {"goals": 0.3, "sot": 0.7})
    xi: float = 0.003
    ridge: float = 1.0
    window_days: int = 1100
    conv_half_life: float = 365.0
    level_half_life: float | None = None
    value_beta: tuple = (0.0, 0.0)
    # 审计第 4 批实验开关（默认都不生效，输出与以前逐位相同）：
    # carry_beta（E1）：升降级球队的先验 = 通用先验 + β ×（上赛季在另一个联赛的评级 − 同批升降级球队的平均），见 carry_priors；
    # novalue_ridge（E8）：本季新面孔里没有身价先验的球队（如 2026-27 的 Le Mans、Troyes）用这个岭惩罚代替 ridge
    carry_beta: float = 0.0
    novalue_ridge: float | None = None

    @classmethod
    def from_cfg(cls, d: dict | None) -> "CoreSpec":
        d = dict(d or {})
        if "value_beta" in d and d["value_beta"] is not None:
            d["value_beta"] = tuple(float(x) for x in d["value_beta"])
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def proxy_goals(lg: pd.DataFrame, ref: pd.Timestamp, weights: dict, conv_half_life: float = 365.0):
    """多代理"有效进球"：Σ w_x · k_x · x，x ∈ {进球, xG, 射正, 射门, 角球}。

    k_x = 近期加权的"每单位 x 对应的进球数"，所以每个代理单独都是进球的无偏（均值）估计；
    某场缺某项统计时，按其余项的权重重新归一化（例如老赛季没有 xG、法乙早年没有射门数据）。
    """
    hg, ag = lg["hg"].to_numpy(float), lg["ag"].to_numpy(float)
    days = (ref - lg["date"]).dt.days.to_numpy(float)
    wt = np.exp(-np.log(2) / conv_half_life * np.maximum(days, 0))
    wg = float(weights.get("goals", 0.0))
    num_h, num_a = wg * hg, wg * ag
    den_h = np.full(len(lg), wg)
    den_a = den_h.copy()
    for name, (hc, ac) in STAT_COLS.items():
        w = float(weights.get(name, 0.0))
        if w <= 0 or hc not in lg or ac not in lg:
            continue
        xh, xa = lg[hc].to_numpy(float), lg[ac].to_numpy(float)
        ok = np.isfinite(xh) & np.isfinite(xa)
        if not ok.any():
            continue
        k = (wt[ok] * (hg[ok] + ag[ok])).sum() / max((wt[ok] * (xh[ok] + xa[ok])).sum(), 1e-9)
        num_h = num_h + np.where(ok, w * k * np.nan_to_num(xh), 0.0)
        num_a = num_a + np.where(ok, w * k * np.nan_to_num(xa), 0.0)
        den_h = den_h + np.where(ok, w, 0.0)
        den_a = den_a + np.where(ok, w, 0.0)
    heff = np.where(den_h > 0, num_h / np.maximum(den_h, 1e-12), hg)
    aeff = np.where(den_a > 0, num_a / np.maximum(den_a, 1e-12), ag)
    return heff, aeff


def value_priors(rel_log_value: dict, beta: tuple) -> dict:
    """{球队: (β_攻 × v, β_防 × v)}，v = 相对 log 身价（已对本联赛本赛季各队去均值）。"""
    ba, bd = beta
    if not ba and not bd:
        return {}
    return {t: (ba * v, bd * v) for t, v in rel_log_value.items()}


def fit_core(spec: CoreSpec, league_df: pd.DataFrame, ref, league: str, prior_means: dict | None = None,
             value_rel: dict | None = None) -> DCParams:
    """拟合一个联赛的一个子模型。league_df：该联赛已赛比赛（含 hg/ag 及可选统计列）。

    prior_means：升班马等的通用先验；value_rel：相对 log 身价（有身价的球队先验改用身价先验）。
    """
    ref = pd.Timestamp(ref)
    lg = league_df[(league_df["date"] < ref) & (league_df["date"] >= ref - pd.Timedelta(days=spec.window_days))].copy()
    lg = lg.dropna(subset=["hg", "ag"])
    lg["heff"], lg["aeff"] = proxy_goals(lg, ref, spec.weights, spec.conv_half_life)
    pm = dict(prior_means or {})
    vp = value_priors(value_rel or {}, spec.value_beta)
    pm.update(vp)
    ridge_by_team = None
    if spec.novalue_ridge is not None and vp:
        # 新面孔（prior_means 里的球队）中没有身价先验的：单独的岭惩罚（审计 E8；没有身价先验的联赛不受影响）
        ridge_by_team = {t: float(spec.novalue_ridge) for t in (prior_means or {}) if t not in vp} or None
    params = fit_dixon_coles(lg, ref, league, xi=spec.xi, ridge=spec.ridge, window_days=spec.window_days,
                             prior_means=pm, heff_col="heff", aeff_col="aeff", ridge_by_team=ridge_by_team)
    if spec.level_half_life:
        # 用实际进球（不是有效进球）在近期比赛上校准整体进球水平
        days = (ref - lg["date"]).dt.days.to_numpy(float)
        w = np.exp(-np.log(2) / spec.level_half_life * days)
        eg = np.array([params.expected_goals(h, a) for h, a in zip(lg["home"], lg["away"])])
        s = (w * (lg["hg"] + lg["ag"])).sum() / max((w * eg.sum(axis=1)).sum(), 1e-9)
        params.intercept += float(np.log(s))
    return params


CARRY_ORIGIN = {"F1": "from_below", "F2": "from_above"}  # 哪一类新面孔在另一个联赛有评级（法甲升班马来自法乙，法乙降级队来自法甲）


def carry_reference_date(season: int) -> pd.Timestamp:
    """跨联赛评级的拟合日：season 年 7 月 1 日（上赛季已结束、本赛季还没开始；法乙最早 7 月下旬开赛）。"""
    return pd.Timestamp(int(season), 7, 1)


def carry_priors(played: pd.DataFrame, league: str, season: int, prior_means: dict, origins: dict,
                 other_league: str, other_spec: "CoreSpec", beta: float, other_value_rel: dict | None = None,
                 cache: dict | None = None, cache_key=None) -> dict:
    """审计 E1：升降级球队的先验均值 = 通用先验 + β ×（上赛季在另一个联赛的评级 − 同批升降级球队的平均评级）。

    - played：已赛比赛（所有联赛）；另一个联赛的评级 = 本赛季开始前（carry_reference_date）只用那之前的比赛、按另一个联赛
      自己的子模型设定（other_spec）拟合；other_value_rel：那个联赛（有身价先验时）的相对 log 身价；
    - 只区分同一批升降级球队之间的强弱：平均水平仍是通用先验（prior_means 里的值）；
    - 法甲：来自法乙的升班马（from_below）；法乙：来自法甲的降级队（from_above）。从 National 升上来的球队没有评级，保持通用先验；
    - β ≤ 0、另一个联赛拟合不了、或同批里有评级的不足 1 队时返回 prior_means 原样。
    cache / cache_key：同一个赛季的另一个联赛评级只拟合一次（逐周前推里每周都会调用）。"""
    out = dict(prior_means)
    if beta <= 0 or not origins:
        return out
    want = CARRY_ORIGIN.get(league)
    movers = [t for t, o in origins.items() if o == want and t in out]
    if not movers:
        return out
    po = None
    if cache is not None and cache_key in cache:
        po = cache[cache_key]
    else:
        ref = carry_reference_date(season)
        lg_o = played[(played["league"] == other_league) & (played["date"] < ref)]
        try:
            po = fit_core(other_spec, lg_o, ref, other_league, prior_means={}, value_rel=other_value_rel or {})
        except ValueError:
            po = None
        if cache is not None:
            cache[cache_key] = po
    if po is None:
        return out
    rated = [t for t in movers if po.has_team(t)]
    if not rated:
        return out
    ra = np.array([po.team_rating(t)[0] for t in rated])
    rd = np.array([po.team_rating(t)[1] for t in rated])
    for t, a, d in zip(rated, ra, rd):
        a0, d0 = out[t]
        out[t] = (float(a0 + beta * (a - ra.mean())), float(d0 + beta * (d - rd.mean())))
    return out


class SplitModel:
    """两个子模型的组合，接口与 DCParams 相同（expected_goals、rho、has_team、prior_means 等）。"""

    def __init__(self, sup: DCParams, tot: DCParams, sup_spec: CoreSpec | None = None,
                 tot_spec: CoreSpec | None = None):
        self.sup, self.tot = sup, tot
        self.sup_spec, self.tot_spec = sup_spec or CoreSpec(), tot_spec or CoreSpec()
        self.league = sup.league
        self.ref_date = sup.ref_date

    def set_prior(self, team: str, generic: tuple, rel_value: float | None = None) -> None:
        """没有比赛数据的球队（如赛季初的升班马）：有身价用身价先验，否则用通用先验。两个子模型的 β 不同。"""
        for sub, spec in ((self.sup, self.sup_spec), (self.tot, self.tot_spec)):
            if rel_value is not None and any(spec.value_beta):
                sub.prior_means[team] = (spec.value_beta[0] * rel_value, spec.value_beta[1] * rel_value)
            else:
                sub.prior_means[team] = tuple(generic)

    @property
    def prior_means(self) -> dict:
        return self.sup.prior_means

    @property
    def rho(self) -> float:
        return self.sup.rho

    @property
    def home_adv(self) -> float:
        return self.sup.home_adv

    @property
    def n_matches(self) -> int:
        return self.sup.n_matches

    @property
    def intercept(self) -> float:
        return self.sup.intercept

    @property
    def converged(self) -> bool:
        return self.sup.converged and self.tot.converged

    def has_team(self, team: str) -> bool:
        return self.sup.has_team(team)

    def team_rating(self, team: str) -> tuple[float, float]:
        return self.sup.team_rating(team)

    def expected_goals(self, home: str, away: str, neutral: bool = False) -> tuple[float, float]:
        ls, ms = self.sup.expected_goals(home, away, neutral)
        lt, mt = self.tot.expected_goals(home, away, neutral)
        s = math.log(ls / ms)
        total = lt + mt
        mu = total / (1 + math.exp(s))
        return float(total - mu), float(mu)

    def ratings_table(self) -> pd.DataFrame:
        """强弱子模型的攻防评分，加上总进球子模型下"对联赛平均对手"的场均进球/失球（主客平均）。"""
        df = self.sup.ratings_table()
        gf, ga = [], []
        for t in df["team"]:
            a, d = self.tot.team_rating(t)
            base = math.exp(self.tot.intercept + self.tot.home_adv / 2)
            gf.append(base * math.exp(a))
            ga.append(base * math.exp(-d))
        df["exp_gf"], df["exp_ga"] = gf, ga
        return df


def apply_style(lam: float, mu: float, style: dict | None) -> tuple[float, float]:
    """联赛风格校准（按联赛在开发期拟合）：s = ln(λ/μ)，T = λ+μ；
    s' = home_shift + sup_scale·s（额外主场优势、强弱拉伸），T' = T·e^goal_bias（总进球偏差）。默认全为不变。"""
    if not style:
        return lam, mu
    a = float(style.get("home_shift", 0.0))
    k = float(style.get("sup_scale", 1.0))
    b = float(style.get("goal_bias", 0.0))
    if a == 0.0 and k == 1.0 and b == 0.0:
        return lam, mu
    s2 = a + k * math.log(lam / mu)
    total = (lam + mu) * math.exp(b)
    mu2 = total / (1 + math.exp(s2))
    return float(total - mu2), float(mu2)
