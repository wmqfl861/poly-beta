"""球员层回测：用 ESPN 的真实大名单检验"阵容强度修正"，并估计它该占多大权重。

对每场比赛，只用这场之前的数据（逐场前推，没有未来信息）：
  - 球员价值：进攻 = 每 90 分钟产出（进球 + 0.75 助攻 + 0.1 射正）向位置均值收缩；
             防守 = 位置权重，变体 "pm" 再乘上"在场时球队每 90 分钟丢球"相对全队的比值（收缩）；
  - 基准阵容：该队此前比赛的出场分钟占比（按时间衰减），即 Dixon-Coles 评分"见过"的阵容；
  - 两种本场阵容：
      oracle：实际首发 + 替补（开球前约 1 小时公布）；
      pre   ：赛前推断（红牌/黄牌停赛 + 主力上一场不在大名单），赛前几天就知道；
  - Δ = log(本场强度 / 基准强度)，λ' = λ·exp(κ_a·Δatt_主 − κ_d·Δdef_客)，μ' 同理。

然后：
  1. 用比分似然估计 κ_a、κ_d，看 log loss 是否下降（似然比检验）；
  2. 用收盘赔率反推的 λ 回归 Δ：市场对阵容信息的反应有多大（"市场的 κ"）；
  3. 看 pre 信息能否预测开盘 → 收盘的盘口移动（开盘时市场是否已经消化）。
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from ..data.espn import AvailabilityRules, infer_availability
from ..model.lineup import DEF_POS_WEIGHT
from ..model.market_blend import implied_params
from ..model.markets import MarketPricer, score_matrix

log = logging.getLogger(__name__)


@dataclass
class PlayerLayerConfig:
    xi: float = 0.003            # 球员价值与基准出场占比的时间衰减（每天），与 Dixon-Coles 一致
    k90: float = 8.0             # 进攻产出向位置均值收缩（单位：90 分钟）
    k90_def: float = 15.0        # "在场丢球率"收缩（变体 pm）
    gamma_def: float = 1.0       # 在场丢球率比值 → 防守价值的指数（变体 pm）
    starter_share: float = 0.88
    replacement_ratio: float = 0.9
    lookback_days: int = 420
    variant: str = "prod"        # prod：防守只按位置；pm：防守再乘在场丢球率


def prepare_rows(frames: list[pd.DataFrame]) -> pd.DataFrame:
    rows = pd.concat([f for f in frames if f is not None and not f.empty], ignore_index=True)
    rows = rows.drop_duplicates(["event_id", "player_id"])
    rows["date"] = pd.to_datetime(rows["date"], utc=True)
    rows["prod"] = rows["goals"] + 0.75 * rows["assists"] + 0.10 * rows["shots_on"]
    for c in ("gf_on", "ga_on", "team_gf", "team_ga"):
        if c not in rows:
            rows[c] = 0.0
    rows["played"] = rows["minutes"] > 0
    return rows.sort_values("date").reset_index(drop=True)


def player_values(prior: pd.DataFrame, asof: pd.Timestamp, cfg: PlayerLayerConfig) -> pd.DataFrame:
    """asof 之前的全部比赛（任何球队）→ 每名球员的 v_att、v_def、位置。"""
    p = prior[prior["date"] >= asof - pd.Timedelta(days=cfg.lookback_days)]
    if p.empty:
        return pd.DataFrame(columns=["pos", "v_att", "v_def", "wmin90"])
    age = (asof - p["date"]).dt.total_seconds() / 86400
    w = np.exp(-cfg.xi * age.to_numpy())
    d = pd.DataFrame({"player_id": p["player_id"].to_numpy(), "w": w,
                      "wmin90": w * p["minutes"].to_numpy() / 90.0, "wprod": w * p["prod"].to_numpy(),
                      "wga": w * p["ga_on"].to_numpy(),
                      "wteam_ga": w * p["team_ga"].to_numpy() * p["played"].to_numpy(),
                      "wplayed": w * p["played"].to_numpy()})
    g = d.groupby("player_id").sum()
    pos = (prior.dropna(subset=["position"]).groupby("player_id")["position"]
           .agg(lambda s: s.value_counts().index[0]))
    g["pos"] = pos.reindex(g.index).fillna("M")
    rate = (g.groupby("pos")["wprod"].sum() / g.groupby("pos")["wmin90"].sum().clip(lower=1e-9)).to_dict()
    overall = g["wprod"].sum() / max(g["wmin90"].sum(), 1e-9)
    mu = g["pos"].map(lambda x: rate.get(x, overall))
    g["v_att"] = (g["wprod"] + cfg.k90 * mu) / (g["wmin90"] + cfg.k90)
    g["v_def"] = g["pos"].map(DEF_POS_WEIGHT).fillna(0.8)
    if cfg.variant == "pm":
        team_rate = (g["wteam_ga"] / g["wplayed"].clip(lower=1e-9)).where(g["wplayed"] > 0)
        lg_rate = float((g["wteam_ga"].sum()) / max(g["wplayed"].sum(), 1e-9))
        tr = team_rate.fillna(lg_rate).clip(lower=0.3)
        ratio = (g["wga"] + cfg.k90_def * tr) / ((g["wmin90"] + cfg.k90_def) * tr)
        g["v_def"] = g["v_def"] * ratio.clip(0.5, 2.0) ** (-cfg.gamma_def)
    return g[["pos", "v_att", "v_def", "wmin90"]]


def team_presence(prior_team: pd.DataFrame, asof: pd.Timestamp, cfg: PlayerLayerConfig) -> pd.Series:
    """该队此前比赛里每名球员的平均出场占比（按比赛时间衰减加权）。"""
    p = prior_team[prior_team["date"] >= asof - pd.Timedelta(days=cfg.lookback_days)]
    if p.empty:
        return pd.Series(dtype=float)
    m = p.groupby("event_id")["date"].first()
    wm = np.exp(-cfg.xi * (asof - m).dt.total_seconds().to_numpy() / 86400)
    wmap = dict(zip(m.index, wm))
    share = p["minutes"] / 90.0 * p["event_id"].map(wmap)
    return share.groupby(p["player_id"]).sum() / wm.sum()


def _replacement(vals: pd.DataFrame, presence: pd.Series, cfg: PlayerLayerConfig) -> dict:
    out = {}
    v = vals.reindex(presence.index).dropna(subset=["v_att"])
    v = v.assign(pres=presence.reindex(v.index))
    for pos in ("G", "D", "M", "F"):
        g = v[v["pos"] == pos]
        regs = g[g["pres"] >= 0.5]
        reg_a = float(regs["v_att"].mean()) if len(regs) else (float(g["v_att"].mean()) if len(g) else np.nan)
        reg_d = float(regs["v_def"].mean()) if len(regs) else (float(g["v_def"].mean()) if len(g) else np.nan)
        bk = g[(g["pres"] < 0.3) & (g["pres"] > 0)]
        ra = float(np.average(bk["v_att"], weights=bk["pres"])) if len(bk) else np.nan
        rd = float(np.average(bk["v_def"], weights=bk["pres"])) if len(bk) else np.nan
        cap_a, cap_d = cfg.replacement_ratio * reg_a, cfg.replacement_ratio * reg_d
        ra = cap_a if not np.isfinite(ra) else min(ra, cap_a) if np.isfinite(cap_a) else ra
        rd = cap_d if not np.isfinite(rd) else min(rd, cap_d) if np.isfinite(cap_d) else rd
        out[pos] = (ra, rd)
    # 某位置完全没有数据时用全队均值的 0.85
    fa = float(v["v_att"].mean()) * 0.85 if len(v) else 0.1
    fd = float(v["v_def"].mean()) * 0.85 if len(v) else 0.8
    return {k: (a if np.isfinite(a) else fa, d if np.isfinite(d) else fd) for k, (a, d) in out.items()}


def _value(pid, vals: pd.DataFrame, repl: dict, pos_hint: dict, presence: pd.Series,
           backup_presence: float = 0.35) -> tuple[float, float]:
    """球员价值；在本队出场占比低的（替补、新援）不超过本队该位置的替补水平——与线上的 _capped_values 一致，
    防止"零分钟球员 = 联赛位置均值"让弱队的替补看起来比主力还强。"""
    if pid in vals.index:
        a, dd = float(vals.at[pid, "v_att"]), float(vals.at[pid, "v_def"])
        pos = vals.at[pid, "pos"]
    else:
        pos = pos_hint.get(pid) or "M"
        a, dd = repl.get(pos, repl["M"])
    if float(presence.get(pid, 0.0)) < backup_presence:
        ra, rd = repl.get(pos, repl["M"])
        a, dd = min(a, ra), min(dd, rd)
    return a, dd


def _strength(ids, weights, vals: pd.DataFrame, repl: dict, pos_hint: dict, presence: pd.Series) -> tuple[float, float]:
    num_a = num_d = den = 0.0
    for pid, w in zip(ids, weights):
        if w <= 0:
            continue
        a, dd = _value(pid, vals, repl, pos_hint, presence)
        num_a += w * a
        num_d += w * dd
        den += w
    return (num_a / den, num_d / den) if den > 0 else (np.nan, np.nan)


def team_deltas(rows: pd.DataFrame, prior: pd.DataFrame, vals: pd.DataFrame, event_id: str, team: str,
                kickoff: pd.Timestamp, cfg: PlayerLayerConfig, rules: AvailabilityRules) -> dict | None:
    prior_team = prior[prior["team"] == team]
    pres = team_presence(prior_team, kickoff, cfg)
    pres = pres[pres > 0]
    if len(pres) < 11:
        return None
    repl = _replacement(vals, pres, cfg)
    pos_hint = dict(zip(prior_team["player_id"], prior_team["position"]))
    base_a, base_d = _strength(pres.index, pres.to_numpy(), vals, repl, pos_hint, pres)
    # oracle：实际首发 + 替补
    m = rows[(rows["event_id"] == event_id) & (rows["team"] == team)]
    starters = m.loc[m["starter"], "player_id"].tolist()
    out = {"n_start": len(starters)}
    if len(starters) >= 10:
        # 与线上一致：首发 11 人平均 × starter_share + 该队平时替补贡献（= 基准）×（1 − starter_share）
        hint = {**pos_hint, **dict(zip(m["player_id"], m["position"]))}
        sa, sd = _strength(starters, [1.0] * len(starters), vals, repl, hint, pres)
        oa = cfg.starter_share * sa + (1 - cfg.starter_share) * base_a
        od = cfg.starter_share * sd + (1 - cfg.starter_share) * base_d
        out["d_att_or"], out["d_def_or"] = math.log(oa / base_a), math.log(od / base_d)
    # pre：赛前推断（停赛规则 + 主力上一场不在大名单）
    squad = pd.DataFrame({"player_id": pres.index, "presence": pres.to_numpy()})
    av = infer_availability(prior, team, kickoff, squad, rules)
    pis = np.array([av.get(int(pid), {}).get("pi", 1.0) for pid in pres.index])
    num_a = num_d = 0.0
    for pid, p, pi in zip(pres.index, pres.to_numpy(), pis):
        a, dd = _value(pid, vals, repl, pos_hint, pres)
        ra, rd = repl.get(vals.at[pid, "pos"] if pid in vals.index else (pos_hint.get(pid) or "M"), repl["M"])
        ra, rd = min(ra, a), min(rd, dd)  # 缺阵不会让球队变强
        num_a += p * (pi * a + (1 - pi) * ra)
        num_d += p * (pi * dd + (1 - pi) * rd)
    pa, pd_ = num_a / pres.sum(), num_d / pres.sum()
    out["d_att_pre"], out["d_def_pre"] = math.log(pa / base_a), math.log(pd_ / base_d)
    out["n_flags"] = len(av)
    return out


def build_dataset(rows: pd.DataFrame, events: pd.DataFrame, preds: pd.DataFrame, start, cfg: PlayerLayerConfig,
                  rules: AvailabilityRules | None = None) -> pd.DataFrame:
    """events：ESPN 已完赛联赛比赛；preds：walk_forward 的逐场输出（同一联赛）。"""
    rules = rules or AvailabilityRules()
    ev = events[events["completed"] & events["home"].notna() & events["away"].notna()].copy()
    ev["day"] = pd.to_datetime(ev["kickoff"].dt.tz_convert("Europe/Paris").dt.date)
    pr = preds.copy()
    pr["day"] = pd.to_datetime(pr["date"])
    j = ev.merge(pr, on=["day", "home", "away"], how="inner", suffixes=("", "_p"))
    j = j[j["kickoff"] >= pd.Timestamp(start, tz="UTC")].sort_values("kickoff")
    out = []
    vals_cache: dict = {}
    for r in j.itertuples(index=False):
        day0 = r.kickoff.normalize()
        prior = rows[rows["date"] < day0]
        if day0 not in vals_cache:
            vals_cache[day0] = player_values(prior, day0, cfg)
        vals = vals_cache[day0]
        dh = team_deltas(rows, prior, vals, r.event_id, r.home, r.kickoff, cfg, rules)
        da = team_deltas(rows, prior, vals, r.event_id, r.away, r.kickoff, cfg, rules)
        if dh is None or da is None:
            continue
        rec = {"event_id": r.event_id, "kickoff": r.kickoff, "home": r.home, "away": r.away, "hg": r.hg, "ag": r.ag,
               "lam": r.lam, "mu": r.mu}
        for c in ("open_ph", "open_pd", "open_pa", "open_po25", "close_ph", "close_pd", "close_pa", "close_po25"):
            rec[c] = getattr(r, c, np.nan)
        for k, v in dh.items():
            rec[f"h_{k}"] = v
        for k, v in da.items():
            rec[f"a_{k}"] = v
        out.append(rec)
    return pd.DataFrame(out)


# ---------------- 估计与检验 ----------------
def _match_ll(lam, mu, rho, hg, ag, max_goals=10) -> float:
    P = score_matrix(lam, mu, rho, max_goals)
    i, j = int(min(hg, max_goals)), int(min(ag, max_goals))
    return float(np.log(max(P[i, j], 1e-12)))


def _x12(lam, mu, rho):
    pr = MarketPricer(score_matrix(lam, mu, rho))
    return pr.home_win, pr.draw, pr.away_win


def fit_kappa(df: pd.DataFrame, which: str = "or", rho: float = -0.02) -> dict:
    """比分似然估计 κ_a、κ_d；返回估计值、对数似然改进、似然比统计量与 1X2 log loss。"""
    d = df.dropna(subset=[f"h_d_att_{which}", f"a_d_att_{which}"]).reset_index(drop=True)
    if d.empty:
        return {}
    lam, mu = d["lam"].to_numpy(), d["mu"].to_numpy()
    hga, hgd = d[f"h_d_att_{which}"].to_numpy(), d[f"h_d_def_{which}"].to_numpy()
    aga, agd = d[f"a_d_att_{which}"].to_numpy(), d[f"a_d_def_{which}"].to_numpy()
    hg, ag = d["hg"].to_numpy(), d["ag"].to_numpy()

    def nll(k):
        ka, kd = k
        lh = lam * np.exp(ka * hga - kd * agd)
        la = mu * np.exp(ka * aga - kd * hgd)
        return -sum(_match_ll(a, b, rho, x, y) for a, b, x, y in zip(lh, la, hg, ag))

    base = nll((0.0, 0.0))
    res = minimize(nll, x0=np.array([0.5, 0.5]), method="L-BFGS-B", bounds=[(-2, 4), (-2, 4)])
    ka, kd = res.x
    # 轮廓似然的近似标准误：数值二阶导
    eps = 0.05
    se = []
    for idx in range(2):
        e = np.zeros(2)
        e[idx] = eps
        h2 = (nll(res.x + e) - 2 * res.fun + nll(res.x - e)) / eps ** 2
        se.append(float(1 / math.sqrt(h2)) if h2 > 0 else float("nan"))

    def x12_ll(ka_, kd_):
        tot = 0.0
        for a, b, x, y, h1, h2_, a1, a2 in zip(lam, mu, hg, ag, hga, hgd, aga, agd):
            ph, pdr, pa = _x12(a * math.exp(ka_ * h1 - kd_ * a2), b * math.exp(ka_ * a1 - kd_ * h2_), rho)
            p = ph if x > y else (pdr if x == y else pa)
            tot += -math.log(max(p, 1e-12))
        return tot / len(lam)

    return {"n": len(d), "kappa_att": round(float(ka), 3), "kappa_def": round(float(kd), 3),
            "se_att": round(se[0], 3), "se_def": round(se[1], 3),
            "ll_gain": round(float(base - res.fun), 2), "lr_stat": round(float(2 * (base - res.fun)), 2),
            "x12_logloss_base": round(x12_ll(0.0, 0.0), 4),
            "x12_logloss_fitted": round(x12_ll(float(ka), float(kd)), 4),
            "x12_logloss_prior_0.6": round(x12_ll(0.6, 0.6), 4)}


def market_lambdas(df: pd.DataFrame, rho: float, prefix: str) -> tuple[np.ndarray, np.ndarray]:
    lam_k, mu_k = [], []
    for r in df.itertuples(index=False):
        ph, pdr, pa, po = (getattr(r, f"{prefix}_ph"), getattr(r, f"{prefix}_pd"), getattr(r, f"{prefix}_pa"),
                           getattr(r, f"{prefix}_po25"))
        if not all(np.isfinite([ph, pdr, pa])):
            lam_k.append(np.nan)
            mu_k.append(np.nan)
            continue
        l, m, _ = implied_params(ph, pdr, pa, rho=rho, total_line=2.5 if np.isfinite(po) else None,
                                 p_over=po if np.isfinite(po) else None, total_prior=r.lam + r.mu)
        lam_k.append(l)
        mu_k.append(m)
    return np.array(lam_k), np.array(mu_k)


def market_reaction(df: pd.DataFrame, rho: float = -0.02) -> dict:
    """市场对阵容信息的反应。

    - close_vs_model：log(λ_收盘 / λ_模型) 对 (Δatt_本方, −Δdef_对手) 回归 —— 市场在收盘时给阵容多大权重；
    - move_on_surprise：log(λ_收盘 / λ_开盘) 对"实际首发相对赛前推断的意外"回归 —— 首发公布后市场怎么动；
    - move_on_pre：log(λ_收盘 / λ_开盘) 对赛前推断回归 —— 开盘时市场是否已经消化了赛前就知道的缺阵。
    """
    d = df.copy()
    lc, mc = market_lambdas(d, rho, "close")
    lo, mo = market_lambdas(d, rho, "open")
    recs = []
    for side, lk, lop, base, att, opp_def in (("home", lc, lo, d["lam"].to_numpy(), "h", "a"),
                                             ("away", mc, mo, d["mu"].to_numpy(), "a", "h")):
        recs.append(pd.DataFrame({
            "y_close_model": np.log(lk / base), "y_move": np.log(lk / lop),
            "x_or": d[f"{att}_d_att_or"].to_numpy() - d[f"{opp_def}_d_def_or"].to_numpy(),
            "x_pre": d[f"{att}_d_att_pre"].to_numpy() - d[f"{opp_def}_d_def_pre"].to_numpy()}))
    z = pd.concat(recs, ignore_index=True).replace([np.inf, -np.inf], np.nan).dropna()
    z["x_surprise"] = z["x_or"] - z["x_pre"]

    def ols(y, x):
        X = np.column_stack([np.ones(len(x)), x])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        s2 = resid @ resid / max(len(y) - 2, 1)
        cov = s2 * np.linalg.inv(X.T @ X)
        return {"slope": round(float(beta[1]), 3), "se": round(float(math.sqrt(cov[1, 1])), 3),
                "corr": round(float(np.corrcoef(x, y)[0, 1]), 3), "n": int(len(y))}

    return {"close_vs_model": ols(z["y_close_model"].to_numpy(), z["x_or"].to_numpy()),
            "move_on_surprise": ols(z["y_move"].to_numpy(), z["x_surprise"].to_numpy()),
            "move_on_pre": ols(z["y_move"].to_numpy(), z["x_pre"].to_numpy()),
            "sd_x_or": round(float(z["x_or"].std()), 4), "sd_x_pre": round(float(z["x_pre"].std()), 4),
            "sd_x_surprise": round(float(z["x_surprise"].std()), 4)}


def _ols(y: np.ndarray, X: np.ndarray, names: list[str]) -> dict:
    X1 = np.column_stack([np.ones(len(y))] + [X[:, i] for i in range(X.shape[1])])
    b, *_ = np.linalg.lstsq(X1, y, rcond=None)
    r = y - X1 @ b
    s2 = r @ r / max(len(y) - X1.shape[1], 1)
    cov = s2 * np.linalg.inv(X1.T @ X1)
    return {n: {"coef": round(float(b[i + 1]), 3), "se": round(float(math.sqrt(cov[i + 1, i + 1])), 3)}
            for i, n in enumerate(names)} | {"n": int(len(y))}


def market_regressions(df: pd.DataFrame, rho: float) -> dict:
    """攻、防分开的市场回归（见 market_reaction 的说明）。"""
    lc, mc = market_lambdas(df, rho, "close")
    lo, mo = market_lambdas(df, rho, "open")
    recs = []
    for lk, lop, base, s, o in ((lc, lo, df["lam"].to_numpy(), "h", "a"), (mc, mo, df["mu"].to_numpy(), "a", "h")):
        recs.append(pd.DataFrame({"y_cm": np.log(lk / base), "y_mv": np.log(lk / lop),
                                  "att_or": df[f"{s}_d_att_or"], "def_or": -df[f"{o}_d_def_or"],
                                  "att_pre": df[f"{s}_d_att_pre"], "def_pre": -df[f"{o}_d_def_pre"]}))
    z = pd.concat(recs, ignore_index=True).replace([np.inf, -np.inf], np.nan).dropna()
    z["att_sur"], z["def_sur"] = z["att_or"] - z["att_pre"], z["def_or"] - z["def_pre"]
    return {"close_vs_model": _ols(z["y_cm"].to_numpy(), z[["att_or", "def_or"]].to_numpy(), ["att", "def"]),
            "move_on_surprise": _ols(z["y_mv"].to_numpy(), z[["att_sur", "def_sur"]].to_numpy(), ["att", "def"]),
            "move_on_pre": _ols(z["y_mv"].to_numpy(), z[["att_pre", "def_pre"]].to_numpy(), ["att", "def"])}


def suggest_kappa(reg: dict) -> dict:
    """建议的 κ：市场对首发"意外"的反应系数（最干净的估计），截到 [0, 1]、取 0.05 的整数倍。"""
    mv = reg["move_on_surprise"]
    out = {}
    for k, name in (("att", "kappa_att"), ("def", "kappa_def")):
        c, se = mv[k]["coef"], mv[k]["se"]
        val = c if c > 2 * se else max(0.0, c) * 0.5  # 不显著时减半
        out[name] = round(round(min(1.0, max(0.0, val)) / 0.05) * 0.05, 2)
    return out


def run_player_research(cfg: dict, leagues: list[str], start: str, history: pd.DataFrame) -> dict:
    """完整流程：取 ESPN 本赛季 + 上赛季大名单 → 逐场前推 → κ 的似然估计与市场回归 → 建议值。"""
    from datetime import date as _date

    from ..backtest import walk_forward
    from ..config import league_model_params
    from ..data import football_data
    from ..data.espn import season_data
    from ..runner import make_espn

    es = make_espn(cfg)
    cur = football_data.current_season()
    rules = AvailabilityRules(absent_pi=float((cfg.get("player_data") or {}).get("absent_pi") or 0.62),
                              absent2_pi=float((cfg.get("player_data") or {}).get("absent2_pi") or 0.55))
    out = {}
    frames, events = [], {}
    for lg in leagues:
        evs = []
        for season, sday in ((cur - 1, _date(cur - 1, 9, 1)), (cur, None)):
            ev, pl = season_data(es, lg, _date(season, 7, 1), until=_date(season + 1, 6, 30) if sday else None,
                                 max_summaries=1000, season_day=sday)
            evs.append(ev)
            frames.append(pl)
        events[lg] = pd.concat(evs, ignore_index=True)
    rows = prepare_rows(frames)
    pcfg = PlayerLayerConfig()
    for lg in leagues:
        lp = league_model_params(cfg, lg)
        bt = walk_forward(history, lg, pd.Timestamp(start) - pd.Timedelta(days=7), xi=lp["xi"], ridge=lp["ridge"],
                          omega=lp["omega"], sot_weight=lp["sot_proxy_weight"], window_days=lp["window_days"])
        ds = build_dataset(rows, events[lg], bt, start, pcfg, rules)
        rho = -0.02 if lg == "F1" else 0.02
        reg = market_regressions(ds, rho)
        out[lg] = {"matches": int(len(ds)), "likelihood_fit": fit_kappa(ds, "or", rho), "market": reg,
                   "suggested": suggest_kappa(reg), "espn_calls": es.calls}
    return out
