"""伤停信息值多少：复现 2026-12-08 的检验，并重估缺阵系数 β（命令 `absence-study`）。

1. 当前模型（含西班牙专项）的滚动回测预测（只用当时之前的数据）。
2. ESPN 比赛大名单 → 每场每队“常规首发没进大名单”的份额 sq_att / sq_def（absence.squad_absences，
   和实盘 usual_xi 同一定义）。这相当于“赛前一天把大名单和伤停全部读准”的上限。
3. 逐季扩展窗口估计 β（只用往季），看样本外准确度；再在 Polymarket 真实成交价上按当前下注规则回测。
4. 全样本估计 β 和自助法标准误，供 config 的 adjustments.beta_att / beta_def 使用。
5. 常规首发进了大名单但没首发（坐替补席，多半是轮换）：和“没进大名单”一起估计，看它相当于缺阵的几成，
   供 adjustments.status_p_out.rotation_risk 使用。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .model.absence import squad_absences
from .model.score_matrix import score_matrices

COVID = (pd.Timestamp("2020-06-01"), pd.Timestamp("2021-06-30"))


def attach(preds: pd.DataFrame, lineups: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    sq = squad_absences(lineups, events)
    ev = events[["event_id", "div", "kickoff", "home", "away"]].copy()
    ev["date"] = pd.to_datetime(ev["kickoff"], utc=True).dt.tz_convert("Europe/Madrid").dt.tz_localize(None).dt.normalize()
    for side, pre in (("home", "h"), ("away", "a")):
        x = sq[sq["side"] == side].set_index("event_id")[["sq_att", "sq_def", "bn_att", "bn_def"]].add_prefix(f"{pre}_")
        ev = ev.join(x, on="event_id")
    P = preds.reset_index(drop=True).copy()
    P["_i"] = P.index
    best = {}
    for shift in (0, -1, 1):
        m = P.merge(ev.assign(date=ev["date"] + pd.Timedelta(days=shift)).drop(columns=["kickoff", "event_id"]),
                    on=["div", "home", "away", "date"], how="inner")
        for _, r in m.iterrows():
            best.setdefault(r["_i"], r)
    X = pd.DataFrame.from_dict(best, orient="index").sort_index().drop(columns=["_i"])
    X = X.dropna(subset=["h_sq_att", "a_sq_att", "h_sq_def", "a_sq_def"])
    X["season"] = np.where(X["date"].dt.month >= 7, X["date"].dt.year, X["date"].dt.year - 1)
    X["covid"] = ((X["date"] >= COVID[0]) & (X["date"] <= COVID[1])).astype(float)
    return X.reset_index(drop=True)


def _features(D: pd.DataFrame, bench: bool) -> tuple[np.ndarray, np.ndarray]:
    h, a = ["h_sq_att", "a_sq_def"], ["a_sq_att", "h_sq_def"]
    if bench:
        h, a = h + ["h_bn_att", "a_bn_def"], a + ["a_bn_att", "h_bn_def"]
    return D[h].to_numpy(float), D[a].to_numpy(float)


def fit_beta(D: pd.DataFrame, ridge: float = 5.0, bench: bool = False) -> np.ndarray:
    """y ~ Poisson(λ·exp(b0·本队进攻缺阵 + b1·对手防守缺阵 [+ b2·本队进攻坐替补 + b3·对手防守坐替补]))，
    主客两个方程共用系数。返回 (b0, b1[, b2, b3])，b0、b2 应为负。"""
    Fh, Fa = _features(D, bench)
    yh, ya = D["hg"].to_numpy(float), D["ag"].to_numpy(float)
    oh, oa = np.log(D["lh"].to_numpy(float)), np.log(D["la"].to_numpy(float))
    w = 1 - D["covid"].to_numpy(float)

    def f(b):
        eh, ea = oh + Fh @ b, oa + Fa @ b
        return -(w * (yh * eh - np.exp(eh) + ya * ea - np.exp(ea))).sum() + ridge * (b ** 2).sum()

    return minimize(f, np.zeros(Fh.shape[1]), method="L-BFGS-B").x


def adjusted(D: pd.DataFrame, b: np.ndarray) -> pd.DataFrame:
    Fh, Fa = _features(D, len(b) == 4)
    out = D.copy()
    out["lh"] = D["lh"] * np.exp(Fh @ np.asarray(b, float))
    out["la"] = D["la"] * np.exp(Fa @ np.asarray(b, float))
    return out


def _scores(D: pd.DataFrame) -> pd.DataFrame:
    M = score_matrices(D["lh"], D["la"], D["rho"], D["draw_infl"], 10, D.get("btts_tilt", 0.0))
    hg = np.minimum(D["hg"].to_numpy(int), 10); ag = np.minimum(D["ag"].to_numpy(int), 10)
    i, j = np.indices(M.shape[1:])
    P = np.stack([(M * (i > j)).sum((1, 2)), (M * (i == j)).sum((1, 2)), (M * (i < j)).sum((1, 2))], 1)
    res = np.select([hg > ag, hg == ag], [0, 1], 2)
    O = np.eye(3)[res]
    rps = ((np.cumsum(P, 1)[:, :2] - np.cumsum(O, 1)[:, :2]) ** 2).sum(1) / 2
    ll = -np.log(np.clip(P[np.arange(len(P)), res], 1e-12, 1))
    po = (M * (i + j > 2.5)).sum((1, 2)); yo = (hg + ag) > 2.5
    llo = -(yo * np.log(po) + (1 - yo) * np.log(1 - po))
    return pd.DataFrame({"rps": rps, "ll1x2": ll, "ll_o25": llo})


def run(preds: pd.DataFrame, lineups: pd.DataFrame, events: pd.DataFrame, pm_hist: pd.DataFrame | None = None,
        bet_kwargs: dict | None = None, first_test_season: int = 2021, ridge: float = 5.0, n_boot: int = 50) -> dict:
    from . import backtest as bt
    X = attach(preds, lineups, events)
    X = X.dropna(subset=["h_bn_att", "a_bn_att", "h_bn_def", "a_bn_def"])
    parts, parts_bn, coefs = [], [], []
    for s in sorted(X["season"].unique()):
        if s < first_test_season:
            continue
        tr, te = X[X["season"] < s], X[X["season"] == s]
        b = fit_beta(tr, ridge)
        b4 = fit_beta(tr, ridge, bench=True)
        parts.append(adjusted(te, b))
        parts_bn.append(adjusted(te, b4))
        coefs.append({"赛季": f"{s}/{str(s + 1)[2:]}", "beta_att": round(-b[0], 3), "beta_def": round(b[1], 3),
                      "替补_att": round(-b4[2], 3), "替补_def": round(b4[3], 3)})
    A = pd.concat(parts).sort_index()                 # 和 B 逐场对齐（同一个索引）
    A4 = pd.concat(parts_bn).sort_index()
    B = X.loc[A.index]

    def _acc(new, old):
        d = _scores(new).set_axis(new.index) - _scores(old).set_axis(old.index)
        rows = []
        for g, x in list(d.groupby(old["div"])) + [("合计", d)]:
            rows.append({"联赛": g, "场次": len(x), **{k: f"{x[k].mean() * 1000:+.2f}±{x[k].std() / np.sqrt(len(x)) * 1000:.2f}"
                                                    for k in ("rps", "ll1x2", "ll_o25")}})
        return pd.DataFrame(rows)

    b_all = fit_beta(X, ridge)
    b4_all = fit_beta(X, ridge, bench=True)
    rng = np.random.default_rng(0)
    idx = [rng.integers(0, len(X), len(X)) for _ in range(n_boot)]
    boots = np.array([fit_beta(X.iloc[i], ridge) for i in idx])
    boots4 = np.array([fit_beta(X.iloc[i], ridge, bench=True) for i in idx])
    r_att, r_def = boots4[:, 2] / boots4[:, 0], boots4[:, 3] / boots4[:, 1]
    starters = X[["h_bn_att", "a_bn_att"]].to_numpy().ravel()
    out = {"n": len(X), "coefs": pd.DataFrame(coefs), "accuracy": _acc(A, B),
           "beta_att": float(-b_all[0]), "beta_def": float(b_all[1]),
           "se_att": float(boots[:, 0].std()), "se_def": float(boots[:, 1].std()),
           # 坐替补：和“没进大名单”一起估计；ratio = 坐替补的影响 / 没进大名单的影响
           "bench": {"beta_att": float(-b4_all[2]), "beta_def": float(b4_all[3]),
                     "se_att": float(boots4[:, 2].std()), "se_def": float(boots4[:, 3].std()),
                     "absent_att": float(-b4_all[0]), "absent_def": float(b4_all[1]),
                     "ratio_att": float(b4_all[2] / b4_all[0]), "ratio_def": float(b4_all[3] / b4_all[1]),
                     "ratio_att_se": float(r_att.std()), "ratio_def_se": float(r_def.std()),
                     "share_any": float((starters > 0).mean()), "mean_share": float(starters.mean()),
                     "accuracy": _acc(A4, A)}}
    if pm_hist is not None and not pm_hist.empty:
        kw = bet_kwargs or {}
        rows = []
        since = pd.Timestamp(pm_hist["kickoff"].min()).tz_localize(None) - pd.Timedelta(days=3) \
            if pd.Timestamp(pm_hist["kickoff"].min()).tzinfo else pd.Timestamp(pm_hist["kickoff"].min())
        for label, D in (("不加缺阵", B), ("加缺阵（样本外系数）", A)):
            D = D[D["date"] >= since]
            st = bt.polymarket_study(pm_hist, D, kw.get("min_gap", 0.025), kw.get("min_ev", 0.04),
                                     tuple(kw.get("prob_range", (0.5, 0.65))), sides=kw.get("sides", "first"))
            bets = st["bets"]
            for hz, g in bets.groupby("下单", sort=False):
                n, p, hit = len(g), g["p"].mean(), g["y"].mean()
                se = (p * (1 - p) / n) ** 0.5 if n else float("nan")
                rows.append({"模型": label, "下单": hz, "笔数": n, "买入价": f"{p:.1%}",
                             "实际命中": f"{hit:.1%}（{(hit - p) * 100:+.1f}±{196 * se:.1f}）",
                             "挂单收益": f"{g['pnl_maker'].mean():+.1%}", "吃单收益": f"{g['pnl_taker'].mean():+.1%}"})
        out["polymarket"] = pd.DataFrame(rows)
    return out
