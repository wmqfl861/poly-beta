"""修正层变体：合训 vs 分联赛训练、正则强弱。逐赛季前推训练（只用该赛季之前的数据）。
验证期 2019–21 选变体，检验期 2022 起确认。输入：lab_<PRE>_F1/F2.pkl（统计核心前推）+ match_features.pkl。"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from ligue_poly.model.residual import stack
from ligue_poly.research import model_lab as ml
from ligue_poly.model.markets import MarketPricer, score_matrix

PRE = sys.argv[1] if len(sys.argv) > 1 else "v3"
mf = pd.read_pickle(f"{DATA}/features_prod.pkl")
bt = pd.concat([pd.read_pickle(f"{DATA}/lab_{PRE}_{lg}.pkl") for lg in ("F1", "F2")])
df = bt.join(mf, how="left", rsuffix="_f")
S = stack(df)
S["season"] = np.r_[df["season"].to_numpy(), df["season"].to_numpy()]
S["league"] = np.r_[df["league"].to_numpy(), df["league"].to_numpy()]
COLS = [c for c in S.columns if not c.startswith("_") and c not in ("season", "league")]
BASE = dict(learning_rate=0.04, max_iter=250, max_leaf_nodes=8, min_samples_leaf=300, l2_regularization=2.0)
VARIANTS = {
    "joint": (BASE, False),
    "per_league": (BASE, True),
    "joint_strong_reg": (dict(learning_rate=0.03, max_iter=200, max_leaf_nodes=6, min_samples_leaf=500, l2_regularization=4.0), False),
    "joint_more": (dict(learning_rate=0.04, max_iter=400, max_leaf_nodes=12, min_samples_leaf=200, l2_regularization=2.0), False),
}


def run(params, per_league):
    pred = pd.Series(np.nan, index=pd.MultiIndex.from_arrays([S.index, S["_side"]]))
    for ss in range(2016, int(S["season"].max()) + 1):
        groups = [("F1",), ("F2",)] if per_league else [("F1", "F2")]
        for lgs in groups:
            tr = S[(S["season"] < ss) & S["league"].isin(lgs)]
            te = S[(S["season"] == ss) & S["league"].isin(lgs)]
            if te.empty:
                continue
            cols = [c for c in COLS if tr[c].nunique(dropna=True) > 1]
            m = HistGradientBoostingRegressor(loss="poisson", random_state=0, **params)
            m.fit(tr[cols], tr["_y"] / tr["_off"], sample_weight=tr["_off"])
            r = np.clip(m.predict(te[cols]), 0.75, 1.33)
            pred.loc[list(zip(te.index, te["_side"]))] = te["_off"].to_numpy() * r
    lam = np.array([pred.get((i, "h"), np.nan) for i in df.index])
    mu = np.array([pred.get((i, "a"), np.nan) for i in df.index])
    return lam, mu


def scores(lam, mu):
    out = {}
    ok = np.isfinite(lam)
    d = df[ok]
    y = ml.outcome_index(d)
    over = (d.hg + d.ag > 2.5).to_numpy()
    ph, pdr, pa, po = [], [], [], []
    for l, m_, r in zip(lam[ok], mu[ok], d["rho"]):
        pr = MarketPricer(score_matrix(l, m_, r, 10))
        ph.append(pr.home_win); pdr.append(pr.draw); pa.append(pr.away_win); po.append(pr.total_over(2.5))
    P = np.c_[ph, pdr, pa]
    l1 = ml._ll(P[np.arange(len(d)), y])
    l2 = ml._ll(np.where(over, po, 1 - np.array(po)))
    for lg in ("F1", "F2"):
        for per, sel in (("val19-21", (d.season >= 2019) & (d.season <= 2021)), ("test22+", d.season >= 2022)):
            s = ((d.league == lg) & sel).to_numpy()
            out[(lg, per)] = (round(float(l1[s].mean()), 4), round(float(l2[s].mean()), 4))
    return out


res = {"core_only": scores(df["lam"].to_numpy(float), df["mu"].to_numpy(float))}
for name, (params, per) in VARIANTS.items():
    res[name] = scores(*run(params, per))
    print(name, res[name], flush=True)
rows = []
for name, r in res.items():
    for (lg, per), (a, b) in r.items():
        rows.append({"variant": name, "league": lg, "period": per, "ll1x2": a, "ll_ou": b})
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).pivot_table(index=["league", "period"], columns="variant", values=["ll1x2", "ll_ou"]).round(4).to_string())
