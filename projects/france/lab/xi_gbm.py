"""修正层加入首发身价特征：不加 / 加预计首发（exp）/ 加实际首发（act）。逐赛季前推训练，法甲 + 法乙合训。"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from ligue_poly.model import residual as R
from ligue_poly.model.core import apply_style
from ligue_poly.model.markets import MarketPricer, score_matrix
from ligue_poly.research import model_lab as ml

FEAT = sys.argv[1] if len(sys.argv) > 1 else f"{DATA}/xi_feat_y15_o10.pkl"
STYLE = {"F1": {"home_shift": 0.033}, "F2": {"home_shift": 0.034, "goal_bias": 0.031}}
mf = pd.read_pickle(f"{DATA}/features_prod.pkl")
xf = pd.read_pickle(FEAT)
bt = pd.concat([pd.read_pickle(f"{DATA}/lab_v5_{lg}.pkl") for lg in ("F1", "F2")])
df = bt.join(mf, how="left", rsuffix="_f").join(xf, how="left")
BASE_COLS = list(R.TEAM_COLS)
P = R.GBM_PARAMS


def run(extra):
    R.TEAM_COLS = BASE_COLS + extra
    S = R.stack(df)
    S["season"] = np.r_[df["season"].to_numpy(), df["season"].to_numpy()]
    cols = R.feature_columns(S)
    cols = [c for c in cols if c != "season"]
    pred = pd.Series(np.nan, index=pd.MultiIndex.from_arrays([S.index, S["_side"]]))
    for ss in range(2016, int(S["season"].max()) + 1):
        tr, te = S[S["season"] < ss], S[S["season"] == ss]
        use = [c for c in cols if tr[c].nunique(dropna=True) > 1]
        m = HistGradientBoostingRegressor(loss="poisson", random_state=0, **P)
        m.fit(tr[use], tr["_y"] / tr["_off"], sample_weight=tr["_off"])
        r = np.clip(m.predict(te[use]), *R.MULT_CLIP)
        pred.loc[list(zip(te.index, te["_side"]))] = te["_off"].to_numpy() * r
    lam = np.array([pred.get((i, "h"), np.nan) for i in df.index])
    mu = np.array([pred.get((i, "a"), np.nan) for i in df.index])
    return lam, mu


def evaluate(lam, mu):
    out = {}
    ok = np.isfinite(lam)
    d = df[ok].copy()
    sty = [apply_style(l, m, STYLE[lg]) for l, m, lg in zip(lam[ok], mu[ok], d.league)]
    rows = []
    for (l, m), r in zip(sty, d.itertuples()):
        pr = MarketPricer(score_matrix(l, m, r.rho, 10))
        rows.append((pr.home_win, pr.draw, pr.away_win, pr.total_over(2.5)))
    pr = np.array(rows)
    y = ml.outcome_index(d)
    l1 = ml._ll(pr[np.arange(len(d)), y])
    over = (d.hg + d.ag > 2.5).to_numpy()
    l2 = ml._ll(np.where(over, pr[:, 3], 1 - pr[:, 3]))
    for lg in ("F1", "F2"):
        for per, sel in (("val19-21", (d.season >= 2019) & (d.season <= 2021)), ("test22-25", (d.season >= 2022) & (d.season <= 2025)),
                         ("2026", d.season == 2026)):
            s = ((d.league == lg) & sel).to_numpy()
            out[(lg, per)] = (l1[s], l2[s])
    return out


variants = {"base": [], "exp": ["xi_exp_att_dev", "xi_exp_def_dev", "xi_exp_all_dev", "xi_typ_rel"],
            "act": ["xi_act_att_dev", "xi_act_def_dev", "xi_act_all_dev", "xi_typ_rel"]}
res = {k: evaluate(*run(v)) for k, v in variants.items()}
rows = []
for k in ("exp", "act"):
    for key, (l1, l2) in res[k].items():
        b1, b2 = res["base"][key]
        d1, d2 = l1 - b1, l2 - b2
        rows.append({"variant": k, "league": key[0], "period": key[1], "n": len(l1), "base1x2": round(b1.mean(), 4),
                     "d1x2": round(d1.mean(), 4), "se1x2": round(d1.std() / np.sqrt(max(len(d1), 1)), 4),
                     "base_ou": round(b2.mean(), 4), "dou": round(d2.mean(), 4), "se_ou": round(d2.std() / np.sqrt(max(len(d2), 1)), 4)})
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).to_string(index=False))
