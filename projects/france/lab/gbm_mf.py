"""在 DC 的 λ/μ 之上学乘法修正：梯度提升树（Poisson 损失，DC 作为偏移），按赛季前推训练。

用法：gbm.py <DC 前推结果前缀> [测试起始赛季]
输出：每场修正后的 λ'、μ' 与概率；比较 DC vs DC+GBM vs 市场 的 log loss。
"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import sys
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from ligue_poly.model.markets import MarketPricer, score_matrix
from ligue_poly.research import model_lab as ml

PRE = sys.argv[1] if len(sys.argv) > 1 else "split"
FIRST_TEST = int(sys.argv[2]) if len(sys.argv) > 2 else 2016
PARAMS = dict(learning_rate=0.04, max_iter=250, max_leaf_nodes=8, min_samples_leaf=300, l2_regularization=2.0)

import os
mf = pd.read_pickle(f"{DATA}/" + os.environ.get("MF", "match_features") + ".pkl")
bts = {lg: pd.read_pickle(f"{DATA}/lab_{PRE}_{lg}.pkl") for lg in ("F1", "F2")}
bt = pd.concat(bts.values())
bt = bt.join(mf, how="left", rsuffix="_f")

import os
DROP = set(filter(None, os.environ.get("GBM_DROP", "").split(",")))
own_cols = sorted({c[2:] for c in mf.columns if c.startswith("h_") and c[2:] not in DROP})
tab_cols = ["rank", "rem", "gap_up", "gap_down", "alive_up", "danger", "nothing"]


def stack(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for side, opp, off, y in (("h", "a", "lam", "hg"), ("a", "h", "mu", "ag")):
        tside, topp = ("home", "away") if side == "h" else ("away", "home")
        d = pd.DataFrame(index=df.index)
        d["is_home"] = int(side == "h")
        d["league"] = (df["league"] == "F2").astype(int)
        d["log_off"] = np.log(df[off])
        d["log_opp_off"] = np.log(df["mu" if off == "lam" else "lam"])
        for c in own_cols:
            d[f"own_{c}"] = df.get(f"{side}_{c}")
            d[f"opp_{c}"] = df.get(f"{opp}_{c}")
        for c in tab_cols:
            d[f"own_{c}"] = df.get(f"{tside}_{c}")
            d[f"opp_{c}"] = df.get(f"{topp}_{c}")
        d["y"] = df[y].to_numpy(float)
        d["off"] = df[off].to_numpy(float)
        d["side"] = side
        d["season"] = df["season"]
        parts.append(d)
    return pd.concat(parts)


S = stack(bt)
X_cols = [c for c in S.columns if c not in ("y", "off", "side", "season")]
pred = pd.Series(np.nan, index=pd.MultiIndex.from_arrays([S.index, S["side"]]))
for ss in range(FIRST_TEST, int(bt["season"].max()) + 1):
    tr = S[S["season"] < ss]
    te = S[S["season"] == ss]
    if len(tr) < 2000 or te.empty:
        continue
    m = HistGradientBoostingRegressor(loss="poisson", **PARAMS, random_state=0)
    m.fit(tr[X_cols], tr["y"] / tr["off"], sample_weight=tr["off"])
    r = m.predict(te[X_cols])
    pred.loc[list(zip(te.index, te["side"]))] = te["off"].to_numpy() * r
    print(ss, "trained on", len(tr), "mean ratio", round(float(np.mean(r)), 4), flush=True)

bt["lam_g"] = [pred.get((i, "h"), np.nan) for i in bt.index]
bt["mu_g"] = [pred.get((i, "a"), np.nan) for i in bt.index]
ok = bt["lam_g"].notna()
rows = []
for i, r in bt[ok].iterrows():
    Pb = score_matrix(r["lam"], r["mu"], r["rho"], 10)
    Pg = score_matrix(r["lam_g"], r["mu_g"], r["rho"], 10)
    b, g = MarketPricer(Pb), MarketPricer(Pg)
    rows.append({"idx": i, "pb_h": b.home_win, "pb_d": b.draw, "pb_a": b.away_win, "pb_o25": b.total_over(2.5),
                 "pg_h": g.home_win, "pg_d": g.draw, "pg_a": g.away_win, "pg_o25": g.total_over(2.5)})
P = pd.DataFrame(rows).set_index("idx")
out = bt[ok].join(P)
out.to_pickle(f"{DATA}/lab_{PRE}_gbm{os.environ.get('GBM_TAG', '')}.pkl")
y = ml.outcome_index(out)
r_ = np.arange(len(out))
over = (out.hg + out.ag > 2.5).to_numpy()
for lg in ("F1", "F2"):
    for per, sel in (("dev<=2021", out.season <= 2021), ("test>=2022", out.season >= 2022)):
        s = ((out.league == lg) & sel).to_numpy()
        res = {}
        for name, cols, oc in (("dc", ["pb_h", "pb_d", "pb_a"], "pb_o25"), ("dc+gbm", ["pg_h", "pg_d", "pg_a"], "pg_o25"),
                               ("close", ["close_ph", "close_pd", "close_pa"], "close_po25")):
            Pm = out.loc[s, cols].to_numpy(float)
            res[name] = round(float(ml._ll(Pm[np.arange(s.sum()), y[s]]).mean()), 4)
            po = out.loc[s, oc].to_numpy(float)
            okk = np.isfinite(po)
            res[name + "_ou"] = round(float(ml._ll(np.where(over[s][okk], po[okk], 1 - po[okk])).mean()), 4) if okk.any() else None
        print(lg, per, s.sum(), res)
