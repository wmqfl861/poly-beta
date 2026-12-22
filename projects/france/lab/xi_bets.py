"""下注层面：法甲 2022–25（检验期），基线 vs 基线 + 首发身价（系数只用 2016–21 拟合），35%–65% 概率带。"""
import numpy as np, pandas as pd
src = open("lab/xi_loso.py").read().split("rows = []")[0]
exec(src.split("lu = pd.read_pickle")[0])
from ligue_poly.model.markets import score_matrix
from ligue_poly.research import model_lab as ml
D = pd.read_pickle("data/xi_D_y15o10.pkl")
exec("\n".join(l for l in src.split("\n") if l.startswith(("def ", "    ", "G =", "from scipy"))))
b, _ = fit(D[D.season <= 2021], "exp")
T = D[(D.season >= 2022) & (D.season <= 2025)].copy()
def with_probs(d, lam, mu):
    d = d.copy()
    rows = [ml._probs(score_matrix(l, m, r), d.loc[i]) for i, l, m, r in zip(d.index, lam, mu, d["rho"])]
    for k in ("p_h", "p_d", "p_a", "p_o25", "p_btts", "p_ahh_open", "p_ahh_close"):
        d[k] = [r.get(k, np.nan) for r in rows]
    return d
Xh, Xa = X(T, "exp")
base = with_probs(T, T.lam_b.to_numpy(), T.mu_b.to_numpy())
xi = with_probs(T, T.lam_b.to_numpy() * np.exp(Xh @ b), T.mu_b.to_numpy() * np.exp(Xa @ b))
print("k (fit 2016-21):", np.round(b, 3), "| test matches:", len(T))
pd.set_option("display.width", 250)
for name, d in (("base", base), ("base+xi", xi)):
    r = ml.band_report(d, at="open", bands=((0.35, 0.65),))
    print(f"\n[{name}]"); print(r.to_string(index=False))
