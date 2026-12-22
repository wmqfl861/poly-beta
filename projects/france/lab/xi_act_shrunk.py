"""官方首发公布后：用"预计首发"拟合出的较小系数作用在官方首发上（更保守），检验是否稳定改进。"""
import numpy as np, pandas as pd
src = open("lab/xi_loso.py").read().split("rows = []")[0]
exec(src)
f = LV.match_features(LV.team_match_table(lu, young=0.15, old=0.10))
D = bt.join(f, how="inner"); D.to_pickle("data/xi_D_y15o10.pkl")
def run(tr, te):
    b, _ = fit(tr, "exp"); Xh, Xa = X(te, "act")
    n1, no = lls(te, te.lam_b.to_numpy() * np.exp(Xh @ b), te.mu_b.to_numpy() * np.exp(Xa @ b))
    b1, bo = lls(te, te.lam_b.to_numpy(), te.mu_b.to_numpy())
    return n1 - b1, no - bo
per, A, O = [], [], []
for ss in sorted(D.season.unique()):
    a, o = run(D[D.season != ss], D[D.season == ss]); A.append(a); O.append(o); per.append((int(ss), round(a.mean(), 4), round(o.mean(), 4)))
A, O = np.concatenate(A), np.concatenate(O)
print("LOSO act-with-exp-k:", f"d1x2 {A.mean():+.5f} (se {A.std()/np.sqrt(len(A)):.5f})  dou {O.mean():+.5f} (se {O.std()/np.sqrt(len(O)):.5f})")
print("seasons improved: 1X2", sum(p[1] < 0 for p in per), "/", len(per), " OU", sum(p[2] < 0 for p in per), "/", len(per))
a, o = run(D[D.season <= 2021], D[D.season >= 2022])
print(f"dev<=2021 -> test 2022-25: d1x2 {a.mean():+.5f} (se {a.std()/np.sqrt(len(a)):.5f})  dou {o.mean():+.5f} (se {o.std()/np.sqrt(len(o)):.5f})")
