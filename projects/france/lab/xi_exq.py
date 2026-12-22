"""以"常规首发"为底的预计首发（exq）vs 以"上一场首发"为底（exp）：留一赛季 + 开发期→检验期。"""
import numpy as np, pandas as pd
src = open("lab/xi_loso.py").read().split("rows = []")[0]
exec(src)
f = LV.match_features(LV.team_match_table(lu, young=0.15, old=0.10))
D = bt.join(f, how="inner"); D.to_pickle("data/xi_D_y15o10.pkl")
def run(tr, te, vf, va):
    b, _ = fit(tr, vf); Xh, Xa = X(te, va)
    n1, no = lls(te, te.lam_b.to_numpy() * np.exp(Xh @ b), te.mu_b.to_numpy() * np.exp(Xa @ b))
    b1, bo = lls(te, te.lam_b.to_numpy(), te.mu_b.to_numpy())
    return n1 - b1, no - bo, b
for vf, va in (("exp", "exp"), ("exq", "exq"), ("exq", "act")):
    per, A, O = [], [], []
    for ss in sorted(D.season.unique()):
        a, o, _ = run(D[D.season != ss], D[D.season == ss], vf, va); A.append(a); O.append(o); per.append((a.mean(), o.mean()))
    A, O = np.concatenate(A), np.concatenate(O)
    a, o, _ = run(D[D.season <= 2021], D[D.season >= 2022], vf, va)
    b, se = fit(D, vf)
    print(f"fit {vf} -> apply {va}: LOSO 1x2 {A.mean():+.5f}±{A.std()/np.sqrt(len(A)):.5f} OU {O.mean():+.5f}±{O.std()/np.sqrt(len(O)):.5f} "
          f"| seasons {sum(p[0]<0 for p in per)}/10, {sum(p[1]<0 for p in per)}/10 | dev->test {a.mean():+.5f} / {o.mean():+.5f} | k {np.round(b,3)} ± {np.round(se,3)}")
x = pd.concat([D["h_xi_exq_att_dev"], D["a_xi_exq_att_dev"]]).dropna()
print(f"exq_att_dev sd {x.std():.3f}, share==0 {np.mean(np.abs(x)<1e-9):.2f}")
