"""首发身价修正的最终检验与系数：逐赛季留一、开发期→检验期、全样本系数（法甲，年龄校正 y15/o10）。"""
import numpy as np, pandas as pd, importlib.util, sys, io, contextlib
src = open("lab/xi_loso.py").read().split("rows = []")[0]
exec(src)
lu_max = lu["date"].max() if "date" in lu else None
print("lineups max date:", lu_max, "| bt seasons:", sorted(pd.read_pickle("data/lab_v5_gbm_noped.pkl").query("league=='F1'").season.unique())[-4:])
f = LV.match_features(LV.team_match_table(lu, young=0.15, old=0.10))
full = pd.read_pickle("data/lab_v5_gbm_noped.pkl"); full = full[full.league == "F1"].copy()
st2 = [apply_style(l, m, {"home_shift": 0.033}) for l, m in zip(full.lam_g, full.mu_g)]
full["lam_b"], full["mu_b"] = [a for a, _ in st2], [b for _, b in st2]
D = full.join(f, how="inner")
print("matches with features by season:", D.groupby("season").size().to_dict())
def evalfit(tr, te, v):
    b, _ = fit(tr, v); Xh, Xa = X(te, v)
    n1, no = lls(te, te.lam_b.to_numpy() * np.exp(Xh @ b), te.mu_b.to_numpy() * np.exp(Xa @ b))
    b1, bo = lls(te, te.lam_b.to_numpy(), te.mu_b.to_numpy())
    return n1 - b1, no - bo, b
for v in ("exp", "act"):
    d0 = D[D.season <= 2025]
    per = []
    for ss in sorted(d0.season.unique()):
        a, o, _ = evalfit(d0[d0.season != ss], d0[d0.season == ss], v)
        per.append((ss, round(a.mean(), 4), round(o.mean(), 4)))
    better1 = sum(p[1] < 0 for p in per); betto = sum(p[2] < 0 for p in per)
    print(f"\n[{v}] LOSO per season (d1x2, dou):", per)
    print(f"[{v}] seasons improved: 1X2 {better1}/{len(per)}, OU {betto}/{len(per)}")
    a, o, b = evalfit(D[D.season <= 2021], D[(D.season >= 2022) & (D.season <= 2025)], v)
    print(f"[{v}] dev<=2021 -> test 2022-25: d1x2 {a.mean():+.5f} (se {a.std()/np.sqrt(len(a)):.5f})  dou {o.mean():+.5f} (se {o.std()/np.sqrt(len(o)):.5f})  k={np.round(b,3)}")
    t26 = D[D.season >= 2026]
    if len(t26):
        a, o, b = evalfit(D[D.season <= 2025], t26, v)
        print(f"[{v}] fit<=2025 -> 2026 ({len(t26)}): d1x2 {a.mean():+.5f}  dou {o.mean():+.5f}")
    b, se = fit(D[D.season <= 2025], v)
    bb, sse = fit(D, v)
    print(f"[{v}] coefficients <=2025: k_att {b[0]:.3f}±{se[0]:.3f} k_def {b[1]:.3f}±{se[1]:.3f} | all: {np.round(bb,3)}")
for v in ("exp", "act"):
    for c in ("att", "def"):
        x = pd.concat([D[f"h_xi_{v}_{c}_dev"], D[f"a_xi_{v}_{c}_dev"]]).dropna()
        print(f"{v}_{c}_dev: sd {x.std():.3f}, p5 {x.quantile(.05):.3f}, p95 {x.quantile(.95):.3f}, share==0 {np.mean(np.abs(x)<1e-9):.2f}")
