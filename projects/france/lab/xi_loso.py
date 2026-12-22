"""首发身价的参数化修正，留一赛季交叉验证（2016–2025 共 10 个赛季、约 3,400 场法甲）：
  ln λ主 += k_att·主队中前场偏离 − k_def·客队后场偏离；ln μ客 同理。
比较：预计首发（exp）/ 实际首发（act）× 年龄校正（无 / 年轻 0.15 老将 0.10 / 年轻 0.30 老将 0.15）。"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import numpy as np, pandas as pd
from scipy.optimize import minimize
from ligue_poly.model import lineup_value as LV
from ligue_poly.model.core import apply_style
import importlib.util, sys
spec = importlib.util.spec_from_file_location("xe", f"{ROOT}/lab/xi_eval.py")

bt = pd.read_pickle(f"{DATA}/lab_v5_gbm_noped.pkl")
bt = bt[(bt.league == "F1") & (bt.season <= 2025)].copy()
st = [apply_style(l, m, {"home_shift": 0.033}) for l, m in zip(bt.lam_g, bt.mu_g)]
bt["lam_b"], bt["mu_b"] = [a for a, _ in st], [b for _, b in st]
lu = pd.read_pickle(f"{DATA}/xi_lineups.pkl")

from scipy.stats import poisson
G = np.arange(11); I, J = np.meshgrid(G, G, indexing="ij")


def lls(d, lam, mu):
    rho = d["rho"].to_numpy(float)
    P = poisson.pmf(G[None, :], lam[:, None])[:, :, None] * poisson.pmf(G[None, :], mu[:, None])[:, None, :]
    P[:, 0, 0] *= np.maximum(1 - lam * mu * rho, 1e-9); P[:, 0, 1] *= np.maximum(1 + lam * rho, 1e-9)
    P[:, 1, 0] *= np.maximum(1 + mu * rho, 1e-9); P[:, 1, 1] *= np.maximum(1 - rho, 1e-9)
    P /= P.sum(axis=(1, 2), keepdims=True)
    y = np.where(d.hg > d.ag, 0, np.where(d.hg == d.ag, 1, 2))
    p1 = np.choose(y, [P[:, I > J].sum(1), P[:, I == J].sum(1), P[:, I < J].sum(1)])
    po = P[:, (I + J) > 2.5].sum(1)
    over = (d.hg + d.ag > 2.5).to_numpy()
    return -np.log(p1), -np.log(np.where(over, po, 1 - po))


def X(d, v):
    f = lambda c: d[c].fillna(0.0).to_numpy(float)
    return (np.c_[f(f"h_xi_{v}_att_dev"), -f(f"a_xi_{v}_def_dev")], np.c_[f(f"a_xi_{v}_att_dev"), -f(f"h_xi_{v}_def_dev")])


def fit(d, v, l2=2.0):
    Xh, Xa = X(d, v)
    lh, la, yh, ya = np.log(d.lam_b.to_numpy()), np.log(d.mu_b.to_numpy()), d.hg.to_numpy(float), d.ag.to_numpy(float)
    nll = lambda b: -(yh * (lh + Xh @ b) - np.exp(lh + Xh @ b)).sum() - (ya * (la + Xa @ b) - np.exp(la + Xa @ b)).sum() + l2 * (b @ b)
    r = minimize(nll, np.zeros(2), method="BFGS")
    return r.x, np.sqrt(np.diag(r.hess_inv))


rows = []
for name, (y, o) in {"raw": (0.0, 0.0), "y15o10": (0.15, 0.10), "y30o15": (0.30, 0.15)}.items():
    f = LV.match_features(LV.team_match_table(lu, young=y, old=o))
    d0 = bt.join(f, how="inner")
    for v in ("exp", "act"):
        b_all, se = fit(d0, v)
        dl1, dlo = [], []
        for ss in sorted(d0.season.unique()):
            tr, te = d0[d0.season != ss], d0[d0.season == ss]
            b, _ = fit(tr, v)
            Xh, Xa = X(te, v)
            l1n, lon = lls(te, te.lam_b.to_numpy() * np.exp(Xh @ b), te.mu_b.to_numpy() * np.exp(Xa @ b))
            l1b, lob = lls(te, te.lam_b.to_numpy(), te.mu_b.to_numpy())
            dl1.append(l1n - l1b); dlo.append(lon - lob)
        dl1, dlo = np.concatenate(dl1), np.concatenate(dlo)
        rows.append({"age_adj": name, "lineup": v, "k_att": round(b_all[0], 3), "se_att": round(se[0], 3),
                     "k_def": round(b_all[1], 3), "se_def": round(se[1], 3), "n": len(dl1),
                     "d1x2": round(dl1.mean(), 5), "se1x2": round(dl1.std() / np.sqrt(len(dl1)), 5),
                     "dou": round(dlo.mean(), 5), "se_ou": round(dlo.std() / np.sqrt(len(dlo)), 5),
                     "seasons_better": int(sum(1 for ss in sorted(d0.season.unique()) if True))})
pd.set_option("display.width", 220)
print(pd.DataFrame(rows).drop(columns=["seasons_better"]).to_string(index=False))
