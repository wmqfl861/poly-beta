"""首发身价特征的增量：在当前正式模型（统计核心 + 修正层 + 风格校准）的 λ/μ 上加一层线性 Poisson 修正，
逐赛季前推拟合（只用该赛季之前的数据），验证期 2019–21、检验期 2022–25（法甲）。
用法：xi_eval.py <特征文件> """
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import sys
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson
from ligue_poly.model.core import apply_style

FEAT = sys.argv[1] if len(sys.argv) > 1 else f"{DATA}/xi_feat_y15_o10.pkl"
STYLE = {"F1": {"home_shift": 0.033}, "F2": {"home_shift": 0.034, "goal_bias": 0.031}}
N = 11
G = np.arange(N)
I, J = np.meshgrid(G, G, indexing="ij")


def mats(lam, mu, rho):
    P = poisson.pmf(G[None, :], lam[:, None])[:, :, None] * poisson.pmf(G[None, :], mu[:, None])[:, None, :]
    P[:, 0, 0] *= np.maximum(1 - lam * mu * rho, 1e-9)
    P[:, 0, 1] *= np.maximum(1 + lam * rho, 1e-9)
    P[:, 1, 0] *= np.maximum(1 + mu * rho, 1e-9)
    P[:, 1, 1] *= np.maximum(1 - rho, 1e-9)
    return P / P.sum(axis=(1, 2), keepdims=True)


def lls(d, lam, mu):
    P = mats(lam, mu, d["rho"].to_numpy(float))
    ph, pdr, pa = P[:, I > J].sum(1), P[:, I == J].sum(1), P[:, I < J].sum(1)
    po = P[:, (I + J) > 2.5].sum(1)
    y = np.where(d.hg > d.ag, 0, np.where(d.hg == d.ag, 1, 2))
    p1 = np.choose(y, [ph, pdr, pa])
    over = (d.hg + d.ag > 2.5).to_numpy()
    return -np.log(np.clip(p1, 1e-12, 1)), -np.log(np.clip(np.where(over, po, 1 - po), 1e-12, 1)), (ph, pdr, pa, po)


bt = pd.read_pickle(f"{DATA}/lab_v5_gbm_noped.pkl")
bt = bt[bt.league == "F1"].copy()
st = [apply_style(l, m, STYLE["F1"]) for l, m in zip(bt.lam_g, bt.mu_g)]
bt["lam_b"], bt["mu_b"] = [a for a, _ in st], [b for _, b in st]
xf = pd.read_pickle(FEAT)
bt = bt.join(xf, how="left")


def design(d, variant, use_typ):
    """主队进球：本队中前场偏离 + 对手后场偏离（负号由系数学）+ 可选常规首发相对联赛。"""
    def col(side, name):
        return d[f"{side}_xi_{name}"].fillna(0.0).to_numpy(float)
    Xh = [col("h", f"{variant}_att_dev"), col("a", f"{variant}_def_dev")]
    Xa = [col("a", f"{variant}_att_dev"), col("h", f"{variant}_def_dev")]
    if use_typ:
        Xh += [col("h", "typ_att_rel"), col("a", "typ_def_rel")]
        Xa += [col("a", "typ_att_rel"), col("h", "typ_def_rel")]
    return np.c_[tuple(Xh)], np.c_[tuple(Xa)]


def fit(d, variant, use_typ, l2=5.0):
    Xh, Xa = design(d, variant, use_typ)
    lh, la = np.log(d.lam_b.to_numpy(float)), np.log(d.mu_b.to_numpy(float))
    yh, ya = d.hg.to_numpy(float), d.ag.to_numpy(float)

    def nll(b):
        eh, ea = lh + Xh @ b, la + Xa @ b
        return -(yh * eh - np.exp(eh)).sum() - (ya * ea - np.exp(ea)).sum() + l2 * (b ** 2).sum()

    return minimize(nll, np.zeros(Xh.shape[1]), method="L-BFGS-B").x


def apply(d, b, variant, use_typ):
    Xh, Xa = design(d, variant, use_typ)
    return d.lam_b.to_numpy(float) * np.exp(Xh @ b), d.mu_b.to_numpy(float) * np.exp(Xa @ b)


rows = []
b0 = lls(bt, bt.lam_b.to_numpy(float), bt.mu_b.to_numpy(float))
bt["ll1_base"], bt["llo_base"] = b0[0], b0[1]
for variant in ("prev", "act"):
    for use_typ in (False, True):
        name = f"{variant}{'+typ' if use_typ else ''}"
        bt[f"ll1_{name}"] = np.nan
        bt[f"llo_{name}"] = np.nan
        coefs = {}
        for ss in range(2018, 2026):
            tr = bt[(bt.season < ss) & (bt.season >= 2013) & bt.h_xi_typ_rel.notna()]
            te = bt[bt.season == ss]
            b = fit(tr, variant, use_typ)
            coefs[ss] = np.round(b, 3)
            lam, mu = apply(te, b, variant, use_typ)
            l1, lo, _ = lls(te, lam, mu)
            bt.loc[te.index, f"ll1_{name}"] = l1
            bt.loc[te.index, f"llo_{name}"] = lo
        print(name, "coef by test season:", {k: list(v) for k, v in list(coefs.items())[-2:]})
        for per, sel in (("val19-21", (bt.season >= 2019) & (bt.season <= 2021)), ("test22-25", (bt.season >= 2022) & (bt.season <= 2025))):
            d = bt[sel & bt[f"ll1_{name}"].notna()]
            d1 = d[f"ll1_{name}"] - d.ll1_base
            d2 = d[f"llo_{name}"] - d.llo_base
            rows.append({"variant": name, "period": per, "n": len(d), "base1x2": round(d.ll1_base.mean(), 4),
                         "new1x2": round(d[f"ll1_{name}"].mean(), 4), "d1x2": round(d1.mean(), 4),
                         "se": round(d1.std() / np.sqrt(len(d)), 4), "dou": round(d2.mean(), 4),
                         "se_ou": round(d2.std() / np.sqrt(len(d)), 4)})
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).to_string(index=False))
