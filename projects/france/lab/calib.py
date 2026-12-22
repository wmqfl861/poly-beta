"""联赛风格校准：在 λ、μ 之上按联赛拟合 6 个参数，开发期（2016–21）拟合、检验期（2022 起）验证。
  s = ln(λ/μ)，T = λ+μ
  s' = a + k_s·s                （a：额外主场优势；k_s：强弱拉伸，>1 表示模型把强弱压得太扁）
  ln T' = ln T̄ + b + k_t·(ln T − ln T̄)   （b：总进球偏差；k_t：总进球拉伸）
  ρ' 替换模型 ρ；平局膨胀 δ：P(i,i) × (1+δ) 后重新归一化
目标：胜平负 + 大小 2.5 的 log loss 之和。"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import sys
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson

SRC = sys.argv[1] if len(sys.argv) > 1 else f"{DATA}/lab_v3_gbm_noped.pkl"
LAM, MU = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ("lam_g", "mu_g")
N = 11
G = np.arange(N)


def matrices(lam, mu, rho, delta):
    ph = poisson.pmf(G[None, :], lam[:, None])
    pa = poisson.pmf(G[None, :], mu[:, None])
    P = ph[:, :, None] * pa[:, None, :]
    lm = lam * mu
    P[:, 0, 0] *= np.maximum(1 - lm * rho, 1e-9)
    P[:, 0, 1] *= np.maximum(1 + lam * rho, 1e-9)
    P[:, 1, 0] *= np.maximum(1 + mu * rho, 1e-9)
    P[:, 1, 1] *= max(1 - rho, 1e-9)
    idx = np.arange(N)
    P[:, idx, idx] *= (1 + delta)
    P /= P.sum(axis=(1, 2), keepdims=True)
    return P


I, J = np.meshgrid(G, G, indexing="ij")
HOME, DRAW, AWAY, OVER = I > J, I == J, I < J, (I + J) > 2.5


def probs(P):
    return (P[:, HOME].sum(1), P[:, DRAW].sum(1), P[:, AWAY].sum(1), P[:, OVER].sum(1))


def transform(df, th, Tbar):
    a, ks, b, kt, rho, delta = th
    lam, mu = df[LAM].to_numpy(float), df[MU].to_numpy(float)
    s = np.log(lam / mu)
    T = lam + mu
    s2 = a + ks * s
    lnT = np.log(Tbar) + b + kt * (np.log(T) - np.log(Tbar))
    T2 = np.exp(lnT)
    mu2 = T2 / (1 + np.exp(s2))
    return T2 - mu2, mu2, rho, delta


def losses(df, th, Tbar):
    lam, mu, rho, delta = transform(df, th, Tbar)
    ph, pd_, pa, po = probs(matrices(lam, mu, rho, delta))
    y = np.where(df.hg > df.ag, 0, np.where(df.hg == df.ag, 1, 2))
    p1 = np.choose(y, [ph, pd_, pa])
    over = (df.hg + df.ag > 2.5).to_numpy()
    p2 = np.where(over, po, 1 - po)
    return -np.log(np.clip(p1, 1e-12, 1)), -np.log(np.clip(p2, 1e-12, 1))


def base_theta(df):
    return np.array([0.0, 1.0, 0.0, 1.0, float(df["rho"].mean()), 0.0])


bt = pd.read_pickle(SRC)
rows = []
for lg in ("F1", "F2"):
    d = bt[bt.league == lg]
    dev, test = d[(d.season >= 2016) & (d.season <= 2021)], d[d.season >= 2022]
    Tbar = float((dev[LAM] + dev[MU]).mean())
    th0 = base_theta(dev)
    # 不校准：用模型自己的 ρ（逐场）
    def ll_model(df):
        lam, mu = df[LAM].to_numpy(float), df[MU].to_numpy(float)
        out1, out2 = [], []
        for r in np.unique(df["rho"].round(4)):
            pass
        P = matrices(lam, mu, 0.0, 0.0)  # 占位，下面逐场 ρ
        return None
    f = lambda th: sum(x.mean() for x in losses(dev, th, Tbar))
    res = minimize(f, th0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-7})
    th = res.x
    for per, df in (("dev", dev), ("test", test)):
        l0 = losses(df, th0, Tbar)
        l1 = losses(df, th, Tbar)
        rows.append({"league": lg, "period": per, "n": len(df), "1x2_before": l0[0].mean(), "1x2_after": l1[0].mean(),
                     "d1x2": (l1[0] - l0[0]).mean(), "se1x2": (l1[0] - l0[0]).std() / np.sqrt(len(df)),
                     "ou_before": l0[1].mean(), "ou_after": l1[1].mean(), "dou": (l1[1] - l0[1]).mean(),
                     "seou": (l1[1] - l0[1]).std() / np.sqrt(len(df))})
    print(lg, "theta = a %.3f  k_s %.3f  b %.3f  k_t %.3f  rho %.3f  delta %.3f" % tuple(th),
          "| Tbar %.3f" % Tbar)
    # 单项：每次只放开一个参数
    names = ["a", "k_s", "b", "k_t", "rho", "delta"]
    for k, nm in enumerate(names):
        def f1(x, k=k):
            t = th0.copy(); t[k] = x[0]
            return sum(v.mean() for v in losses(dev, t, Tbar))
        r1 = minimize(f1, [th0[k]], method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-8})
        t = th0.copy(); t[k] = r1.x[0]
        lt0, lt1 = losses(test, th0, Tbar), losses(test, t, Tbar)
        print(f"   only {nm:5s} = {r1.x[0]:+.3f}: test d1x2 {(lt1[0]-lt0[0]).mean():+.4f}  dou {(lt1[1]-lt0[1]).mean():+.4f}")
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).round(4).to_string(index=False))
