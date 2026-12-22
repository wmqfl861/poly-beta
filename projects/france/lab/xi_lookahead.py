"""首发身价（法甲）的信息时点（审计 P0-5，原 scratch/exp05_xi_lookahead.py，纳入 lab/ 并改成相对路径、离线可跑）。

正式采用的 "exp"（预计首发）口径在回测里用的是**本场**比赛的 18–20 人大名单（team_match_table：squads.get((mid, team))
→ expected_xi(last, squad)），这份名单开球前约 1 小时才公布；而当初支持它的下注模拟按赛前 1–3 天的价格入场。
这里比较四种口径的留一赛季（2016–2025，10 个赛季）log loss 增益：
  prev = 上一场首发（真正提前可知）；exp / exq = 需要本场大名单；act = 官方首发（T−60 分钟）。
另报首发估值取自比赛日之后（新人）的比例。

输入：data/xi_D_y15o10.pkl、data/xi_lineups.pkl（lab/xi_build.py、lab/xi_eval.py 生成）。用法：python lab/xi_lookahead.py
"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import poisson


def boot_ci(x, n=4000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = np.concatenate([x[rng.integers(0, len(x), (500, len(x)))].mean(1) for _ in range(n // 500)])
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


D = pd.read_pickle(DATA / "xi_D_y15o10.pkl")
D = D[D.season <= 2025].copy()
print("matches", len(D), "seasons", [int(s) for s in sorted(D.season.unique())])
G = np.arange(11)
I, J = np.meshgrid(G, G, indexing="ij")


def lls(d, lam, mu):
    rho = d["rho"].to_numpy(float)
    P = poisson.pmf(G[None, :], lam[:, None])[:, :, None] * poisson.pmf(G[None, :], mu[:, None])[:, None, :]
    P[:, 0, 0] *= np.maximum(1 - lam * mu * rho, 1e-9)
    P[:, 0, 1] *= np.maximum(1 + lam * rho, 1e-9)
    P[:, 1, 0] *= np.maximum(1 + mu * rho, 1e-9)
    P[:, 1, 1] *= np.maximum(1 - rho, 1e-9)
    P /= P.sum(axis=(1, 2), keepdims=True)
    y = np.where(d.hg > d.ag, 0, np.where(d.hg == d.ag, 1, 2))
    p1 = np.choose(y, [P[:, I > J].sum(1), P[:, I == J].sum(1), P[:, I < J].sum(1)])
    po = P[:, (I + J) > 2.5].sum(1)
    over = (d.hg + d.ag > 2.5).to_numpy()
    return -np.log(p1), -np.log(np.where(over, po, 1 - po))


def X(d, v):
    f = lambda c: d[c].fillna(0.0).to_numpy(float)  # noqa: E731
    return (np.c_[f(f"h_xi_{v}_att_dev"), -f(f"a_xi_{v}_def_dev")], np.c_[f(f"a_xi_{v}_att_dev"), -f(f"h_xi_{v}_def_dev")])


def fit(d, v, l2=2.0):
    Xh, Xa = X(d, v)
    lh, la, yh, ya = np.log(d.lam_b.to_numpy()), np.log(d.mu_b.to_numpy()), d.hg.to_numpy(float), d.ag.to_numpy(float)
    nll = lambda b: -(yh * (lh + Xh @ b) - np.exp(lh + Xh @ b)).sum() - (ya * (la + Xa @ b) - np.exp(la + Xa @ b)).sum() + l2 * (b @ b)  # noqa: E731
    return minimize(nll, np.zeros(2), method="BFGS").x


rows = []
for v in ("prev", "exp", "exq", "act"):
    d1, do, per = [], [], []
    for ss in sorted(D.season.unique()):
        tr, te = D[D.season != ss], D[D.season == ss]
        b = fit(tr, v)
        Xh, Xa = X(te, v)
        n1, no = lls(te, te.lam_b.to_numpy() * np.exp(Xh @ b), te.mu_b.to_numpy() * np.exp(Xa @ b))
        b1, bo = lls(te, te.lam_b.to_numpy(), te.mu_b.to_numpy())
        d1.append(n1 - b1)
        do.append(no - bo)
        per.append(((n1 - b1).mean(), (no - bo).mean()))
    d1, do = np.concatenate(d1), np.concatenate(do)
    b = fit(D, v)
    m1, lo1, hi1 = boot_ci(d1)
    mo, loo, hio = boot_ci(do)
    rows.append({"variant": v, "k_att": round(b[0], 3), "k_def": round(b[1], 3), "d1x2": round(m1, 5),
                 "ci1x2": f"[{lo1:+.5f},{hi1:+.5f}]", "seasons_better_1x2": sum(p[0] < 0 for p in per),
                 "dou": round(mo, 5), "ci_ou": f"[{loo:+.5f},{hio:+.5f}]", "seasons_better_ou": sum(p[1] < 0 for p in per)})
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).to_string(index=False))
lu = pd.read_pickle(DATA / "xi_lineups.pkl")
st = lu[lu.type == "starting_lineup"]
print("starter value source:", st.value_src.value_counts(normalize=True).round(4).to_dict())
