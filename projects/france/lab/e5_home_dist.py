"""审计 E5（WP-18）：主队进球分布的校准（单队大小、让球、大线）——全部是在完整链路回测的逐场 λ、μ、ρ 表上后处理，
不重跑统计核心与修正层（基线 = data/eval/b4base.pkl，第 4 批的现行基线）。

预先写下的规程（运行前固定，见 CHANGELOG_AUDIT.md 第 4 批）：
- 候选（每个联赛各自在开发期 2016-17 ~ 2021-22 上拟合，目标 = 逐场比分的对数似然，和正式扫描一样含红牌混合）：
  (a) nb：负二项离散参数（主、客各一个 α，Var = m + α·m²；α = 0 即泊松），保留 Dixon-Coles τ；
  (b) pw：只在强主场一侧对 s = ln(λ/μ) 分段线性收缩：s' = s − k·max(0, s − s0)，总进球 λ+μ 不变；
  (c) bp：双变量泊松的协方差项代替 ρ：λ3 = c·min(λ, μ)，X = A + C、Y = B + C（均值不变），ρ = 0；
  (a') cmp：**诊断之后、评估之前追加的候选（偏离计划，CHANGELOG 已注明）**——诊断显示主队进球比泊松"欠离散"
  （Pearson 离散度开发期 0.95、验证期 0.92，客队 ≈ 1.0），负二项只能加大离散（α → 0 即退回泊松），所以另试
  Conway–Maxwell 泊松：P(k) ∝ e^{θk}/(k!)^ν，主、客各一个 ν（ν > 1 欠离散），θ 逐场解出使均值 = λ（μ），保留 τ；
- 评估在验证期（2022-23 ~ 2024-25，两个联赛合并，与审计基线同口径），对照 = 博彩收盘 1X2 + 大小 2.5 反推的比分矩阵
  （market_blend.implied_params，只作评估）；同时给检验期（2022-23 起）与各联赛的数字；
- 目标盘口 = 主队大 1.5（ho15）、主队 −1.5（hm15）、大 3.5（o35）（审计基线 +0.0123 / +0.0122 / +0.0073）；
- 采用规则（E5）：① 每个目标盘口相对参考的 LL 差至少缩小一半，且配对差（新 − 基线）区间上限 < 0；② 胜平负与大小 2.5 的 LL
  不变差超过 +0.0003；③ 目标盘口在模型概率 35–65% 区间内的可靠性误差 |模型均值 − 实际频率| < 1pp。
  三条都满足才算通过；通过了也**不改** risk.markets_allow（只报告，由用户决定这些盘口要不要回来）。

用法：python lab/e5_home_dist.py diag | fit | report
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

import b4_common as bc
from ligue_poly.model.cards import RedCardParams, _scenario_list, expected_multipliers

N = 10  # max_goals（与正式扫描相同）
G = np.arange(N + 1)
TARGETS = ("ho15", "hm15", "o35")
KINDS = ("nb", "pw", "bp", "cmp")
MARKETS = ("h", "d", "a", "o15", "o25", "o35", "o45", "btts", "ho05", "ho15", "ao05", "ao15", "hm15", "am15")


# ---------------------------------------------------------------- 比分矩阵（向量化）
def _pois(m):
    m = np.asarray(m, float)[..., None]
    return np.exp(G * np.log(np.maximum(m, 1e-300)) - m - gammaln(G + 1))


def _nb(m, alpha):
    """负二项（均值 m，Var = m + α m²）；α ≤ 1e-9 时就是泊松。"""
    if alpha <= 1e-9:
        return _pois(m)
    r = 1.0 / alpha
    m = np.asarray(m, float)[..., None]
    lp = gammaln(G + r) - gammaln(r) - gammaln(G + 1) + r * np.log(r / (r + m)) + G * np.log(m / (r + m))
    return np.exp(lp)


def _cmp(m, nu, iters: int = 30):
    """Conway–Maxwell 泊松（截断在 0..N 并归一化），均值 = m：P(k) ∝ exp(θk − ν·ln k!)，θ 用牛顿法逐个解出。ν = 1 即泊松。"""
    m = np.asarray(m, float)
    if abs(nu - 1.0) < 1e-9:
        return _pois(m)
    lw = -nu * gammaln(G + 1)
    th = nu * np.log(np.maximum(m, 1e-6))  # 近似初值：E ≈ e^{θ/ν}
    for _ in range(iters):
        z = th[..., None] * G + lw
        z -= z.max(axis=-1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=-1, keepdims=True)
        e = (p * G).sum(-1)
        v = np.maximum((p * G ** 2).sum(-1) - e ** 2, 1e-9)
        step = np.clip((e - m) / v, -2.0, 2.0)
        th = th - step
        if np.abs(step).max() < 1e-12:
            break
    z = th[..., None] * G + lw
    z -= z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=-1, keepdims=True)


def _tau(lam, mu, rho):
    t = np.ones(lam.shape + (N + 1, N + 1))
    t[..., 0, 0] = 1 - lam * mu * rho
    t[..., 0, 1] = 1 + lam * rho
    t[..., 1, 0] = 1 + mu * rho
    t[..., 1, 1] = 1 - rho
    return np.clip(t, 1e-10, None)


def base_matrix(lam, mu, rho, dist: dict | None):
    """(..., N+1, N+1) 归一化比分矩阵。dist：None / {"nb": (αh, αa)} / {"bp": c}。"""
    dist = dist or {}
    if "bp" in dist:
        c = float(dist["bp"])
        l3 = c * np.minimum(lam, mu)
        pa, pb, pc = _pois(lam - l3), _pois(mu - l3), _pois(l3)
        M = np.zeros(lam.shape + (N + 1, N + 1))
        for k in range(N + 1):
            M[..., k:, k:] += pc[..., k, None, None] * (pa[..., :N + 1 - k, None] * pb[..., None, :N + 1 - k])
    elif "cmp" in dist:
        nh, na = dist["cmp"]
        M = _cmp(lam, nh)[..., :, None] * _cmp(mu, na)[..., None, :] * _tau(lam, mu, rho)
    else:
        ah, aa = dist.get("nb", (0.0, 0.0))
        M = _nb(lam, ah)[..., :, None] * _nb(mu, aa)[..., None, :] * _tau(lam, mu, rho)
    return M / M.sum(axis=(-1, -2), keepdims=True)


def piecewise(lam, mu, k, s0):
    s = np.log(lam / mu)
    T = lam + mu
    s2 = s - k * np.maximum(0.0, s - s0)
    mu2 = T / (1 + np.exp(s2))
    return T - mu2, mu2


class Scenarios:
    """每场比赛的红牌情景（与 cards.red_card_mixture_matrix 相同的 49 个情景；没有红牌数据的比赛只有 1 个）。"""

    def __init__(self, tab: pd.DataFrame, params: RedCardParams):
        n = len(tab)
        S = 49
        self.w = np.zeros((n, S))
        self.mh = np.ones((n, S))
        self.ma = np.ones((n, S))
        self.bh = np.ones(n)
        self.ba = np.ones(n)
        for i, r in enumerate(tab[["p_red_h", "p_red_a", "red_league"]].itertuples(index=False)):
            if not (np.isfinite(r.p_red_h) and np.isfinite(r.red_league)):
                self.w[i, 0] = 1.0
                continue
            sc = _scenario_list(r.p_red_h, r.p_red_a, params)
            p = np.array([s[0] for s in sc])
            self.w[i, :len(sc)] = p / p.sum()
            self.mh[i, :len(sc)] = [s[1] for s in sc]
            self.ma[i, :len(sc)] = [s[2] for s in sc]
            self.bh[i], self.ba[i] = expected_multipliers(r.red_league, r.red_league, params)


def matrices(lam, mu, rho, sc: Scenarios, dist=None, pw=None, chunk: int = 800) -> np.ndarray:
    """完整比分矩阵 (n, N+1, N+1)：可选分段收缩 pw=(k, s0)（在红牌混合之前，与风格校准同一位置）+ 分布 dist。"""
    lam, mu, rho = np.asarray(lam, float), np.asarray(mu, float), np.asarray(rho, float)
    if pw is not None:
        lam, mu = piecewise(lam, mu, *pw)
    out = np.empty((len(lam), N + 1, N + 1))
    for lo in range(0, len(lam), chunk):
        sl = slice(lo, lo + chunk)
        l0 = (lam[sl] / sc.bh[sl])[:, None] * sc.mh[sl]
        m0 = (mu[sl] / sc.ba[sl])[:, None] * sc.ma[sl]
        r0 = np.broadcast_to(rho[sl][:, None], l0.shape)
        M = base_matrix(l0, m0, r0, dist)
        out[sl] = np.einsum("ns,nsij->nij", sc.w[sl], M)
    return out


def market_probs(P: np.ndarray) -> dict:
    i, j = G[:, None], G[None, :]
    tot, mar = i + j, i - j
    f = lambda m: (P * m).sum(axis=(1, 2))  # noqa: E731
    return {"h": f(mar > 0), "d": f(mar == 0), "a": f(mar < 0), "o15": f(tot > 1.5), "o25": f(tot > 2.5),
            "o35": f(tot > 3.5), "o45": f(tot > 4.5), "btts": f((i > 0) & (j > 0)), "ho05": f(i + 0 * j > 0.5),
            "ho15": f(i + 0 * j > 1.5), "ao05": f(j + 0 * i > 0.5), "ao15": f(j + 0 * i > 1.5),
            "hm15": f(mar > 1.5), "am15": f(mar < -1.5)}


def outcomes(t: pd.DataFrame) -> dict:
    hg, ag = t["hg"].to_numpy(float), t["ag"].to_numpy(float)
    return {"h": hg > ag, "d": hg == ag, "a": hg < ag, "o15": hg + ag > 1.5, "o25": hg + ag > 2.5, "o35": hg + ag > 3.5,
            "o45": hg + ag > 4.5, "btts": (hg > 0) & (ag > 0), "ho05": hg > 0.5, "ho15": hg > 1.5, "ao05": ag > 0.5,
            "ao15": ag > 1.5, "hm15": hg - ag > 1.5, "am15": ag - hg > 1.5}


def bll(p, y):
    return -np.log(np.clip(np.where(y, p, 1 - p), 1e-12, 1))


def ll_1x2(pr, t):
    hg, ag = t["hg"].to_numpy(float), t["ag"].to_numpy(float)
    p = np.where(hg > ag, pr["h"], np.where(hg == ag, pr["d"], pr["a"]))
    return -np.log(np.clip(p, 1e-12, 1))


def score_ll(P, t):
    hg = np.clip(t["hg"].to_numpy(int), 0, N)
    ag = np.clip(t["ag"].to_numpy(int), 0, N)
    return -np.log(np.clip(P[np.arange(len(t)), hg, ag], 1e-300, 1))


# ---------------------------------------------------------------- 数据
def load(cfg):
    tab = bc.load_table(bc.BASE_TAG)
    tab = tab[tab[["hg", "ag"]].notna().all(axis=1)].copy()
    rc = cfg["model"]["red_card"]
    params = RedCardParams(k_own=rc.get("k_own", 0.85), k_opp=rc.get("k_opp", 1.45))
    return tab, Scenarios(tab, params)


def reference(tab: pd.DataFrame) -> pd.DataFrame:
    """博彩收盘 1X2 + 大小 2.5 反推的比分矩阵（market_blend.implied_params，只作评估；与审计 exp06 同法）。缓存。"""
    from ligue_poly.model.market_blend import implied_params
    from ligue_poly.model.markets import score_matrix

    path = bc.LAB_OUT / "e5_reference.pkl"
    keys = tab[["league", "date", "home", "away"]].astype(str).agg("|".join, axis=1)
    if path.exists():
        R = pd.read_pickle(path)
        if set(keys[tab["season"] >= 2022]) <= set(R.index):
            return R
    rows, idx = [], []
    for k, r in zip(keys, tab.itertuples()):
        if r.season < 2022 or not (np.isfinite(r.close_ph) and np.isfinite(r.close_po25)):
            continue
        lam, mu, rho = implied_params(r.close_ph, r.close_pd, r.close_pa, rho=r.rho, total_line=2.5, p_over=r.close_po25)
        P = score_matrix(lam, mu, rho, N)
        pr = market_probs(P[None])
        rows.append({m: float(v[0]) for m, v in pr.items()})
        idx.append(k)
    R = pd.DataFrame(rows, index=idx)
    bc.LAB_OUT.mkdir(parents=True, exist_ok=True)
    R.to_pickle(path)
    return R


# ---------------------------------------------------------------- 第 1 步：诊断
def diag(cfg):
    tab, sc = load(cfg)
    P = matrices(tab["lam"], tab["mu"], tab["rho"], sc)
    pr = market_probs(P)
    chk = max(float(np.nanmax(np.abs(pr["h"] - tab["p_h"].to_numpy()))),
              float(np.nanmax(np.abs(pr["o25"] - tab["p_o25"].to_numpy()))))
    print(f"向量化矩阵 vs 正式定价（同一张表）：最大差 {chk:.2e}")
    y = outcomes(tab)
    i = G[:, None]
    Eh = (P.sum(axis=2) * G).sum(1)
    Vh = (P.sum(axis=2) * G ** 2).sum(1) - Eh ** 2
    Ea = (P.sum(axis=1) * G).sum(1)
    Va = (P.sum(axis=1) * G ** 2).sum(1) - Ea ** 2
    hg, ag = tab["hg"].to_numpy(float), tab["ag"].to_numpy(float)
    tab = tab.assign(Eh=Eh, Vh=Vh, Ea=Ea, Va=Va, zh=(hg - Eh) ** 2 / Vh, za=(ag - Ea) ** 2 / Va,
                     s=np.log(tab["lam"] / tab["mu"]))
    for per in ("dev", "val", "test"):
        m = bc.harness.period_mask(tab, per)
        print(f"\n--- {per}：Pearson 离散度（实际 (x−E)²/Var 的均值；泊松 ≈ 1）主 {tab.zh[m].mean():.3f}，客 {tab.za[m].mean():.3f}；"
              f"进球均值 模型 主 {Eh[m].mean():.3f} / 实际 {hg[m].mean():.3f}，客 {Ea[m].mean():.3f} / {ag[m].mean():.3f}")
    t = tab[bc.harness.period_mask(tab, "dev") | bc.harness.period_mask(tab, "val")]
    yy = outcomes(t)
    pr_t = {k: v[t.index.map(tab.index.get_loc)] for k, v in pr.items()}
    t = t.assign(**{f"m_{k}": pr_t[k] for k in ("ho15", "hm15", "o35", "am15", "ao15")},
                 **{f"y_{k}": yy[k] for k in ("ho15", "hm15", "o35", "am15", "ao15")})
    t["sbin"] = pd.qcut(t["s"], 8)
    t["lbin"] = pd.qcut(t["lam"], 8)
    for b in ("sbin", "lbin"):
        g = t.groupby(b, observed=True)
        d = pd.DataFrame({"n": g.size(), "lam": g["lam"].mean(), "hg": g["hg"].mean(), "Eh": g["Eh"].mean(),
                          "disp_h": g["zh"].mean(),
                          **{f"{k}_m/y": g[f"m_{k}"].mean().round(3).astype(str) + "/" + g[f"y_{k}"].mean().round(3).astype(str)
                             for k in ("ho15", "hm15", "o35", "am15")}})
        print(f"\n--- 开发期 + 验证期，按 {'s = ln(λ/μ)' if b == 'sbin' else 'λ'} 八分位：")
        print(d.round(3).to_string())


# ---------------------------------------------------------------- 第 2 步：开发期拟合
def objective(kind, theta, t, sc_t):
    if kind == "nb":
        ah, aa = np.exp(theta)  # α > 0
        P = matrices(t["lam"], t["mu"], t["rho"], sc_t, dist={"nb": (ah, aa)})
    elif kind == "cmp":
        nh, na = np.exp(theta)
        P = matrices(t["lam"], t["mu"], t["rho"], sc_t, dist={"cmp": (nh, na)})
    elif kind == "bp":
        c = 1 / (1 + np.exp(-theta[0])) * 0.9  # c ∈ (0, 0.9)
        P = matrices(t["lam"], t["mu"], np.zeros(len(t)), sc_t, dist={"bp": c})
    elif kind == "pw":
        k, s0 = 1 / (1 + np.exp(-theta[0])), theta[1]
        P = matrices(t["lam"], t["mu"], t["rho"], sc_t, pw=(k, s0))
    else:
        P = matrices(t["lam"], t["mu"], t["rho"], sc_t)
    return float(score_ll(P, t).sum())


def decode(kind, x):
    if kind == "nb":
        return {"nb": [float(v) for v in np.exp(x)]}
    if kind == "cmp":
        return {"cmp": [float(v) for v in np.exp(x)]}
    if kind == "bp":
        return {"bp": float(1 / (1 + np.exp(-x[0])) * 0.9)}
    return {"pw": [float(1 / (1 + np.exp(-x[0]))), float(x[1])]}


def sub_sc(sc, idx):
    s = Scenarios.__new__(Scenarios)
    for a in ("w", "mh", "ma", "bh", "ba"):
        setattr(s, a, getattr(sc, a)[idx])
    return s


def fit(cfg):
    tab, sc = load(cfg)
    dev = bc.harness.period_mask(tab, "dev")
    fits = {}
    for lg in ("F1", "F2"):
        idx = np.where(dev & (tab["league"] == lg).to_numpy())[0]
        t, s_t = tab.iloc[idx], sub_sc(sc, idx)
        base = objective("poisson", None, t, s_t)
        P0 = matrices(t["lam"], t["mu"], np.zeros(len(t)), s_t)
        fits[lg] = {"n": int(len(t)), "base_nll": base, "rho0_gain_per_match": (base - float(score_ll(P0, t).sum())) / len(t),
                    "rho_mean": float(t["rho"].mean())}
        print(lg, fits[lg], flush=True)
        for kind, x0, bounds in (("nb", np.log([0.02, 0.02]), [(np.log(1e-6), np.log(1.0))] * 2),
                                 ("cmp", [0.05, 0.0], [(np.log(0.5), np.log(2.0))] * 2),
                                 ("bp", [-3.0], [(-12, 4)]),
                                 ("pw", [-1.5, 0.3], [(-8, 6), (-0.5, 2.0)])):
            best = None
            starts = [x0] if kind != "pw" else [[-1.5, 0.0], [-1.5, 0.4], [-1.5, 0.8], [0.0, 0.4]]
            for st in starts:
                # 无导数（Nelder–Mead，带边界）：cmp 的 θ 是迭代解出来的，有限差分梯度不可靠
                r = minimize(lambda x: objective(kind, x, t, s_t), np.array(st, float), method="Nelder-Mead",
                             bounds=bounds, options={"maxiter": 300, "xatol": 1e-4, "fatol": 1e-3})
                if best is None or r.fun < best.fun:
                    best = r
            fits[lg][kind] = {**decode(kind, best.x), "nll": float(best.fun), "gain_per_match": (base - best.fun) / len(t)}
            print(f"{lg} {kind}: {fits[lg][kind]}", flush=True)
    (bc.LAB_OUT / "e5_fits.json").write_text(json.dumps(fits, indent=1), encoding="utf-8")
    return fits


# ---------------------------------------------------------------- 第 3 步：验证期评估
def variant_probs(kind, prm, tab, sc):
    out = {}
    for lg in ("F1", "F2"):
        idx = np.where((tab["league"] == lg).to_numpy())[0]
        t, s_t = tab.iloc[idx], sub_sc(sc, idx)
        p = prm[lg][kind] if prm else None
        if kind == "nb":
            P = matrices(t["lam"], t["mu"], t["rho"], s_t, dist={"nb": tuple(p["nb"])})
        elif kind == "cmp":
            P = matrices(t["lam"], t["mu"], t["rho"], s_t, dist={"cmp": tuple(p["cmp"])})
        elif kind == "bp":
            P = matrices(t["lam"], t["mu"], np.zeros(len(t)), s_t, dist={"bp": p["bp"]})
        elif kind == "pw":
            P = matrices(t["lam"], t["mu"], t["rho"], s_t, pw=tuple(p["pw"]))
        else:
            P = matrices(t["lam"], t["mu"], t["rho"], s_t)
        pr = market_probs(P)
        for m, v in pr.items():
            out.setdefault(m, np.empty(len(tab)))[idx] = v
        out.setdefault("score_ll", np.empty(len(tab)))[idx] = score_ll(P, t)
    return out


def evaluate(cfg, fits, periods=("val", "test")):
    tab, sc = load(cfg)
    R = reference(tab)
    keys = tab[["league", "date", "home", "away"]].astype(str).agg("|".join, axis=1).to_numpy()
    y = outcomes(tab)
    base = variant_probs("poisson", None, tab, sc)
    res = {}
    for kind in KINDS:
        var = variant_probs(kind, fits, tab, sc)
        res[kind] = {}
        for per in periods:
            for lg in ("ALL", "F1", "F2"):
                m = bc.harness.period_mask(tab, per) & np.isin(keys, R.index)
                if lg != "ALL":
                    m &= (tab["league"] == lg).to_numpy()
                ref = R.loc[keys[m]]
                rows = {}
                for mk in MARKETS:
                    yy = y[mk][m]
                    lb, lv = bll(base[mk][m], yy), bll(var[mk][m], yy)
                    lr = bll(ref[mk].to_numpy(float), yy)
                    gap_b = bc.harness.cluster_ci(lb - lr)
                    gap_v = bc.harness.cluster_ci(lv - lr)
                    dd = bc.harness.cluster_ci(lv - lb)
                    inb_b = (base[mk][m] >= 0.35) & (base[mk][m] <= 0.65)
                    inb_v = (var[mk][m] >= 0.35) & (var[mk][m] <= 0.65)
                    rows[mk] = {"gap_base": round(gap_b[0], 5), "gap_base_ci": [round(gap_b[1], 5), round(gap_b[2], 5)],
                                "gap_new": round(gap_v[0], 5), "gap_new_ci": [round(gap_v[1], 5), round(gap_v[2], 5)],
                                "diff": round(dd[0], 5), "diff_ci": [round(dd[1], 5), round(dd[2], 5)],
                                "band_n_base": int(inb_b.sum()), "band_err_base_pp":
                                    round(100 * float(base[mk][m][inb_b].mean() - yy[inb_b].mean()), 2) if inb_b.any() else None,
                                "band_n_new": int(inb_v.sum()), "band_err_new_pp":
                                    round(100 * float(var[mk][m][inb_v].mean() - yy[inb_v].mean()), 2) if inb_v.any() else None}
                lb1, lv1 = ll_1x2(base, tab)[m], ll_1x2(var, tab)[m]
                d1 = bc.harness.cluster_ci(lv1 - lb1)
                ds = bc.harness.cluster_ci(var["score_ll"][m] - base["score_ll"][m])
                rows["1x2"] = {"diff": round(d1[0], 5), "diff_ci": [round(d1[1], 5), round(d1[2], 5)]}
                rows["score"] = {"diff": round(ds[0], 5), "diff_ci": [round(ds[1], 5), round(ds[2], 5)]}
                res[kind][f"{per}:{lg}"] = {"n": int(m.sum()), "markets": rows}
    return res


def verdict(r: dict) -> dict:
    mk = r["markets"]
    t1 = all(mk[k]["gap_new"] <= 0.5 * mk[k]["gap_base"] and mk[k]["diff_ci"][1] < 0 for k in TARGETS)
    t2 = mk["1x2"]["diff"] <= 0.0003 and mk["o25"]["diff"] <= 0.0003
    t3 = all(mk[k]["band_err_new_pp"] is not None and abs(mk[k]["band_err_new_pp"]) < 1.0 for k in TARGETS)
    return {"rule1_halve_gap": bool(t1), "rule2_1x2_ou25": bool(t2), "rule3_band_reliability": bool(t3),
            "pass": bool(t1 and t2 and t3)}


def report(cfg):
    fits = json.loads((bc.LAB_OUT / "e5_fits.json").read_text(encoding="utf-8"))
    res = evaluate(cfg, fits)
    out = {"fits": fits, "results": res, "verdict": {}}
    for kind in KINDS:
        print(f"\n===== 候选 {kind}：开发期拟合 F1 {fits['F1'][kind]} | F2 {fits['F2'][kind]}")
        for key in ("val:ALL", "test:ALL", "val:F1", "val:F2"):
            r = res[kind][key]
            rows = []
            for m in MARKETS:
                x = r["markets"][m]
                rows.append({"market": m, "gap_base": x["gap_base"], "gap_new": x["gap_new"], "diff": x["diff"],
                             "diff_ci": f"[{x['diff_ci'][0]:+.5f},{x['diff_ci'][1]:+.5f}]",
                             "band_err_base": x["band_err_base_pp"], "band_err_new": x["band_err_new_pp"],
                             "band_n": x["band_n_new"]})
            print(f"--- {key}（n = {r['n']}）：1X2 配对差 {r['markets']['1x2']}，比分 LL 配对差 {r['markets']['score']}")
            print(pd.DataFrame(rows).to_string(index=False))
        v = verdict(res[kind]["val:ALL"])
        out["verdict"][kind] = v
        print(f"判定（验证期，两联赛合并）：{v}")
    (bc.LAB_OUT / "e5_results.json").write_text(json.dumps(bc.harness.clean_json(out), ensure_ascii=False, indent=1),
                                                encoding="utf-8")



# ---------------------------------------------------------------- 探索（不参与采用判定）
def explore(cfg):
    """诊断看到"近几季主队进球被高估约 2–3%"之后追加的探索：每个联赛在开发期拟合一个主队进球倍数 λ × e^h
    （客队不变），看验证期目标盘口的差距。因为是看过验证期诊断之后才想到的，**只作线索、不作采用依据**。"""
    from scipy.optimize import minimize_scalar

    tab, sc = load(cfg)
    dev = bc.harness.period_mask(tab, "dev")
    R = reference(tab)
    keys = tab[["league", "date", "home", "away"]].astype(str).agg("|".join, axis=1).to_numpy()
    y = outcomes(tab)
    out = {}
    lam = tab["lam"].to_numpy(float).copy()
    for lg in ("F1", "F2"):
        idx = np.where(dev & (tab["league"] == lg).to_numpy())[0]
        t, s_t = tab.iloc[idx], sub_sc(sc, idx)
        f = lambda h: float(score_ll(matrices(t["lam"] * np.exp(h), t["mu"], t["rho"], s_t), t).sum())  # noqa: E731
        r = minimize_scalar(f, bounds=(-0.1, 0.1), method="bounded")
        out[lg] = round(float(r.x), 4)
        m = (tab["league"] == lg).to_numpy()
        lam[m] = lam[m] * np.exp(r.x)
    base = market_probs(matrices(tab["lam"], tab["mu"], tab["rho"], sc))
    var = market_probs(matrices(lam, tab["mu"], tab["rho"], sc))
    m = bc.harness.period_mask(tab, "val") & np.isin(keys, R.index)
    ref = R.loc[keys[m]]
    rows = []
    for mk in ("h", "a", "o25", "o35", "ho15", "hm15", "am15", "btts"):
        lb, lv, lr = bll(base[mk][m], y[mk][m]), bll(var[mk][m], y[mk][m]), bll(ref[mk].to_numpy(float), y[mk][m])
        d = bc.harness.cluster_ci(lv - lb)
        rows.append({"market": mk, "gap_base": round(float((lb - lr).mean()), 5), "gap_new": round(float((lv - lr).mean()), 5),
                     "diff": round(d[0], 5), "diff_ci": f"[{d[1]:+.5f},{d[2]:+.5f}]"})
    d1 = bc.harness.cluster_ci(ll_1x2(var, tab)[m] - ll_1x2(base, tab)[m])
    print(f"探索：开发期拟合的主队进球倍数 h = {out}（λ × e^h）；验证期 1X2 配对差 {d1[0]:+.5f} [{d1[1]:+.5f},{d1[2]:+.5f}]")
    print(pd.DataFrame(rows).to_string(index=False))
    (bc.LAB_OUT / "e5_explore_home_scale.json").write_text(json.dumps({"h": out, "rows": rows}, ensure_ascii=False, indent=1),
                                                           encoding="utf-8")


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "report"
    cfg = bc.config()
    {"diag": diag, "fit": fit, "report": report, "explore": explore}[step](cfg)
