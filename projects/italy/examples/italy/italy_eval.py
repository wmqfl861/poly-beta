"""意大利联赛特有因素：在“当前模型 + 每周校准”的基础上，再按联赛估计这些因素对进球率 / 平局的影响，
每 4 周用此前全部比赛重估（只用过去），在 2022-08 至 2026-12 上和不加这些因素比。"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.stats import poisson  # noqa: E402

from calcio_edge.backtest import calibrate as cal  # noqa: E402
from calcio_edge.backtest.real import FitParams, walk_forward_predict  # noqa: E402
from calcio_edge.data.history import add_market_implied, add_proxy_xg, load_history  # noqa: E402
from calcio_edge.model.italy import FEATURES, match_features  # noqa: E402

OUT = ROOT / "reports/italy/work"
OUT.mkdir(parents=True, exist_ok=True)
N = 11


def base_predictions():
    f = OUT / "base.pkl"
    if f.exists():
        return pd.read_pickle(f)
    df = load_history(str(ROOT / "data/raw"))
    df, _ = add_proxy_xg(df)
    df = add_market_implied(df, str(ROOT / "data/cache/market_implied.csv"))
    pred = walk_forward_predict(df, "2020-08-01", "2026-12-08", 7, FitParams(60, 0.7, 1.2, 45, 0.8, True))
    table = cal.wf_calibration(pred)
    p = pred.dropna(subset=["t_bar"]).copy()
    p["week_start"] = p["date"].dt.to_period("W-SUN").dt.start_time.dt.normalize()
    p = p.merge(table[["league", "week_start", "beta", "k", "theta"]], on=["league", "week_start"], how="left")
    p[["beta", "k", "theta"]] = p[["beta", "k", "theta"]].fillna({"beta": 0.0, "k": 1.0, "theta": 0.0})
    lam, mu = cal.stretch_arr(p["lam"].to_numpy(), p["mu"].to_numpy(), p["beta"].to_numpy())
    p["lc"], p["mc"] = cal.shrink_arr(lam, mu, p["t_bar"].to_numpy(), p["k"].to_numpy())
    feats = match_features(df, p[["date", "league", "home", "away"]])
    p = pd.concat([p, feats], axis=1)
    p.to_pickle(f)
    return p


def score_matrix_vec(lam, mu, rho, theta):
    k = np.arange(N)
    P = poisson.pmf(k[None, :], lam[:, None])[:, :, None] * poisson.pmf(k[None, :], mu[:, None])[:, None, :]
    lo, hi = np.maximum(-1 / lam, -1 / mu), np.minimum(1 / (lam * mu), 1.0)
    r = np.clip(rho, lo + 1e-9, hi - 1e-9)
    P[:, 0, 0] *= 1 - lam * mu * r
    P[:, 0, 1] *= 1 + lam * r
    P[:, 1, 0] *= 1 + mu * r
    P[:, 1, 1] *= 1 - r
    P = np.clip(P, 0, None)
    P /= P.sum(axis=(1, 2), keepdims=True)
    d = np.einsum("nii->ni", P).copy()
    pdr = d.sum(1)
    th = np.clip(theta, -pdr / (1 - pdr) + 1e-9, 0.5)
    P = (1 - th)[:, None, None] * P
    idx = np.arange(N)
    P[:, idx, idx] += (th / pdr)[:, None] * d
    return P


def metrics(p, lam, mu, theta):
    P = score_matrix_vec(lam, mu, p["rho"].to_numpy(), theta)
    hg, ag = p["hg"].to_numpy().astype(int), p["ag"].to_numpy().astype(int)
    i, j = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
    ph, pdw, pa = (P * (i > j)).sum((1, 2)), np.einsum("nii->n", P), (P * (i < j)).sum((1, 2))
    po, pb = (P * ((i + j) > 2.5)).sum((1, 2)), (P * ((i > 0) & (j > 0))).sum((1, 2))
    y = np.select([hg > ag, hg == ag], [0, 1], 2)
    P3 = np.stack([ph, pdw, pa], 1)
    l1 = -np.log(np.clip(P3[np.arange(len(y)), y], 1e-12, None))
    lo = -np.where(hg + ag > 2.5, np.log(po), np.log(1 - po))
    lb = -np.where((hg > 0) & (ag > 0), np.log(pb), np.log(1 - pb))
    ls = -np.log(np.clip(P[np.arange(len(y)), np.minimum(hg, N - 1), np.minimum(ag, N - 1)], 1e-12, None))
    return pd.DataFrame({"l1": l1, "lo": lo, "lb": lb, "ls": ls, "pdraw": pdw, "ptot": lam + mu}, index=p.index)


def fit_rates(y, off, X, sd=0.1):
    """泊松回归（带偏移量 log 基础进球率，岭先验）：y ~ Poisson(exp(off + X b))。"""
    def f(b):
        z = off + X @ b
        e = np.exp(z)
        return -(y @ z - e.sum()) + 0.5 * np.sum((b / sd) ** 2), -(X.T @ (y - e)) + b / sd**2
    b = minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x
    z = off + X @ b
    H = (X * np.exp(z)[:, None]).T @ X + np.eye(X.shape[1]) / sd**2
    return b, np.sqrt(np.diag(np.linalg.inv(H)))


def fit_draw(p, lam, mu, Z, sd=0.05):
    """平局膨胀的额外项：θ = θ_基础 + Z·δ，按比分的似然估。"""
    hg, ag = p["hg"].to_numpy().astype(int), p["ag"].to_numpy().astype(int)
    rho, th0 = p["rho"].to_numpy(), p["theta"].to_numpy()

    def nll(dl):
        P = score_matrix_vec(lam, mu, rho, th0 + Z @ dl)
        pr = P[np.arange(len(hg)), np.minimum(hg, N - 1), np.minimum(ag, N - 1)]
        return -np.sum(np.log(np.clip(pr, 1e-12, None))) + 0.5 * np.sum((dl / sd) ** 2)
    return minimize(nll, np.zeros(Z.shape[1]), method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-3, "maxiter": 400}).x


RATE_FEATS = list(FEATURES)
DRAW_FEATS = ["derby", "both_settled"]


def design(p):
    X = p[RATE_FEATS].to_numpy(float)
    Z = np.column_stack([p["derby_city"] + p["derby_region"], p["settled_h"] * p["settled_a"]])
    return X, Z


def walk_forward(p, step_weeks=4, start="2021-08-01", draw=True, sd=0.1, feats=None):
    """返回每场的调整后 λ、μ、θ（训练只用此前的比赛）。feats：只用这些特征（其余系数为 0）。"""
    assert p["date"].is_monotonic_increasing  # 调用方已经排好序；这里不能再排（同一天的比赛顺序会变）
    lam, mu, th = p["lc"].to_numpy().copy(), p["mc"].to_numpy().copy(), p["theta"].to_numpy().copy()
    X, Z = design(p)
    use = np.array([f in (feats or RATE_FEATS) for f in RATE_FEATS])
    cursor, end = pd.Timestamp(start), p["date"].max() + pd.Timedelta(days=1)
    coefs = []
    while cursor < end:
        nxt = cursor + pd.Timedelta(weeks=step_weeks)
        for lg in p["league"].unique():
            tr = ((p["date"] < cursor) & (p["league"] == lg)).to_numpy()
            te = ((p["date"] >= cursor) & (p["date"] < nxt) & (p["league"] == lg)).to_numpy()
            if tr.sum() < 300 or not te.any():
                continue
            cols = use & (X[tr].std(0) > 0)
            if cols.any():
                bh, _ = fit_rates(p["hg"].to_numpy(float)[tr], np.log(p["lc"].to_numpy()[tr]), X[tr][:, cols], sd)
                ba, _ = fit_rates(p["ag"].to_numpy(float)[tr], np.log(p["mc"].to_numpy()[tr]), X[tr][:, cols], sd)
                lam[te] = p["lc"].to_numpy()[te] * np.exp(X[te][:, cols] @ bh)
                mu[te] = p["mc"].to_numpy()[te] * np.exp(X[te][:, cols] @ ba)
                coefs.append({"cursor": cursor, "league": lg, **{f"h_{f}": v for f, v in zip(np.array(RATE_FEATS)[cols], bh)},
                              **{f"a_{f}": v for f, v in zip(np.array(RATE_FEATS)[cols], ba)}})
            if draw:
                zc = Z[tr].std(0) > 0
                if zc.any():
                    lt = p["lc"].to_numpy()[tr] * np.exp(X[tr][:, cols] @ bh) if cols.any() else p["lc"].to_numpy()[tr]
                    mt = p["mc"].to_numpy()[tr] * np.exp(X[tr][:, cols] @ ba) if cols.any() else p["mc"].to_numpy()[tr]
                    dl = fit_draw(p[tr], lt, mt, Z[tr][:, zc])
                    th[te] = p["theta"].to_numpy()[te] + Z[te][:, zc] @ dl
        cursor = nxt
    return p.index, lam, mu, th, pd.DataFrame(coefs)


if __name__ == "__main__":
    t0 = time.time()
    p = base_predictions()
    print(f"基础预测 {len(p)} 场（{time.time() - t0:.0f}s）", flush=True)
    p = p.sort_values("date", kind="stable").reset_index(drop=True)
    ev = (p["date"] >= "2022-08-01").to_numpy()
    base = metrics(p, p["lc"].to_numpy(), p["mc"].to_numpy(), p["theta"].to_numpy())
    variants = {"全部因素": dict(), "只有地理": dict(feats=["dist", "island"], draw=False),
                "只有休息": dict(feats=["short_h", "short_a"], draw=False),
                "只有升降级": dict(feats=["prom_h", "prom_a", "releg_h", "releg_a", "newc_h", "newc_a"], draw=False),
                "只有赛季末动力": dict(feats=["settled_h", "settled_a"], draw=False),
                "只有德比": dict(feats=["derby_city", "derby_region"], draw=True)}
    rows = []
    for name, kw in variants.items():
        t1 = time.time()
        idx, lam, mu, th, coefs = walk_forward(p, **kw)
        m = metrics(p, lam, mu, th)
        if name == "全部因素":
            coefs.to_pickle(OUT / "coefs_all.pkl")
            pd.DataFrame({"lam": lam, "mu": mu, "theta": th}).to_pickle(OUT / "adj_all.pkl")
        for lg in ("serie_a", "serie_b"):
            for s_ in ("2022/23–2024/25", "2025/26–2026/27", "合计"):
                sel = ev & (p["league"] == lg).to_numpy()
                if s_ == "2022/23–2024/25":
                    sel &= (p["date"] < "2025-08-01").to_numpy()
                elif s_ == "2025/26–2026/27":
                    sel &= (p["date"] >= "2025-08-01").to_numpy()
                r = {"版本": name, "联赛": lg, "区间": s_, "场次": int(sel.sum())}
                for c in ("l1", "lo", "lb", "ls"):
                    d = m.loc[sel, c] - base.loc[sel, c]
                    r[c] = 1000 * d.mean()
                    r[c + "_se"] = 1000 * d.std(ddof=1) / np.sqrt(sel.sum())
                rows.append(r)
        print(f"{name}（{time.time() - t1:.0f}s）", flush=True)
    r = pd.DataFrame(rows)
    r.to_pickle(OUT / "result.pkl")
    pd.set_option("display.width", 250)
    print("对数损失变化 ×1000（负 = 比现在的模型更准）：l1 胜平负、lo 大小2.5、lb 双方进球、ls 准确比分")
    print(r.round(2).to_string(index=False))
