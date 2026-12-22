"""意大利联赛的比分分布修正（按联赛估计、滚动、只用过去）：
    P'(i,j) ∝ P(i,j) · exp( c00·[0-0] + cd·[其他平局] + cdc·[平局]·(接近程度 − 0.5) + c1·[一球差] + cb·[双方都进球] )
接近程度 = 1 − |P(主胜) − P(客胜)|。修正前的 P 来自现在的模型（+ 每周校准）。"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

from italy_eval import N, score_matrix_vec  # noqa: E402

OUT = ROOT / "reports/italy/work"
I, J = np.meshgrid(np.arange(N), np.arange(N), indexing="ij")
MASKS = {"c00": (I == 0) & (J == 0), "cd": (I == J) & (I > 0), "c1": np.abs(I - J) == 1, "cb": (I > 0) & (J > 0)}
NAMES = ["c00", "cd", "cdc", "c1", "cb"]


def feats(P):
    """逐场逐比分的特征 (n, N, N, 5)。"""
    ph, pa = (P * (I > J)).sum((1, 2)), (P * (I < J)).sum((1, 2))
    close = 1 - np.abs(ph - pa) - 0.5
    F = np.zeros(P.shape + (5,))
    F[..., 0] = MASKS["c00"]
    F[..., 1] = MASKS["cd"]
    F[..., 2] = (I == J)[None] * close[:, None, None]
    F[..., 3] = MASKS["c1"]
    F[..., 4] = MASKS["cb"]
    return F


def tilt(P, F, c):
    W = P * np.exp(F @ c)
    return W / W.sum((1, 2), keepdims=True)


def fit(P, F, hg, ag, sd=0.3, use=None):
    use = np.ones(5, bool) if use is None else use
    n = np.arange(len(hg))
    Fo = F[n, np.minimum(hg, N - 1), np.minimum(ag, N - 1)][:, use]
    Fu = F[..., use]
    lP = np.log(np.clip(P[n, np.minimum(hg, N - 1), np.minimum(ag, N - 1)], 1e-12, None))

    def f(c):
        W = P * np.exp(Fu @ c)
        Z = W.sum((1, 2))
        Q = W / Z[:, None, None]
        ll = np.sum(lP + Fo @ c - np.log(Z)) - 0.5 * np.sum((c / sd) ** 2)
        g = Fo.sum(0) - np.einsum("nij,nijk->k", Q, Fu) - c / sd**2
        return -ll, -g

    r = minimize(f, np.zeros(use.sum()), jac=True, method="L-BFGS-B")
    out = np.zeros(5)
    out[use] = r.x
    return out


def losses(P, hg, ag):
    ph, pdw, pa = (P * (I > J)).sum((1, 2)), np.einsum("nii->n", P), (P * (I < J)).sum((1, 2))
    po, pb = (P * ((I + J) > 2.5)).sum((1, 2)), (P * ((I > 0) & (J > 0))).sum((1, 2))
    y = np.select([hg > ag, hg == ag], [0, 1], 2)
    P3 = np.stack([ph, pdw, pa], 1)
    n = np.arange(len(y))
    return pd.DataFrame({
        "l1": -np.log(np.clip(P3[n, y], 1e-12, None)),
        "lo": -np.where(hg + ag > 2.5, np.log(po), np.log(1 - po)),
        "lb": -np.where((hg > 0) & (ag > 0), np.log(pb), np.log(1 - pb)),
        "ls": -np.log(np.clip(P[n, np.minimum(hg, N - 1), np.minimum(ag, N - 1)], 1e-12, None)),
        "pd": pdw, "p00": P[:, 0, 0], "p22": P[:, 2, 2]})


if __name__ == "__main__":
    t0 = time.time()
    p = pd.read_pickle(OUT / "base.pkl").sort_values("date", kind="stable").reset_index(drop=True)
    P0 = score_matrix_vec(p["lc"].to_numpy(), p["mc"].to_numpy(), p["rho"].to_numpy(), p["theta"].to_numpy())
    F = feats(P0)
    hg, ag = p["hg"].to_numpy().astype(int), p["ag"].to_numpy().astype(int)
    variants = {"全部五项": None, "只修 0-0 和平局": np.array([1, 1, 0, 0, 0], bool),
                "平局随接近程度变": np.array([0, 1, 1, 0, 0], bool), "0-0 + 平局随接近程度 + 一球差": np.array([1, 1, 1, 1, 0], bool)}
    base = losses(P0, hg, ag)
    ev = (p["date"] >= "2022-08-01").to_numpy()
    rows, coefs = [], []
    for name, use in variants.items():
        P1 = P0.copy()
        cursor = pd.Timestamp("2021-08-01")
        while cursor <= p["date"].max():
            nxt = cursor + pd.Timedelta(weeks=8)
            for lg in ("serie_a", "serie_b"):
                tr = ((p["date"] < cursor) & (p["league"] == lg)).to_numpy()
                te = ((p["date"] >= cursor) & (p["date"] < nxt) & (p["league"] == lg)).to_numpy()
                if tr.sum() < 300 or not te.any():
                    continue
                c = fit(P0[tr], F[tr], hg[tr], ag[tr], use=use)
                P1[te] = tilt(P0[te], F[te], c)
                coefs.append({"版本": name, "cursor": cursor, "league": lg, **dict(zip(NAMES, c))})
            cursor = nxt
        m = losses(P1, hg, ag)
        for lg in ("serie_a", "serie_b"):
            for per, sel_d in (("2022/23–2024/25", (p["date"] < "2025-08-01")), ("2025/26–2026/27", (p["date"] >= "2025-08-01")), ("合计", p["date"] > "1900")):
                sel = ev & (p["league"] == lg).to_numpy() & sel_d.to_numpy()
                r = {"版本": name, "联赛": lg, "区间": per, "场次": int(sel.sum())}
                for c_ in ("l1", "lo", "lb", "ls"):
                    d = m.loc[sel, c_] - base.loc[sel, c_]
                    r[c_] = 1000 * d.mean()
                    r[c_ + "_se"] = 1000 * d.std(ddof=1) / np.sqrt(sel.sum())
                r["0-0 预测/实际"] = f"{100 * m.loc[sel, 'p00'].mean():.1f}/{100 * ((hg == 0) & (ag == 0))[sel].mean():.1f}"
                r["2-2 预测/实际"] = f"{100 * m.loc[sel, 'p22'].mean():.1f}/{100 * ((hg == 2) & (ag == 2))[sel].mean():.1f}"
                rows.append(r)
        if name == "全部五项":
            np.save(OUT / "tilt_P_all.npy", P1)
        print(f"{name}（{time.time() - t0:.0f}s）", flush=True)
    r = pd.DataFrame(rows)
    pd.to_pickle({"res": r, "coefs": pd.DataFrame(coefs)}, OUT / "tilt_result.pkl")
    pd.set_option("display.width", 250)
    print("对数损失变化 ×1000（负 = 更准）：l1 胜平负、lo 大小2.5、lb 双方进球、ls 准确比分")
    print(r.round(2).to_string(index=False))
    c = pd.DataFrame(coefs)
    print(c[c["版本"] == "全部五项"].groupby("league")[NAMES].last().round(3).to_string())
