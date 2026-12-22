"""v5（现状）vs v6（历史 xG + 新权重）：同一批比赛，统计核心 / +修正层 / +风格校准的 log loss，以及 35%–65% 下注模拟。"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import sys
import numpy as np, pandas as pd
from ligue_poly.model.core import apply_style
from ligue_poly.model.markets import score_matrix
from ligue_poly.research import model_lab as ml

STYLE = {"F1": {"home_shift": 0.033}, "F2": {"home_shift": 0.034, "goal_bias": 0.031}}
A, B = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("v5", "v6")


def final(tag):
    g = pd.read_pickle(f"{DATA}/lab_{tag}_gbm_noped.pkl")
    st = [apply_style(l, m, STYLE[lg]) if np.isfinite(l) else (np.nan, np.nan) for l, m, lg in zip(g.lam_g, g.mu_g, g.league)]
    g["lam_s"], g["mu_s"] = [a for a, _ in st], [b for _, b in st]
    return g


def ll(d, lam, mu):
    l1, lo = [], []
    y = ml.outcome_index(d)
    over = (d.hg + d.ag > 2.5).to_numpy()
    for k, (l, m, r) in enumerate(zip(d[lam], d[mu], d["rho"])):
        P = score_matrix(l, m, r)
        p = [np.tril(P, -1).sum(), np.trace(P), np.triu(P, 1).sum()]
        I, J = np.indices(P.shape)
        po = P[(I + J) > 2.5].sum()
        l1.append(-np.log(max(p[y[k]], 1e-12))); lo.append(-np.log(max(po if over[k] else 1 - po, 1e-12)))
    return np.array(l1), np.array(lo)


ga, gb = final(A), final(B)
common = ga.index.intersection(gb.index)
ga, gb = ga.loc[common], gb.loc[common]
ok = np.isfinite(ga.lam_g) & np.isfinite(gb.lam_g)
ga, gb = ga[ok], gb[ok]
rows = []
for lg in ("F1", "F2"):
    for per, sel in (("2016-21", lambda d: (d.season >= 2016) & (d.season <= 2021)), ("2022-25", lambda d: (d.season >= 2022) & (d.season <= 2025)),
                     ("2026-27", lambda d: d.season >= 2026), ("2022+", lambda d: d.season >= 2022)):
        m = ((ga.league == lg) & sel(ga)).to_numpy()
        da, db = ga[m], gb[m]
        r = {"league": lg, "period": per, "n": int(m.sum())}
        for name, (lam, mu) in (("core", ("lam", "mu")), ("final", ("lam_s", "mu_s"))):
            a1, ao = ll(da, lam, mu); b1, bo = ll(db, lam, mu)
            r[f"{name}_1x2"] = f"{a1.mean():.4f}→{b1.mean():.4f} ({(b1 - a1).mean():+.4f}±{(b1 - a1).std() / np.sqrt(len(a1)):.4f})"
            r[f"{name}_ou"] = f"{ao.mean():.4f}→{bo.mean():.4f} ({(bo - ao).mean():+.4f}±{(bo - ao).std() / np.sqrt(len(ao)):.4f})"
        rows.append(r)
pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 60)
print(pd.DataFrame(rows).to_string(index=False))


def with_probs(d):
    d = d.copy()
    pr = [ml._probs(score_matrix(l, m, r), d.loc[i]) for i, l, m, r in zip(d.index, d.lam_s, d.mu_s, d.rho)]
    for k in ("p_h", "p_d", "p_a", "p_o25", "p_btts", "p_ahh_open", "p_ahh_close"):
        d[k] = [x.get(k, np.nan) for x in pr]
    return d


for tag, g in ((A, ga), (B, gb)):
    t = with_probs(g[g.season >= 2022])
    print(f"\n[{tag}] 35%-65%, open, 2022+:")
    print(ml.band_report(t, at="open", bands=((0.35, 0.65),)).to_string(index=False))
    for lg in ("F1", "F2"):
        r = ml.band_report(t[t.league == lg], at="open", bands=((0.35, 0.65),))
        print(lg, r[r.group == "all"][["bets", "hit_rate", "exp_hit_market", "roi", "roi_ci95", "clv"]].to_string(index=False, header=False))
