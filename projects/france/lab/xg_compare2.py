"""多个版本（lab_<tag>.pkl，含 lam_g/mu_g）加风格校准后的 log loss 与 35%–65% 下注模拟，同一批比赛。"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import sys
import numpy as np, pandas as pd
from ligue_poly.model.core import apply_style
from ligue_poly.model.markets import score_matrix
from ligue_poly.research import model_lab as ml

STYLE = {"F1": {"home_shift": 0.033}, "F2": {"home_shift": 0.034, "goal_bias": 0.031}}
TAGS = sys.argv[1:]
G = {}
for t in TAGS:
    g = pd.read_pickle(f"{DATA}/lab_{t}.pkl")
    G[t] = g[np.isfinite(g.lam_g)]
common = sorted(set.intersection(*[set(g.index) for g in G.values()]))
rows, bets = [], []
for t, g in G.items():
    g = g.loc[common].copy()
    pr = []
    for l, m, r, lg in zip(g.lam_g, g.mu_g, g.rho, g.league):
        l2, m2 = apply_style(l, m, STYLE[lg])
        pr.append(ml._probs(score_matrix(l2, m2, r), {}))
    for k in ("p_h", "p_d", "p_a", "p_o25"):
        g[k] = [x[k] for x in pr]
    for k in ("p_ahh_open", "p_ahh_close"):
        g[k] = np.nan
    y = ml.outcome_index(g)
    P = g[["p_h", "p_d", "p_a"]].to_numpy(float)
    l1 = ml._ll(P[np.arange(len(g)), y])
    over = (g.hg + g.ag > 2.5).to_numpy()
    lo = ml._ll(np.where(over, g.p_o25, 1 - g.p_o25))
    for lg in ("F1", "F2"):
        for per, sel in (("2016-21", (g.season >= 2016) & (g.season <= 2021)), ("2022-25", (g.season >= 2022) & (g.season <= 2025)),
                         ("2026-27", g.season >= 2026)):
            s = ((g.league == lg) & sel).to_numpy()
            rows.append({"tag": t, "lg": lg, "per": per, "n": int(s.sum()), "1x2": round(l1[s].mean(), 4), "ou": round(lo[s].mean(), 4)})
    t2 = g[g.season >= 2022]
    t2 = t2.assign(**{k: np.nan for k in ("p_ahh_open", "p_ahh_close")})
    for lg in ("all", "F1", "F2"):
        tt = t2 if lg == "all" else t2[t2.league == lg]
        r = ml.band_report(tt, at="open", bands=((0.35, 0.65),), groups=("1x2", "ou25"))
        for _, x in r.iterrows():
            bets.append({"tag": t, "lg": lg, "group": x.group, "bets": x.bets, "hit": x.hit_rate, "mkt": x.exp_hit_market,
                         "roi": x.roi, "ci": x.roi_ci95, "clv": x.clv})
pd.set_option("display.width", 250)
R = pd.DataFrame(rows)
print(R.pivot_table(index=["lg", "per"], columns="tag", values=["1x2", "ou"]).round(4).to_string())
B = pd.DataFrame(bets)
print(B[B.group.isin(["all", "ou25", "1x2"])].sort_values(["lg", "group", "tag"]).to_string(index=False))
