"""最终版（v5 统计核心 + 合训修正层 + 联赛风格校准）在 35%–65% 规则下的下注回测，检验期 2022-23 起。"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import numpy as np, pandas as pd
from ligue_poly.model.core import apply_style
from ligue_poly.model.markets import score_matrix
from ligue_poly.research import model_lab as ml
pd.set_option("display.width", 250)
STYLE = {"F1": {"home_shift": 0.033}, "F2": {"home_shift": 0.034, "goal_bias": 0.031}}
g = pd.read_pickle(f"{DATA}/lab_v5_gbm_noped.pkl")
rows = []
for i, r in g.iterrows():
    lam, mu = apply_style(r["lam_g"], r["mu_g"], STYLE[r["league"]])
    rows.append({"idx": i, **ml._probs(score_matrix(lam, mu, r["rho"], 10), r), "lam_f": lam, "mu_f": mu})
pr = pd.DataFrame(rows).set_index("idx")
bt = g.drop(columns=[c for c in g.columns if c.startswith("p_")]).join(pr)
bt["lam"], bt["mu"] = bt["lam_f"], bt["mu_f"]
bt.to_pickle(f"{DATA}/lab_v5_final.pkl")
test = bt[bt.season >= 2022]
cols = ["band", "group", "bets", "hit_rate", "exp_hit_model", "exp_hit_market", "roi", "roi_ci95", "clv"]
for lg in ("F1", "F2", "both"):
    b = test if lg == "both" else test[test.league == lg]
    print(f"===== {lg}: {len(b)} matches", ml.accuracy(b))
    for at in ("open", "close"):
        r = ml.band_report(b, at, bands=((0.0, 1.0), (0.35, 0.65)), min_edge=0.03, min_ev=0.05)
        print(f"--- {at}")
        print(r[cols].to_string(index=False))
