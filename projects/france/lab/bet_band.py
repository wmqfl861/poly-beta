"""只保留我方模型概率 35%–65% 的注：v3（当前正式配置）+ 修正层，检验期 2022-23 起。"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import numpy as np, pandas as pd
from ligue_poly.model.markets import score_matrix
from ligue_poly.research import model_lab as ml
pd.set_option("display.width", 250)
g = pd.read_pickle(f"{DATA}/lab_v3_gbm_noped.pkl")
rows = []
for i, r in g.iterrows():
    P = score_matrix(r["lam_g"], r["mu_g"], r["rho"], 10)
    rows.append({"idx": i, **ml._probs(P, r)})
pr = pd.DataFrame(rows).set_index("idx")
bt = g.drop(columns=[c for c in g.columns if c.startswith("p_")]).join(pr)
bt["lam"], bt["mu"] = bt["lam_g"], bt["mu_g"]
bt.to_pickle(f"{DATA}/lab_v3_final.pkl")
test = bt[bt.season >= 2022]
BANDS = ((0.0, 1.0), (0.35, 0.65), (0.30, 0.70), (0.40, 0.60))
cols = ["band", "group", "bets", "hit_rate", "exp_hit_model", "exp_hit_market", "avg_cost", "roi", "roi_ci95", "clv"]
for lg in ("F1", "F2", "both"):
    b = test if lg == "both" else test[test.league == lg]
    print(f"===== {lg}: {len(b)} matches, accuracy {ml.accuracy(b)}")
    for at in ("open", "close"):
        r = ml.band_report(b, at, bands=BANDS, min_edge=0.03, min_ev=0.05)
        print(f"--- at {at} (rule: edge >= 0.03 & EV >= 5%)")
        print(r[cols].to_string(index=False))
# 35–65% 区间内：按优势大小分档（开盘价）
t = ml.bet_table(test, "open")
t = t[(t.p >= 0.35) & (t.p <= 0.65)]
print("\n=== 35-65% 区间内按优势分档（开盘价，两个联赛合计）")
for lo, hi in ((0.0, 0.03), (0.03, 0.05), (0.05, 0.08), (0.08, 1.0)):
    s = ml.select_bets(t, min_edge=lo, min_ev=-1)
    s = s[s.edge < hi]
    print(f"edge {lo:.2f}-{hi:.2f}", ml.bet_stats(s))
