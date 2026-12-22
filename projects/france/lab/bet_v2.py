"""v2(+GBM) 的下注模拟：检验期 2022-23 起；开盘（赛前 1–3 天）与收盘价。"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import sys
import numpy as np, pandas as pd
from ligue_poly.model.markets import score_matrix
from ligue_poly.research import model_lab as ml
pd.set_option("display.width", 250)
src = sys.argv[1] if len(sys.argv) > 1 else "v2_gbm"
start = int(sys.argv[2]) if len(sys.argv) > 2 else 2022
if src.endswith("_gbm"):
    g = pd.read_pickle(f"{DATA}/lab_{src[:-4]}_gbm{__import__('os').environ.get('GBM_TAG', '')}.pkl")
    rows = []
    for i, r in g.iterrows():
        P = score_matrix(r["lam_g"], r["mu_g"], r["rho"], 10)
        d = ml._probs(P, r)
        rows.append({"idx": i, **d})
    pr = pd.DataFrame(rows).set_index("idx")
    bt = g.drop(columns=[c for c in g.columns if c.startswith("p_")]).join(pr)
    bt["lam"], bt["mu"] = bt["lam_g"], bt["mu_g"]
else:
    bt = pd.concat([pd.read_pickle(f"{DATA}/lab_{src}_{lg}.pkl") for lg in ("F1", "F2")])
bt.to_pickle(f"{DATA}/lab_{src}_final.pkl")
for lg in ("F1", "F2"):
    b = bt[(bt.league == lg) & (bt.season >= start)]
    print(f"===== {lg} {src} seasons>={start}: {len(b)} matches", ml.accuracy(b))
    for at in ("open", "close"):
        r = ml.betting_report(b, at, thresholds=(0.0, 0.03, 0.05, 0.08))
        print(r[["at", "group", "min_edge", "bets", "hit_rate", "exp_hit_model", "exp_hit_market", "roi", "roi_ci95",
                 "clv", "clv_pos"]].to_string(index=False))
    print("divergence:", ml.divergence_quantiles(b))
