"""诊断：模型输在哪里（赛季阶段、升班马、热门/冷门、过度自信）。"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import sys
import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from ligue_poly.research import model_lab as ml

pre = sys.argv[1] if len(sys.argv) > 1 else "baseline"
h = pd.read_pickle(f"{DATA}/hist_all_fair.pkl")
for lg in ("F1", "F2"):
    bt = pd.read_pickle(f"{DATA}/lab_{pre}_{lg}.pkl")
    bt = bt[bt["close_ph"].notna()].copy()
    y = ml.outcome_index(bt)
    r = np.arange(len(bt))
    Pm = bt[["p_h", "p_d", "p_a"]].to_numpy(float)
    Pc = bt[["close_ph", "close_pd", "close_pa"]].to_numpy(float)
    bt["ll_m"] = ml._ll(Pm[r, y]); bt["ll_c"] = ml._ll(Pc[r, y]); bt["gap"] = bt["ll_m"] - bt["ll_c"]
    # 赛季内第几轮（按每队已赛场次近似）
    bt["month"] = bt["date"].dt.month
    phase = pd.cut(bt["month"].map(lambda m: (m - 8) % 12), [-1, 1, 3, 6, 11], labels=["8-9月", "10-11月", "12-2月", "3-5月"])
    print(f"===== {lg} =====  overall gap {bt['gap'].mean():.4f}")
    print(bt.groupby(phase, observed=True)["gap"].agg(["mean", "count"]).round(4).T.to_string())
    # 新面孔（本季新进入该联赛）
    new = set()
    for ss in bt["season"].unique():
        cur = h[(h.league == lg) & (h.season == ss)]; prev = h[(h.league == lg) & (h.season == ss - 1)]
        for t in (set(cur.home) | set(cur.away)) - (set(prev.home) | set(prev.away)):
            new.add((ss, t))
    bt["newcomer"] = [((s, a) in new) or ((s, b) in new) for s, a, b in zip(bt.season, bt.home, bt.away)]
    print(bt.groupby(["newcomer", phase], observed=True)["gap"].agg(["mean", "count"]).round(4).T.to_string())
    # 温度：p ∝ p^T
    def ll_T(T, P):
        Q = P ** T; Q /= Q.sum(1, keepdims=True); return ml._ll(Q[r, y]).mean()
    Tm = minimize_scalar(lambda T: ll_T(T, Pm), bounds=(0.3, 3), method="bounded").x
    Tc = minimize_scalar(lambda T: ll_T(T, Pc), bounds=(0.3, 3), method="bounded").x
    print(f"best temperature: model T={Tm:.3f} (LL {ll_T(Tm, Pm):.4f} vs {ll_T(1, Pm):.4f}); close T={Tc:.3f}")
    # 热门程度：模型 vs 市场 谁更极端
    fav_m = Pm.max(1); fav_c = Pc.max(1)
    print("mean favourite prob: model", fav_m.mean().round(4), "close", fav_c.mean().round(4),
          "| draw: model", Pm[:, 1].mean().round(4), "close", Pc[:, 1].mean().round(4), "actual", (y == 1).mean().round(4))
    # 主场优势：主胜概率均值
    print("home win: model", Pm[:, 0].mean().round(4), "close", Pc[:, 0].mean().round(4), "actual", (y == 0).mean().round(4))
    # 期望总进球 vs 市场
    if "close_po25" in bt:
        ok = bt["close_po25"].notna()
        print("over2.5: model", bt.loc[ok, "p_o25"].mean().round(4), "close", bt.loc[ok, "close_po25"].mean().round(4),
              "actual", ((bt.hg + bt.ag)[ok] > 2.5).mean().round(4))
