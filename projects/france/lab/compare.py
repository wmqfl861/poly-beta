"""在同一批比赛上比较多个前推结果：开发期（≤2021-22）与检验期（≥2022-23）的 log loss。"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import sys
import numpy as np, pandas as pd
from ligue_poly.research import model_lab as ml

names = sys.argv[1:] or ["baseline", "split"]
for lg in ("F1", "F2"):
    bts = {n: pd.read_pickle(f"{DATA}/lab_{n}_{lg}.pkl") for n in names}
    idx = sorted(set.intersection(*[set(b.index) for b in bts.values()]))
    rows = []
    for per, cond in (("dev 2016-21", lambda s: (s >= 2016) & (s <= 2021)), ("test 2022-26", lambda s: s >= 2022)):
        for n, b in bts.items():
            b = b.loc[idx]
            b = b[cond(b["season"])]
            y = ml.outcome_index(b)
            P = b[["p_h", "p_d", "p_a"]].to_numpy(float)
            over = (b.hg + b.ag > 2.5).to_numpy()
            ok = b["close_po25"].notna().to_numpy()
            Pc = b[["close_ph", "close_pd", "close_pa"]].to_numpy(float)
            rows.append({"period": per, "model": n, "n": len(b),
                         "ll1x2": round(float(ml._ll(P[np.arange(len(b)), y]).mean()), 4),
                         "close1x2": round(float(ml._ll(Pc[np.arange(len(b)), y]).mean()), 4),
                         "ll_ou(all)": round(float(ml._ll(np.where(over, b.p_o25, 1 - b.p_o25)).mean()), 4),
                         "ll_ou(w/odds)": round(float(ml._ll(np.where(over[ok], b.p_o25[ok], 1 - b.p_o25[ok])).mean()), 4),
                         "close_ou": round(float(ml._ll(np.where(over[ok], b.close_po25[ok], 1 - b.close_po25[ok])).mean()), 4),
                         "pred_goals": round(float((b.lam + b.mu).mean()), 3), "act": round(float((b.hg + b.ag).mean()), 3)})
    print(f"===== {lg}"); print(pd.DataFrame(rows).to_string(index=False))
