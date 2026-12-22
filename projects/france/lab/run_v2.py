"""v2：分拆模型 + 法甲身价先验，逐周前推 2013-08 → 今天。"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import sys, time
from multiprocessing import Pool
import pandas as pd
from ligue_poly.research import model_lab as ml

PRE = sys.argv[1] if len(sys.argv) > 1 else "v2"


def specs():
    V = pd.read_pickle(f"{DATA}/squad_values_monthly.pkl")
    return {
        "F1": ml.SplitSpec(
            sup=ml.DC2Spec(weights={"goals": 0.7, "sot": 0.3}, xi=0.004, ridge=10.0, value_beta=(0.3, 0.18), values=V),
            tot=ml.DC2Spec(weights={"goals": 0.2, "sot": 0.4, "shots": 0.2, "corners": 0.2}, xi=0.004, ridge=10.0,
                           level_half_life=180, value_beta=(0.45, 0.27), values=V)),
        "F2": ml.SplitSpec(
            sup=ml.DC2Spec(weights={"goals": 0.6, "sot": 0.4}, xi=0.003, ridge=2.5),
            tot=ml.DC2Spec(weights={"goals": 0.1, "sot": 0.4, "shots": 0.3, "corners": 0.2}, xi=0.002, ridge=3.0,
                           level_half_life=180)),
    }


def run(lg):
    h = pd.read_pickle(f"{DATA}/hist_all_fair.pkl")
    t = time.time()
    bt = ml.walk_forward(h, lg, "2013-08-01", "2026-12-08", specs()[lg].fit)
    bt.to_pickle(f"{DATA}/lab_{PRE}_{lg}.pkl")
    return lg, len(bt), round(time.time() - t)


if __name__ == "__main__":
    with Pool(2) as p:
        print(p.map(run, ["F1", "F2"]))
