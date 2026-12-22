"""纯模型（生产版统计核心）逐周前推：2016-08 → 今天，法甲、法乙。"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import json, sys, time
import pandas as pd
from ligue_poly.research import model_lab as ml

h = pd.read_pickle(f"{DATA}/hist_all_fair.pkl")
PARAMS = {"F1": dict(xi=0.003, ridge=1.0, sot_weight=0.7), "F2": dict(xi=0.005, ridge=2.5, sot_weight=0.8)}
res = {}
for lg in ("F1", "F2"):
    t = time.time()
    bt = ml.walk_forward(h, lg, "2016-08-01", "2026-12-08", ml.DCSpec(**PARAMS[lg]).fit)
    bt.to_pickle(f"{DATA}/lab_baseline_{lg}.pkl")
    print(lg, len(bt), "matches", round(time.time() - t), "s", flush=True)
