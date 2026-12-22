"""并行筛选模型配置：逐周（默认每 14 天）前推，开发期 2016-08 → 2022-07，返回 log loss。"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import json, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from ligue_poly.research import model_lab as ml

H = None


def _init():
    global H
    H = pd.read_pickle(f"{DATA}/hist_all_fair.pkl")


def run(task):
    name, lg, kw, start, end, refit = task
    t = time.time()
    spec = ml.DC2Spec(**kw)
    bt = ml.walk_forward(H, lg, start, end, spec.fit, refit_days=refit)
    a = ml.accuracy(bt)
    y = ml.outcome_index(bt)
    P = bt[["p_h", "p_d", "p_a"]].to_numpy(float)
    ll_all = float(ml._ll(P[np.arange(len(bt)), y]).mean())
    over = (bt.hg + bt.ag > 2.5).to_numpy()
    ll_ou_all = float(ml._ll(np.where(over, bt.p_o25, 1 - bt.p_o25)).mean())
    return {"name": name, "league": lg, "n": len(bt), "ll1x2": round(ll_all, 5), "ll_ou": round(ll_ou_all, 5),
            "gap1x2_close": round(a["1x2"]["model"] - a["1x2"]["close"], 5),
            "gap_ou_close": round(a["ou25"]["model"] - a["ou25"]["close"], 5) if a["ou25"]["n"] else None,
            "pred_goals": round(float((bt.lam + bt.mu).mean()), 3), "act_goals": round(float((bt.hg + bt.ag).mean()), 3),
            "secs": round(time.time() - t, 1), "kw": json.dumps({k: v for k, v in kw.items() if k != "values"})}


def screen(configs, leagues=("F1", "F2"), start="2016-08-01", end="2022-07-01", refit=14, out=None):
    tasks = [(n, lg, kw, start, end, refit) for n, kw in configs for lg in leagues]
    with Pool(2, initializer=_init) as pool:
        rows = pool.map(run, tasks, chunksize=1)
    df = pd.DataFrame(rows)
    if out:
        df.to_csv(out, mode="a", header=not __import__("os").path.exists(out), index=False)
    return df
