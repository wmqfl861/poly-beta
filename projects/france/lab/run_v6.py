"""v6 = 正式配置的统计核心 + 历史 xG（Opta / Understat）+ 新的 xG 权重，逐周前推 2013-08 → 今天。"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import sys, time, copy
from multiprocessing import Pool
import pandas as pd
from ligue_poly.config import load_config
from ligue_poly.research import model_lab as ml

PRE = sys.argv[1] if len(sys.argv) > 1 else "v6"
HIST = sys.argv[2] if len(sys.argv) > 2 else f"{DATA}/hist_all_fair_xg.pkl"
NEW = {"F1": {"tot": {"goals": 0.25, "xg": 0.35, "shots": 0.2, "corners": 0.2}},
       "F2": {"sup": {"goals": 0.3075, "sot": 0.1925, "xg": 0.5},
              "tot": {"goals": 0.083, "xg": 0.333, "shots": 0.333, "corners": 0.25}}}
USE_NEW = "--old-weights" not in sys.argv
if "--f2-sup-only" in sys.argv:  # v8：只改法乙强弱子模型（xG 0.5），其余同正式配置
    NEW = {"F2": {"sup": {"goals": 0.3075, "sot": 0.1925, "xg": 0.5}}}
LEAGUES = ["F2"] if "--f2-only" in sys.argv else ["F1", "F2"]
if "--f1-sup-noxg" in sys.argv:  # v7：法甲强弱子模型不用 xG（开发期调好的无 xG 权重）
    NEW["F1"]["sup"] = {"goals": 0.77, "sot": 0.23}


def specs():
    cfg = load_config(f"{ROOT}/config.yaml")
    V = pd.read_pickle(f"{DATA}/squad_values_monthly.pkl")
    out = {}
    for lg, sc in cfg["model"]["split"].items():
        sc = copy.deepcopy(sc)
        if USE_NEW:
            for sub, w in NEW.get(lg, {}).items():
                sc[sub]["weights"] = w

        def mk(d):
            kw = {k: v for k, v in d.items() if k in ml.DC2Spec.__dataclass_fields__}
            if "value_beta" in kw:
                kw["value_beta"] = tuple(kw["value_beta"])
            return ml.DC2Spec(**kw, values=V)
        out[lg] = ml.SplitSpec(sup=mk(sc["sup"]), tot=mk(sc["tot"]))
    return out


def run(lg):
    h = pd.read_pickle(HIST)
    t = time.time()
    sp = specs()[lg]
    bt = ml.walk_forward(h, lg, "2013-08-01", "2026-12-08", sp.fit)
    bt.to_pickle(f"{DATA}/lab_{PRE}_{lg}.pkl")
    return lg, len(bt), round(time.time() - t), sp.sup.weights, sp.tot.weights


if __name__ == "__main__":
    with Pool(2) as p:
        for r in p.map(run, LEAGUES):
            print(r, flush=True)
