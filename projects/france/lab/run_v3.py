"""v3 = 当前正式配置（config.yaml 的 model.split，含 xG 权重）的统计核心，逐周前推 2013-08 → 今天。
可选 --no-odds：先删掉历史数据里全部博彩赔率列，用来证明模型计算不使用赔率。"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import sys, time
from multiprocessing import Pool
import pandas as pd
from ligue_poly.config import load_config
from ligue_poly.research import model_lab as ml

NO_ODDS = "--no-odds" in sys.argv
PRE = [a for a in sys.argv[1:] if not a.startswith("--")][0] if len(sys.argv) > 1 else "v3"
START = "2024-08-01" if NO_ODDS else "2013-08-01"
END = "2025-07-01" if NO_ODDS else "2026-12-08"
ODDS_COLS = ("open_", "close_", "ah_line")


def specs():
    cfg = load_config(f"{ROOT}/config.yaml")
    V = pd.read_pickle(f"{DATA}/squad_values_monthly.pkl")
    out = {}
    for lg, sc in cfg["model"]["split"].items():
        def mk(d):
            kw = {k: v for k, v in d.items() if k in ml.DC2Spec.__dataclass_fields__}
            if "value_beta" in kw:
                kw["value_beta"] = tuple(kw["value_beta"])
            return ml.DC2Spec(**kw, values=V)
        out[lg] = ml.SplitSpec(sup=mk(sc["sup"]), tot=mk(sc["tot"]))
    return out


def run(lg):
    h = pd.read_pickle(f"{DATA}/hist_all_fair.pkl")
    if NO_ODDS:
        h = h[[c for c in h.columns if not c.startswith(ODDS_COLS)]]
    t = time.time()
    bt = ml.walk_forward(h, lg, START, END, specs()[lg].fit)
    bt.to_pickle(f"{DATA}/lab_{PRE}_{lg}.pkl")
    return lg, len(bt), round(time.time() - t), [c for c in h.columns if c.startswith(ODDS_COLS)][:3]


if __name__ == "__main__":
    with Pool(2) as p:
        print(p.map(run, ["F1", "F2"]))
