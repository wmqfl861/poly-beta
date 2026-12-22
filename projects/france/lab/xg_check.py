"""本赛季（2026-27，football-data 首次提供 xG）里，有效进球加不加 xG 的逐周前推对比。"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
from multiprocessing import Pool
import numpy as np, pandas as pd
from ligue_poly.research import model_lab as ml

V = pd.read_pickle(f"{DATA}/squad_values_monthly.pkl")
BASE = {
    "F1": (dict(weights={"goals": 0.7, "sot": 0.3}, xi=0.004, ridge=10.0, value_beta=(0.3, 0.18), values=V),
           dict(weights={"goals": 0.2, "sot": 0.4, "shots": 0.2, "corners": 0.2}, xi=0.004, ridge=10.0,
                level_half_life=180, value_beta=(0.45, 0.27), values=V)),
    "F2": (dict(weights={"goals": 0.6, "sot": 0.4}, xi=0.003, ridge=2.5),
           dict(weights={"goals": 0.1, "sot": 0.4, "shots": 0.3, "corners": 0.2}, xi=0.002, ridge=3.0, level_half_life=180)),
}
XG = {"F1": ({"goals": 0.5, "xg": 0.35, "sot": 0.15}, {"goals": 0.1, "xg": 0.4, "sot": 0.2, "shots": 0.15, "corners": 0.15}),
      "F2": ({"goals": 0.4, "xg": 0.35, "sot": 0.25}, {"goals": 0.05, "xg": 0.4, "sot": 0.2, "shots": 0.2, "corners": 0.15})}


def run(task):
    lg, variant = task
    h = pd.read_pickle(f"{DATA}/hist_all_fair.pkl")
    s, t = dict(BASE[lg][0]), dict(BASE[lg][1])
    if variant == "xg":
        s["weights"], t["weights"] = XG[lg]
    spec = ml.SplitSpec(sup=ml.DC2Spec(**s), tot=ml.DC2Spec(**t))
    bt = ml.walk_forward(h, lg, "2026-09-01", "2026-12-08", spec.fit)
    y = ml.outcome_index(bt)
    P = bt[["p_h", "p_d", "p_a"]].to_numpy(float)
    over = (bt.hg + bt.ag > 2.5).to_numpy()
    ll = ml._ll(P[np.arange(len(bt)), y])
    llo = ml._ll(np.where(over, bt.p_o25, 1 - bt.p_o25))
    Pc = bt[["close_ph", "close_pd", "close_pa"]].to_numpy(float)
    return lg, variant, len(bt), ll, llo, ml._ll(Pc[np.arange(len(bt)), y]).mean()


if __name__ == "__main__":
    with Pool(2) as p:
        res = p.map(run, [(lg, v) for lg in ("F1", "F2") for v in ("base", "xg")])
    out = {}
    for lg, v, n, ll, llo, close in res:
        out[(lg, v)] = (ll, llo)
        print(lg, v, n, "1x2", round(ll.mean(), 4), "ou", round(llo.mean(), 4), "close1x2", round(close, 4))
    for lg in ("F1", "F2"):
        d1 = out[(lg, "xg")][0] - out[(lg, "base")][0]
        d2 = out[(lg, "xg")][1] - out[(lg, "base")][1]
        print(lg, "xg-base 1x2 %.4f ± %.4f | ou %.4f ± %.4f" % (d1.mean(), d1.std() / np.sqrt(len(d1)), d2.mean(), d2.std() / np.sqrt(len(d2))))
