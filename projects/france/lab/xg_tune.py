"""历史 xG 进有效进球：开发期 2016-08 → 2022-07 选权重，检验期 2022-08 → 2025-06 验证（法乙 xG 到 2024-06）。
每个任务 = （联赛、子模型、参数），逐周前推（refit_days 天重拟合），结果逐行追加到 JSONL（可续跑）。"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import json, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from ligue_poly.research import model_lab as ml

HIST = f"{DATA}/hist_all_fair_xg.pkl"
OUT = sys.argv[1] if len(sys.argv) > 1 else f"{DATA}/xg_tune.jsonl"
REFIT = int(sys.argv[2]) if len(sys.argv) > 2 else 14
H = V = None
BASE = {
    ("F1", "sup"): dict(weights={"goals": 0.77, "sot": 0.23}, xi=0.006, ridge=10.0, value_beta=(0.3, 0.18)),
    ("F1", "tot"): dict(weights={"goals": 0.25, "sot": 0.35, "shots": 0.2, "corners": 0.2}, xi=0.004, ridge=10.0,
                        level_half_life=180, value_beta=(0.6, 0.36)),
    ("F2", "sup"): dict(weights={"goals": 0.615, "sot": 0.385}, xi=0.003, ridge=2.5),
    ("F2", "tot"): dict(weights={"goals": 0.083, "sot": 0.333, "shots": 0.333, "corners": 0.25}, xi=0.002, ridge=8.0,
                        level_half_life=180),
}


def _init():
    global H, V
    H = pd.read_pickle(HIST)
    V = pd.read_pickle(f"{DATA}/squad_values_monthly.pkl")


def with_xg(w: dict, x: float) -> dict:
    """在现有权重上加入 xG 占比 x，其余项按原比例缩小。"""
    if x <= 0:
        return dict(w)
    out = {k: round(v * (1 - x), 4) for k, v in w.items()}
    out["xg"] = x
    return out


def run(task):
    lg, sub, name, kw = task
    t0 = time.time()
    spec = ml.DC2Spec(**{**kw, "values": V if kw.get("value_beta") else None})
    bt = ml.walk_forward(H, lg, "2016-08-01", "2025-06-30", spec.fit, refit_days=REFIT)
    y = ml.outcome_index(bt)
    P = bt[["p_h", "p_d", "p_a"]].to_numpy(float)
    over = (bt.hg + bt.ag > 2.5).to_numpy()
    l1 = ml._ll(P[np.arange(len(bt)), y])
    lo = ml._ll(np.where(over, bt.p_o25, 1 - bt.p_o25))
    d = pd.to_datetime(bt["date"])
    res = {"league": lg, "sub": sub, "name": name, "kw": {k: (list(v) if isinstance(v, tuple) else v) for k, v in kw.items()},
           "secs": round(time.time() - t0)}
    for per, m in (("dev", d < "2022-07-01"), ("test", d >= "2022-08-01"),
                   ("test_xg", (d >= "2022-08-01") & (d < ("2025-07-01" if lg == "F1" else "2024-07-01")))):
        res[per] = {"n": int(m.sum()), "ll1x2": float(l1[m].mean()), "ll_ou": float(lo[m].mean())}
    res["per_match"] = {"date": d.dt.strftime("%Y-%m-%d").tolist(), "l1": np.round(l1, 5).tolist(), "lo": np.round(lo, 5).tolist()}
    return res


def tasks():
    out = []
    for (lg, sub), b in BASE.items():
        shares = (0.0, 0.2, 0.35, 0.5, 0.65) if sub == "sup" else (0.0, 0.2, 0.35, 0.5)
        for x in shares:
            out.append((lg, sub, f"xg{x}", {**b, "weights": with_xg(b["weights"], x)}))
    return out


def tasks2():
    B = BASE
    v = []
    for w in ({"goals": 0.65, "xg": 0.35}, {"goals": 0.55, "xg": 0.45}, {"goals": 0.45, "xg": 0.55}):
        v.append(("F1", "sup", "nosot_" + str(w["xg"]), {**B[("F1", "sup")], "weights": w}))
    for xi in (0.004, 0.008, 0.010):
        v.append(("F1", "sup", f"xg0.35_xi{xi}", {**B[("F1", "sup")], "weights": with_xg(B[("F1", "sup")]["weights"], 0.35), "xi": xi}))
    for name, w in (("xg_for_sot", {"goals": 0.25, "xg": 0.35, "shots": 0.2, "corners": 0.2}),
                    ("xg_for_sotshots", {"goals": 0.25, "xg": 0.55, "corners": 0.2}),
                    ("xg_mix", {"goals": 0.2, "xg": 0.3, "sot": 0.2, "shots": 0.1, "corners": 0.2})):
        v.append(("F1", "tot", name, {**B[("F1", "tot")], "weights": w}))
    for xi in (0.003, 0.006):
        v.append(("F1", "tot", f"xg0.2_xi{xi}", {**B[("F1", "tot")], "weights": with_xg(B[("F1", "tot")]["weights"], 0.2), "xi": xi}))
    v.append(("F2", "sup", "xg0.8", {**B[("F2", "sup")], "weights": with_xg(B[("F2", "sup")]["weights"], 0.8)}))
    v.append(("F2", "sup", "nosot_0.5", {**B[("F2", "sup")], "weights": {"goals": 0.5, "xg": 0.5}}))
    for xi in (0.002, 0.004, 0.005):
        v.append(("F2", "sup", f"xg0.5_xi{xi}", {**B[("F2", "sup")], "weights": with_xg(B[("F2", "sup")]["weights"], 0.5), "xi": xi}))
    for r in (1.5, 4.0):
        v.append(("F2", "sup", f"xg0.5_ridge{r}", {**B[("F2", "sup")], "weights": with_xg(B[("F2", "sup")]["weights"], 0.5), "ridge": r}))
    v.append(("F1", "tot", "prod", {**B[("F1", "tot")], "weights": {"goals": 0.15, "xg": 0.4, "sot": 0.21, "shots": 0.12, "corners": 0.12}}))
    v.append(("F2", "tot", "prod", {**B[("F2", "tot")], "weights": {"goals": 0.05, "xg": 0.4, "sot": 0.2, "shots": 0.2, "corners": 0.15}}))
    v.append(("F2", "tot", "xg_for_sot", {**B[("F2", "tot")], "weights": {"goals": 0.083, "xg": 0.333, "shots": 0.333, "corners": 0.25}}))
    return v


if __name__ == "__main__":
    done = set()
    try:
        for line in open(OUT):
            r = json.loads(line); done.add((r["league"], r["sub"], r["name"]))
    except FileNotFoundError:
        pass
    todo = [t for t in tasks() + tasks2() if (t[0], t[1], t[2]) not in done]
    if len(sys.argv) > 3:
        todo = todo[: int(sys.argv[3])]
    print("tasks:", len(todo), flush=True)
    with Pool(2, initializer=_init) as p, open(OUT, "a") as f:
        for r in p.imap_unordered(run, todo):
            f.write(json.dumps(r) + "\n"); f.flush()
            print(r["league"], r["sub"], r["name"], r["secs"], "s", {k: (round(r[k]["ll1x2"], 4), round(r[k]["ll_ou"], 4)) for k in ("dev", "test")}, flush=True)
