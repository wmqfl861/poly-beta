"""分联赛坐标搜索：开发期 2016-08 → 2022-07，每 14 天重拟合。
强弱子模型看胜平负 log loss；总进球子模型看大小 2.5 log loss。四条链（F1/F2 × 强弱/总进球）并行推进。
历史数据没有 xG，所以这里的权重 = 正式配置去掉 xg 后重新归一化的权重。"""
from _paths import DATA, ROOT  # noqa: F401  仓库内的相对路径（审计 WP-21）
import json, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from ligue_poly.research import model_lab as ml

DEV = ("2016-08-01", "2022-07-01")
H = V = None


def _init():
    global H, V
    H = pd.read_pickle(f"{DATA}/hist_all_fair.pkl")
    V = pd.read_pickle(f"{DATA}/squad_values_monthly.pkl")


def key(lg, sub, kw):
    return json.dumps([lg, sub, {k: (list(v) if isinstance(v, tuple) else v) for k, v in sorted(kw.items())}],
                      sort_keys=True)


def evaluate(task):
    lg, sub, kw = task
    spec = ml.DC2Spec(**{**kw, "values": V if kw.get("value_beta") else None})
    bt = ml.walk_forward(H, lg, DEV[0], DEV[1], spec.fit, refit_days=14)
    y = ml.outcome_index(bt)
    P = bt[["p_h", "p_d", "p_a"]].to_numpy(float)
    over = (bt.hg + bt.ag > 2.5).to_numpy()
    return {"league": lg, "sub": sub, "kw": kw, "n": len(bt),
            "ll1x2": float(ml._ll(P[np.arange(len(bt)), y]).mean()),
            "ll_ou": float(ml._ll(np.where(over, bt.p_o25, 1 - bt.p_o25)).mean()),
            "goals_bias": float((bt.lam + bt.mu).mean() - (bt.hg + bt.ag).mean())}


BASE = {
    ("F1", "sup"): dict(weights={"goals": 0.77, "sot": 0.23}, xi=0.004, ridge=10.0, value_beta=(0.3, 0.18),
                        window_days=1100, conv_half_life=365.0),
    ("F1", "tot"): dict(weights={"goals": 0.167, "sot": 0.333, "shots": 0.25, "corners": 0.25}, xi=0.004, ridge=10.0,
                        level_half_life=180, value_beta=(0.45, 0.27), window_days=1100, conv_half_life=365.0),
    ("F2", "sup"): dict(weights={"goals": 0.615, "sot": 0.385}, xi=0.003, ridge=2.5, window_days=1100,
                        conv_half_life=365.0),
    ("F2", "tot"): dict(weights={"goals": 0.083, "sot": 0.333, "shots": 0.333, "corners": 0.25}, xi=0.002, ridge=3.0,
                        level_half_life=180, window_days=1100, conv_half_life=365.0),
}
W_TOT = [{"goals": 0.25, "sot": 0.35, "shots": 0.2, "corners": 0.2}, {"goals": 0.15, "sot": 0.45, "shots": 0.4},
         {"goals": 0.1, "sot": 0.3, "shots": 0.3, "corners": 0.3}, {"goals": 0.1, "sot": 0.55, "shots": 0.2, "corners": 0.15}]


def steps(lg, sub):
    if sub == "sup":
        g = [0.55, 0.65, 0.77, 0.85, 1.0] if lg == "F1" else [0.45, 0.55, 0.615, 0.7, 0.8]
        out = [("xi", [{"xi": x} for x in (0.002, 0.003, 0.004, 0.005, 0.006)]),
               ("ridge", [{"ridge": r} for r in ((5.0, 7.0, 10.0, 14.0, 20.0) if lg == "F1" else (1.5, 2.5, 3.5, 5.0, 7.0))]),
               ("goals_share", [{"weights": {"goals": x, "sot": round(1 - x, 3)} if x < 1 else {"goals": 1.0}} for x in g]),
               ("window", [{"window_days": w} for w in (730, 1100, 1460)]),
               ("conv", [{"conv_half_life": c} for c in (180.0, 365.0, 730.0)])]
        if lg == "F1":
            out.append(("value", [{"value_beta": b} for b in ((0.2, 0.12), (0.3, 0.18), (0.4, 0.24), (0.3, 0.3))]))
        return out
    out = [("xi", [{"xi": x} for x in (0.002, 0.003, 0.004, 0.006, 0.008)]),
           ("ridge", [{"ridge": r} for r in ((5.0, 10.0, 15.0, 20.0) if lg == "F1" else (1.5, 3.0, 5.0, 8.0))]),
           ("level", [{"level_half_life": l} for l in (None, 90, 180, 365)]),
           ("weights", [{"weights": BASE[(lg, "tot")]["weights"]}] + [{"weights": w} for w in W_TOT]),
           ("conv", [{"conv_half_life": c} for c in (180.0, 365.0, 730.0)]),
           ("window", [{"window_days": w} for w in (730, 1100, 1460)])]
    if lg == "F1":
        out.append(("value", [{"value_beta": b} for b in ((0.3, 0.18), (0.45, 0.27), (0.6, 0.36))]))
    return out


if __name__ == "__main__":
    chains = {k: {"best": dict(v), "score": None, "steps": steps(*k), "i": 0} for k, v in BASE.items()}
    cache, log = {}, []
    t0 = time.time()
    with Pool(2, initializer=_init) as pool:
        while any(c["i"] < len(c["steps"]) for c in chains.values()):
            tasks, owners = [], []
            for k, c in chains.items():
                if c["i"] >= len(c["steps"]):
                    continue
                name, cands = c["steps"][c["i"]]
                for mod in cands:
                    kw = {**c["best"], **mod}
                    kk = key(*k, kw)
                    if kk not in cache and kk not in [key(*t[:2], t[2]) for t in tasks]:
                        tasks.append((k[0], k[1], kw))
                    owners.append((k, name, kw, kk))
            for r in pool.map(evaluate, tasks, chunksize=1):
                cache[key(r["league"], r["sub"], r["kw"])] = r
            for k, c in chains.items():
                if c["i"] >= len(c["steps"]):
                    continue
                name = c["steps"][c["i"]][0]
                metric = "ll1x2" if k[1] == "sup" else "ll_ou"
                cand = [(cache[kk][metric], kw) for kk2, (kown, nm, kw, kk) in enumerate(owners) if kown == k and nm == name]
                best_score, best_kw = min(cand, key=lambda x: x[0])
                base_score = cache[key(*k, c["best"])][metric] if key(*k, c["best"]) in cache else None
                log.append({"league": k[0], "sub": k[1], "step": name, "base": base_score, "best": best_score,
                            "choice": json.dumps({kk: (list(v) if isinstance(v, tuple) else v) for kk, v in best_kw.items()
                                                  if kk in ("xi", "ridge", "weights", "window_days", "conv_half_life",
                                                            "level_half_life", "value_beta")}),
                            "all": [round(s, 5) for s, _ in cand]})
                # 只有比当前好 0.0003 以上才换（小于噪声的差别不改）
                if base_score is None or best_score < base_score - 0.0003:
                    c["best"] = best_kw
                c["i"] += 1
            print(f"[{time.time() - t0:.0f}s] evaluated {len(cache)}", flush=True)
            pd.DataFrame(log).to_csv(f"{DATA}/tune_log.csv", index=False)
    out = {f"{k[0]}_{k[1]}": {kk: (list(v) if isinstance(v, tuple) else v) for kk, v in c["best"].items()}
           for k, c in chains.items()}
    json.dump(out, open(f"{DATA}/tune_best.json", "w"), indent=1)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(log).drop(columns=["choice"]).to_string(index=False))
    print(json.dumps(out, indent=1))
