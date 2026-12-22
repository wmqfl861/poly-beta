"""分联赛调参（坐标下降）：只用 2023-08 至 2025-07 的比赛评估（滚动前推 + 每周校准 β/k/θ 之后），
目标 = 胜平负 + 大小 2.5 + 双方进球 的对数损失之和，按联赛分别选。2025-08 之后的比赛留作检验，调参时不看。

同一次运行里两个联赛试同一个候选值、各自读自己的分数（两个联赛的超参数几乎互不影响），
所以每个候选值只要跑一次。"""
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from calcio_edge.backtest import calibrate as cal  # noqa: E402
from calcio_edge.backtest.real import FitParams, walk_forward_predict  # noqa: E402
from calcio_edge.data.history import add_market_implied, add_proxy_xg, load_history  # noqa: E402

OUT = ROOT / "reports/league_tuning/cache"
OUT.mkdir(parents=True, exist_ok=True)
A, B = "serie_a", "serie_b"
LGS = (A, B)
GRID = {
    "mkt": [0.0, 0.5, 0.7, 0.8, 0.9, 1.0],
    "half_life": [30, 45, 60, 90, 120, 180, 240],
    "xg": [0.0, 0.3, 0.5, 0.7, 0.9],
    "prior": [0.3, 0.6, 1.2, 2.4],
    "level": [("target", None), ("goals", 30), ("goals", 45), ("goals", 90), ("goals", 180), ("target", 45)],
}
DEFAULT = {"mkt": 0.8, "half_life": 60, "xg": 0.7, "prior": 1.2, "level": ("goals", 45)}
_DF = None


def data():
    global _DF
    if _DF is None:
        df = load_history(str(ROOT / "data/raw"))
        df, _ = add_proxy_xg(df)
        _DF = add_market_implied(df, str(ROOT / "data/cache/market_implied.csv"))
    return _DF


def fitparams(p: dict) -> FitParams:
    """p = {参数: {联赛: 值}} → FitParams（字典形式）。"""
    return FitParams(
        half_life_days={lg: float(p["half_life"][lg]) for lg in LGS},
        xg_weight={lg: float(p["xg"][lg]) for lg in LGS},
        prior_sd={lg: float(p["prior"][lg]) for lg in LGS},
        level_half_life_days={lg: (None if p["level"][lg][1] is None else float(p["level"][lg][1])) for lg in LGS},
        mkt_weight={lg: float(p["mkt"][lg]) for lg in LGS},
        level_from_goals={lg: p["level"][lg][0] == "goals" for lg in LGS},
    )


def calibrated_losses(pred: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """每场用它那一周可用的 (β, k, θ) 重算概率，返回逐场的三项对数损失。"""
    p = pred.dropna(subset=["t_bar"]).copy()
    p["week_start"] = p["date"].dt.to_period("W-SUN").dt.start_time.dt.normalize()
    p = p.merge(table[["league", "week_start", "beta", "k", "theta"]], on=["league", "week_start"], how="left")
    p[["beta", "k", "theta"]] = p[["beta", "k", "theta"]].fillna({"beta": 0.0, "k": 1.0, "theta": 0.0})
    lam, mu = cal.stretch_arr(p["lam"].to_numpy(), p["mu"].to_numpy(), p["beta"].to_numpy())
    lam, mu = cal.shrink_arr(lam, mu, p["t_bar"].to_numpy(), p["k"].to_numpy())
    ph, pdw, pa, po, pb = cal.fast_probs(lam, mu, p["rho"].to_numpy(), p["theta"].to_numpy())
    hg, ag = p["hg"].to_numpy(), p["ag"].to_numpy()
    y = np.select([hg > ag, hg == ag], [0, 1], 2)
    P3 = np.stack([ph, pdw, pa], 1)
    p["l1"] = -np.log(np.clip(P3[np.arange(len(y)), y], 1e-12, None))
    p["lo"] = -np.where(hg + ag > 2.5, np.log(po), np.log(1 - po))
    p["lb"] = -np.where((hg > 0) & (ag > 0), np.log(pb), np.log(1 - pb))
    p["obj"] = p["l1"] + p["lo"] + p["lb"]
    return p[["date", "league", "home", "away", "l1", "lo", "lb", "obj"]]


def run(p: dict, start="2022-08-01", end="2025-08-01", ev=("2023-08-01", "2025-08-01")) -> pd.DataFrame:
    pred = walk_forward_predict(data(), start, end, 7, fitparams(p))
    table = cal.wf_calibration(pred)
    L = calibrated_losses(pred, table)
    return L[(L["date"] >= ev[0]) & (L["date"] < ev[1])]


def key(p):
    return json.dumps({k: {lg: v[lg] for lg in LGS} for k, v in sorted(p.items())}, sort_keys=True)


_CACHE = {}


def evaluate(p):
    k = key(p)
    h = hashlib.md5(k.encode()).hexdigest()[:16]
    f = OUT / f"{h}.pkl"
    if f.exists():
        return pd.read_pickle(f)
    L = run(p)
    L.to_pickle(f)
    (OUT / f"{h}.json").write_text(k)
    return L


def _job(p):
    t0 = time.time()
    L = evaluate(p)
    return key(p), L, time.time() - t0


def label(v):
    return f"{v[0]}:{v[1]}" if isinstance(v, (tuple, list)) else v


if __name__ == "__main__":
    cur = {k: {lg: v for lg in LGS} for k, v in DEFAULT.items()}
    log = []
    base = evaluate(cur)
    base_obj = base.groupby("league")["obj"].mean()
    print("当前默认参数（调参窗口 2023-08 至 2025-07，校准后）：", base_obj.round(4).to_dict(), flush=True)
    with Pool(2) as pool:
        for sweep in (1, 2):
            for param in ("mkt", "half_life", "xg", "prior", "level"):
                for lg in LGS:  # 每次只动一个联赛，另一个联赛保持当前值（两个联赛一起拟合，会互相影响）
                    trials = []
                    for v in GRID[param]:
                        q = {k: dict(vv) for k, vv in cur.items()}
                        q[param][lg] = v
                        trials.append((v, q))
                    res = pool.map(_job, [q for _, q in trials])
                    sc = {label(v): float(L[L.league == lg]["obj"].mean()) for (v, _), (_, L, _) in zip(trials, res)}
                    other = {label(v): float(L[L.league != lg]["obj"].mean()) for (v, _), (_, L, _) in zip(trials, res)}
                    for v, _ in trials:
                        log.append({"sweep": sweep, "param": param, "league": lg, "value": str(label(v)),
                                    "obj": sc[label(v)], "other_league_obj": other[label(v)]})
                    best = min(sc, key=sc.get)
                    if sc[best] < sc[label(cur[param][lg])] - 0.001:  # 好 0.001 以上才换，避免追噪声
                        cur[param][lg] = next(v for v, _ in trials if label(v) == best)
                    print(f"[第{sweep}轮] {param} {lg} → {cur[param][lg]}  " +
                          "  ".join(f"{k}:{v:.4f}" for k, v in sc.items()), flush=True)
                    pd.DataFrame(log).to_csv(OUT / "log2.csv", index=False)
                    (OUT / "best2.json").write_text(json.dumps(cur, ensure_ascii=False, default=list), "utf-8")
    best = evaluate(cur)
    m = best.merge(base, on=["date", "league", "home", "away"], suffixes=("", "_base"))
    for lg in LGS:
        g = m[m.league == lg]
        for c in ("obj", "l1", "lo", "lb"):
            d = g[c] - g[c + "_base"]
            print(f"{lg} {c}: 调参后 {g[c].mean():.4f} vs 默认 {g[c + '_base'].mean():.4f}，差 {d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)):.4f}（{len(d)} 场）")
    print("最终：", json.dumps(cur, ensure_ascii=False, default=list))
