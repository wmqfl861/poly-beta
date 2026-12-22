"""WP-22：修正层（梯度提升树）训练的确定性与方差。

背景（第 2 批 WP-12）：HistGradientBoostingRegressor 在训练行 > 10,000 时自动早停，验证集是按行位置随机抽的 10%，
只改训练行的顺序就会让检验期 log loss 变 0.0016、单场概率平均变 0.8pp。

本脚本（只读数据，不改模型文件；结果写 /tmp/wp22/）：
  A. 选迭代数（只在开发期 2016-17 ~ 2021-22 上选，E0 规程）：关掉早停，每个开发赛季用之前的赛季训练 max_iter=300，
     staged_predict 给出每个迭代数下该赛季的 Poisson 偏差（进球 ~ 核心 λ × 乘数，乘数按 0.75–1.33 截断）；
     验证期 2022-24 与近期 2025- 的曲线只报告、不参与选择。另记下现行早停在每季停在第几轮。
  B. 确定性：2025-26、2026-27 两季（各用之前的赛季训练），现行方法（早停）与候选方法各训练两次
     （原行序 vs 打乱行序；现行方法另加 random_state=1），比较逐场乘数与概率（主胜、大 2.5）的差。

用法（仓库根目录）：PYTHONPATH=. python lab/wp22_residual_determinism.py [--iters 60] [--part A|B|AB]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ligue_poly.config import load_config
from ligue_poly.model import residual as R
from ligue_poly.model.features import all_features
from ligue_poly.pipeline import Engine
from ligue_poly.research import harness

OUT = Path("/tmp/wp22")


def load_rows(cfg):
    hist = Engine(cfg).load_history(download=False)
    values = R.monthly_values(cfg, hist["date"].min())
    years = range(int(hist["date"].min().year), int(hist["date"].max().year) + 2)
    other = R.other_events(cfg, years, cache_only=True)
    start = pd.Timestamp((cfg["model"].get("residual") or {}).get("train_start", "2013-08-01"))
    core, info = harness.core_walk_forward(cfg, hist, values, start, jobs=1, use_cache=True)
    print("核心前推缓存：", info, flush=True)
    feats = all_features(hist, other, values)
    rows = hist.loc[core.index].join(core).join(feats, rsuffix="_f")
    return hist, rows


def xy(rows: pd.DataFrame, cols=None):
    st = R.stack(rows.dropna(subset=["hg", "ag", "lam", "mu"]))
    if cols is None:
        cols = [c for c in R.feature_columns(st) if st[c].nunique(dropna=True) > 1]
    return st, cols


def poisson_dev(y, mean):
    y, mean = np.asarray(y, float), np.asarray(mean, float)
    t = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mean), 0.0)
    return float(2 * np.sum(t - (y - mean)))


def part_a(rows, max_iter=300):
    from sklearn.ensemble import HistGradientBoostingRegressor

    params = {k: v for k, v in R.GBM_PARAMS.items() if k != "max_iter"}
    played = rows.dropna(subset=["hg", "ag", "lam", "mu"])
    curves, es_iters = {}, {}
    for ss in sorted(int(s) for s in rows["season"].unique() if s >= 2016):
        tr = played[played["season"] < ss]
        te = played[played["season"] == ss]
        if len(tr) < 1000 or te.empty:
            continue
        st, cols = xy(tr)
        t0 = time.time()
        m = HistGradientBoostingRegressor(loss="poisson", random_state=0, early_stopping=False, max_iter=max_iter,
                                          **params)
        m.fit(st[cols], st["_y"] / st["_off"], sample_weight=st["_off"])
        fit_s = time.time() - t0
        ste, _ = xy(te, cols)
        X = ste.reindex(columns=cols)
        devs = [poisson_dev(ste["_y"], ste["_off"] * np.clip(p, *R.MULT_CLIP)) for p in m.staged_predict(X)]
        base = poisson_dev(ste["_y"], ste["_off"])
        curves[ss] = {"rows": int(len(ste)), "train_rows": int(len(st)), "base": base, "dev": devs, "fit_s": fit_s}
        es = HistGradientBoostingRegressor(loss="poisson", random_state=0, **R.GBM_PARAMS)
        es.fit(st[cols], st["_y"] / st["_off"], sample_weight=st["_off"])
        es_iters[ss] = int(es.n_iter_)
        print(f"  {ss}: 训练 {len(st)} 行，检验 {len(ste)} 行；无早停 {max_iter} 轮 {fit_s:.1f}s；"
              f"现行早停停在 {es.n_iter_} 轮；偏差最低在第 {int(np.argmin(devs)) + 1} 轮", flush=True)
    return curves, es_iters


def summarize_a(curves, es_iters):
    dev_seasons = [s for s in curves if 2016 <= s <= 2021]
    val_seasons = [s for s in curves if 2022 <= s <= 2024]
    rec_seasons = [s for s in curves if s >= 2025]
    n = len(next(iter(curves.values()))["dev"])

    def total(seasons):
        # 每行平均偏差相对"不修正"（乘数 = 1）的改进，按行数加权
        rows = sum(curves[s]["rows"] for s in seasons)
        return np.array([sum(curves[s]["base"] - curves[s]["dev"][k] for s in seasons) / rows for k in range(n)])

    out = {"es_iters": es_iters}
    for name, ss in (("dev", dev_seasons), ("val", val_seasons), ("recent", rec_seasons)):
        if not ss:
            continue
        g = total(ss)
        out[name] = {"seasons": ss, "best_iter": int(np.argmax(g)) + 1, "gain_at_best": float(g.max()),
                     "gain": {k: float(g[k - 1]) for k in (20, 30, 40, 50, 60, 70, 80, 100, 125, 150, 200, 250, 300)
                              if k <= n}}
    return out


def price_probs(te: pd.DataFrame, mult: pd.DataFrame, cfg) -> pd.DataFrame:
    tab = pd.DataFrame({"league": te["league"], "lam_core": te["lam"], "mu_core": te["mu"], "rho": te["rho"],
                        "mult_home": mult["mult_home"], "mult_away": mult["mult_away"],
                        "p_red_h": te.get("p_red_h"), "p_red_a": te.get("p_red_a"),
                        "red_league": te.get("red_league")}, index=te.index)
    for c in ("ah_line_open", "ah_line_close"):
        tab[c] = np.nan
    return harness.price_rows(tab, cfg)[["p_h", "p_o25"]]


def part_b(rows, cfg, iters: int, seasons=(2025, 2026)):
    from sklearn.ensemble import HistGradientBoostingRegressor

    played = rows.dropna(subset=["hg", "ag", "lam", "mu"])
    rng = np.random.default_rng(12345)
    res = {}

    old_params = dict(learning_rate=0.04, max_iter=250, max_leaf_nodes=8, min_samples_leaf=300,
                      l2_regularization=2.0)  # 第 2 批的正式参数（自动早停）

    def fit(tr, method, seed=0):
        t0 = time.time()
        if method == "new":  # 第 3 批的正式训练函数（规范排序、不早停、迭代数随行数）：种子不起作用
            m = R.train(tr)
            return m, time.time() - t0, int(m.meta["n_iter"])
        st, cols = xy(tr)
        params = dict(old_params)
        if method == "fixed":
            params.update(max_iter=iters, early_stopping=False)
        m = HistGradientBoostingRegressor(loss="poisson", random_state=seed, **params)
        m.fit(st[cols], st["_y"] / st["_off"], sample_weight=st["_off"])
        return R.ResidualModel(m, cols, "", "", len(st), ""), time.time() - t0, int(m.n_iter_)

    for ss in seasons:
        tr = played[played["season"] < ss]
        te = rows[rows["season"] == ss].dropna(subset=["lam", "mu"])
        if tr.empty or te.empty:
            continue
        shuffled = tr.iloc[rng.permutation(len(tr))]
        out = {}
        for method in ("es", "new"):
            runs = {"orig": fit(tr, method), "shuffled": fit(shuffled, method), "seed1": fit(tr, method, seed=1)}
            mults = {k: v[0].multipliers(te) for k, v in runs.items()}
            probs = {k: price_probs(te, mults[k], cfg) for k in mults}
            d = {}
            for k in ("shuffled", "seed1"):
                dm = np.abs(np.r_[mults[k]["mult_home"] - mults["orig"]["mult_home"],
                                  mults[k]["mult_away"] - mults["orig"]["mult_away"]])
                dp = {c: np.abs(probs[k][c] - probs["orig"][c]) for c in ("p_h", "p_o25")}
                d[k] = {"mult_mean_abs": float(dm.mean()), "mult_max_abs": float(dm.max()),
                        **{f"{c}_mean_abs_pp": float(100 * v.mean()) for c, v in dp.items()},
                        **{f"{c}_max_abs_pp": float(100 * v.max()) for c, v in dp.items()},
                        "n_iter": runs[k][2]}
            d["orig_n_iter"] = runs["orig"][2]
            d["fit_seconds"] = round(runs["orig"][1], 2)
            out[method] = d
            print(f"  {ss} {method}: {json.dumps(d, ensure_ascii=False)}", flush=True)
        res[ss] = {"test_matches": int(len(te)), **out}
    return res


def scaled_train(k_per_1k: float):
    """候选方法：关掉早停，迭代数 = k × 训练行数 / 1000（开发期选 k），训练行按（日期、联赛、主、客）规范排序。"""
    from sklearn.ensemble import HistGradientBoostingRegressor
    import sklearn

    def train(rows, params=None):
        rows = rows.sort_values(["date", "league", "home", "away"], kind="mergesort")
        st = R.stack(rows.dropna(subset=["hg", "ag", "lam", "mu"]))
        cols = [c for c in R.feature_columns(st) if st[c].nunique(dropna=True) > 1]
        p = dict(params or R.GBM_PARAMS)
        p.update(early_stopping=False, max_iter=int(min(max(round(k_per_1k * len(st) / 1000), 20), 250)))
        m = HistGradientBoostingRegressor(loss="poisson", random_state=0, **p)
        m.fit(st[cols], st["_y"] / st["_off"], sample_weight=st["_off"])
        return R.ResidualModel(m, cols, "", str(pd.Timestamp(rows["date"].max()).date()), int(len(st)),
                               sklearn.__version__, {"params": p})
    return train


class _Avg:
    """K 个模型的平均（预测的乘数取算术平均）。"""

    def __init__(self, models):
        self.models = models

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models], axis=0)


def seed_avg_train(k: int, seed0: int = 0):
    """候选方法：现行早停（随机 10% 验证集）用 K 个固定种子各训练一次取平均；训练行规范排序（同一数据 → 同一模型）。
    训练行 ≤ 10,000 时不早停（结果与种子无关），只训练一次。"""
    from sklearn.ensemble import HistGradientBoostingRegressor
    import sklearn

    def train(rows, params=None):
        rows = rows.sort_values(["date", "league", "home", "away"], kind="mergesort")
        st = R.stack(rows.dropna(subset=["hg", "ag", "lam", "mu"]))
        cols = [c for c in R.feature_columns(st) if st[c].nunique(dropna=True) > 1]
        seeds = range(seed0, seed0 + (k if len(st) > 10000 else 1))
        ms = []
        for s in seeds:
            m = HistGradientBoostingRegressor(loss="poisson", random_state=s, **(params or R.GBM_PARAMS))
            m.fit(st[cols], st["_y"] / st["_off"], sample_weight=st["_off"])
            ms.append(m)
        return R.ResidualModel(_Avg(ms), cols, "", str(pd.Timestamp(rows["date"].max()).date()), int(len(st)),
                               sklearn.__version__, {"n_iter": [int(m.n_iter_) for m in ms]})
    return train


def part_c(cfg, hist, k_per_1k: float, base_tag: str, trainer=None, name=None):
    """完整链路（核心缓存 + 特征 + 候选修正层 + 定价）与 base_tag 的配对比较（不写 data/eval）。"""
    values = R.monthly_values(cfg, hist["date"].min())
    years = range(int(hist["date"].min().year), int(hist["date"].max().year) + 2)
    other = R.other_events(cfg, years, cache_only=True)
    real = R.train
    R.train = trainer or scaled_train(k_per_1k)
    name = name or f"scaled_k{k_per_1k}"
    try:
        t0 = time.time()
        tab, meta = harness.full_table(cfg, hist, other, values, jobs=1, use_cache=True)
        secs = time.time() - t0
    finally:
        R.train = real
    cmp = harness.compare_tables(tab, harness.load_eval(cfg, base_tag)["table"], cfg)
    harness.print_compare(cmp, name, base_tag)
    pd.to_pickle({"table": tab, "meta": meta, "compare": cmp}, OUT / f"partC_{name}.pkl")
    return {"seconds": round(secs, 1), "residual_seconds": meta["stage_seconds"].get("residual"),
            "logloss": cmp["logloss"], "moved": cmp["moved"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=None, help="B 部分候选方法的固定迭代数（默认 = A 部分开发期的最优）")
    ap.add_argument("--part", default="AB")
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--k", type=float, default=3.0, help="C 部分：每 1000 行训练数据的迭代数（开发期选出）")
    ap.add_argument("--base", default="final", help="C 部分配对比较的基线 tag")
    ap.add_argument("--seeds", type=int, default=16, help="D 部分：种子平均的 K")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config("config.yaml")
    t0 = time.time()
    hist, rows = load_rows(cfg)
    print(f"数据：{len(rows)} 场（{time.time() - t0:.0f}s）", flush=True)
    summary = {}
    if "A" in a.part:
        curves, es_iters = part_a(rows, a.max_iter)
        summary["A"] = summarize_a(curves, es_iters)
        pd.to_pickle(curves, OUT / "curves.pkl")
        print(json.dumps(summary["A"], ensure_ascii=False, indent=1), flush=True)
    iters = a.iters or (summary.get("A", {}).get("dev", {}).get("best_iter"))
    if "B" in a.part and iters:
        summary["B"] = {"iters": iters, **part_b(rows, cfg, iters)}
    if "C" in a.part:
        summary["C"] = part_c(cfg, hist, a.k, a.base)
    if "D" in a.part:  # 种子平均（现行早停 × K 个种子）
        summary["D"] = part_c(cfg, hist, 0, a.base, trainer=seed_avg_train(a.seeds), name=f"seedavg{a.seeds}")
    name = "summary.json" if a.part == "AB" else f"summary_{a.part}.json"
    (OUT / name).write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    print(f"完成，用时 {time.time() - t0:.0f}s；结果 {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
