"""本赛季回测盈利最大的参数：模型版本 × 开赛前时点 × 联赛 × 盘口类型 × 下注门槛 × 优势上限 × 模型胜率区间。
每个设定都在 2025/26 上再算一遍（样本外检查），并做“用 2025/26 选、在 2026/27 上看”的滚动检验。
仓位：四分之一 Kelly、单盘口上限（意甲 3%、意乙 1.5%）、本金 1000；只算决策前 3 小时内有真实成交、买得到的注。"""
import itertools
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from calcio_edge.backtest.pm_backtest import HALF_SPREAD, token_table  # noqa: E402
from calcio_edge.backtest.pm_history import fetch_trades  # noqa: E402
from calcio_edge.strategy.fees import all_in_cost  # noqa: E402

C = ROOT / "data/cache"
OUT = ROOT / "reports/param_search/work"
OUT.mkdir(parents=True, exist_ok=True)
SRCS = {"旧版本": str(ROOT / "reports/param_search/diag/old_{h}h.pkl"), "当前默认": str(ROOT / "reports/param_search/diag/default_{h}h.pkl"), "进球水平用混合目标": str(ROOT / "reports/param_search/diag/level_target_{h}h.pkl"),
        "球队半衰期120天": str(ROOT / "reports/param_search/diag/hl120_{h}h.pkl"), "当前默认+比分形状修正": str(ROOT / "reports/param_search/diag/default_tilt_{h}h.pkl")}
MKTS = {"全部": ("1x2", "total", "btts", "spread", "team_total"), "只做胜平负": ("1x2",), "胜平负+双方进球": ("1x2", "btts"),
        "不做大小球": ("1x2", "btts", "spread", "team_total"), "只做大小球": ("total",), "只做双方进球": ("btts",)}
LGS = {"意甲+意乙": ("serie_a", "serie_b"), "只做意甲": ("serie_a",), "只做意乙": ("serie_b",)}
EDGES = (0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08)
CAPS = (0.06, 0.08, 0.10, 0.12, 0.15, 1.0)
BANDS = ((0.08, 0.92), (0.20, 0.80), (0.30, 0.70), (0.35, 0.65))
CAP_MKT = {"serie_a": 0.03, "serie_b": 0.015}


def candidates():
    f = OUT / "cands.pkl"
    if f.exists():
        return pd.read_pickle(f)
    ev = {lg: json.loads((C / f"pm_closed_{lg}_2025-08-01_2026-12-08.json").read_text("utf-8")) for lg in ("serie_a", "serie_b")}
    toks = token_table(ev)
    no_of = {v["yes_token"]: t for t, v in toks.items() if v["is_no"]}
    rows = []
    for name, src in SRCS.items():
        for h in (2, 24):
            d = pd.read_pickle(src.format(h=h)).dropna(subset=["中间价", "公允价", "YES结果"])
            d = d[(d["中间价"] > 0.02) & (d["中间价"] < 0.98) & d["YES结果"].isin([0.0, 1.0])]
            d["hs"] = [HALF_SPREAD.get((lg, k)) for lg, k in zip(d["联赛"], d["类型"])]
            d = d[d["hs"].notna()]
            for side in ("YES", "NO"):
                q = d["中间价"].to_numpy() if side == "YES" else 1 - d["中间价"].to_numpy()
                fair = d["公允价"].to_numpy() if side == "YES" else 1 - d["公允价"].to_numpy()
                ask = q + d["hs"].to_numpy(float)
                cost = np.array([all_in_cost(x) for x in ask])
                y = d["YES结果"].to_numpy() if side == "YES" else 1 - d["YES结果"].to_numpy()
                t = pd.DataFrame({"模型": name, "h": h, "联赛": d["联赛"].to_numpy(), "类型": d["类型"].to_numpy(),
                                  "开球": pd.to_datetime(d["开球"]).to_numpy(), "yes_token": d["token"].astype(str).to_numpy(),
                                  "方向": side, "模型价": fair, "买价": ask, "成本": cost, "优势": fair - cost, "结果": y})
                rows.append(t[(t["优势"] >= 0.01) & (t["买价"] >= 0.05) & (t["买价"] <= 0.95)])
    c = pd.concat(rows, ignore_index=True)
    c["condition_id"] = c["yes_token"].map(lambda t: toks[t]["condition_id"])
    c["token"] = np.where(c["方向"] == "YES", c["yes_token"], c["yes_token"].map(no_of))
    c.to_pickle(f)
    return c


def mark(c):
    f = OUT / "cands_exec.pkl"
    if f.exists():
        return pd.read_pickle(f)
    t0 = time.time()
    trades = fetch_trades(sorted(set(c["condition_id"])), C / "pm_trades")
    print(f"成交记录 {len(trades)} 个盘口（{time.time() - t0:.0f}s）", flush=True)
    ok = []
    for r in c.itertuples():
        tr = trades.get(r.condition_id) or []
        ko = int(pd.Timestamp(r.开球).tz_localize("UTC").timestamp())
        dec = ko - int(r.h * 3600)
        ok.append(any((p if tok == r.token else 1 - p) <= r.成本 + 1e-9
                      for t, tok, p, sz in tr if dec - 3 * 3600 <= t <= min(dec, ko - 60)))
    c = c.assign(能买到=ok)
    c.to_pickle(f)
    return c


def evaluate(c):
    c = c[c["能买到"]].copy()
    c["赛季"] = np.where(c["开球"] >= np.datetime64("2026-07-01"), "2026/27", "2025/26")
    c["上限"] = c["联赛"].map(CAP_MKT)
    c["kelly"] = np.minimum(0.25 * c["优势"] / (1 - c["成本"]), c["上限"])
    c["金额"] = 1000 * c["kelly"]
    c["盈亏"] = c["金额"] * (c["结果"] / c["成本"] - 1)
    c["平注"] = c["结果"] / c["成本"] - 1
    res = []
    groups = {k: g for k, g in c.groupby(["模型", "h"])}
    for (mdl, h), g in groups.items():
        for (ln, lgs), (mn, kinds), e, cap, band in itertools.product(LGS.items(), MKTS.items(), EDGES, CAPS, BANDS):
            m = (g["联赛"].isin(lgs) & g["类型"].isin(kinds) & (g["优势"] >= e) & (g["优势"] <= cap)
                 & (g["模型价"] >= band[0]) & (g["模型价"] <= band[1]))
            x = g[m]
            r = {"模型": mdl, "h": h, "联赛": ln, "盘口": mn, "门槛": e, "优势上限": cap, "胜率区间": f"{band[0]:.2f}–{band[1]:.2f}"}
            for s in ("2026/27", "2025/26"):
                xs = x[x["赛季"] == s]
                n = len(xs)
                r[f"{s} 注数"] = n
                r[f"{s} 盈亏"] = xs["盈亏"].sum()
                r[f"{s} 下注"] = xs["金额"].sum()
                r[f"{s} 平注t"] = xs["平注"].mean() / xs["平注"].std(ddof=1) * np.sqrt(n) if n > 2 else np.nan
            res.append(r)
    return pd.DataFrame(res)


if __name__ == "__main__":
    t0 = time.time()
    c = candidates()
    print(f"候选 {len(c)} 个（{c['condition_id'].nunique()} 个盘口），{time.time() - t0:.0f}s", flush=True)
    c = mark(c)
    print(f"能买到 {c['能买到'].sum()}（{time.time() - t0:.0f}s）", flush=True)
    r = evaluate(c)
    r.to_pickle(OUT / "grid.pkl")
    print(f"{len(r)} 个设定（{time.time() - t0:.0f}s）", flush=True)
