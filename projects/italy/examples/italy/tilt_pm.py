"""比分形状修正放进完整流程后：和 Polymarket 比准确度、下注回测（2025-08 至 2026-12，开赛前 2 / 24 小时）。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from calcio_edge.backtest import calibrate as cal  # noqa: E402
from calcio_edge.backtest.pm_backtest import (PMBacktestConfig, diag_rows, mark_executable,  # noqa: E402
                                              run_pm_backtest, token_table)
from calcio_edge.backtest.pm_history import fetch_trades  # noqa: E402
from calcio_edge.backtest.real import FitParams, walk_forward_predict  # noqa: E402
from calcio_edge.data.history import add_market_implied, add_proxy_xg, load_history  # noqa: E402
from calcio_edge.model.scoreline import TILT_TERMS  # noqa: E402

C = ROOT / "data/cache"
OUT = ROOT / "reports/italy/work_pm"
OUT.mkdir(parents=True, exist_ok=True)
START, END = "2025-08-01", "2026-12-08"


def season(d):
    return np.where(pd.to_datetime(d) >= pd.Timestamp("2026-07-01"), "2026/27", "2025/26")


if __name__ == "__main__":
    df = load_history(str(ROOT / "data/raw"))
    df, _ = add_proxy_xg(df)
    df = add_market_implied(df, C / "market_implied.csv")
    events = {lg: json.loads((C / f"pm_closed_{lg}_{START}_{END}.json").read_text("utf-8")) for lg in ("serie_a", "serie_b")}
    toks = token_table(events)
    hist = {t: json.loads((C / "pm_history" / f"{t[-24:]}.json").read_text("utf-8"))
            for t in {v["yes_token"] for v in toks.values()} if (C / "pm_history" / f"{t[-24:]}.json").exists()}
    fit = FitParams(60, 0.7, 1.2, 45, 0.8, True)
    tf = OUT / "table.pkl"
    if tf.exists():
        table = pd.read_pickle(tf)
    else:
        table = cal.wf_calibration(walk_forward_predict(df, pd.Timestamp(START) - pd.Timedelta(days=400), END, 7, fit))
        table.to_pickle(tf)
    print(table.groupby("league")[list(TILT_TERMS)].agg(["first", "last"]).round(3).to_string(), flush=True)
    tables = {"不修正": table.drop(columns=list(TILT_TERMS)), "比分形状修正": table}
    print("\n== 和 Polymarket 中间价比（模型对数损失 − PM，×1000；负 = 模型更准）")
    for hb in (2.0, 24.0):
        res = {}
        for name, tb in tables.items():
            cfg = PMBacktestConfig(hours_before=hb, theta=(0.0, 0.0), shrink=(1.0, 1.0))
            dr = diag_rows(df, events, hist, fit, cfg, START, END, tb)
            dr = dr.dropna(subset=["中间价", "公允价", "YES结果"])
            dr = dr[(dr["中间价"] > 0.02) & (dr["中间价"] < 0.98) & dr["YES结果"].isin([0.0, 1.0])]
            y = dr["YES结果"].to_numpy(float)
            mp, q = np.clip(dr["公允价"].to_numpy(), 1e-4, 1 - 1e-4), dr["中间价"].to_numpy()
            dr["差"] = 1000 * (-(y * np.log(mp) + (1 - y) * np.log(1 - mp)) + (y * np.log(q) + (1 - y) * np.log(1 - q)))
            dr.to_pickle(OUT / f"diag_{name}_{int(hb)}h.pkl")
            res[name] = dr.groupby(["联赛", "类型"])["差"].agg(["mean", "size"])
        t = pd.concat({k: v["mean"] for k, v in res.items()}, axis=1)
        t["盘口数"] = res["不修正"]["size"]
        a, b = (pd.read_pickle(OUT / f"diag_{n}_{int(hb)}h.pkl").set_index("token")["差"] for n in tables)
        dd = (b - a).dropna()
        tmp = pd.read_pickle(OUT / f"diag_比分形状修正_{int(hb)}h.pkl").set_index("token").loc[dd.index, ["联赛", "类型"]]
        t["修正带来的变化"] = dd.groupby([tmp["联赛"], tmp["类型"]]).mean()
        t["变化的标准误"] = dd.groupby([tmp["联赛"], tmp["类型"]]).agg(lambda x: x.std(ddof=1) / np.sqrt(len(x)))
        print(f"-- 开赛前 {hb:g} 小时")
        print(t.round(2).to_string())
    print("\n== 下注回测（只算能买到的注，本金 1000）")
    for hb in (2.0, 24.0):
        for name, tb in tables.items():
            cfg = PMBacktestConfig(hours_before=hb, theta=(0.0, 0.0), shrink=(1.0, 1.0))
            b = run_pm_backtest(df, events, hist, fit, cfg, START, END, log=None, calib_table=tb)
            b = mark_executable(b, fetch_trades(sorted(set(b["condition_id"].dropna())), C / "pm_trades"), hb)
            b["赛季"] = season(b["开球"])
            b.to_pickle(OUT / f"bets_{name}_{int(hb)}h.pkl")
            ex = b[b["有真实成交"]]
            x = ex["平注盈亏"]
            print(f"开赛前 {hb:g} 小时 {name}: {len(ex)} 注，盈亏 {ex['盈亏'].sum():+.1f}/{ex['金额'].sum():.1f}"
                  f"（{100 * ex['盈亏'].sum() / ex['金额'].sum():+.1f}%），平注 {100 * x.mean():+.1f}% t {x.mean() / x.std(ddof=1) * np.sqrt(len(x)):+.2f}", flush=True)
            for (s_, lg), g in ex.groupby(["赛季", "联赛"]):
                print(f"    {s_} {lg}: {len(g)} 注 {g['盈亏'].sum():+.1f}（{100 * g['盈亏'].sum() / g['金额'].sum():+.1f}%）")
            print("    " + "；".join(f"{k} {len(g)} 注 {g['盈亏'].sum():+.0f}" for k, g in ex.groupby("类型")))
