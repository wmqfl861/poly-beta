"""用正式回测（组合 Kelly、单场 / 每天上限）核实搜索出来的设定。"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from calcio_edge.backtest.pm_backtest import PMBacktestConfig, mark_executable, run_pm_backtest, token_table
from calcio_edge.backtest.pm_history import fetch_trades
from calcio_edge.backtest.real import FitParams
from calcio_edge.data.history import add_market_implied, add_proxy_xg, load_history
C = ROOT / "data/cache"; START, END = "2025-08-01", "2026-12-08"
df = load_history(str(ROOT / "data/raw")); df, _ = add_proxy_xg(df); df = add_market_implied(df, C / "market_implied.csv")
events = {lg: json.loads((C / f"pm_closed_{lg}_{START}_{END}.json").read_text("utf-8")) for lg in ("serie_a", "serie_b")}
toks = token_table(events)
hist = {t: json.loads((C / "pm_history" / f"{t[-24:]}.json").read_text("utf-8"))
        for t in {v["yes_token"] for v in toks.values()} if (C / "pm_history" / f"{t[-24:]}.json").exists()}
NO_TOTALS = ("1x2", "btts", "spread", "team_total")
CFGS = {
    "本赛季最赚钱：进球水平用混合目标、不做大小球、门槛6%、胜率30–70%":
        (FitParams(60, 0.7, 1.2, None, 0.8), pd.read_pickle(ROOT / "reports/param_search/diag/calib_level_target.pkl").drop(columns=["c00", "cd", "cdc", "c1"]), 0.06, {"kinds": NO_TOTALS, "fair_band": (0.30, 0.70)}),
    "两季都赚：当前默认+比分形状修正、不做大小球、门槛4%、胜率30–70%":
        (FitParams(60, 0.7, 1.2, 45, 0.8, True), pd.read_pickle(ROOT / "reports/param_search/diag/calib_default.pkl"), 0.04, {"kinds": NO_TOTALS, "fair_band": (0.30, 0.70)}),
    "当前默认（对照）":
        (FitParams(60, 0.7, 1.2, 45, 0.8, True), pd.read_pickle(ROOT / "reports/param_search/diag/calib_default.pkl").drop(columns=["c00", "cd", "cdc", "c1"]), None, {}),
}
for name, (fit, table, e, extra) in CFGS.items():
    cfg = PMBacktestConfig(hours_before=2.0, theta=(0, 0), shrink=(1, 1), **({"edge_a": e, "edge_b": e} if e else {}))
    b = run_pm_backtest(df, events, hist, fit, cfg, START, END, log=None, calib_table=table, scan_cfg_extra=extra or None)
    b = mark_executable(b, fetch_trades(sorted(set(b["condition_id"].dropna())), C / "pm_trades"), 2.0)
    b["赛季"] = np.where(pd.to_datetime(b["开球"]) >= "2026-07-01", "2026/27", "2025/26")
    ex = b[b["有真实成交"]]
    b.to_pickle(f"reports/param_search/work/confirm_{list(CFGS).index(name)}.pkl")
    print(f"\n== {name}")
    for s_, g in [("合计", ex)] + list(ex.groupby("赛季")):
        x = g["平注盈亏"]
        print(f"  {s_}: {len(g)} 注，下注 {g['金额'].sum():.0f}，盈亏 {g['盈亏'].sum():+.1f}（{100 * g['盈亏'].sum() / g['金额'].sum():+.1f}%），"
              f"平注 {100 * x.mean():+.1f}% t {x.mean() / x.std(ddof=1) * np.sqrt(len(x)):+.2f}")
    for (s_, lg), g in ex.groupby(["赛季", "联赛"]):
        print(f"    {s_} {lg}: {len(g)} 注 {g['盈亏'].sum():+.1f}（{100 * g['盈亏'].sum() / g['金额'].sum():+.1f}%）")
    print("    " + "；".join(f"{k} {len(g)} 注 {g['盈亏'].sum():+.0f}" for k, g in ex.groupby("类型")))
