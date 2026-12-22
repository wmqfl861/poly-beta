"""检验：分联赛调好的参数 vs 当前默认，在调参时没看过的 2025-08 至 2026-12 上比。
  1) 全部比赛的赛果对数损失（滚动前推 + 每周校准）
  2) 和 Polymarket 中间价比准确度（开赛前 2 / 24 小时）
  3) Polymarket 下注回测（只算能买到的注）"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from calcio_edge.backtest import calibrate as cal  # noqa: E402
from calcio_edge.backtest.pm_backtest import (PMBacktestConfig, diag_rows, mark_executable,  # noqa: E402
                                              run_pm_backtest, token_table)
from calcio_edge.backtest.pm_history import fetch_trades  # noqa: E402
from calcio_edge.backtest.real import walk_forward_predict  # noqa: E402
from league_tune import DEFAULT, LGS, calibrated_losses, data, fitparams  # noqa: E402

C = ROOT / "data/cache"
OUT = ROOT / "reports/league_tuning/test"
OUT.mkdir(parents=True, exist_ok=True)
START, END = "2025-08-01", "2026-12-08"
TUNED = json.loads((ROOT / "reports/league_tuning/cache/best2.json").read_text())
TUNED = {k: {lg: (tuple(v) if isinstance(v, list) else v) for lg, v in d.items()} for k, d in TUNED.items()}
CFGS = {"默认": {k: {lg: v for lg in LGS} for k, v in DEFAULT.items()}, "分联赛调参": TUNED}


def season(d):
    return np.where(pd.to_datetime(d) >= pd.Timestamp("2026-07-01"), "2026/27", "2025/26")


if __name__ == "__main__":
    df = data()
    events = {lg: json.loads((C / f"pm_closed_{lg}_{START}_{END}.json").read_text("utf-8")) for lg in LGS}
    toks = token_table(events)
    hist = {t: json.loads((C / "pm_history" / f"{t[-24:]}.json").read_text("utf-8"))
            for t in {v["yes_token"] for v in toks.values()} if (C / "pm_history" / f"{t[-24:]}.json").exists()}
    losses, tables = {}, {}
    for name, p in CFGS.items():
        pred = walk_forward_predict(df, pd.Timestamp(START) - pd.Timedelta(days=400), END, 7, fitparams(p))
        tables[name] = cal.wf_calibration(pred)
        L = calibrated_losses(pred, tables[name])
        losses[name] = L[(L["date"] >= START) & (L["date"] < END)]
    m = losses["分联赛调参"].merge(losses["默认"], on=["date", "league", "home", "away"], suffixes=("", "_d"))
    m["赛季"] = season(m["date"])
    print("== 1) 赛果对数损失（2025-08 至 2026-12，校准后；差 = 调参 − 默认，负 = 更好）")
    for (lg, s_), g in list(m.groupby(["league", "赛季"])) + [((lg, "合计"), m[m.league == lg]) for lg in LGS]:
        row = [f"{lg} {s_} {len(g)} 场"]
        for c in ("obj", "l1", "lo", "lb"):
            d = g[c] - g[c + "_d"]
            row.append(f"{c} {d.mean():+.4f}±{d.std(ddof=1) / np.sqrt(len(d)):.4f}")
        print("  ".join(row))
    print("\n== 2) 和 Polymarket 中间价比（模型对数损失 − PM，×1000）")
    for hb in (2.0, 24.0):
        res = {}
        for name, p in CFGS.items():
            cfg = PMBacktestConfig(hours_before=hb, theta=(0.0, 0.0), shrink=(1.0, 1.0))
            dr = diag_rows(df, events, hist, fitparams(p), cfg, START, END, tables[name])
            dr = dr.dropna(subset=["中间价", "公允价", "YES结果"])
            dr = dr[(dr["中间价"] > 0.02) & (dr["中间价"] < 0.98) & dr["YES结果"].isin([0.0, 1.0])]
            dr["赛季"] = season(dr["开球"])
            y = dr["YES结果"].to_numpy(float)
            mp, q = np.clip(dr["公允价"].to_numpy(), 1e-4, 1 - 1e-4), dr["中间价"].to_numpy()
            dr["差"] = 1000 * (-(y * np.log(mp) + (1 - y) * np.log(1 - mp)) + (y * np.log(q) + (1 - y) * np.log(1 - q)))
            res[name] = dr[dr["类型"].isin(["1x2", "total", "btts"])].groupby(["联赛", "类型", "赛季"])["差"].mean()
        print(f"-- 开赛前 {hb:g} 小时")
        print(pd.DataFrame(res).round(1).to_string())
    print("\n== 3) 下注回测（只算能买到的注，本金 1000）")
    for hb in (2.0, 24.0):
        for name, p in CFGS.items():
            cfg = PMBacktestConfig(hours_before=hb, theta=(0.0, 0.0), shrink=(1.0, 1.0))
            b = run_pm_backtest(df, events, hist, fitparams(p), cfg, START, END, log=None, calib_table=tables[name])
            b = mark_executable(b, fetch_trades(sorted(set(b["condition_id"].dropna())), C / "pm_trades"), hb)
            b["赛季"] = season(b["开球"])
            b.to_pickle(OUT / f"bets_{name}_{int(hb)}h.pkl")
            ex = b[b["有真实成交"]]
            x = ex["平注盈亏"]
            print(f"开赛前 {hb:g} 小时 {name}: {len(ex)} 注，盈亏 {ex['盈亏'].sum():+.1f}/{ex['金额'].sum():.1f}"
                  f"（{100 * ex['盈亏'].sum() / ex['金额'].sum():+.1f}%），平注 {100 * x.mean():+.1f}% t {x.mean() / x.std(ddof=1) * np.sqrt(len(x)):+.2f}")
            for (s_, lg), g in ex.groupby(["赛季", "联赛"]):
                print(f"    {s_} {lg}: {len(g)} 注 {g['盈亏'].sum():+.1f}（{100 * g['盈亏'].sum() / g['金额'].sum():+.1f}%）")
