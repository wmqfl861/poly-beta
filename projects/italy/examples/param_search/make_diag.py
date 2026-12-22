"""生成参数搜索要用的逐盘口模型价（5 个模型版本 × 开赛前 2 / 24 小时，2025-08 至 2026-12）。先跑这个，再跑 opt_rules.py。"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import pandas as pd  # noqa: E402

from calcio_edge.backtest import calibrate as cal  # noqa: E402
from calcio_edge.backtest.pm_backtest import PMBacktestConfig, diag_rows, token_table  # noqa: E402
from calcio_edge.backtest.real import FitParams, walk_forward_predict  # noqa: E402
from calcio_edge.data.history import add_market_implied, add_proxy_xg, load_history  # noqa: E402

C, OUT = ROOT / "data/cache", ROOT / "reports/param_search/diag"
OUT.mkdir(parents=True, exist_ok=True)
START, END = "2025-08-01", "2026-12-08"
TILT = ["c00", "cd", "cdc", "c1"]
df = load_history(str(ROOT / "data/raw"))
df, _ = add_proxy_xg(df)
df = add_market_implied(df, C / "market_implied.csv")
events = {lg: json.loads((C / f"pm_closed_{lg}_{START}_{END}.json").read_text("utf-8")) for lg in ("serie_a", "serie_b")}
hist = {t: json.loads((C / "pm_history" / f"{t[-24:]}.json").read_text("utf-8"))
        for t in {v["yes_token"] for v in token_table(events).values()} if (C / "pm_history" / f"{t[-24:]}.json").exists()}
FITS = {"default": FitParams(60, 0.7, 1.2, 45, 0.8, True), "level_target": FitParams(60, 0.7, 1.2, None, 0.8),
        "hl120": FitParams(120, 0.7, 1.2, 45, 0.8, True)}
tables = {}
for name, fit in FITS.items():
    tables[name] = cal.wf_calibration(walk_forward_predict(df, pd.Timestamp(START) - pd.Timedelta(days=400), END, 7, fit))
    tables[name].to_pickle(OUT / f"calib_{name}.pkl")
for hb in (2.0, 24.0):
    h = int(hb)
    base = PMBacktestConfig(hours_before=hb, theta=(0.0, 0.0), shrink=(1.0, 1.0))
    for name, fit in FITS.items():
        diag_rows(df, events, hist, fit, base, START, END, tables[name].drop(columns=TILT)).to_pickle(OUT / f"{name}_{h}h.pkl")
    diag_rows(df, events, hist, FITS["default"], base, START, END, tables["default"]).to_pickle(OUT / f"default_tilt_{h}h.pkl")
    diag_rows(df, events, hist, FitParams(60, 0.7, 1.2, None, 0.8), PMBacktestConfig(hours_before=hb), START, END, None).to_pickle(OUT / f"old_{h}h.pkl")
    print("done", hb, flush=True)
