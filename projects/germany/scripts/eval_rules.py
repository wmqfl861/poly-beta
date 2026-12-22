"""按实盘规则回测纯模型：模型 EV ≥ 4%、优势 ≥ 2 倍模型标准误，按赛前 Pinnacle 赔率成交（缺 Pinnacle 时用市场平均）。

    python scripts/eval_rules.py --start 2024-08-01 --end 2026-12-06
输出命中率、收益率、CLV，并按「模型与赛前赔率差距 ≥ 8 个百分点」分组。
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from blpoly.backtest.walkforward import prepare_odds_columns, walk_forward  # noqa: E402
from blpoly.config import load_config, model_params  # noqa: E402
from blpoly.data.football_data_uk import load_history  # noqa: E402
from blpoly.data.xg import add_xg  # noqa: E402
from blpoly.model.ensemble import probability_std  # noqa: E402
from blpoly.model.markets import MarketSpec  # noqa: E402

SPECS = {"h": MarketSpec("home_win"), "d": MarketSpec("draw"), "a": MarketSpec("away_win"),
         "over": MarketSpec("total_over", 2.5), "under": MarketSpec("total_under", 2.5)}


def bets_from(pred: pd.DataFrame, prefix: str = "model", min_ev: float = 0.04, gap_flag: float = 0.08) -> pd.DataFrame:
    rows = []
    for r in pred.itertuples(index=False):
        g = lambda n: getattr(r, n, np.nan)  # noqa: E731
        q = {"h": g(f"{prefix}_h"), "d": g(f"{prefix}_d"), "a": g(f"{prefix}_a"), "over": g(f"{prefix}_over25")}
        q["under"] = 1 - q["over"] if q["over"] == q["over"] else np.nan
        ref = {"h": g("pre_h"), "d": g("pre_d"), "a": g("pre_a"), "over": g("pre_over25")}
        ref["under"] = 1 - ref["over"] if ref["over"] == ref["over"] else np.nan
        close = {"h": g("mkt_h"), "d": g("mkt_d"), "a": g("mkt_a"), "over": g("mkt_over25")}
        close["under"] = 1 - close["over"] if close["over"] == close["over"] else np.nan
        won = {"h": r.hg > r.ag, "d": r.hg == r.ag, "a": r.hg < r.ag, "over": r.hg + r.ag > 2.5, "under": r.hg + r.ag < 2.5}
        cand = []
        for k in SPECS:
            o = g(f"px_{k}")
            if not (q[k] == q[k] and o == o and o > 1) or not (0.05 <= 1 / o <= 0.95):
                continue
            ev = q[k] * o - 1
            if ev >= min_ev:
                cand.append((k, o, ev))
        if not cand:
            continue
        cov = np.array([[r.c_hh, r.c_ha], [r.c_ha, r.c_aa]])
        std = probability_std(r.lam_h, r.lam_a, cov, r.rho, [SPECS[k] for k, _, _ in cand], n=200)
        for k, o, ev in cand:
            sd = std[SPECS[k].key()]
            z = (q[k] - 1 / o) / max(sd, 1e-6)
            rows.append({"date": r.date, "season": r.season, "home": r.home, "away": r.away, "market": "1x2" if k in "hda" else "ou25",
                         "pick": k, "odds": o, "q": q[k], "ref": ref[k], "gap": q[k] - ref[k], "ev": ev, "z": z, "won": bool(won[k]),
                         "pnl": (o - 1) if won[k] else -1.0, "clv": o * close[k] - 1 if close[k] == close[k] else np.nan})
    b = pd.DataFrame(rows)
    if not b.empty:
        b["gap_big"] = b["gap"].abs() >= gap_flag
    return b


def summary(b: pd.DataFrame) -> dict:
    if b.empty:
        return {"注数": 0}
    return {"注数": len(b), "命中率": f"{b['won'].mean():.1%}", "平均赔率": round(b["odds"].mean(), 2),
            "收益率": f"{b['pnl'].mean():+.1%}", "平均CLV": f"{b['clv'].mean():+.1%}", "CLV为正占比": f"{(b['clv'] > 0).mean():.0%}"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--leagues", nargs="+", default=["BL1", "BL2"])
    ap.add_argument("--start", default="2024-08-01")
    ap.add_argument("--end", default="2026-12-06")
    ap.add_argument("--z-min", type=float, default=2.0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = load_config(args.config)
    seasons = list(range(pd.Timestamp(args.start).year - 4, pd.Timestamp(args.end).year + 1))
    hist = load_history(("D1", "D2"), seasons, Path(cfg.data_dir) / "raw", refresh_current=False)
    hist = prepare_odds_columns(add_xg(hist, shots_proxy=True, coefs=cfg.model.shots_proxy_coefs))
    out = Path(cfg.report_dir)
    for lg in args.leagues:
        mp = model_params(cfg, lg)
        pred = walk_forward(hist, lg, args.start, args.end, 7, mp["half_life_days"], mp["kappa"], mp["xg_weight"])
        pred.to_csv(out / f"eval_pred_{lg}{args.tag}.csv", index=False, float_format="%.5f")
        b = bets_from(pred)
        b.to_csv(out / f"eval_bets_{lg}{args.tag}.csv", index=False, float_format="%.5f")
        print(f"\n=== {lg} {args.start}→{args.end}：{len(pred)} 场，参数 {mp}")
        if b.empty:
            print("没有注")
            continue
        for name, sel in (("只要 EV≥4%", b), (f"EV≥4% 且 z≥{args.z_min:g}（实盘规则）", b[b["z"] >= args.z_min])):
            print(f"[{name}] 全部：", summary(sel))
            print("   差距<8 点：", summary(sel[~sel["gap_big"]]), "\n   差距≥8 点：", summary(sel[sel["gap_big"]]))
            for mk, g in sel.groupby("market"):
                print(f"   {mk}：", summary(g))


if __name__ == "__main__":
    main()
