"""滚动回测。

    # 真实数据（需联网下载 football-data.co.uk 的 CSV，首次运行自动下载并缓存）
    python scripts/backtest.py --leagues BL1 BL2 --start 2024-08-01 --end 2026-06-30 --w-model 0.35

    # 离线合成数据（验证流程）
    python scripts/backtest.py --synthetic
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from blpoly.backtest.walkforward import add_blend, bets_summary, prepare_odds_columns, simulate_value_bets, summarize, walk_forward  # noqa: E402
from blpoly.config import load_config, model_params  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--leagues", nargs="+", default=["BL1", "BL2"])
    ap.add_argument("--start", default="2024-08-01")
    ap.add_argument("--end", default="2026-06-30")
    ap.add_argument("--refit-days", type=int, default=7)
    ap.add_argument("--half-life", type=float, default=None)
    ap.add_argument("--kappa", type=float, default=None)
    ap.add_argument("--xg-weight", type=float, default=None)
    ap.add_argument("--w-model", type=float, default=None, help="与收盘隐含 λ 融合时模型的权重")
    ap.add_argument("--w-grid", nargs="+", type=float, default=[], help="事后比较多个融合权重")
    ap.add_argument("--shrink", type=float, default=0.5, help="模拟下注时向赛前市场概率收缩的模型权重")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--tag", default="", help="输出文件名后缀")
    ap.add_argument("--no-shots-xg", action="store_true", help="不用射门代理 xG")
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = Path(cfg.report_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        from blpoly.model.simulate import simulate_league

        hist, _ = simulate_league(seasons=4, seed=3, league="BL1")
        leagues, start, end = ["BL1"], hist["date"].min() + pd.Timedelta(days=500), hist["date"].max()
    else:
        from blpoly.data.football_data_uk import load_history

        seasons = list(range(pd.Timestamp(args.start).year - 3, pd.Timestamp(args.end).year + 1))
        hist = load_history(("D1", "D2"), seasons, Path(cfg.data_dir) / "raw", refresh_current=False)
        leagues, start, end = args.leagues, args.start, args.end
    if not args.no_shots_xg and not args.synthetic:
        from blpoly.data.xg import add_xg

        hist = add_xg(hist, use_understat=False, shots_proxy=True, coefs=cfg.model.shots_proxy_coefs)
    hist = prepare_odds_columns(hist)

    fmt = lambda x: f"{x:.4f}"  # noqa: E731
    for lg in leagues:
        mp = model_params(cfg, lg)
        hl = args.half_life or mp["half_life_days"]
        kp = args.kappa if args.kappa is not None else mp["kappa"]
        xw = args.xg_weight if args.xg_weight is not None else mp["xg_weight"]
        pred = walk_forward(hist, lg, start, end, args.refit_days, hl, kp, xw, args.w_model)
        if pred.empty:
            print(f"{lg}: 没有可回测的比赛")
            continue
        srcs = ["model", "pre", "mkt"] + (["blend"] if args.w_model is not None else [])
        for w in args.w_grid:
            pred = add_blend(pred, w, name=f"w{int(round(w * 100)):02d}")
            srcs.append(f"w{int(round(w * 100)):02d}")
        pred.to_csv(out / f"backtest_{lg}{args.tag}.csv", index=False, float_format="%.5f")
        print(f"\n=== {lg}：{len(pred)} 场（半衰期 {hl} 天，κ={kp}，xG 权重 {xw}）===")
        print(summarize(pred, srcs).to_string(index=False, float_format=fmt))
        print("赛前赔率来源：", pred["pre_src"].value_counts().to_dict(), "；收盘赔率来源：", pred["mkt_src"].value_counts().to_dict())
        print("（pre=赛前赔率去水，下注时可见；mkt=收盘赔率去水，只作基准；wXX/blend=模型权重 XX% 与赛前赔率融合）")
        for src in [x for x in srcs if x not in ("pre", "mkt")]:
            for shrink in (1.0, args.shrink):
                bets = simulate_value_bets(pred, src=src, shrink=shrink)
                if bets.empty:
                    print(f"[{src}，收缩 {shrink}] 没有达到门槛的注")
                    continue
                print(f"[{src}，收缩 {shrink}] 按赛前赔率下注、EV≥4%：")
                print(bets_summary(bets).to_string(float_format=fmt))


if __name__ == "__main__":
    main()
