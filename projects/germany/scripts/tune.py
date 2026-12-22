"""参数网格：在训练窗口上比较 半衰期 × 收缩强度 κ × xG 权重 的样本外 RPS（越小越好）。

    python scripts/tune.py --leagues BL1 BL2 --start 2023-08-01 --end 2024-06-30
选出参数后，在之后的赛季用 scripts/backtest.py 只看一次测试结果。
"""
from __future__ import annotations

import argparse
import itertools
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import pandas as pd  # noqa: E402

from blpoly.backtest.walkforward import prepare_odds_columns, summarize, walk_forward  # noqa: E402
from blpoly.config import load_config  # noqa: E402
from blpoly.data.football_data_uk import load_history  # noqa: E402
from blpoly.data.xg import add_xg  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--leagues", nargs="+", default=["BL1", "BL2"])
    ap.add_argument("--start", default="2023-08-01")
    ap.add_argument("--end", default="2024-06-30")
    ap.add_argument("--half-lives", nargs="+", type=float, default=[180, 365, 540])
    ap.add_argument("--kappas", nargs="+", type=float, default=[0.3, 1.0, 3.0])
    ap.add_argument("--xg-weights", nargs="+", type=float, default=[0.0, 0.6])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    seasons = list(range(pd.Timestamp(args.start).year - 4, pd.Timestamp(args.end).year + 1))
    hist = load_history(("D1", "D2"), seasons, Path(cfg.data_dir) / "raw", refresh_current=False)
    hist = prepare_odds_columns(add_xg(hist, shots_proxy=True, coefs=cfg.model.shots_proxy_coefs))
    rows = []
    for lg in args.leagues:
        for hl, kp, xw in itertools.product(args.half_lives, args.kappas, args.xg_weights):
            pred = walk_forward(hist, lg, args.start, args.end, 7, hl, kp, xw)
            s = summarize(pred).set_index("source")
            rows.append({"league": lg, "half_life": hl, "kappa": kp, "xg_weight": xw, "n": int(s.loc["model", "n"]),
                         "rps_model": s.loc["model", "rps"], "rps_market": s.loc["mkt", "rps"] if "mkt" in s.index else None,
                         "logloss_ou25": s.loc["model"].get("logloss_ou25")})
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows).sort_values(["league", "rps_model"])
    out = Path(cfg.report_dir) / (args.out or "tune_results.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, float_format="%.5f")
    print(df.groupby("league").head(5).to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
