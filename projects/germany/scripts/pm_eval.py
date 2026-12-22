"""用 Polymarket 自己的历史价格检验模型：在 Polymarket 上下注能不能赚钱（不看 Pinnacle）。

    python scripts/pm_eval.py [--pred-tag ""] [--min-ev 0.04]
需要 data/pm_history.csv（scripts/pm_history.py）和滚动回测预测 reports/eval_pred_{联赛}{tag}.csv（scripts/eval_rules.py）。
成交价 = 历史价格 + 半个价差（德甲 0.01、德乙 0.025）+ 吃单手续费；CLV 对比开球前最后一个价格。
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

from blpoly.betting.edge import effective_cost  # noqa: E402
from blpoly.model.markets import MarketSpec, price, settlement  # noqa: E402
from blpoly.model.score_matrix import score_matrix  # noqa: E402
from blpoly.textutil import best_match  # noqa: E402

HALF_SPREAD = {"BL1": 0.01, "BL2": 0.025}
TYPE_ZH = {"moneyline": "胜平负", "totals": "总进球大小", "spreads": "让球", "both_teams_to_score": "双方进球", "soccer_team_totals": "单队进球"}


def load(pred_tag: str) -> pd.DataFrame:
    pm = pd.read_csv("data/pm_history.csv")
    pm["date"] = pd.to_datetime(pm["kickoff"], utc=True).dt.tz_convert("Europe/Berlin").dt.tz_localize(None).dt.normalize()
    out = []
    for lg, g in pm.groupby("league"):
        pred = pd.read_csv(f"reports/eval_pred_{lg}{pred_tag}.csv", parse_dates=["date"])
        teams = sorted(set(pred["home"]) | set(pred["away"]))
        names = {n: best_match(n, teams) for n in set(g["home_pm"]) | set(g["away_pm"])}
        g = g.assign(home=g["home_pm"].map(names), away=g["away_pm"].map(names)).dropna(subset=["home", "away"])
        cols = ["date", "home", "away", "hg", "ag", "lam_h", "lam_a", "rho"] + [c for c in pred.columns if c.startswith(("pre_", "mkt_"))]
        m = g.merge(pred[cols], on=["date", "home", "away"], how="inner")
        out.append(m)
    return pd.concat(out, ignore_index=True)


def evaluate(df: pd.DataFrame, min_ev: float) -> pd.DataFrame:
    rows = []
    cache = {}
    for r in df.itertuples(index=False):
        key = (r.lam_h, r.lam_a, r.rho)
        if key not in cache:
            cache[key] = score_matrix(r.lam_h, r.lam_a, r.rho)
        mat = cache[key]
        spec = MarketSpec(r.kind, None if pd.isna(r.line) else float(r.line), r.team if isinstance(r.team, str) else None, bool(r.negate))
        n = mat.shape[0]
        hg, ag = int(min(r.hg, n - 1)), int(min(r.ag, n - 1))
        for side, sp in (("A", spec), ("B", spec.complement())):
            q = price(mat, sp)["p_win"]
            win, push = settlement(sp, n)
            w, pu = float(win[hg, ag]), float(push[hg, ag])
            for t in ("p24", "p6", "p1"):
                p_first = getattr(r, t)
                if p_first is None or pd.isna(p_first):
                    continue
                p = p_first if side == "A" else 1 - p_first
                close = r.p0 if side == "A" else (1 - r.p0 if not pd.isna(r.p0) else np.nan)
                px = p + HALF_SPREAD[r.league]
                if not (0.05 <= px <= 0.95):
                    continue
                cost = effective_cost(px)
                rows.append({"league": r.league, "type": r.type, "t": t, "side": side, "q": q, "p": p, "cost": cost,
                             "ev": q / cost - 1, "win": w, "push": pu, "close": close,
                             "pnl": (w / cost + pu - 1), "clv": (close / cost - 1) if not pd.isna(close) else np.nan,
                             "date": r.date, "match": f"{pd.Timestamp(r.date).date()} {r.home}-{r.away}"})
    return pd.DataFrame(rows)


def summarize(b: pd.DataFrame) -> pd.Series:
    return pd.Series({"注数": len(b), "命中率": b["win"].mean(), "收益率": b["pnl"].mean(), "平均CLV": b["clv"].mean(),
                      "场次": b["match"].nunique()})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-tag", default="")
    ap.add_argument("--min-ev", type=float, default=0.04)
    args = ap.parse_args()
    df = load(args.pred_tag)
    print("对上模型预测的 Polymarket 盘口：", len(df), "个；比赛", df.groupby("league").apply(lambda g: g[["date", "home", "away"]].drop_duplicates().shape[0]).to_dict())
    print("日期范围：", df.groupby("league")["date"].agg(["min", "max"]).to_string())
    ev = evaluate(df, args.min_ev)
    ev.to_csv(f"reports/pm_eval_rows{args.pred_tag}.csv", index=False)
    # 1) 准确度：Polymarket 开球前 24 小时价格 vs 模型，按盘口类型（同一批二元结果，不含走水）
    a = ev[(ev["t"] == "p24") & (ev["side"] == "A") & (ev["push"] == 0)].copy()
    eps = 1e-4
    a["ll_pm"] = -(a["win"] * np.log(a["p"].clip(eps, 1 - eps)) + (1 - a["win"]) * np.log((1 - a["p"]).clip(eps, 1 - eps)))
    a["ll_model"] = -(a["win"] * np.log(a["q"].clip(eps, 1 - eps)) + (1 - a["win"]) * np.log((1 - a["q"]).clip(eps, 1 - eps)))
    acc = a.groupby(["league", "type"]).agg(n=("win", "size"), ll_polymarket=("ll_pm", "mean"), ll_model=("ll_model", "mean"))
    acc["模型更准"] = acc["ll_model"] < acc["ll_polymarket"]
    print("\n== 准确度（对数损失，越低越准；开球前 24 小时价格）")
    print(acc.round(4).to_string())
    # 2) 下注：模型 EV ≥ 门槛
    bets = ev[ev["ev"] >= args.min_ev]
    print(f"\n== 按模型 EV ≥ {args.min_ev:.0%} 下注（成交价含半个价差与手续费）")
    for t in ("p24", "p6", "p1"):
        bt = bets[bets["t"] == t]
        print(f"\n-- 开球前 {t[1:]} 小时下注：", summarize(bt).round(4).to_dict())
        print(bt.groupby(["league", "type"]).apply(summarize).round(4).to_string())


if __name__ == "__main__":
    main()
