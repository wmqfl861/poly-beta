"""历史检验：完全按自己的模型定价，对着 Polymarket 下注，能不能赢（只用英超、英冠）。

数据：
- 模型概率：`engpoly backtest` 的逐周滚动回测（每周只用当时之前的比赛重新拟合，不泄露未来），
  只有基础比分模型；伤病、新闻、首发没有历史数据，测不到。
- Polymarket 价格和 Pinnacle / Betfair 参考价：E1 的面板（决策时点 = 周五 / 周二 16:00，收盘 = 开球前 5 分钟）。

问题：模型和 Polymarket 意见不同时谁对？按模型价下注的命中率、回报、CLV 如何？模型偏离 Pinnacle 越多越好还是越差？
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from engpoly.betting.edge import taker_fee_per_share
from engpoly.research.e1 import _cluster_ci, logit_fit

MODEL_COL = {"home_win": "p_home_win", "draw": "p_draw", "away_win": "p_away_win", "over25": "p_over_2.5"}


def join_model(panel: pd.DataFrame, backtests: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """把滚动回测里的模型概率按（联赛、主队、客队、日期 ±1 天）接到 E1 面板上。"""
    rows = []
    for lg, bt in backtests.items():
        bt = bt.copy()
        bt["day"] = pd.to_datetime(bt["date"]).dt.normalize()
        p = panel[panel["league"] == lg].copy()
        p["day"] = pd.to_datetime(p["kickoff_utc"], utc=True).dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize()
        m = p.merge(bt[["home", "away", "day"] + list(MODEL_COL.values())], on=["home", "away"], how="inner",
                    suffixes=("", "_bt"))
        m = m[(m["day"] - m["day_bt"]).abs() <= pd.Timedelta(days=1)]
        m["p_model"] = [r[MODEL_COL[r["sel"]]] for _, r in m.iterrows()]
        rows.append(m.drop(columns=list(MODEL_COL.values()) + ["day_bt"]))
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    return out.drop_duplicates(["match_key", "sel"])


def _ll(p: pd.Series, y: pd.Series) -> pd.Series:
    p = p.clip(0.005, 0.995)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def accuracy(d: pd.DataFrame, when: str = "dec") -> pd.DataFrame:
    """同一批样本上：模型、Polymarket、庄家的对数损失（越小越准）。"""
    out = []
    for lg, g in d.groupby("league"):
        g = g.dropna(subset=["p_model", f"pm_{when}"])      # 不要求有庄家参考价（审核意见：样本不以此为前提）
        if g.empty:
            continue
        diff = _ll(g["p_model"], g["y"]) - _ll(g[f"pm_{when}"], g["y"])
        lo, hi = _cluster_ci(diff, pd.to_datetime(g["kickoff_utc"], utc=True).dt.date)
        gb = g.dropna(subset=[f"book_{when}"])
        out.append({"league": lg, "when": when, "n": len(g), "logloss_model": _ll(g["p_model"], g["y"]).mean(),
                    "logloss_pm": _ll(g[f"pm_{when}"], g["y"]).mean(),
                    "logloss_book": _ll(gb[f"book_{when}"], gb["y"]).mean() if len(gb) else None, "n_book": len(gb),
                    "model_minus_pm": diff.mean(), "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(out)


def information(d: pd.DataFrame, when: str = "dec") -> pd.DataFrame:
    """赛果对 logit(Polymarket) 和 logit(模型) − logit(Polymarket) 回归：偏离项系数 > 0 才说明模型有 Polymarket 没有的信息。"""
    out = []
    for lg, g in d.groupby("league"):
        g = g.dropna(subset=["p_model", f"pm_{when}"])
        if len(g) < 50:
            continue
        lp = np.log(g[f"pm_{when}"].clip(0.01, 0.99) / (1 - g[f"pm_{when}"].clip(0.01, 0.99)))
        lm = np.log(g["p_model"].clip(0.01, 0.99) / (1 - g["p_model"].clip(0.01, 0.99)))
        X = np.column_stack([np.ones(len(g)), lp.to_numpy(), (lm - lp).to_numpy()])
        b, se = logit_fit(g["y"].to_numpy(float), X, pd.factorize(g["match_key"])[0])
        out.append({"league": lg, "when": when, "n": len(g), "b_pm": b[1], "b_model_dev": b[2], "se_model_dev": se[2]})
    return pd.DataFrame(out)


def gap_bucket(gap: float) -> str:
    a = abs(gap)
    return "差 < 2.5 点" if a < 0.025 else "差 2.5–5 点" if a < 0.05 else "差 5–10 点" if a < 0.10 else "差 ≥ 10 点"


def strategy(d: pd.DataFrame, thresholds=(0.025, 0.05, 0.10), half_spread: float = 0.005, fee_rate: float = 0.05,
             by_gap: bool = False) -> pd.DataFrame:
    """决策时点按模型价下注：模型概率 − 成本 ≥ 门槛就买。
    吃单成本 = 历史价 + 半个价差 + 手续费；“按中间价、不付费”是挂单的上限。"""
    out = []
    base = d.dropna(subset=["p_model", "pm_dec"]).copy()
    for mode, hs, fr in (("吃单", half_spread, fee_rate), ("中间价不付费", 0.0, 0.0)):
        x = base.copy()
        x["entry"] = (x["pm_dec"] + hs).clip(0.01, 0.99)
        x["cost"] = x["entry"] + x["entry"].map(lambda p: taker_fee_per_share(p, fr))
        x["edge"] = x["p_model"] - x["cost"]
        x["gap"] = (x["p_model"] - x["book_dec"]).map(lambda v: gap_bucket(v) if pd.notna(v) else "无参考")
        keys = ["league", "gap"] if by_gap else ["league"]
        for th in thresholds:
            b = x[x["edge"] >= th]
            for k, g in b.groupby(keys):
                k = k if isinstance(k, tuple) else (k,)
                roi = (g["y"] - g["cost"]) / g["cost"]
                clv_pm = (g["pm_close"] - g["cost"]) / g["cost"]
                clv_bk = (g["book_close"] - g["cost"]) / g["cost"]
                cl = pd.to_datetime(g["kickoff_utc"], utc=True).dt.date
                lo, hi = _cluster_ci(roi, cl)
                clo, chi = _cluster_ci(clv_pm, cl)
                row = {"league": k[0], "mode": mode, "threshold": th, "bets": len(g), "games": g["match_key"].nunique(),
                       "hit_rate": g["y"].mean(), "avg_cost": g["cost"].mean(), "avg_model_p": g["p_model"].mean(),
                       "avg_book_dec": g["book_dec"].mean(), "roi": roi.mean(), "roi_lo": lo, "roi_hi": hi,
                       "clv_pm": clv_pm.mean(), "clv_pm_lo": clo, "clv_pm_hi": chi, "clv_book": clv_bk.mean()}
                if by_gap:
                    row["gap"] = k[1]
                out.append(row)
    return pd.DataFrame(out)


def run(ctx, out_dir: Path | None = None) -> dict:
    out_dir = Path(out_dir or (ctx.cfg.data_dir / "research" / "model_vs_pm"))
    out_dir.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(ctx.cfg.data_dir / "research" / "e1" / "panel.csv")
    reports = Path(ctx.cfg.root) / "reports"
    backtests = {}
    for lg in ("EPL", "ELC"):
        files = sorted(reports.glob(f"backtest_{lg}_*.csv"))
        if files:
            backtests[lg] = pd.read_csv(files[-1])
    d = join_model(panel, backtests)
    d.to_csv(out_dir / "joined.csv", index=False)
    res = {"accuracy": pd.concat([accuracy(d, "dec"), accuracy(d, "close")], ignore_index=True),
           "information": pd.concat([information(d, "dec"), information(d, "close")], ignore_index=True),
           "strategy": strategy(d), "strategy_by_gap": strategy(d, thresholds=(0.025,), by_gap=True)}
    for k, v in res.items():
        v.to_csv(out_dir / f"{k}.csv", index=False)
    summary = {"rows": int(len(d)), "games": int(d["match_key"].nunique()) if len(d) else 0,
               "by_league": d.groupby("league")["match_key"].nunique().to_dict() if len(d) else {}}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"summary": summary, **res}
