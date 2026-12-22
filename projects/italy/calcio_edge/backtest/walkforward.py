"""滚动（walk-forward）回测：每隔 refit_every_days 用“当时之前”的数据重拟合，预测接下来的比赛。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..model.dixon_coles import fit_dixon_coles
from ..model.markets import Market, fair_value, one_x_two
from ..model.scoreline import score_matrix
from .metrics import log_loss, outcome_index, rps


def walk_forward(
    df: pd.DataFrame,
    start_date: str | pd.Timestamp,
    refit_every_days: int = 7,
    fit_kwargs: dict | None = None,
) -> pd.DataFrame:
    fit_kwargs = fit_kwargs or {}
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    d = d.sort_values("date")
    start = pd.Timestamp(start_date)
    test = d[d["date"] >= start]
    rows = []
    cursor = start
    while cursor <= test["date"].max():
        window_end = cursor + pd.Timedelta(days=refit_every_days)
        batch = test[(test["date"] >= cursor) & (test["date"] < window_end)]
        if not batch.empty:
            model = fit_dixon_coles(d, ref_date=cursor, **fit_kwargs)
            for r in batch.itertuples(index=False):
                lam, mu = model.rates(r.home, r.away, getattr(r, "league", None))
                P = score_matrix(lam, mu, model.league_rho(getattr(r, "league", None)), max_goals=10)
                ph, pdr, pa = one_x_two(P)
                rows.append(
                    {
                        "date": r.date, "home": r.home, "away": r.away, "hg": r.hg, "ag": r.ag,
                        "lam": lam, "mu": mu, "p_home": ph, "p_draw": pdr, "p_away": pa,
                        "p_over25": fair_value(P, Market("total", 2.5)),
                        "p_btts": fair_value(P, Market("btts")),
                    }
                )
        cursor = window_end
    return pd.DataFrame(rows)


def summarize(pred: pd.DataFrame) -> dict:
    y = outcome_index(pred.hg, pred.ag)
    probs = pred[["p_home", "p_draw", "p_away"]].to_numpy()
    over = (pred.hg + pred.ag > 2.5).astype(float).to_numpy()
    btts = ((pred.hg > 0) & (pred.ag > 0)).astype(float).to_numpy()
    return {
        "n": int(len(pred)),
        "rps_1x2": float(np.mean(rps(probs, y))),
        "logloss_1x2": float(np.mean(log_loss(probs, y))),
        "brier_over25": float(np.mean((pred.p_over25 - over) ** 2)),
        "brier_btts": float(np.mean((pred.p_btts - btts) ** 2)),
    }
