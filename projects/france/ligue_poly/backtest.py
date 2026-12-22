"""滚动（walk-forward）回测：每周用开赛前的数据重新拟合，评估概率质量、与收盘价对比、模拟下注与 CLV。"""
from __future__ import annotations

import itertools
import logging
import math

import numpy as np
import pandas as pd

from .data.football_data import played
from .model.cards import RedCardParams, discipline_table, match_red_probs, red_card_mixture_matrix
from .model.dixon_coles import effective_goals, fit_dixon_coles, newcomer_priors, team_origins
from .model.market_blend import devig_power
from .model.markets import MarketPricer, score_matrix

log = logging.getLogger(__name__)


def _devig_row(row, cols):
    vals = [row.get(c) for c in cols]
    if any(v is None or pd.isna(v) or v <= 1 for v in vals):
        return [np.nan] * len(cols)
    return list(devig_power(vals))


def walk_forward(history: pd.DataFrame, league: str, start, end=None, xi: float = 0.0019, ridge: float = 3.0,
                 omega: float = 0.5, sot_weight: float = 0.3, refit_days: int = 7, window_days: int = 1100,
                 use_red: bool = True, red_params: RedCardParams | None = None, max_goals: int = 10) -> pd.DataFrame:
    hist = played(history)
    lg = hist[hist["league"] == league].copy().sort_values("date")
    if lg.empty:
        raise ValueError(f"no matches for {league}")
    xg_h = lg["hxg"] if "hxg" in lg and lg["hxg"].notna().any() else None
    xg_a = lg["axg"] if "axg" in lg and lg["axg"].notna().any() else None
    lg["heff"] = effective_goals(lg["hg"], xg_h, lg.get("hst"), omega, sot_weight)
    lg["aeff"] = effective_goals(lg["ag"], xg_a, lg.get("ast"), omega, sot_weight)
    start = pd.Timestamp(start)
    end = pd.Timestamp(end) if end is not None else lg["date"].max() + pd.Timedelta(days=1)
    priors = newcomer_priors(hist[hist["date"] < start])
    red_params = red_params or RedCardParams()
    rows, prev = [], None
    d = start
    while d <= end:
        nxt = d + pd.Timedelta(days=refit_days)
        test = lg[(lg["date"] >= d) & (lg["date"] < nxt)]
        if test.empty:
            d = nxt
            continue
        season = d.year if d.month >= 7 else d.year - 1
        origins = team_origins(hist[hist["date"] < nxt], league, season)
        pm = {t: priors.get((league, o), (0.0, 0.0)) for t, o in origins.items()}
        try:
            params = fit_dixon_coles(lg, d, league, xi=xi, ridge=ridge, window_days=window_days, prior_means=pm,
                                     init=prev, heff_col="heff", aeff_col="aeff")
        except ValueError as e:
            log.info("skip %s: %s", d.date(), e)
            d = nxt
            continue
        prev = params
        disc = discipline_table(lg, d, params=red_params) if use_red else ({}, 0.0, 0.0)
        for _, m in test.iterrows():
            lam, mu = params.expected_goals(m["home"], m["away"])
            if use_red and disc[0]:
                ph, pa = match_red_probs(m["home"], m["away"], disc[0], disc[1])
                P = red_card_mixture_matrix(lam, mu, params.rho, ph, pa, 1 - math.exp(-disc[1]), red_params, max_goals)
            else:
                P = score_matrix(lam, mu, params.rho, max_goals)
            pr = MarketPricer(P)
            row = {
                "date": m["date"], "season": m["season"], "home": m["home"], "away": m["away"],
                "hg": m["hg"], "ag": m["ag"], "lam": lam, "mu": mu,
                "p_h": pr.home_win, "p_d": pr.draw, "p_a": pr.away_win,
                "p_o25": pr.total_over(2.5), "p_btts": pr.btts_yes,
            }
            for prefix in ("open", "close"):
                ph_, pd_, pa_ = _devig_row(m, [f"{prefix}_h", f"{prefix}_d", f"{prefix}_a"])
                row.update({f"{prefix}_ph": ph_, f"{prefix}_pd": pd_, f"{prefix}_pa": pa_})
                po, _ = _devig_row(m, [f"{prefix}_o25", f"{prefix}_u25"])
                row[f"{prefix}_po25"] = po
                for c in ("h", "d", "a", "o25", "u25"):
                    row[f"{prefix}_{c}"] = m.get(f"{prefix}_{c}")
            line = m.get("ah_line_close")
            if pd.notna(line) and pd.notna(m.get("close_ahh")):
                row["ah_line"] = line
                row["ah_ev_home_close"] = pr.asian_handicap_ev("home", line, m["close_ahh"])
            rows.append(row)
        d = nxt
    return pd.DataFrame(rows)


def _logloss(p):
    return -np.log(np.clip(p, 1e-12, 1))


def evaluate(bt: pd.DataFrame) -> dict:
    """概率质量（模型 vs 开/收盘市场）、下注模拟与 CLV。"""
    if bt.empty:
        return {}
    res = {"n_matches": int(len(bt))}
    out = np.where(bt["hg"] > bt["ag"], 0, np.where(bt["hg"] == bt["ag"], 1, 2))
    onehot = np.eye(3)[out]

    def x12_metrics(ph, pd_, pa):
        P = np.vstack([ph, pd_, pa]).T
        ok = np.isfinite(P).all(axis=1)
        if not ok.any():
            return None
        Pn = P[ok] / P[ok].sum(axis=1, keepdims=True)
        ll = _logloss(Pn[np.arange(ok.sum()), out[ok]]).mean()
        cum_p, cum_o = np.cumsum(Pn, axis=1)[:, :2], np.cumsum(onehot[ok], axis=1)[:, :2]
        rps = (((cum_p - cum_o) ** 2).sum(axis=1) / 2).mean()
        return {"logloss": round(float(ll), 4), "rps": round(float(rps), 4), "n": int(ok.sum())}

    common = bt[["close_ph", "close_pd", "close_pa"]].notna().all(axis=1).to_numpy()
    res["1x2_model"] = x12_metrics(bt["p_h"], bt["p_d"], bt["p_a"])
    if common.any():
        sub = bt[common]
        o_sub = out[common]
        # 在有收盘价的同一批比赛上比较
        P_m = sub[["p_h", "p_d", "p_a"]].to_numpy()
        P_c = sub[["close_ph", "close_pd", "close_pa"]].to_numpy()
        res["1x2_compare"] = {
            "model_logloss": round(float(_logloss(P_m[np.arange(len(o_sub)), o_sub]).mean()), 4),
            "close_logloss": round(float(_logloss(P_c[np.arange(len(o_sub)), o_sub]).mean()), 4),
            "n": int(len(sub)),
        }
        P_o = sub[["open_ph", "open_pd", "open_pa"]].to_numpy()
        okp = np.isfinite(P_o).all(axis=1)
        if okp.any():
            res["1x2_compare"]["open_logloss"] = round(float(_logloss(P_o[okp][np.arange(okp.sum()), o_sub[okp]]).mean()), 4)
            # 几何融合：p ∝ p_model^w · p_open^(1-w)，找最佳 w
            best = None
            for w in np.linspace(0, 1, 21):
                Pb = (P_m[okp] ** w) * (P_o[okp] ** (1 - w))
                Pb /= Pb.sum(axis=1, keepdims=True)
                ll = _logloss(Pb[np.arange(okp.sum()), o_sub[okp]]).mean()
                if best is None or ll < best[1]:
                    best = (float(w), float(ll))
            res["blend_with_open"] = {"best_w_model": round(best[0], 2), "logloss": round(best[1], 4)}

    over = (bt["hg"] + bt["ag"] > 2.5).to_numpy()
    p = bt["p_o25"].to_numpy()
    res["ou25_model"] = {"logloss": round(float(_logloss(np.where(over, p, 1 - p)).mean()), 4),
                         "brier": round(float(((p - over) ** 2).mean()), 4)}
    pc = bt["close_po25"].to_numpy(dtype=float)
    okc = np.isfinite(pc)
    if okc.any():
        res["ou25_compare"] = {
            "model_logloss": round(float(_logloss(np.where(over[okc], p[okc], 1 - p[okc])).mean()), 4),
            "close_logloss": round(float(_logloss(np.where(over[okc], pc[okc], 1 - pc[okc])).mean()), 4),
            "n": int(okc.sum()),
        }
    btts = ((bt["hg"] > 0) & (bt["ag"] > 0)).to_numpy()
    pb = bt["p_btts"].to_numpy()
    res["btts_model"] = {"logloss": round(float(_logloss(np.where(btts, pb, 1 - pb)).mean()), 4),
                         "brier": round(float(((pb - btts) ** 2).mean()), 4),
                         "calibration": calibration_table(pb, btts)}
    res["draw_rate"] = {"predicted": round(float(bt["p_d"].mean()), 4), "actual": round(float((out == 1).mean()), 4)}
    res["betting_1x2_open"] = simulate_bets(bt, out)
    return res


def calibration_table(p: np.ndarray, y: np.ndarray, bins=(0, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0)) -> list:
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum() >= 10:
            rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()), "pred": round(float(p[m].mean()), 3),
                         "actual": round(float(y[m].mean()), 3)})
    return rows


def simulate_bets(bt: pd.DataFrame, outcome: np.ndarray, min_ev: float = 0.05, max_odds: float = 6.0) -> dict:
    """以开盘价下注（每注 1 单位），统计 ROI 与 CLV（开盘价相对收盘去水公平价的优势）。"""
    pnl, clv, n = [], [], 0
    for k, (_, r) in enumerate(bt.iterrows()):
        for idx, (pc, oc, cc) in enumerate((("p_h", "open_h", "close_ph"), ("p_d", "open_d", "close_pd"),
                                            ("p_a", "open_a", "close_pa"))):
            o = r.get(oc)
            if o is None or pd.isna(o) or o > max_odds:
                continue
            ev = r[pc] * o - 1
            if ev < min_ev:
                continue
            n += 1
            pnl.append(o - 1 if outcome[k] == idx else -1.0)
            fair_close = r.get(cc)
            if fair_close is not None and pd.notna(fair_close) and fair_close > 0:
                clv.append(o * fair_close - 1)
    if n == 0:
        return {"bets": 0}
    return {"bets": n, "roi": round(float(np.mean(pnl)), 4),
            "clv_mean": round(float(np.mean(clv)), 4) if clv else None,
            "clv_positive_share": round(float(np.mean(np.array(clv) > 0)), 3) if clv else None}


def grid_search(history: pd.DataFrame, league: str, start, end=None, xis=(0.0012, 0.0019, 0.003),
                ridges=(1.0, 3.0, 8.0), omegas=(0.0, 0.5), use_red=(True,)) -> pd.DataFrame:
    rows = []
    for xi, ridge, omega, red in itertools.product(xis, ridges, omegas, use_red):
        bt = walk_forward(history, league, start, end, xi=xi, ridge=ridge, omega=omega, use_red=red)
        ev = evaluate(bt)
        rows.append({"xi": xi, "half_life_days": round(math.log(2) / xi), "ridge": ridge, "omega": omega,
                     "red_mixture": red, "n": ev.get("n_matches"),
                     "1x2_logloss": (ev.get("1x2_model") or {}).get("logloss"),
                     "1x2_rps": (ev.get("1x2_model") or {}).get("rps"),
                     "ou25_logloss": ev["ou25_model"]["logloss"], "btts_logloss": ev["btts_model"]["logloss"]})
        log.info("grid %s", rows[-1])
    return pd.DataFrame(rows).sort_values("1x2_logloss").reset_index(drop=True)
