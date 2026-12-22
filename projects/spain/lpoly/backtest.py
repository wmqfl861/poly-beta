"""滚动前推回测：只用比赛日之前的数据拟合，预测当天比赛，与去水收盘赔率比较。

指标：胜平负 RPS / 对数损失 / Brier，大小 2.5 与双进的对数损失，可靠性表，
以及“按开盘价下注、看收盘价是否向我们移动”的 CLV 模拟。
"""
from __future__ import annotations

import itertools
import re
import logging

import numpy as np
import pandas as pd

from .model.dixon_coles import fit_dc, newcomer_type
from .model.market_ratings import build_final_model, fit_market_ratings
from .model.market_implied import devig
from .model.score_matrix import score_matrices
from .model.shot_models import fit_own_model
from .model.spain import rolling_tilt
from .model.markets import prob_1x2, prob_btts, prob_total_over

log = logging.getLogger(__name__)


def season_of(ts: pd.Timestamp) -> int:
    return ts.year if ts.month >= 7 else ts.year - 1


def walk_forward(results: pd.DataFrame, div: str, start, end, mcfg: dict, members: dict | None = None,
                 newcomer_priors: dict | None = None, refit_days: int = 7, max_goals: int = 10) -> pd.DataFrame:
    """滚动回测。mcfg.spain.btts_shape 打开时，比分形状参数 θ 也按月滚动估计（只用更早的样本外预测），
    为此会从 start 往前多跑 window_days 天，返回时只保留 start 之后的比赛。"""
    sh = ((mcfg.get("spain") or {}).get("btts_shape") or {})
    if sh.get("enabled"):
        ext = pd.Timestamp(start) - pd.Timedelta(days=float(sh.get("window_days", 1100)))
        base = _walk_forward(results, div, ext, end, mcfg, members, newcomer_priors, refit_days, max_goals)
        if base.empty:
            return base
        base = base.assign(div=div)
        base["btts_tilt"] = rolling_tilt(base, sh.get("half_life_days", 365), sh.get("window_days", 1100),
                                         sh.get("ridge", 0.5), sh.get("min_matches", 300))
        M = score_matrices(base["lh"], base["la"], base["rho"], base["draw_infl"], max_goals, base["btts_tilt"])
        i, j = np.indices(M.shape[1:])
        base["p_home"] = (M * (i > j)).sum((1, 2))
        base["p_draw"] = (M * (i == j)).sum((1, 2))
        base["p_away"] = (M * (i < j)).sum((1, 2))
        base["p_over25"] = (M * (i + j > 2.5)).sum((1, 2))
        base["p_btts"] = (M * ((i > 0) & (j > 0))).sum((1, 2))
        return base[base["date"] >= pd.Timestamp(start)].drop(columns=["div"]).reset_index(drop=True)
    return _walk_forward(results, div, start, end, mcfg, members, newcomer_priors, refit_days, max_goals)


def _walk_forward(results: pd.DataFrame, div: str, start, end, mcfg: dict, members: dict | None = None,
                  newcomer_priors: dict | None = None, refit_days: int = 7, max_goals: int = 10) -> pd.DataFrame:
    d = results[results["div"] == div].sort_values("date")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    test = d[(d["date"] >= start) & (d["date"] < end)].dropna(subset=["hg", "ag"])
    rows, model, next_refit = [], None, None
    for date, grp in test.groupby("date"):
        if model is None or date >= next_refit:
            priors = {}
            if members is not None and newcomer_priors:
                s = season_of(date)
                for t in set(grp["home"]) | set(grp["away"]) | set(d[d["season"] == s]["home"]):
                    typ = newcomer_type(t, s, div, members)
                    if typ:
                        p = newcomer_priors.get(typ, newcomer_priors["unknown"])
                        priors[t] = (p["att"], p["def"])
            try:
                model = fit_dc(d, date, div, half_life_days=mcfg["half_life_days"], ridge=mcfg["ridge"],
                               xg_blend=mcfg["xg_blend"] if div == "SP1" else 0.0, priors=priors,
                               fit_rho=mcfg.get("fit_rho", True),
                               fit_draw=bool(mcfg.get("draw_inflation", {}).get(div, False)),
                               window_days=mcfg.get("window_days", 1100))
            except ValueError:
                continue
            model = fit_own_model(d, date, div, model, mcfg.get("shot_models"), priors=priors,
                                  window_days=mcfg.get("window_days", 1100))
            mrc = mcfg.get("market_ratings", {})
            if mrc.get("enabled", False) and "imp_lh" in d:      # 和生产一样：以市场评分为主
                mk = fit_market_ratings(d, date, div, half_life_days=mrc.get("half_life_days", 20),
                                        ridge=mrc.get("ridge", 0.03), window_days=mrc.get("window_days", 500),
                                        priors=priors)
                model = build_final_model(model, mk, mrc)
            next_refit = date + pd.Timedelta(days=refit_days)
        for _, r in grp.iterrows():
            lh, la = model.lambdas(r["home"], r["away"])
            M = model.matrix(r["home"], r["away"], max_goals, lh, la)
            h, dr, a = prob_1x2(M)
            rows.append({"date": date, "home": r["home"], "away": r["away"], "hg": r["hg"], "ag": r["ag"],
                         "lh": lh, "la": la, "rho": model.rho, "draw_infl": model.draw_infl,
                         "btts_tilt": getattr(model, "btts_tilt", 0.0),
                         "p_home": h, "p_draw": dr, "p_away": a, "p_over25": prob_total_over(M, 2.5),
                         "p_btts": prob_btts(M),
                         **{k: r.get(k) for k in ("odds_h", "odds_d", "odds_a", "odds_h_open", "odds_d_open",
                                                  "odds_a_open", "odds_max_h", "odds_max_d", "odds_max_a",
                                                  "odds_o25", "odds_u25")}})
    return pd.DataFrame(rows)


def _market_probs(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    out = np.full((len(df), len(cols)), np.nan)
    for i, row in enumerate(df[cols].to_numpy(dtype=float)):
        if np.all(np.isfinite(row)) and np.all(row > 1):
            out[i] = devig(row)
    return out


def evaluate(preds: pd.DataFrame) -> dict:
    if preds.empty:
        return {}
    res = np.select([preds["hg"] > preds["ag"], preds["hg"] == preds["ag"]], [0, 1], 2)
    O = np.eye(3)[res]
    P = preds[["p_home", "p_draw", "p_away"]].to_numpy()
    Q = _market_probs(preds, ["odds_h", "odds_d", "odds_a"])

    def metrics(P, O):
        ok = np.all(np.isfinite(P), axis=1)
        P, O_ = P[ok], O[ok]
        eps = 1e-12
        ll = float(-np.log(np.clip((P * O_).sum(1), eps, 1)).mean())
        cp, co = np.cumsum(P, 1)[:, :2], np.cumsum(O_, 1)[:, :2]
        rps = float((((cp - co) ** 2).sum(1) / 2).mean())
        brier = float(((P - O_) ** 2).sum(1).mean())
        return {"n": int(ok.sum()), "logloss": round(ll, 4), "rps": round(rps, 4), "brier": round(brier, 4)}

    out = {"1x2_model": metrics(P, O)}
    both = np.all(np.isfinite(Q), axis=1)
    if both.any():
        out["1x2_model_same_games"] = metrics(P[both], O[both])
        out["1x2_market_close"] = metrics(Q[both], O[both])
    over = (preds["hg"] + preds["ag"] > 2.5).to_numpy().astype(float)
    po = preds["p_over25"].to_numpy()
    out["ou25_model_logloss"] = round(float(-np.mean(over * np.log(po) + (1 - over) * np.log(1 - po))), 4)
    Qo = _market_probs(preds, ["odds_o25", "odds_u25"])
    okq = np.isfinite(Qo[:, 0])
    if okq.any():
        qo = Qo[okq, 0]
        out["ou25_market_logloss_same_games"] = round(float(-np.mean(over[okq] * np.log(qo) + (1 - over[okq]) * np.log(1 - qo))), 4)
        out["ou25_model_logloss_same_games"] = round(float(-np.mean(over[okq] * np.log(po[okq]) + (1 - over[okq]) * np.log(1 - po[okq]))), 4)
    btts = ((preds["hg"] > 0) & (preds["ag"] > 0)).to_numpy().astype(float)
    pb = preds["p_btts"].to_numpy()
    out["btts_model_logloss"] = round(float(-np.mean(btts * np.log(pb) + (1 - btts) * np.log(1 - pb))), 4)
    out["btts_base_rate"] = round(float(btts.mean()), 3)
    out["calibration_home"] = reliability(preds["p_home"].to_numpy(), O[:, 0])
    return out


def reliability(p: np.ndarray, y: np.ndarray, bins=(0, .2, .35, .5, .65, .8, 1.0001)) -> list[dict]:
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum() >= 10:
            out.append({"bin": f"{lo:.2f}-{min(hi, 1):.2f}", "n": int(m.sum()),
                        "pred": round(float(p[m].mean()), 3), "obs": round(float(y[m].mean()), 3)})
    return out


def clv_simulation(preds: pd.DataFrame, min_ev: float = 0.04) -> dict:
    """按开盘赔率、模型 EV ≥ min_ev 时平注下注；记录收益与 CLV（开盘赔率 / 收盘赔率 − 1）。"""
    bets = []
    for _, r in preds.iterrows():
        res = 0 if r["hg"] > r["ag"] else 1 if r["hg"] == r["ag"] else 2
        for i, (p, oo, oc) in enumerate(zip((r["p_home"], r["p_draw"], r["p_away"]),
                                             (r.get("odds_h_open"), r.get("odds_d_open"), r.get("odds_a_open")),
                                             (r.get("odds_h"), r.get("odds_d"), r.get("odds_a")))):
            if not (oo and oc and np.isfinite(oo) and np.isfinite(oc)) or oo <= 1:
                continue
            if p * oo - 1 >= min_ev:
                bets.append({"pnl": (oo - 1) if res == i else -1.0, "clv": oo / oc - 1})
    if not bets:
        return {"n": 0}
    b = pd.DataFrame(bets)
    return {"n": len(b), "roi": round(float(b["pnl"].mean()), 4), "avg_clv": round(float(b["clv"].mean()), 4),
            "share_positive_clv": round(float((b["clv"] > 0).mean()), 3)}


def grid_search(results: pd.DataFrame, div: str, start, end, base_cfg: dict, members=None, priors=None,
                half_lives=None, ridges=None, xg_blends=(0.0, 0.4, 0.7),
                refit_days: int = 14) -> pd.DataFrame:
    """网格搜索。市场评分打开时搜索它的半衰期 / 收缩（基础评分以它为主）；关闭时搜索进球模型的参数。"""
    rows = []
    market_on = base_cfg.get("market_ratings", {}).get("enabled", False) and "imp_lh" in results
    half_lives = half_lives or ((10, 20, 30, 45) if market_on else (90, 150, 240, 360))
    ridges = ridges or ((0.01, 0.03, 0.1) if market_on else (0.5, 1.0, 2.0))
    blends = xg_blends if div == "SP1" and not market_on else (0.0,)
    for hl, rg, xb in itertools.product(half_lives, ridges, blends):
        if market_on:
            cfg = {**base_cfg, "market_ratings": {**base_cfg["market_ratings"], "half_life_days": hl, "ridge": rg}}
        else:
            cfg = {**base_cfg, "half_life_days": hl, "ridge": rg, "xg_blend": xb}
        pr = walk_forward(results, div, start, end, cfg, members, priors, refit_days)
        ev = evaluate(pr)
        if not ev:
            continue
        rows.append({"调的是": "市场评分" if market_on else "进球模型", "half_life": hl, "ridge": rg, "xg_blend": xb,
                     **{f"m_{k}": v for k, v in ev["1x2_model"].items()},
                     "收盘赔率_rps": (ev.get("1x2_market_close") or {}).get("rps"),
                     "ou25_ll": ev["ou25_model_logloss"], "btts_ll": ev["btts_model_logloss"]})
        log.info("half_life=%s ridge=%s xg=%s → RPS %.4f", hl, rg, xb, ev["1x2_model"]["rps"])
    return pd.DataFrame(rows).sort_values("m_rps")


def disagreement_study(preds: pd.DataFrame, threshold: float = 0.10) -> dict:
    """滚动前推的模型预测 vs 去水收盘赔率：模型比市场高出 threshold 以上的结果，事后谁更准？

    每个结果都有“是 / 否”两边（对应 Polymarket 的 YES / NO 代币），模型看好哪边就记哪边。
    收益按去水后的公平价算（不含博彩公司利润和 Polymarket 手续费），只用来比较“顺模型”和“反着来”哪边更好。
    """
    from .betting.review import gap_bucket, stats_table
    rows = []
    for _, r in preds.iterrows():
        if pd.isna(r["hg"]) or pd.isna(r["ag"]):
            continue
        res = 0 if r["hg"] > r["ag"] else 1 if r["hg"] == r["ag"] else 2
        items = []
        o3 = np.array([r.get("odds_h"), r.get("odds_d"), r.get("odds_a")], dtype=float)
        if np.all(np.isfinite(o3)) and np.all(o3 > 1):
            pm = devig(o3)
            for i, name in enumerate(("主胜", "平局", "客胜")):
                items.append((name, (r["p_home"], r["p_draw"], r["p_away"])[i], pm[i], int(res == i)))
        o2 = np.array([r.get("odds_o25"), r.get("odds_u25")], dtype=float)
        if np.all(np.isfinite(o2)) and np.all(o2 > 1):
            items.append(("大2.5球", r["p_over25"], devig(o2)[0], int(r["hg"] + r["ag"] > 2.5)))
        for name, q, p, y in items:
            for side, qs, ps, ys in (("是", q, p, y), ("否", 1 - q, 1 - p, 1 - y)):
                if qs - ps >= threshold and 0 < ps < 1:
                    rows.append({"market": f"{name}·{side}", "gap": qs - ps, "q": qs, "mid": ps, "result": ys,
                                 "date": r["date"], "match": f"{r['home']} vs {r['away']}"})
    if not rows:
        return {"n": 0, "matches": len(preds)}
    df = pd.DataFrame(rows)
    df["pnl_model"] = df["result"] / df["mid"] - 1
    df["pnl_reverse"] = (1 - df["result"]) / (1 - df["mid"]) - 1
    df["clv"] = np.nan
    df["差距"] = df["gap"].map(gap_bucket)
    return {"n": len(df), "matches": len(preds), "threshold": threshold,
            "tables": {"全部": stats_table(df), "按差距": stats_table(df, "差距"), "按盘口": stats_table(df, "market")},
            "rows": df}


# ---------------------------------------------------------------------------
# 价值回测：模型比市场高出一定幅度时下注，历史上到底赚不赚
# ---------------------------------------------------------------------------
def _ok_odds(o) -> bool:
    o = np.asarray(o, dtype=float)
    return bool(np.all(np.isfinite(o)) and np.all(o > 1))


def value_bucket(g: float) -> str:
    return ("2.5–5 点" if g < 0.05 else "5–10 点" if g < 0.10 else "10–15 点" if g < 0.15 else "15 点以上")


def value_rows(preds: pd.DataFrame) -> pd.DataFrame:
    """每场每个结果一行：模型概率、去水收盘/开盘概率、实际赔率、是否命中。"""
    rows = []
    for r in preds.to_dict("records"):
        if pd.isna(r["hg"]) or pd.isna(r["ag"]):
            continue
        res = 0 if r["hg"] > r["ag"] else 1 if r["hg"] == r["ag"] else 2
        base = {"date": r["date"], "match": f"{r['home']} vs {r['away']}"}
        oc = [r.get("odds_h"), r.get("odds_d"), r.get("odds_a")]
        oo = [r.get("odds_h_open"), r.get("odds_d_open"), r.get("odds_a_open")]
        om = [r.get("odds_max_h"), r.get("odds_max_d"), r.get("odds_max_a")]
        if _ok_odds(oc):
            pc = devig(oc)
            po = devig(oo) if _ok_odds(oo) else [np.nan] * 3
            for i, name in enumerate(("主胜", "平局", "客胜")):
                rows.append({**base, "market": "胜平负", "label": name, "q": (r["p_home"], r["p_draw"], r["p_away"])[i],
                             "p_close": pc[i], "odds_close": float(oc[i]), "p_open": po[i],
                             "odds_open": float(oo[i]) if _ok_odds(oo) else np.nan,
                             "odds_max": float(om[i]) if _ok_odds(om) else np.nan, "y": int(res == i)})
        o2 = [r.get("odds_o25"), r.get("odds_u25")]
        if _ok_odds(o2):
            p2 = devig(o2)
            over = int(r["hg"] + r["ag"] > 2.5)
            for i, (name, q, y) in enumerate((("大2.5", r["p_over25"], over), ("小2.5", 1 - r["p_over25"], 1 - over))):
                rows.append({**base, "market": "大小2.5", "label": name, "q": q, "p_close": p2[i],
                             "odds_close": float(o2[i]), "p_open": np.nan, "odds_open": np.nan, "odds_max": np.nan,
                             "y": y})
    return pd.DataFrame(rows)


def _roi(pnl: pd.Series) -> str:
    pnl = pnl.dropna()
    if pnl.empty:
        return "—"
    se = float(pnl.std(ddof=1) / np.sqrt(len(pnl))) if len(pnl) > 1 else float("nan")
    return f"{pnl.mean():+.1%}±{1.96 * se:.1%}" if np.isfinite(se) else f"{pnl.mean():+.1%}"


def value_table(b: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    if b.empty:
        return pd.DataFrame()
    groups = [("全部", b)] if by is None else list(b.groupby(by, observed=True, sort=True))
    rows = []
    for name, g in groups:
        n = len(g)
        p = float(g["p_close"].mean())
        hit = float(g["y"].mean())
        se = float(np.sqrt(max(p * (1 - p), 1e-9) / n))
        rows.append({"分组": name, "笔数": n, "模型平均": f"{g['q'].mean():.0%}", "收盘公平概率": f"{p:.0%}",
                     "实际命中": f"{hit:.0%}", "命中-收盘": f"{(hit - p) * 100:+.1f}±{1.96 * se * 100:.1f}",
                     "收益(Pinnacle收盘价)": _roi(g["pnl_close"]), "收益(去水公平价)": _roi(g["pnl_fair"]),
                     "收益(市场最高价)": _roi(g["pnl_max"]) if g["pnl_max"].notna().any() else "—"})
    return pd.DataFrame(rows)


def value_study(preds: pd.DataFrame, min_gap: float = 0.025, min_ev: float = 0.04,
                prob_range: tuple[float, float] = (0.0, 1.0)) -> dict:
    """和生产一样的门槛：模型概率比去水收盘概率高 min_gap 以上、按实际赔率期望收益 ≥ min_ev 才下（平注 1 单位）。

    收盘价下注是最难的考法：收盘价是市场信息最全的时候。另给“按开盘价下注”的结果和 CLV
    （开盘赔率 / 收盘赔率 − 1，正数 = 下注后市场往我们这边移动，说明模型看到了市场后来才认的东西）。
    """
    df = value_rows(preds)
    if df.empty:
        return {"n_rows": 0}
    df["gap"] = df["q"] - df["p_close"]
    lo, hi = prob_range
    df = df[(df["q"] >= lo - 1e-9) & (df["q"] <= hi + 1e-9)]
    b = df[(df["gap"] >= min_gap) & (df["q"] * df["odds_close"] - 1 >= min_ev)].copy()
    b["pnl_close"] = np.where(b["y"] == 1, b["odds_close"] - 1, -1.0)
    b["pnl_fair"] = np.where(b["y"] == 1, 1 / b["p_close"] - 1, -1.0)
    b["pnl_max"] = np.where(b["odds_max"].notna(), np.where(b["y"] == 1, b["odds_max"] - 1, -1.0), np.nan)
    b["差距"] = pd.Categorical(b["gap"].map(value_bucket),
                             ["2.5–5 点", "5–10 点", "10–15 点", "15 点以上"], ordered=True)
    b["盘口"] = b["label"]
    out = {"n_rows": len(df), "n_bets": len(b), "bets": b,
           "tables": {"全部": value_table(b), "按差距": value_table(b, "差距"), "按盘口": value_table(b, "盘口")}}
    # 开盘价下注 + CLV（只有胜平负有开盘赔率）
    o = df[df["odds_open"].notna() & df["p_open"].notna()].copy()
    o["gap_open"] = o["q"] - o["p_open"]
    o = o[(o["gap_open"] >= min_gap) & (o["q"] * o["odds_open"] - 1 >= min_ev)].copy()
    if not o.empty:
        o["pnl_open"] = np.where(o["y"] == 1, o["odds_open"] - 1, -1.0)
        o["clv"] = o["odds_open"] / o["odds_close"] - 1
        o["move"] = o["p_close"] - o["p_open"]
        out["open"] = {"笔数": len(o), "收益(开盘价)": _roi(o["pnl_open"]),
                       "平均CLV": f"{o['clv'].mean():+.1%}", "CLV为正的比例": f"{(o['clv'] > 0).mean():.0%}",
                       "市场概率朝模型移动": f"{o['move'].mean() * 100:+.2f} 点"}
    return out


# ---------------------------------------------------------------------------
# 用 Polymarket 真实历史价格检验：模型按下注规则下单，赚不赚
# ---------------------------------------------------------------------------
def _logit(x):
    x = np.clip(np.asarray(x, dtype=float), 0.01, 0.99)
    return np.log(x / (1 - x))


def _fit_logit(y, cols):
    """y ~ a + Σ b·col 的逻辑回归，返回 (系数, 标准误, 平均对数损失)。"""
    from scipy.optimize import minimize
    X = np.column_stack([np.ones(len(y))] + list(cols))

    def nll(b):
        z = X @ b
        return float(np.sum(np.logaddexp(0, z) - y * z))

    r = minimize(nll, np.r_[0.0, np.ones(len(cols))], method="BFGS")
    se = np.sqrt(np.clip(np.diag(r.hess_inv), 0, None))
    return r.x, se, r.fun / len(y)


def polymarket_study(hist: pd.DataFrame, preds: pd.DataFrame, min_gap: float = 0.025, min_ev: float = 0.04,
                     prob_range: tuple[float, float] = (0.0, 1.0), taker_extra: float = 0.01,
                     fee_rate: float = 0.05, sides: str = "both") -> dict:
    """hist：history.update_history 的结果；preds：walk_forward 结果（加 div 列，含 lh、la、rho、draw_infl、hg、ag）。

    对每个盘口、每个下单时点（开球前 24/3/1 小时的成交价 p），两边（是 / 否）都看：模型概率在 prob_range 内、
    比价格高 min_gap 以上、按价格期望收益 ≥ min_ev 就记 1 注。收益按两种成交算：挂单在 p 成交（乐观，无手续费），
    吃单在 p + taker_extra 成交并付吃单费（保守）。另做“模型相对价格有没有额外信息”的逻辑回归。
    """
    import json as _json

    from .model.markets import Outcome
    from .model.score_matrix import score_matrix
    if hist.empty or preds.empty:
        return {"n_markets": 0}
    H = hist.copy()
    H["d"] = pd.to_datetime(H["kickoff"]).dt.tz_convert("Europe/Madrid").dt.tz_localize(None).dt.normalize()
    cols = ["div", "date", "home", "away", "lh", "la", "rho", "draw_infl", "btts_tilt", "hg", "ag"]
    P = preds[[c for c in cols if c in preds]].copy()
    if "rho" not in P:
        P["rho"], P["draw_infl"] = -0.05, 0.0
    if "btts_tilt" not in P:
        P["btts_tilt"] = 0.0
    X = pd.concat([H.assign(date=H["d"] + pd.Timedelta(days=s)).merge(P, on=["div", "date", "home", "away"])
                   for s in (0, -1, 1)]).drop_duplicates("token")
    X = X.dropna(subset=["hg", "ag", "lh", "la"])
    if X.empty:
        return {"n_markets": 0}
    q, y = [], []
    for r in X.itertuples():
        o = Outcome.from_dict(_json.loads(r.outcome))
        q.append(float(o.prob(score_matrix(r.lh, r.la, r.rho, r.draw_infl, 10, r.btts_tilt))))
        M0 = np.zeros((11, 11))
        M0[min(int(r.hg), 10), min(int(r.ag), 10)] = 1.0
        y.append(int(o.prob(M0) > 0.5))
    X["q"], X["y"] = q, y
    lo, hi = prob_range
    bets = []
    hcols = sorted([c for c in X if re.fullmatch(r"p_\d+h", c)], key=lambda c: -int(c[2:-1]))
    for col in hcols:
        for r in X.dropna(subset=[col]).itertuples():
            p = getattr(r, col)
            for side, qs, ps, ys in (("是", r.q, p, r.y), ("否", 1 - r.q, 1 - p, 1 - r.y)):
                if sides == "first" and side == "否":
                    continue
                if not (0.05 <= ps <= 0.95 and lo - 1e-9 <= qs <= hi + 1e-9):
                    continue
                if qs - ps < min_gap or qs / ps - 1 < min_ev:
                    continue
                pt = min(ps + taker_extra, 0.99)
                eff = pt + fee_rate * pt * (1 - pt)
                bets.append({"下单": f"开球前{col[2:-1]}小时", "联赛": r.div, "盘口": r.family,
                             "盘口线": (f"{abs(r.line):g}" if getattr(r, "line", None) is not None and pd.notna(r.line) else "—"),
                             "q": qs, "p": ps, "y": ys,
                             "gap": qs - ps, "pnl_maker": (1 / ps - 1) if ys else -1.0,
                             "pnl_taker": (1 / eff - 1) if ys else -1.0})
    B = pd.DataFrame(bets)

    def table(df, by):
        rows = []
        for k, g in df.groupby(by, observed=True, sort=False):
            n, p, hit = len(g), g["p"].mean(), g["y"].mean()
            se = np.sqrt(p * (1 - p) / n)
            sd = g["pnl_maker"].std() / np.sqrt(n) if n > 1 else np.nan
            key = k if isinstance(k, tuple) else (k,)
            rows.append({**dict(zip(by, key)), "笔数": n, "模型平均": f"{g['q'].mean():.0%}", "买入价平均": f"{p:.0%}",
                         "实际命中": f"{hit:.0%}", "命中-价格": f"{(hit - p) * 100:+.1f}±{196 * se:.1f}",
                         "收益(挂单成交)": f"{g['pnl_maker'].mean():+.1%}±{1.96 * sd:.1%}",
                         "收益(吃单)": f"{g['pnl_taker'].mean():+.1%}"})
        return pd.DataFrame(rows)

    tables = {}
    if not B.empty:
        B["差距"] = pd.cut(B["gap"], [0, 0.05, 0.10, 0.15, 1], labels=["2.5–5 点", "5–10 点", "10–15 点", "15 点以上"])
        mid = hcols[len(hcols) // 2].replace("p_", "开球前").replace("h", "小时")
        tables = {"按下单时间": table(B, ["下单"]), "按下单时间和联赛": table(B, ["下单", "联赛"]),
                  f"{mid}，按盘口": table(B[B["下单"] == mid], ["盘口"]),
                  f"{mid}，按差距": table(B[B["下单"] == mid], ["差距"])}
        if "line" in X:
            tables["按盘口线"] = table(B[B["下单"] == "开球前24小时"], ["盘口", "盘口线"])
    info = []
    for col in hcols:
        D = X.dropna(subset=[col])
        D = D[(D[col] > 0.02) & (D[col] < 0.98)]
        if len(D) < 50:
            continue
        lp, lq, yy = _logit(D[col]), _logit(D["q"]), D["y"].to_numpy()
        b, se, ll_both = _fit_logit(yy, [lp, lq])
        _, _, ll_p = _fit_logit(yy, [lp])
        _, _, ll_q = _fit_logit(yy, [lq])
        info.append({"下单": f"开球前{col[2:-1]}小时", "盘口数": len(D), "价格系数": f"{b[1]:.2f}±{1.96 * se[1]:.2f}",
                     "模型系数": f"{b[2]:+.2f}±{1.96 * se[2]:.2f}", "对数损失(只用价格)": round(ll_p, 4),
                     "对数损失(只用模型)": round(ll_q, 4), "对数损失(两者合用)": round(ll_both, 4)})
    last = hcols[-1]
    D = X.dropna(subset=[last])
    cal = D.groupby(pd.cut(D[last], [0, .1, .2, .35, .5, .65, .8, .9, 1]), observed=True).agg(
        盘口数=("y", "size"), 价格=(last, "mean"), 实际=("y", "mean"), 模型=("q", "mean")).round(3)
    return {"n_markets": len(X), "n_games": X["slug"].nunique(), "bets": B, "tables": tables,
            "info": pd.DataFrame(info), "calibration": cal, "first": X["kickoff"].min(), "last": X["kickoff"].max()}
