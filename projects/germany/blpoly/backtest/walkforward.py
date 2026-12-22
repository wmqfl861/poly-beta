"""滚动回测：每 refit_days 天只用此前数据重拟合，预测下一窗口。

三种市场概率（都已去水）：
- pre_*：赛前赔率（football-data.co.uk 在赛前 1–3 天采集），下注时可见 → 融合用它，避免用到未来信息；
- mkt_*：收盘赔率 → 只用来评估（最强基准）和算 CLV；
- 模拟下注价格用赛前 Pinnacle 赔率（px_*），近似 Polymarket 上贴近锐利盘的价格。
赔率列优先 Pinnacle（PS*/PSC*）；football-data.co.uk 从 2025/26 赛季中段起不再提供 Pinnacle，
之后退用市场平均（Avg*/AvgC*），再退用 Bet365。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..model.dixon_coles import fit_dixon_coles, priors_for_new_teams
from ..model.ensemble import blend_lambdas
from ..model.market_implied import devig_power, implied_lambdas
from ..model.markets import MarketSpec, one_x_two, price
from ..model.score_matrix import score_matrix

OVER25 = MarketSpec("total_over", 2.5)
BTTS = MarketSpec("btts_yes")
CLOSE_1X2 = [("PSCH", "PSCD", "PSCA"), ("AvgCH", "AvgCD", "AvgCA"), ("B365CH", "B365CD", "B365CA")]
CLOSE_OU = [("PC>2.5", "PC<2.5"), ("AvgC>2.5", "AvgC<2.5"), ("B365C>2.5", "B365C<2.5")]
PRE_1X2 = [("PSH", "PSD", "PSA"), ("AvgH", "AvgD", "AvgA"), ("B365H", "B365D", "B365A")]
PRE_OU = [("P>2.5", "P<2.5"), ("Avg>2.5", "Avg<2.5"), ("B365>2.5", "B365<2.5")]


def rps(probs, outcome: int) -> float:
    p = np.cumsum(probs)[:-1]
    o = np.cumsum(np.eye(len(probs))[outcome])[:-1]
    return float(((p - o) ** 2).sum() / (len(probs) - 1))


def _probs(m: np.ndarray) -> dict:
    h, d, a = one_x_two(m)
    return {"h": h, "d": d, "a": a, "over25": price(m, OVER25)["p_win"], "btts": price(m, BTTS)["p_win"]}


def _season_of(d: pd.Timestamp) -> int:
    return d.year if d.month >= 7 else d.year - 1


def _first_available(h: pd.DataFrame, sets: list[tuple[str, ...]]) -> tuple[np.ndarray, np.ndarray]:
    out = np.full((len(h), len(sets[0])), np.nan)
    src = np.array([""] * len(h), dtype=object)
    for cols in sets:
        if not all(c in h.columns for c in cols):
            continue
        vals = h[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        mask = np.isnan(out).any(axis=1) & ~np.isnan(vals).any(axis=1) & (vals > 1).all(axis=1)
        out[mask] = vals[mask]
        src[mask] = cols[0]
    return out, src


def prepare_odds_columns(hist: pd.DataFrame) -> pd.DataFrame:
    """生成统一赔率列：收盘 close_h/d/a/over/under（来源 close_src）与赛前 pre_h/d/a/over/under（来源 pre_src）。"""
    h = hist.copy()
    for tag, s1, s2 in (("close", CLOSE_1X2, CLOSE_OU), ("pre", PRE_1X2, PRE_OU)):
        v, src = _first_available(h, s1)
        h[f"{tag}_h"], h[f"{tag}_d"], h[f"{tag}_a"], h[f"{tag}_src"] = v[:, 0], v[:, 1], v[:, 2], src
        v, _ = _first_available(h, s2)
        h[f"{tag}_over"], h[f"{tag}_under"] = v[:, 0], v[:, 1]
    return h


def _devig(r, tag: str) -> dict:
    """某行 tag（close/pre）赔率去水后的概率；缺数据时返回空。"""
    x = [getattr(r, f"{tag}_{k}") for k in ("h", "d", "a")]
    if not np.isfinite(x).all():
        return {}
    ph, pdr, pa = devig_power(x)
    out = {"h": ph, "d": pdr, "a": pa}
    ou = [getattr(r, f"{tag}_over"), getattr(r, f"{tag}_under")]
    if np.isfinite(ou).all():
        out["over25"] = devig_power(ou)[0]
    return out


def walk_forward(hist: pd.DataFrame, league: str, start, end, refit_days: int = 7, half_life_days: float = 180.0,
                 kappa: float = 3.0, xg_weight: float = 0.0, w_model: float | None = None, min_train: int = 150) -> pd.DataFrame:
    """返回逐场预测表：模型概率、市场（收盘去水）概率、融合概率（w_model 不为 None 时）。"""
    h = hist[hist["league"] == league].sort_values("date").reset_index(drop=True)
    if "close_h" not in h.columns:
        h = prepare_odds_columns(h)
    h["_season"] = h["date"].map(_season_of)
    kw = dict(half_life_days=half_life_days, kappa=kappa, xg_weight=xg_weight, league=league)
    prev_model, cur_season, season_priors = None, None, {}
    rows = []
    for d0 in pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq=f"{refit_days}D"):
        test = h[(h["date"] >= d0) & (h["date"] < d0 + pd.Timedelta(days=refit_days))]
        train = h[h["date"] < d0]
        if test.empty or len(train) < min_train:
            continue
        season = _season_of(d0)
        season_teams = sorted(set(h.loc[h["_season"] == season, "home"]) | set(h.loc[h["_season"] == season, "away"]))
        if season != cur_season:  # 新赛季：给升降级球队一次性先验，整个赛季沿用
            if prev_model is None:
                pre = h[h["date"] < pd.Timestamp(season, 7, 1)]
                if len(pre) >= min_train:
                    prev_model = fit_dixon_coles(pre, ref_date=pd.Timestamp(season, 7, 1), **kw)
            season_priors = priors_for_new_teams(prev_model, season_teams)
            cur_season = season
        model = fit_dixon_coles(train, ref_date=d0, priors=season_priors, extra_teams=season_teams, **kw)
        for r in test.itertuples(index=False):
            m = model.matrix(r.home, r.away)
            row = {"date": r.date, "home": r.home, "away": r.away, "hg": r.hg, "ag": r.ag, "season": season,
                   **{f"model_{k}": v for k, v in _probs(m).items()}}
            row["lam_h"], row["lam_a"] = model.lambdas(r.home, r.away)
            row["rho"] = model.rho
            c = model.log_lambda_cov(r.home, r.away)
            row["c_hh"], row["c_ha"], row["c_aa"] = float(c[0, 0]), float(c[0, 1]), float(c[1, 1])
            close, pre = _devig(r, "close"), _devig(r, "pre")
            row.update({f"mkt_{k}": v for k, v in close.items()})
            row.update({f"pre_{k}": v for k, v in pre.items()})
            row["mkt_src"], row["pre_src"] = r.close_src, r.pre_src
            row.update(px_h=r.pre_h, px_d=r.pre_d, px_a=r.pre_a, px_over=r.pre_over, px_under=r.pre_under)
            if w_model is not None and pre:
                mh, ma, _ = implied_lambdas(pre["h"], pre["a"], pre.get("over25"), 2.5, model.rho)
                bh, ba = blend_lambdas(model.lambdas(r.home, r.away), (mh, ma), w_model)
                row.update({f"blend_{k}": v for k, v in _probs(score_matrix(bh, ba, model.rho)).items()})
            rows.append(row)
        prev_model = model
    return pd.DataFrame(rows)


def add_blend(pred: pd.DataFrame, w_model: float, name: str = "blend", base: str = "pre") -> pd.DataFrame:
    """事后按权重 w_model 融合模型 λ 与市场隐含 λ（默认赛前赔率，不用收盘以免用到未来信息）。"""
    out = pred.copy()
    vals = []
    for r in out.itertuples(index=False):
        bh_, ba_ = getattr(r, f"{base}_h", np.nan), getattr(r, f"{base}_a", np.nan)
        if not np.isfinite([bh_, ba_]).all():
            vals.append({})
            continue
        p_over = getattr(r, f"{base}_over25", np.nan)
        mh, ma, _ = implied_lambdas(bh_, ba_, p_over if np.isfinite(p_over) else None, 2.5, r.rho)
        bh, ba = blend_lambdas((r.lam_h, r.lam_a), (mh, ma), w_model)
        vals.append(_probs(score_matrix(bh, ba, r.rho)))
    for k in ("h", "d", "a", "over25", "btts"):
        out[f"{name}_{k}"] = [v.get(k, np.nan) for v in vals]
    return out


def summarize(pred: pd.DataFrame, sources=("model", "pre", "mkt", "blend")) -> pd.DataFrame:
    """各概率来源的 RPS、对数损失（胜平负、大小 2.5）与双进 Brier。"""
    res = (np.sign(pred["hg"] - pred["ag"]).map({1: 0, 0: 1, -1: 2})).astype(int)
    over = ((pred["hg"] + pred["ag"]) > 2.5).astype(int)
    btts = ((pred["hg"] > 0) & (pred["ag"] > 0)).astype(int)
    out = []
    for src in sources:
        cols = [f"{src}_h", f"{src}_d", f"{src}_a"]
        if not set(cols) <= set(pred.columns):
            continue
        ok = pred[cols].notna().all(axis=1)
        if ok.sum() == 0:
            continue
        P = pred.loc[ok, cols].to_numpy()
        y = res[ok].to_numpy()
        row = {"source": src, "n": int(ok.sum()),
               "rps": float(np.mean([rps(p, k) for p, k in zip(P, y)])),
               "logloss_1x2": float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1))))}
        oc = f"{src}_over25"
        if oc in pred and pred.loc[ok, oc].notna().any():
            okk = ok & pred[oc].notna()
            q = pred.loc[okk, oc].clip(1e-9, 1 - 1e-9)
            yo = over[okk]
            row["logloss_ou25"] = float(-np.mean(yo * np.log(q) + (1 - yo) * np.log(1 - q)))
        bc = f"{src}_btts"
        if bc in pred and pred.loc[ok, bc].notna().any():
            row["brier_btts"] = float(np.mean((pred.loc[ok, bc] - btts[ok]) ** 2))
        out.append(row)
    return pd.DataFrame(out)


def simulate_value_bets(pred: pd.DataFrame, src: str = "blend", min_ev: float = 0.04, kelly_fraction: float = 0.25,
                        max_stake: float = 0.02, shrink: float = 1.0) -> pd.DataFrame:
    """按赛前赔率（px_*，优先 Pinnacle）模拟胜平负与大小 2.5 下注；CLV 按收盘去水概率计算。

    shrink<1 时模仿实盘的保守做法：q_used = shrink·q + (1−shrink)·赛前去水概率。
    """
    bets = []
    for r in pred.itertuples(index=False):
        g = lambda n: getattr(r, n, np.nan)  # noqa: E731
        groups = [("1x2", ("h", "d", "a"), [r.hg > r.ag, r.hg == r.ag, r.hg < r.ag]),
                  ("ou25", ("over", "under"), [r.hg + r.ag > 2.5, r.hg + r.ag < 2.5])]
        for market, sides, wins in groups:
            px = np.array([g(f"px_{s}") for s in sides], dtype=float)
            if not (np.isfinite(px).all() and (px > 1).all()):
                continue
            pre = devig_power(px)
            if market == "1x2":
                qs = [g(f"{src}_{s}") for s in sides]
                close = [g(f"mkt_{s}") for s in sides]
            else:
                qo, co = g(f"{src}_over25"), g("mkt_over25")
                qs, close = [qo, 1 - qo], [co, 1 - co]
            for k, s in enumerate(sides):
                q, o = qs[k], px[k]
                if not np.isfinite(q):
                    continue
                qu = shrink * q + (1 - shrink) * pre[k]
                ev = qu * o - 1
                if ev < min_ev:
                    continue
                f = min(max_stake, kelly_fraction * ev / (o - 1))
                bets.append({"date": r.date, "home": r.home, "away": r.away, "market": market, "pick": s, "odds": o,
                             "q": q, "q_used": qu, "ev": ev, "stake": f, "pnl": f * (o - 1) if wins[k] else -f,
                             "clv": (o * close[k] - 1) if np.isfinite(close[k]) else np.nan, "price_src": g("pre_src")})
    return pd.DataFrame(bets)


def bets_summary(bets: pd.DataFrame) -> pd.DataFrame:
    if bets.empty:
        return pd.DataFrame()
    g = bets.groupby("market")
    out = pd.DataFrame({"bets": g.size(), "staked": g["stake"].sum(), "pnl": g["pnl"].sum(), "avg_clv": g["clv"].mean(),
                        "clv_pos_share": g["clv"].apply(lambda x: float((x > 0).mean()))})
    out["roi"] = out["pnl"] / out["staked"]
    tot = pd.DataFrame({"bets": [len(bets)], "staked": [bets["stake"].sum()], "pnl": [bets["pnl"].sum()],
                        "avg_clv": [bets["clv"].mean()], "clv_pos_share": [float((bets["clv"] > 0).mean())]}, index=["all"])
    tot["roi"] = tot["pnl"] / tot["staked"]
    return pd.concat([out, tot])
