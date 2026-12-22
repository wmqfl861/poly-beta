"""衍生盘检验：让球、大小球其他线、单队大小球、双进，模型价 vs Polymarket 价（计划 docs/衍生盘检验计划.md 第 2 版）。

只做研究，不碰线上库、不下单。模型概率取冻结的逐场预测（决策时点一份），不重新拟合。
"""
from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from engpoly.betting.edge import taker_fee_per_share
from engpoly.data import polymarket as pm_api
from engpoly.model.market_implied import implied_lambdas
from engpoly.model.markets import Selection, payoff_matrix, prob
from engpoly.model.score_matrix import dc_matrix
from engpoly.research import e1
from engpoly.research.export import _market_rows

log = logging.getLogger(__name__)

SINCE = "2025-10-24"
UNTIL = "2026-12-06"
UK = "Europe/London"
CATS = ("spread", "total_over", "team_over", "btts_yes")
CAT_CN = {"spread": "让球", "total_over": "大小球(非2.5)", "team_over": "单队大小球", "btts_yes": "双进"}
KEEP_LINES = {"spread": {1.5, 2.5}, "total_over": {1.5, 3.5}, "team_over": {0.5, 1.5}, "btts_yes": None}
THRESH = {"spread": 0.030, "btts_yes": 0.030, "total_over": 0.025, "team_over": 0.040}
REL_MIN = 0.04
MID_LO, MID_HI = 0.05, 0.95
MAX_AGE_MAIN = 2.0
MAX_AGE_LOOSE = 6.0
MAX_AGE_CLOSE = 3.0
MIN_GAMES = 100
MIN_BETS = 100
NONINDEP = {("ELC", "total_over"), ("ELC", "team_over"), ("ELC", "btts_yes")}
WHENS = ("6h", "dec", "1h")
FROZEN_DIR = ("research", "model_lab", "frozen")


# ---------------------------------------------------------------- 选项
def token_selection(kind: str, side, line) -> Selection:
    """代币行 → Selection（side、line 缺失时为 None）。"""
    s = None if (side is None or (isinstance(side, float) and math.isnan(side))) else str(side)
    ln = None if (line is None or (isinstance(line, float) and math.isnan(line))) else float(line)
    return Selection(str(kind), s, ln)


def _ver(v) -> int:
    try:
        return int(str(v).lstrip("vV"))
    except ValueError:
        return 0


def _line_ok(cat: str, line) -> bool:
    if cat not in KEEP_LINES:
        return False
    keep = KEEP_LINES[cat]
    if keep is None:
        return True
    if line is None or pd.isna(line):
        return False
    v = abs(float(line)) if cat == "spread" else float(line)
    return any(abs(v - k) < 1e-9 for k in keep)


def filter_and_dedup(df: pd.DataFrame) -> pd.DataFrame:
    """只留要的盘口和线；按（match_key、kind、side、line）去重，version 大的优先；
    让球的同一市场两面（主队 −L / 客队 +L）只留 version 较大的一个。"""
    if df.empty:
        return df
    d = df.copy()
    d["sel_line"] = pd.to_numeric(d["sel_line"], errors="coerce")
    d = d[d["sel_kind"].isin(CATS)]
    d = d[[_line_ok(k, l) for k, l in zip(d["sel_kind"], d["sel_line"])]].copy()
    d["_v"] = d["version"].map(_ver)
    d["_s"] = d["sel_side"].fillna("")
    d["_l"] = d["sel_line"].fillna(-99.0)
    d = d.sort_values("_v", ascending=False, kind="stable")
    d = d.drop_duplicates(["match_key", "sel_kind", "_s", "_l"], keep="first")
    # 让球两面：换算成“主队让球数”，同一场同一线只留一个
    is_sp = d["sel_kind"] == "spread"
    d["_hl"] = np.where(d["_s"] == "home", d["_l"], -d["_l"])
    sp = d[is_sp].sort_values("_v", ascending=False, kind="stable").drop_duplicates(["match_key", "_hl"], keep="first")
    out = pd.concat([d[~is_sp], sp]).drop(columns=["_v", "_s", "_l", "_hl"])
    return out.sort_values(["match_key", "sel_kind", "sel_side", "sel_line"], na_position="first").reset_index(drop=True)


# ---------------------------------------------------------------- 冻结预测
def load_frozen(data_dir: Path) -> dict[str, pd.DataFrame]:
    base = Path(data_dir).joinpath(*FROZEN_DIR)
    out = {}
    for key, name in (("EPL", "EPL_C_base"), ("ELC", "ELC_C_cand"), ("ELC_old", "ELC_C_base")):
        df = pd.read_csv(base / f"{name}.csv")
        df["date"] = pd.to_datetime(df["date"])
        df["fit_at"] = pd.to_datetime(df["fit_at"])
        out[key] = df
    return out


def attach_model(tokens: pd.DataFrame, frozen: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按（联赛、主队、客队、日期 ±1 天）把代币接到冻结预测上。返回（带模型列的代币，每场匹配情况）。"""
    games = []
    for mk, g in tokens.groupby("match_key"):
        r0 = g.iloc[0]
        ko = pd.Timestamp(r0["kickoff_utc"])
        ko = ko.tz_localize("UTC") if ko.tzinfo is None else ko.tz_convert("UTC")
        ko_loc = ko.tz_convert(UK).tz_localize(None)
        fr = frozen[r0["league"]]
        c = fr[(fr["home"] == r0["home"]) & (fr["away"] == r0["away"])
               & ((fr["date"].dt.normalize() - ko_loc.normalize()).abs() <= pd.Timedelta(days=1))]
        if c.empty:
            games.append({"match_key": mk, "league": r0["league"], "matched": False})
            continue
        r = c.iloc[int(np.argmin(np.abs((c["date"] - ko_loc).dt.total_seconds().to_numpy())))]
        rec = {"match_key": mk, "league": r0["league"], "matched": True, "hg": int(r["hg"]), "ag": int(r["ag"]),
               "lam_h": r["lam_h"], "lam_a": r["lam_a"], "rho": r["rho"],
               "fit_at_utc": r["fit_at"].tz_localize(UK, ambiguous=True, nonexistent="shift_forward").tz_convert("UTC")}
        if r0["league"] == "ELC" and "ELC_old" in frozen:
            fo = frozen["ELC_old"]
            co = fo[(fo["home"] == r0["home"]) & (fo["away"] == r0["away"]) & (fo["date"] == r["date"])]
            if len(co):
                rec.update(lam_h_old=co.iloc[0]["lam_h"], lam_a_old=co.iloc[0]["lam_a"], rho_old=co.iloc[0]["rho"])
        games.append(rec)
    gdf = pd.DataFrame(games)
    if gdf.empty:
        return tokens.iloc[0:0], gdf
    t = tokens.merge(gdf[gdf["matched"]].drop(columns=["league", "matched"]), on="match_key", how="inner")
    return t, gdf


# ---------------------------------------------------------------- 收集
def collect_tokens(ctx, since: str = SINCE, until: str = UNTIL, leagues: list[str] | None = None) -> pd.DataFrame:
    since_ts = pd.Timestamp(since, tz="UTC")
    until_ts = pd.Timestamp(until, tz="UTC") + pd.Timedelta(days=1)
    now = pd.Timestamp.now(tz="UTC")
    rows: list[dict] = []
    for lg in ctx.leagues(leagues):
        lc = ctx.league_cfg(lg)
        events = pm_api.list_closed_events_recent(int(lc["polymarket_tag_id"]), since_ts)
        games = pm_api.group_games(events, lc["polymarket_sport"], ctx.resolver, include_closed=True)
        cap = min(until_ts, now - pd.Timedelta(hours=3))
        games = [g for g in games if g.kickoff_utc is not None and since_ts <= g.kickoff_utc <= cap]
        for g in games:
            pm_api.assign_selections(g, ctx.resolver)
            rows += _market_rows(lg, g)
        log.info("%s：已结束比赛 %d 场", lg, len(games))
    return filter_and_dedup(pd.DataFrame(rows))


# ---------------------------------------------------------------- 面板
def game_matrices(r: pd.Series) -> dict[str, np.ndarray]:
    out = {"model": dc_matrix(float(r["lam_h"]), float(r["lam_a"]), float(r["rho"]), 15)}
    if pd.notna(r.get("lam_h_old", np.nan)):
        out["old"] = dc_matrix(float(r["lam_h_old"]), float(r["lam_a_old"]), float(r["rho_old"]), 15)
    return out


def settle(sel: Selection, hg: int, ag: int) -> float:
    return float(payoff_matrix(sel, 16)[min(int(hg), 15), min(int(ag), 15)])


def times_for(ko: pd.Timestamp, fit_at_utc: pd.Timestamp) -> dict[str, pd.Timestamp]:
    return {"6h": ko - pd.Timedelta(hours=6), "dec": fit_at_utc, "1h": ko - pd.Timedelta(hours=1),
            "close": ko - pd.Timedelta(minutes=5)}


def main_prices(e1_tokens: pd.DataFrame, cache_dir: Path) -> dict[str, dict[str, pd.DataFrame]]:
    """主盘（胜平负、大 2.5）的价格历史，按 match_key 取；只读 E1 代币表和 30 分钟价格缓存。"""
    out: dict[str, dict[str, pd.DataFrame]] = {}
    for r in e1_tokens.itertuples(index=False):
        p = Path(cache_dir) / f"{r.token_id}.csv"
        if not p.exists():
            continue
        try:
            h = pd.read_csv(p, parse_dates=["time"])
        except Exception:
            continue
        if len(h):
            h["time"] = pd.to_datetime(h["time"], utc=True)
            out.setdefault(r.match_key, {})[r.sel] = h.sort_values("time")
    return out


def implied_matrix(mp: dict, t: pd.Timestamp) -> np.ndarray | None:
    """PM 自己主盘价（胜平负归一、大 2.5）反推 λ，再造比分矩阵（ρ = −0.05）。任何一个价格缺失或太旧就返回 None。"""
    px = {s: (e1.price_at(mp.get(s), t, MAX_AGE_MAIN) if s in mp else None) for s in ("home_win", "draw", "away_win", "over25")}
    if any(v is None for v in px.values()):
        return None
    tot = px["home_win"] + px["draw"] + px["away_win"]
    try:
        lh, la = implied_lambdas(px["home_win"] / tot, px["draw"] / tot, px["away_win"] / tot, px["over25"],
                                 over_line=2.5, rho=-0.05)
    except Exception as exc:  # pragma: no cover
        log.debug("反推失败：%s", exc)
        return None
    return dc_matrix(lh, la, -0.05, 15)


def build_panel(tokens: pd.DataFrame, prices: pd.DataFrame, e1_prices: dict | None = None) -> pd.DataFrame:
    """每行 = 一个衍生盘代币；含各时点价格、模型价、结算结果。"""
    hist = {t: g.sort_values("time") for t, g in prices.groupby("token_id")} if len(prices) else {}
    mats: dict[str, dict] = {}
    impl: dict = {}
    rows = []
    for r in tokens.to_dict("records"):
        mk = r["match_key"]
        ko = pd.Timestamp(r["kickoff_utc"])
        ko = ko.tz_localize("UTC") if ko.tzinfo is None else ko.tz_convert("UTC")
        if mk not in mats:
            mats[mk] = game_matrices(pd.Series(r))
        sel = token_selection(r["sel_kind"], r.get("sel_side"), r.get("sel_line"))
        h = hist.get(str(r["token_id"]))
        t = times_for(ko, pd.Timestamp(r["fit_at_utc"]))
        y = settle(sel, r["hg"], r["ag"])
        rp = pd.to_numeric(r.get("resolved_price"), errors="coerce")
        line = r["sel_line"]
        row = {
            "league": r["league"], "match_key": mk, "home": r["home"], "away": r["away"], "kickoff_utc": ko,
            "cat": r["sel_kind"], "sel_side": r.get("sel_side"), "sel_line": line,
            "abs_line": abs(float(line)) if pd.notna(line) else np.nan, "version": r.get("version"),
            "token_id": str(r["token_id"]), "hg": r["hg"], "ag": r["ag"], "y": y, "resolved": rp,
            "resolved_ok": bool(pd.isna(rp) or abs(rp - y) < 1e-6),
            "fit_at_utc": t["dec"], "late_fit": bool(t["dec"] > t["6h"]),
            "p_model": prob(mats[mk]["model"], sel),
            "p_old": prob(mats[mk]["old"], sel) if "old" in mats[mk] else np.nan,
            "pm_6h": e1.price_at(h, t["6h"], MAX_AGE_MAIN), "pm_6h_loose": e1.price_at(h, t["6h"], MAX_AGE_LOOSE),
            "pm_dec": e1.price_at(h, t["dec"], MAX_AGE_MAIN), "pm_1h": e1.price_at(h, t["1h"], MAX_AGE_MAIN),
            "pm_close": e1.price_at(h, t["close"], MAX_AGE_CLOSE),
        }
        if e1_prices is not None:
            mp = e1_prices.get(mk)
            for w in WHENS:
                k = (mk, w)
                if k not in impl:
                    impl[k] = implied_matrix(mp, t[w]) if mp else None
                row[f"p_impl_{w}"] = prob(impl[k], sel) if impl[k] is not None else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 统计
def cluster_boot(values, clusters, n_boot: int = 2000, seed: int = 7) -> dict:
    """按比赛聚类自助：每次样本算“差值之和 ÷ 代币数”。返回均值、标准误（自助均值的标准差）、95% 区间、
    单侧 p = Φ(均值/标准误)。"""
    df = pd.DataFrame({"v": np.asarray(values, float), "c": np.asarray(clusters)}).dropna()
    n = len(df)
    if n < 10:
        return {"n": n, "mean": float(df["v"].mean()) if n else np.nan, "se": np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan}
    sums = df.groupby("c")["v"].agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    s, c = sums["sum"].to_numpy()[idx].sum(1), sums["count"].to_numpy()[idx].sum(1)
    est = s / np.maximum(c, 1)
    mean = float(df["v"].mean())
    se = float(np.std(est, ddof=1))
    p = float(norm.cdf(mean / se)) if se > 0 else np.nan
    return {"n": n, "mean": mean, "se": se, "lo": float(np.quantile(est, 0.025)), "hi": float(np.quantile(est, 0.975)), "p": p}


def holm(pvals: dict) -> dict:
    """Holm 校正（逐步取最大，保证单调）。键 → 校正后 p。"""
    items = sorted(((k, v) for k, v in pvals.items() if v is not None and not pd.isna(v)), key=lambda kv: kv[1])
    m = len(items)
    out, run = {}, 0.0
    for i, (k, v) in enumerate(items):
        run = max(run, min(1.0, (m - i) * v))
        out[k] = run
    return out


def logloss(p, y):
    p = np.clip(np.asarray(p, float), 0.005, 0.995)
    y = np.asarray(y, float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _logit(p, lo=0.01, hi=0.99):
    p = np.clip(np.asarray(p, float), lo, hi)
    return np.log(p / (1 - p))


def info_coef(d: pd.DataFrame, pm_col: str, model_col: str) -> dict:
    nan = {"n": len(d), "b_pm": np.nan, "b_dev": np.nan, "se_dev": np.nan}
    if len(d) < 50:
        return nan
    lp, lm = _logit(d[pm_col]), _logit(d[model_col])
    X = np.column_stack([np.ones(len(d)), lp, lm - lp])
    try:
        b, se = e1.logit_fit(d["y"].to_numpy(float), X, pd.factorize(d["match_key"])[0])
    except np.linalg.LinAlgError:
        return nan
    return {"n": len(d), "b_pm": b[1], "b_dev": b[2], "se_dev": se[2]}


def ols_cluster(y, x, groups) -> tuple[float, float]:
    """y 对 x 做带截距的最小二乘，返回斜率和按组聚类的稳健标准误。"""
    y, x = np.asarray(y, float), np.asarray(x, float)
    X = np.column_stack([np.ones(len(x)), x])
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    S = pd.DataFrame(X * e[:, None]).groupby(np.asarray(groups)).sum().to_numpy()
    V = XtXi @ (S.T @ S) @ XtXi
    return float(b[1]), float(np.sqrt(V[1, 1]))


def convergence(d: pd.DataFrame, pm_col: str, model_col: str) -> dict:
    """logit(收盘) − logit(进场价) 对 logit(模型) − logit(进场价) 回归，两边的 logit 变动都截在 ±0.5。"""
    d = d.dropna(subset=[pm_col, model_col, "pm_close"])
    if len(d) < 30:
        return {"n": len(d), "slope": np.nan, "se": np.nan}
    dy = np.clip(_logit(d["pm_close"]) - _logit(d[pm_col]), -0.5, 0.5)
    dx = np.clip(_logit(d[model_col]) - _logit(d[pm_col]), -0.5, 0.5)
    try:
        s, se = ols_cluster(dy, dx, pd.factorize(d["match_key"])[0])
    except np.linalg.LinAlgError:
        return {"n": len(d), "slope": np.nan, "se": np.nan}
    return {"n": len(d), "slope": s, "se": se}


# ---------------------------------------------------------------- 下单回放
def bets_for(d: pd.DataFrame, price_col: str, model_col: str, h: float = 0.02, maker: bool = False,
             gate: str = "edge") -> tuple[pd.DataFrame, int]:
    """每个代币、每个方向最多一注，各 1 股。返回（有收盘价的注单，因没有收盘价剔除的条数）。
    买“是”：成本 = (中间价 + h) + 费；买“否”：成本 = ((1 − 中间价) + h) + 费；挂单上限：成本 = 中间价（买否 1 − 中间价），不付费。
    gate="edge"：模型概率 − 成本 ≥ 该类门槛，且相对 ≥ 4%；gate="all"：不设门槛（辅助分档用）。"""
    x = d.dropna(subset=[price_col, model_col])
    x = x[(x[price_col] >= MID_LO) & (x[price_col] <= MID_HI)]
    out = []
    for side in ("yes", "no"):
        mid = x[price_col] if side == "yes" else 1 - x[price_col]
        pm = x[model_col] if side == "yes" else 1 - x[model_col]
        if maker:
            cost = mid
        else:
            q = mid + h
            cost = q + q.map(taker_fee_per_share)
        edge = pm - cost
        if gate == "edge":
            ok = (edge >= x["cat"].map(THRESH)) & (edge / cost >= REL_MIN)
        else:
            ok = pd.Series(True, index=x.index)
        b = x[ok].copy()
        if b.empty:
            continue
        b["side"] = side
        b["cost"], b["p_buy"], b["mid_buy"] = cost[ok], pm[ok], mid[ok]
        b["win"] = b["y"] if side == "yes" else 1 - b["y"]
        b["close_buy"] = b["pm_close"] if side == "yes" else 1 - b["pm_close"]
        out.append(b)
    if not out:
        return pd.DataFrame(), 0
    allb = pd.concat(out)
    n_noclose = int(allb["pm_close"].isna().sum())
    allb = allb[allb["pm_close"].notna()].copy()
    allb["ret"] = allb["win"] - allb["cost"]
    allb["clv"] = allb["close_buy"] - allb["cost"]
    return allb, n_noclose


def bet_summary(b: pd.DataFrame | None) -> dict:
    if b is None or b.empty:
        return {"bets": 0, "games": 0, "hit_rate": np.nan, "avg_p_buy": np.nan, "avg_cost": np.nan, "ret": np.nan,
                "roi": np.nan, "clv": np.nan, "clv_lo": np.nan, "clv_hi": np.nan}
    ci = cluster_boot(b["clv"], b["match_key"])
    return {"bets": len(b), "games": b["match_key"].nunique(), "hit_rate": b["win"].mean(), "avg_p_buy": b["p_buy"].mean(),
            "avg_cost": b["cost"].mean(), "ret": b["ret"].mean(), "roi": b["ret"].sum() / b["cost"].sum(),
            "clv": ci["mean"], "clv_lo": ci["lo"], "clv_hi": ci["hi"]}


# ---------------------------------------------------------------- 8 格主表
def _subset(panel: pd.DataFrame, when: str, model_col: str, loose: bool = False, drop_late: bool = False) -> pd.DataFrame:
    pc = "pm_6h_loose" if (when == "6h" and loose) else f"pm_{when}"
    d = panel[panel["resolved_ok"]].dropna(subset=[pc, model_col]).copy()
    d["pm_use"] = d[pc]
    if drop_late:
        d = d[~d["late_fit"]]
    return d


def evaluate(panel: pd.DataFrame, when: str = "6h", model_col: str = "p_model", loose: bool = False,
             drop_late: bool = False, leagues=("EPL", "ELC"), h: float = 0.02, holm_it: bool = True) -> pd.DataFrame:
    """8 格（联赛 × 类别）：对数损失差、Holm、下单回放（h）、候选判定。"""
    rows = []
    d_all = _subset(panel, when, model_col, loose, drop_late)
    for lg in leagues:
        for cat in CATS:
            d = d_all[(d_all["league"] == lg) & (d_all["cat"] == cat)]
            diff = logloss(d[model_col], d["y"]) - logloss(d["pm_use"], d["y"])
            ci = cluster_boot(diff, d["match_key"])
            ng = d["match_key"].nunique()
            ic = info_coef(d, "pm_use", model_col)
            cv = convergence(d, "pm_use", model_col)
            b, nnc = bets_for(d, "pm_use", model_col, h)
            bs = bet_summary(b)
            bm, _ = bets_for(d, "pm_use", model_col, h, maker=True)
            bms = bet_summary(bm)
            rows.append({
                "league": lg, "cat": cat, "when": when, "games": ng, "tokens": len(d),
                "ll_model": logloss(d[model_col], d["y"]).mean() if len(d) else np.nan,
                "ll_pm": logloss(d["pm_use"], d["y"]).mean() if len(d) else np.nan,
                "diff": ci["mean"], "se": ci["se"], "lo": ci["lo"], "hi": ci["hi"], "p": ci["p"],
                "insufficient": ng < MIN_GAMES, "b_dev": ic["b_dev"], "se_dev": ic["se_dev"],
                "conv_slope": cv["slope"], "conv_se": cv["se"],
                "bets": bs["bets"], "bet_games": bs["games"], "no_close_dropped": nnc,
                "hit_rate": bs["hit_rate"], "avg_p_buy": bs["avg_p_buy"], "avg_cost": bs["avg_cost"],
                "ret": bs["ret"], "roi": bs["roi"], "clv": bs["clv"], "clv_lo": bs["clv_lo"], "clv_hi": bs["clv_hi"],
                "maker_bets": bms["bets"], "maker_ret": bms["ret"], "maker_clv": bms["clv"],
                "maker_clv_lo": bms["clv_lo"], "maker_clv_hi": bms["clv_hi"],
            })
    t = pd.DataFrame(rows)
    if t.empty:
        return t
    t["p_holm"] = np.nan
    if holm_it:
        hp = holm({(r.league, r.cat): r.p for r in t.itertuples() if not r.insufficient})
        for (lg, cat), v in hp.items():
            t.loc[(t["league"] == lg) & (t["cat"] == cat), "p_holm"] = v
    t["holm_sig"] = t["p_holm"] < 0.05
    t["candidate"] = t["holm_sig"] & (t["clv_lo"] > 0) & (t["bets"] >= MIN_BETS)
    t["nonindep"] = [(a, b) in NONINDEP for a, b in zip(t["league"], t["cat"])]
    t["verdict"] = np.where(t["insufficient"], "样本不足", np.where(t["candidate"], "有候选偏差", "无"))
    return t


# ---------------------------------------------------------------- 覆盖率
def coverage(panel: pd.DataFrame, n_games_matched: dict) -> pd.DataFrame:
    rows = []
    for (lg, cat), g in panel.groupby(["league", "cat"]):
        for col in ("pm_6h", "pm_6h_loose", "pm_dec", "pm_1h", "pm_close"):
            has = g[col].notna()
            rows.append({"league": lg, "cat": cat, "price": col, "games_matched": n_games_matched.get(lg, np.nan),
                         "games_with_token": g["match_key"].nunique(),
                         "games_with_price": g[has]["match_key"].nunique(), "tokens": len(g), "tokens_with_price": int(has.sum())})
    t = pd.DataFrame(rows)
    if len(t):
        t["share_games_of_matched"] = t["games_with_price"] / t["games_matched"]
        t["share_games_of_token_games"] = t["games_with_price"] / t["games_with_token"]
        t["share_tokens"] = t["tokens_with_price"] / t["tokens"]
    return t


# ---------------------------------------------------------------- 辅助：PM 内部一致
def aux_internal(panel: pd.DataFrame, h: float = 0.02) -> tuple[pd.DataFrame, pd.DataFrame]:
    """反推价（PM 主盘）vs 衍生盘实际价：对数损失、偏离项系数、按“反推价 − 实际价”分档的下单回放（开球前 6 小时）。
    分档回放不设模型门槛：买入方向上的（反推概率 − 中间价）落进哪一档就算哪一档，h 和手续费照主分析。"""
    if "p_impl_6h" not in panel:
        return pd.DataFrame(), pd.DataFrame()
    d0 = panel[panel["resolved_ok"]].dropna(subset=["pm_6h", "p_impl_6h"]).copy()
    d0["pm_use"] = d0["pm_6h"]
    acc, rep = [], []
    bins = [(0.02, 0.05), (0.05, 0.10), (0.10, 9.0)]
    for lg in ("EPL", "ELC"):
        for cat in CATS:
            d = d0[(d0["league"] == lg) & (d0["cat"] == cat)]
            if d.empty:
                continue
            diff = logloss(d["p_impl_6h"], d["y"]) - logloss(d["pm_use"], d["y"])
            ci = cluster_boot(diff, d["match_key"])
            ic = info_coef(d, "pm_use", "p_impl_6h")
            acc.append({"league": lg, "cat": cat, "games": d["match_key"].nunique(), "tokens": len(d),
                        "ll_impl": logloss(d["p_impl_6h"], d["y"]).mean(), "ll_pm": logloss(d["pm_use"], d["y"]).mean(),
                        "diff": ci["mean"], "lo": ci["lo"], "hi": ci["hi"], "b_dev": ic["b_dev"], "se_dev": ic["se_dev"]})
            b, _ = bets_for(d, "pm_use", "p_impl_6h", h, gate="all")
            if b.empty:
                continue
            b["gap"] = b["p_buy"] - b["mid_buy"]
            for lo, hi in bins:
                s = bet_summary(b[(b["gap"] >= lo) & (b["gap"] < hi)])
                rep.append({"league": lg, "cat": cat, "gap_bin": f"{lo:.2f}-{hi:.2f}" if hi < 9 else f">={lo:.2f}", **s})
    return pd.DataFrame(acc), pd.DataFrame(rep)


# ---------------------------------------------------------------- 总入口
def run_derivatives(ctx, out_dir: Path | None = None, fidelity_min: int = 30, refresh_tokens: bool = False) -> dict:
    data_dir = ctx.cfg.data_dir
    out_dir = Path(out_dir or (data_dir / "research" / "derivatives"))
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = data_dir / "research" / "cache" / f"prices_{fidelity_min}m_deriv"
    frozen = load_frozen(data_dir)
    raw_path = out_dir / "tokens_raw.csv"
    if raw_path.exists() and not refresh_tokens:
        raw = pd.read_csv(raw_path, dtype={"token_id": str})
    else:
        raw = collect_tokens(ctx)
        raw.to_csv(raw_path, index=False)
    tokens, games = attach_model(raw, frozen)
    games.to_csv(out_dir / "games.csv", index=False)
    tokens.to_csv(out_dir / "tokens.csv", index=False)
    log.info("代币 %d 个；比赛 %d 场", len(tokens), tokens["match_key"].nunique())
    prices = e1.fetch_histories(tokens, cache, fidelity_min)
    e1_tokens = pd.read_csv(data_dir / "research" / "e1" / "tokens.csv", dtype={"token_id": str})
    e1p = main_prices(e1_tokens, data_dir / "research" / "cache" / f"prices_{fidelity_min}m")
    panel = build_panel(tokens, prices, e1p)
    panel.to_csv(out_dir / "panel.csv", index=False)
    return summarize(panel, games, raw, out_dir)


def summarize(panel: pd.DataFrame, games: pd.DataFrame, raw: pd.DataFrame, out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    matched = games[games["matched"]].groupby("league")["match_key"].nunique().to_dict()
    res: dict[str, pd.DataFrame] = {}
    res["coverage"] = coverage(panel, matched)
    res["main"] = evaluate(panel, "6h")
    scen = [("决策时点", evaluate(panel, "dec")), ("开球前1小时", evaluate(panel, "1h")),
            ("6h放宽到6小时", evaluate(panel, "6h", loose=True)), ("剔除晚拟合", evaluate(panel, "6h", drop_late=True)),
            ("旧英冠模型", evaluate(panel, "6h", model_col="p_old", leagues=("ELC",)))]
    res["sensitivity"] = pd.concat([res["main"].assign(scenario="主分析")] + [t.assign(scenario=n) for n, t in scen],
                                   ignore_index=True)
    res["h001"] = evaluate(panel, "6h", h=0.01, holm_it=False)[["league", "cat", "bets", "hit_rate", "ret", "roi", "clv", "clv_lo", "clv_hi"]]
    d = _subset(panel, "6h", "p_model")
    ls, dr = [], []
    for (lg, cat, al), g in d.groupby(["league", "cat", "abs_line"], dropna=False):
        diff = logloss(g["p_model"], g["y"]) - logloss(g["pm_use"], g["y"])
        ci = cluster_boot(diff, g["match_key"])
        b, _ = bets_for(g, "pm_use", "p_model")
        s = bet_summary(b)
        ls.append({"league": lg, "cat": cat, "abs_line": al, "games": g["match_key"].nunique(), "tokens": len(g),
                   "diff": ci["mean"], "lo": ci["lo"], "hi": ci["hi"], "bets": s["bets"], "ret": s["ret"], "clv": s["clv"],
                   "clv_lo": s["clv_lo"], "clv_hi": s["clv_hi"]})
    res["by_line"] = pd.DataFrame(ls)
    for (lg, cat), g in d.groupby(["league", "cat"]):
        b, _ = bets_for(g, "pm_use", "p_model")
        for side in ("yes", "no"):
            dr.append({"league": lg, "cat": cat, "side": side, **bet_summary(b[b["side"] == side] if len(b) else b)})
    res["by_side"] = pd.DataFrame(dr)
    res["aux_acc"], res["aux_replay"] = aux_internal(panel)
    for k, v in res.items():
        v.to_csv(out_dir / f"{k}.csv", index=False)
    late = panel[panel["late_fit"] & panel["pm_6h"].notna()].groupby("league")["match_key"].nunique().to_dict()
    summary = {
        "tokens_raw": int(len(raw)), "tokens_panel": int(len(panel)),
        "games_matched": {k: int(v) for k, v in matched.items()},
        "games_unmatched": {k: int(v) for k, v in games[~games["matched"]].groupby("league")["match_key"].nunique().items()},
        "resolved_mismatch_excluded": int((~panel["resolved_ok"]).sum()),
        "resolved_missing": int(panel["resolved"].isna().sum()),
        "late_fit_games_with_6h_price": {k: int(v) for k, v in late.items()},
        "candidates": [f"{r.league}/{r.cat}" for r in res["main"].itertuples() if r.candidate],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"summary": summary, **res}
