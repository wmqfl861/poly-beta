"""E1：Polymarket 价格和庄家公平价的偏差（只用英超、英冠）。

问题：Polymarket 的胜平负 / 大小 2.5 价格偏离庄家去水概率多少？偏差是噪声（照庄家价交易有正期望），
还是 Polymarket 自己的信息？偏差到收盘会不会收敛？

数据：
- Polymarket 已结束比赛：胜平负三个“是”代币、大小 2.5 的“大”代币的价格历史；
- football-data.co.uk 的赛前赔率（周末比赛周五下午采集、周中比赛周二下午采集）和收盘赔率：
  2025/26 用 Pinnacle，2026/27 文件里没有 Pinnacle，用 Betfair 交易所。
决策时点：赛前赔率的采集时间（英国时间周五 / 周二 16:00，宁晚勿早：Polymarket 价格不早于庄家价），收盘：开球前最后一个价格。
"""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from engpoly.betting.edge import taker_fee_per_share
from engpoly.data import polymarket as pm_api
from engpoly.model.market_implied import devig
from engpoly.research.export import _fetch_history, _market_rows

log = logging.getLogger(__name__)

SELS = ("home_win", "draw", "away_win", "over25")
UK = "Europe/London"


# ---------------------------------------------------------------- 1. 代币清单
def collect_tokens(ctx, since: str = "2025-08-01", leagues: list[str] | None = None) -> pd.DataFrame:
    since_ts = pd.Timestamp(since, tz="UTC")
    now = pd.Timestamp.now(tz="UTC")
    rows: list[dict] = []
    for lg in ctx.leagues(leagues):
        lc = ctx.league_cfg(lg)
        events = pm_api.list_closed_events_recent(int(lc["polymarket_tag_id"]), since_ts)
        games = pm_api.group_games(events, lc["polymarket_sport"], ctx.resolver, include_closed=True)
        games = [g for g in games if g.kickoff_utc is not None and since_ts <= g.kickoff_utc <= now - pd.Timedelta(hours=3)]
        for g in games:
            pm_api.assign_selections(g, ctx.resolver)
            rows += _market_rows(lg, g)
        log.info("%s：已结束比赛 %d 场", lg, len(games))
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    ml = df["sel_kind"].isin(["home_win", "draw", "away_win"])
    o25 = (df["sel_kind"] == "total_over") & (pd.to_numeric(df["sel_line"], errors="coerce") == 2.5)
    df = df[ml | o25].copy()
    df["sel"] = np.where(df["sel_kind"] == "total_over", "over25", df["sel_kind"])
    # 同一场同一选项偶尔有两个市场（v1/v2）：留一个
    return df.drop_duplicates(["match_key", "sel"]).reset_index(drop=True)


def fetch_histories(tokens: pd.DataFrame, cache_dir: Path, fidelity_min: int = 30, days_before: float = 5.0,
                    progress_every: int = 200) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    parts, missing, t0 = [], 0, time.time()
    for k, r in enumerate(tokens.itertuples(index=False), 1):
        ko = pd.Timestamp(r.kickoff_utc)
        h = _fetch_history(str(r.token_id), ko - pd.Timedelta(days=days_before), ko + pd.Timedelta(hours=3),
                           fidelity_min, cache_dir)
        if h is None:
            missing += 1
        elif len(h):
            parts.append(h.assign(token_id=str(r.token_id))[["token_id", "time", "price"]])
        if k % progress_every == 0:
            log.info("价格历史 %d/%d（%.0f 秒，失败 %d）", k, len(tokens), time.time() - t0, missing)
    if not parts:
        return pd.DataFrame(columns=["token_id", "time", "price"])
    out = pd.concat(parts, ignore_index=True)
    out["time"] = pd.to_datetime(out["time"], utc=True)
    return out


# ---------------------------------------------------------------- 2. 时点
def decision_time(kickoff_utc: pd.Timestamp, hour: int = 16) -> pd.Timestamp:
    """football-data 的赛前赔率采集时间：周末比赛（周五晚到周一）周五下午，周中比赛（周二到周四）周二下午。
    取开球前最近的一个“周五 / 周二 hour 点（英国时间）”。"""
    ko = pd.Timestamp(kickoff_utc).tz_convert(UK)
    for back in range(0, 8):
        d = (ko - pd.Timedelta(days=back)).normalize() + pd.Timedelta(hours=hour)
        if d.weekday() in (1, 4) and d <= ko - pd.Timedelta(hours=1):
            return d.tz_convert("UTC")
    return (ko - pd.Timedelta(days=1)).tz_convert("UTC")


def price_at(hist: pd.DataFrame, t: pd.Timestamp, max_age_hours: float = 6.0) -> float | None:
    """t 时刻（含）之前最后一个价格；太旧（没有交易）返回 None。"""
    if hist is None or hist.empty:
        return None
    h = hist[hist["time"] <= t]
    if h.empty:
        return None
    last = h.iloc[-1]
    if (t - last["time"]).total_seconds() > max_age_hours * 3600:
        return None
    p = float(last["price"])
    return p if 0.0 < p < 1.0 else None


# ---------------------------------------------------------------- 3. 面板
BOOK_COLS = {  # 来源 → {(时点, 选项): 列名}
    "pinnacle": {("dec", "1x2"): ("ps_h", "ps_d", "ps_a"), ("close", "1x2"): ("psc_h", "psc_d", "psc_a"),
                 ("dec", "ou"): ("p_o25", "p_u25"), ("close", "ou"): ("pc_o25", "pc_u25")},
    "betfair_ex": {("dec", "1x2"): ("bfe_h", "bfe_d", "bfe_a"), ("close", "1x2"): ("bfec_h", "bfec_d", "bfec_a"),
                   ("dec", "ou"): ("bfe_o25", "bfe_u25"), ("close", "ou"): ("bfec_o25", "bfec_u25")},
}


def _book_probs(row: pd.Series, source: str, when: str, method: str) -> dict[str, float]:
    out = {}
    c3 = BOOK_COLS[source][(when, "1x2")]
    odds = [row.get(c) for c in c3]
    if all(o is not None and np.isfinite(o) and o > 1.0 for o in odds):
        ph, pd_, pa = devig(odds, method)
        out.update(home_win=ph, draw=pd_, away_win=pa)
    c2 = BOOK_COLS[source][(when, "ou")]
    odds = [row.get(c) for c in c2]
    if all(o is not None and np.isfinite(o) and o > 1.0 for o in odds):
        out["over25"] = devig(odds, method)[0]
    return out


def build_panel(tokens: pd.DataFrame, prices: pd.DataFrame, matches: pd.DataFrame,
                method: str = "power", close_minutes: float = 5.0) -> pd.DataFrame:
    """每行 = 一场比赛的一个选项：Polymarket 决策 / 收盘价、庄家决策 / 收盘公平价、结果。"""
    hist = {t: g.sort_values("time") for t, g in prices.groupby("token_id")}
    m = matches.copy()
    m["date_only"] = pd.to_datetime(m["date"]).dt.tz_localize(None).dt.normalize() if "date" in m else None
    rows = []
    for mk, g in tokens.groupby("match_key"):
        r0 = g.iloc[0]
        ko = pd.Timestamp(r0["kickoff_utc"])
        ko = ko.tz_localize("UTC") if ko.tzinfo is None else ko.tz_convert("UTC")
        day = ko.tz_convert(UK).tz_localize(None).normalize()
        cand = m[(m["home"] == r0["home"]) & (m["away"] == r0["away"])
                 & ((m["date_only"] - day).abs() <= pd.Timedelta(days=1))]
        if cand.empty:
            continue
        mr = cand.iloc[0]
        hg, ag = mr.get("hg"), mr.get("ag")
        if pd.isna(hg) or pd.isna(ag):
            continue
        source = "pinnacle" if np.isfinite(mr.get("psc_h", np.nan) or np.nan) else "betfair_ex"
        t_dec = decision_time(ko)
        t_close = ko - pd.Timedelta(minutes=close_minutes)
        b_dec = _book_probs(mr, source, "dec", method)
        b_close = _book_probs(mr, source, "close", method)
        y = {"home_win": float(hg > ag), "draw": float(hg == ag), "away_win": float(hg < ag),
             "over25": float(hg + ag > 2.5)}
        for _, r in g.iterrows():
            sel = r["sel"]
            h = hist.get(str(r["token_id"]))
            rows.append({
                "league": r0["league"], "match_key": mk, "home": r0["home"], "away": r0["away"], "kickoff_utc": ko,
                "season": mr.get("season"), "book": source, "sel": sel, "t_dec": t_dec,
                "pm_dec": price_at(h, t_dec), "pm_close": price_at(h, t_close, max_age_hours=3.0),
                "book_dec": b_dec.get(sel), "book_close": b_close.get(sel), "y": y[sel],
                "resolved": pd.to_numeric(r.get("resolved_price"), errors="coerce"),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 4. 分析
def _cluster_ci(values: pd.Series, clusters: pd.Series, n_boot: int = 2000, seed: int = 7) -> tuple[float, float]:
    """按比赛日聚类的自助法 95% 区间（同一天的比赛结果相关）。"""
    df = pd.DataFrame({"v": values.to_numpy(), "c": clusters.to_numpy()}).dropna()
    if len(df) < 10:
        return (np.nan, np.nan)
    sums = df.groupby("c")["v"].agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    s, c = sums["sum"].to_numpy()[idx].sum(1), sums["count"].to_numpy()[idx].sum(1)
    est = s / np.maximum(c, 1)
    return float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))


def gap_table(panel: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (lg, book, sel), g in panel.groupby(["league", "book", "sel"]):
        for when in ("dec", "close"):
            d = (g[f"pm_{when}"] - g[f"book_{when}"]).dropna()
            if d.empty:
                continue
            out.append({"league": lg, "book": book, "sel": sel, "when": when, "n": len(d),
                        "mean_gap": d.mean(), "mae": d.abs().mean(), "sd": d.std(),
                        "share_gt2c": (d.abs() > 0.02).mean(), "share_gt5c": (d.abs() > 0.05).mean()})
    return pd.DataFrame(out)


def accuracy_table(panel: pd.DataFrame) -> pd.DataFrame:
    """同一批样本上比较 Polymarket 和庄家的对数损失 / Brier（只用两边都有价格的行）。"""
    out = []
    for (lg, book), g in panel.groupby(["league", "book"]):
        for when in ("dec", "close"):
            d = g.dropna(subset=[f"pm_{when}", f"book_{when}"])
            if d.empty:
                continue
            pm = d[f"pm_{when}"].clip(0.005, 0.995)
            bk = d[f"book_{when}"].clip(0.005, 0.995)
            y = d["y"]
            ll = lambda p: -(y * np.log(p) + (1 - y) * np.log(1 - p))
            diff = ll(pm) - ll(bk)
            lo, hi = _cluster_ci(diff, d["kickoff_utc"].dt.date)
            out.append({"league": lg, "book": book, "when": when, "n": len(d),
                        "logloss_pm": ll(pm).mean(), "logloss_book": ll(bk).mean(),
                        "diff_pm_minus_book": diff.mean(), "diff_ci_lo": lo, "diff_ci_hi": hi,
                        "brier_pm": ((pm - y) ** 2).mean(), "brier_book": ((bk - y) ** 2).mean()})
    return pd.DataFrame(out)


def logit_fit(y: np.ndarray, X: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """逻辑回归（牛顿法）+ 按组聚类的稳健标准误。"""
    beta = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-(X @ beta)))
        H = X.T @ (X * (p * (1 - p))[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    p = 1 / (1 + np.exp(-(X @ beta)))
    Hinv = np.linalg.inv(X.T @ (X * (p * (1 - p))[:, None]))
    S = pd.DataFrame(X * (y - p)[:, None]).groupby(groups).sum().to_numpy()
    V = Hinv @ (S.T @ S) @ Hinv
    return beta, np.sqrt(np.diag(V))


def information_test(panel: pd.DataFrame) -> pd.DataFrame:
    """结果 y 对 logit(庄家) 和 logit(PM)−logit(庄家) 做逻辑回归：偏差系数 ≈0 说明偏差是噪声，
    ≈1 说明 Polymarket 自己更准。"""
    out = []
    for lg, g0 in panel.groupby("league"):
        for when in ("dec", "close"):
            d = g0.dropna(subset=[f"pm_{when}", f"book_{when}"])
            if len(d) < 50:
                continue
            lb = np.log(d[f"book_{when}"].clip(0.01, 0.99) / (1 - d[f"book_{when}"].clip(0.01, 0.99)))
            lp = np.log(d[f"pm_{when}"].clip(0.01, 0.99) / (1 - d[f"pm_{when}"].clip(0.01, 0.99)))
            X = np.column_stack([np.ones(len(d)), lb.to_numpy(), (lp - lb).to_numpy()])
            try:
                b, se = logit_fit(d["y"].to_numpy(float), X, pd.factorize(d["match_key"])[0])
            except np.linalg.LinAlgError as exc:
                log.warning("回归失败 %s %s：%s", lg, when, exc)
                continue
            out.append({"league": lg, "when": when, "n": len(d), "b_book": b[1], "b_book_se": se[1],
                        "b_gap": b[2], "b_gap_se": se[2]})
    return pd.DataFrame(out)


def convergence_table(panel: pd.DataFrame) -> pd.DataFrame:
    """决策时偏差到收盘收敛了多少：PM 收盘 − PM 决策 对 (庄家决策 − PM 决策) 的斜率。"""
    out = []
    for (lg, book), g in panel.groupby(["league", "book"]):
        d = g.dropna(subset=["pm_dec", "pm_close", "book_dec", "book_close"])
        if len(d) < 30:
            continue
        x = d["book_dec"] - d["pm_dec"]
        y_pm = d["pm_close"] - d["pm_dec"]
        y_bk = d["book_close"] - d["book_dec"]
        slope = float(np.polyfit(x, y_pm, 1)[0])
        out.append({"league": lg, "book": book, "n": len(d), "slope_pm_toward_book": slope,
                    "slope_book_toward_pm": float(np.polyfit(-x, y_bk, 1)[0]),
                    "gap_close_mae": (d["pm_close"] - d["book_close"]).abs().mean(),
                    "gap_dec_mae": x.abs().mean()})
    return pd.DataFrame(out)


def strategy_table(panel: pd.DataFrame, thresholds=(0.0, 0.01, 0.02, 0.03, 0.05), half_spread: float = 0.005,
                   fee_rate: float = 0.05) -> pd.DataFrame:
    """决策时点：庄家公平价 − Polymarket 价 ≥ 阈值就买（吃单价 = 历史价 + 半个价差，再加吃单费）。
    看两件事：真实赛果的回报（噪声大）和相对庄家收盘价的 CLV（噪声小、收敛快）。
    half_spread=0、fee_rate=0 相当于“按中间价、不付费”成交，是挂单策略的上限（没算逆向选择和成交率）。"""
    out = []
    d0 = panel.dropna(subset=["pm_dec", "book_dec"]).copy()
    d0["entry"] = (d0["pm_dec"] + half_spread).clip(0.01, 0.99)
    d0["cost"] = d0["entry"] + d0["entry"].map(lambda p: taker_fee_per_share(p, fee_rate))
    d0["edge_dec"] = d0["book_dec"] - d0["cost"]
    for lg, g in d0.groupby("league"):
        for th in thresholds:
            b = g[g["edge_dec"] >= th]
            if b.empty:
                continue
            roi = (b["y"] - b["cost"]) / b["cost"]
            clv = (b["book_close"] - b["cost"]) / b["cost"]
            lo, hi = _cluster_ci(roi, b["kickoff_utc"].dt.date)
            clo, chi = _cluster_ci(clv, b["kickoff_utc"].dt.date)
            out.append({"league": lg, "threshold": th, "bets": len(b), "games": b["match_key"].nunique(),
                        "avg_edge_dec": b["edge_dec"].mean(), "roi": roi.mean(), "roi_ci_lo": lo, "roi_ci_hi": hi,
                        "clv": clv.mean(), "clv_ci_lo": clo, "clv_ci_hi": chi})
    return pd.DataFrame(out)


def run_e1(ctx, since: str = "2025-08-01", leagues: list[str] | None = None, fidelity_min: int = 30,
           out_dir: Path | None = None, refresh_tokens: bool = False) -> dict:
    from engpoly.runner import load_matches

    out_dir = Path(out_dir or (ctx.cfg.data_dir / "research" / "e1"))
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokens.csv"
    if tok_path.exists() and not refresh_tokens:
        tokens = pd.read_csv(tok_path, dtype={"token_id": str})
    else:
        tokens = collect_tokens(ctx, since, leagues)
        tokens.to_csv(tok_path, index=False)
    log.info("E1 代币 %d 个，比赛 %d 场", len(tokens), tokens["match_key"].nunique() if len(tokens) else 0)
    prices = fetch_histories(tokens, ctx.cfg.data_dir / "research" / "cache" / f"prices_{fidelity_min}m", fidelity_min)
    matches = pd.concat([load_matches(ctx, lg).assign(league=lg) for lg in ctx.leagues(leagues)], ignore_index=True)
    panel = build_panel(tokens, prices, matches, ctx.cfg.get("market.devig_method", "power"))
    panel.to_csv(out_dir / "panel.csv", index=False)
    strat = pd.concat([strategy_table(panel).assign(mode="taker"),
                       strategy_table(panel, half_spread=0.0, fee_rate=0.0).assign(mode="mid_nofee")],
                      ignore_index=True)
    res = {"gaps": gap_table(panel), "accuracy": accuracy_table(panel), "info": information_test(panel),
           "convergence": convergence_table(panel), "strategy": strat}
    for k, v in res.items():
        v.to_csv(out_dir / f"{k}.csv", index=False)
    summary = {"tokens": int(len(tokens)), "games": int(tokens["match_key"].nunique()) if len(tokens) else 0,
               "panel_rows": int(len(panel)), "with_dec": int(panel["pm_dec"].notna().sum()) if len(panel) else 0,
               "with_close": int(panel["pm_close"].notna().sum()) if len(panel) else 0}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return {"summary": summary, **res}
