"""真实数据回测。

核心问题只有一个：模型有没有市场还没反映的信息？检验方法：
1. 概率准确度：同一批比赛上，比较模型、Pinnacle 开盘前价格、Pinnacle 收盘价格的 RPS / 对数损失。
2. 线路移动：模型与开盘前价格的差，能否预测“开盘前 → 收盘”的价格移动方向。
3. CLV 模拟：按开盘前价格下注（模型认为有优势时），用收盘去水概率评估每注的期望值。
   收盘线价值长期为正，才说明模型带来了真实优势；放到 Polymarket 上就是“比收盘前的价格更早更准”。

football-data.co.uk 的 PSH/PSD/PSA 是网站采集时的 Pinnacle 价格（周末比赛一般在周五采集），
PSCH/PSCD/PSCA 是收盘价格。
"""
from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ..model.blend import shrink_totals
from ..model.dixon_coles import fit_dixon_coles
from ..model.market_implied import devig_power, devig_shin
from ..model.markets import Market, fair_value, one_x_two
from ..model.scoreline import score_matrix
from .metrics import calibration_table, outcome_index, rps

OUTCOMES = ("home", "draw", "away")


@dataclass
class FitParams:
    # 下面六个都可以是一个数，也可以是 {联赛: 值}（两个联赛一起拟合，各用各的超参数）
    half_life_days: float | dict = 240.0
    xg_weight: float | dict = 0.5
    prior_sd: float | dict = 0.30
    level_half_life_days: float | dict | None = None  # 联赛进球水平的半衰期（None = 用优化器给的截距）
    mkt_weight: float | dict = 0.0  # 拟合目标里收盘价反推预期进球的权重（市场评分），需要 add_market_implied
    level_from_goals: bool | dict = False  # 联赛进球水平只用实际进球估（需要 level_half_life_days）
    stretch: dict | None = None  # 按联赛的强弱拉伸系数 β：log(λ/μ) 乘 (1+β)、总进球不变（模型把强弱差压扁时用）


# ----------------------------------------------------------------------------
# 1. 滚动预测
# ----------------------------------------------------------------------------

def stretch_rates(lam: float, mu: float, beta: float) -> tuple[float, float]:
    """把两队强弱差（log λ/μ）放大 (1+β) 倍，总进球 λ+μ 不变。β>0 = 模型把强弱差压扁了，拉开一点。"""
    if not beta:
        return lam, mu
    t, r = lam + mu, (lam / mu) ** (1.0 + beta)
    return t * r / (1.0 + r), t / (1.0 + r)


def walk_forward_predict(
    df: pd.DataFrame,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp | None = None,
    refit_every_days: int = 7,
    fit: FitParams | None = None,
    max_goals: int = 10,
) -> pd.DataFrame:
    fit = fit or FitParams()
    d = df.copy()
    d["date"] = pd.to_datetime(d["date"])
    if "league" not in d:
        d["league"] = "L"
    d = d.sort_values("date")
    start = pd.Timestamp(start)
    test = d[d["date"] >= start]
    if end is not None:
        test = test[test["date"] < pd.Timestamp(end)]
    rows, model, cursor = [], None, start
    last = test["date"].max() if len(test) else start
    while cursor <= last:
        window_end = cursor + pd.Timedelta(days=refit_every_days)
        batch = test[(test["date"] >= cursor) & (test["date"] < window_end)]
        if not batch.empty:
            model = fit_dixon_coles(
                d, ref_date=cursor, half_life_days=fit.half_life_days, xg_weight=fit.xg_weight,
                prior_sd=fit.prior_sd, init=model, level_half_life_days=fit.level_half_life_days, mkt_weight=fit.mkt_weight,
                level_from_goals=fit.level_from_goals,
            )
            for idx, r in batch.iterrows():
                lam, mu = stretch_rates(*model.rates(r["home"], r["away"], r["league"]), (fit.stretch or {}).get(r["league"], 0.0))
                rho = model.league_rho(r["league"])
                P = score_matrix(lam, mu, rho, max_goals=max_goals)
                ph, pdr, pa = one_x_two(P)
                rows.append(
                    {
                        "idx": idx, "date": r["date"], "league": r["league"], "home": r["home"], "away": r["away"],
                        "hg": r["hg"], "ag": r["ag"], "lam": lam, "mu": mu, "rho": rho,
                        "t_bar": model.info.get("mean_total", {}).get(r["league"]),
                        "p_home": ph, "p_draw": pdr, "p_away": pa,
                        "p_over": fair_value(P, Market("total", 2.5)), "p_btts": fair_value(P, Market("btts")),
                    }
                )
        cursor = window_end
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 2. 挂上市场价格
# ----------------------------------------------------------------------------

def _devig_rows(odds: np.ndarray, fn) -> np.ndarray:
    out = np.full(odds.shape, np.nan)
    ok = np.all(np.isfinite(odds) & (odds > 1.0), axis=1)
    for i in np.where(ok)[0]:
        try:
            out[i] = fn(odds[i])
        except (ValueError, RuntimeError):
            pass
    return out


# 市场基准的取价顺序：Pinnacle → Betfair 交易所 → 市场平均（football-data 从 2025/26 中途起不再有 Pinnacle）
MARKET_SOURCES = {
    "o_open": [("pinnacle", ["ps_h", "ps_d", "ps_a"]), ("betfair", ["bfe_h", "bfe_d", "bfe_a"]), ("average", ["avg_h", "avg_d", "avg_a"])],
    "o_close": [("pinnacle", ["psc_h", "psc_d", "psc_a"]), ("betfair", ["bfec_h", "bfec_d", "bfec_a"]), ("average", ["avgc_h", "avgc_d", "avgc_a"])],
    "ou_open": [("pinnacle", ["p_over25", "p_under25"]), ("betfair", ["bfe_over25", "bfe_under25"]), ("average", ["avg_over25", "avg_under25"])],
    "ou_close": [("pinnacle", ["pc_over25", "pc_under25"]), ("betfair", ["bfec_over25", "bfec_under25"]), ("average", ["avgc_over25", "avgc_under25"])],
}


# 交易所赔率是“最优可买价”：流动性好时三项倒数之和约 1.00–1.03；意乙开盘前常见 1.3、甚至 2.6
# （没人挂单），去水后会得出离谱的概率（如大 2.5 = 0.89），这种行改用下一个来源。
MAX_OVERROUND = {"betfair": 1.05}


def _cols(df: pd.DataFrame, sources: list[tuple[str, list[str]]]) -> tuple[np.ndarray, np.ndarray]:
    """按顺序取第一组完整（且都 > 1、倒数之和不离谱）的赔率，返回 (赔率矩阵, 每行的来源名)。"""
    out = np.full((len(df), len(sources[0][1])), np.nan)
    src = np.full(len(df), None, dtype=object)
    for name, cols in sources:
        a = np.column_stack([pd.to_numeric(df.get(c, pd.Series(np.nan, index=df.index)), errors="coerce") for c in cols])
        ok = np.all(np.isfinite(a) & (a > 1.0), axis=1) & (src == None)  # noqa: E711
        if name in MAX_OVERROUND:
            with np.errstate(divide="ignore", invalid="ignore"):
                ok &= np.nan_to_num((1.0 / a).sum(axis=1), nan=np.inf) <= MAX_OVERROUND[name]
        out[ok], src[ok] = a[ok], name
    return out, src


def attach_market(pred: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    src = df.loc[pred["idx"].to_numpy()]
    out = pred.copy()
    o_open, s_open = _cols(src, MARKET_SOURCES["o_open"])
    o_close, s_close = _cols(src, MARKET_SOURCES["o_close"])
    ou_open, _ = _cols(src, MARKET_SOURCES["ou_open"])
    ou_close, _ = _cols(src, MARKET_SOURCES["ou_close"])
    q_open, q_close = _devig_rows(o_open, devig_shin), _devig_rows(o_close, devig_shin)
    qo_open, qo_close = _devig_rows(ou_open, devig_power), _devig_rows(ou_close, devig_power)
    for k, name in enumerate(OUTCOMES):
        out[f"o_open_{name}"], out[f"o_close_{name}"] = o_open[:, k], o_close[:, k]
        out[f"q_open_{name}"], out[f"q_close_{name}"] = q_open[:, k], q_close[:, k]
    out["o_open_over"], out["o_open_under"] = ou_open[:, 0], ou_open[:, 1]
    out["q_open_over"], out["q_close_over"] = qo_open[:, 0], qo_close[:, 0]
    out["mkt_src_open"], out["mkt_src_close"] = s_open, s_close
    for c in ("season", "xg_src"):
        if c in src:
            out[c] = src[c].to_numpy()
    return out


# ----------------------------------------------------------------------------
# 3. 平局膨胀与对数池化（用校准期拟合，测试期使用）
# ----------------------------------------------------------------------------

def apply_draw_inflation(P3: np.ndarray, theta: float) -> np.ndarray:
    """对 1X2 而言，平局膨胀等价于：H、A 乘 (1−θ)，D 变成 (1−θ)D + θ。"""
    out = (1.0 - theta) * P3
    out[:, 1] += theta
    return out


def fit_draw_inflation(pred: pd.DataFrame, grid: np.ndarray | None = None) -> dict[str, float]:
    grid = np.linspace(-0.06, 0.15, 43) if grid is None else grid
    res = {}
    for lg, g in pred.groupby("league"):
        y = outcome_index(g.hg, g.ag)
        P3 = g[["p_home", "p_draw", "p_away"]].to_numpy()
        ll = [np.sum(np.log(np.clip(apply_draw_inflation(P3, t)[np.arange(len(y)), y], 1e-12, None))) for t in grid]
        res[lg] = float(grid[int(np.argmax(ll))])
    return res


def _probs(lam: float, mu: float, rho: float, max_goals: int = 10) -> tuple[float, ...]:
    P = score_matrix(lam, mu, rho, max_goals=max_goals)
    return (*one_x_two(P), fair_value(P, Market("total", 2.5)), fair_value(P, Market("btts")))


def apply_total_shrink(pred: pd.DataFrame, shrink: dict[str, float]) -> pd.DataFrame:
    """按联赛收缩总进球后重算全部概率（比分矩阵保持一致）。"""
    out = pred.copy()
    cols = ["p_home", "p_draw", "p_away", "p_over", "p_btts"]
    for lg, k in shrink.items():
        for i in out.index[(out["league"] == lg).to_numpy()]:
            lam, mu = shrink_totals(out.at[i, "lam"], out.at[i, "mu"], out.at[i, "t_bar"], k)
            out.loc[i, ["lam", "mu"] + cols] = [lam, mu, *_probs(lam, mu, out.at[i, "rho"])]
    return out


def fit_total_shrink(cal: pd.DataFrame, grid=np.linspace(0.0, 1.0, 21)) -> dict[str, float]:
    """校准期里按联赛选 k，使大 2.5 的对数损失最小。"""
    out = {}
    for lg, g in cal.dropna(subset=["t_bar"]).groupby("league"):
        y = ((g["hg"] + g["ag"]) > 2.5).astype(float).to_numpy()
        best = (np.inf, 1.0)
        for k in grid:
            p = np.array([fair_value(score_matrix(*shrink_totals(lm, m, tb, k), rh, max_goals=10), Market("total", 2.5))
                          for lm, m, tb, rh in zip(g["lam"], g["mu"], g["t_bar"], g["rho"])])
            best = min(best, (float(np.mean(_ll_binary(p, y))), float(k)))
        out[lg] = best[1]
    return out


def with_draw_adjustment(pred: pd.DataFrame, theta: dict[str, float]) -> pd.DataFrame:
    out = pred.copy()
    for lg, t in theta.items():
        m = out["league"] == lg
        out.loc[m, ["p_home", "p_draw", "p_away"]] = apply_draw_inflation(out.loc[m, ["p_home", "p_draw", "p_away"]].to_numpy(), t)
    return out


def pool_1x2(p: np.ndarray, q: np.ndarray, w: float) -> np.ndarray:
    z = w * np.log(np.clip(p, 1e-9, None)) + (1 - w) * np.log(np.clip(q, 1e-9, None))
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def pool_binary(p: np.ndarray, q: np.ndarray, w: float) -> np.ndarray:
    lg = lambda x: np.log(np.clip(x, 1e-9, 1 - 1e-9) / np.clip(1 - x, 1e-9, 1 - 1e-9))  # noqa: E731
    return 1.0 / (1.0 + np.exp(-(w * lg(p) + (1 - w) * lg(q))))


def fit_pool_weight(pred: pd.DataFrame, grid: np.ndarray | None = None) -> float:
    """模型与开盘前价格的对数池化权重：w=0 完全信市场，w=1 完全信模型。"""
    grid = np.linspace(0.0, 1.0, 21) if grid is None else grid
    m = pred[[f"q_open_{k}" for k in OUTCOMES]].notna().all(axis=1)
    g = pred[m]
    if g.empty:
        return 0.0
    y = outcome_index(g.hg, g.ag)
    P = g[["p_home", "p_draw", "p_away"]].to_numpy()
    Q = g[[f"q_open_{k}" for k in OUTCOMES]].to_numpy()
    ll = [np.sum(np.log(pool_1x2(P, Q, w)[np.arange(len(y)), y])) for w in grid]
    return float(grid[int(np.argmax(ll))])


# ----------------------------------------------------------------------------
# 4. 评估
# ----------------------------------------------------------------------------

def _ll_binary(p, y):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def evaluate(pred: pd.DataFrame) -> pd.DataFrame:
    """同一批比赛上比较 模型 / 开盘前 / 收盘。"""
    rows = []
    for lg, g in [("全部", pred)] + list(pred.groupby("league")):
        m = g[[f"q_open_{k}" for k in OUTCOMES] + [f"q_close_{k}" for k in OUTCOMES]].notna().all(axis=1)
        h = g[m]
        row = {"联赛": lg, "场次": int(len(h))}
        if len(h):
            y = outcome_index(h.hg, h.ag)
            for tag, cols in (("模型", ["p_home", "p_draw", "p_away"]),
                              ("开盘前", [f"q_open_{k}" for k in OUTCOMES]),
                              ("收盘", [f"q_close_{k}" for k in OUTCOMES])):
                P = h[cols].to_numpy()
                row[f"RPS {tag}"] = float(np.mean(rps(P, y)))
                row[f"对数损失 {tag}"] = float(np.mean(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None))))
        mo = g[["q_open_over", "q_close_over"]].notna().all(axis=1)
        k = g[mo]
        row["大小场次"] = int(len(k))
        if len(k):
            yo = ((k.hg + k.ag) > 2.5).astype(float).to_numpy()
            for tag, col in (("模型", "p_over"), ("开盘前", "q_open_over"), ("收盘", "q_close_over")):
                row[f"大2.5 对数损失 {tag}"] = float(np.mean(_ll_binary(k[col].to_numpy(), yo)))
        rows.append(row)
    return pd.DataFrame(rows)


def line_move_test(pred: pd.DataFrame) -> pd.DataFrame:
    """模型与开盘前的分歧，是否预示了开盘前 → 收盘的移动方向（相关系数与回归斜率）。"""
    rows = []
    for lg, g in [("全部", pred)] + list(pred.groupby("league")):
        for name, pm, qo, qc in (("主胜", "p_home", "q_open_home", "q_close_home"),
                                 ("平局", "p_draw", "q_open_draw", "q_close_draw"),
                                 ("客胜", "p_away", "q_open_away", "q_close_away"),
                                 ("大2.5", "p_over", "q_open_over", "q_close_over")):
            h = g[[pm, qo, qc]].dropna()
            if len(h) < 30:
                continue
            x = (h[pm] - h[qo]).to_numpy()
            yv = (h[qc] - h[qo]).to_numpy()
            slope = float(np.dot(x - x.mean(), yv - yv.mean()) / max(np.dot(x - x.mean(), x - x.mean()), 1e-12))
            rows.append({"联赛": lg, "盘口": name, "样本": len(h), "相关系数": float(np.corrcoef(x, yv)[0, 1]), "斜率": slope})
    return pd.DataFrame(rows)


def clv_simulation(
    pred: pd.DataFrame, edge_min: float = 0.03, w: float | None = None, edge_max: float = 0.25
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按开盘前价格平注 1 单位；CLV = 开盘前赔率 × 收盘去水概率 − 1。

    w=None 只用模型；给定 w 时把模型和开盘前价格做对数池化后再判断优势。
    期望值超过 edge_max 的机会视为模型漏信息，不下注。
    """
    bets = []
    g = pred.dropna(subset=[f"o_open_{k}" for k in OUTCOMES] + [f"q_open_{k}" for k in OUTCOMES] + [f"q_close_{k}" for k in OUTCOMES])
    if len(g):
        P = g[["p_home", "p_draw", "p_away"]].to_numpy()
        Q = g[[f"q_open_{k}" for k in OUTCOMES]].to_numpy()
        probs = P if w is None else pool_1x2(P, Q, w)
        y = outcome_index(g.hg, g.ag)
        for i, (_, r) in enumerate(g.iterrows()):
            for k, name in enumerate(OUTCOMES):
                o = r[f"o_open_{name}"]
                ev = probs[i, k] * o - 1
                if edge_min <= ev <= edge_max:
                    bets.append({"date": r.date, "league": r.league, "home": r.home, "away": r.away, "盘口": "胜平负",
                                 "选择": name, "赔率": o, "p": probs[i, k], "ev": ev,
                                 "clv": o * r[f"q_close_{name}"] - 1, "pnl": (o - 1) if y[i] == k else -1.0})
    g2 = pred.dropna(subset=["o_open_over", "o_open_under", "q_open_over", "q_close_over"])
    if len(g2):
        po = g2["p_over"].to_numpy() if w is None else pool_binary(g2["p_over"].to_numpy(), g2["q_open_over"].to_numpy(), w)
        for i, (_, r) in enumerate(g2.iterrows()):
            over = (r.hg + r.ag) > 2.5
            for side, p, o, qc, won in (("over", po[i], r.o_open_over, r.q_close_over, over),
                                        ("under", 1 - po[i], r.o_open_under, 1 - r.q_close_over, not over)):
                ev = p * o - 1
                if edge_min <= ev <= edge_max:
                    bets.append({"date": r.date, "league": r.league, "home": r.home, "away": r.away, "盘口": "大小2.5",
                                 "选择": side, "赔率": o, "p": p, "ev": ev, "clv": o * qc - 1, "pnl": (o - 1) if won else -1.0})
    bets = pd.DataFrame(bets)
    if bets.empty:
        return bets, pd.DataFrame()
    summary = (
        bets.groupby(["盘口", "league"])
        .agg(注数=("clv", "size"), 平均CLV=("clv", "mean"), CLV标准差=("clv", "std"), ROI=("pnl", "mean"), 平均优势=("ev", "mean"))
        .reset_index()
    )
    summary["CLV t值"] = summary["平均CLV"] / (summary["CLV标准差"] / np.sqrt(summary["注数"]))
    return bets, summary


# ----------------------------------------------------------------------------
# 5. 调参与总流程
# ----------------------------------------------------------------------------

def tune(df: pd.DataFrame, start, end, grid: dict[str, list], refit_every_days: int = 14) -> pd.DataFrame:
    keys = list(grid)
    rows = []
    for combo in itertools.product(*[grid[k] for k in keys]):
        fit = FitParams(**dict(zip(keys, combo)))
        pred = walk_forward_predict(df, start, end, refit_every_days, fit)
        if pred.empty:
            continue
        y = outcome_index(pred.hg, pred.ag)
        P = pred[["p_home", "p_draw", "p_away"]].to_numpy()
        yo = ((pred.hg + pred.ag) > 2.5).astype(float).to_numpy()
        rows.append({**asdict(fit), "场次": len(pred),
                     "对数损失_1x2": float(np.mean(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None)))),
                     "RPS": float(np.mean(rps(P, y))),
                     "对数损失_大2.5": float(np.mean(_ll_binary(pred.p_over.to_numpy(), yo)))})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["目标"] = out["对数损失_1x2"] + out["对数损失_大2.5"]
        out = out.sort_values("目标").reset_index(drop=True)
    return out


def run_backtest(
    df: pd.DataFrame,
    start: str,
    calib_end: str,
    end: str | None = None,
    fit: FitParams | None = None,
    refit_every_days: int = 7,
    edge_min: float = 0.03,
    edge_max: float = 0.25,
    total_shrink: bool = True,
) -> dict:
    """start ~ calib_end 为校准期（拟合总进球收缩 k、平局膨胀 θ 和池化权重 w），calib_end 之后为测试期。"""
    fit = fit or FitParams()
    pred = attach_market(walk_forward_predict(df, start, end, refit_every_days, fit), df)
    shrink = fit_total_shrink(pred[pred["date"] < pd.Timestamp(calib_end)]) if total_shrink else {}
    pred = apply_total_shrink(pred, shrink)
    cal = pred[pred["date"] < pd.Timestamp(calib_end)]
    test = pred[pred["date"] >= pd.Timestamp(calib_end)]
    theta = fit_draw_inflation(cal) if len(cal) else {}
    cal_adj, test_adj = with_draw_adjustment(cal, theta), with_draw_adjustment(test, theta)
    w = fit_pool_weight(cal_adj)
    bets_m, sum_m = clv_simulation(test_adj, edge_min, None, edge_max)
    bets_p, sum_p = clv_simulation(test_adj, edge_min, w, edge_max)
    calib = {
        name: calibration_table(test_adj[col].to_numpy(), y)
        for name, col, y in (
            ("主胜", "p_home", (test_adj.hg > test_adj.ag).astype(float).to_numpy()),
            ("平局", "p_draw", (test_adj.hg == test_adj.ag).astype(float).to_numpy()),
            ("大2.5", "p_over", ((test_adj.hg + test_adj.ag) > 2.5).astype(float).to_numpy()),
        )
    } if len(test_adj) else {}
    return {
        "fit": asdict(fit), "start": start, "calib_end": calib_end, "end": end, "edge_min": edge_min,
        "n_pred": len(pred), "n_test": len(test_adj), "draw_theta": theta, "pool_w": w, "total_shrink": shrink,
        "eval_raw": evaluate(test), "eval_adj": evaluate(test_adj), "line_move": line_move_test(test_adj),
        "bets_model": bets_m, "summary_model": sum_m, "bets_pooled": bets_p, "summary_pooled": sum_p,
        "calibration": calib, "pred": pd.concat([cal_adj, test_adj]),
    }


def _md(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "（无数据）"
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: f"{v:.4f}")
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "| " + " | ".join("---" for _ in d.columns) + " |"
    body = ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def verdict(summary: pd.DataFrame) -> list[str]:
    if summary is None or summary.empty:
        return ["（无下注）"]
    out = []
    for r in summary.to_dict("records"):
        t, clv = r["CLV t值"], r["平均CLV"]
        tag = "显著为正" if (clv > 0 and t > 2) else ("为正但不显著" if clv > 0 else "为负")
        out.append(f"- {r['盘口']} / {r['league']}：{r['注数']} 注，平均 CLV {clv:+.4f}（t={t:.2f}），{tag}")
    return out


def _source_lines(pred: pd.DataFrame) -> list[str]:
    """市场基准和 xG 的来源构成（按赛季），让读报告的人知道每段时间比的是谁。"""
    if "mkt_src_close" not in pred or "season" not in pred:
        return []
    t = pd.crosstab(pred["season"], pred["mkt_src_close"].fillna("缺失"))
    lines = ["- 市场基准（收盘价）来源，按赛季计场次：", "", _md(t.reset_index())]
    if "xg_src" in pred:
        x = pd.crosstab(pred["season"], pred["xg_src"].fillna("无"))
        lines += ["", "- xG 来源（real = football-data 真实 xG，proxy = 射门型代理）：", "", _md(x.reset_index())]
    return lines


def write_report(res: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res["pred"].to_csv(out / "predictions.csv", index=False)
    res["bets_model"].to_csv(out / "bets_model.csv", index=False)
    res["bets_pooled"].to_csv(out / "bets_pooled.csv", index=False)
    lines = [
        "# 回测报告",
        "",
        f"- 预测场次 {res['n_pred']}，其中测试期 {res['n_test']} 场；校准期 {res['start']} 至 {res['calib_end']}，测试期从 {res['calib_end']} 开始",
        f"- 模型参数：{res['fit']}；下注门槛：开盘前价格下期望值 ≥ {res['edge_min']:.0%}",
        f"- 总进球收缩 k（校准期拟合，1 = 不收缩；scan 用 --shrink-a / --shrink-b 填入）：{ {k: round(v, 2) for k, v in res.get('total_shrink', {}).items()} }",
        f"- 平局膨胀 θ（校准期拟合）：{ {k: round(v, 3) for k, v in res['draw_theta'].items()} }",
        f"- 模型与开盘前价格的对数池化权重 w：{res['pool_w']:.2f}（0 = 完全信市场，1 = 完全信模型）",
        *_source_lines(res["pred"]),
        "",
        "## 1. 概率准确度（测试期，加平局调整后；越小越好）",
        "",
        _md(res["eval_adj"]),
        "",
        "## 2. 线路移动：模型与开盘前的分歧能否预示收盘方向（相关系数 > 0 说明模型提前看到了信息）",
        "",
        _md(res["line_move"]),
        "",
        "## 3. CLV 模拟：只用模型",
        "",
        _md(res["summary_model"]),
        "",
        *verdict(res["summary_model"]),
        "",
        "## 4. CLV 模拟：模型与开盘前价格池化",
        "",
        _md(res["summary_pooled"]),
        "",
        *verdict(res["summary_pooled"]),
        "",
        "## 5. 校准表（测试期）",
        "",
    ]
    for name, t in res["calibration"].items():
        lines += [f"### {name}", "", _md(t.assign(bin=t["bin"].astype(str))), ""]
    lines += [
        "## 怎么读这份报告",
        "",
        "- 模型的 RPS / 对数损失接近“收盘”、明显好于“开盘前”，说明模型捕捉到了开盘后才被市场消化的信息。",
        "- 线路移动相关系数为正，说明模型里有开盘前价格没有的信息；但只有第 3、4 节的平均 CLV 也为正，",
        "  才说明这些信息大到足以抵消模型自身的误差。",
        "- 实际 ROI 噪声很大，几百注内主要看平均 CLV 和 t 值；t > 2 才算统计上站得住。",
        "- 期望值高得离谱的下注（默认超过 25%）多半是模型漏掉了信息（如伤停），已被剔除。",
    ]
    path = out / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
