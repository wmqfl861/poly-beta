"""滚动回测：每 N 天重新拟合，只用当时之前的数据预测之后的比赛；与 Pinnacle 收盘价对比。

输出：
- 概率质量：胜平负 RPS / 对数损失，大小 2.5、双进、亚洲让球的对数损失，对照 Pinnacle 收盘去水概率；
- 融合权重 w：模型 λ 与市场隐含 λ 对数加权，按对数损失选最优；
- 校准表：各类盘口的保序回归（存到 data/models/calibration.json）；
- 下注模拟：按收盘赔率、固定注码，看边际门槛下的收益率与 bootstrap 区间（这是很苛刻的检验）。
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from engpoly.model.calibration import IsotonicCalibrator, log_loss, multiclass_log_loss, rps
from engpoly.model.dixon_coles import fit_dixon_coles, promotion_priors
from engpoly.model.market_implied import devig, implied_lambdas
from engpoly.model.markets import Selection, payoff_matrix
from engpoly.model.score_matrix import dc_matrix

log = logging.getLogger(__name__)

# 回测时对每场比赛都计算这些选择（全部能从比分直接判定输赢）
EVAL_SELECTIONS: dict[str, list[Selection]] = {
    "moneyline": [Selection("home_win"), Selection("draw"), Selection("away_win")],
    "totals": [Selection("total_over", line=L) for L in (0.5, 1.5, 2.5, 3.5, 4.5)],
    "spreads": [Selection("spread", side=s, line=L) for s in ("home", "away") for L in (-1.5, -2.5)],
    "team_totals": [Selection("team_over", side=s, line=L) for s in ("home", "away") for L in (0.5, 1.5, 2.5)],
    "both_teams_to_score": [Selection("btts_yes")],
}


def _season_of(ts: pd.Timestamp) -> str:
    y = ts.year if ts.month >= 7 else ts.year - 1
    return f"{y % 100:02d}{(y + 1) % 100:02d}"


def _prev(code: str) -> str:
    return f"{(int(code[:2]) - 1) % 100:02d}{(int(code[2:]) - 1) % 100:02d}"


def walk_forward(
    matches: pd.DataFrame,
    league: str,
    start: str,
    end: str,
    model_cfg: dict,
    priors_cfg: dict | None = None,
    upper_matches: pd.DataFrame | None = None,
    refit_days: int = 7,
    max_goals: int = 12,
) -> pd.DataFrame:
    m = matches.dropna(subset=["hg", "ag"]).sort_values("date").reset_index(drop=True)
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    test = m[(m["date"] >= start_ts) & (m["date"] < end_ts)]
    if test.empty:
        raise ValueError("回测区间没有比赛")
    sel_pays = {fam: [(s, payoff_matrix(s, max_goals + 1)) for s in sels] for fam, sels in EVAL_SELECTIONS.items()}
    rows = []
    cursor = start_ts
    while cursor < end_ts:
        win = test[(test["date"] >= cursor) & (test["date"] < cursor + pd.Timedelta(days=refit_days))]
        if len(win):
            season = _season_of(cursor)
            cur_teams = sorted(set(m.loc[m["season"] == season, "home"]) | set(m.loc[m["season"] == season, "away"]))
            prev = _prev(season)
            prev_same = set(m.loc[m["season"] == prev, "home"])
            prev_upper = set(upper_matches.loc[upper_matches["season"] == prev, "home"]) if upper_matches is not None else set()
            priors = promotion_priors(league, cur_teams, prev_same, prev_upper, priors_cfg or {})
            try:
                dc = fit_dixon_coles(m, cursor, league, half_life_days=float(model_cfg.get("half_life_days", 240)),
                                     goals_weight=float(model_cfg.get("goals_weight", 0.4)),
                                     ridge=float(model_cfg.get("ridge", 3.0)),
                                     lookback_days=float(model_cfg.get("lookback_days", 1100)),
                                     priors=priors, extra_teams=cur_teams)
            except ValueError as exc:
                log.warning("跳过 %s：%s", cursor.date(), exc)
                cursor += pd.Timedelta(days=refit_days)
                continue
            for _, r in win.iterrows():
                lh, la = dc.lambdas(r["home"], r["away"])
                M = dc_matrix(lh, la, dc.rho, max_goals)
                row = {"date": r["date"], "season": r["season"], "home": r["home"], "away": r["away"],
                       "hg": int(r["hg"]), "ag": int(r["ag"]), "lam_h": lh, "lam_a": la, "rho": dc.rho}
                for fam, lst in sel_pays.items():
                    for s, pay in lst:
                        row[_col(s)] = float((M * pay).sum())
                _add_market(row, r)
                rows.append(row)
        cursor += pd.Timedelta(days=refit_days)
    return pd.DataFrame(rows)


def _col(s: Selection) -> str:
    if s.kind in ("home_win", "draw", "away_win", "btts_yes"):
        return f"p_{s.kind}"
    if s.kind == "total_over":
        return f"p_over_{s.line}"
    if s.kind == "spread":
        return f"p_{s.side}_{s.line}"
    if s.kind == "team_over":
        return f"p_{s.side}_over_{s.line}"
    return f"p_{s.kind}"


def _ok(*xs) -> bool:
    return all(isinstance(x, (int, float)) and np.isfinite(x) and x > 1 for x in xs)


def _add_market(row: dict, r: pd.Series) -> None:
    """庄家基准 → 去水概率。收盘优先 Pinnacle，没有时用 Betfair 交易所（2026/27 起文件里没有 Pinnacle）；
    赛前同理。row 里记下基准来源（mk_source）。"""
    for tag, choices in (("close", (("psc", "pinnacle"), ("bfec", "betfair_ex"))),
                         ("open", (("ps", "pinnacle"), ("bfe", "betfair_ex")))):
        for pre, src in choices:
            h, d, a = r.get(f"{pre}_h"), r.get(f"{pre}_d"), r.get(f"{pre}_a")
            if _ok(h, d, a):
                ph, pd_, pa = devig([h, d, a], "power")
                row.update({f"mk_{tag}_home": ph, f"mk_{tag}_draw": pd_, f"mk_{tag}_away": pa,
                            f"odds_{tag}_home": h, f"odds_{tag}_draw": d, f"odds_{tag}_away": a,
                            f"mk_{tag}_source": src})
                break
    for tag, choices in (("close", ("pc", "bfec")), ("open", ("p", "bfe"))):
        for pre in choices:
            o, u = r.get(f"{pre}_o25"), r.get(f"{pre}_u25")
            if _ok(o, u):
                po, _ = devig([o, u], "multiplicative")
                row.update({f"mk_{tag}_over25": po, f"odds_{tag}_over25": o, f"odds_{tag}_under25": u})
                break
    line = r.get("ahc_line")
    for oh_c, oa_c in (("pc_ahh", "pc_aha"), ("bfec_ahh", "bfec_aha")):
        oh, oa = r.get(oh_c), r.get(oa_c)
        if isinstance(line, (int, float)) and np.isfinite(line) and _ok(oh, oa):
            row.update({"ah_line": float(line), "odds_close_ahh": oh, "odds_close_aha": oa})
            break


@dataclass
class EvalResult:
    table: pd.DataFrame
    n: int


def evaluate(preds: pd.DataFrame) -> EvalResult:
    out = []
    y_idx = np.where(preds["hg"] > preds["ag"], 0, np.where(preds["hg"] == preds["ag"], 1, 2))
    P = preds[["p_home_win", "p_draw", "p_away_win"]].to_numpy()
    out.append({"盘口": "胜平负", "指标": "RPS", "模型": rps(P, y_idx), "样本": len(preds)})
    out.append({"盘口": "胜平负", "指标": "对数损失", "模型": multiclass_log_loss(P, y_idx), "样本": len(preds)})
    if "mk_close_home" in preds:
        mk = preds.dropna(subset=["mk_close_home"])
        yi = np.where(mk["hg"] > mk["ag"], 0, np.where(mk["hg"] == mk["ag"], 1, 2))
        Pm = mk[["p_home_win", "p_draw", "p_away_win"]].to_numpy()
        Pk = mk[["mk_close_home", "mk_close_draw", "mk_close_away"]].to_numpy()
        out[-2].update({"Pinnacle收盘": rps(Pk, yi), "模型(同样本)": rps(Pm, yi), "样本": len(mk)})
        out[-1].update({"Pinnacle收盘": multiclass_log_loss(Pk, yi), "模型(同样本)": multiclass_log_loss(Pm, yi)})
    tot = (preds["hg"] + preds["ag"]).to_numpy()
    y_over = (tot > 2.5).astype(float)
    row = {"盘口": "大小 2.5", "指标": "对数损失", "模型": log_loss(preds["p_over_2.5"], y_over), "样本": len(preds)}
    if "mk_close_over25" in preds:
        mk = preds.dropna(subset=["mk_close_over25"])
        yo = ((mk["hg"] + mk["ag"]) > 2.5).astype(float)
        row.update({"Pinnacle收盘": log_loss(mk["mk_close_over25"], yo), "模型(同样本)": log_loss(mk["p_over_2.5"], yo)})
    out.append(row)
    y_btts = ((preds["hg"] > 0) & (preds["ag"] > 0)).astype(float)
    out.append({"盘口": "双进", "指标": "对数损失", "模型": log_loss(preds["p_btts_yes"], y_btts), "样本": len(preds)})
    y_h15 = ((preds["hg"] - preds["ag"]) >= 2).astype(float)
    out.append({"盘口": "主让 1.5", "指标": "对数损失", "模型": log_loss(preds["p_home_-1.5"], y_h15), "样本": len(preds)})
    y_ho15 = (preds["hg"] > 1.5).astype(float)
    out.append({"盘口": "主队大 1.5", "指标": "对数损失", "模型": log_loss(preds["p_home_over_1.5"], y_ho15), "样本": len(preds)})
    return EvalResult(pd.DataFrame(out), len(preds))


def fit_blend_weight(preds: pd.DataFrame, grid: np.ndarray | None = None, max_goals: int = 12) -> dict:
    """在有收盘赔率的样本上，找使 (胜平负 + 大小 2.5) 对数损失最小的模型权重 w。"""
    mk = preds.dropna(subset=["mk_close_home"]).copy()
    if len(mk) < 200:
        return {"w": None, "n": len(mk)}
    lm = []
    for _, r in mk.iterrows():
        po = r.get("mk_close_over25")
        lm.append(implied_lambdas(r["mk_close_home"], r["mk_close_draw"], r["mk_close_away"],
                                  None if pd.isna(po) else po, rho=r["rho"], max_goals=max_goals))
    mk["lmk_h"], mk["lmk_a"] = [x[0] for x in lm], [x[1] for x in lm]
    y_idx = np.where(mk["hg"] > mk["ag"], 0, np.where(mk["hg"] == mk["ag"], 1, 2))
    y_over = ((mk["hg"] + mk["ag"]) > 2.5).astype(float).to_numpy()
    over_pay = payoff_matrix(Selection("total_over", line=2.5), max_goals + 1)
    grid = grid if grid is not None else np.round(np.arange(0.0, 1.01, 0.05), 2)
    res = []
    for w in grid:
        P, po = [], []
        for _, r in mk.iterrows():
            lh = math.exp(w * math.log(r["lam_h"]) + (1 - w) * math.log(r["lmk_h"]))
            la = math.exp(w * math.log(r["lam_a"]) + (1 - w) * math.log(r["lmk_a"]))
            M = dc_matrix(lh, la, r["rho"], max_goals)
            i, j = np.indices(M.shape)
            P.append([M[i > j].sum(), M[i == j].sum(), M[i < j].sum()])
            po.append(float((M * over_pay).sum()))
        ll = multiclass_log_loss(np.array(P), y_idx) + log_loss(np.array(po), y_over)
        res.append((float(w), ll))
    best = min(res, key=lambda t: t[1])
    return {"w": best[0], "loss": best[1], "curve": res, "n": len(mk)}


def fit_calibration(preds: pd.DataFrame, min_samples: int = 500) -> IsotonicCalibrator:
    cal = IsotonicCalibrator(min_samples=min_samples)
    hg, ag = preds["hg"].to_numpy(), preds["ag"].to_numpy()
    p_all: dict[str, list[np.ndarray]] = {}
    y_all: dict[str, list[np.ndarray]] = {}

    def add(fam: str, p: np.ndarray, y: np.ndarray) -> None:
        p_all.setdefault(fam, []).append(p)
        y_all.setdefault(fam, []).append(y.astype(float))

    add("moneyline", preds["p_home_win"].to_numpy(), hg > ag)
    add("moneyline", preds["p_draw"].to_numpy(), hg == ag)
    add("moneyline", preds["p_away_win"].to_numpy(), hg < ag)
    for L in (0.5, 1.5, 2.5, 3.5, 4.5):
        add("totals", preds[f"p_over_{L}"].to_numpy(), hg + ag > L)
    for L in (-1.5, -2.5):
        add("spreads", preds[f"p_home_{L}"].to_numpy(), hg - ag + L > 0)
    for side, g in (("home", hg), ("away", ag)):
        for L in (0.5, 1.5, 2.5):
            add("team_totals", preds[f"p_{side}_over_{L}"].to_numpy(), g > L)
    add("both_teams_to_score", preds["p_btts_yes"].to_numpy(), (hg > 0) & (ag > 0))
    for fam in p_all:
        cal.fit(fam, np.concatenate(p_all[fam]), np.concatenate(y_all[fam]))
    return cal


def betting_simulation(preds: pd.DataFrame, min_edge: float = 0.03, seed: int = 0) -> pd.DataFrame:
    """对 Pinnacle 收盘赔率按固定 1 单位下注：模型概率 × 赔率 − 1 ≥ min_edge 才下。"""
    bets = []
    for _, r in preds.iterrows():
        hg, ag = r["hg"], r["ag"]
        opts = [("主胜", r.get("p_home_win"), r.get("odds_close_home"), hg > ag),
                ("平", r.get("p_draw"), r.get("odds_close_draw"), hg == ag),
                ("客胜", r.get("p_away_win"), r.get("odds_close_away"), hg < ag),
                ("大2.5", r.get("p_over_2.5"), r.get("odds_close_over25"), hg + ag > 2.5),
                ("小2.5", 1 - r.get("p_over_2.5", np.nan), r.get("odds_close_under25"), hg + ag < 2.5)]
        for name, p, odds, win in opts:
            if p is None or odds is None or pd.isna(p) or pd.isna(odds):
                continue
            if p * odds - 1 >= min_edge:
                bets.append({"market": "胜平负" if name in ("主胜", "平", "客胜") else "大小2.5", "pnl": (odds - 1) if win else -1.0})
    df = pd.DataFrame(bets)
    if df.empty:
        return pd.DataFrame([{"盘口": "全部", "注数": 0}])
    rng = np.random.default_rng(seed)
    rows = []
    for name, g in [("全部", df)] + list(df.groupby("market")):
        pnl = g["pnl"].to_numpy()
        boots = [rng.choice(pnl, len(pnl)).mean() for _ in range(1000)]
        rows.append({"盘口": name, "注数": len(pnl), "收益率": pnl.mean(),
                     "95%区间下限": float(np.percentile(boots, 2.5)), "95%区间上限": float(np.percentile(boots, 97.5))})
    return pd.DataFrame(rows)
