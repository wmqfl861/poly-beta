"""绩效报告（T13）与实盘闸门（T14）。

- 只统计本版本（engine_version ≥ ENGINE_VERSION）下、已结算且有成交的订单；paper 只计按成交记录判定（trade）的单
  （v1.2 起；v1.1 用价格历史判成交，有假成交，不计）。
- 一注 = 同一模式下同一比赛的同一代币：多次下单合并，按成交股数加权。
- CLV（每股）= 收盘价 − 成交均价 − 每股手续费（吃单）。收盘价（v1.2，runner.closing_price_with_source）：影子收盘记录（价差 ≤ 4 分）→ 开球前 30 分钟内最后一条合格的 pre_close → 没有影子记录才用价格历史开球前 5 分钟的点；
  有影子记录但盘口太薄时没有收盘价，不计 CLV。
- 成交率按注算（同一比赛同一代币），另给在簿小时数。
- 置信区间：按比赛聚类的 bootstrap（同一场比赛的几注高度相关，不能当独立样本）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from engpoly import ENGINE_VERSION
from engpoly.reports.report import _md_table
from engpoly.storage import DB

FAMILY_CN = {"moneyline": "胜平负", "spreads": "让球", "totals": "全场大小球", "team_totals": "单队大小球",
             "both_teams_to_score": "双进"}


def _ver(v) -> tuple:
    try:
        return tuple(int(x) for x in str(v).split("."))
    except (TypeError, ValueError):
        return (0,)


def load_bets(db: DB, mode: str, *, min_version: str = ENGINE_VERSION, fill_rule: str | None = "trade") -> pd.DataFrame:
    df = db.query("SELECT * FROM orders WHERE mode=? AND settled_utc IS NOT NULL AND pnl IS NOT NULL", (mode,))
    if df.empty:
        return pd.DataFrame()
    df = df[df["engine_version"].map(lambda v: _ver(v) >= _ver(min_version)).astype(bool)]
    if mode == "paper" and fill_rule:
        df = df[df["fill_rule"] == fill_rule]
    df = df[df["filled_size"].fillna(0) > 0]
    if df.empty:
        return pd.DataFrame()
    df = df.assign(fee=df["fee_per_share"].fillna(0.0).astype(float), filled=df["filled_size"].astype(float),
                   price=df["price"].astype(float))
    rows = []
    for (mk, tok), g in df.groupby(["match_key", "token_id"]):
        sh = float(g["filled"].sum())
        avg_price = float((g["filled"] * g["price"]).sum() / sh)
        fee = float((g["filled"] * g["fee"]).sum() / sh)
        cost = sh * (avg_price + fee)
        pnl = float(g["pnl"].astype(float).sum())
        closing = g["closing_price"].dropna()
        closing = float(closing.iloc[0]) if len(closing) else None
        csrc = g["closing_source"].dropna() if "closing_source" in g else pd.Series(dtype=str)
        csrc = str(csrc.iloc[0]) if len(csrc) else ("" if closing is None else "旧口径")
        kinds = set(g["order_kind"].fillna("maker"))
        pb = pd.to_numeric(g["p_book"], errors="coerce") if "p_book" in g else pd.Series(dtype=float)
        p_book = float((g["filled"] * pb).sum() / sh) if len(pb) and pb.notna().all() else None
        p_mod = float((g["filled"] * g["p_model"].astype(float)).sum() / sh)
        pricing = str(g["pricing"].dropna().iloc[0]) if "pricing" in g and g["pricing"].notna().any() else "market"
        rows.append({
            "match_key": mk, "token_id": tok, "league": str(g["league"].dropna().iloc[0]) if g["league"].notna().any() else "",
            "market_type": str(g["market_type"].iloc[0]), "label": str(g["label"].iloc[0]),
            "order_kind": kinds.pop() if len(kinds) == 1 else "mixed", "n_orders": int(len(g)),
            "shares": sh, "avg_price": avg_price, "fee": fee, "stake": cost, "pnl": pnl,
            "payout": (pnl + cost) / sh,
            "p_model": p_mod, "p_book": p_book, "pricing": pricing, "gap_bucket": gap_bucket(p_mod, p_book),
            "closing": closing, "closing_source": csrc, "clv": None if closing is None else closing - avg_price - fee,
            "kickoff_utc": str(g["kickoff_utc"].iloc[0]),
        })
    return pd.DataFrame(rows)


def gap_bucket(p_model: float, p_book: float | None) -> str:
    """模型概率与 Pinnacle 参考概率的差距分档（看模型和庄家意见不同时，谁对）。"""
    if p_book is None or pd.isna(p_book):
        return "无 Pinnacle 参考"
    d = abs(p_model - p_book)
    return "差 < 2.5 点" if d < 0.025 else "差 2.5–5 点" if d < 0.05 else "差 5–10 点" if d < 0.10 else "差 ≥ 10 点"


def cluster_bootstrap(bets: pd.DataFrame, col: str = "clv", n: int = 2000, seed: int = 0,
                      level: float = 0.95) -> tuple[float | None, float | None, float | None]:
    """按比赛聚类的 bootstrap：返回 (均值, 下限, 上限)。"""
    b = bets.dropna(subset=[col]) if not bets.empty else bets
    if b.empty:
        return None, None, None
    groups = [g[col].to_numpy(dtype=float) for _, g in b.groupby("match_key")]
    mean = float(b[col].astype(float).mean())
    if len(groups) < 2:
        return mean, None, None
    rng = np.random.default_rng(seed)
    sums = np.array([g.sum() for g in groups])
    cnts = np.array([len(g) for g in groups])
    idx = rng.integers(0, len(groups), size=(n, len(groups)))
    means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    a = (1 - level) / 2
    return mean, float(np.quantile(means, a)), float(np.quantile(means, 1 - a))


def summarize(bets: pd.DataFrame, by: list[str] | None = None, seed: int = 0) -> pd.DataFrame:
    if bets.empty:
        return pd.DataFrame()
    groups = [("全部", bets)] if not by else [(" / ".join(str(x) for x in (k if isinstance(k, tuple) else (k,))), g)
                                              for k, g in bets.groupby(by)]
    rows = []
    for name, g in groups:
        mean, lo, hi = cluster_bootstrap(g, seed=seed)
        rows.append({
            "分组": FAMILY_CN.get(name, name), "注数": len(g), "比赛数": g["match_key"].nunique(),
            "投入": round(float(g["stake"].sum()), 2), "盈亏": round(float(g["pnl"].sum()), 2),
            "ROI": round(float(g["pnl"].sum() / g["stake"].sum()), 4) if g["stake"].sum() > 0 else None,
            "平均CLV": None if mean is None else round(mean, 4),
            "CLV下限": None if lo is None else round(lo, 4), "CLV上限": None if hi is None else round(hi, 4),
            "命中率": round(float(g["payout"].mean()), 4), "平均成交价": round(float(g["avg_price"].mean()), 4),
            "平均模型概率": round(float(g["p_model"].mean()), 4),
        })
    return pd.DataFrame(rows)


def _settled_orders(db: DB, mode: str, min_version: str, fill_rule: str | None) -> pd.DataFrame:
    df = db.query("SELECT * FROM orders WHERE mode=? AND settled_utc IS NOT NULL "
                  "AND status NOT IN ('paper_unresolved','live_unresolved','skipped_too_late')", (mode,))
    if df.empty:
        return df
    df = df[df["engine_version"].map(lambda v: _ver(v) >= _ver(min_version)).astype(bool)]
    if mode == "paper" and fill_rule and "fill_rule" in df:
        df = df[df["fill_rule"] == fill_rule]
    return df


def _hours_on_book(r) -> float:
    """一行订单在簿的小时数：下单到撤单 / 过期；成交了的到确认成交；都没有时到开球前 2 分钟。"""
    t0 = pd.Timestamp(r["created_utc"])
    t0 = t0.tz_localize("UTC") if t0.tzinfo is None else t0
    end = None
    for col in ("cancelled_utc", "fill_checked_utc"):
        v = r.get(col)
        if isinstance(v, str) and v:
            end = pd.Timestamp(v)
            break
    if end is None:
        end = pd.Timestamp(r["kickoff_utc"]) - pd.Timedelta(minutes=2)
    end = end.tz_localize("UTC") if end.tzinfo is None else end
    if r.get("order_kind") == "taker":
        return 0.0
    return max(0.0, (end - t0).total_seconds() / 3600)


def fill_rate(db: DB, mode: str, min_version: str = ENGINE_VERSION, fill_rule: str | None = "trade") -> tuple[int, int]:
    """已结算的注里有成交的注数、总注数。一注 = 同一比赛同一代币（反复挂撤的多行订单算一注，审核 P16）。"""
    d = fill_rate_detail(db, mode, min_version, fill_rule)
    return d["filled_bets"], d["bets"]


def fill_rate_detail(db: DB, mode: str, min_version: str = ENGINE_VERSION, fill_rule: str | None = "trade") -> dict:
    df = _settled_orders(db, mode, min_version, fill_rule)
    if df.empty:
        return {"bets": 0, "filled_bets": 0, "orders": 0, "hours_on_book": 0.0, "median_hours_per_bet": None}
    df = df.assign(filled=(df["filled_size"].fillna(0) > 0), hours=[_hours_on_book(r) for _, r in df.iterrows()])
    g = df.groupby(["match_key", "token_id"]).agg(filled=("filled", "max"), hours=("hours", "sum"))
    return {"bets": int(len(g)), "filled_bets": int(g["filled"].sum()), "orders": int(len(df)),
            "hours_on_book": round(float(g["hours"].sum()), 2),
            "median_hours_per_bet": round(float(g["hours"].median()), 2) if len(g) else None}


def fill_rate_table(db: DB, mode: str, min_version: str = ENGINE_VERSION, fill_rule: str | None = "trade") -> pd.DataFrame:
    """按盘口类别、挂单 / 吃单统计已结算的注的成交率（按注，不按订单行），以及在簿小时数。"""
    df = _settled_orders(db, mode, min_version, fill_rule)
    if df.empty:
        return df
    df = df.assign(filled=(df["filled_size"].fillna(0) > 0).astype(int), hours=[_hours_on_book(r) for _, r in df.iterrows()],
                   order_kind=df["order_kind"].fillna("maker"))
    bets = (df.groupby(["match_key", "token_id"])
              .agg(market_type=("market_type", "first"), order_kind=("order_kind", "first"),
                   filled=("filled", "max"), hours=("hours", "sum"), rows=("order_ref", "count")).reset_index())
    out = (bets.groupby(["market_type", "order_kind"])
               .agg(有成交=("filled", "sum"), 注数=("filled", "count"), 订单行数=("rows", "sum"), 在簿小时=("hours", "sum"))
               .reset_index())
    out["成交率"] = (out["有成交"] / out["注数"]).round(3)
    out["在簿小时"] = out["在簿小时"].round(1)
    out["market_type"] = out["market_type"].map(lambda x: FAMILY_CN.get(x, x))
    return out.rename(columns={"market_type": "盘口", "order_kind": "方式"})


GATE_NOTE = ("说明：纸面挂单只有在别人按挂单价或更低的价格卖出时才算成交（价格朝不利方向走才成交），"
             "所以挂单成交后的 CLV 天然不为正；“CLV 95% 区间下限 > 0”这一条在纸面挂单上几乎不可能满足，"
             "也说明不了策略好坏。有没有额外胜率看 D 段前向检验。闸门标准改不改由你决定（审核 P16、P26）。")


def perf_report(db: DB, mode: str, out_dir: Path, stamp: str, fill_rule: str | None = "trade") -> tuple[str, Path | None]:
    bets = load_bets(db, mode, fill_rule=fill_rule)
    fr = fill_rate_detail(db, mode, fill_rule=fill_rule)
    unresolved = db.query("SELECT COUNT(*) AS n FROM orders WHERE mode=? AND status IN ('paper_unresolved','live_unresolved')",
                          (mode,))["n"].iloc[0]
    warn = f"\n注意：有 {unresolved} 笔订单无法确认成交（价格历史或下单结果缺失），不计入统计。" if unresolved else ""
    rule = f"，纸面成交规则 {fill_rule}" if mode == "paper" and fill_rule else ""
    head = (f"引擎版本 ≥ {ENGINE_VERSION}{rule}（trade = 按 Polymarket 公开成交记录判定；1.2 以前的纸面成绩不计）。"
            "纸面账户的定位：下单链路演练 + 挂单成交率测量；有没有额外胜率只看 D 段前向检验。")
    if bets.empty:
        return f"{mode}：还没有已结算且有成交的订单（{head}）{warn}", None
    parts = [f"# 绩效报告（{mode}）{stamp}", "", head, "",
             f"已结算 {fr['bets']} 注（{fr['orders']} 行订单），其中有成交 {fr['filled_bets']} 注；"
             f"在簿共 {fr['hours_on_book']} 小时，每注中位数 {fr['median_hours_per_bet']} 小时。"
             f"有成交的 {len(bets)} 注，{bets['match_key'].nunique()} 场比赛。",
             "CLV = 收盘价 − 成交均价 − 每股手续费；区间是按比赛聚类的 bootstrap 95% 区间。"
             "收盘价来源见“按收盘价来源”（shadow_close / shadow_pre_close / history；空 = 盘口太薄，没有可信的收盘价，不计 CLV）。"
             "命中率 = 赢的比例；和平均成交价比：命中率持续高于成交价才说明真有额外胜率。" + warn, "", GATE_NOTE, ""]
    groups = [("总体", None), ("按联赛", ["league"]), ("按盘口", ["market_type"]), ("按挂单 / 吃单", ["order_kind"]),
              ("按收盘价来源", ["closing_source"])]
    if "pricing" in bets:
        groups += [("按定价方式", ["pricing"]), ("按模型与 Pinnacle 的差距", ["gap_bucket"])]
    for title, by in groups:
        parts += [f"## {title}", "", _md_table(summarize(bets, by)), ""]
    parts += ["## 成交率（按注）", "", _md_table(fill_rate_table(db, mode, fill_rule=fill_rule)), ""]
    text = "\n".join(parts)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"perf_{mode}_{stamp}.md"
    path.write_text(text, encoding="utf-8")
    return text, path


def gate_status(db: DB, gate_cfg: dict) -> dict:
    """实盘闸门：paper 注数够、CLV 区间下限 > 0、有 live-check 成功记录。"""
    min_bets = int(gate_cfg.get("min_bets", 300))
    min_lo = float(gate_cfg.get("min_clv_lower", 0.0))
    bets = load_bets(db, "paper")
    n = int(len(bets))
    mean, lo, _ = cluster_bootstrap(bets) if n else (None, None, None)
    checks = db.query("SELECT created_utc FROM live_checks WHERE ok=1 ORDER BY created_utc DESC LIMIT 1")
    reasons = []
    if n < min_bets:
        reasons.append(f"纸面成交注数 {n} < {min_bets}")
    if lo is None or lo <= min_lo:
        reasons.append(f"CLV 95% 区间下限 {('%.4f' % lo) if lo is not None else '无'} 未高于 {min_lo}"
                       "（纸面挂单成交规则下 CLV 天然不为正，见绩效报告说明）")
    if checks.empty:
        reasons.append("还没有 engpoly live-check 成功记录")
    return {"ok": not reasons, "reason": "；".join(reasons), "n_bets": n, "clv_mean": mean, "clv_lower": lo,
            "last_live_check": None if checks.empty else str(checks["created_utc"].iloc[0])}
