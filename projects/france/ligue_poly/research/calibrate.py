"""前向测试打分：比赛踢完后，把每次扫描存下的预测与信号拿出来，和赛果、收盘赔率对比。

回答三个问题：
  1. 信息层有没有用？同一场比赛的 "full"（统计 + 球员/新闻 + AI）、"no_news"（不含新闻）、"no_ai"（不含 AI 研判）、
     "stat_only"（纯统计）、"market"（博彩锚点本身）谁的 log loss 更低——只在共同的比赛上比较；
  2. 下注信号赚不赚钱？已结算的信号按成交价算盈亏，并算收盘价值 CLV（收盘去水概率 / 成交价 − 1）
     与 Polymarket 内部 CLV（开球前最后一次扫描的中间价 − 含费价）；
  3. 据此该怎么调权重（样本够了才给建议）。

同一信号每次扫描都会在 signals 表里存一行（一场比赛常有 5–10 次扫描），结算前必须先按入场口径去重（见 settle_signals）。
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from ..betting.staking import win_mask
from ..model.market_blend import implied_params
from ..model.markets import MarketPricer, score_matrix

VARIANTS = ("full", "no_ai", "stat_only", "market")
CORE_VARIANTS = ("full", "stat_only", "no_news")  # 每次扫描都存：只在这几个版本都有的比赛上比较
POLICIES = ("last", "first", "all")
_ODDS_RAW = [f"{p}_{c}" for p in ("open", "close") for c in ("h", "d", "a", "o25", "u25", "ahh", "aha")]


def _ll(p: float) -> float:
    return -math.log(min(max(p, 1e-9), 1 - 1e-9))


def with_closing_fair(history: pd.DataFrame) -> pd.DataFrame:
    """补上收盘去水概率 close_ph / close_pd / close_pa / close_po25（博彩 CLV 与收盘对照用）。

    load_history 只给原始赔率列（standardize 的 close_h 等），以前 cmd_calibrate 没有换算，生产里 CLV 恒为空。
    已有 close_ph 或缺原始赔率列时原样返回。"""
    if history is None or history.empty or "close_ph" in history or not all(c in history for c in _ODDS_RAW):
        return history
    from .model_lab import add_market_fair

    return add_market_fair(history)


def _paris_day(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t
    return pd.Timestamp(t.tz_convert("Europe/Paris").date())


def _probs_from_payload(d: dict) -> dict | None:
    m = d.get("markets") or {}
    x = m.get("1x2") or {}
    if not x:
        return None
    return {"p_home": x["home"], "p_draw": x["draw"], "p_away": x["away"],
            "o25": (m.get("totals") or {}).get("2.5"), "btts": m.get("btts_yes")}


def _market_probs(d: dict) -> dict | None:
    lam = (d.get("lambda") or {}).get("market")
    if not lam:
        return None
    rho = ((d.get("details") or {}).get("market") or {}).get("rho_market", d.get("rho", 0.0))
    pr = MarketPricer(score_matrix(lam[0], lam[1], rho))
    return {"p_home": pr.home_win, "p_draw": pr.draw, "p_away": pr.away_win, "o25": pr.total_over(2.5),
            "btts": pr.btts_yes}


def last_predictions(conn, min_minutes_before: float = 20.0) -> pd.DataFrame:
    """每场、每个版本取开球前最后一次预测。"""
    df = pd.read_sql("SELECT run_id, created_at, match_key, league, home, away, kickoff, variant, payload "
                     "FROM predictions", conn)
    if df.empty:
        return df
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, format="ISO8601")
    df["kickoff"] = pd.to_datetime(df["kickoff"], utc=True, format="ISO8601")
    df = df[df["created_at"] <= df["kickoff"] - pd.Timedelta(minutes=min_minutes_before)]
    df = df.sort_values("created_at").groupby(["match_key", "variant"]).tail(1)
    rows = []
    for r in df.itertuples(index=False):
        d = json.loads(r.payload)
        p = _probs_from_payload(d)
        if p:
            rows.append({"match_key": r.match_key, "league": r.league, "home": r.home, "away": r.away,
                         "kickoff": r.kickoff, "variant": r.variant, **p})
        if r.variant == "full":
            mp = _market_probs(d)
            if mp:
                rows.append({"match_key": r.match_key, "league": r.league, "home": r.home, "away": r.away,
                             "kickoff": r.kickoff, "variant": "market", **mp})
    return pd.DataFrame(rows)


def attach_results(preds: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    if preds.empty:
        return preds
    h = history.dropna(subset=["hg", "ag"]).copy()
    h["day"] = pd.to_datetime(h["date"]).dt.normalize()
    keep = ["league", "day", "home", "away", "hg", "ag"] + [c for c in ("close_ph", "close_pd", "close_pa",
                                                                         "close_po25") if c in h]
    p = preds.copy()
    p["day"] = p["kickoff"].map(_paris_day)
    out = p.merge(h[keep], on=["league", "day", "home", "away"], how="inner")
    return out


def _row_losses(df: pd.DataFrame, ph="p_home", pdr="p_draw", pa="p_away", o25="o25", btts="btts") -> pd.DataFrame:
    """每行（比赛 × 版本）的 log loss：胜平负、大小 2.5、双方进球（缺概率的项为 NaN）。"""
    out = df[["match_key", "variant"]].copy() if "variant" in df else df[["match_key"]].copy()
    out["ll_1x2"] = [_ll(getattr(r, ph)) if r.hg > r.ag else _ll(getattr(r, pdr)) if r.hg == r.ag
                     else _ll(getattr(r, pa)) for r in df.itertuples()]
    out["ll_ou25"] = [np.nan if o25 not in df or pd.isna(getattr(r, o25)) else
                      _ll(getattr(r, o25)) if r.hg + r.ag > 2.5 else _ll(1 - getattr(r, o25)) for r in df.itertuples()]
    out["ll_btts"] = [np.nan if btts is None or btts not in df or pd.isna(getattr(r, btts)) else
                      _ll(getattr(r, btts)) if (r.hg > 0 and r.ag > 0) else _ll(1 - getattr(r, btts))
                      for r in df.itertuples()]
    return out


def _score_row(name: str, g: pd.DataFrame, full: pd.DataFrame | None) -> dict:
    """一个版本在给定比赛集合上的平均 log loss；有 full 时附上逐场配对差（本版本 − full，负 = 比 full 好）。"""
    row = {"variant": name, "matches": int(len(g)), "logloss_1x2": float(g["ll_1x2"].mean()) if len(g) else np.nan,
           "logloss_ou25": float(g["ll_ou25"].mean()) if g["ll_ou25"].notna().any() else np.nan,
           "logloss_btts": float(g["ll_btts"].mean()) if g["ll_btts"].notna().any() else np.nan}
    if full is not None and name != "full":
        pair = g.set_index("match_key").join(full.set_index("match_key"), rsuffix="_full", how="inner")
        row["n_pair"] = int(len(pair))
        for k in ("1x2", "ou25", "btts"):
            d = (pair[f"ll_{k}"] - pair[f"ll_{k}_full"]).dropna()
            row[f"diff_{k}"] = float(d.mean()) if len(d) else np.nan
    return row


def score_variants(df: pd.DataFrame) -> pd.DataFrame:
    """各版本的 log loss（胜平负、大小 2.5、双方进球）。

    每次扫描都存的版本（full / stat_only / no_news）只在它们都有预测的共同比赛上比较；
    no_ai（只有做了 AI 研判的比赛才有）、market（有博彩参考才有）与收盘赔率各自和 full 在配对的比赛上比较，
    输出 n_pair 与配对差 diff_*（本版本 − full）。"""
    if df.empty:
        return pd.DataFrame()
    have = df.groupby("match_key")["variant"].nunique()
    loss = _row_losses(df)
    present = set(loss["variant"])
    core = [v for v in CORE_VARIANTS if v in present]
    sets = loss.groupby("match_key")["variant"].agg(set)
    common = {k for k, s in sets.items() if set(core) <= s}
    full = loss[loss["variant"] == "full"].drop(columns="variant") if "full" in present else None
    rows = []
    for v in core:
        rows.append(_score_row(v, loss[(loss["variant"] == v) & loss["match_key"].isin(common)], full))
    for v in sorted(present - set(core)):
        g = loss[loss["variant"] == v]
        if full is not None:
            g = g[g["match_key"].isin(set(full["match_key"]))]
        rows.append(_score_row(v, g, full))
    close = df[df["variant"] == "full"].dropna(subset=["close_ph"]) if "close_ph" in df else pd.DataFrame()
    if len(close):
        cl = _row_losses(close, "close_ph", "close_pd", "close_pa", "close_po25", None)
        rows.append(_score_row("closing_odds", cl, full))
    out = pd.DataFrame(rows).sort_values("logloss_1x2")
    out.attrs["matches_all_variants"] = int((have >= have.max()).sum()) if len(have) else 0
    out.attrs["matches_common"] = len(common)
    return out


def _signal_rows(conn) -> pd.DataFrame:
    """signals 表 + 每场比赛的开球时间与球队（predictions 里同一 match_key 取最晚的 kickoff：
    以前用 DISTINCT 连接，开球时间改过的比赛会连出多行）。"""
    q = ("SELECT s.*, p.kickoff, p.league, p.home, p.away FROM signals s JOIN (SELECT match_key, MAX(kickoff) AS kickoff,"
         " MAX(league) AS league, MAX(home) AS home, MAX(away) AS away FROM predictions GROUP BY match_key) p"
         " ON s.match_key = p.match_key")
    df = pd.read_sql(q, conn)
    if df.empty or "outcome" not in df:
        return pd.DataFrame()
    df["created_at"] = pd.to_datetime(df["created_at"], utc=True, format="ISO8601")
    df["kickoff"] = pd.to_datetime(df["kickoff"], utc=True, format="ISO8601")
    return df.dropna(subset=["kickoff", "created_at"])


def _entries(df: pd.DataFrame, policy: str, accepted_only: bool) -> pd.DataFrame:
    """按入场口径挑出"算一注"的行（df 已限定在开球前 min_lead 分钟以前）。"""
    acc = (df["accepted"] == 1) & (df["stake"] > 0)
    if policy == "last":  # 每场比赛最后一次扫描（不论这次有没有接受）；只算这次扫描里被接受的份额
        last_run = df.sort_values("created_at").groupby("match_key")["run_id"].last()
        keep = df["run_id"] == df["match_key"].map(last_run)
        return df[keep & acc] if accepted_only else df[keep]
    if accepted_only:
        df = df[acc]
    if policy == "first":  # 每个份额第一次被接受的那一行
        df = df.sort_values("created_at").groupby(["match_key", "token_id"], dropna=False).head(1)
    return df


def _close_mids(pre: pd.DataFrame) -> dict:
    """每个份额开球前最后一次扫描的 Polymarket 中间价（买一、卖一都有的最后一行）。"""
    b = pre.dropna(subset=["best_bid", "best_ask"]).sort_values("created_at").groupby("token_id").tail(1)
    return dict(zip(b["token_id"], (b["best_bid"].astype(float) + b["best_ask"].astype(float)) / 2))


def settle_signals(conn, history: pd.DataFrame, accepted_only: bool = True, policy: str = "last",
                   min_lead_minutes: float = 5.0) -> pd.DataFrame:
    """已开赛信号：赛果、按成交价（含费）的盈亏、收盘价值 CLV。

    同一信号每次扫描都存一行，先按入场口径 policy 去重（只用开球前 min_lead_minutes 分钟以前的扫描）：
      last  = 每场比赛最后一次扫描里被接受的份额（与手工账本"开球前最后一次检查"一致，默认）；
      first = 每个份额第一次被接受的那一行（首次通过即入场并持有）；
      all   = 所有被接受的行（旧口径：同一信号每次扫描都算一遍，只作对照）。
    clv = 博彩收盘去水概率 / 含费价 − 1（没有收盘赔率的比赛为 NaN）；
    clv_pm = 该份额开球前最后一次扫描的 Polymarket 中间价 − 含费价（概率点，不依赖博彩数据）。"""
    if policy not in POLICIES:
        raise ValueError(f"policy 只能是 {POLICIES}：{policy}")
    df = _signal_rows(conn)
    if df.empty:
        return pd.DataFrame()
    pre = df[df["created_at"] < df["kickoff"]]
    mids = _close_mids(pre)
    df = pre[pre["created_at"] <= pre["kickoff"] - pd.Timedelta(minutes=float(min_lead_minutes))]
    df = _entries(df, policy, accepted_only)
    df = df.dropna(subset=["outcome", "eff_price"])
    if df.empty:
        return pd.DataFrame()
    df = df.copy()
    df["day"] = df["kickoff"].map(_paris_day)
    h = history.dropna(subset=["hg", "ag"]).copy()
    h["day"] = pd.to_datetime(h["date"]).dt.normalize()
    cols = ["league", "day", "home", "away", "hg", "ag"] + [c for c in ("close_ph", "close_pd", "close_pa",
                                                                         "close_po25") if c in h]
    df = df.merge(h[cols], on=["league", "day", "home", "away"], how="inner")
    rows = []
    for r in df.itertuples(index=False):
        oc = json.loads(r.outcome) if isinstance(r.outcome, str) else {}
        if not oc.get("kind"):
            continue
        mask = win_mask(11, oc["kind"], **(oc.get("selection") or {}))
        won = bool(mask[min(int(r.hg), 10), min(int(r.ag), 10)])
        pnl = (1.0 / r.eff_price - 1.0) if won else -1.0
        clv = np.nan
        if hasattr(r, "close_ph") and pd.notna(getattr(r, "close_ph", np.nan)):
            po = getattr(r, "close_po25", np.nan)
            lam, mu, rho = implied_params(r.close_ph, r.close_pd, r.close_pa, rho=-0.02,
                                          total_line=2.5 if pd.notna(po) else None, p_over=po if pd.notna(po) else None)
            p_close = float(score_matrix(lam, mu, rho, 10)[mask].sum())
            clv = p_close / r.eff_price - 1.0
        p_ref = getattr(r, "p_ref", np.nan)
        flag = getattr(r, "flag", 0)
        mid = mids.get(r.token_id)
        rows.append({"match_key": r.match_key, "league": r.league, "market": r.market, "kind": oc["kind"],
                     "token_id": r.token_id, "run_id": r.run_id, "created_at": r.created_at, "kickoff": r.kickoff,
                     "lead_min": round((r.kickoff - r.created_at).total_seconds() / 60, 1),
                     "eff_price": r.eff_price, "stake": r.stake,
                     "p_model": r.p_model, "p_ref": p_ref if p_ref is not None else np.nan,
                     "flag": bool(flag) if flag is not None and not (isinstance(flag, float) and math.isnan(flag))
                     else False,
                     "won": won, "pnl_per_unit": pnl, "pnl_usdc": pnl * r.stake, "clv": clv,
                     "close_mid": mid if mid is not None else np.nan,
                     "clv_pm": (mid - float(r.eff_price)) if mid is not None else np.nan})
    return pd.DataFrame(rows)


def _signal_stats(sig: pd.DataFrame) -> dict:
    if sig.empty:
        return {"settled": 0, "n_distinct": 0}
    key = [c for c in ("match_key", "token_id") if c in sig] or ["match_key", "market"]
    pm = sig["clv_pm"] if "clv_pm" in sig else pd.Series(np.nan, index=sig.index)
    return {"settled": int(len(sig)), "n_distinct": int(sig.groupby(key, dropna=False).ngroups),
            "hit_rate": round(float(sig["won"].mean()), 3),
            "avg_price": round(float(sig["eff_price"].mean()), 3),
            "stake_usdc": round(float(sig["stake"].sum()), 2),
            "pnl_usdc": round(float(sig["pnl_usdc"].sum()), 2),
            "roi": round(float(sig["pnl_usdc"].sum() / max(sig["stake"].sum(), 1e-9)), 4),
            "roi_flat": round(float(sig["pnl_per_unit"].mean()), 4),  # 平注（每注 1 单位）
            "clv_mean": round(float(sig["clv"].mean()), 4) if sig["clv"].notna().any() else None,
            "clv_positive_share": round(float((sig["clv"] > 0).mean()), 3) if sig["clv"].notna().any() else None,
            "clv_n": int(sig["clv"].notna().sum()),
            "clv_pm_mean": round(float(pm.mean()), 4) if pm.notna().any() else None,
            "clv_pm_n": int(pm.notna().sum())}


def _signal_summary(sig: pd.DataFrame, raw: pd.DataFrame, policy: str) -> dict:
    """主口径的汇总（保留旧键）+ 旧口径 raw + 按联赛 / 盘口类型 / 是否被标注分组，每项都带 n_distinct。"""
    out = _signal_stats(sig)
    out["policy"] = policy
    out["raw"] = _signal_stats(raw)
    out["by_league"] = {str(k): _signal_stats(g) for k, g in sig.groupby("league")}
    out["by_kind"] = {str(k): _signal_stats(g) for k, g in sig.groupby("kind")}
    # 与博彩参考差距过大的信号单独统计：看"模型与市场分歧大"时到底谁对
    out["flagged"] = _signal_stats(sig[sig["flag"]])
    out["not_flagged"] = _signal_stats(sig[~sig["flag"]])
    return out


def summarize(conn, history: pd.DataFrame, min_matches: int = 60, mode: str = "reference", policy: str = "last",
              min_lead_minutes: float = 5.0) -> dict:
    history = with_closing_fair(history)
    preds = attach_results(last_predictions(conn), history)
    sc = score_variants(preds)
    sig = settle_signals(conn, history, policy=policy, min_lead_minutes=min_lead_minutes)
    out = {"variants": sc.round(4).to_dict("records") if len(sc) else [],
           "signals": {}}
    if len(sig):
        raw = sig if policy == "all" else settle_signals(conn, history, policy="all", min_lead_minutes=min_lead_minutes)
        out["signals"] = _signal_summary(sig, raw, policy)
    notes = []
    if not len(sc):
        notes.append("还没有已结算的比赛：扫描时存下的预测要等比赛踢完、update 拿到比分后才能打分。")
    if len(sc):
        # 样本量只看模型各版本（收盘赔率要等 CSV 更新，场数常常少得多，不拿它卡住建议）
        n = int(sc.loc[sc["variant"] != "closing_odds", "matches"].min())
        # 以 full 为 0、各版本取"本版本 − full"的逐场配对差（共同比赛 / 配对比赛上），下面的 ll["full"] − ll[v] 即配对差
        diffs = dict(zip(sc["variant"], sc["diff_1x2"])) if "diff_1x2" in sc else {}
        ll = ({"full": 0.0, **{v: float(d) for v, d in diffs.items() if v != "full" and pd.notna(d)}}
              if "full" in set(sc["variant"]) else {})
        if n < min_matches:
            notes.append(f"已结算 {n} 场，少于 {min_matches} 场：先继续前向测试，暂不调权重。")
        else:
            if "full" in ll and "no_news" in ll:
                d = ll["full"] - ll["no_news"]
                notes.append(("新闻层（伤停、大名单、首发预测、AI 研判）让 log loss " + ("下降" if d < 0 else "上升") +
                              f" {abs(d):.4f}；") +
                             ("新闻有真实增量，保持。" if d < -0.002 else
                              "新闻反而拖累：调低 model.news.ai_pi_weight 与 model.ai_assess.weight，检查抽取质量。"
                              if d > 0.002 else "差别不大，继续积累。"))
            if "full" in ll and "no_ai" in ll:
                d = ll["full"] - ll["no_ai"]
                notes.append(("AI 研判让 log loss " + ("下降" if d < 0 else "上升") + f" {abs(d):.4f}；") +
                             ("可以考虑把 model.ai_assess.weight 调高一点。" if d < -0.002 else
                              "建议把 model.ai_assess.weight 调低或关闭。" if d > 0.002 else "差别不大，保持。"))
            if "full" in ll and "market" in ll:
                d = ll["full"] - ll["market"]
                if mode == "reference":
                    notes.append(f"纯模型相对博彩参考 log loss {'低' if d < 0 else '高'} {abs(d):.4f}"
                                 + ("：模型比博彩公司更准，有真实增量。" if d < -0.002 else
                                    "：模型还不如博彩公司准，优先改进建模方法。" if d > 0.002 else "：两者相当。"))
                else:
                    notes.append(f"最终概率相对博彩锚点 log loss {'低' if d < 0 else '高'} {abs(d):.4f}"
                                 + ("：信息层有增量。" if d < -0.002 else "：信息层没有带来增量，保持低模型权重。"))
    s = out["signals"]
    if s.get("settled"):
        names = {"last": "开球前最后一次扫描", "first": "首次通过", "all": "每次扫描都算（旧口径）"}
        notes.append(f"信号按「{names.get(policy, policy)}」口径结算 {s['settled']} 注（{s['n_distinct']} 个不同份额）；"
                     f"旧口径把每次扫描都算一遍，是 {s['raw']['settled']} 行。平注 ROI {s['roi_flat']:+.1%}。")
        miss = s["settled"] - s["clv_n"]
        if miss:
            notes.append(f"{miss} 注尚无博彩收盘价（比分来自 ESPN / football-data.org，CSV 还没更新到这几场），"
                         "博彩 CLV 只按其余注计算。")
    fl, nf = s.get("flagged"), s.get("not_flagged")
    if fl and fl.get("settled"):
        notes.append(f"与博彩参考差距过大的信号 {fl['settled']} 笔：ROI {fl['roi']:+.1%}"
                     + (f"，CLV {fl['clv_mean']:+.2%}" if fl.get("clv_mean") is not None else "")
                     + (f"；其余 {nf['settled']} 笔 ROI {nf['roi']:+.1%}" if nf and nf.get("settled") else "")
                     + "（样本少时只看 CLV，ROI 波动很大）。")
    if s.get("clv_mean") is not None:
        c = s["clv_mean"]
        notes.append(f"信号平均 CLV {c:+.2%}" + ("（正：下注价格好于收盘，说明有真实优势）" if c > 0 else
                                               "（负：下注价格比收盘差，不建议实盘）"))
    if s.get("clv_pm_mean") is not None:
        notes.append(f"Polymarket 内部 CLV（开球前最后一次扫描的中间价 − 含费价）平均 {100 * s['clv_pm_mean']:+.2f} 个百分点"
                     f"（{s['clv_pm_n']} 注；按「开球前最后一次扫描」口径入场时它≈ −(半个价差 + 手续费)）。")
    out["notes"] = notes
    return out
