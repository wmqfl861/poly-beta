"""审计 E7（WP-20）：首发信息的时点价值——分析脚本，等前向数据够了再跑（约 60 场有官方首发、且已归档分钟价的比赛）。

问题：官方首发公布（约开球前 60 分钟）到我们拿到（约 T−40）之间，Polymarket 价格是不是已经完成了大部分调整？

数据（全部来自本地数据库，只读、不联网）：
- predictions（variant = full）：每次扫描的模型概率与首发状态（details.lineup_status；旧记录从首发身价说明推断，
  research.ledger.lineup_status_from_payload）；
- signals：份额 token_id → 比赛、盘口（胜平负主胜·是、大小 2.5·大）；
- price_archive：ledger --settle 归档的分钟价（开球前 6 小时；必须赛后 1–3 天内归档）。

度量（预先写下，计划 E7）：
- 每场取"官方首发公布前最后一次预测"（pre）与"两队官方首发都在的最后一次预测"（post），Δ_model = post − pre
  （主胜、大 2.5 两个份额）；价格取 T−70 / T−40 / T−5 分钟时最后一个归档点；
- 回归（按比赛重抽样的 95% 区间）：y_late = 价格(T−5) − 价格(T−40) 对 Δ_model；y_early = 价格(T−40) − 价格(T−70) 对 Δ_model；
- 同一批比赛上 post 与 pre 的胜平负 / 大小 2.5 log loss 配对差（post − pre，负 = 官方首发版本更准）。
采用规则（计划 E7）：
- y_late 的斜率区间下限 > 0 → 首发快速通道有交易价值，下一步找更快的免费来源；
- 只有 y_early 显著 → 我们到手时已被定价，快速通道只用于避免"用旧阵容下注"；
- 同一批数据再决定 k_att / k_def 用 prev 口径还是 exp 口径（P0-5）：需要在两组系数下重算 pre/post（本脚本只给配对 LL）。

用法：python lab/e7_lineup_timing.py [--db data/ligue_poly.sqlite] [--league F1] [--min-matches 60] [--json]
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ligue_poly.research.ledger import lineup_group, lineup_status_from_payload  # noqa: E402

POINTS = {"T-70": 70, "T-40": 40, "T-5": 5}


def load_predictions(conn, league: str | None) -> pd.DataFrame:
    q = "SELECT run_id, created_at, match_key, league, kickoff, payload FROM predictions WHERE variant='full'"
    rows = conn.execute(q).fetchall()
    out = []
    for run_id, created, mk, lg, ko, payload in rows:
        if league and lg != league:
            continue
        try:
            d = json.loads(payload)
        except (TypeError, ValueError):
            continue
        m = d.get("markets") or {}
        x = m.get("1x2") or {}
        out.append({"run_id": run_id, "created_at": pd.Timestamp(created), "match_key": mk, "league": lg,
                    "kickoff": pd.Timestamp(ko), "p_h": x.get("home"), "p_d": x.get("draw"), "p_a": x.get("away"),
                    "p_o25": (m.get("totals") or {}).get("2.5"),
                    "lineup": lineup_group(lineup_status_from_payload(d))})
    df = pd.DataFrame(out)
    if df.empty:
        return df
    for c in ("created_at", "kickoff"):
        df[c] = pd.to_datetime(df[c], utc=True)
    return df[df["created_at"] < df["kickoff"]].sort_values("created_at")


def load_tokens(conn) -> pd.DataFrame:
    """每场比赛"主胜·是"与"大 2.5"的 token_id（signals 表；同一份额多次扫描取一次）。"""
    rows = conn.execute("SELECT DISTINCT match_key, token_id, outcome FROM signals WHERE outcome IS NOT NULL").fetchall()
    out = []
    for mk, tok, oc in rows:
        try:
            o = json.loads(oc)
        except (TypeError, ValueError):
            continue
        sel = o.get("selection") or {}
        if o.get("kind") == "1x2" and sel.get("result") == "home" and not sel.get("negate"):
            out.append({"match_key": mk, "token_id": tok, "what": "p_h"})
        elif o.get("kind") == "total" and abs(float(sel.get("line") or 0) - 2.5) < 1e-9 and sel.get("direction") == "over":
            out.append({"match_key": mk, "token_id": tok, "what": "p_o25"})
    return pd.DataFrame(out).drop_duplicates(["match_key", "what"]) if out else pd.DataFrame()


def price_at(conn, token: str, ts: int) -> float | None:
    r = conn.execute("SELECT price FROM price_archive WHERE token_id=? AND ts<=? ORDER BY ts DESC LIMIT 1",
                     (str(token), int(ts))).fetchone()
    return float(r[0]) if r else None


def outcomes(hist: pd.DataFrame | None) -> dict:
    if hist is None or hist.empty:
        return {}
    h = hist.dropna(subset=["hg", "ag"])
    return {(r.league, pd.Timestamp(r.date).date(), r.home, r.away): (int(r.hg), int(r.ag)) for r in h.itertuples()}


def slope_ci(x, y, groups, n_boot: int = 4000, seed: int = 0):
    x, y, g = np.asarray(x, float), np.asarray(y, float), np.asarray(groups)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y, g = x[ok], y[ok], g[ok]
    if len(x) < 5 or np.var(x) <= 0:
        return None
    def fit(xx, yy):
        X = np.c_[np.ones(len(xx)), xx]
        return float(np.linalg.lstsq(X, yy, rcond=None)[0][1])
    b = fit(x, y)
    keys = np.unique(g)
    idx = {k: np.where(g == k)[0] for k in keys}
    rng = np.random.default_rng(seed)
    bs = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[k] for k in rng.choice(keys, len(keys))])
        if np.var(x[pick]) > 0:
            bs.append(fit(x[pick], y[pick]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"slope": round(b, 3), "ci": [round(float(lo), 3), round(float(hi), 3)], "n": int(len(x)),
            "matches": int(len(keys))}


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data" / "ligue_poly.sqlite"))
    ap.add_argument("--league", default="F1")
    ap.add_argument("--min-matches", type=int, default=60)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    conn = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    preds = load_predictions(conn, a.league or None)
    toks = load_tokens(conn)
    rows = []
    for mk, g in (preds.groupby("match_key") if len(preds) else []):
        pre = g[g["lineup"] == "pre_lineup"]
        post = g[g["lineup"] == "both_official"]
        if pre.empty or post.empty:
            continue
        pre, post = pre.iloc[-1], post.iloc[-1]
        if pre["created_at"] > post["created_at"]:
            continue
        ko = int(pd.Timestamp(post["kickoff"]).timestamp())
        for what in ("p_h", "p_o25"):
            t = toks[(toks["match_key"] == mk) & (toks["what"] == what)] if len(toks) else toks
            px = {k: (price_at(conn, t.iloc[0]["token_id"], ko - 60 * m) if len(t) else None) for k, m in POINTS.items()}
            rows.append({"match_key": mk, "what": what, "delta": float(post[what]) - float(pre[what]),
                         "pre": float(pre[what]), "post": float(post[what]), **px})
    df = pd.DataFrame(rows)
    res = {"league": a.league, "matches_with_pre_and_post": int(df["match_key"].nunique()) if len(df) else 0,
           "min_matches": a.min_matches}
    have_px = df.dropna(subset=list(POINTS)) if len(df) else df
    res["matches_with_prices"] = int(have_px["match_key"].nunique()) if len(have_px) else 0
    if res["matches_with_prices"] < a.min_matches:
        res["status"] = (f"样本不足：有官方首发前后两次预测的比赛 {res['matches_with_pre_and_post']} 场，其中有分钟价的 "
                         f"{res['matches_with_prices']} 场（需要 ≥ {a.min_matches}）。每天跑 ledger --settle 归档分钟价，"
                         "并保留开球前的 lineups / watch 扫描，攒够约 7 轮法甲再跑。")
    else:
        late = have_px["T-5"] - have_px["T-40"]
        early = have_px["T-40"] - have_px["T-70"]
        res["slope_late"] = slope_ci(have_px["delta"], late, have_px["match_key"])
        res["slope_early"] = slope_ci(have_px["delta"], early, have_px["match_key"])
        sl, se = res["slope_late"], res["slope_early"]
        if sl and sl["ci"][0] > 0:
            res["status"] = "T−40 之后价格仍按模型的首发修正方向移动：首发快速通道有交易价值（下一步找更快的免费来源）"
        elif se and se["ci"][0] > 0:
            res["status"] = "价格在 T−70 → T−40 已按首发修正移动，我们到手时已被定价：快速通道只用于避免用旧阵容下注"
        else:
            res["status"] = "两段斜率都不显著：没有证据说明首发信息在 Polymarket 上的时点价值"
    # 配对 LL：post − pre（需要赛果；离线历史 = CSV + 已缓存的 ESPN 比分，不联网）
    hist = None
    if len(df):
        try:
            sys.path.insert(0, str(ROOT / "lab"))
            import b4_common as bc
            from ligue_poly.pipeline import Engine

            hist = Engine(bc.config()).load_history(download=False)
        except Exception as e:  # noqa: BLE001
            res["ll_note"] = f"没有读到历史比分：{e}"
    out = outcomes(hist)
    if out and len(df):
        ll = []
        for mk, g in preds.groupby("match_key"):
            lg, day, teams = mk.split(":")[0], mk.split(":")[1], mk.split(":")[2]
            home, away = teams.split("-", 1)
            sc = out.get((lg, pd.Timestamp(day).date(), home, away))
            pre = g[g["lineup"] == "pre_lineup"]
            post = g[g["lineup"] == "both_official"]
            if sc is None or pre.empty or post.empty:
                continue
            hg, ag = sc
            k = "p_h" if hg > ag else "p_d" if hg == ag else "p_a"
            o = hg + ag > 2.5
            f = lambda r: (-np.log(max(float(r[k]), 1e-12)),  # noqa: E731
                           -np.log(max(float(r["p_o25"]) if o else 1 - float(r["p_o25"]), 1e-12)))
            a1, a2 = f(pre.iloc[-1])
            b1, b2 = f(post.iloc[-1])
            ll.append({"d1x2": b1 - a1, "dou": b2 - a2})
        if ll:
            L = pd.DataFrame(ll)
            res["ll_post_minus_pre"] = {"n": int(len(L)), "d1x2": round(float(L["d1x2"].mean()), 5),
                                        "dou": round(float(L["dou"].mean()), 5)}
    if a.json:
        print(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    else:
        for k, v in res.items():
            print(f"{k}: {v}")
    return res


if __name__ == "__main__":
    main()
