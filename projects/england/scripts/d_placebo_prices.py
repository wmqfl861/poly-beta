"""每周取一次：已结束比赛“决策时点 6 小时前”的 Polymarket 价格，存到 data/research/d_placebo/（A12）。

登记（docs/D段登记.md 第 5、6 节）：英冠决策时点的两项主检验都要报告安慰剂斜率——把决策时点 6 小时前的
Polymarket 价格当作“模型”做同样的收敛回归。价格事后从价格历史取（30 分钟一个点，取那一刻或之前最后一个点，
超过 6 小时没有价格就缺失）。价格历史能保留多久没有核实，所以每周取一次，不等到样本够了再一次性取。

- 只读数据库（sqlite 只读模式），只访问 Polymarket 公开只读接口（价格历史），不需要 key。
- 每场比赛一个 CSV（<match_key>.csv）；已经有文件的比赛跳过，所以可以反复跑。
- 不要排定时：要不要排、什么时候排，等用户决定。

用法：
    python3 scripts/d_placebo_prices.py                 # 取所有还没取的已结束英冠比赛
    python3 scripts/d_placebo_prices.py --dry-run       # 只列出要取的比赛
    python3 scripts/d_placebo_prices.py --out /tmp/x --limit 2
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PLACEBO_LEAD_H = 6.0          # 决策时点 6 小时前
MAX_AGE_H = 6.0               # 那一刻之前 6 小时内没有价格 → 缺失
FIDELITY_S = 1800             # 30 分钟一个点


def _tokens(db_path: Path, leagues: list[str], now: pd.Timestamp) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        q = ("SELECT DISTINCT league, match_key, kickoff_utc, token_id, family, sel_kind, sel_side, sel_line "
             "FROM shadow_records WHERE kind='decision' AND scheme='base' AND league IN (%s)" % ",".join("?" * len(leagues)))
        df = pd.read_sql_query(q, con, params=tuple(leagues))
    finally:
        con.close()
    if df.empty:
        return df
    df["sel_line"] = pd.to_numeric(df["sel_line"], errors="coerce")
    main = (((df["family"] == "moneyline") & df["sel_kind"].isin(["home_win", "draw", "away_win"]))
            | ((df["family"] == "totals") & (df["sel_kind"] == "total_over") & ((df["sel_line"] - 2.5).abs() < 1e-9)))
    spread = (df["family"] == "spreads") & df["sel_line"].abs().isin([1.5, 2.5])
    df = df[main | spread].copy()
    df["ko"] = pd.to_datetime(df["kickoff_utc"], utc=True)
    return df[df["ko"] < now - pd.Timedelta(hours=2.5)]


def price_before(hist: pd.DataFrame, t: pd.Timestamp) -> tuple[float | None, pd.Timestamp | None, str]:
    if hist is None or hist.empty:
        return None, None, "no_history"
    h = hist[hist["time"] <= t]
    if h.empty:
        return None, None, "no_point_before"
    last = h.iloc[-1]
    if (t - last["time"]).total_seconds() > MAX_AGE_H * 3600:
        return None, last["time"], "stale"
    return float(last["price"]), last["time"], "ok"


def main() -> int:
    from engpoly.data import polymarket as pm_api
    from engpoly.research.e1 import decision_time

    ap = argparse.ArgumentParser(description="D 段安慰剂：决策时点 6 小时前的 PM 价格")
    ap.add_argument("--db", default=str(ROOT / "data" / "engpoly.db"))
    ap.add_argument("--out", default=str(ROOT / "data" / "research" / "d_placebo"))
    ap.add_argument("--leagues", default="ELC")
    ap.add_argument("--limit", type=int, default=None, help="最多取几场（试跑用）")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    now = pd.Timestamp.now(tz="UTC")
    out = Path(a.out)
    toks = _tokens(Path(a.db), [x.strip().upper() for x in a.leagues.split(",")], now)
    todo = [mk for mk in sorted(set(toks["match_key"])) if not (out / f"{mk}.csv").exists()] if len(toks) else []
    if a.limit is not None:
        todo = todo[:a.limit]
    print(f"已结束、还没取的比赛 {len(todo)} 场")
    if a.dry_run or not todo:
        for mk in todo:
            print("  ", mk)
        return 0
    out.mkdir(parents=True, exist_ok=True)
    for mk in todo:
        g = toks[toks["match_key"] == mk]
        ko = g["ko"].iloc[0]
        t = decision_time(ko) - pd.Timedelta(hours=PLACEBO_LEAD_H)
        rows = []
        for r in g.itertuples():
            try:
                hist = pm_api.price_history(r.token_id, start_ts=int((t - pd.Timedelta(hours=MAX_AGE_H + 1)).timestamp()),
                                            end_ts=int((t + pd.Timedelta(hours=1)).timestamp()), bucket_seconds=FIDELITY_S)
                price, pt, status = price_before(hist, t)
            except Exception as exc:
                price, pt, status = None, None, f"error: {str(exc)[:80]}"
            rows.append({"match_key": mk, "league": r.league, "kickoff_utc": r.kickoff_utc, "token_id": r.token_id,
                         "family": r.family, "sel_kind": r.sel_kind, "sel_side": r.sel_side, "sel_line": r.sel_line,
                         "t_target": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "price": price,
                         "price_time": None if pt is None else pd.Timestamp(pt).strftime("%Y-%m-%dT%H:%M:%SZ"),
                         "status": status, "fetched_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ")})
            time.sleep(0.1)
        df = pd.DataFrame(rows)
        if (df["status"].str.startswith("error")).any():
            print(f"  {mk}：有代币取价出错，这场不存，下次重试")
            continue
        df.to_csv(out / f"{mk}.csv", index=False)
        print(f"  {mk}：{len(df)} 个代币，有价格 {int((df['status'] == 'ok').sum())} 个")
    return 0


if __name__ == "__main__":
    sys.exit(main())
