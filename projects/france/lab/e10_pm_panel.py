"""审计 E10（WP-20）：Polymarket 历史价格面板的可行性（只读、限速 ≤ 2 个请求/秒、约 1 小时以内）。

问题：能不能为 2025-08 以来已结束的法甲 / 法乙比赛重建赛前价格（T−24h / T−3h / T−1h / T−5min），从而用真实的
Polymarket 价格（而不是博彩代理）回测五类盘口？

做法（全部是公开只读接口，不登录、不下单）：
- Gamma `/events?series_id=…&closed=true` 列出已结束的比赛事件（主事件 = 胜平负三个市场；`-more-markets` = 大小、
  双方进球、让球、单队大小）；按月分层抽样；
- 每个市场：data-api v2 `/v2/trades?condition=<conditionId>`（v1 `/trades` 已于 2026 年下线，返回 410）按时间倒序翻页，
  直到早于开球前 24 小时；记下 [T−24h, T−1h] 内的成交笔数、T−24h / T−3h / T−1h / T−5min 之前的最后成交价；
- 对照：`/v2/prices-history` 对老市场的分辨率（新市场 1 分钟，老市场只剩 3 小时或日点）。

预先写下的采用规则（计划 E10）：覆盖 ≥ 70% 的比赛、且每场 ≥ 3 类盘口在 T−1h 之前有成交，才值得实现回测；否则关闭本实验。

用法：python lab/e10_pm_panel.py [--per-month 2] [--max-requests 900]
输出：data/eval/lab/e10_results.json 与打印的汇总。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "eval" / "lab"
GAMMA = "https://gamma-api.polymarket.com"
DATA = "https://data-api.polymarket.com"
SERIES = {"F1": "10195", "F2": "10675"}
TYPES = {"moneyline": "1x2", "totals": "total", "both_teams_to_score": "btts", "spreads": "spread",
         "soccer_team_totals": "team_total", "team_totals": "team_total"}
# 注：2026-12-14 第一次运行时漏了 soccer_team_totals（单队大小记为 0%），所以那次"≥ 3 类"的覆盖率是下限
MAIN_RE = re.compile(r"^(fl1|fr2)-[a-z0-9]+-[a-z0-9]+-\d{4}-\d{2}-\d{2}$")


class Client:
    def __init__(self, rps: float = 2.0, max_requests: int = 900):
        self.s = requests.Session()
        self.s.headers["User-Agent"] = "Mozilla/5.0 (compatible; research; read-only)"
        self.dt = 1.0 / rps
        self.last = 0.0
        self.n = 0
        self.max = max_requests
        self.errors = Counter()

    def get(self, url, params):
        if self.n >= self.max:
            raise RuntimeError("请求数达到上限")
        w = self.dt - (time.monotonic() - self.last)
        if w > 0:
            time.sleep(w)
        self.last = time.monotonic()
        self.n += 1
        r = self.s.get(url, params=params, timeout=25)
        if r.status_code != 200:
            self.errors[f"{url.split('/')[-1]}:{r.status_code}"] += 1
            r.raise_for_status()
        return r.json()


def list_events(c: Client, league: str, limit: int = 100) -> list[dict]:
    out, off = [], 0
    while True:
        page = c.get(f"{GAMMA}/events", {"series_id": SERIES[league], "closed": "true", "limit": limit, "offset": off})
        if not page:
            break
        out += page
        if len(page) < limit:
            break
        off += limit
    return out


def ts(x) -> int | None:
    t = pd.to_datetime(x, utc=True, errors="coerce")
    return None if pd.isna(t) else int(t.timestamp())


def trades_window(c: Client, cid: str, t_lo: int, page: int = 500, max_pages: int = 6) -> tuple[list, bool]:
    """该市场 t_lo 之后的全部成交（倒序翻页）。返回 (成交列表, 是否翻到了 t_lo 之前)。"""
    rows, cursor, reached = [], None, False
    for _ in range(max_pages):
        p = {"condition": cid, "limit": page}
        if cursor:
            p["cursor"] = cursor
        j = c.get(f"{DATA}/v2/trades", p)
        data = j.get("data") if isinstance(j, dict) else j
        if not data:
            reached = True
            break
        rows += [(int(x["timestamp"]), float(x["price"]), x.get("outcome_index"), float(x.get("size") or 0)) for x in data]
        if min(int(x["timestamp"]) for x in data) < t_lo:
            reached = True
            break
        pg = (j.get("pagination") or {}) if isinstance(j, dict) else {}
        cursor = pg.get("next_cursor")
        if not pg.get("has_more") or not cursor:
            reached = True
            break
    return [r for r in rows if r[0] >= t_lo], reached


def market_type(m: dict) -> str | None:
    t = TYPES.get(str(m.get("sportsMarketType") or ""))
    if t:
        return t
    q = (m.get("question") or "").lower()
    if " win on " in q or "end in a draw" in q:
        return "1x2"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-month", type=int, default=2)
    ap.add_argument("--max-requests", type=int, default=900)
    a = ap.parse_args()
    c = Client(max_requests=a.max_requests)
    t0 = time.time()
    res = {"matches": [], "notes": []}
    for lg in ("F1", "F2"):
        evs = list_events(c, lg)
        by_slug = {e["slug"]: e for e in evs}
        mains = [e for e in evs if MAIN_RE.match(e.get("slug") or "") and ts(e.get("startTime"))]
        df = pd.DataFrame({"slug": [e["slug"] for e in mains], "start": [ts(e["startTime"]) for e in mains]})
        df["month"] = pd.to_datetime(df["start"], unit="s").dt.strftime("%Y-%m")
        df = df[(df["start"] < time.time() - 86400) & (df["month"] >= "2025-08")]
        res["notes"].append(f"{lg}: Gamma 列出已结束事件 {len(evs)} 个，其中主事件 {len(df)} 场（2025-08 起），"
                            f"附属盘口事件 {sum(1 for s in by_slug if s.endswith('-more-markets'))} 个")
        sample = df.groupby("month", group_keys=False).apply(lambda g: g.sample(min(a.per_month, len(g)), random_state=0))
        for r in sample.itertuples():
            ko = int(r.start)
            rec = {"league": lg, "slug": r.slug, "kickoff": pd.Timestamp(ko, unit="s").isoformat(), "types": {}}
            evl = [by_slug[r.slug]]
            mm = by_slug.get(r.slug + "-more-markets")
            if mm is not None:
                evl.append(mm)
            rec["has_more_markets"] = mm is not None
            try:
                for ev in evl:
                    for m in ev.get("markets") or []:
                        typ = market_type(m)
                        if typ is None or (typ == "total" and abs(float(m.get("line") or 0) - 2.5) > 1e-9):
                            continue  # 大小球只看 2.5（回测最需要的那条线）；其余线同理
                        if typ in rec["types"] and typ != "1x2":
                            continue  # 每类取一个市场（胜平负取三个里成交最多的那个，见下）
                        tr, reached = trades_window(c, m["conditionId"], ko - 24 * 3600)
                        pre = [t for t in tr if t[0] < ko]
                        win = [t for t in pre if t[0] <= ko - 3600]
                        last = {}
                        for lab, cut in (("T-24h", ko - 24 * 3600), ("T-3h", ko - 3 * 3600), ("T-1h", ko - 3600),
                                         ("T-5m", ko - 300)):
                            before = [t for t in pre if t[0] <= cut]
                            last[lab] = max(before)[0] if before else None
                        info = {"trades_pre_kickoff_24h": len(pre), "trades_T24_to_T1": len(win),
                                "reached_window_start": reached,
                                "last_trade_age_min": {k: (None if v is None else round((ko - v) / 60))
                                                       for k, v in last.items()}}
                        prev = rec["types"].get(typ)
                        if prev is None or info["trades_T24_to_T1"] > prev["trades_T24_to_T1"]:
                            rec["types"][typ] = info
            except RuntimeError:
                res["notes"].append("请求数达到上限，提前结束")
                break
            rec["n_types_T1"] = sum(1 for v in rec["types"].values() if v["trades_T24_to_T1"] > 0)
            res["matches"].append(rec)
            print(f"  {lg} {r.slug}: {rec['n_types_T1']} 类有 T−1h 前成交 "
                  f"{ {k: v['trades_T24_to_T1'] for k, v in rec['types'].items()} }（请求 {c.n}）", flush=True)
        if c.n >= c.max:
            break
    # 价格历史的分辨率（每个联赛最早与最近的一场各看一个份额）
    res["prices_history_resolution"] = []
    for lg in ("F1", "F2"):
        ms = [m for m in res["matches"] if m["league"] == lg]
        for m in (ms[:1] + ms[-1:]):
            ev = c.get(f"{GAMMA}/events", {"slug": m["slug"]})[0]
            tok = json.loads(ev["markets"][0]["clobTokenIds"])[0]
            ko = ts(ev["startTime"])
            j = c.get(f"{DATA}/v2/prices-history", {"token_id": tok, "start": ko - 6 * 3600, "end": ko})
            pts = j.get("data") or []
            res["prices_history_resolution"].append(
                {"slug": m["slug"], "points_6h": len(pts),
                 "resolution_seconds": sorted({p.get("resolution_seconds") for p in pts})})
    M = pd.DataFrame([{"league": m["league"], "month": m["kickoff"][:7], "n_types": m["n_types_T1"],
                       "more": m["has_more_markets"], **{f"has_{t}": (t in m["types"] and m["types"][t]["trades_T24_to_T1"] > 0)
                                                         for t in ("1x2", "total", "btts", "spread", "team_total")}}
                      for m in res["matches"]])
    summ = {"matches_sampled": int(len(M)), "requests": c.n, "errors": dict(c.errors), "seconds": round(time.time() - t0)}
    if len(M):
        summ["share_ge3_types_before_T1h"] = round(float((M["n_types"] >= 3).mean()), 3)
        summ["by_league"] = {lg: {"n": int(len(g)), "share_ge3": round(float((g["n_types"] >= 3).mean()), 3),
                                  "share_more_markets": round(float(g["more"].mean()), 3),
                                  **{t: round(float(g[f"has_{t}"].mean()), 3) for t in ("1x2", "total", "btts", "spread", "team_total")}}
                             for lg, g in M.groupby("league")}
        summ["by_month_share_ge3"] = M.groupby("month")["n_types"].apply(lambda x: round(float((x >= 3).mean()), 2)).to_dict()
        per_market = defaultdict(list)
        for m in res["matches"]:
            for t, v in m["types"].items():
                per_market[t].append(v["trades_T24_to_T1"])
        summ["median_trades_T24_to_T1"] = {t: float(np.median(v)) for t, v in per_market.items()}
        summ["pass"] = bool(summ["share_ge3_types_before_T1h"] >= 0.70)
    res["summary"] = summ
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "e10_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({"notes": res["notes"], "summary": summ, "prices_history": res["prices_history_resolution"]},
                     ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    sys.exit(main())
