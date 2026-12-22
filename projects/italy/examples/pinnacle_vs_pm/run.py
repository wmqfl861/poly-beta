"""用 Pinnacle（以及 Betfair 交易所）的价格代替自己的模型，和 Polymarket 比价下注：历史上会怎样？

数据
- 参考价来自 football-data.co.uk：Pinnacle 赛前价（网站周五 / 周二下午采集）和收盘价，意甲只到 2026-01
  （之后 football-data 没有 Pinnacle 了）；意乙的 Pinnacle 只到 2025-10，而 Polymarket 意乙 2025-11 才有价格历史，没有重叠。
  Betfair 交易所收盘价两个联赛都到 2026-12，用来补 Pinnacle 缺的时段（倒数之和超过 1.05 的交易所价格不用）。
- 参考价的胜平负 + 大小 2.5 反推两队预期进球，再给 Polymarket 的全部盘口（胜平负、让球、大小、单队进球、双方进球）定价，
  和 `scan --pricing market` 一样。
- Polymarket 一侧和 pm-backtest 完全一样：已结束盘口、决策时刻的中间价 + 半个买卖价差、含手续费、
  决策前 3 小时内有不差于买入成本的真实成交才算“买得到”、按 Polymarket 自己的结算算盈亏。

做法
1. Pinnacle 赛前价 · 开赛前 24 小时
2. Pinnacle 赛前价 · 开赛前 2 小时（Pinnacle 价已经是一两天前的）
3. Pinnacle 收盘价 · 开球前 10 分钟：相当于一直盯着 Pinnacle、开球前下单；Pinnacle 最后 10 分钟的变化算成提前知道了，略偏乐观
4. Betfair 交易所收盘价 · 开球前 10 分钟（两个联赛、整个区间）
两套规则：挑剔规则（和模型现在的默认一样）、宽松（全部盘口、门槛 2%）。对照：同一批比赛上自己模型的回测结果。

运行：python examples/pinnacle_vs_pm/run.py（第一次要抓开球前 3 小时、10 分钟一个点的价格，约 10–15 分钟）
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from calcio_edge.backtest.pm_backtest import (HALF_SPREAD, PMBacktestConfig, mark_executable, scan_days,  # noqa: E402
                                              settle, summarize, token_table)
from calcio_edge.backtest.pm_history import fetch_histories, fetch_trades  # noqa: E402
from calcio_edge.backtest.real import MAX_OVERROUND, FitParams, _md  # noqa: E402
from calcio_edge.data.history import load_history  # noqa: E402
from calcio_edge.data.polymarket import event_kickoff, parse_event  # noqa: E402
from calcio_edge.data.teams import TeamMapper  # noqa: E402

CACHE = ROOT / "data" / "cache"
OUT = ROOT / "reports" / "pinnacle_vs_pm"
START, END = "2025-08-01", "2026-12-08"
LEAGUE_CN = {"serie_a": "意甲", "serie_b": "意乙"}
SOURCES = {  # 胜平负、大小 2.5 的列；博彩公司键（The Odds API 的写法）
    "pinnacle_open": (["ps_h", "ps_d", "ps_a"], ["p_over25", "p_under25"], "pinnacle"),
    "pinnacle_close": (["psc_h", "psc_d", "psc_a"], ["pc_over25", "pc_under25"], "pinnacle"),
    "betfair_close": (["bfec_h", "bfec_d", "bfec_a"], ["bfec_over25", "bfec_under25"], "betfair"),
}
RULES = {
    "挑剔规则": dict(edge=0.04, extra={"kinds": ("1x2", "btts", "spread", "team_total"), "fair_band": (0.30, 0.70),
                                      "edge_max": 0.12, "tilt": {}}),
    "宽松（全部盘口、门槛 2%）": dict(edge=0.02, extra={"edge_max": 0.12, "tilt": {}}),
}
VARIANTS = [  # 名称、参考价、开赛前几小时、价格历史
    ("Pinnacle 赛前价 · 开赛前 24 小时", "pinnacle_open", 24.0, "hourly"),
    ("Pinnacle 赛前价 · 开赛前 2 小时", "pinnacle_open", 2.0, "hourly"),
    ("Pinnacle 收盘价 · 开球前 10 分钟", "pinnacle_close", 1 / 6, "10m"),
    ("Betfair 交易所收盘价 · 开球前 10 分钟", "betfair_close", 1 / 6, "10m"),
]


def ok_odds(vals, key) -> bool:
    v = [float(x) for x in vals]
    if not all(math.isfinite(x) and x > 1.0 for x in v):
        return False
    return sum(1 / x for x in v) <= MAX_OVERROUND.get(key, 9.9)


def match_rows(events: dict, fd: pd.DataFrame) -> list[dict]:
    """Polymarket 的每场比赛（主赛事和 More Markets 合并）对上 football-data 的那一行。"""
    mapper = TeamMapper(set(fd["home"]) | set(fd["away"]))
    idx: dict[tuple, list] = {}
    for r in fd.to_dict("records"):
        idx.setdefault((r["home"], r["away"]), []).append(r)
    out, seen = [], set()
    for lg, evs in events.items():
        for ev in evs:
            ko = event_kickoff(ev)
            home, away, parsed = parse_event(ev)
            if ko is None or not parsed:
                continue
            fh, fa = mapper.map(home), mapper.map(away)
            if not fh or not fa or (fh, fa, ko) in seen:
                continue
            rows = [r for r in idx.get((fh, fa), []) if abs((r["date"] - ko.normalize()).days) <= 1]
            if rows:
                seen.add((fh, fa, ko))
                out.append({"league": lg, "home": fh, "away": fa, "kickoff": ko, "row": rows[0]})
    return out


def odds_by_day(matches: list[dict], source: str, hours_before: float) -> tuple[dict, set]:
    c1, cou, key = SOURCES[source]
    out, used = {}, set()
    for m in matches:
        r = m["row"]
        o = [r.get(c) for c in c1]
        if not ok_odds(o, key):
            continue
        ou = [r.get(c) for c in cou]
        mk = [{"key": "h2h", "outcomes": [{"name": m["home"], "price": float(o[0])}, {"name": "Draw", "price": float(o[1])},
                                          {"name": m["away"], "price": float(o[2])}]}]
        if ok_odds(ou, key):
            mk.append({"key": "totals", "outcomes": [{"name": "Over", "price": float(ou[0]), "point": 2.5},
                                                     {"name": "Under", "price": float(ou[1]), "point": 2.5}]})
        ev = {"home_team": m["home"], "away_team": m["away"], "commence_time": m["kickoff"].isoformat() + "Z",
              "bookmakers": [{"key": key, "markets": mk}]}
        day = (m["kickoff"] - pd.Timedelta(hours=hours_before)).normalize()
        out.setdefault(day, {}).setdefault(m["league"], []).append(ev)
        used.add((m["home"], m["away"], m["kickoff"].normalize()))
    return out, used


def season(ts) -> str:
    t = pd.Timestamp(ts)
    y = t.year if t.month >= 7 else t.year - 1
    return f"{y}/{str(y + 1)[2:]}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    events = {lg: json.loads((CACHE / f"pm_closed_{lg}_{START}_{END}.json").read_text("utf-8")) for lg in ("serie_a", "serie_b")}
    tokens = token_table(events)
    fd = load_history(ROOT / "data" / "raw")
    fd = fd[fd["date"] >= pd.Timestamp(START) - pd.Timedelta(days=2)]
    matches = match_rows(events, fd)
    print(f"Polymarket 已结束比赛对上 football-data：{len(matches)} 场")

    hourly = fetch_histories([(v["yes_token"], v["kickoff"]) for v in tokens.values() if not v["is_no"]],
                             CACHE / "pm_history", workers=8, log=None)
    # 开球前 10 分钟的决策要 10 分钟一个点的价格：只抓有收盘参考价的比赛、能按中间价成交的盘口类型
    close_keys = set()
    for src in ("pinnacle_close", "betfair_close"):
        close_keys |= odds_by_day(matches, src, 1 / 6)[1]
    mapper = TeamMapper(set(fd["home"]) | set(fd["away"]))
    need = []
    for lg, evs in events.items():
        for ev in evs:
            ko = event_kickoff(ev)
            home, away, parsed = parse_event(ev)
            if ko is None or not parsed or (mapper.map(home), mapper.map(away), ko.normalize()) not in close_keys:
                continue
            for pm in parsed:
                if HALF_SPREAD.get((lg, pm["market"].kind if pm["market"].kind not in ("home_win", "draw", "away_win") else "1x2")):
                    need.append((pm["yes_token"], ko))
    need = list(dict(need).items())
    print(f"抓开球前 3 小时、10 分钟一个点的价格：{len(need)} 个盘口（已缓存的跳过）")
    fine = fetch_histories(need, CACHE / "pm_history_10m", workers=8, hours_before=3.0, hours_after=0.2, fidelity=10)
    hist = {"hourly": hourly, "10m": {**hourly, **{k: v for k, v in fine.items() if v}}}

    results, coverage, acc = {}, {}, []
    for vname, src, hb, hkey in VARIANTS:
        obd, used = odds_by_day(matches, src, hb)
        coverage[vname] = used
        acc.append(accuracy(vname, events, hist[hkey], obd, hb))
        for rname, rule in RULES.items():
            cfg = PMBacktestConfig(hours_before=hb, edge_a=rule["edge"], edge_b=rule["edge"])
            sig = scan_days(None, events, hist[hkey], FitParams(), cfg, START, END, log=None, scan_cfg_extra=rule["extra"],
                            odds_by_day=obd, market_only=True)
            b = settle(sig, tokens, hist[hkey], cfg) if not sig.empty else sig
            if b.empty:
                print(f"{vname} · {rname}：没有信号")
                continue
            b = mark_executable(b, fetch_trades(sorted(set(b["condition_id"].dropna())), CACHE / "pm_trades"), hb)
            b["赛季"] = b["开球"].map(season)
            results[(vname, rname)] = b
            ex = b[b["有真实成交"]]
            print(f"{vname} · {rname}：{len(used)} 场有参考价，信号 {len(b)} 注，买得到 {len(ex)} 注，"
                  f"盈亏 {ex['盈亏'].sum():+.1f} / 下注 {ex['金额'].sum():.1f}")
            short = "挑剔" if rname.startswith("挑剔") else "宽松"
            b.to_csv(OUT / f"bets_{vname.replace(' · ', '_').replace(' ', '')}_{short}.csv", index=False)

    # 对照：自己的模型（挑剔规则，开赛前 2 小时），只看同一批比赛
    model = pd.read_csv(ROOT / "reports" / "pm_backtest" / "bets_开赛前2小时·模型规则.csv")
    model["开球"] = pd.to_datetime(model["开球"])
    model["key"] = list(zip(model["主队"], model["客队"], model["开球"].dt.normalize()))
    write_report(results, coverage, model, len(matches), pd.concat(acc, ignore_index=True))


def accuracy(vname: str, events: dict, hist: dict, obd: dict, hb: float) -> pd.DataFrame:
    """所有盘口（不管能不能成交）：参考价和 Polymarket 决策时刻中间价差多少、谁对结果更准（对数损失）。"""
    cfg = PMBacktestConfig(hours_before=hb, edge_a=0.5, edge_b=0.5)
    sig = scan_days(None, events, hist, FitParams(), cfg, START, END, log=None, all_kinds=True, odds_by_day=obd,
                    market_only=True, scan_cfg_extra={"tilt": {}, "fair_band": (0.0, 1.0)})
    if sig.empty:
        return pd.DataFrame()
    y = sig[(sig["方向"] == "YES") & sig["YES结果"].isin([0.0, 1.0])].dropna(subset=["中间价", "公允价"])

    def ll(p, o):
        p = np.clip(p.astype(float), 0.01, 0.99)
        return float(-np.mean(o * np.log(p) + (1 - o) * np.log(1 - p)))

    rows = []
    for kind, g in [("全部", y)] + list(y.groupby("类型")):
        d = (g["公允价"] - g["中间价"]).abs()
        rows.append({"做法": vname, "盘口类型": kind, "盘口数": len(g), "平均相差(点)": 100 * d.mean(),
                     "相差不到 2 点%": 100 * (d < 0.02).mean(),
                     "参考价减 PM 的对数损失(×1000)": 1000 * (ll(g["公允价"], g["YES结果"]) - ll(g["中间价"], g["YES结果"]))})
    return pd.DataFrame(rows)


def _fmt(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    for c in t.columns:
        if c in ("注数", "信号", "比赛"):
            t[c] = t[c].astype(int)
        elif t[c].dtype.kind == "f":
            t[c] = t[c].map(lambda v: "" if pd.isna(v) else f"{v:.1f}" if abs(v) >= 1 or v == 0 else f"{v:.2f}")
    return t


def _row(name, rule, n_match, b):
    ex = b[b["有真实成交"]] if len(b) else b
    s = summarize(ex).iloc[0] if len(ex) else pd.Series(dtype=float)
    return {"做法": name, "规则": rule, "比赛": n_match, "信号": len(b), "注数": len(ex),
            "下注金额": s.get("下注金额", 0.0), "盈亏": s.get("盈亏", 0.0), "回报率%": s.get("回报率%", np.nan),
            "平注回报率%": s.get("平注回报率%", np.nan), "平注 t": s.get("平注 t", np.nan),
            "参考价胜率%": s.get("模型胜率%", np.nan), "实际胜率%": s.get("实际胜率%", np.nan)}


def write_report(results: dict, coverage: dict, model: pd.DataFrame, n_matches: int, acc: pd.DataFrame) -> None:
    lines = ["# 用 Pinnacle 的价格和 Polymarket 比价下注：历史回测", "",
             f"生成时间：{pd.Timestamp.now(tz='Asia/Shanghai'):%Y-%m-%d %H:%M}（北京时间）。脚本：`examples/pinnacle_vs_pm/run.py`。",
             "", "不用自己的模型，改用博彩公司的价格当“公允价”：Pinnacle（或 Betfair 交易所）的胜平负 + 大小 2.5 反推两队预期进球，"
             "给 Polymarket 全部盘口定价，比 Polymarket 卖价（含手续费）便宜到门槛以上就买。Polymarket 一侧的假设和模型回测完全一样："
             "决策时刻中间价 + 半个价差、决策前 3 小时内有不差于买入成本的真实成交才算买得到、按 Polymarket 的结算算盈亏。"
             "只统计买得到的注；本金 1000、四分之一 Kelly、不复利。", ""]
    rows = []
    for vname, _src, _hb, _h in VARIANTS:
        for rname in RULES:
            b = results.get((vname, rname), pd.DataFrame(columns=["有真实成交"]))
            rows.append(_row(vname, rname, len(coverage.get(vname, ())), b))
    # 模型对照：Pinnacle 有收盘价的比赛、Betfair 有收盘价的比赛
    for vname, label in (("Pinnacle 收盘价 · 开球前 10 分钟", "自己的模型 · 开赛前 2 小时（同一批比赛）"),
                         ("Betfair 交易所收盘价 · 开球前 10 分钟", "自己的模型 · 开赛前 2 小时（Betfair 那批比赛）")):
        keys = coverage.get(vname, set())
        m = model[model["key"].isin(keys)].copy()
        m["有真实成交"] = m["有真实成交"].astype(str).str.lower().eq("true")
        rows.append(_row(label, "挑剔规则", len(keys), m))
    lines += ["## 总览（只算买得到的注）", "", _md(_fmt(pd.DataFrame(rows))), ""]
    if not acc.empty:
        kind_cn = {"1x2": "胜平负", "btts": "双方进球", "spread": "让球", "total": "总进球大小", "team_total": "单队进球大小"}
        a = acc.assign(盘口类型=acc["盘口类型"].map(lambda k: kind_cn.get(k, k)))
        lines += ["## 参考价和 Polymarket 差多少、谁更准", "",
                  "所有盘口（不管能不能成交）在决策时刻的比较。对数损失差为负 = 参考价比 Polymarket 中间价更准。", "",
                  _md(_fmt(a)), ""]

    for (vname, rname), b in results.items():
        ex = b[b["有真实成交"]]
        if len(ex) < 5:
            continue
        t = summarize(ex, ["类型"])[["类型", "注数", "下注金额", "盈亏", "回报率%", "平注 t", "模型胜率%", "实际胜率%"]]
        t = t.rename(columns={"模型胜率%": "参考价胜率%"})
        lines += [f"### {vname} · {rname}：按盘口类型", "", _md(_fmt(t)), ""]
        if ex["联赛"].nunique() > 1 or ex["赛季"].nunique() > 1:
            t = summarize(ex, ["赛季", "联赛"])[["赛季", "联赛", "注数", "下注金额", "盈亏", "回报率%", "平注 t"]]
            t["联赛"] = t["联赛"].map(LEAGUE_CN).fillna(t["联赛"])
            lines += [f"### {vname} · {rname}：按赛季、联赛", "", _md(_fmt(t)), ""]
    (OUT / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"报告：{OUT / 'report.md'}")


if __name__ == "__main__":
    main()
