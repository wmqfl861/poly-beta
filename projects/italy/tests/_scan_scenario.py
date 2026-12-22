"""v1 回归测试用的固定扫描场景（只用标准库和 pandas，不导入 calcio_edge）：
同一份输入分别交给改动前、改动后的 scan() / paper.record()，结果要逐行相同。

tests/data/v1_scan_golden.csv、tests/data/v1_ledger_golden.csv 是用 2026-12-14 改动前的代码按这个场景生成的
（生成脚本见 tests/data/make_v1_golden.py）。"""
from __future__ import annotations

import json
import random

import pandas as pd

LEAGUES = {"serie_a": ("A00", "A01", "A02", "A03", "A04", "A05", "A06", "A07"),
           "serie_b": ("B00", "B01", "B02", "B03", "B04", "B05")}
HOURS = (2.0, 2.5, 1.5, 30.0)  # 各场离开球的小时数：前三场在开赛前 1–3 小时内，最后一场不在


def _mkt(q, mtype, outcomes, toks, line=None, **extra):
    m = {"question": q, "sportsMarketType": mtype, "outcomes": json.dumps(outcomes), "clobTokenIds": json.dumps(toks), **extra}
    if line is not None:
        m["line"] = line
    return m


def events(now: pd.Timestamp) -> dict:
    out = {}
    for lg, teams in LEAGUES.items():
        evs = []
        for k in range(len(teams) // 2):
            h, a = teams[2 * k], teams[2 * k + 1]
            ko = (now + pd.Timedelta(hours=HOURS[k % len(HOURS)])).isoformat() + "Z"
            t = f"{lg[-1]}{k}"
            main = [
                {**_mkt(f"Will {h} win on 2026-12-20?", "moneyline", ["Yes", "No"], [f"{t}h", f"{t}hn"]), "gameStartTime": ko},
                _mkt(f"Will {h} vs. {a} end in a draw?", "moneyline", ["Yes", "No"], [f"{t}d", f"{t}dn"]),
                _mkt(f"Will {a} win on 2026-12-20?", "moneyline", ["Yes", "No"], [f"{t}a", f"{t}an"]),
            ]
            more = [
                _mkt(f"{h} vs. {a}: O/U 2.5", "totals", ["Over", "Under"], [f"{t}o", f"{t}u"], 2.5),
                _mkt("Both Teams to Score?", "both_teams_to_score", ["Yes", "No"], [f"{t}b", f"{t}bn"]),
                _mkt(f"Spread: {h} (-1.5)", "spreads", [h, a], [f"{t}s", f"{t}sn"], -1.5),
                _mkt(f"{h} vs. {a}: {h} O/U 1.5", "soccer_team_totals", ["Over", "Under"], [f"{t}th", f"{t}thn"], 1.5),
                _mkt(f"{h} vs. {a}: {a} O/U 0.5", "soccer_team_totals", ["Over", "Under"], [f"{t}ta", f"{t}tan"], 0.5),
            ]
            evs.append({"title": f"{h} vs. {a}", "markets": main})
            evs.append({"title": f"{h} vs. {a} - More Markets", "markets": more})
        out[lg] = evs
    return out


def _yes_book(tok: str) -> dict:
    """确定性的订单簿：中间价 0.15–0.85，价差 1–4 个价位，有的盘口没有买单。"""
    rng = random.Random("book-" + tok)
    mid = rng.uniform(0.15, 0.85)
    spread = rng.choice((0.01, 0.01, 0.02, 0.03, 0.04))
    bid = round(round((mid - spread / 2) * 100) / 100, 2)
    ask = round(bid + spread, 2)
    no_bid = rng.random() < 0.12
    bids = [] if no_bid else [(bid, float(rng.choice((40, 300, 1500)))), (round(bid - 0.01, 2), 500.0)]
    asks = [(ask, float(rng.choice((8, 60, 900, 3000)))), (round(ask + 0.01, 2), 800.0)]
    return {"bids": bids, "asks": asks}


def book_fn(token: str) -> dict:
    tok = str(token)
    base = tok[:-1] if tok.endswith("n") else tok
    yb = _yes_book(base)
    if not tok.endswith("n"):
        return yb
    # NO 那一边：价格互补
    return {"bids": [(round(1 - p, 2), s) for p, s in yb["asks"]], "asks": [(round(1 - p, 2), s) for p, s in yb["bids"]]}


def adjust() -> pd.DataFrame:
    """两场有新闻调整，其余没有。"""
    return pd.DataFrame([
        {"home": "A00", "away": "A01", "dlog_home": 0.03, "dlog_away": -0.03, "newest_news_utc": "2026-12-20T10:00:00"},
        {"home": "B02", "away": "B03", "dlog_home": -0.02, "dlog_away": 0.02, "newest_news_utc": "2026-12-20T10:00:00"},
    ])


def cfg_kwargs(variant: str) -> dict:
    """几种设定：默认挑剔规则（有时段）、不限时段、宽松规则（更多信号，单日上限会起作用）。"""
    base = dict(bankroll=1000.0, w_model=0.0, model_only_extra_edge=0.0, days_ahead=7, edge_max=0.12,
                draw_theta={"serie_a": 0.02, "serie_b": 0.04}, total_shrink={"serie_a": 0.6, "serie_b": 0.6},
                tilt={"serie_a": {"c00": -0.1, "cd": 0.1, "cdc": 0.2, "c1": 0.2}})
    if variant == "selective":
        return {**base, "fair_band": (0.30, 0.70), "kinds": ("1x2", "btts", "spread", "team_total"), "act_hours": (1.0, 3.0)}
    if variant == "anytime":
        return {**base, "fair_band": (0.30, 0.70), "kinds": ("1x2", "btts", "spread", "team_total"), "act_hours": None}
    return {**base, "edge_max": 0.30}  # loose：门槛照旧，但优势上限放宽、全部盘口、不限时段
