"""Polymarket 历史数据：已结束的德甲/德乙比赛盘口 + 每小时价格，用来直接检验模型在 Polymarket 上能不能赚钱。

    python scripts/pm_history.py            # 输出 data/pm_history.csv（价格请求缓存在 data/cache/pm_hist/）
每个盘口只取第一个结果的价格（另一个结果 ≈ 1 − 价格）。取开球前 24 小时、6 小时、1 小时和开球前最后一个价格。
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
import requests  # noqa: E402

from blpoly.polymarket.gamma import parse_market, teams_of_event  # noqa: E402

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
TAGS = {"BL1": "1494", "BL2": "102864"}
SKIP = ("exact score", "player props", "halftime", "half time", "corners", "cards", "first goal", "winner", "top scorer", "relegat", "promot")
KEEP_TYPES = {"moneyline", "totals", "spreads", "both_teams_to_score", "soccer_team_totals"}
CACHE = Path("data/cache/pm_hist2")


def closed_events(tag: str, s: requests.Session) -> list[dict]:
    out, off = [], 0
    while True:
        r = s.get(f"{GAMMA}/events", params={"tag_id": tag, "closed": "true", "limit": 100, "offset": off,
                                              "order": "startDate", "ascending": "true"}, timeout=30)
        r.raise_for_status()
        page = r.json()
        if not page:
            break
        out += page
        off += len(page)
        if len(page) < 100:
            break
    return out


def keep_main_line(spec) -> bool:
    k, ln = spec.kind, spec.line
    if k in ("home_win", "draw", "away_win", "btts_yes"):
        return True
    if k in ("total_over", "total_under"):
        return ln in (1.5, 2.5, 3.5)
    if k == "spread":
        return ln is not None and abs(ln) in (1.5, 2.5)
    if k in ("team_over", "team_under"):
        return ln in (0.5, 1.5, 2.5)
    return False


def history(token: str, s: requests.Session, ko_ts: int) -> list[dict]:
    """开球前 3 天到开球的每小时价格。interval=max 只覆盖最近约一个月，所以显式给时间窗。"""
    f = CACHE / f"{token}.json"
    if f.exists():
        return json.loads(f.read_text())
    for attempt in range(5):
        r = s.get(f"{CLOB}/prices-history", params={"market": token, "startTs": ko_ts - 3 * 86400, "endTs": ko_ts + 300,
                                                     "fidelity": 60}, timeout=30)
        if r.status_code == 429:
            time.sleep(2 * (attempt + 1))
            continue
        r.raise_for_status()
        h = r.json().get("history", [])
        f.write_text(json.dumps(h))
        return h
    return []


def price_at(h: list[dict], ts: float) -> float | None:
    p = None
    for x in h:
        if x["t"] <= ts:
            p = x["p"]
        else:
            break
    return p


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    s = requests.Session()
    rows = []
    for lg, tag in TAGS.items():
        evs = closed_events(tag, s)
        games: dict[tuple, dict] = {}
        for e in evs:
            title = (e.get("title") or "")
            low = title.lower()
            if " vs" not in low or any(k in low for k in SKIP):
                continue
            base = title.replace(" - More Markets", "").strip()
            key = (base, e.get("eventDate"))
            g = games.setdefault(key, {"events": [], "start": e.get("startTime")})
            g["events"].append(e)
            g["start"] = g["start"] or e.get("startTime")
        print(lg, "closed events", len(evs), "matches", len(games), flush=True)
        for (base, day), g in games.items():
            teams = None
            for e in g["events"]:
                teams = teams_of_event(e) or teams
            if not teams or not g["start"]:
                continue
            home, away = teams
            for e in g["events"]:
                for m in e.get("markets", []):
                    toks = parse_market(m, home, away)
                    if not toks or toks[0].sports_market_type not in KEEP_TYPES:
                        continue
                    t0 = toks[0]
                    if not keep_main_line(t0.spec) and not keep_main_line(t0.spec.complement()):
                        continue
                    res = json.loads(m.get("outcomePrices") or "[]")
                    rows.append({"league": lg, "event_date": day, "kickoff": g["start"], "home_pm": home, "away_pm": away,
                                 "type": t0.sports_market_type, "kind": t0.spec.kind, "line": t0.spec.line, "team": t0.spec.team,
                                 "negate": t0.spec.negate, "token": t0.token_id, "resolved_first": float(res[0]) if res else None,
                                 "volume": float(m.get("volumeNum") or 0)})
    df = pd.DataFrame(rows).drop_duplicates("token")
    print("tokens to fetch:", len(df), flush=True)

    def work(item):
        tok, ko_ts = item
        try:
            return tok, history(tok, s, ko_ts)
        except Exception:  # noqa: BLE001
            return tok, None

    hist = {}
    t_start = time.time()
    items = list(zip(df["token"], [int(k.timestamp()) for k in pd.to_datetime(df["kickoff"], utc=True)]))
    with ThreadPoolExecutor(8) as ex:
        for i, (tok, h) in enumerate(ex.map(work, items)):
            hist[tok] = h
            if i % 500 == 0:
                print(f"  {i}/{len(df)} ({time.time() - t_start:.0f}s)", flush=True)
    ko = pd.to_datetime(df["kickoff"], utc=True)
    for col, hrs in (("p24", 24), ("p6", 6), ("p1", 1), ("p0", 1 / 60)):
        df[col] = [price_at(hist.get(t) or [], (k - pd.Timedelta(hours=hrs)).timestamp()) for t, k in zip(df["token"], ko)]
    df["n_points"] = [len(hist.get(t) or []) for t in df["token"]]
    df.to_csv("data/pm_history.csv", index=False)
    print(df.groupby(["league", "type"]).agg(n=("token", "size"), with_p24=("p24", lambda x: x.notna().sum()),
                                             with_p1=("p1", lambda x: x.notna().sum())).to_string())


if __name__ == "__main__":
    main()
