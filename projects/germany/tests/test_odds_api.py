"""F20：odds_frame 的选家顺序和选线（缓存和 --no-odds 见 test_odds_cache_fallback.py）。"""
import pandas as pd

from blpoly.data.odds_api import odds_frame, pinnacle_frame


def _book(key, h2h=None, totals=None):
    mk = []
    if h2h:
        mk.append({"key": "h2h", "outcomes": [{"name": n, "price": p} for n, p in h2h.items()]})
    if totals:
        mk.append({"key": "totals", "outcomes": [{"name": n, "price": p, "point": pt} for pt, n, p in totals]})
    return {"key": key, "last_update": "2026-12-17T10:00:00Z", "markets": mk}


def _ev(books, home="A", away="B"):
    return {"home_team": home, "away_team": away, "commence_time": "2026-12-18T19:30:00Z", "bookmakers": books}


def test_prefers_pinnacle_then_falls_back_per_market():
    ev = _ev([_book("matchbook", {"A": 2.0, "Draw": 3.4, "B": 3.9}, [(2.5, "Over", 1.8), (2.5, "Under", 2.0)]),
              _book("pinnacle", None, [(2.75, "Over", 2.1), (2.75, "Under", 1.75), (2.25, "Over", 1.7), (2.25, "Under", 2.15)])])
    r = odds_frame([ev]).iloc[0]
    assert (r.h, r.d, r.a, r.book_1x2) == (2.0, 3.4, 3.9, "matchbook")       # Pinnacle 没有胜平负：下一家
    assert r.book_ou == "pinnacle" and r.total_line in (2.25, 2.75)            # 大小球 Pinnacle 有：没有 2.5 时取最接近的
    assert r["asof"] == pd.Timestamp("2026-12-17T10:00:00Z")                  # r.asof 会取到 Series.asof 方法


def test_line_25_preferred_and_incomplete_h2h_skipped():
    ev = _ev([_book("pinnacle", {"A": 2.1, "Draw": 3.5, "B": 3.6}, [(3.5, "Over", 3.0), (3.5, "Under", 1.4), (2.5, "Over", 1.9), (2.5, "Under", 1.95)])])
    r = odds_frame([ev]).iloc[0]
    assert (r.total_line, r.over, r.under, r.book_1x2) == (2.5, 1.9, 1.95, "pinnacle")
    bad = _ev([_book("pinnacle", {"A": 2.1, "B": 3.6})])                     # 缺平局：这场没有参考
    assert odds_frame([bad]).empty
    only_mb = _ev([_book("matchbook", {"A": 2.0, "Draw": 3.4, "B": 3.9})])
    assert pinnacle_frame([only_mb]).empty and not odds_frame([only_mb]).empty
