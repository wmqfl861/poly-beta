"""用 2026-12-07 抓到的真实格式数据（Pinnacle + Polymarket Gamma）测试解析与纯市场扫描。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from calcio_edge.data.odds_api import parse_event as parse_odds
from calcio_edge.data.polymarket import book_from_gamma, event_kickoff, parse_event
from calcio_edge.live.scanner import ScanConfig, scan
from calcio_edge.model.market_implied import asian_over_equiv, devig_shin, fit_rates_to_targets, implied_rates_from_odds
from calcio_edge.model.markets import AWAY, HOME, Market, fair_value, one_x_two
from calcio_edge.model.scoreline import score_matrix

SNAP = json.loads((Path(__file__).resolve().parents[1] / "examples" / "data" / "snapshot_2026-12-07.json").read_text(encoding="utf-8"))


def test_real_gamma_format_parsing():
    main, more = SNAP["polymarket"]["serie_a"][:2]
    home, away, ml = parse_event(main)
    assert (home, away) == ("Venezia FC", "US Sassuolo Calcio")
    assert [p["market"].kind for p in ml] == ["home_win", "draw", "away_win"]
    assert ml[0]["fee_rate"] == 0.05 and ml[0]["yes_bid"] == 0.42 and ml[0]["yes_ask"] == 0.43
    assert event_kickoff(main) == pd.Timestamp("2026-12-07 17:30")
    h2, a2, mm = parse_event(more)
    assert (h2, a2) == (home, away)
    kinds = [p["market"].kind for p in mm]
    assert kinds.count("spread") == 6 and kinds.count("total") == 6 and kinds.count("btts") == 1 and kinds.count("team_total") == 6
    assert len(mm) == 19  # 半场双进、半场大小、半场单队大小都被排除
    tt = {p["question"].split(": ")[-1]: p["market"] for p in mm if p["market"].kind == "team_total"}
    assert tt["US Sassuolo Calcio O/U 1.5"] == Market("team_total", 1.5, AWAY)
    assert tt["Venezia FC O/U 2.5"] == Market("team_total", 2.5, HOME)
    sp = {p["question"]: p["market"] for p in mm if p["market"].kind == "spread"}
    assert sp["Spread: US Sassuolo Calcio (-1.5)"] == Market("spread", -1.5, AWAY)


def test_gamma_quotes_as_book():
    pm = parse_event(SNAP["polymarket"]["serie_a"][0])[2][0]
    yes, no = book_from_gamma(pm, "YES"), book_from_gamma(pm, "NO")
    assert yes["asks"][0][0] == 0.43 and yes["bids"][0][0] == 0.42
    assert no["asks"][0][0] == pytest.approx(0.58) and no["bids"][0][0] == pytest.approx(0.57)


def test_odds_main_line_and_asian_inversion():
    o = parse_odds(SNAP["odds_api"]["serie_a"][0])
    assert o["source"] == "pinnacle" and o["total_line"] == 2.75 and o["over_under"] == (2.14, 1.78)
    two = {"home_team": "A", "away_team": "B", "bookmakers": [{"key": "pinnacle", "markets": [
        {"key": "h2h", "outcomes": [{"name": "A", "price": 2.0}, {"name": "B", "price": 3.8}, {"name": "Draw", "price": 3.5}]},
        {"key": "totals", "outcomes": [{"name": "Over", "price": 1.55, "point": 2.5}, {"name": "Under", "price": 2.45, "point": 2.5},
                                       {"name": "Over", "price": 1.98, "point": 3.0}, {"name": "Under", "price": 1.90, "point": 3.0}]}]}]}
    assert parse_odds(two)["total_line"] == 3.0  # 选大小赔率最接近的主盘
    P = score_matrix(1.5, 1.2, -0.10, max_goals=12)
    assert asian_over_equiv(P, 2.5) == pytest.approx(fair_value(P, Market("total", 2.5)))
    targets = [(Market("home_win"), fair_value(P, Market("home_win"))), (Market("draw"), fair_value(P, Market("draw"))),
               (Market("away_win"), fair_value(P, Market("away_win"))), (lambda M: asian_over_equiv(M, 2.75), asian_over_equiv(P, 2.75))]
    out = fit_rates_to_targets(targets, rho=-0.05, free="rho")
    assert abs(out["lam"] - 1.5) < 2e-3 and abs(out["mu"] - 1.2) < 2e-3 and abs(out["rho"] + 0.10) < 5e-3


def test_side_events_are_skipped():
    corners = [ev for ev in SNAP["polymarket"]["serie_a"] if ev["slug"].endswith("total-corners")]
    assert corners and all(parse_event(ev)[2] == [] for ev in corners)  # 角球大小也叫 totals，必须排除
    assert parse_event(corners[0])[:2] == ("Venezia FC", "US Sassuolo Calcio")


def test_market_only_scan_on_snapshot():
    cfg = ScanConfig(bankroll=1000.0)
    sig = scan(None, SNAP["polymarket"], None, SNAP["odds_api"], cfg, now=pd.Timestamp("2026-12-07 04:10"))
    a, b = sig[sig["联赛"] == "serie_a"], sig[sig["联赛"] == "serie_b"]
    assert len(a) == 2 * (22 + 23) and len(b) == 2 * (31 + 31)
    assert sig["公允价"].between(0, 1).all()
    o = parse_odds(SNAP["odds_api"]["serie_a"][1])
    imp = implied_rates_from_odds(o["h2h"], o["over_under"], o["total_line"], free="rho")
    assert one_x_two(score_matrix(imp["lam"], imp["mu"], imp["rho"], max_goals=12)) == pytest.approx(tuple(devig_shin(o["h2h"])), abs=1e-4)
    key = ["主队", "客队", "盘口"]
    both = sig[sig["方向"] == "YES"].merge(sig[sig["方向"] == "NO"], on=key, suffixes=("_y", "_n"))
    assert len(both) == 45 + 62 and np.allclose(both["公允价_y"] + both["公允价_n"], 1.0)
    # 意甲：Polymarket 与 Pinnacle 推出的公允价几乎一致，扣掉吃单费后没有 3 个百分点以上的机会，挂单也挤不进买一
    assert (a["动作"] == "观望").all()
    # 意乙：只挂单；每场最多 5 张；挂单价在买一和卖一之间；优势 ≥ 5 个百分点；单场合计不超过 3%
    assert not (b["动作"] == "吃单").any()
    mk = b[b["动作"] == "挂单"]
    assert 0 < len(mk) <= 10 and (mk.groupby("主队").size() <= 5).all()
    assert (mk["优势"] >= 0.05 - 1e-9).all() and mk["挂单价"].between(0.05, 0.95).all()
    assert ((mk["卖一"].isna()) | (mk["挂单价"] < mk["卖一"])).all() and ((mk["买一"].isna()) | (mk["挂单价"] >= mk["买一"] - 1e-9)).all()
    assert (mk.groupby("主队")["建议金额"].sum() <= 0.03 * 1000 + 1e-6).all()
    assert sig["建议金额"].sum() <= 0.15 * 1000 + 1e-6  # 单日合计上限
    assert mk["公允价"].between(*cfg.fair_band).all()


def test_markets_without_a_fee_are_scanned_without_one():
    """feesEnabled 为 false 的盘口不收手续费：吃单成本就是卖一价。"""
    import copy

    free = copy.deepcopy(SNAP["polymarket"]["serie_a"])
    for ev in free:
        for m in ev["markets"]:
            m["feesEnabled"] = False
    now = pd.Timestamp("2026-12-07 04:10")
    paid, free = (scan(None, {"serie_a": evs}, None, SNAP["odds_api"], ScanConfig(), now=now)
                  for evs in (SNAP["polymarket"]["serie_a"], free))
    paid, free = (s[(s["动作"] != "挂单") & s["含费成本"].notna()] for s in (paid, free))
    assert len(paid) > 50 and (paid["含费成本"] > paid["卖一"]).all()
    assert len(free) > 50 and np.allclose(free["含费成本"].astype(float), free["卖一"].astype(float))


def test_news_applied_to_market_only_when_fresher_than_odds():
    import copy

    snap = copy.deepcopy(SNAP)
    for ev in snap["odds_api"]["serie_a"]:
        ev["bookmakers"][0]["last_update"] = "2026-12-07T04:00:00Z"
    adj = pd.DataFrame([{"home": "Venezia", "away": "Sassuolo", "dlog_home": -0.10, "dlog_away": 0.0, "newest_news_utc": "2026-12-07T05:00:00"},
                        {"home": "Fiorentina", "away": "Cagliari", "dlog_home": -0.10, "dlog_away": 0.0, "newest_news_utc": "2026-12-07T03:00:00"}])
    pm = {"serie_a": snap["polymarket"]["serie_a"]}
    base = scan(None, pm, None, snap["odds_api"], ScanConfig(), now=pd.Timestamp("2026-12-07 06:00"))
    sig = scan(None, pm, None, snap["odds_api"], ScanConfig(), now=pd.Timestamp("2026-12-07 06:00"), adjust=adj)
    lam = lambda s, h: s.loc[s["主队"] == h, "λ"].iloc[0]  # noqa: E731
    assert lam(sig, "Venezia") == pytest.approx(lam(base, "Venezia") * np.exp(-0.10))   # 新闻比赔率新 → 加上
    assert lam(sig, "Fiorentina") == pytest.approx(lam(base, "Fiorentina"))             # 新闻比赔率旧 → 市场已消化，不加
    assert sig.loc[sig["主队"] == "Venezia", "定价来源"].iloc[0].endswith("+新闻")
