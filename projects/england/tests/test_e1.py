"""E1 研究：时间窗列事件、决策时点、取价、面板、回归、策略表。全部离线。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engpoly.data import polymarket as pm_api
from engpoly.research import e1


def test_list_closed_events_uses_date_windows(monkeypatch):
    calls = []

    def fake(url, params=None):
        calls.append(params)
        lo = pd.Timestamp(params["start_date_min"])
        n = 100 if params["offset"] == 0 and lo == pd.Timestamp("2025-07-02T00:00:00Z") else 3
        return [{"id": f'{params["start_date_min"]}-{params.get("version")}-{params["offset"]}-{i}',
                 "startDate": params["start_date_min"]} for i in range(n)]

    monkeypatch.setattr(pm_api, "get_json", fake)
    evs = pm_api.list_closed_events_recent(1, pd.Timestamp("2025-08-01", tz="UTC"),
                                           now=pd.Timestamp("2025-08-20", tz="UTC"))
    windows = sorted({c["start_date_min"] for c in calls})
    assert windows[0] == "2025-07-02T00:00:00Z" and len(windows) == 5    # 7/2 起每 10 天一个窗
    assert all("offset" in c and c["offset"] <= 100 for c in calls)
    assert any(c["offset"] == 100 for c in calls)                       # 满页时翻下一页
    assert len(evs) == len({e["id"] for e in evs}) and len(evs) > 100


@pytest.mark.parametrize("ko,expected", [
    ("2026-12-05 15:00", "2026-12-04 16:00"),   # 周六 → 周五 16:00（英国时间，冬令时 = UTC）
    ("2026-12-07 20:00", "2026-12-04 16:00"),   # 周一 → 上周五
    ("2026-12-08 19:45", "2026-12-08 16:00"),   # 周二晚 → 当天周二 16:00
    ("2026-12-10 19:45", "2026-12-08 16:00"),   # 周四 → 周二
    ("2025-08-16 11:30", "2025-08-15 15:00"),   # 夏令时：英国 16:00 = UTC 15:00
])
def test_decision_time(ko, expected):
    got = e1.decision_time(pd.Timestamp(ko, tz="UTC"))
    assert got == pd.Timestamp(expected, tz="UTC")


def test_price_at_respects_staleness():
    h = pd.DataFrame({"time": pd.to_datetime(["2026-12-04 10:00", "2026-12-04 14:30"], utc=True), "price": [0.4, 0.45]})
    assert e1.price_at(h, pd.Timestamp("2026-12-04 15:00", tz="UTC")) == 0.45
    assert e1.price_at(h, pd.Timestamp("2026-12-04 09:00", tz="UTC")) is None
    assert e1.price_at(h, pd.Timestamp("2026-12-05 15:00", tz="UTC"), max_age_hours=6) is None


def test_build_panel_joins_and_devigs():
    ko = pd.Timestamp("2026-12-05 15:00", tz="UTC")
    tokens = pd.DataFrame([{"league": "EPL", "match_key": "m1", "home": "Arsenal", "away": "Chelsea",
                            "kickoff_utc": ko.isoformat(), "token_id": t, "sel": s, "resolved_price": rp}
                           for t, s, rp in (("t1", "home_win", 1), ("t2", "draw", 0), ("t3", "away_win", 0), ("t4", "over25", 1))])
    times = pd.to_datetime(["2026-12-04 14:00", "2026-12-05 14:50"], utc=True)
    prices = pd.concat([pd.DataFrame({"token_id": t, "time": times, "price": p})
                        for t, p in (("t1", [0.50, 0.52]), ("t2", [0.27, 0.26]), ("t3", [0.24, 0.23]), ("t4", [0.55, 0.57]))])
    matches = pd.DataFrame([{"date": pd.Timestamp("2026-12-05 15:00"), "home": "Arsenal", "away": "Chelsea",
                             "season": "2627", "hg": 2, "ag": 1, "psc_h": np.nan,
                             "bfe_h": 1.95, "bfe_d": 3.8, "bfe_a": 4.3, "bfec_h": 1.9, "bfec_d": 3.9, "bfec_a": 4.5,
                             "bfe_o25": 1.8, "bfe_u25": 2.2, "bfec_o25": 1.75, "bfec_u25": 2.3}])
    panel = e1.build_panel(tokens, prices, matches)
    assert len(panel) == 4 and set(panel["book"]) == {"betfair_ex"}
    r = panel.set_index("sel")
    assert r.loc["home_win", "y"] == 1 and r.loc["draw", "y"] == 0 and r.loc["over25", "y"] == 1
    assert r.loc["home_win", "pm_dec"] == 0.50 and r.loc["home_win", "pm_close"] == 0.52
    s = r.loc[["home_win", "draw", "away_win"], "book_dec"].sum()
    assert s == pytest.approx(1.0, abs=1e-6)


def test_logit_fit_recovers_coefficients():
    rng = np.random.default_rng(0)
    n = 20000
    x = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(0.3 + 1.2 * x)))).astype(float)
    b, se = e1.logit_fit(y, np.column_stack([np.ones(n), x]), np.arange(n) // 2)
    assert b[0] == pytest.approx(0.3, abs=0.06) and b[1] == pytest.approx(1.2, abs=0.06)
    assert 0 < se[1] < 0.05


def test_strategy_table_counts_bets_and_costs():
    n = 40
    panel = pd.DataFrame({"league": "ELC", "match_key": [f"m{i}" for i in range(n)],
                          "kickoff_utc": pd.date_range("2026-08-01", periods=n, freq="D", tz="UTC"),
                          "pm_dec": 0.40, "book_dec": [0.50] * 20 + [0.40] * 20, "book_close": 0.48,
                          "y": [1, 0] * 20})
    t = e1.strategy_table(panel, thresholds=(0.05,), half_spread=0.005, fee_rate=0.05)
    row = t.iloc[0]
    cost = 0.405 + 0.05 * 0.405 * 0.595
    assert row["bets"] == 20 and row["avg_edge_dec"] == pytest.approx(0.50 - cost)
    assert row["clv"] == pytest.approx((0.48 - cost) / cost)
