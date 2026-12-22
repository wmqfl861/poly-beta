"""Polymarket 历史价格回测、ESPN 历史阵容解析、阵容缺口。"""
import json

import numpy as np
import pandas as pd

from lpoly.backtest import polymarket_study
from lpoly.data.lineup_history import parse_summary
from lpoly.model.lineup_strength import pos_group, team_match_strength
from lpoly.model.markets import Outcome
from lpoly.poly.history import price_at
from lpoly.teams import TeamRegistry


def test_price_at_uses_last_trade_before_time():
    h = [(100, 0.40), (200, 0.45), (300, 0.50)]
    assert price_at(h, 250) == 0.45 and price_at(h, 300) == 0.50
    assert np.isnan(price_at(h, 50)) and np.isnan(price_at([], 50)) and np.isnan(price_at(h, 300 + 90000))


def test_polymarket_study_applies_rules_and_range():
    ko = pd.Timestamp("2026-03-01 20:00", tz="UTC")
    home_yes = json.dumps(Outcome("home").to_dict())
    hist = pd.DataFrame([{"div": "SP1", "slug": "g1", "home": "A", "away": "B", "kickoff": ko, "family": "moneyline",
                          "token": "t1", "outcome": home_yes, "p_24h": 0.40, "p_3h": 0.42, "p_1h": 0.45}])
    # λ 主 1.7、客 1.0 → 主胜约 51%：比 0.40/0.42 高很多，比 0.45 高 6 个点
    preds = pd.DataFrame([{"div": "SP1", "date": pd.Timestamp("2026-03-01"), "home": "A", "away": "B", "lh": 1.7, "la": 1.0,
                           "rho": -0.05, "draw_infl": 0.0, "hg": 2, "ag": 1}])
    st = polymarket_study(hist, preds, 0.025, 0.04, (0.35, 0.65))
    b = st["bets"]
    assert st["n_markets"] == 1 and len(b) == 3 and set(b["y"]) == {1}
    assert np.isclose(b.loc[b["p"] == 0.40, "pnl_maker"].iloc[0], 1 / 0.40 - 1)
    # 区间改成 55%–65%：模型 51% 不在区间里，一注都不下
    assert polymarket_study(hist, preds, 0.025, 0.04, (0.55, 0.65))["bets"].empty
    # 只买第一个代币：主胜“否”那边（模型 49%、价格 0.55–0.60）本来就没优势；把价格调高让“否”有优势，再看 sides 过滤
    hist2 = hist.assign(p_24h=0.70, p_3h=0.70, p_1h=0.70)          # “否”价格 0.30，模型“否”约 49%
    assert set(polymarket_study(hist2, preds, 0.025, 0.04, (0.35, 0.65))["bets"]["y"]) == {0}
    assert polymarket_study(hist2, preds, 0.025, 0.04, (0.35, 0.65), sides="first")["bets"].empty


def test_parse_summary_minutes():
    reg = TeamRegistry()
    def pl(name, starter, sub_in=False, sub_out=False, plays=()):
        return {"starter": starter, "subbedIn": sub_in, "subbedOut": sub_out, "position": {"abbreviation": "CF"},
                "athlete": {"id": name, "displayName": name},
                "plays": [{"clock": {"displayValue": m}, "substitution": s, "redCard": r} for m, s, r in plays],
                "stats": [{"name": "shotsOnTarget", "value": 2.0}]}
    s = {"rosters": [{"homeAway": "home", "team": {"displayName": "Valencia CF"}, "roster": [
        pl("a", True), pl("b", True, sub_out=True, plays=[("68'", True, False)]),
        pl("c", False, sub_in=True, plays=[("68'", True, False)]), pl("d", True, plays=[("30'", False, True)]),
        pl("e", False)]}]}
    df = pd.DataFrame(parse_summary(s, "1", "SP1", reg)).set_index("player")
    assert list(df["minutes"]) == [90.0, 68.0, 22.0, 30.0, 0.0]
    assert df.loc["a", "team"] == "Valencia" and df.loc["a", "sot"] == 2.0 and df.loc["d", "red"]


def test_team_match_strength_flags_missing_regulars():
    rows, events = [], []
    players = [f"p{i}" for i in range(14)]
    for k in range(8):
        eid = f"e{k}"
        events.append({"event_id": eid, "kickoff": pd.Timestamp("2025-08-01", tz="UTC") + pd.Timedelta(days=7 * k)})
        starters = players[:11] if k < 7 else players[3:14]     # 最后一场三名常规主力（p0–p2）都没首发
        for p in players:
            st = p in starters
            rows.append({"event_id": eid, "team": "T", "side": "home", "player_id": p, "player": p,
                         "position": "CF" if p in ("p0", "p1", "p2") else "CM", "starter": st, "minutes": 90.0 if st else 0.0})
    out = team_match_strength(pd.DataFrame(rows), pd.DataFrame(events), half_life_matches=6)
    last, prev = out.iloc[-1], out.iloc[-2]
    assert prev["m_att"] < 0.01 and last["m_att"] > 0.25 and last["m_att"] > last["m_def"]
    assert pos_group("CD-L") == "D" and pos_group("G") == "G" and pos_group("CF-R") == "F" and pos_group("SUB") is None
