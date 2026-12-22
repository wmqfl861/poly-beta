"""M7 首发阵容指标：只用开球前的数据；首发换下主力时进攻比变小、缺阵比例变大。"""
from __future__ import annotations

import pandas as pd

from engpoly.research import lineup_lab as ll


def _rows(n_matches=6, bench_star_last=False):
    rows = []
    squad = [f"P{i}" for i in range(14)]
    for k in range(n_matches):
        ko = pd.Timestamp("2023-01-01 15:00") + pd.Timedelta(days=7 * k)
        for team, home in (("A", True), ("B", False)):
            xi = squad[:11]
            if bench_star_last and team == "A" and k == n_matches - 1:
                xi = squad[1:12]                          # 最后一场 A 队的头号射手 P0 没首发
            for p in squad:
                st = p in xi
                rows.append({"season": "2223", "fixture": k, "kickoff": ko, "home": "A", "away": "B", "team": team,
                             "was_home": home, "name": f"{team}{p}", "position": "FWD" if p == "P0" else "MID",
                             "minutes": 90.0 if st else 0.0, "starts": 1.0 if st else 0.0,
                             "expected_goals": (0.8 if p == "P0" else 0.05) if st else 0.0,
                             "expected_assists": 0.05 if st else 0.0, "has_xg": True})
    return pd.DataFrame(rows)


def test_features_use_only_earlier_matches_and_react_to_lineups():
    f = ll.lineup_features(_rows(bench_star_last=True)).sort_values("kickoff")
    last = f.iloc[-1]
    assert last["A_h"] < -0.1 and last["C_h"] > last["C_a"]              # 主力射手没首发
    g = ll.lineup_features(_rows(bench_star_last=False)).sort_values("kickoff")
    pd.testing.assert_frame_equal(f.iloc[:-1].reset_index(drop=True), g.iloc[:-1].reset_index(drop=True))
