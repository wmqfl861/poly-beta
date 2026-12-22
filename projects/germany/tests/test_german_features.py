"""德国专门特征：德国杯前后、德甲德乙一起建模时升降级球队的状态和 Elo 带过去（回测没有提升，默认不用，但要保证能跑）。"""
import numpy as np
import pandas as pd

from blpoly.data.pokal import team_dates
from blpoly.model.goal_glm import JointFeatureBuilder, cup_features, cup_index


def test_cup_features_window():
    idx = cup_index(pd.DataFrame({"team": ["A", "A"], "date": pd.to_datetime(["2026-10-28", "2026-12-02"])}))
    f = cup_features(idx, "A", pd.Timestamp("2026-10-31"), 7.0)  # 周三杯赛、周六联赛
    assert f["cup_recent"] == 1.0 and f["cup_next"] == 0.0 and f["rest_all"] == 3.0
    g = cup_features(idx, "A", pd.Timestamp("2026-11-29"), 7.0)  # 下周二要踢杯赛
    assert g["cup_recent"] == 0.0 and g["cup_next"] == 1.0 and g["rest_all"] == 7.0
    assert cup_features(idx, "B", pd.Timestamp("2026-11-29"), 7.0)["cup_recent"] == 0.0


def test_pokal_names_map_to_league_names():
    P = pd.DataFrame({"season": [2026, 2026], "kickoff": pd.to_datetime(["2026-08-16T13:30Z", "2026-08-17T16:00Z"], utc=True),
                      "home": ["Würzburger Kickers", "SC Verl"], "away": ["FC Bayern München", "Hertha BSC"]})
    teams = {("BL1", 2026): {"Bayern Munich", "Dortmund"}, ("BL2", 2026): {"Hertha", "Darmstadt"}}
    d = team_dates(P, teams)
    assert set(d["team"]) == {"Bayern Munich", "Hertha"}  # 业余队对不上就丢掉


def _season(lg, year, teams, start, rng):
    rows, day = [], pd.Timestamp(f"{year}-08-20")
    for i, h in enumerate(teams):
        for a in teams:
            if h == a:
                continue
            rows.append({"league": lg, "date": day + pd.Timedelta(days=start + len(rows)), "home": h, "away": a,
                         "hg": int(rng.poisson(1.6)), "ag": int(rng.poisson(1.2))})
    return rows


def test_joint_builder_carries_teams_across_leagues():
    rng = np.random.default_rng(1)
    rows = []
    for y in range(2014, 2022):
        bl1 = ["A", "B", "C"] if y < 2018 else ["A", "B", "X"]      # 2018 起 C 降级、X 升级
        bl2 = ["X", "Y", "Z"] if y < 2018 else ["C", "Y", "N"]      # Z 掉到德丙，N 从德丙升上来
        rows += _season("BL1", y, bl1, 0, rng) + _season("BL2", y, bl2, 0, rng)
    h = pd.DataFrame(rows)
    jb = JointFeatureBuilder(min_moves=1, trans_n=3)  # 小样本：每季每队只踢 4 场
    F = jb.process(h)
    s18 = F[(F["season"] == 2018)]
    first_x = s18[(s18["league"] == "BL1") & ((s18["home"] == "X") | (s18["away"] == "X"))].iloc[0]
    side = "h" if first_x["home"] == "X" else "a"
    assert first_x[f"{side}_up"] == 1.0 and first_x[f"{side}_promoted"] == 1.0
    assert not np.isnan(first_x[f"{side}_gf_l"])  # 德乙的状态带进了德甲
    first_c = s18[(s18["league"] == "BL2") & ((s18["home"] == "C") | (s18["away"] == "C"))].iloc[0]
    side = "h" if first_c["home"] == "C" else "a"
    assert first_c[f"{side}_down"] == 1.0
    first_n = s18[(s18["league"] == "BL2") & ((s18["home"] == "N") | (s18["away"] == "N"))].iloc[0]
    side = "h" if first_n["home"] == "N" else "a"
    assert first_n[f"{side}_new3"] == 1.0
    assert jb.pool["up"] and jb.pool["down"] and jb.pool["new3"]


def test_europe_features_before_after_and_knockout():
    from blpoly.model.goal_glm import europe_features
    E = pd.DataFrame({"team": ["A", "A", "A"], "date": pd.to_datetime(["2026-10-21", "2026-11-04", "2027-02-17"]),
                      "ko": [False, False, True]})
    idx, ko = cup_index(E), cup_index(E[E["ko"]])
    f = europe_features(idx, ko, "A", pd.Timestamp("2026-10-25"), 7.0)  # 周三欧冠、周日联赛
    assert f["eu_recent"] == 1.0 and f["eu_next"] == 0.0 and f["rest_all"] == 4.0
    g = europe_features(idx, ko, "A", pd.Timestamp("2027-02-14"), 7.0)  # 下周三欧冠淘汰赛
    assert g["eu_next"] == 1.0 and g["eu_next_ko"] == 1.0
    h = europe_features(idx, ko, "A", pd.Timestamp("2026-11-01"), 7.0)
    assert h["eu_next"] == 1.0 and h["eu_next_ko"] == 0.0
