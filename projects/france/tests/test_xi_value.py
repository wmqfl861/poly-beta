"""首发身价（法甲）：Transfermarkt 名字对应、常规/上一场首发、预计首发修正、引擎只在法甲启用。"""
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from ligue_poly.config import load_config
from ligue_poly.data.tm_players import TMPlayers, norm, player_table
from ligue_poly.model import lineup_value as LV
from ligue_poly.model.lineup import compute_player_values
from ligue_poly.pipeline import Engine, MatchInfo
from ligue_poly.synthetic import synthetic_league, synthetic_squad


@pytest.fixture()
def tm(tmp_path):
    pd.DataFrame({"club_id": [1, 2, 3, 4], "name": ["FC Toulouse", "Paris Saint-Germain Football Club",
                                                     "Racing Club de Lens", "FC Lorient"]}).to_csv(
        tmp_path / "clubs.csv.gz", index=False)
    pl = pd.DataFrame({
        "player_id": [1, 2, 3, 4, 5],
        "name": ["Aron Dønnum", "Kang-in Lee", "Ismaëlo Ganiou", "Aiyegun Tosin", "Florian Sotoca"],
        "first_name": ["Aron", "Kang-in", "Ismaëlo", "Aiyegun", "Florian"],
        "last_name": ["Dønnum", "Lee", "Ganiou", "Tosin", "Sotoca"],
        "date_of_birth": ["1998-04-20", "2001-02-19", "2006-01-01", "1998-06-01", "1990-10-25"],
        "position": ["Attack", "Midfield", "Defender", "Attack", "Attack"],
        "sub_position": ["Right Winger", "Attacking Midfield", "Centre-Back", "Centre-Forward", "Right Winger"],
        "last_season": [2025] * 5, "current_club_id": [1, 2, 3, 4, 3]})
    pl.to_csv(tmp_path / "players.csv.gz", index=False)
    pd.DataFrame({"player_id": [1, 2, 2, 3, 4, 5],
                  "date": ["2025-06-01", "2025-01-01", "2026-01-01", "2026-01-01", "2026-01-01", "2026-01-01"],
                  "market_value_in_eur": [6e6, 1e7, 2e7, 8e6, 3e6, 2e6],
                  "current_club_id": [1, 2, 2, 3, 4, 3]}).to_csv(tmp_path / "player_valuations.csv.gz", index=False)
    return TMPlayers(tmp_path)


def test_name_matching_rules(tm):
    assert norm("Aron Dønnum") == norm("Aron Donnum") == "aron donnum"
    assert tm.match("Aron Donnum", "Toulouse") == 1          # ø → o
    assert tm.match("Lee Kang-In", "Paris SG") == 2          # 词序不同
    assert tm.match("Tosin Aiyegun", "Lorient") == 4
    assert tm.match("Pierre Ganiou", "Lens") == 3            # 同队里姓唯一
    assert tm.match("Pierre Ganiou", "Nice") is None         # 别的队不乱配
    v, age, pos = tm.value_age(2, pd.Timestamp("2025-06-01"))
    assert v == 1e7 and 24 < age < 25 and pos == "Attacking Midfield"
    assert tm.value_age(2, pd.Timestamp("2026-02-01"))[0] == 2e7
    assert tm.value_age(2, pd.Timestamp("2024-08-01"))[0] == 1e7       # 之后 180 天内第一笔
    assert pd.isna(tm.value_age(2, pd.Timestamp("2023-01-01"))[0])


def test_unmatched_players_get_team_median_or_min(tm):
    rows = []
    for ev in range(3):
        for pid, name, start in ((101, "Pierre Ganiou", True), (105, "Florian Sotoca", True),
                                 (102, "Unknown Regular", True), (103, "Unknown Kid", ev == 0)):
            rows.append({"event_id": ev, "date": f"2026-0{ev + 1}-10", "team": "Lens", "player_id": pid,
                         "name": name, "position": "M", "starter": start})
    p = player_table(tm, pd.DataFrame(rows), pd.Timestamp("2026-03-01"), 0.15, 0.10).set_index("player_id")
    assert p.loc[101, "matched"] and p.loc[105, "matched"] and not p.loc[102, "matched"]
    assert p.loc[102, "value"] == pytest.approx(5e6)   # 常规首发：已对上首发的中位数
    assert p.loc[103, "value"] == pytest.approx(2e6)   # 偶尔首发：最低值
    assert p.loc[101, "group"] == "DEF" and p.loc[105, "group"] == "ATT"


def _espn_rows():
    """6 场：1–11 号是常规首发；最后一场 12 号顶替 11 号；13（替补门将）、14（替补后卫）每场在替补席。"""
    rows = []
    for ev in range(6):
        xi = list(range(1, 12)) if ev < 5 else list(range(1, 11)) + [12]
        for pid in xi + [13, 14] + ([11] if ev == 5 else [12]):
            rows.append({"event_id": ev, "date": pd.Timestamp("2026-08-10", tz="UTC") + pd.Timedelta(days=7 * ev),
                         "team": "A", "player_id": pid, "starter": pid in xi})
    return pd.DataFrame(rows)


PLAYERS = {1: {"ab": 16.0, "group": "GK", "name": "GK1"}, 13: {"ab": 14.0, "group": "GK", "name": "GK2"},
           14: {"ab": 14.5, "group": "DEF", "name": "D5"}, 12: {"ab": 14.0, "group": "ATT", "name": "A7"},
           **{i: {"ab": 16.0, "group": "DEF", "name": f"D{i}"} for i in range(2, 6)},
           **{i: {"ab": 16.5, "group": "ATT", "name": f"A{i}"} for i in range(6, 12)}}


def test_team_inputs_and_expected_xi():
    inp = LV.team_inputs(_espn_rows(), "A", pd.Timestamp("2026-10-01", tz="UTC"))
    assert sorted(inp["typ"]) == list(range(1, 12))
    assert sorted(inp["prev"]) == list(range(1, 11)) + [12]
    assert {13, 14} <= set(inp["pool"])
    base = LV.xi_adjustment(inp, PLAYERS)  # 没有伤停信息：预计首发 = 上一场首发（12 号顶替 11 号）
    assert base["source"] == "expected" and base["dev_att"] == pytest.approx((14.0 - 16.5) / 6, abs=1e-3)
    assert base["d_att"] == pytest.approx(LV.K_ATT * base["dev_att"], abs=1e-4) and base["d_def"] == 0
    gk_out = LV.xi_adjustment(inp, PLAYERS, availability={1: 0.0})  # 主力门将缺阵 → 替补门将（后场里算 2 份）
    assert gk_out["dev_def"] == pytest.approx(2 * (14.0 - 16.0) / 6, abs=1e-3)
    assert gk_out["d_def"] == pytest.approx(LV.K_DEF * gk_out["dev_def"], abs=1e-4)
    assert gk_out["changes"] == [{"out": "GK1", "pi": 0.0, "in": "GK2"}, {"out": "A11（常规首发，上一场未首发）", "pi": None}]
    assert LV.xi_adjustment(inp, PLAYERS, availability={11: 0.2})["changes"][-1] == {"out": "A11", "pi": 0.2}
    half = LV.xi_adjustment(inp, PLAYERS, availability={1: 0.5})  # 出场概率 50%：期望值
    assert half["dev_def"] == pytest.approx(gk_out["dev_def"] / 2, abs=1e-3)
    official = LV.xi_adjustment(inp, PLAYERS, lineup=list(range(1, 12)))  # 官方首发 = 常规首发 → 不修正
    assert official["source"] == "official" and official["d_att"] == official["d_def"] == 0
    unknown = LV.xi_adjustment(inp, PLAYERS, lineup=list(range(1, 6)) + [901, 902, 903, 904, 905, 906])
    # 不认识的首发（本赛季没出场过）按中性处理，不再按全队最低值算；≥ 3 人时标为 official_partial
    assert unknown["d_att"] == 0 and unknown["unknown_starters"] == 6 and unknown["source"] == "official_partial"
    weak_players = {**PLAYERS, **{i: {"ab": 10.0, "group": "ATT", "name": f"Y{i}"} for i in range(901, 907)}}
    weak = LV.xi_adjustment(inp, weak_players, lineup=list(range(1, 6)) + [901, 902, 903, 904, 905, 906])
    assert weak["d_att"] == pytest.approx(-0.08) and weak["source"] == "official"  # 认识的弱阵容：封顶 0.08


def _r1_players():
    """审计复现 R1：常规首发 11 人实力值 15.5，近 5 场大名单里另有一名小将（13.2，全队最低）。"""
    p = {i: {"ab": 15.5, "group": g, "name": f"P{i}"} for i, g in enumerate(["GK"] + ["DEF"] * 4 + ["ATT"] * 6, 1)}
    p[12] = {"ab": 13.2, "group": "ATT", "name": "bench kid"}
    return p


R1_INPUTS = {"typ": list(range(1, 12)), "prev": list(range(1, 12)), "pool": list(range(1, 13))}


def _as_players(extra):  # 与 Engine._xi_inputs 同样的转换
    return {int(p["id"]): {"ab": float(p["ab"]), "group": str(p["group"]), "name": str(p["name"])}
            for p in extra["players"]}


def test_xi_returning_star_raises_attack(tmp_path):
    """伤愈复出的主力（实力值 17.2，近 5 场不在大名单）进入官方首发，顶替一名常规首发：进攻应上调。
    修复前 runner 只传近 5 场大名单里的球员，他被按全队最低值算：d_att −0.0368（方向相反）。"""
    from ligue_poly import runner

    rows = [{"id": i, "team": "Lyon", "matched": True, **v} for i, v in _r1_players().items()]
    rows += [{"id": 99, "team": "Lyon", "ab": 17.2, "group": "ATT", "name": "returning star", "matched": True},
             {"id": 500, "team": "Nice", "ab": 18.0, "group": "ATT", "name": "other team", "matched": True}]
    extra = runner.xi_team_extra(R1_INPUTS, rows, "Lyon")
    players = _as_players(extra)
    assert 99 in players and 500 not in players  # 全队本赛季球员都在，别的队不混进来
    lineup = list(range(1, 11)) + [99]
    r = LV.xi_adjustment(extra, players, lineup=lineup)
    assert r["source"] == "official" and r["unknown_starters"] == 0
    assert r["dev_att"] == pytest.approx((5 * 15.5 + 17.2) / 6 - 15.5, abs=1e-3)
    assert r["d_att"] == pytest.approx(LV.K_ATT * ((5 * 15.5 + 17.2) / 6 - 15.5), abs=1e-4) and r["d_att"] > 0.027
    # 即使他真的不认识（本赛季没出场过），也只按中性处理，不再拉低进攻
    filtered = {k: v for k, v in players.items() if k in set(R1_INPUTS["pool"])}
    assert LV.xi_adjustment(R1_INPUTS, filtered, lineup=lineup)["d_att"] == 0
    # 走完整引擎：runner 放进 info.extra 的输入 → 官方首发修正进入 details
    e, truth = _engine(tmp_path)
    h, a = truth["teams"][0], truth["teams"][1]
    rows_h = [{**x, "team": h} for x in rows if x["team"] == "Lyon"]
    i = MatchInfo("F1", h, a, datetime.now(timezone.utc) + timedelta(hours=1),
                  home_squad=compute_player_values(synthetic_squad(h, matches_played=20)))
    i.extra["xi"] = {h: runner.xi_team_extra(R1_INPUTS, rows_h, h)}
    i.lineups[h] = {"starting": lineup, "bench": [], "fetched_at": datetime.now(timezone.utc).isoformat()}
    lu = e.predict(i).details["lineup"]["home"]
    assert lu["source"] == "official" and lu["unknown_starters"] == 0 and lu["d_att"] == pytest.approx(r["d_att"], abs=1e-4)
    assert lu["missing"][0]["player"].startswith("首发身价（官方首发")


def test_xi_no_cross_group_replacement():
    """预计首发：缺阵前锋没有同位置组的替补时，不再由替补门将顶上，而是按该组本队最低实力值补位。"""
    p = {i: {"ab": 15.5, "group": g, "name": f"P{i}"} for i, g in enumerate(["GK"] + ["DEF"] * 4 + ["ATT"] * 6, 1)}
    p[20] = {"ab": 14.9, "group": "GK", "name": "reserve keeper"}
    inp = {"typ": list(range(1, 12)), "prev": list(range(1, 12)), "pool": list(range(1, 12)) + [20]}
    r = LV.xi_adjustment(inp, p, availability={11: 0.0})
    assert r["changes"] == [{"out": "P11", "pi": 0.0, "in": None}]  # 修复前："in": "reserve keeper"
    assert r["d_att"] == 0 and r["source"] == "expected"  # 本队中前场最低值也是 15.5
    p[12] = {"ab": 13.0, "group": "ATT", "name": "injured kid"}  # 近期名单里更弱的中前场球员（伤了，不在替补席）
    inp["pool"] = inp["pool"] + [12]
    r = LV.xi_adjustment(inp, p, availability={11: 0.0, 12: 0.0})
    assert r["changes"][0]["in"] is None
    assert r["dev_att"] == pytest.approx((13.0 - 15.5) / 6, abs=1e-3) and r["d_def"] == 0  # 门将没有被算进中前场
    p[30] = {"ab": 15.0, "group": "ATT", "name": "bench winger"}
    inp["pool"] = inp["pool"] + [30]
    assert LV.xi_adjustment(inp, p, availability={11: 0.0})["changes"][0]["in"] == "bench winger"  # 有同组替补照旧


def test_xi_unknown_starter_is_neutral():
    players = {**_r1_players(), 99: {"ab": 17.2, "group": "ATT", "name": "star"}}
    one = LV.xi_adjustment(R1_INPUTS, players, lineup=list(range(1, 11)) + [777])  # 1 人不认识
    assert one["unknown_starters"] == 1 and one["source"] == "official" and one["d_att"] == one["d_def"] == 0
    three = LV.xi_adjustment(R1_INPUTS, players, lineup=list(range(1, 8)) + [99, 777, 778, 779])  # 3 人不认识
    dev = (2 * 15.5 + 17.2) / 3 - 15.5  # 认识的中前场：P6、P7 与 star
    assert three["unknown_starters"] == 3 and three["source"] == "official_partial"
    assert three["dev_att"] == pytest.approx(dev, abs=1e-3)
    assert three["d_att"] == pytest.approx(LV.K_ATT * dev * 8 / 11, abs=1e-4)  # 修正按 (11 − 3)/11 缩小
    assert three["d_def"] == 0


def _engine(tmp_path):
    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path)
    cfg["leagues"] = ["F1"]
    hist, truth = synthetic_league("F1", seed=8)
    e = Engine(cfg)
    e.load_history(history=hist)
    e.fit(ref_date=hist.date.max() + pd.Timedelta(days=3))
    return e, truth


def test_engine_uses_xi_only_where_enabled(tmp_path):
    e, truth = _engine(tmp_path)
    h, a = truth["teams"][0], truth["teams"][1]
    kick = datetime.now(timezone.utc) + timedelta(days=2)
    inp = LV.team_inputs(_espn_rows(), "A", pd.Timestamp("2026-10-01", tz="UTC"))
    players = [{"id": k, **v} for k, v in PLAYERS.items()]

    def info():
        sq = compute_player_values(synthetic_squad(h, matches_played=20))
        i = MatchInfo("F1", h, a, kick, home_squad=sq)
        i.api_availability[h] = {1: {"pi": 0.0, "source": "api", "status": "injured"}}
        i.extra["xi"] = {h: {**inp, "players": players}}
        return i

    p = e.predict(info())
    lu = p.details["lineup"]["home"]
    assert lu["missing"][0]["player"].startswith("首发身价（预计首发")
    assert lu["d_def"] == pytest.approx(LV.K_DEF * 2 * (14.0 - 16.0) / 6, abs=1e-3)
    assert {"player": "GK1", "pi": 0.0, "replacement": "GK2"} in lu["missing"]
    e.cfg["model"]["xi_value"]["leagues"] = []  # 关掉 → 退回 ESPN 球员价值的阵容修正
    p2 = e.predict(info())
    assert not any(str(m.get("player", "")).startswith("首发身价") for m in p2.details["lineup"]["home"]["missing"])
