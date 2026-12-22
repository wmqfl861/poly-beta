"""ESPN 解析与停赛/缺阵推断（不联网，用与真实返回同结构的数据）。"""
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from ligue_poly.data.espn import (AvailabilityRules, espn_position, estimate_absent_pi, events_to_df,
                                  infer_availability, last_match_before, season_squads, summary_lineups,
                                  summary_player_rows, yellow_suspension_start)
from ligue_poly.model.lineup import compute_player_values
from ligue_poly.news_ai.extract import Fact, aggregate


def _p(pid, starter=True, sub_in=False, sub_out=False, pos=("CD-L", "Center Left Defender"), **st):
    stats = {"totalGoals": 0, "goalAssists": 0, "shotsOnTarget": 0, "totalShots": 0, "yellowCards": 0, "redCards": 0}
    stats.update(st)
    return {"starter": starter, "subbedIn": sub_in, "subbedOut": sub_out,
            "position": {"abbreviation": pos[0], "name": pos[1]},
            "athlete": {"id": str(pid), "displayName": f"P{pid}"},
            "stats": [{"name": k, "value": float(v)} for k, v in stats.items()]}


def test_yellow_suspension_start_matches_lfp_calendar():
    # 2026-09-19（周六）第 5 张黄牌 → 9-23（周三）纪律委员会 → 9-29（周二）生效：与 LFP 公告一致
    assert yellow_suspension_start(date(2026, 9, 19)) == date(2026, 9, 29)
    # 周三的比赛：下周三开会、再下周二生效
    assert yellow_suspension_start(date(2026, 9, 23)) == date(2026, 10, 6)


def test_positions():
    assert espn_position("G", "Goalkeeper") == "G"
    assert espn_position("CD-R", "Center Right Defender") == "D"
    assert espn_position("LB", "Left Back") == "D"
    assert espn_position("DM", "Defensive Midfielder") == "M"
    assert espn_position("RF", "Right Forward") == "F"
    assert espn_position("SUB", "Substitute") is None


def test_summary_minutes_cards_and_lineups():
    s = {"header": {"id": "77", "competitions": [{"date": "2026-12-06T14:00Z"}]},
         "rosters": [{"team": {"id": "167", "displayName": "Lyon"}, "formation": "4-3-3", "roster": (
             [_p(1, pos=("G", "Goalkeeper"))] + [_p(k) for k in range(2, 11)]
             + [_p(11, sub_out=True, pos=("CF", "Forward"), totalGoals=1, shotsOnTarget=2)]
             + [_p(12, starter=False, sub_in=True, pos=("SUB", "Substitute")),
                _p(13, starter=False, pos=("SUB", "Substitute"))])}],
         "keyEvents": [
             {"type": {"text": "Substitution", "type": "substitution"}, "clock": {"value": 3600.0},
              "participants": [{"athlete": {"id": "12"}}, {"athlete": {"id": "11"}}]},
             {"type": {"text": "Red Card", "type": "red-card"}, "clock": {"value": 4800.0, "displayValue": "80'"},
              "participants": [{"athlete": {"id": "5"}}]}]}
    df = summary_player_rows(s, "F1").set_index("player_id")
    assert df.loc[11, "minutes"] == 60 and df.loc[12, "minutes"] == 30 and df.loc[13, "minutes"] == 0
    assert df.loc[5, "minutes"] == 80  # 被罚下
    assert df.loc[11, "goals"] == 1 and df.loc[11, "position"] == "F" and df.loc[1, "position"] == "G"
    assert pd.isna(df.loc[12, "position"]) and df["team"].iloc[0] == "Lyon"
    lu = summary_lineups(s)
    assert len(lu["Lyon"]["starting"]) == 11 and 12 in lu["Lyon"]["bench"]
    s["rosters"][0]["roster"] = [_p(1, starter=False)]  # 名单未公布
    assert summary_lineups(s) == {}


def _season(team="Lyon", n=8, start=datetime(2026, 9, 5, 19, tzinfo=timezone.utc), absent=None, red=None,
            yellows=None):
    """n 场联赛，每周一场；17 人轮换。absent/red/yellows: {场次序号: player_id 或 [player_id]}。"""
    rows = []
    absent, red, yellows = absent or {}, red or {}, yellows or {}
    for k in range(n):
        when = pd.Timestamp(start + timedelta(days=7 * k))
        for pid in range(1, 15):
            if pid in (absent.get(k) or []):
                continue
            starter = pid <= 11
            rows.append({"event_id": f"e{k}", "league": "F1", "date": when, "team": team, "team_id": "167",
                         "player_id": pid, "name": f"P{pid}", "position": "M" if pid > 1 else "G",
                         "starter": starter, "subbed_in": not starter and pid == 12, "subbed_out": False,
                         "minutes": 90.0 if starter else (20.0 if pid == 12 else 0.0), "goals": 0.0,
                         "assists": 0.0, "shots_on": 0.0, "shots": 0.0,
                         "yellow": float(pid in (yellows.get(k) or [])), "red": float(red.get(k) == pid),
                         "saves": 0.0, "key_passes": 0.0})
    return pd.DataFrame(rows)


def _squad(players, team="Lyon"):
    return compute_player_values(season_squads(players)[team])


def test_infer_red_card_and_absence():
    pl = _season(absent={7: [3]}, red={7: 4})
    sq = _squad(pl)
    kick = pl["date"].max() + pd.Timedelta(days=7)
    av = infer_availability(pl, "Lyon", kick, sq, AvailabilityRules(absent_pi=0.6, absent2_pi=0.4))
    assert av[4]["status"] == "suspended" and av[4]["pi"] == 0.0 and av[4]["source"] == "rule"
    assert av[3]["status"] == "absent" and av[3]["pi"] == 0.6 and av[3]["source"] == "absence"
    # 杯赛里已执行停赛 → 不再标记
    cup = [pl["date"].max() + pd.Timedelta(days=3)]
    assert 4 not in infer_availability(pl, "Lyon", kick, sq, domestic_extra=cup)
    # 上一场缺席是因为再上一场的红牌 → 本场复出，不算缺阵
    pl2 = _season(red={6: 5}, absent={7: [5]})
    av2 = infer_availability(pl2, "Lyon", kick, _squad(pl2))
    assert 5 not in av2


def test_infer_yellow_accumulation():
    # 2 号球员第 1、2、4、5、6 场各一张黄牌 → 第 6 场（序号 5）满 5 张
    pl = _season(n=7, yellows={0: [2], 1: [2], 3: [2], 4: [2], 5: [2]})
    sq = _squad(pl)
    fifth = pl.loc[pl["event_id"] == "e5", "date"].iloc[0]
    eff = pd.Timestamp(yellow_suspension_start(fifth.date()), tz="UTC")
    # 第 7 场（序号 6）在生效日之前 → 可以出场；生效日后的第一场 → 停赛
    assert pl.loc[pl["event_id"] == "e6", "date"].iloc[0] < eff
    nxt = pl["date"].max() + pd.Timedelta(days=7)
    assert nxt >= eff
    av = infer_availability(pl, "Lyon", nxt, sq)
    assert av[2]["status"] == "suspended" and "第 5 张黄牌" in av[2]["reason"]
    # 再往后一场（停赛已执行）→ 不再标记
    pl_more = pd.concat([pl, _season(n=1, start=nxt.to_pydatetime()).assign(event_id="e7")])
    assert 2 not in infer_availability(pl_more, "Lyon", nxt + pd.Timedelta(days=7), _squad(pl_more))


def test_estimate_absent_pi_and_rest_days():
    pl = _season(n=12, absent={3: [2], 7: [2, 3], 8: [3]})
    sq = {"Lyon": _squad(pl)}
    est = estimate_absent_pi(pl, sq, min_obs=1)
    assert est["n1"] >= 2 and 0 <= est["absent_pi"] <= 1
    ev = events_to_df({"events": [
        {"id": "1", "date": "2026-11-26T20:00Z", "status": {"type": {"completed": True, "state": "post"}},
         "competitions": [{"competitors": [
             {"homeAway": "home", "team": {"id": "174", "displayName": "AS Monaco"}, "score": "1"},
             {"homeAway": "away", "team": {"id": "9", "displayName": "Ajax"}, "score": "0"}]}]},
        {"id": "2", "date": "2026-11-30T20:00Z", "status": {"type": {"completed": False, "state": "pre"}},
         "competitions": [{"competitors": [
             {"homeAway": "home", "team": {"id": "174", "displayName": "AS Monaco"}},
             {"homeAway": "away", "team": {"id": "175", "displayName": "Lens"}}]}]}]}, "x")
    assert ev.loc[0, "home"] == "Monaco" and ev.loc[0, "hg"] == 1 and pd.isna(ev.loc[1, "hg"])
    last = last_match_before(ev, {"174", "175"}, pd.Timestamp("2026-11-30T20:00Z"))
    assert last == {"174": pd.Timestamp("2026-11-26T20:00Z")}
    # 排在联赛之前、扫描时还没踢的周中比赛也要算（到联赛开球时已经踢完）
    last2 = last_match_before(ev, {"174", "175"}, pd.Timestamp("2026-12-03T20:00Z"))
    assert last2 == {"174": pd.Timestamp("2026-11-30T20:00Z"), "175": pd.Timestamp("2026-11-30T20:00Z")}
    # 比赛本身（不同来源开球时间差几分钟）不能被当成"上一场"
    assert "175" not in last_match_before(ev, {"175"}, pd.Timestamp("2026-11-30T20:03Z"))
    ev.loc[1, "status"] = "STATUS_POSTPONED"
    assert "175" not in last_match_before(ev, {"175"}, pd.Timestamp("2026-12-03T20:00Z"))


def _susp(published, eff, n=1, status="out"):
    return Fact(team="Lyon", player="P4", player_id=None, fact_type="suspension", status=status,
                rotation_level="none", direction="negative", expected_return=None, affects_next_match=True,
                is_official=True, is_rumor=False, confidence=1.0, evidence="e", summary_zh="停赛", url="u",
                source="ligue1.com", published=published, reliability=1.0, effective_from=eff,
                suspension_matches=n)


def test_news_suspension_effective_date():
    pub = datetime(2026, 9, 24, 8, tzinfo=timezone.utc)  # 周三纪律委员会，周四见报
    f = _susp(pub, "2026-09-29")
    # 周末（生效前）的比赛：不受影响
    assert not aggregate([f], match_date=datetime(2026, 9, 27, 19, tzinfo=timezone.utc), now=pub)["Lyon"].availability
    # 生效后的第一场：即使新闻已经发布 10 天也照样生效
    st = aggregate([f], match_date=datetime(2026, 10, 4, 19, tzinfo=timezone.utc),
                   now=datetime(2026, 10, 4, 12, tzinfo=timezone.utc))["Lyon"]
    assert list(st.availability.values())[0]["pi"] == 0.0
    # 1 场停赛早已执行完 → 不再适用
    assert not aggregate([f], match_date=datetime(2026, 10, 18, 19, tzinfo=timezone.utc),
                         now=datetime(2026, 10, 18, 12, tzinfo=timezone.utc))["Lyon"].availability


def test_plus_minus_and_next_match():
    from ligue_poly.runner import next_match_after

    def ro(tid, name, base):
        return {"team": {"id": tid, "displayName": name}, "roster": (
            [_p(base + k) for k in range(11)] + [_p(base + 11, starter=False, sub_in=True)])}
    s = {"header": {"id": "5", "competitions": [{"date": "2026-11-01T20:00Z"}]},
         "rosters": [ro("167", "Lyon", 100), ro("176", "Marseille", 200)],
         "keyEvents": [
             {"type": {"text": "Goal", "type": "goal"}, "scoringPlay": True, "clock": {"value": 600.0},
              "team": {"id": "167"}, "participants": [{"athlete": {"id": "109"}}]},
             {"type": {"text": "Substitution", "type": "substitution"}, "clock": {"value": 3600.0},
              "participants": [{"athlete": {"id": "111"}}, {"athlete": {"id": "110"}}]},
             {"type": {"text": "Own Goal", "type": "own-goal"}, "scoringPlay": True, "clock": {"value": 4200.0},
              "team": {"id": "176"}, "participants": [{"athlete": {"id": "105"}}]},
             {"type": {"text": "Goal", "type": "goal"}, "scoringPlay": True, "clock": {"value": 5520.0},
              "team": {"id": "167"}, "participants": [{"athlete": {"id": "111"}}]}]}
    df = summary_player_rows(s, "F1").set_index("player_id")
    assert (df.loc[100, "gf_on"], df.loc[100, "ga_on"]) == (2, 1)  # 踢满：2 进 1 失（含补时第 92 分钟）
    assert (df.loc[110, "gf_on"], df.loc[110, "ga_on"]) == (1, 0)  # 第 60 分钟被换下
    assert (df.loc[111, "gf_on"], df.loc[111, "ga_on"]) == (1, 1)  # 第 60 分钟替补登场
    assert (df.loc[200, "gf_on"], df.loc[200, "ga_on"]) == (1, 2) and df.loc[200, "opponent"] == "Lyon"
    assert df.loc[100, "team_gf"] == 2 and df.loc[100, "team_ga"] == 1
    ev = pd.DataFrame([
        {"event_id": "a", "league": "uefa.champions", "kickoff": pd.Timestamp("2026-11-04T20:00Z"), "state": "pre",
         "completed": False, "status": "STATUS_SCHEDULED", "home": None, "away": "Lyon", "home_espn": "Ajax",
         "away_espn": "Lyon", "home_id": "9", "away_id": "167", "hg": None, "ag": None},
        {"event_id": "b", "league": "F1", "kickoff": pd.Timestamp("2026-11-08T20:00Z"), "state": "pre",
         "completed": False, "status": "STATUS_SCHEDULED", "home": "Marseille", "away": "Nice", "home_espn": "",
         "away_espn": "", "home_id": "176", "away_id": "2502", "hg": None, "ag": None}])
    nxt = next_match_after(ev, {"Lyon": "167", "Marseille": "176"}, pd.Timestamp("2026-11-01T20:00Z"))
    assert nxt["Lyon"] == {"in_days": 3.0, "competition": "UEFA Champions League", "opponent": "Ajax",
                           "venue": "away"}
    assert "Marseille" not in nxt  # 7 天后，超出 6 天窗口


def test_player_layer_research_detects_missing_star():
    from ligue_poly.research.player_layer import PlayerLayerConfig, prepare_rows, team_deltas, player_values

    rows = []
    start = pd.Timestamp("2026-08-15T19:00Z")
    for k in range(9):
        for team, base in (("Lyon", 100), ("Nice", 300)):
            for i in range(16):
                pid = base + i
                if k == 8 and pid == 109:  # 第 9 场：头号射手缺席
                    continue
                starter = i < 11 or (k == 8 and team == "Lyon" and i == 11)
                rows.append({"event_id": f"e{k}", "league": "F1", "date": start + pd.Timedelta(days=7 * k), "team": team,
                             "team_id": "1", "player_id": pid, "name": f"P{pid}", "position": "F" if i >= 8 else "M",
                             "starter": starter, "subbed_in": False, "subbed_out": False,
                             "minutes": 90.0 if starter else 0.0, "goals": 1.0 if pid == 109 else 0.0,
                             "assists": 0.0, "shots_on": 2.0 if pid == 109 else 0.2, "shots": 0.0, "yellow": 0.0,
                             "red": 0.0, "saves": 0.0, "key_passes": 0.0, "gf_on": 1.0, "ga_on": 1.0,
                             "team_gf": 1.0, "team_ga": 1.0, "opponent": "x"})
    r = prepare_rows([pd.DataFrame(rows)])
    ko = start + pd.Timedelta(days=56)
    prior = r[r["date"] < ko.normalize()]
    cfg = PlayerLayerConfig()
    vals = player_values(prior, ko.normalize(), cfg)
    assert vals.at[109, "v_att"] > vals.at[105, "v_att"]
    d = team_deltas(r, prior, vals, "e8", "Lyon", ko, cfg, AvailabilityRules())
    assert d["d_att_or"] < -0.05  # 实际首发少了头号射手 → 进攻明显下降
    d_nice = team_deltas(r, prior, vals, "e8", "Nice", ko, cfg, AvailabilityRules())
    assert abs(d_nice["d_att_or"]) < 0.02  # 对手阵容不变
