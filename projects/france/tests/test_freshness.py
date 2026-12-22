"""离线补 ESPN 比分（P1-3 第 1 步）、数据新鲜度（P1-3 第 3 步）、身价数据停更后的沿用（P1-7 第 1 步）。"""
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

from ligue_poly.config import load_config
from ligue_poly.data import squad_value
from ligue_poly.pipeline import Engine, freshness

CSV = """Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HS,AS,HST,AST,HC,AC
F1,29/11/2026,Lyon,Lens,1,0,12,9,5,3,6,4
F1,06/12/2026,Nice,Lyon,2,2,10,14,4,6,5,7
F1,06/12/2026,Lens,Brest,0,1,11,8,3,4,7,2
"""


def _event(eid, day, h, a, hs, as_, done=True):
    return {"id": eid, "date": f"{day}T20:00Z", "status": {"type": {"completed": done, "state": "post" if done else "pre"}},
            "competitions": [{"competitors": [
                {"homeAway": "home", "team": {"id": "1", "displayName": h}, "score": str(hs)},
                {"homeAway": "away", "team": {"id": "2", "displayName": a}, "score": str(as_)}]}]}


def _engine(tmp_path, monkeypatch):
    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path)
    cfg["leagues"] = ["F1"]
    cfg["model"]["xg_history"]["enabled"] = False
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "F1_2627.csv").write_text(CSV)
    esp = tmp_path / "cache" / "espn"
    esp.mkdir(parents=True)
    # 已缓存的单日赛程（以前的扫描抓过）：12-12 两场已完赛；没有 calendar 缓存，靠文件名找日期
    (esp / "fra.1_scoreboard_dates-20261212.json").write_text(json.dumps({"events": [
        _event("1", "2026-12-12", "Olympique Lyonnais", "OGC Nice", 2, 1),
        _event("2", "2026-12-12", "Stade Brestois 29", "RC Lens", 0, 0)]}))

    def no_network(self, *a, **k):
        raise AssertionError("离线不该联网")

    monkeypatch.setattr(requests.Session, "get", no_network)
    monkeypatch.setattr("ligue_poly.data.football_data.current_season", lambda today=None: 2026)
    return Engine(cfg)


def test_offline_history_uses_cached_espn_scores(tmp_path, monkeypatch):
    eng = _engine(tmp_path, monkeypatch)
    h = eng.load_history(download=False)
    new = h[h["date"] == pd.Timestamp("2026-12-12")]
    assert len(new) == 2 and eng.espn_merged == {"F1": 2}
    r = new[new["home"] == "Lyon"].iloc[0]
    assert (r["away"], r["hg"], r["ag"]) == ("Nice", 2.0, 1.0) and pd.isna(r["hs"])  # 只有比分
    assert len(h) == 5 and h["hs"].notna().sum() == 3


def test_freshness_flags_missing_round(tmp_path, monkeypatch):
    eng = _engine(tmp_path, monkeypatch)
    eng.load_history(download=False)
    now = datetime(2026, 12, 14, 8, tzinfo=timezone.utc)
    # ESPN 上还有一场 12-13 已完赛、但历史里没有（缓存里没有那天的赛程）→ 缺一轮的告警
    ev = pd.DataFrame({"kickoff": pd.to_datetime(["2026-12-12T20:00Z", "2026-12-13T16:00Z", "2026-12-20T16:00Z"]),
                       "completed": [True, True, False], "home": ["Lyon", "Monaco", "Lens"],
                       "away": ["Nice", "Lille", "Lyon"]})
    eng.value_info = {"data_until": "2026-06-11", "age_days": 251, "carried_forward": True,
                      "teams_with_value": {"F1": 16}, "teams_missing": {"F1": ["Le Mans", "Troyes"]}}
    f = freshness(eng, {"F1": ev}, {"status": "cache", "snapshot_age_min": 40}, now=now)
    hist = f["history"]["F1"]
    assert hist["missing_completed"] == 1 and hist["last_result"] == "2026-12-12" and hist["score_only_matches"] == 2
    assert hist["espn_merged"] == 2
    text = "；".join(f["alerts"])
    assert "缺 1 场" in text and "251 天" in text and "沿用最后一批" in text and "Le Mans、Troyes" in text
    assert "修正层模型不存在" in text and f["reference"]["status"] == "cache"
    ok = freshness(eng, {"F1": ev[ev["home"] != "Monaco"]}, None, now=now)
    assert ok["history"]["F1"]["missing_completed"] == 0 and not any("缺" in a for a in ok["alerts"])
    from ligue_poly.report import _freshness_banner

    assert "数据新鲜度提示" in _freshness_banner(f) and "缺 1 场" in _freshness_banner(f)


def _valuations():
    rows = []
    rng = np.random.default_rng(1)
    for t in range(8):
        for p in range(14):
            pid = t * 100 + p
            for d in pd.date_range("2024-01-15", "2026-06-11", freq="90D").append(pd.DatetimeIndex(["2026-06-11"])):
                rows.append({"player_id": pid, "date": d, "market_value_in_eur": float(rng.integers(1, 20)) * 1e6,
                             "team": f"T{t}", "in_scope": True})
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def test_value_prior_survives_stale_dataset():
    pv = _valuations()
    # 断档前：与标准窗口逐位相同（不改变任何输出）
    for d in ("2026-12-15", "2027-03-01"):
        a = squad_value.squad_values(pv, [pd.Timestamp(d)], 365)
        b, info = squad_value.squad_values_carry(pv, [pd.Timestamp(d)], 365)
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
        assert info["carried"] == []
    # 365 天窗口到 2027-06 之后一个球员都不剩；沿用后仍有 ≥ 6 队有身价
    late = pd.Timestamp("2027-08-15")
    assert squad_value.squad_values(pv, [late], 365).empty
    b, info = squad_value.squad_values_carry(pv, [late], 365)
    assert int((b["n_players"] >= 12).sum()) >= 6 and info["carried"] == ["2027-08-15"]
    assert info["data_until"] == "2026-06-11"


def _summary(h, a, hs, as_, stats_h, stats_a, done=True):
    def team(side, name, stats):
        return {"homeAway": side, "team": {"displayName": name},
                "statistics": [{"name": k, "displayValue": str(v)} for k, v in stats.items()]}
    return {"header": {"competitions": [{"date": "2026-12-12T20:00Z", "status": {"type": {"completed": done}},
                                         "competitors": [{"homeAway": "home", "team": {"displayName": h}, "score": str(hs)},
                                                         {"homeAway": "away", "team": {"displayName": a}, "score": str(as_)}]}]},
            "boxscore": {"teams": [team("home", h, stats_h), team("away", a, stats_a)]}}


def test_espn_team_stats_fill(tmp_path, monkeypatch):
    """E9 / P1-3 第 2 步：summary_team_stats 解析赛后统计（缺项为 NaN、未完赛为 None）；fill_stats_from_espn 打开时
    "只有比分"的比赛补上射门 / 射正 / 角球（只读缓存的 summary，不联网），关着时与以前一样只有比分。"""
    from ligue_poly.data.espn import summary_team_stats

    s = _summary("Olympique Lyonnais", "OGC Nice", 2, 1, {"totalShots": 15, "shotsOnTarget": 6, "wonCorners": 7, "saves": 2},
                 {"totalShots": 9, "shotsOnTarget": 3})
    st = summary_team_stats(s)
    assert (st["home"], st["away"], st["hg"], st["ag"]) == ("Lyon", "Nice", 2.0, 1.0)
    assert (st["hs"], st["as_"], st["hst"], st["ast"], st["hc"]) == (15.0, 9.0, 6.0, 3.0, 7.0) and np.isnan(st["ac"])
    assert summary_team_stats(_summary("Olympique Lyonnais", "OGC Nice", 0, 0, {}, {}, done=False)) is None
    assert summary_team_stats({"header": {}}) is None and summary_team_stats(None) is None

    eng = _engine(tmp_path, monkeypatch)
    esp = tmp_path / "cache" / "espn"
    (esp / "fra.1_summary_event-1.json").write_text(json.dumps(s))  # 只缓存了 Lyon–Nice 的赛后 summary
    h = eng.load_history(download=False)  # 默认关闭：只有比分
    assert h[h["date"] == pd.Timestamp("2026-12-12")]["hs"].isna().all() and eng.espn_stats_filled == {}
    eng.cfg["player_data"]["fill_stats_from_espn"] = True
    h = eng.load_history(download=False)
    new = h[h["date"] == pd.Timestamp("2026-12-12")].set_index("home")
    assert (new.at["Lyon", "hs"], new.at["Lyon", "as_"], new.at["Lyon", "hst"], new.at["Lyon", "hc"]) == (15.0, 9.0, 6.0, 7.0)
    assert np.isnan(new.at["Lyon", "ac"]) and new.loc["Brest", ["hs", "hst", "hc"]].isna().all()  # 没缓存 summary：保持空
    assert eng.espn_stats_filled == {"F1": 1} and eng.espn_merged == {"F1": 2}
    assert h["hs"].notna().sum() == 4  # CSV 的 3 场 + 补上的 1 场；CSV 行不受影响
    f = freshness(eng, None, None, now=datetime(2026, 12, 14, 8, tzinfo=timezone.utc))
    assert f["history"]["F1"]["score_only_matches"] == 1 and f["history"]["F1"]["espn_stats_filled"] == 1
