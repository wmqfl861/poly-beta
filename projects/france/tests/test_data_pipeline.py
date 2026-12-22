import io
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from ligue_poly.config import load_config
from ligue_poly.data.api_football import injuries_to_availability, lineups_to_dict, players_to_df, yellow_card_risk
from ligue_poly.data.football_data import current_season, season_code, standardize
from ligue_poly.data.odds_api import consensus
from ligue_poly.demo import run_demo
from ligue_poly.news_ai.extract import Fact
from ligue_poly.pipeline import Engine, MatchInfo
from ligue_poly.synthetic import synthetic_league

OLD_STYLE = """Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HS,AS,HST,AST,HY,AY,HR,AR,B365H,B365D,B365A,PSH,PSD,PSA,AvgH,AvgD,AvgA,P>2.5,P<2.5,AHh,PAHH,PAHA,PSCH,PSCD,PSCA,PC>2.5,PC<2.5,AHCh,PCAHH,PCAHA
F1,15/08/2025,20:45,Marseille,Rennes,1,0,H,14,9,5,3,2,1,0,1,1.6,4.0,5.5,1.65,4.1,5.6,1.62,4.0,5.4,1.8,2.1,-0.75,1.95,1.95,1.7,3.9,5.3,1.85,2.0,-0.75,1.93,1.97
"""


def test_standardize_prefers_pinnacle():
    df = standardize(pd.read_csv(io.StringIO(OLD_STYLE)), "F1", 2025)
    r = df.iloc[0]
    assert r["open_h_src"] == "PSH" and r["close_h"] == 1.7 and r["close_o25"] == 1.85
    assert r["ah_line_close"] == -0.75 and r["close_ahh"] == 1.93
    assert r["date"] == pd.Timestamp("2025-08-15") and r["ar"] == 1


def test_season_helpers():
    assert season_code(2026) == "2627"
    assert current_season(date(2026, 12, 7)) == 2026
    assert current_season(date(2027, 5, 20)) == 2026


def test_api_football_parsers():
    inj = [{"player": {"id": 7, "name": "A. Gouiri", "type": "Missing Fixture", "reason": "Thigh Injury"},
            "team": {"id": 81, "name": "Marseille"}, "fixture": {"id": 99}},
           {"player": {"id": 8, "name": "X", "type": "Missing Fixture", "reason": "Suspended"},
            "team": {"id": 81, "name": "Marseille"}, "fixture": {"id": 99}},
           {"player": {"id": 9, "name": "Y", "type": "Questionable", "reason": "Knock"},
            "team": {"id": 85, "name": "Paris Saint Germain"}, "fixture": {"id": 99}}]
    df = injuries_to_availability(inj)
    assert list(df.status) == ["out", "suspended", "doubtful"]
    assert list(df.team) == ["Marseille", "Marseille", "Paris SG"]
    lu = lineups_to_dict([{"team": {"name": "Lyon"}, "formation": "4-3-3",
                           "startXI": [{"player": {"id": 1}}], "substitutes": [{"player": {"id": 2}}]}])
    assert lu["Lyon"]["starting"] == [1] and lu["Lyon"]["bench"] == [2]
    players = [{"player": {"id": 5, "name": "P", "injured": False},
                "statistics": [{"team": {"id": 80, "name": "Lyon"}, "league": {"id": 61},
                                "games": {"appearences": 10, "minutes": 800, "position": "Attacker", "rating": "7.1"},
                                "shots": {"on": 9}, "goals": {"total": 4, "assists": 2}, "passes": {"key": 5},
                                "cards": {"yellow": 4, "red": 0, "yellowred": 0}},
                               {"team": {"id": 80, "name": "Lyon"}, "league": {"id": 66},
                                "games": {"minutes": 90}}]}]
    pdf = players_to_df(players, 80, 61, 12)
    assert len(pdf) == 1 and pdf.iloc[0]["minutes"] == 800 and pdf.iloc[0]["rating"] == pytest.approx(7.1)
    assert len(yellow_card_risk(pdf)) == 1


def test_odds_consensus_prefers_sharp_book():
    ev = [{"home_team": "Paris Saint Germain", "away_team": "Marseille", "commence_time": "2026-12-13T20:00:00Z",
           "bookmakers": [
               {"key": "unibet", "last_update": "2026-12-12T10:00:00Z", "markets": [
                   {"key": "h2h", "outcomes": [{"name": "Paris Saint Germain", "price": 1.5},
                                               {"name": "Draw", "price": 4.2}, {"name": "Marseille", "price": 6.0}]}]},
               {"key": "pinnacle", "last_update": "2026-12-12T11:00:00Z", "markets": [
                   {"key": "h2h", "outcomes": [{"name": "Paris Saint Germain", "price": 1.55},
                                               {"name": "Draw", "price": 4.4}, {"name": "Marseille", "price": 6.2}]},
                   {"key": "totals", "outcomes": [{"name": "Over", "point": 2.5, "price": 1.7},
                                                  {"name": "Under", "point": 2.5, "price": 2.2}]}]}]}]
    c = consensus(ev)
    rec = c[("Paris SG", "Marseille", "2026-12-13")]
    assert rec["source"] == "pinnacle" and 0.55 < rec["home"] < 0.65 and "over25" in rec
    assert rec["home"] + rec["draw"] + rec["away"] == pytest.approx(1.0)


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path_factory.mktemp("d"))
    cfg["leagues"] = ["F1"]
    hist, truth = synthetic_league("F1", seed=4)
    e = Engine(cfg)
    e.load_history(history=hist)
    e.fit(ref_date=hist.date.max() + pd.Timedelta(days=3))
    return e, truth


def _fact(team, published, ftype="internal_conflict"):
    return Fact(team=team, player=None, player_id=None, fact_type=ftype, status="unknown", rotation_level="none",
                direction="negative", expected_return=None, affects_next_match=True, is_official=True,
                is_rumor=False, confidence=1.0, evidence="e", summary_zh="", url="u", source="s",
                published=published, reliability=1.0)


def test_predict_and_market_double_counting_guard(engine):
    e, truth = engine
    h, a = truth["teams"][0], truth["teams"][1]
    now = datetime.now(timezone.utc)
    base = e.predict(MatchInfo("F1", h, a, now + timedelta(days=1)), use_info=False)
    assert base.matrix.sum() == pytest.approx(1.0)
    mk = {"home": 0.45, "draw": 0.28, "away": 0.27, "snapshot": now.isoformat()}
    saved = dict(e.cfg["model"]["market_blend"])
    e.cfg["model"]["market_blend"]["mode"] = "blend"
    e.cfg["model"]["market_blend"]["weight_model_by_league"] = {"F1": 0.0}  # 完全用市场
    old = MatchInfo("F1", h, a, now + timedelta(days=1), facts=[_fact(h, now - timedelta(hours=5))], market=mk)
    fresh = MatchInfo("F1", h, a, now + timedelta(days=1), facts=[_fact(h, now + timedelta(minutes=1))], market=mk)
    none = MatchInfo("F1", h, a, now + timedelta(days=1), market=mk)
    p_old, p_fresh, p_none = e.predict(old), e.predict(fresh), e.predict(none)
    assert p_old.lam == pytest.approx(p_none.lam, rel=1e-9)  # 快照前已知的信息不再叠加到市场上
    assert p_fresh.lam < p_none.lam  # 快照后的新信息会叠加
    e.cfg["model"]["market_blend"].clear()
    e.cfg["model"]["market_blend"].update(saved)


def test_unknown_promoted_team_gets_prior(engine):
    e, truth = engine
    p = e.predict(MatchInfo("F1", truth["teams"][0], "Brand New FC", datetime.now(timezone.utc)))
    assert p.mu < p.lam


def test_demo_end_to_end(tmp_path):
    res = run_demo(str(tmp_path))
    assert res["report"].endswith("demo_report.html")
    assert res["backtest"]["n_matches"] > 200
    assert abs(sum(res["final_1x2"].values()) - 1) < 1e-9


def test_player_match_stats_and_last_match():
    from ligue_poly.data.api_football import last_match_times, player_match_stats

    fx = [{"fixture": {"id": 1, "date": "2026-12-01T20:00:00+00:00"},
           "players": [{"team": {"name": "Lens"}, "players": [
               {"player": {"id": 7, "name": "A"}, "statistics": [{"games": {"minutes": 77, "rating": "7.4"},
                                                                  "goals": {"total": 1, "assists": None},
                                                                  "shots": {"on": 2}, "passes": {"key": 1}}]}]}]}]
    df = player_match_stats(fx)
    assert df.iloc[0]["team"] == "Lens" and df.iloc[0]["assists"] == 0 and df.iloc[0]["rating"] == 7.4
    day = [{"fixture": {"date": "2026-12-03T18:45:00+00:00", "status": {"short": "FT"}},
            "teams": {"home": {"id": 1}, "away": {"id": 2}}},
           {"fixture": {"date": "2026-12-04T18:45:00+00:00", "status": {"short": "PST"}},
            "teams": {"home": {"id": 1}, "away": {"id": 3}}}]
    out = last_match_times(day, {1, 3}, datetime(2026, 12, 6, 20, tzinfo=timezone.utc))
    assert out[1].day == 3 and 3 not in out


def test_football_data_org_parse_and_merge():
    from ligue_poly.data.football_data_org import matches_to_df, merge_recent

    ms = [{"utcDate": "2026-12-06T19:45:00Z", "status": "FINISHED", "season": {"startDate": "2026-08-14"},
           "homeTeam": {"name": "Stade Rennais FC 1901", "shortName": "Stade Rennais"},
           "awayTeam": {"name": "Paris Saint-Germain FC", "shortName": "PSG"},
           "score": {"fullTime": {"home": 1, "away": 2}}, "referees": [{"name": "C. Turpin", "type": "REFEREE"}]},
          {"utcDate": "2026-12-13T20:00:00Z", "status": "TIMED", "homeTeam": {"shortName": "Lyon"},
           "awayTeam": {"shortName": "Monaco"}, "score": {"fullTime": {"home": None, "away": None}}}]
    df = matches_to_df(ms, "F1")
    assert len(df) == 1
    r = df.iloc[0]
    assert (r.home, r.away, r.hg, r.ag, r.season, r.referee) == ("Rennes", "Paris SG", 1, 2, 2026, "C. Turpin")
    assert r.date == pd.Timestamp("2026-12-06")
    hist = pd.DataFrame([{"league": "F1", "season": 2026, "date": pd.Timestamp("2026-11-29"), "home": "Lyon",
                          "away": "Monaco", "hg": 1, "ag": 3}])
    merged, n = merge_recent(hist, df)
    assert n == 1 and len(merged) == 2
    again, n2 = merge_recent(merged, df)
    assert n2 == 0 and len(again) == 2


def test_run_news_concurrent_and_retry(tmp_path, monkeypatch):
    from ligue_poly import runner
    from ligue_poly.data.news import Article

    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path)
    cfg["llm"]["concurrency"] = 3
    now = datetime.now(timezone.utc)
    arts = [Article(f"https://www.maxifoot.fr/a{k}", f"OM : Gouiri incertain {k}",
                    "Amine Gouiri est incertain pour Lens.", "maxifoot.fr", now, {"Marseille"}) for k in range(5)]
    monkeypatch.setattr(runner.news, "collect", lambda *a, **k: arts)

    from ligue_poly.news_ai.llm import LLMError

    class FakeClient:
        calls = tokens_in = tokens_out = 0

        def chat_json(self, system, user):
            FakeClient.calls += 1
            if "incertain 3" in user:
                raise LLMError("boom")
            return {"facts": [{"team": "Marseille", "player": "Gouiri", "fact_type": "injury", "status": "doubtful",
                               "evidence": "Amine Gouiri est incertain", "confidence": 0.8}]}

    monkeypatch.setattr(runner, "make_llm", lambda cfg: FakeClient())
    res = runner.run_news(cfg)
    assert res["articles_processed"] == 4 and res["llm_failures"] == 1 and res["facts"] == 4
    store = runner.Engine(cfg).store
    assert not store.article_seen(arts[3].id) and store.article_seen(arts[0].id)


def test_reference_mode_keeps_model_probabilities_and_flags(engine):
    """默认 reference 模式：博彩赔率不进计算，只给参考值与"差距过大"标注。"""
    e, truth = engine
    assert e.cfg["model"]["market_blend"].get("mode", "reference") == "reference"
    h, a = truth["teams"][0], truth["teams"][1]
    now = datetime.now(timezone.utc)
    kick = now + timedelta(days=1)
    plain = e.predict(MatchInfo("F1", h, a, kick))
    near = {"home": plain.pricer.home_win, "draw": plain.pricer.draw, "away": plain.pricer.away_win,
            "total_line": 2.5, "over_fair": plain.pricer.total_over(2.5), "snapshot": now.isoformat(), "source": "pinnacle"}
    far = {"home": 0.20, "draw": 0.25, "away": 0.55, "total_line": 3.5, "over_fair": 0.45,
           "snapshot": now.isoformat(), "source": "pinnacle"}
    p_near = e.predict(MatchInfo("F1", h, a, kick, market=near))
    p_far = e.predict(MatchInfo("F1", h, a, kick, market=far))
    for p in (p_near, p_far):
        assert p.lam == pytest.approx(plain.lam, rel=1e-12) and p.mu == pytest.approx(plain.mu, rel=1e-12)
        assert np.allclose(p.matrix, plain.matrix)
        assert p.ref_matrix is not None and p.lam_market is not None
        assert p.details["market"]["mode"] == "reference"
    ref_near, ref_far = p_near.details["reference"], p_far.details["reference"]
    assert not ref_near["flag"] and ref_near["max_abs_diff"] < 0.02
    assert ref_far["flag"] and ref_far["goals"]["flag"]
    home = next(i for i in ref_far["items"] if i["market"] == "主胜")
    assert home["ref"] == pytest.approx(0.20) and home["flag"]
    assert any(i["market"] == "大 3.5" and i["ref"] == pytest.approx(0.45) for i in ref_far["items"])
    from ligue_poly.report import render_report

    html = render_report([p_near, p_far], {}, {"generated": "t", "bankroll": 1000, "run_id": "r",
                                               "market_mode": "reference"})
    assert "纯模型" in html and "差距过大（1 / 2 场有参考价）" in html and "⚠ 主胜" in html
