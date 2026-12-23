"""2026-12-14 审核修复（扫描 / 预测 / 报告这一层）：一场比赛只映射一次、复核拿得到盘口列表（P0-2）、同一结果不重复记（P0-1）、
每场 / 每日上限看已有敞口、被放弃的候选有记录（P1-1）、ESPN 补赛果和模型过期保护（P1-2）、刚抓的伤停名单当次就用（P1-3）、
开球后不下注（P1-5）、同场复核标记（P2-4）、没记上的单（P3-3）、中文队名和数据情况（P3-6）、对照组（P2-2）。全部离线。"""
import copy
import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from lpoly.betting.decide import Candidate, apply_day_cap, evaluate, size_match
from lpoly.betting.kelly import kelly_joint, return_matrix
from lpoly.demo import simulate
from lpoly.model.markets import Outcome
from lpoly.model.score_matrix import score_matrix
from lpoly.pipeline import Pipeline
from lpoly.poly.mapping import PMOutcome, payoff_key
from lpoly.storage import now_iso
from tests.test_parsers import FakeHttp, Resp
from tests.test_pipeline_offline import _setup, make_cfg

UTC = timezone.utc


# ---------------------------------------------------------------- 假接口：一场比赛、主事件 + 附属事件
def _setup_multi(tmp_path, cfg_patch=None, extra_events=True, asks=None):
    cfg = make_cfg(tmp_path)
    cfg["review"]["use_pinnacle"] = False
    if cfg_patch:
        cfg_patch(cfg)
    pl = Pipeline(cfg)
    pl._results, _, _ = simulate(np.random.default_rng(3))
    ko = datetime.now(UTC) + timedelta(days=2)
    state = {"done": False, "date": ko.strftime("%Y-%m-%dT%H:%MZ")}

    def scoreboard(params):
        comp = state["done"]
        return Resp({"events": [{"id": "9001", "date": state["date"],
                                 "status": {"type": {"completed": comp, "state": "post" if comp else "pre"}},
                                 "competitions": [{"competitors": [
                                     {"homeAway": "home", "team": {"displayName": "Real Betis"}, "score": "2" if comp else "0"},
                                     {"homeAway": "away", "team": {"displayName": "Sevilla FC"}, "score": "1" if comp else "0"}]}]}]})
    gko = ko.strftime("%Y-%m-%d %H:%M:%S+00")
    slug = f"lal-bet-sev-{ko:%Y-%m-%d}"

    def market(mid, q, mtype, outs, toks, line=None, git="", mslug=""):
        return {"id": mid, "question": q, "groupItemTitle": git, "sportsMarketType": mtype, "line": line,
                "gameStartTime": gko, "slug": mslug, "conditionId": "0x" + mid, "outcomes": json.dumps(outs),
                "clobTokenIds": json.dumps(toks), "active": True, "acceptingOrders": True, "orderMinSize": 5,
                "orderPriceMinTickSize": 0.01, "feeSchedule": {"rate": 0.05, "exponent": 1}}
    teams = [{"name": "Real Betis Balompié", "abbreviation": "bet", "ordering": "home"},
             {"name": "Sevilla FC", "abbreviation": "sev", "ordering": "away"}]
    main = {"slug": slug, "title": "Real Betis Balompié vs. Sevilla FC", "gameId": 77, "teams": teams, "markets": [
        market("m1", "Will Real Betis Balompié win?", "moneyline", ["Yes", "No"], ["hY", "hN"], git="Real Betis Balompié",
               mslug=slug + "-bet"),
        market("m2", "Will Real Betis Balompié vs. Sevilla FC end in a draw?", "moneyline", ["Yes", "No"], ["dY", "dN"],
               git="Draw (Real Betis Balompié vs. Sevilla FC)", mslug=slug + "-draw"),
        market("m3", "Will Sevilla FC win?", "moneyline", ["Yes", "No"], ["aY", "aN"], git="Sevilla FC", mslug=slug + "-sev")]}
    more = {"slug": slug + "-more-markets", "title": "Real Betis Balompié vs. Sevilla FC - More Markets", "gameId": 77,
            "teams": teams, "markets": [
                market("m4", "Real Betis Balompié vs. Sevilla FC: O/U 2.5", "totals", ["Over", "Under"], ["oY", "oN"], 2.5,
                       "O/U 2.5", slug + "-total-2pt5"),
                market("m5", "Real Betis Balompié vs. Sevilla FC: Both Teams to Score", "both_teams_to_score", ["Yes", "No"],
                       ["bY", "bN"], git="Both Teams to Score", mslug=slug + "-btts"),
                market("m6", "Real Betis Balompié vs. Sevilla FC: Sevilla FC O/U 0.5", "soccer_team_totals", ["Over", "Under"],
                       ["s5Y", "s5N"], 0.5, "Sevilla FC O/U 0.5", slug + "-team-total-away-0pt5")]}
    fts = {"slug": slug + "-first-to-score", "title": "Real Betis Balompié vs. Sevilla FC - First to Score", "gameId": 77,
           "teams": teams, "markets": [market("m7", "Who will score first?", "soccer_first_to_score", ["Real Betis", "Sevilla"],
                                              ["f1", "f2"], mslug=slug + "-first-to-score")]}
    evs = [main] + ([fts, more] if extra_events else [more])
    asks = asks or {"hY": 0.20}

    def books(params):
        out = []
        for item in params["payload"]:
            t = item["token_id"]
            ask = asks.get(t, 0.55 if t.endswith("Y") else 0.47)
            out.append({"asset_id": t, "asks": [{"price": str(ask), "size": "1000"}],
                        "bids": [{"price": str(round(ask - 0.02, 2)), "size": "1000"}], "tick_size": "0.01"})
        return Resp(out)

    def history(params):
        start = int(params.get("start") or params.get("startTs"))
        end = int(params.get("end") or params.get("endTs"))
        return Resp({"data": [{"timestamp": start + 600, "price": 0.31, "resolution_seconds": 300},
                              {"timestamp": end, "price": 1.0, "resolution_seconds": 0}],
                     "pagination": {"has_more": False}})
    fake = FakeHttp([("scoreboard", scoreboard), ("/sports", Resp([{"sport": "lal", "series": "10193"}])),
                     ('"series_id": 10193', Resp({"events": evs})), ('"game_id": 77', Resp({"events": evs})),
                     ("/books", books), ("prices-history", history),
                     ("v2/trades", Resp({"data": [], "pagination": {"has_more": False}}))])
    for comp in (pl.fd, pl.us, pl.espn, pl.gamma, pl.clob, pl.rfef, pl.odds):
        comp.http = fake
    return pl, state


def test_n_games_counts_fixtures_and_review_has_market_list(tmp_path):
    """主事件 + -more-markets + -first-to-score → 一场比赛；复核第 1 步拿得到同场盘口（有“同场其他盘口”备注、对面代币）。"""
    pl, state = _setup_multi(tmp_path, lambda cfg: cfg["review"].update(threshold_pts=0.02))
    fx = pl.fixtures(days=5)
    preds = pl.predict(fx, pl.fit(fixtures=fx))
    scan = pl.scan(preds, mode="paper")
    assert scan["n_games"] == 1
    r = next(r for r in scan["reviews"] if r["cand"].token_id == "hY")
    data = r["checks"][0]
    assert any("同场其他" in n for n in data.notes + data.reasons)
    d = pl.store.query("SELECT * FROM disagreements WHERE token_id='hY'")[0]
    assert d["opp_token_id"] == "hN" and d["opp_ask"] is not None


def test_review_fails_closed_without_market_list(tmp_path):
    pl, state = _setup_multi(tmp_path, lambda cfg: cfg["review"].update(threshold_pts=0.02))
    fx = pl.fixtures(days=5)
    preds = pl.predict(fx, pl.fit(fixtures=fx))
    scan = pl.scan(preds, mode="none")
    c = next(r["cand"] for r in scan["reviews"] if r["cand"].token_id == "hY")
    out = pl._review([c], {c.match_key: (preds[0], [])}, {})
    assert not out[0]["checks"][0].ok and "拿不到" in out[0]["checks"][0].reasons[-1] and out[0]["status"] == "data"


def test_has_open_bet_by_payoff_key(tmp_path):
    pl = Pipeline(make_cfg(tmp_path))
    o = Outcome("team_over", team="home", line=1.5).to_dict()
    pl.store.insert("bets", {"created": now_iso(), "mode": "paper", "match_key": "k", "token_id": "t1",
                             "outcome": json.dumps(o), "status": "pending", "payoff_key": payoff_key(o),
                             "kickoff": "2099-01-01T00:00:00+00:00"})
    assert pl._has_open_bet("t2", "paper", "k", payoff_key(o))                 # 另一个代币、同一结果
    assert not pl._has_open_bet("t2", "paper", "k", payoff_key(Outcome("team_over", team="away", line=1.5)))
    assert not pl._has_open_bet("t2", "paper", "other", payoff_key(o))


# ---------------------------------------------------------------- P1-1
def _cand(tok, outcome, price=0.5, q=0.58, maker=True, kickoff="2099-01-02T20:00:00+00:00", mk="2099-01-02|A|B"):
    return Candidate(match_key=mk, div="SP1", kickoff=kickoff, home="A", away="B", token_id=tok,
                     outcome=outcome.to_dict(), label=tok, market_type="x", question="", q=q, best_ask=price + 0.01,
                     best_bid=price - 0.01, maker=maker, price=price, eff_price=price, ev=q / price - 1, edge_pts=q - price,
                     tick=0.01, min_size=5, fee_rate=0.05, fee_exp=1.0, asks=[(price + 0.01, 1000)])


CFG = {"kelly_fraction": 0.25, "max_stake_frac_bet": 0.02, "max_stake_frac_match": 0.04, "max_stake_frac_day": 0.10,
       "min_ev": 0.04, "min_liquidity_usdc": 50}


def test_match_cap_counts_open_bets():
    M = score_matrix(1.6, 1.0, -0.05)
    c = [_cand("a", Outcome("home"), price=0.30, q=0.47), _cand("b", Outcome("total_over", line=2.5), price=0.30, q=0.48)]
    free = sum(x.stake for x in size_match(M, copy.deepcopy(c), 1000, CFG))
    capped = size_match(M, copy.deepcopy(c), 1000, CFG, used_match=30.0)
    assert free > 10 and sum(x.stake for x in capped) <= 40 - 30 + 1e-6
    dropped = []
    assert size_match(M, copy.deepcopy(c), 1000, CFG, used_match=45.0, dropped=dropped) == []
    assert len(dropped) == 2 and "已用完" in dropped[0]["reason"]


def test_day_cap_per_kickoff_day_with_existing_exposure():
    d1 = [_cand(f"x{i}", Outcome("home"), kickoff="2099-01-02T20:00:00+00:00") for i in range(3)]
    d2 = [_cand(f"y{i}", Outcome("home"), kickoff="2099-01-03T20:00:00+00:00") for i in range(2)]
    for c in d1 + d2:
        c.stake, c.shares = 20.0, 40.0
    dropped = []
    out = apply_day_cap(d1 + d2, 1000, CFG, used_by_day={"2099-01-02": 70.0}, dropped=dropped)
    s1 = sum(c.stake for c in out if c.kickoff.startswith("2099-01-02"))
    s2 = sum(c.stake for c in out if c.kickoff.startswith("2099-01-03"))
    assert s1 == pytest.approx(30.0, abs=0.1) and s2 == pytest.approx(40.0)      # 各开球日单独一份额度
    out2 = apply_day_cap(copy.deepcopy(d1), 1000, CFG, used_by_day={"2099-01-02": 100.0}, dropped=dropped)
    assert out2 == [] and any("每日上限已用完" in d["reason"] for d in dropped)


def test_zero_kelly_candidates_are_reported():
    M = score_matrix(1.6, 1.0, -0.05)
    c = [_cand("a", Outcome("home"), q=0.62), _cand("b", Outcome("spread", team="home", line=-0.5), q=0.62),
         _cand("c", Outcome("away", negate=True), q=0.62)]                       # 三个几乎一样的结果：联合 Kelly 只会给一部分
    dropped = []
    out = size_match(M, c, 1000, CFG, dropped=dropped)
    assert len(out) + len(dropped) == 3
    assert all(d["reason"] for d in dropped)


def test_kelly_failure_falls_back(monkeypatch):
    import lpoly.betting.kelly as K

    class Bad:
        success, message = False, "boom"
        x = np.array([0.9, 0.9])
    monkeypatch.setattr(K, "minimize", lambda *a, **k: Bad())
    M = score_matrix(1.6, 1.0, -0.05)
    R = [return_matrix(Outcome("home").mask(11), 0.5), return_matrix(Outcome("total_over", line=2.5).mask(11), 0.5)]
    s = K.kelly_joint(M, R)
    assert (s >= 0).all() and s.sum() < 0.9                                     # 用的是各自 Kelly × 0.5，不是失败的解


def test_already_open_tokens_removed_before_sizing(tmp_path):
    pl, state = _setup(tmp_path, lambda cfg: cfg["review"].update(threshold_pts=0.5))
    fx = pl.fixtures(days=5)
    preds = pl.predict(fx, pl.fit(fixtures=fx))
    first = pl.scan(preds, mode="paper")
    assert len(first["placed"]) == 1
    again = pl.scan(preds, mode="paper")
    assert not again["placed"] and not again["candidates"]
    assert any("已有未结算注单" in r["reason"] for r in again["rejected"])


def test_bankroll_scope_strategy(tmp_path):
    pl = Pipeline(make_cfg(tmp_path))
    for strat, pnl in (("s1208", -50.0), ("s1214", 7.0)):
        pl.store.insert("bets", {"created": now_iso(), "mode": "paper", "status": "lost", "pnl": pnl, "strategy": strat})
    assert pl.bankroll("paper", "s1214") == pytest.approx(1007.0)               # 默认 strategy：只算自己这一版
    pl.cfg["betting"]["bankroll_scope"] = "all"
    assert pl.bankroll("paper", "s1214") == pytest.approx(957.0)


# ---------------------------------------------------------------- P1-5
def test_no_bets_after_kickoff_even_without_window():
    M = score_matrix(1.6, 1.0, -0.05)
    o = PMOutcome(token_id="t", outcome=Outcome("btts_yes"), market_type="btts", question="q", outcome_name="Yes",
                  market_id="m", tick=0.01, min_size=5, fee_rate=0.05, fee_exponent=1.0, best_ask=None, best_bid=None,
                  accepting=True, neg_risk=False, first=True)
    books = {"t": {"asks": [(0.30, 1000)], "bids": [(0.28, 1000)]}}
    cfg = {"markets": ["btts"], "kickoff_window_hours": None, "min_ev": 0.04, "min_edge_pts": 0.025,
           "min_price": 0.05, "max_price": 0.95, "max_spread": 0.1, "mapping_sanity_max_diff": 0.9}
    m = {"match_key": "k", "div": "SP1", "kickoff": "x", "home": "A", "away": "B"}
    c, rej = evaluate(m, M, [o], books, cfg, minutes_to_kickoff=-45)
    assert not c and rej[0]["reason"] == "已开球或即将开球"
    c2, _ = evaluate(m, M, [o], books, cfg, minutes_to_kickoff=60)
    assert c2


# ---------------------------------------------------------------- P1-2
def _events(rows):
    return pd.DataFrame([{"event_id": e, "league": "esp.1", "kickoff": pd.Timestamp(ko, tz="UTC"), "home": h, "away": a,
                          "home_raw": h, "away_raw": a, "hg": hg, "ag": ag, "completed": True, "state": "post", "div": "SP1"}
                         for e, ko, h, a, hg, ag in rows])


def _results(rows):
    return pd.DataFrame([{"div": "SP1", "season": 2026, "date": pd.Timestamp(d), "home": h, "away": a, "hg": hg, "ag": ag,
                          "h_shots": 10.0, "a_shots": 8.0, "h_sot": 4.0, "a_sot": 3.0} for d, h, a, hg, ag in rows])


def test_espn_backfill_adds_missing_matches(tmp_path):
    cfg = make_cfg(tmp_path)
    dd = tmp_path / "data_dir"
    _events([("e1", "2026-12-06 20:00", "Real Betis", "Sevilla", 1, 0), ("e2", "2026-12-12 20:00", "Getafe", "Elche", 0, 5)]).to_pickle(dd / "lineups_events.pkl")
    pd.DataFrame([{"event_id": "e2", "side": s, "player": f"p{i}", "shots": sh, "sot": so, "team": t}
                  for s, t, sh, so in (("home", "Getafe", 3, 1), ("away", "Elche", 6, 4))
                  for i in range(2)]).to_pickle(dd / "lineups.pkl")
    pl = Pipeline(cfg)
    out = pl._espn_backfill(_results([("2026-12-06", "Real Betis", "Sevilla", 1, 0)]))
    add = out[out["src"] == "espn"]
    assert len(add) == 1 and add.iloc[0]["home"] == "Getafe" and add.iloc[0]["ag"] == 5
    assert add.iloc[0]["h_shots"] == 6 and add.iloc[0]["a_sot"] == 8                 # 各队球员相加
    assert pl.backfill_info["n"] == 1 and pl.report_meta()["espn_backfill"] == 1


def test_backfill_prefers_football_data_when_available(tmp_path):
    cfg = make_cfg(tmp_path)
    dd = tmp_path / "data_dir"
    _events([("e2", "2026-12-12 20:00", "Getafe", "Elche", 0, 5)]).to_pickle(dd / "lineups_events.pkl")
    pl = Pipeline(cfg)
    fd = _results([("2026-12-13", "Getafe", "Elche", 0, 5)])                       # 日期差一天也算同一场
    out = pl._espn_backfill(fd)
    assert len(out) == 1 and ("src" not in out or (out["src"] != "espn").all())


def test_backfill_skips_same_pairing_with_other_date(tmp_path):
    # 改期：football-data 记原定日期，ESPN 记实际日期——同一赛季同一 (主, 客) 只算一场
    cfg = make_cfg(tmp_path)
    _events([("e9", "2026-12-09 19:00", "Rayo Vallecano", "Athletic Club", 0, 5),
             ("e10", "2026-12-13 15:15", "Deportivo La Coruna", "Athletic Club", 1, 1)]).to_pickle(tmp_path / "data_dir" / "lineups_events.pkl")
    pl = Pipeline(cfg)
    fd = _results([("2026-10-10", "Rayo Vallecano", "Athletic Club", 0, 5)])
    old = fd.iloc[[0]].assign(season=2025, date=pd.Timestamp("2026-03-01"))     # 上赛季的同一对阵不影响
    out = pl._espn_backfill(pd.concat([old, fd], ignore_index=True))
    add = out[out["src"] == "espn"]
    assert list(add["home"]) == ["Deportivo La Coruna"] and pl.backfill_info["n"] == 1
    assert ((out["home"] == "Rayo Vallecano") & (out["season"] == 2026)).sum() == 1


def test_backfill_without_lineups_has_nan_shots(tmp_path):
    cfg = make_cfg(tmp_path)
    _events([("e2", "2026-12-12 20:00", "Getafe", "Elche", 0, 5)]).to_pickle(tmp_path / "data_dir" / "lineups_events.pkl")
    out = Pipeline(cfg)._espn_backfill(_results([("2026-12-01", "Real Betis", "Sevilla", 1, 0)]))
    add = out[out["src"] == "espn"]
    assert len(add) == 1 and add[["h_shots", "a_shots", "h_sot", "a_sot"]].isna().all().all()


def test_stale_model_blocks_paper_scan(tmp_path, monkeypatch):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import main as M
    pl, state = _setup(tmp_path)
    fx = pl.fixtures(days=5)
    models = pl.fit(fixtures=fx)
    for m in models.values():
        m.fit_date = "2026-01-01"
    assert pl.model_age_days(models) > 3

    class Args:
        days, hours, refit, no_adjust, allow_stale_model = 5, None, False, False, False
    monkeypatch.setattr(M, "_pipeline", lambda cfg: pl)
    pl.fixtures = lambda **k: fx
    pl.load_models = lambda: models
    with pytest.raises(RuntimeError, match="没更新"):
        M.cmd_predict(pl.cfg, Args(), scan_mode="paper")
    assert not pl.store.query("SELECT * FROM bets")


# ---------------------------------------------------------------- P1-3
def test_status_fetched_during_scan_is_used(tmp_path):
    from tests.test_availability import _pipeline_with_history
    pl, fx, ko = _pipeline_with_history(tmp_path)
    as_of = (ko - pd.Timedelta(hours=24)).to_pydatetime()
    old = (as_of - timedelta(hours=40)).isoformat()
    pl.store.insert("player_status", {"source": "biwenger", "div": "SP1", "team": "Real Betis", "player": "Bakambu",
                                      "status": "out", "detail": "", "start_pct": None, "updated": "", "fetched": old})

    def refresh(max_age_h=None, force=False):
        pl.store.insert("player_status", {"source": "biwenger", "div": "SP1", "team": "Real Betis", "player": "Isco",
                                          "status": "out", "detail": "", "start_pct": None, "updated": "", "fetched": now_iso()})
        return 1
    pl.refresh_status = refresh
    ctx = pl.build_contexts(fx, as_of)
    miss = {m["player"] for m in ctx[(fx["match_key"].iloc[0], "Real Betis")].missing}
    assert "Isco" in miss and "Bakambu" not in miss               # 这次刚抓的用上了；40 小时前的过期了


# ---------------------------------------------------------------- P2-4 / P3-3 / P3-6
def test_sibling_review_flag_marks_same_direction(tmp_path):
    from lpoly.betting import review as rv
    pl = Pipeline(make_cfg(tmp_path))
    c_total = _cand("t", Outcome("total_over", line=2.5))
    c_win = _cand("w", Outcome("home"))
    failed = {"cand": _cand("b", Outcome("btts_yes")), "status": "news",
              "lean": rv.market_lean(Outcome("btts_yes"), "A", "B")}
    n = pl._sibling_review_flags([c_total, c_win], [failed])
    assert n == 1 and "sibling_review_failed" in c_total.flags and "sibling_review_failed" not in (c_win.flags or "")
    passed = dict(failed, status="passed")
    c2 = _cand("t2", Outcome("total_over", line=2.5))
    assert pl._sibling_review_flags([c2], [passed]) == 0


def test_failed_placements_are_reported(tmp_path):
    pl, state = _setup(tmp_path, lambda cfg: cfg["review"].update(threshold_pts=0.5))
    fx = pl.fixtures(days=5)
    preds = pl.predict(fx, pl.fit(fixtures=fx))
    import lpoly.pipeline as P

    class Boom:
        def __init__(self, store):
            pass

        def place(self, d, confirm=False):
            raise RuntimeError("database is locked")
    orig = P.PaperBroker
    P.PaperBroker = Boom
    try:
        scan = pl.scan(preds, mode="paper")
    finally:
        P.PaperBroker = orig
    assert scan["failed"] and "locked" in scan["failed"][0]["error"]
    from lpoly.report import write_report
    path = write_report(preds, scan, str(tmp_path / "reports_dir"), "Asia/Shanghai", meta=pl.report_meta())
    text = path.read_text(encoding="utf-8")
    assert "没记上的单" in text and "有 1 笔没记上" in text


def test_report_uses_chinese_team_names_and_beijing_time(tmp_path):
    pl, state = _setup(tmp_path, lambda cfg: cfg["review"].update(threshold_pts=0.5))
    fx = pl.fixtures(days=5)
    preds = pl.predict(fx, pl.fit(fixtures=fx))
    scan = pl.scan(preds, mode="paper")
    from lpoly.report import write_report
    text = write_report(preds, scan, str(tmp_path / "reports_dir"), "Asia/Shanghai", meta=pl.report_meta()).read_text(encoding="utf-8")
    assert "皇家贝蒂斯" in text and "塞维利亚" in text and "北京时间" in text
    assert "Real Betis vs Sevilla" not in text and "|Real Betis|" not in text
    ko_bj = pd.Timestamp(preds[0]["kickoff"]).tz_convert("Asia/Shanghai").strftime("%m-%d %H:%M")
    assert f"#{scan['placed'][0]['id']} {ko_bj} 皇家贝蒂斯 vs 塞维利亚 皇家贝蒂斯 胜" in text
    assert "Pinnacle 推算（参照）" in text


def test_health_section_lists_failed_sources(tmp_path):
    from lpoly.report import write_report
    pl = Pipeline(make_cfg(tmp_path))
    pl.health += ["RFEF 停赛公告获取失败：timeout", "Pinnacle 获取失败：401"]
    pl.http.robots.skipped["news.google.com"] += 3
    meta = pl.report_meta()
    text = write_report([], None, str(tmp_path / "reports_dir"), "Asia/Shanghai", meta=meta).read_text(encoding="utf-8")
    assert "本次运行的数据情况" in text and "RFEF 停赛公告获取失败" in text and "news.google.com × 3" in text


def test_shadow_eval_groups(tmp_path):
    pl = Pipeline(make_cfg(tmp_path))
    base = {"created": now_iso(), "match_key": "k", "div": "SP1", "kickoff": now_iso(), "strategy": "s1214",
            "fee_rate": 0.05, "fee_exp": 1.0, "market": "btts", "outcome": "{}"}
    rows = [("t1", 1, 0.50, 0.51, 1, "bet"), ("t2", 1, 0.45, 0.46, 0, "rejected"), ("t3", 0, 0.50, 0.51, 1, "rejected"),
            ("t4", 1, 0.70, 0.71, 1, "rejected"), ("t5", 1, 0.55, 0.56, 1, "dropped")]
    for tok, first, mid, ask, y, dec in rows:
        pl.store.insert("quotes", {**base, "token_id": tok, "is_first": first, "mid": mid, "ask": ask, "bid": mid - 0.01,
                                   "y": y, "decision": dec, "q": 0.6})
    t = pl.shadow_eval("s1214")
    a = t[t["组"].str.startswith("A.")].iloc[0]
    b = t[t["组"].str.startswith("B.")].iloc[0]
    assert a["笔数"] == 3 and b["笔数"] == 2                         # A：第一个代币且中间价在区间内（t1 t2 t5）；B：bet + dropped


# ---------------------------------------------------------------- P3-8：真实格式的全流程
def test_realistic_full_flow(tmp_path):
    """主事件 + 附属事件、v2 价格历史、v2 成交记录：一场比赛只有一个 PMGame；没有重复兑付；挂单按成交记录判成交；
    所有时间列格式正确。"""
    import re
    pl, state = _setup_multi(tmp_path, lambda cfg: (cfg["review"].update(threshold_pts=0.5),
                                                    cfg["betting"].update(prefer_maker=True)),
                             asks={"hY": 0.42})
    fx = pl.fixtures(days=5)
    preds = pl.predict(fx, pl.fit(fixtures=fx))
    scan = pl.scan(preds, mode="paper")
    assert scan["n_games"] == 1
    assert not any("多个盘口" in s["reason"] for s in scan["skipped"])
    bets = pl.store.query("SELECT * FROM bets")
    assert bets and all(b["condition_id"] and b["payoff_key"] and b["bt_universe"] is not None for b in bets)
    makers = [b for b in bets if b["maker"]]
    past = datetime.now(UTC) - timedelta(hours=5)
    pl.store.execute("UPDATE bets SET kickoff=?, created=?", (past.isoformat(), (past - timedelta(days=1)).isoformat()))
    pl.store.execute("UPDATE quotes SET kickoff=?", (past.isoformat(),))
    state["done"], state["date"] = True, past.strftime("%Y-%m-%dT%H:%MZ")
    created = int((past - timedelta(days=1)).timestamp())
    pl.clob.trades = lambda cid, s, e: [(created + 100, b["token_id"], "SELL", b["price"] - 0.01, 1e6) for b in makers]
    pl.settle()
    rows = pl.store.query("SELECT * FROM bets")
    assert all(r["status"] in ("won", "lost") for r in rows)
    assert all(r["fill_rule"] in ("trades_v2", "taker") for r in rows)
    iso = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?\+00:00$")
    for t, cols in (("bets", ("created", "kickoff", "settled_at")), ("quotes", ("created", "kickoff", "settled_at")),
                    ("predictions", ("created", "kickoff")), ("availability_snapshots", ("created", "kickoff"))):
        for r in pl.store.query(f"SELECT * FROM {t}"):
            for c in cols:
                assert r[c] is None or iso.match(r[c]), (t, c, r[c])
