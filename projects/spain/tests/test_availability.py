"""伤停来源（Biwenger、FútbolFantasy）、常规首发重要度、多来源合并、赛后核对。全部离线。"""
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from lpoly.model.absence import match_player, squad_absences, usual_xi
from lpoly.news.structured import parse_biwenger, parse_ff_injuries, parse_ff_sanctions
from lpoly.pipeline import Pipeline
from lpoly.teams import TeamRegistry
from tests.test_pipeline_offline import make_cfg

UTC = timezone.utc


def test_parse_biwenger_maps_status_and_teams():
    data = {"data": {"teams": {"2": {"name": "Atlético"}, "93": {"name": "Getafe"}}, "players": {
        "1": {"name": "Sørloth", "teamID": 2, "status": "doubt", "statusInfo": "Lesión muscular."},
        "2": {"name": "Catena", "teamID": 93, "status": "sanctioned", "statusInfo": None},
        "3": {"name": "Mayoral", "teamID": 93, "status": "ok"},
        "4": {"name": "Arambarri", "teamID": 93, "status": "injured", "statusInfo": "Rotura."},
        "5": {"name": "Nadie", "teamID": 999, "status": "injured"}}}}
    out = parse_biwenger(data, "SP1", TeamRegistry())
    got = {(s.team, s.player, s.status) for s in out}
    assert got == {("Atletico Madrid", "Sørloth", "doubtful"), ("Getafe", "Catena", "suspended"),
                   ("Getafe", "Arambarri", "out")}


FF_INJ = """<html><body><p>Actualizado el 08/12/2026</p>
<section class="mod lesionados"><div class="container"><div class="row">
 <header class="title"><span><a href="/laliga2/equipos/albacete">Albacete</a></span></header>
 <div class="elemento lesionado"><div class="icono-wrapper"><span class="lesion icono"><img/></span>
   <span class="probabilidad-widget"><span class="prob-0">0%</span></span></div>
   <div class="datos"><a class="jugador" href="#">Javi Moreno</a><div class="comentario">
   <span class="lesion">Lesión de rodilla</span><span class="rounded-card__status">Baja para la jornada 18</span></div></div>
   <ol><li class="is-current"><span>Trabajo de campo</span></li></ol></div>
 <div class="elemento lesionado"><div class="icono-wrapper"><span class="lesion icono"></span>
   <span class="probabilidad-widget"><span>45%</span></span></div>
   <div class="datos"><a class="jugador" href="#">Higinio Marín</a><div class="comentario">
   <span class="lesion">Aductor</span><span class="rounded-card__status">Duda para la jornada 18</span></div></div></div>
</div></div></section></body></html>"""

FF_SAN = """<html><body><section class="mod sancionados"><div class="container">
 <header class="title"><span><a href="#">Burgos</a></span></header>
 <div class="elemento sancionado"><div class="datos"><a class="jugador" href="#">Oier Luengo</a>
 <span class="sancion">Acumulación de tarjetas</span></div></div></div></section></body></html>"""


def test_parse_futbolfantasy_pages():
    reg = TeamRegistry()
    inj = parse_ff_injuries(FF_INJ, "SP2", reg)
    assert [(s.team, s.player, s.status, s.start_pct) for s in inj] == [
        ("Albacete", "Javi Moreno", "out", 0.0), ("Albacete", "Higinio Marín", "doubtful", 45.0)]
    assert "Lesión de rodilla" in inj[0].detail and "Trabajo de campo" in inj[0].detail
    assert inj[0].updated.startswith("2026-12-08")
    san = parse_ff_sanctions(FF_SAN, "SP2", reg)
    assert [(s.team, s.player, s.status) for s in san] == [("Burgos", "Oier Luengo", "suspended")]


def _lineups(team="Real Betis", side="home", start="2026-08-20", n_matches=6, absent_last=()):
    """一支球队连续 n 场：14 人，前 11 人首发 90 分钟；absent_last 里的人最后一场不在大名单。"""
    names = ["Rui Silva", "Bellerín", "Natan", "Bartra", "Perraud", "Johnny", "Fornals", "Lo Celso", "Abde",
             "Bakambu", "Isco", "Altimira", "Ezzalzouli", "Juan Cruz"]
    pos = ["G", "RB", "CD-R", "CD-L", "LB", "DM", "CM", "AM", "LW", "F", "AM", "CM", "RW", "LB"]
    rows, events = [], []
    for k in range(n_matches):
        eid = f"{team[:3]}{k}"
        ko = pd.Timestamp(start, tz="UTC") + pd.Timedelta(days=7 * k)
        events.append({"event_id": eid, "kickoff": ko, "home": team if side == "home" else "Opp",
                       "away": "Opp" if side == "home" else team, "div": "SP1"})
        for i, (n, p) in enumerate(zip(names, pos)):
            if k == n_matches - 1 and n in absent_last:
                continue
            st = i < 11
            rows.append({"event_id": eid, "div": "SP1", "team": team, "side": side, "player_id": f"{team[:3]}-{i}",
                         "player": n, "position": p if st else "SUB", "starter": st, "subbed_in": False,
                         "subbed_out": False, "minutes": 90.0 if st else 0.0, "kickoff": ko})
    return pd.DataFrame(rows), pd.DataFrame(events)


def test_usual_xi_importance_and_name_matching():
    L, _ = _lineups()
    tab = usual_xi(L, "Real Betis", "2026-10-15")
    assert int(tab["in_xi"].sum()) == 11
    xi = tab[tab["in_xi"]]
    assert xi["att_imp"].sum() == pytest.approx(1.0) and xi["def_imp"].sum() == pytest.approx(1.0)
    assert float(xi.loc[xi["player"] == "Rui Silva", "att_imp"].iloc[0]) == 0.0          # 门将不算进攻
    assert float(tab.loc[tab["player"] == "Altimira", "att_imp"].iloc[0]) == 0.0         # 替补不是常规首发
    assert match_player(tab, "Héctor Bellerín")["player"] == "Bellerín"
    assert match_player(tab, "Lo Celso")["player"] == "Lo Celso"
    assert match_player(tab, "Messi") is None
    two = pd.DataFrame({"player": ["Iker Muniain", "Ander Muniain"], "att_imp": [0.1, 0.1], "def_imp": [0.1, 0.1],
                        "in_xi": [True, True], "share": [1.0, 1.0], "pos": ["M", "M"], "player_id": ["a", "b"]})
    assert match_player(two, "Muniain") is None                                          # 同姓分不清就不认


def test_squad_absence_measure_matches_live_importance():
    L, E = _lineups(n_matches=6, absent_last=("Isco", "Bartra"))
    sq = squad_absences(L, E)
    last = sq[sq["event_id"] == "Rea5"].iloc[0]
    tab = usual_xi(L, "Real Betis", E["kickoff"].iloc[-1])          # 只用最后一场之前的比赛
    exp_att = float(tab.loc[tab["player"].isin(["Isco", "Bartra"]), "att_imp"].sum())
    exp_def = float(tab.loc[tab["player"].isin(["Isco", "Bartra"]), "def_imp"].sum())
    assert last["sq_att"] == pytest.approx(exp_att) and last["sq_def"] == pytest.approx(exp_def)


def test_bench_measure_counts_usual_starters_on_the_bench():
    L, E = _lineups(n_matches=6, absent_last=("Bartra",))
    last = L["event_id"] == "Rea5"
    L.loc[last & (L["player"] == "Isco"), ["starter", "minutes"]] = [False, 20.0]        # 进了名单，坐替补
    L.loc[last & (L["player"] == "Altimira"), ["starter", "minutes"]] = [True, 70.0]
    sq = squad_absences(L, E).set_index("event_id")
    tab = usual_xi(L, "Real Betis", E["kickoff"].iloc[-1]).set_index("player")
    assert sq.loc["Rea5", "sq_att"] == pytest.approx(tab.loc["Bartra", "att_imp"])          # 没进大名单
    assert sq.loc["Rea5", "bn_att"] == pytest.approx(tab.loc["Isco", "att_imp"])            # 坐替补
    assert sq.loc["Rea5", "bn_def"] == pytest.approx(tab.loc["Isco", "def_imp"])
    assert sq.loc["Rea4", "bn_att"] == 0.0 and sq.loc["Rea4", "sq_att"] == 0.0


def test_bench_beta_recovers_simulated_effect():
    from lpoly.absence_study import adjusted, fit_beta
    rng = np.random.default_rng(2)
    n = 8000
    cols = ["h_sq_att", "a_sq_att", "h_sq_def", "a_sq_def", "h_bn_att", "a_bn_att", "h_bn_def", "a_bn_def"]
    D = pd.DataFrame({c: rng.exponential(0.15, n) for c in cols})
    D["lh"] = rng.uniform(1.0, 1.8, n); D["la"] = rng.uniform(0.8, 1.4, n); D["covid"] = 0.0
    true = np.array([-0.2, 0.4, -0.05, 0.1])
    T = adjusted(D, true)
    D["hg"] = rng.poisson(T["lh"]); D["ag"] = rng.poisson(T["la"])
    b = fit_beta(D, ridge=0.0, bench=True)
    assert list(b) == pytest.approx(list(true), abs=0.15)
    assert len(fit_beta(D, ridge=0.0)) == 2                                                  # 默认只估缺阵两项


def _pipeline_with_history(tmp_path, absent_last=("Isco",)):
    cfg = make_cfg(tmp_path)
    cfg["news"]["structured"]["refresh_hours"] = 1e6          # 不联网：只用库里已有的伤停名单
    # 2026-12-15 起默认只用 FútbolFantasy；这里测两个结构化来源的加权合并（库里的 Biwenger 行是造的）
    cfg["news"]["structured"]["sources"] = ["biwenger", "futbolfantasy"]
    L1, E1 = _lineups("Real Betis", "home", absent_last=absent_last)
    L2, E2 = _lineups("Sevilla", "away")
    L = pd.concat([L1, L2], ignore_index=True)
    E = pd.concat([E1, E2], ignore_index=True)
    # 最后一场是两队的比赛（同一个 event）
    E.loc[E["event_id"] == "Sev5", "event_id"] = "Rea5"
    L.loc[L["event_id"] == "Sev5", "event_id"] = "Rea5"
    E = E.drop_duplicates("event_id")
    E.loc[E["event_id"] == "Rea5", ["home", "away"]] = ["Real Betis", "Sevilla"]
    L.drop(columns=["kickoff"]).to_pickle(tmp_path / "data_dir" / "lineups.pkl")
    E.to_pickle(tmp_path / "data_dir" / "lineups_events.pkl")
    pl = Pipeline(cfg)
    from lpoly.demo import simulate
    pl._results, _, _ = simulate(np.random.default_rng(3))     # 不联网：不去下载 football-data / Understat
    ko = pd.Timestamp(E.loc[E["event_id"] == "Rea5", "kickoff"].iloc[0])
    fx = pd.DataFrame([{"div": "SP1", "home": "Real Betis", "away": "Sevilla", "kickoff": ko,
                        "match_key": f"{ko:%Y-%m-%d}|Real Betis|Sevilla", "event_id": None}])
    return pl, fx, ko


def test_contexts_merge_sources_and_news_check(tmp_path):
    pl, fx, ko = _pipeline_with_history(tmp_path)
    as_of = (ko - pd.Timedelta(hours=24)).to_pydatetime()
    fetched = (as_of - timedelta(hours=2)).isoformat()
    for src, st, pct in (("biwenger", "out", None), ("futbolfantasy", "doubtful", 0.0)):
        pl.store.insert("player_status", {"source": src, "div": "SP1", "team": "Real Betis", "player": "Isco",
                                          "status": st, "detail": "", "start_pct": pct, "updated": "", "fetched": fetched})
    pl.store.insert("player_status", {"source": "biwenger", "div": "SP1", "team": "Real Betis", "player": "Fornals",
                                      "status": "doubtful", "detail": "", "start_pct": None, "updated": "", "fetched": fetched})
    # 新闻：Fornals 已经恢复（较新、可信度高）→ 拉低他的缺阵概率
    pl.store.insert("facts", {"team": "Real Betis", "player": "Fornals", "status": "available", "role": "starter",
                              "confidence": 0.9, "verified": 1, "tier": 0.8,
                              "published": (as_of - timedelta(hours=1)).isoformat(), "evidence": "Fornals entrena"})
    ctx = pl.build_contexts(fx, as_of)
    miss = {m["player"]: m for m in ctx[(fx["match_key"].iloc[0], "Real Betis")].missing}
    w_bw, w_ff = 0.75, 0.8
    assert miss["Isco"]["p_out"] == pytest.approx((w_bw * 0.9 + w_ff * 0.8) / (w_bw + w_ff))
    assert miss["Isco"]["att_imp"] > 0 and miss["Isco"]["in_xi"]
    assert miss["Fornals"]["p_out"] < 0.3 and "news" in miss["Fornals"]["source"]
    snaps = pl.store.query("SELECT * FROM availability_snapshots WHERE team='Real Betis'")
    assert len(snaps) >= 11 and all(r["in_xi"] == 1 for r in snaps[:11])
    # 赛后核对：Isco 果然没进大名单，其他常规首发都在
    days = (datetime.now(UTC) - ko.to_pydatetime()).days + 5
    r = pl.news_check(days=days)
    assert r["n"] == 22 and r["recall"] == 1.0 and r["precision"] == 1.0
    assert r["absent_rate"] == pytest.approx(1 / 22, abs=0.001)          # 报告里保留三位小数


def test_official_suspension_is_final(tmp_path):
    """RFEF 停赛（新接口 active_suspensions，全名对上常规首发）→ 最终：p_out = 1，压过其他来源的“可以出场”。"""
    pl, fx, ko = _pipeline_with_history(tmp_path, absent_last=())
    as_of = (ko - pd.Timedelta(hours=24)).to_pydatetime()
    pl.cfg["rfef"]["enabled"] = True
    pl._team_matches = lambda div: {}
    pl.rfef.active_suspensions = lambda div, tm, lookback=6: {"Sevilla": [
        {"player": "ABDE", "player_full": "RAIHANI SAHRAOUI, ABDE", "reason": "Roja directa", "jornada": 9, "remaining": 1}]}
    pl.store.insert("facts", {"team": "Sevilla", "player": "Abde", "status": "available", "role": "starter",
                              "confidence": 0.9, "verified": 1, "tier": 0.8,
                              "published": (as_of - timedelta(hours=1)).isoformat(), "evidence": "x"})
    ctx = pl.build_contexts(fx, as_of)
    miss = {m["player"]: m for m in ctx[(fx["match_key"].iloc[0], "Sevilla")].missing}
    assert miss["Abde"]["p_out"] == 1.0 and "rfef" in miss["Abde"]["source"] and miss["Abde"]["att_imp"] > 0


def test_rfef_nickname_does_not_merge_with_other_player(tmp_path):
    """RFEF 的 “ARNAU” 用全名对到 Arnau Puigmal，不会再和别的来源里的另一位 Arnau 合并成“停赛”。"""
    pl, fx, ko = _pipeline_with_history(tmp_path, absent_last=())
    as_of = (ko - pd.Timedelta(hours=24)).to_pydatetime()
    L = pl.lineup_history()
    L.loc[(L["team"] == "Sevilla") & (L["player"] == "Rui Silva"), "player"] = "Arnau Tenas"
    L.loc[(L["team"] == "Sevilla") & (L["player"] == "Abde"), "player"] = "Arnau Puigmal"
    pl.cfg["rfef"]["enabled"] = True
    pl._team_matches = lambda div: {}
    pl.rfef.active_suspensions = lambda div, tm, lookback=6: {"Sevilla": [
        {"player": "ARNAU", "player_full": "PUIGMAL MARTINEZ, ARNAU", "reason": "Doble amonestación", "jornada": 16,
         "remaining": 1}]}
    pl.store.insert("facts", {"team": "Sevilla", "player": "Arnau Tenas", "status": "available", "role": "starter",
                              "confidence": 0.9, "verified": 1, "tier": 0.8,
                              "published": (as_of - timedelta(hours=1)).isoformat(), "evidence": "x"})
    ctx = pl.build_contexts(fx, as_of)
    miss = {m["player"]: m for m in ctx[(fx["match_key"].iloc[0], "Sevilla")].missing}
    assert miss["Arnau Puigmal"]["p_out"] == 1.0 and miss["Arnau Puigmal"]["source"] == "rfef"
    assert "Arnau Tenas" not in miss or miss["Arnau Tenas"]["p_out"] < 0.5


def test_absence_beta_recovers_simulated_effect():
    from lpoly.absence_study import adjusted, fit_beta
    rng = np.random.default_rng(1)
    n = 6000
    D = pd.DataFrame({"lh": rng.uniform(1.0, 1.8, n), "la": rng.uniform(0.8, 1.4, n),
                      "h_sq_att": rng.exponential(0.1, n), "a_sq_att": rng.exponential(0.1, n),
                      "h_sq_def": rng.exponential(0.1, n), "a_sq_def": rng.exponential(0.1, n), "covid": 0.0})
    true = np.array([-0.2, 0.4])
    T = adjusted(D, true)
    D["hg"] = rng.poisson(T["lh"]); D["ag"] = rng.poisson(T["la"])
    b = fit_beta(D, ridge=0.0)
    assert b[0] == pytest.approx(-0.2, abs=0.12) and b[1] == pytest.approx(0.4, abs=0.12)
