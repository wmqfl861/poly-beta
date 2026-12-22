"""football-data.org 备用赛程，以及用 API-Football 历史伤停估计 β 的离线测试。"""
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from lpoly.config import DEFAULTS
from lpoly.data.apifootball import APIFootball
from lpoly.data.football_data_org import FootballDataOrg
from lpoly.demo import TEAMS, simulate
from lpoly.model.lineup_betas import build_samples, fit_betas, team_importance
from lpoly.pipeline import Pipeline
from lpoly.teams import TeamRegistry
from tests.test_parsers import FakeHttp, Resp
from tests.test_pipeline_offline import make_cfg

REG = TeamRegistry()
UTC = timezone.utc
ADJ = DEFAULTS["adjustments"]


def fdo_payload(ko: datetime) -> dict:
    return {"matches": [
        {"id": 1, "utcDate": ko.strftime("%Y-%m-%dT%H:%M:%SZ"), "status": "TIMED", "matchday": 16,
         "homeTeam": {"name": "Real Betis Balompié", "shortName": "Betis"},
         "awayTeam": {"name": "Sevilla FC", "shortName": "Sevilla FC"}, "score": {"fullTime": {"home": None, "away": None}}},
        {"id": 2, "utcDate": (ko - timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ"), "status": "FINISHED", "matchday": 15,
         "homeTeam": {"name": "Club Atlético de Madrid", "shortName": "Atleti"},
         "awayTeam": {"name": "FC Barcelona", "shortName": "Barça"}, "score": {"fullTime": {"home": 2, "away": 1}}}]}


def test_football_data_org_parse():
    ko = datetime(2026, 12, 13, 20, tzinfo=UTC)
    f = FootballDataOrg(FakeHttp([("competitions/PD/matches", Resp(fdo_payload(ko)))]), REG, "k")
    df = f.matches("PD", ko.date(), ko.date())
    assert list(df["home"]) == ["Real Betis", "Atletico Madrid"] and list(df["away"]) == ["Sevilla", "Barcelona"]
    assert df.iloc[0]["matchday"] == 16 and not df.iloc[0]["completed"] and df.iloc[1]["hg"] == 2


def test_pipeline_uses_fdo_when_espn_down_and_betas_file(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path)
    cfg["football_data_org"]["key_env"] = "LPOLY_TEST_FDO_KEY"
    monkeypatch.setenv("LPOLY_TEST_FDO_KEY", "k")
    Path(cfg["paths"]["models_dir"], "adjust_betas.json").write_text(json.dumps({"beta_att": 0.61, "beta_def": 0.27, "n": 999}))
    pl = Pipeline(cfg)
    assert cfg["adjustments"]["beta_att"] == 0.61 and cfg["adjustments"]["beta_def"] == 0.27
    pl._results, _, _ = simulate(np.random.default_rng(9))
    ko = datetime.now(UTC) + timedelta(days=2)
    fake = FakeHttp([("competitions/PD/matches", Resp(fdo_payload(ko)))])   # ESPN 无路由 → 不可用
    for comp in (pl.fd, pl.us, pl.espn, pl.gamma, pl.clob, pl.rfef, pl.odds, pl.fdo):
        comp.http = fake
    fx = pl.fixtures(days=5)
    assert list(fx["home"]) == ["Real Betis"] and fx.iloc[0]["matchday"] == 16
    assert pl._next_rounds("SP1", {"Real Betis", "Sevilla"}, fx) == {"Real Betis": 16, "Sevilla": 16}


class CachingFakeHttp(FakeHttp):
    def __init__(self, routes, cache_dir):
        super().__init__(routes)
        self.cache_dir = Path(cache_dir)

    def _cache_path(self, key, ext):
        import hashlib
        return self.cache_dir / (hashlib.sha1(key.encode()).hexdigest()[:16] + "." + ext)

    def _read_cache(self, path, ttl):
        return path.read_bytes() if path.exists() else None


def synthetic_apifootball(rng, beta_att=0.6, beta_def=0.4, seasons=3):
    """生成仿 API-Football 的 fixtures / injuries / players 响应，以及对应的无伤停基准 λ。"""
    tid = {t: i + 1 for i, t in enumerate(TEAMS)}
    att = dict(zip(TEAMS, rng.normal(0, 0.25, len(TEAMS))))
    de = dict(zip(TEAMS, rng.normal(0, 0.2, len(TEAMS))))
    positions = ["Goalkeeper"] + ["Defender"] * 5 + ["Midfielder"] * 5 + ["Attacker"] * 4
    players, roster = [], {}
    for t in TEAMS:
        roster[t] = []
        for k, pos in enumerate(positions):
            pid = tid[t] * 100 + k
            minutes = int(rng.uniform(2200, 3300) if k in (0, 1, 2, 3, 4, 6, 7, 8, 11, 12, 13) else rng.uniform(100, 900))
            players.append({"player": {"id": pid, "name": f"P{pid}"}, "statistics": [{
                "team": {"id": tid[t], "name": t}, "games": {"minutes": minutes, "position": pos},
                "goals": {"total": int(rng.integers(0, 12)) if pos == "Attacker" else int(rng.integers(0, 4)), "assists": int(rng.integers(0, 6))}}]})
            roster[t].append(pid)
    fixtures, injuries, preds, fid = [], [], [], 0
    pairs = [(h, a) for h in TEAMS for a in TEAMS if h != a]
    for s in range(seasons):
        for k, (h, a) in enumerate(pairs):
            fid += 1
            date = pd.Timestamp("2022-08-15") + pd.Timedelta(days=365 * s + int(k * 280 / len(pairs)))
            fixtures.append({"fixture": {"id": fid, "date": date.strftime("%Y-%m-%dT18:00:00+00:00"), "status": {"short": "FT"}},
                             "teams": {"home": {"id": tid[h], "name": h}, "away": {"id": tid[a], "name": a}},
                             "goals": {"home": None, "away": None}})
            for t in (h, a):
                for pid in rng.choice(roster[t], size=int(rng.integers(0, 5)), replace=False):
                    injuries.append({"player": {"id": int(pid), "type": "Missing Fixture"}, "team": {"id": tid[t]},
                                     "fixture": {"id": fid}})
            lh = math.exp(0.12 + 0.25 + att[h] - de[a])
            la = math.exp(0.12 + att[a] - de[h])
            preds.append({"date": date, "home": h, "away": a, "lh": lh, "la": la, "fid": fid})
    # team_importance 用完赛场次算出场占比；球员分钟数按一个赛季（38 场）生成
    imp = team_importance(players, [f for f in fixtures if f["fixture"]["id"] <= 380], ADJ["position_att_weight"], ADJ["position_def_weight"])
    miss = {}
    for inj in injuries:
        key = (inj["fixture"]["id"], inj["team"]["id"])
        a, d = imp[inj["team"]["id"]].get(inj["player"]["id"], (0, 0))
        m = miss.setdefault(key, [0.0, 0.0])
        m[0] += a
        m[1] += d
    for f, p in zip(fixtures, preds):
        th, ta = f["teams"]["home"]["id"], f["teams"]["away"]["id"]
        mh, ma = miss.get((p["fid"], th), [0, 0]), miss.get((p["fid"], ta), [0, 0])
        f["goals"]["home"] = int(rng.poisson(p["lh"] * math.exp(-beta_att * min(mh[0], .6) + beta_def * min(ma[1], .6))))
        f["goals"]["away"] = int(rng.poisson(p["la"] * math.exp(-beta_att * min(ma[0], .6) + beta_def * min(mh[1], .6))))
    return fixtures, injuries, players, pd.DataFrame(preds)


def test_estimate_betas_recovers_truth(tmp_path):
    # 3 个赛季约 2300 行样本时，两个 β 的标准误约 0.12（8 个随机种子的平均值无偏）
    rng = np.random.default_rng(103)
    fixtures, injuries, players, preds = synthetic_apifootball(rng, beta_att=0.6, beta_def=0.4)
    routes = [("/fixtures", Resp({"response": fixtures})), ("/injuries", Resp({"response": injuries})),
              ("/players", Resp({"response": players, "paging": {"current": 1, "total": 1}}))]
    af = APIFootball(CachingFakeHttp(routes, tmp_path), "k", daily_budget=10, state_file=tmp_path / "u.json")
    smp = build_samples(af, REG, 141, 2022, ADJ["position_att_weight"], ADJ["position_def_weight"])
    assert len(smp) == 2 * len(fixtures) and (smp["m_att_own"] > 0).mean() > 0.5
    out = fit_betas(smp, preds, ridge=0.5)
    assert abs(out["beta_att"] - 0.6) < 0.3 and abs(out["beta_def"] - 0.4) < 0.3, out
    # 第二次调用全部命中缓存，不再消耗额度
    used = af.used_today()
    build_samples(af, REG, 141, 2022, ADJ["position_att_weight"], ADJ["position_def_weight"])
    assert af.used_today() == used == 3
