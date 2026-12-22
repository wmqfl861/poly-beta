"""线上模型的英冠新参数（模型改进计划 M2 射门、M4 总进球收缩）与模型实验室同一口径。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from engpoly.model.dixon_coles import DCParams, blended_targets, fit_dixon_coles, shrink_total
from engpoly.research import model_lab as ml


def _league(seed=4, n=700):
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(10)]
    strength = {t: rng.normal(0, 0.2) for t in teams}
    rows = []
    start = pd.Timestamp("2024-08-01 15:00")
    for k in range(n):
        h, a = rng.choice(teams, 2, replace=False)
        lh, la = np.exp(0.3 + 0.2 + strength[h] - strength[a]), np.exp(0.3 + strength[a] - strength[h])
        hst, ast = rng.poisson(lh * 3.2), rng.poisson(la * 3.2)
        rows.append({"date": start + pd.Timedelta(hours=12 * k), "season": "2425", "home": h, "away": a,
                     "hg": rng.poisson(lh), "ag": rng.poisson(la), "hst": hst, "ast": ast,
                     "hs": hst + rng.poisson(6), "as_": ast + rng.poisson(5), "empty": 0.0})
    return pd.DataFrame(rows), teams


def test_targets_match_lab():
    m, _ = _league()
    m.loc[5:20, ["hxg", "axg"]] = 1.1
    v = ml.Variant(shots_weight=0.8, off_ratio=0.25)
    yl = ml.targets(m, v)
    yp = blended_targets(m, 0.4, 0.8, 0.25)
    assert np.allclose(yl[0], yp[0]) and np.allclose(yl[1], yp[1])


def test_fit_matches_lab_fit():
    m, teams = _league()
    ref = pd.Timestamp("2025-06-01 16:00")
    v = ml.Variant(half_life_days=365, ridge=10, shots_weight=0.8, total_shrink=0.85)
    lab = ml.fit(m, ref, v, {}, teams)
    prod = fit_dixon_coles(m[m["date"] <= ref - pd.Timedelta(hours=2)], ref, "ELC", half_life_days=365, ridge=10,
                           goals_weight=0.4, extra_teams=teams, shots_weight=0.8, total_shrink=0.85)
    for h, a in (("T0", "T1"), ("T5", "T2"), ("T9", "T3")):
        assert prod.lambdas(h, a) == pytest.approx(lab.lambdas(h, a), rel=2e-3)
    assert prod.rho == pytest.approx(lab.rho, abs=5e-3)
    assert prod.mean_total == pytest.approx(lab.mean_total, rel=2e-3)


def test_shrink_keeps_ratio_and_round_trips(tmp_path):
    lh, la = shrink_total(2.2, 1.1, 2.6, 0.85)
    assert lh / la == pytest.approx(2.0) and lh + la == pytest.approx(2.6 + 0.85 * 0.7)
    assert shrink_total(2.2, 1.1, None, 0.85) == (2.2, 1.1)
    dc = DCParams(league="ELC", mu=0.2, home_adv=0.2, attack={"A": 0.3, "B": -0.1}, defence={"A": 0.1, "B": 0.0},
                  rho=-0.05, ref_date="2026-12-08", half_life_days=365, goals_weight=0.4, ridge=10, n_matches=500,
                  total_shrink=0.85, mean_total=2.5)
    dc.to_json(tmp_path / "m.json")
    back = DCParams.from_json(tmp_path / "m.json")
    assert back.lambdas("A", "B") == pytest.approx(dc.lambdas("A", "B"))
    raw = DCParams(**{**dc.__dict__, "total_shrink": 1.0})
    assert sum(dc.lambdas("A", "B")) < sum(raw.lambdas("A", "B"))         # 高于联赛平均的被往回拉


def test_league_overrides_only_for_listed_league(tmp_path):
    from engpoly import runner

    class Cfg:
        def get(self, k, default=None):
            return {"model": {"half_life_days": 240, "ridge": 3.0,
                              "league_overrides": {"ELC": {"half_life_days": 365, "ridge": 10, "total_shrink": 0.85}}}}.get(k, default)

    class Ctx:
        cfg = Cfg()

    elc = runner.model_params(Ctx(), "ELC")
    epl = runner.model_params(Ctx(), "EPL")
    old = runner.model_params(Ctx(), "ELC", use_overrides=False)
    assert elc["half_life_days"] == 365 and elc["total_shrink"] == 0.85
    assert epl["half_life_days"] == 240 and "total_shrink" not in epl and "league_overrides" not in epl
    assert old == epl
