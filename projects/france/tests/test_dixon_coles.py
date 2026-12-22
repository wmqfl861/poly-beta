import numpy as np
import pandas as pd
import pytest
from scipy.optimize import approx_fprime

from ligue_poly.model.dixon_coles import (_objective, effective_goals, fit_dixon_coles, newcomer_priors,
                                          team_origins)
from ligue_poly.synthetic import synthetic_league


@pytest.fixture(scope="module")
def league():
    return synthetic_league("F1", seed=5)


def test_analytic_gradient_matches_numeric(league):
    df, _ = league
    teams = sorted(set(df.home) | set(df.away))
    idx = {t: k for k, t in enumerate(teams)}
    n = len(teams)
    sub = df.iloc[:400]
    hi, ai = sub.home.map(idx).to_numpy(), sub.away.map(idx).to_numpy()
    x, y = sub.hg.to_numpy(), sub.ag.to_numpy()
    xe, ye = 0.5 * x + 0.5 * sub.hxg.to_numpy(), 0.5 * y + 0.5 * sub.axg.to_numpy()
    w = np.exp(-0.002 * np.arange(len(sub))[::-1])
    rng = np.random.default_rng(1)
    theta = np.concatenate([[0.1, 0.25, -0.06], rng.normal(0, 0.2, 2 * n)])
    a0 = rng.normal(0, 0.05, n)
    d0 = rng.normal(0, 0.05, n)
    f = lambda th: _objective(th, hi, ai, x, y, xe, ye, w, 2.5, a0, d0, n)[0]
    g = _objective(theta, hi, ai, x, y, xe, ye, w, 2.5, a0, d0, n)[1]
    num = approx_fprime(theta, f, 1e-6)
    assert np.max(np.abs(num - g)) < 1e-3 * max(1.0, np.linalg.norm(g))


def test_recovers_team_strengths(league):
    df, truth = league
    p = fit_dixon_coles(df, df.date.max() + pd.Timedelta(days=1), "F1", xi=0.0015, ridge=1.0, window_days=2000)
    assert p.converged
    est = p.ratings_table().set_index("team")
    ta = pd.Series(truth["attack"], index=truth["teams"])
    td = pd.Series(truth["defence"], index=truth["teams"])
    assert np.corrcoef(est.loc[ta.index, "attack"], ta)[0, 1] > 0.85
    assert np.corrcoef(est.loc[td.index, "defence"], td)[0, 1] > 0.85
    assert 0.08 < p.home_adv < 0.4
    assert -0.25 <= p.rho <= 0.15


def test_no_future_leakage(league):
    df, _ = league
    ref = pd.Timestamp("2024-01-01")
    p1 = fit_dixon_coles(df, ref, "F1")
    df2 = df.copy()
    df2.loc[df2.date >= ref, "hg"] = 9  # 篡改未来比分不应影响拟合
    p2 = fit_dixon_coles(df2, ref, "F1")
    assert np.allclose(p1.attack, p2.attack)


def test_unknown_team_uses_prior(league):
    df, truth = league
    p = fit_dixon_coles(df, df.date.max(), "F1", prior_means={"Promoted FC": (-0.2, -0.15)})
    p.prior_means["Promoted FC"] = (-0.2, -0.15)
    lam, mu = p.expected_goals(truth["teams"][0], "Promoted FC")
    lam2, mu2 = p.expected_goals(truth["teams"][0], truth["teams"][1])
    assert lam > 0 and mu > 0
    assert p.team_rating("Promoted FC") == (-0.2, -0.15)


def test_effective_goals_mixes_xg_and_sot():
    g = np.array([2, 0, 1, 3], dtype=float)
    xg = np.array([1.0, np.nan, 0.5, np.nan])
    sot = np.array([5, 2, 3, 6], dtype=float)
    e = effective_goals(g, xg, sot, omega=0.5, sot_weight=0.4, goals_per_sot=0.3)
    assert e[0] == pytest.approx(1.5)
    assert e[1] == pytest.approx(0.6 * 0 + 0.4 * 0.3 * 2)
    assert e[3] == pytest.approx(0.6 * 3 + 0.4 * 0.3 * 6)


def test_newcomer_priors_and_origins():
    f1, _ = synthetic_league("F1", n_teams=6, seasons=(2022, 2023), seed=2, team_prefix="A")
    f2, _ = synthetic_league("F2", n_teams=6, seasons=(2022, 2023), seed=3, team_prefix="B")
    # 2023 赛季：A-T05 降到 F2，B-T00 升到 F1
    f1.loc[(f1.season == 2023) & (f1.home == "A-T05"), "home"] = "B-T00"
    f1.loc[(f1.season == 2023) & (f1.away == "A-T05"), "away"] = "B-T00"
    f2.loc[(f2.season == 2023) & (f2.home == "B-T00"), "home"] = "A-T05"
    f2.loc[(f2.season == 2023) & (f2.away == "B-T00"), "away"] = "A-T05"
    allm = pd.concat([f1, f2], ignore_index=True)
    assert team_origins(allm, "F1", 2023) == {"B-T00": "from_below"}
    assert team_origins(allm, "F2", 2023) == {"A-T05": "from_above"}
    pri = newcomer_priors(allm, min_cases=1)
    assert ("F1", "from_below") in pri and ("F2", "from_above") in pri
