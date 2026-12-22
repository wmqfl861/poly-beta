import numpy as np
import pandas as pd
import pytest

from ligue_poly.model.cards import (RedCardParams, discipline_table, expected_multipliers, match_red_probs,
                                    red_card_mixture_matrix)
from ligue_poly.model.lineup import (apply_strength, compute_player_values, match_player,
                                     team_strength_adjustment)
from ligue_poly.model.markets import MarketPricer
from ligue_poly.synthetic import synthetic_league, synthetic_squad


def test_mixture_preserves_expected_goals_at_league_average():
    lp = 1 - np.exp(-0.12)
    P = red_card_mixture_matrix(1.5, 1.1, -0.06, lp, lp, lp, RedCardParams(), 12)
    pr = MarketPricer(P)
    assert P.sum() == pytest.approx(1.0)
    assert pr.exp_home_goals == pytest.approx(1.5, rel=0.01)
    assert pr.exp_away_goals == pytest.approx(1.1, rel=0.01)


def test_higher_home_red_risk_hurts_home():
    lp = 0.11
    base = MarketPricer(red_card_mixture_matrix(1.5, 1.1, 0.0, lp, lp, lp))
    risky = MarketPricer(red_card_mixture_matrix(1.5, 1.1, 0.0, 0.25, lp, lp))
    assert risky.exp_home_goals < base.exp_home_goals
    assert risky.exp_away_goals > base.exp_away_goals
    assert risky.home_win < base.home_win


def test_expected_multipliers_direction():
    eh, ea = expected_multipliers(0.3, 0.0, RedCardParams())
    assert eh < 1 < ea


def test_discipline_shrinks_to_league_mean():
    df, truth = synthetic_league("F1", seed=9, red_rate=0.15)
    table, red, yel = discipline_table(df, df.date.max() + pd.Timedelta(days=1))
    assert 0.05 < red < 0.3
    mults = np.array([t.discipline_mult for t in table.values()])
    assert mults.min() > 0.4 and mults.max() < 2.5
    # 纪律差的队（真实 discipline 高）应有更高的系数
    true = pd.Series(truth["discipline"])
    est = pd.Series({k: v.discipline_mult for k, v in table.items()})
    assert np.corrcoef(true[est.index], est)[0, 1] > 0.3
    ph, pa = match_red_probs(truth["teams"][0], truth["teams"][1], table, red)
    assert 0 < ph < 0.5 and 0 < pa < 0.5


@pytest.fixture(scope="module")
def squad():
    return compute_player_values(synthetic_squad("X-FC", matches_played=20))


def test_no_info_no_adjustment(squad):
    r = team_strength_adjustment(squad, {})
    assert r.delta_att == pytest.approx(0.0, abs=1e-12)
    assert r.delta_def == pytest.approx(0.0, abs=1e-12)


def test_star_and_keeper_absence(squad):
    star = squad.sort_values("v_att", ascending=False).iloc[0]
    gk = squad[squad.pos == "G"].sort_values("presence", ascending=False).iloc[0]
    assert team_strength_adjustment(squad, {int(star.player_id): 0.0}).delta_att < -0.02
    assert team_strength_adjustment(squad, {int(gk.player_id): 0.0}).delta_def < 0


def test_absence_never_strengthens_team(squad):
    rng = np.random.default_rng(0)
    ids = squad["player_id"].tolist()
    for _ in range(50):
        avail = {int(p): float(rng.choice([0.0, 0.4, 0.75])) for p in rng.choice(ids, 4, replace=False)}
        r = team_strength_adjustment(squad, avail, rotation_mult=float(rng.uniform(0.6, 1.0)))
        assert r.delta_att <= 1e-12 and r.delta_def <= 1e-12


def test_caps(squad):
    everyone_out = {int(p): 0.0 for p in squad["player_id"]}
    r = team_strength_adjustment(squad, everyone_out)
    assert r.delta_att >= -0.25 - 1e-12


def test_lineup_branch(squad):
    regulars = squad.sort_values("presence", ascending=False)
    start = regulars.head(11)["player_id"].tolist()
    bench = regulars.iloc[11:18]["player_id"].tolist()
    r_full = team_strength_adjustment(squad, lineup={"starting": start, "bench": bench})
    star = squad.sort_values("v_att", ascending=False).iloc[0]["player_id"]
    start2 = [p for p in start if p != star] + [regulars.iloc[11]["player_id"]]
    r_wo = team_strength_adjustment(squad, lineup={"starting": start2, "bench": bench})
    assert r_wo.delta_att < r_full.delta_att


def test_apply_strength_signs():
    class R:  # 简单桩
        def __init__(self, a, d):
            self.delta_att, self.delta_def = a, d
    lam, mu = apply_strength(1.5, 1.0, R(-0.1, 0.0), R(0.0, -0.1))
    assert lam == pytest.approx(1.5 * np.exp(-0.1 + 0.1))
    assert mu == pytest.approx(1.0)


def test_match_player():
    cands = {1: "Kylian Mbappé", 2: "Amine Gouiri", 3: "Mason Greenwood", 4: "Pierre Lees-Melou"}
    assert match_player("Amine Gouiri", cands) == 2
    assert match_player("Greenwood", cands) == 3
    assert match_player("Lees Melou", cands) == 4
    assert match_player("Someone Else", cands) is None
    # 同姓不同名不能匹配（真实案例：新闻里的 Sofiane Diop 被错配到名单里的 Mamadou Diop）
    diops = {10: "Mamadou Diop", 11: "Alejandro Rodríguez", 12: "Ousmane Camara", 13: "Mahamadou Camara"}
    assert match_player("Sofiane Diop", diops) is None
    assert match_player("Diop", diops) == 10 and match_player("M. Diop", diops) == 10
    assert match_player("Alejandro Gomes Rodriguez", diops) == 11
    assert match_player("Camara", diops) is None  # 两个 Camara：只写姓时无法确定
    assert match_player("Ousmane Camara", diops) == 12


def test_form_factors_direction_and_bounds():
    from ligue_poly.model.lineup import form_factors

    sq = pd.DataFrame({"player_id": [1, 2, 3], "minutes": [1800, 1800, 900], "goals": [6, 6, 1],
                       "assists": [2, 2, 1], "shots_on": [20, 20, 5], "key_passes": [10, 10, 5],
                       "rating": [7.0, 7.0, 6.8]})
    recent = pd.DataFrame({"player_id": [1, 1, 1, 2, 2, 2], "minutes": [90] * 6, "goals": [2, 1, 2, 0, 0, 0],
                           "assists": [1, 0, 1, 0, 0, 0], "shots_on": [4, 3, 4, 0, 1, 0],
                           "key_passes": [2, 2, 2, 0, 1, 0], "rating": [8.2, 7.8, 8.0, 6.2, 6.4, 6.1]})
    ff = form_factors(recent, sq).set_index("player_id")
    assert ff.loc[1, "form"] > 1.0 and ff.loc[2, "form"] < 1.0
    assert 0.8 <= ff["form"].min() and ff["form"].max() <= 1.2
    assert ff.loc[1, "form_def"] > 1.0 > ff.loc[2, "form_def"]
    assert 3 not in ff.index  # 近期没上场 → 不调整


def test_fatigue_lowers_attack(tmp_path):
    from datetime import datetime, timedelta, timezone

    from ligue_poly.config import load_config
    from ligue_poly.pipeline import Engine, MatchInfo

    cfg = load_config(None)
    cfg["data_dir"] = str(tmp_path)
    cfg["leagues"] = ["F1"]
    cfg["model"]["red_card"]["enabled"] = False
    hist, truth = synthetic_league("F1", seed=8)
    e = Engine(cfg)
    e.load_history(history=hist)
    e.fit(ref_date=hist.date.max() + pd.Timedelta(days=2))
    h, a = truth["teams"][2], truth["teams"][5]
    k = datetime.now(timezone.utc) + timedelta(days=1)
    rested = e.predict(MatchInfo("F1", h, a, k, rest_days={h: 7, a: 7}))
    tired = e.predict(MatchInfo("F1", h, a, k, rest_days={h: 2.9, a: 7}))
    assert tired.lam == pytest.approx(rested.lam * np.exp(-0.02))
    assert tired.mu == pytest.approx(rested.mu * np.exp(0.01))
