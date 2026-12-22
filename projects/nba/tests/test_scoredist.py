import math

import numpy as np
import pytest

from nbapoly import ScoreModel, ScoreSample, implied_by_lines, simulate
from nbapoly.scoredist import MARGIN_KURTOSIS, RHO, TEAM_SD


def phi(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


FAVOURITE = ScoreModel(mu_home=115.0, mu_away=109.0)
EVEN = ScoreModel(mu_home=112.0, mu_away=112.0)
#: The same game with a normal margin, which closed-form numbers can check.
NORMAL = ScoreModel(mu_home=115.0, mu_away=109.0, margin_kurtosis=0.0)


@pytest.fixture(scope="module")
def regulation() -> ScoreSample:
    return simulate(FAVOURITE, n=400_000, seed=1, overtime=False)


@pytest.fixture(scope="module")
def normal_regulation() -> ScoreSample:
    return simulate(NORMAL, n=400_000, seed=1, overtime=False)


def excess_kurtosis(values: np.ndarray) -> float:
    centred = values - values.mean()
    return float((centred**4).mean() / (centred**2).mean() ** 2 - 3.0)


@pytest.fixture(scope="module")
def even_game() -> ScoreSample:
    return simulate(EVEN, n=200_000, seed=2)


def test_default_spread_matches_what_was_measured_against_closing_lines():
    # 13.7 points of margin and 17.4 of regulation total, see scoredist.py.
    model = ScoreModel(mu_home=110.0, mu_away=110.0)
    assert model.margin_sd == pytest.approx(13.7, abs=0.05)
    assert model.total_sd == pytest.approx(17.45, abs=0.05)


def test_spread_parameters_shape_margin_and_total():
    model = ScoreModel(mu_home=110.0, mu_away=110.0, sd_home=11.0, sd_away=11.0, rho=0.35)
    assert model.margin_sd == pytest.approx(12.54, abs=0.01)
    assert model.total_sd == pytest.approx(18.07, abs=0.01)
    independent = ScoreModel(mu_home=110.0, mu_away=110.0, sd_home=3.0, sd_away=4.0, rho=0.0)
    assert independent.margin_sd == pytest.approx(5.0)
    assert independent.total_sd == pytest.approx(5.0)


def test_expected_scores_from_pace_and_ratings():
    model = ScoreModel.from_efficiency(
        pace=100.0,
        off_home=116.0,
        def_home=111.0,
        off_away=112.0,
        def_away=113.0,
        league_avg=115.0,
        home_edge=2.0,
    )
    # Home: 116 + 113 - 115 = 114 per 100 possessions, plus half the home edge.
    assert model.mu_home == pytest.approx(115.0)
    # Away: 112 + 111 - 115 = 108, minus the other half.
    assert model.mu_away == pytest.approx(107.0)


def test_pace_scales_both_expected_scores():
    ratings = dict(off_home=116.0, def_home=111.0, off_away=112.0, def_away=113.0, league_avg=115.0)
    slow = ScoreModel.from_efficiency(pace=95.0, **ratings)
    fast = ScoreModel.from_efficiency(pace=105.0, **ratings)
    assert fast.mu_home / slow.mu_home == pytest.approx(105.0 / 95.0)
    assert fast.mu_away / slow.mu_away == pytest.approx(105.0 / 95.0)


def test_spread_parameters_pass_through_from_efficiency():
    model = ScoreModel.from_efficiency(
        pace=100.0,
        off_home=115.0,
        def_home=115.0,
        off_away=115.0,
        def_away=115.0,
        league_avg=115.0,
        sd_home=10.0,
        sd_away=12.0,
        rho=0.2,
    )
    assert (model.sd_home, model.sd_away, model.rho) == (10.0, 12.0, 0.2)


def test_simulated_scores_have_the_requested_mean_spread_and_correlation(regulation):
    assert regulation.n == 400_000
    assert regulation.home.mean() == pytest.approx(115.0, abs=0.1)
    assert regulation.away.mean() == pytest.approx(109.0, abs=0.1)
    assert regulation.home.std() == pytest.approx(FAVOURITE.sd_home, abs=0.1)
    assert regulation.away.std() == pytest.approx(FAVOURITE.sd_away, abs=0.1)
    assert np.corrcoef(regulation.home, regulation.away)[0, 1] == pytest.approx(
        FAVOURITE.rho, abs=0.01
    )


def test_with_a_normal_margin_regulation_probabilities_match_the_normal_distribution(
    normal_regulation,
):
    regulation = normal_regulation
    margin_sd = NORMAL.margin_sd
    total_sd = NORMAL.total_sd
    tol = 0.005

    # Home gives 2.5: wins by 3 or more. Expected margin is 6.
    assert regulation.cover("home", -2.5).win == pytest.approx(phi((6 - 2.5) / margin_sd), abs=tol)
    # Away takes 2.5: loses by 2 or fewer, or wins.
    assert regulation.cover("away", 2.5).win == pytest.approx(phi((2.5 - 6) / margin_sd), abs=tol)
    # Away gives 2.5: must win by 3 or more against an expected 6-point loss.
    assert regulation.cover("away", -2.5).win == pytest.approx(phi((-6 - 2.5) / margin_sd), abs=tol)
    # Expected total is 224.
    assert regulation.total_over(220.5).win == pytest.approx(phi((224 - 220.5) / total_sd), abs=tol)
    assert regulation.total_under(220.5).win == pytest.approx(
        phi((220.5 - 224) / total_sd), abs=tol
    )
    assert regulation.team_total_over("home", 112.5).win == pytest.approx(
        phi((115 - 112.5) / NORMAL.sd_home), abs=tol
    )
    assert regulation.team_total_under("away", 104.5).win == pytest.approx(
        phi((104.5 - 109) / NORMAL.sd_away), abs=tol
    )
    assert excess_kurtosis(regulation.home - regulation.away) == pytest.approx(0.0, abs=0.03)


def test_the_margin_has_fatter_tails_than_a_normal_curve_of_the_same_spread(
    regulation, normal_regulation
):
    assert FAVOURITE.margin_kurtosis == MARGIN_KURTOSIS == 0.5
    margin = regulation.home - regulation.away
    assert excess_kurtosis(margin) == pytest.approx(0.5, abs=0.04)
    # The standard deviations are those asked for, with or without it.
    assert margin.std() == pytest.approx(FAVOURITE.margin_sd, abs=0.05)
    assert FAVOURITE.margin_sd == NORMAL.margin_sd

    # More games close to the expected six points and more far from it, fewer in between.
    def beyond(sample: ScoreSample, points: float) -> float:
        return sample.cover("home", -6 - points).win + sample.cover("away", 6 - points).win

    assert beyond(regulation, 2.5) < beyond(normal_regulation, 2.5) - 0.005
    assert beyond(regulation, 8.5) < beyond(normal_regulation, 8.5) - 0.015
    assert beyond(regulation, 30.5) > beyond(normal_regulation, 30.5) + 0.002
    # Ten points off the middle a side is worth about a point of probability less.
    fat, plain = regulation.cover("home", -16.5).win, normal_regulation.cover("home", -16.5).win
    assert plain - fat == pytest.approx(0.011, abs=0.004)


def test_the_total_and_each_teams_score_stay_as_good_as_normal(regulation, normal_regulation):
    total = regulation.home + regulation.away
    assert total.std() == pytest.approx(FAVOURITE.total_sd, abs=0.05)
    assert excess_kurtosis(total) == pytest.approx(0.0, abs=0.03)
    for line in (204.5, 214.5, 224.5, 234.5, 244.5):
        assert regulation.total_over(line).win == pytest.approx(
            normal_regulation.total_over(line).win, abs=0.002
        )
    # A team's score takes on a quarter of the margin's share of it: next to nothing.
    assert excess_kurtosis(regulation.home) == pytest.approx(0.07, abs=0.04)
    for line in (100.5, 110.5, 120.5, 130.5):
        assert regulation.team_total_over("home", line).win == pytest.approx(
            normal_regulation.team_total_over("home", line).win, abs=0.004
        )


@pytest.mark.parametrize("kurtosis", [-0.1, 6.5])
def test_a_margin_kurtosis_the_draw_cannot_produce_is_rejected(kurtosis):
    with pytest.raises(ValueError, match="margin_kurtosis"):
        ScoreModel(mu_home=110.0, mu_away=110.0, margin_kurtosis=kurtosis)


def test_overtime_settles_every_tie(even_game):
    assert (even_game.home != even_game.away).all()


def test_regulation_ties_are_left_alone_when_overtime_is_off():
    sample = simulate(EVEN, n=50_000, seed=2, overtime=False)
    ties = sample.home == sample.away
    assert ties.any()
    assert np.array_equal(ties, sample.overtime)


def test_overtime_rate_for_an_even_matchup(even_game):
    # Measured over three seasons, 4.6% of all games went to overtime. Evenly
    # matched teams get there a little more often than the average pairing.
    assert 0.045 < even_game.overtime_rate < 0.06


def test_close_games_are_pulled_level_more_often_than_chance():
    # Rounding alone leaves about 2.9% of even games tied; teams playing for
    # the tie late in close games nearly doubles that.
    plain = simulate(EVEN, n=200_000, seed=2, overtime=False)
    pulled = simulate(EVEN, n=200_000, seed=2)
    plain_ties = float((plain.home == plain.away).mean())
    assert 0.025 < plain_ties < 0.033
    assert pulled.overtime_rate > 1.5 * plain_ties


def test_one_sided_games_rarely_reach_overtime():
    blowout = simulate(ScoreModel(mu_home=124.0, mu_away=104.0), n=200_000, seed=2)
    assert blowout.overtime_rate < 0.025


def test_overtime_games_end_with_more_points(even_game):
    totals = even_game.home + even_game.away
    overtime = even_game.overtime
    # One extra period is worth about 2 * 112 * 5 / 48 = 23 points.
    assert totals[overtime].mean() > totals[~overtime].mean() + 15


def test_overtime_can_only_help_the_over():
    with_overtime = simulate(EVEN, n=100_000, seed=3)
    regulation_only = simulate(EVEN, n=100_000, seed=3, overtime=False)
    for line in (200.5, 224.5, 250.5):
        assert with_overtime.total_over(line).win >= regulation_only.total_over(line).win
    assert with_overtime.total_over(224.5).win > regulation_only.total_over(224.5).win
    assert (
        with_overtime.team_total_over("home", 112.5).win
        > regulation_only.team_total_over("home", 112.5).win
    )


def test_two_sides_of_a_half_point_line_sum_to_one(even_game):
    home = even_game.cover("home", -2.5)
    away = even_game.cover("away", 2.5)
    assert home.push == 0 and away.push == 0
    assert home.win + away.win == pytest.approx(1.0)
    assert home.lose == pytest.approx(away.win)
    assert even_game.total_over(224.5).win + even_game.total_under(224.5).win == pytest.approx(1.0)
    assert (
        even_game.team_total_over("away", 111.5).win + even_game.team_total_under("away", 111.5).win
    ) == pytest.approx(1.0)


def test_whole_number_line_can_push(even_game):
    home = even_game.cover("home", -3.0)
    away = even_game.cover("away", 3.0)
    assert home.push > 0
    assert home.push == pytest.approx(away.push)
    assert home.win + away.win + home.push == pytest.approx(1.0)


def test_probabilities_move_the_right_way_with_the_line(even_game):
    lines = [x + 0.5 for x in range(-12, 12)]
    covers = [even_game.cover("home", line).win for line in lines]
    # Getting more points can only make the spread easier to cover.
    assert covers == sorted(covers)
    assert covers[0] < 0.25 and covers[-1] > 0.75

    overs = [even_game.total_over(line).win for line in (200.5, 210.5, 224.5, 240.5, 250.5)]
    assert overs == sorted(overs, reverse=True)

    team_overs = [even_game.team_total_over("home", line).win for line in (100.5, 112.5, 124.5)]
    assert team_overs == sorted(team_overs, reverse=True)


def test_favourite_covers_more_often_than_the_underdog():
    sample = simulate(ScoreModel(mu_home=118.0, mu_away=108.0), n=50_000, seed=4)
    assert sample.cover("home", -2.5).win > 0.6
    assert sample.cover("away", -2.5).win < 0.2


def test_same_seed_reuses_the_same_games():
    first = simulate(FAVOURITE, n=10_000, seed=7)
    again = simulate(FAVOURITE, n=10_000, seed=7)
    other = simulate(FAVOURITE, n=10_000, seed=8)
    assert np.array_equal(first.home, again.home) and np.array_equal(first.away, again.away)
    assert not np.array_equal(first.home, other.home)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(mu_home=0.0, mu_away=110.0),
        dict(mu_home=110.0, mu_away=-5.0),
        dict(mu_home=110.0, mu_away=110.0, sd_home=0.0),
        dict(mu_home=110.0, mu_away=110.0, sd_away=-1.0),
        dict(mu_home=110.0, mu_away=110.0, rho=1.0),
        dict(mu_home=110.0, mu_away=110.0, rho=-1.0),
    ],
)
def test_impossible_models_are_rejected(kwargs):
    with pytest.raises(ValueError):
        ScoreModel(**kwargs)


def test_other_bad_inputs_are_rejected(even_game):
    with pytest.raises(ValueError):
        simulate(EVEN, n=0)
    with pytest.raises(ValueError):
        ScoreModel.from_efficiency(
            pace=0.0,
            off_home=115.0,
            def_home=115.0,
            off_away=115.0,
            def_away=115.0,
            league_avg=115.0,
        )
    with pytest.raises(ValueError):
        even_game.cover("visitor", -2.5)
    with pytest.raises(ValueError):
        even_game.team_total_over("visitor", 110.5)
    with pytest.raises(ValueError):
        ScoreSample(np.array([100, 101]), np.array([99]), np.array([False, False]))


# --- expected scores implied by a spread and a total -----------------------------


def test_implied_scores_make_the_two_lines_fair():
    model = implied_by_lines(-9.5, 221.5)
    sample = simulate(model, n=100_000, seed=0)
    assert sample.cover("home", -9.5).win == pytest.approx(0.5, abs=0.001)
    assert sample.total_over(221.5).win == pytest.approx(0.5, abs=0.001)
    # Home by about 9.5; overtime adds about a point, so regulation sums to a little less.
    assert model.mu_home - model.mu_away == pytest.approx(9.6, abs=0.3)
    assert 219.5 < model.mu_home + model.mu_away < 221.5
    assert (model.sd_home, model.sd_away, model.rho) == (TEAM_SD, TEAM_SD, RHO)


def test_implied_scores_follow_the_book_s_own_prices():
    # The book prices the favourite's side at 53% and the over at 47%.
    model = implied_by_lines(-9.5, 221.5, p_home_cover=0.53, p_over=0.47)
    even = implied_by_lines(-9.5, 221.5)
    sample = simulate(model, n=100_000, seed=0)
    assert sample.cover("home", -9.5).win == pytest.approx(0.53, abs=0.001)
    assert sample.total_over(221.5).win == pytest.approx(0.47, abs=0.001)
    assert model.mu_home - model.mu_away > even.mu_home - even.mu_away
    assert model.mu_home + model.mu_away < even.mu_home + even.mu_away


def test_implied_scores_for_a_home_underdog_and_a_pick():
    underdog = implied_by_lines(6.5, 230.5)
    favourite = implied_by_lines(-6.5, 230.5)
    # A little under the line: some games that were close after four quarters
    # are won by seven or more in overtime, and those count toward covering.
    assert underdog.mu_away - underdog.mu_home == pytest.approx(6.3, abs=0.2)
    # The same game seen from the other bench.
    assert underdog.mu_away == pytest.approx(favourite.mu_home, abs=0.1)
    assert underdog.mu_home == pytest.approx(favourite.mu_away, abs=0.1)
    pick = implied_by_lines(-0.5, 215.5)
    # Level games go to overtime, which the home side wins half the time.
    assert pick.mu_home - pick.mu_away == pytest.approx(0.0, abs=0.6)


def test_other_shapes_are_matched_just_as_well():
    model = implied_by_lines(-3.5, 224.5, sd_home=12.5, sd_away=10.0, rho=0.1)
    sample = simulate(model, n=100_000, seed=0)
    assert (model.sd_home, model.sd_away, model.rho) == (12.5, 10.0, 0.1)
    assert sample.cover("home", -3.5).win == pytest.approx(0.5, abs=0.001)
    assert sample.total_over(224.5).win == pytest.approx(0.5, abs=0.001)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(home_spread=-9.5, total=221.5, p_home_cover=0.99),
        dict(home_spread=-9.5, total=221.5, p_over=0.01),
        dict(home_spread=-250.5, total=221.5),
        dict(home_spread=-9.5, total=5.5),
    ],
)
def test_lines_that_describe_no_game_are_rejected(kwargs):
    with pytest.raises(ValueError):
        implied_by_lines(**kwargs)
