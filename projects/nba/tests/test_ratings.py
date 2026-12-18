import pytest
from games import played, upcoming

from nbapoly.ratings import (
    MODEL_RHO,
    MODEL_TEAM_SD,
    Ratings,
    RatingSettings,
    walk_forward,
)
from nbapoly.scoredist import TEAM_SD

SETTINGS = RatingSettings(k=0.1, carry=0.5, home_edge=2.0, league_k=0.0, league_start=110.0)


def test_unknown_teams_are_average_and_the_home_side_gets_its_edge():
    ratings = Ratings(SETTINGS)
    assert ratings.expected("okc", "lal") == (111.0, 109.0)
    assert ratings.expected("okc", "lal", neutral=True) == (110.0, 110.0)
    assert ratings.net("okc") == 0.0


def test_a_game_moves_each_rating_a_share_of_the_surprise():
    ratings = Ratings(SETTINGS)
    forecast = ratings.update(played(0, "lal", "okc", away_points=99, home_points=121))
    # The forecast is what was expected before the game, not after.
    assert (forecast.mu_home, forecast.mu_away) == (111.0, 109.0)
    assert (forecast.margin, forecast.total) == (2.0, 220.0)
    # Thunder scored 10 more than expected, Lakers 10 fewer; k is 0.1.
    assert ratings.offence == pytest.approx({"okc": 1.0, "lal": -1.0})
    assert ratings.defence == pytest.approx({"okc": -1.0, "lal": 1.0})
    assert ratings.net("okc") == pytest.approx(2.0)
    assert ratings.net("lal") == pytest.approx(-2.0)
    # A rematch: each side's offence and the other's defence both count.
    assert ratings.expected("okc", "lal") == pytest.approx((113.0, 107.0))
    assert ratings.played == {"okc": 1, "lal": 1}


def test_league_average_follows_the_scoring_level():
    ratings = Ratings(RatingSettings(k=0.1, league_k=0.1, home_edge=0.0, league_start=110.0))
    ratings.update(played(0, "lal", "okc", away_points=100, home_points=100))
    assert ratings.league == pytest.approx(109.0)


def test_only_regulation_points_are_learned_from():
    plain, with_overtime = Ratings(SETTINGS), Ratings(SETTINGS)
    plain.update(played(0, "lal", "okc", 108, 108, overtime=(9, 13)))
    with_overtime.update(played(0, "lal", "okc", 108, 108, overtime=(25, 30)))
    assert plain.offence == with_overtime.offence
    assert plain.offence["okc"] == pytest.approx(-0.3)  # 108 against 111 expected


def test_neutral_site_games_are_forecast_without_the_home_edge():
    forecast = Ratings(SETTINGS).update(played(0, "lal", "okc", 100, 100, neutral=True))
    assert (forecast.mu_home, forecast.mu_away) == (110.0, 110.0)


def test_ratings_fade_toward_average_over_the_summer():
    ratings = Ratings(SETTINGS)
    ratings.update(played(0, "lal", "okc", 99, 121, season=2026))
    before = ratings.expected("okc", "lal")
    # Asked about next season before it starts: half of last season's gap is kept.
    assert ratings.expected("okc", "lal", season=2027) == pytest.approx((112.0, 108.0))
    assert ratings.expected("okc", "lal", season=2026) == before

    forecast = ratings.update(played(1, "lal", "okc", 108, 112, season=2027))
    assert (forecast.mu_home, forecast.mu_away) == pytest.approx((112.0, 108.0))
    assert ratings.season == 2027
    assert ratings.played == {"okc": 1, "lal": 1}  # counted per season
    assert ratings.offence["okc"] == pytest.approx(0.5)  # faded to 0.5, then no surprise


def test_walk_forward_uses_only_earlier_games():
    schedule = [
        played(0, "lal", "okc", 99, 121),
        played(1, "bos", "lal", 110, 104),
        played(2, "okc", "bos", 118, 112),
    ]
    forecasts = walk_forward(schedule, SETTINGS)
    assert [f.game.espn_id for f in forecasts] == ["1000", "1001", "1002"]
    # Changing the last result leaves every earlier forecast alone.
    changed = schedule[:2] + [played(2, "okc", "bos", 90, 130)]
    again = walk_forward(changed, SETTINGS)
    assert [(f.mu_home, f.mu_away) for f in again] == [(f.mu_home, f.mu_away) for f in forecasts]
    # The second game already knows the Lakers lost the first one badly.
    assert forecasts[1].mu_home < 111.0 and forecasts[1].mu_away > 109.0


def test_games_are_taken_in_order_of_tip_off_and_unfinished_ones_skipped():
    schedule = [
        upcoming(5, "lal", "okc"),
        played(1, "bos", "lal", 110, 104),
        played(0, "lal", "okc", 99, 121),
    ]
    forecasts = walk_forward(schedule, SETTINGS)
    assert [f.game.espn_id for f in forecasts] == ["1000", "1001"]
    fitted = Ratings.fit(schedule, SETTINGS)
    replayed = Ratings(SETTINGS)
    for game in (schedule[2], schedule[1]):
        replayed.update(game)
    assert fitted.offence == replayed.offence and fitted.defence == replayed.defence


def test_an_unfinished_game_cannot_be_learned_from():
    with pytest.raises(ValueError, match="no regulation score"):
        Ratings(SETTINGS).update(upcoming(0, "lal", "okc"))


def test_score_model_is_as_wide_as_the_model_s_own_misses():
    ratings = Ratings(SETTINGS)
    ratings.update(played(0, "lal", "okc", 99, 121))
    model = ratings.score_model("okc", "lal")
    assert (model.mu_home, model.mu_away) == pytest.approx((113.0, 107.0))
    assert (model.sd_home, model.sd_away, model.rho) == (MODEL_TEAM_SD, MODEL_TEAM_SD, MODEL_RHO)
    # Less certain than expected scores read off a sportsbook line.
    assert MODEL_TEAM_SD > TEAM_SD


@pytest.mark.parametrize("kwargs", [{"k": 0.0}, {"k": 1.5}, {"carry": -0.1}, {"league_k": 2.0}])
def test_settings_outside_their_range_are_rejected(kwargs):
    with pytest.raises(ValueError):
        RatingSettings(**kwargs)
