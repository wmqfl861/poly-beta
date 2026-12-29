from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from nbapoly import playermodel
from nbapoly.playermodel import (
    BOX_STATS,
    Calibration,
    GameInfo,
    History,
    RatingSettings,
    fit_ratings,
    margin,
    strength,
    win_chance,
)

FIRST = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
A = [f"a{i}" for i in range(6)]  # a0 is the star, a5 his stand-in
B = [f"b{i}" for i in range(5)]
#: Points a stint of 12 minutes swings: the star's +3, and the home side's +0.5.
STAR, EDGE = 3.0, 0.5


def history(games: int = 120) -> History:
    """Two teams playing each other every other day, home and away in turn.

    Team A is level with team B without its star and 3 points a stint better
    with him: about 12 points per 100 possessions at 100 possessions a game.
    """
    players = A + B
    index = {a: i for i, a in enumerate(players)}
    infos, box, stints = [], [], []
    for g in range(games):
        a_home = g % 2 == 0
        infos.append(
            GameInfo(f"g{g}", FIRST + timedelta(days=2 * g), 2025, 2, "aaa" if a_home else "bbb",
                     "bbb" if a_home else "aaa", False, 0, 0, 4, 100.0)
        )  # fmt: skip
        for a in A[1:5] + B:
            box.append((g, index[a], "aaa" if a.startswith("a") else "bbb", 48.0))
        box.append((g, index["a0"], "aaa", 24.0))
        box.append((g, index["a5"], "aaa", 24.0))
        for s in range(4):
            five_a = ["a0" if s % 2 == 0 else "a5"] + A[1:5]
            swing = STAR if s % 2 == 0 else 0.0
            if a_home:
                stints.append((g, five_a, B, swing + EDGE))
            else:
                stints.append((g, B, five_a, -swing + EDGE))
    return History(
        games=infos,
        by_id={info.espn_id: i for i, info in enumerate(infos)},
        starts=np.array([info.start.timestamp() for info in infos]),
        players=players,
        player_index=index,
        box_game=np.array([b[0] for b in box]),
        box_player=np.array([b[1] for b in box]),
        box_team=[b[2] for b in box],
        box_minutes=np.array([b[3] for b in box]),
        box_stats=np.zeros((len(box), len(BOX_STATS))),
        box_position=["G"] * len(box),
        stint_game=np.array([s[0] for s in stints]),
        stint_home=np.array([[index[a] for a in s[1]] for s in stints]),
        stint_away=np.array([[index[a] for a in s[2]] for s in stints]),
        stint_seconds=np.full(len(stints), 720.0),
        stint_margin=np.array([s[3] for s in stints]),
        names={a: a.upper() for a in players},
    )


LOOSE = RatingSettings(ridge=100.0, half_life_days=10_000.0)


def test_the_star_is_rated_by_how_the_score_went_with_him_on_the_floor():
    ratings = fit_ratings(history(), FIRST + timedelta(days=240), LOOSE)
    # 3 points in a stint of 25 possessions: 12 per 100, a little less after the penalty.
    assert 9.0 < ratings.of("a0") - ratings.of("a5") <= 12.0 + 1e-6
    # 0.5 points a stint at home: 2 per 100.
    assert ratings.home_edge == pytest.approx(2.0, abs=0.3)
    assert ratings.pace == pytest.approx(100.0)
    assert ratings.of("nobody") == ratings.unknown


def test_other_scores_and_what_pulls_on_them_are_fitted_beside_the_players():
    data, moment = history(), FIRST + timedelta(days=240)
    plain = data.stint_margin.copy()
    lead = np.array([plain[4 * (i // 4) : i].sum() for i in range(len(plain))])
    controls = lead[:, None]
    # The side ahead gives a fifth of its lead back in every stint.
    pulled = plain - 0.2 * lead
    clean = fit_ratings(data, moment, LOOSE, controls=controls)
    found = fit_ratings(data, moment, LOOSE, margins=pulled, controls=controls)
    assert found.rating == pytest.approx(clean.rating)
    assert found.home_edge == pytest.approx(clean.home_edge)
    # Left out, it is held against the stand-in, who comes on with the bigger leads.
    blind = fit_ratings(data, moment, LOOSE, margins=pulled)
    assert blind.of("a5") < clean.of("a5") - 2.0
    doubled = fit_ratings(data, moment, LOOSE, margins=2.0 * plain)
    once = fit_ratings(data, moment, LOOSE)
    assert doubled.of("a0") == pytest.approx(2.0 * once.of("a0"))
    assert np.array_equal(data.stint_margin, plain)


def test_only_games_known_three_hours_before_count():
    data = history()
    early = fit_ratings(data, FIRST + timedelta(days=100, hours=2), LOOSE)
    late = fit_ratings(data, FIRST + timedelta(days=100, hours=3, minutes=1), LOOSE)
    # The game of day 100 started at midnight: known only from 03:00.
    assert late.possessions["a0"] > early.possessions["a0"]


def test_a_side_is_its_ratings_weighted_by_minutes():
    ratings = fit_ratings(history(), FIRST + timedelta(days=240), LOOSE)
    five = {a: 48.0 for a in A[:5]}
    assert strength(ratings, five) == pytest.approx(sum(ratings.of(a) for a in A[:5]))
    away = {a: 48.0 for a in B}
    plain = margin(ratings, Calibration(), five, away)
    expected = (strength(ratings, five) - strength(ratings, away) + ratings.home_edge) * (
        ratings.pace / 100.0
    )
    assert plain == pytest.approx(expected)
    tired = margin(ratings, Calibration(scale=0.5, rest=2.0), five, away, b2b=1.0)
    assert tired == pytest.approx(0.5 * expected + 2.0)


def test_win_chance_reads_the_margin_on_a_normal_curve():
    assert win_chance(0.0) == pytest.approx(0.5)
    assert win_chance(13.7) == pytest.approx(0.8413, abs=1e-4)
    assert win_chance(-5.0) == pytest.approx(1.0 - win_chance(5.0))


def test_back_to_back_counts_the_us_day():
    data = history(3)
    assert set(playermodel.back_to_back(data).values()) == {0.0}  # every other day


# --- offence and defence ---------------------------------------------------------------------

#: Points a side scores in a stint of 12 minutes, home or away; and what the two A subs do:
#: the star adds 3 to A's points, the stand-in, a stopper, takes 2 off B's.
BASE, HOME_EXTRA, STAR_POINTS, STOPPER_POINTS = 27.0, 1.0, 3.0, 2.0


def scoring_history(games: int = 120) -> History:
    """``history``'s two teams, with each side's points kept apart."""
    data = history(games)
    home_points, away_points, infos = [], [], []
    totals: dict[int, list[float]] = {}
    for g, home5, away5 in zip(data.stint_game, data.stint_home, data.stint_away):
        players = [data.players[i] for i in [*home5, *away5]]
        a_home = "a1" in [data.players[i] for i in home5]
        a_points = BASE + (STAR_POINTS if "a0" in players else 0.0)
        b_points = BASE - (STOPPER_POINTS if "a5" in players else 0.0)
        h, a = (a_points, b_points) if a_home else (b_points, a_points)
        home_points.append(h + HOME_EXTRA)
        away_points.append(a)
        totals.setdefault(int(g), [0.0, 0.0])
        totals[int(g)][0] += h + HOME_EXTRA
        totals[int(g)][1] += a
    for i, info in enumerate(data.games):
        home, away = totals[i]
        infos.append(
            GameInfo(info.espn_id, info.start, info.season, info.season_type, info.home,
                     info.away, info.neutral, int(home), int(away), info.periods, info.possessions)
        )  # fmt: skip
    data.games = infos
    data.stint_home_points = np.array(home_points)
    data.stint_away_points = np.array(away_points)
    return data


SCORING = playermodel.ScoringSettings(ridge=50.0, half_life_days=10_000.0)


def test_offence_and_defence_are_rated_apart_and_add_up_to_the_net_rating():
    data = scoring_history()
    ratings = playermodel.fit_scoring_ratings(data, FIRST + timedelta(days=240), SCORING)
    # 3 points a stint of 12 minutes is 12 per 48; 2 is 8, a little less after the penalty.
    assert 10.5 < ratings.offence_of("a0") - ratings.offence_of("a5") <= 12.0 + 1e-6
    assert 6.5 < ratings.defence_of("a5") - ratings.defence_of("a0") <= 8.0 + 1e-6
    assert abs(ratings.defence_of("a0") - ratings.defence_of("a1")) < 0.5
    # The home side scores 4 more per 48 minutes than the away side, all else equal.
    assert ratings.home_edge - ratings.away_edge == pytest.approx(4.0, abs=0.3)
    assert ratings.offence_of("nobody") == ratings.unknown_offence
    # Offence plus defence is what the net rating sees, per 48 minutes rather than per 100.
    data.stint_margin = data.stint_home_points - data.stint_away_points
    net = fit_ratings(data, FIRST + timedelta(days=240), RatingSettings(ridge=50.0 * 0.5,
                      half_life_days=10_000.0))  # fmt: skip
    gap = (ratings.offence_of("a0") + ratings.defence_of("a0")) - (
        ratings.offence_of("a5") + ratings.defence_of("a5")
    )
    assert gap == pytest.approx(net.of("a0") - net.of("a5"), rel=0.1)


def test_expected_points_follow_who_plays():
    data = scoring_history()
    ratings = playermodel.fit_scoring_ratings(data, FIRST + timedelta(days=240), SCORING)
    with_star = {a: 48.0 for a in A[:5]}
    with_stopper = {a: 48.0 for a in A[1:6]}
    b = {a: 48.0 for a in B}
    a_star, b_star = playermodel.expected_points(ratings, with_star, b)
    a_stop, b_stop = playermodel.expected_points(ratings, with_stopper, b)
    assert a_star - a_stop == pytest.approx(12.0, abs=1.5)
    assert b_star - b_stop == pytest.approx(8.0, abs=1.5)
    # The level is the league's scoring lately, less what its players added then:
    # half the stints have the star, half the stopper.
    assert (a_star + a_stop + b_star + b_stop) / 4 == pytest.approx(
        4 * BASE + 2 * (STAR_POINTS - STOPPER_POINTS) / 2 + 2 * HOME_EXTRA, abs=1.0
    )
    neutral = playermodel.expected_points(ratings, with_star, b, neutral=True)
    assert neutral[0] - neutral[1] == pytest.approx(
        a_star - b_star - (ratings.home_edge - ratings.away_edge)
    )
    assert playermodel.side_rating({}, ratings.offence_of) == 0.0


def test_offence_and_defence_need_each_sides_points():
    with pytest.raises(ValueError):
        playermodel.fit_scoring_ratings(history(), FIRST + timedelta(days=240), SCORING)
