import math
from dataclasses import replace

import pytest
from boxes import EXACT, season_boxes
from games import played, upcoming

from nbapoly.backtest import OVERTIME_POINTS, Record, run_backtest
from nbapoly.espn import BookLine
from nbapoly.players import MARGIN_PER_QUALITY, Rotations
from nbapoly.ratings import RatingSettings

#: Ratings that barely learn: every game is forecast 111 to 109, home side first.
FLAT = RatingSettings(k=1e-9, league_k=0.0, home_edge=2.0, league_start=110.0)
MODEL_MARGIN = 2.0
MODEL_TOTAL = 220.0 + OVERTIME_POINTS


def line(spread, total, spread_open=None, total_open=None) -> BookLine:
    return BookLine("DraftKings", spread, total, spread_open, total_open)


#: (away points, home points, closing and opening line). Margins: +10, -10, +4, +3.
SEASON = [
    played(0, "lal", "okc", 105, 115, line=line(-6.0, 222.0, -4.0, 224.0)),
    played(1, "bos", "lal", 110, 100, line=line(3.0, 215.0, 1.0, 218.0)),
    played(2, "okc", "bos", 108, 112, line=line(-2.0, 221.5, -1.0, 221.0)),
    played(3, "lal", "bos", 105, 108, line=line(-3.5, 215.0, -3.0, 213.0)),
]
MARGINS = [10.0, -10.0, 4.0, 3.0]
TOTALS = [220.0, 210.0, 220.0, 213.0]
CLOSING_MARGINS = [6.0, -3.0, 2.0, 3.5]
CLOSING_TOTALS = [222.0, 215.0, 221.5, 215.0]
OPENING_MARGINS = [4.0, -1.0, 1.0, 3.0]
OPENING_TOTALS = [224.0, 218.0, 221.0, 213.0]


def rms(values):
    return math.sqrt(sum(v * v for v in values) / len(values))


def mean(values):
    return sum(values) / len(values)


def slope(outcome, model, reference):
    """Least squares through the origin of (outcome - reference) on (model - reference)."""
    xs = [m - r for m, r in zip(model, reference)]
    ys = [o - r for o, r in zip(outcome, reference)]
    value = sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)
    spread = sum((y - value * x) ** 2 for x, y in zip(xs, ys)) / (len(xs) - 1)
    return value, math.sqrt(spread / sum(x * x for x in xs))


@pytest.fixture(scope="module")
def result():
    return run_backtest(SEASON, FLAT, warmup=0)


def test_forecasts_are_scored_against_final_scores(result):
    model = result.model
    misses = [m - MODEL_MARGIN for m in MARGINS]
    assert model.games == 4
    assert model.margin_rmse == pytest.approx(rms(misses), abs=1e-6)
    assert model.margin_mae == pytest.approx(mean([abs(m) for m in misses]), abs=1e-6)
    assert model.margin_bias == pytest.approx(mean(misses), abs=1e-6)
    # The model forecasts regulation; a game's total also gets the average overtime points.
    total_misses = [t - MODEL_TOTAL for t in TOTALS]
    assert model.total_rmse == pytest.approx(rms(total_misses), abs=1e-6)
    assert model.total_bias == pytest.approx(mean(total_misses), abs=1e-6)


def test_the_lines_are_scored_on_the_same_games(result):
    assert result.season == 2027 and result.warmup == 0
    closing, opening = result.closing, result.opening
    assert closing.games == opening.games == 4
    assert closing.margin_rmse == pytest.approx(
        rms([m - c for m, c in zip(MARGINS, CLOSING_MARGINS)])
    )
    assert closing.total_mae == pytest.approx(
        mean([abs(t - c) for t, c in zip(TOTALS, CLOSING_TOTALS)])
    )
    assert opening.margin_rmse == pytest.approx(
        rms([m - o for m, o in zip(MARGINS, OPENING_MARGINS)])
    )
    assert opening.total_bias == pytest.approx(
        mean([t - o for t, o in zip(TOTALS, OPENING_TOTALS)])
    )


def test_slope_says_how_much_of_the_disagreement_showed_up(result):
    value, error = slope(MARGINS, [MODEL_MARGIN] * 4, CLOSING_MARGINS)
    assert result.margin_vs_closing.value == pytest.approx(value, abs=1e-6)
    assert result.margin_vs_closing.error == pytest.approx(error, abs=1e-6)
    assert result.margin_vs_closing.games == 4
    value, error = slope(TOTALS, [MODEL_TOTAL] * 4, OPENING_TOTALS)
    assert result.total_vs_opening.value == pytest.approx(value, abs=1e-6)
    assert result.total_vs_opening.error == pytest.approx(error, abs=1e-6)
    # How far the line itself went toward the model between open and close.
    value, _ = slope(CLOSING_MARGINS, [MODEL_MARGIN] * 4, OPENING_MARGINS)
    assert result.margin_move.value == pytest.approx(value, abs=1e-6)


def test_a_model_that_is_always_right_where_it_differs_scores_one():
    # Every game lands exactly on the flat forecast: home by 2.
    games = [
        played(i, "lal", "okc", 108, 110, line=line(spread, 220.0))
        for i, spread in enumerate([-5.0, 1.0, -3.5, 4.0])
    ]
    result = run_backtest(games, FLAT, warmup=0)
    assert result.margin_vs_closing.value == pytest.approx(1.0, abs=1e-6)
    assert result.margin_vs_closing.error == pytest.approx(0.0, abs=1e-6)
    assert result.opening is None and result.spread_record is None


def test_betting_the_model_s_side_of_the_opening_line(result):
    # Spread: against +10 with the line at 4 (lost), against -10 at -1 (lost),
    # with +4 at 1 (won), against +3 at 3 (push).
    assert result.spread_record == Record(wins=1, losses=2, pushes=1)
    # Totals: under 224 (won), over 218 and over 221 (lost), over 213 (push).
    assert result.total_record == Record(wins=1, losses=2, pushes=1)
    assert result.spread_record.rate == pytest.approx(1 / 3)
    assert Record(0, 0, 3).rate is None


def test_warmup_leaves_out_the_first_games_of_the_compared_season(result):
    later = run_backtest(SEASON, FLAT, warmup=2)
    assert later.model.games == later.closing.games == 2
    assert later.closing.margin_rmse == pytest.approx(rms([4.0 - 2.0, 3.0 - 3.5]))
    # The per-season table still covers every game.
    assert later.by_season[2027].games == result.by_season[2027].games == 4
    with pytest.raises(ValueError):
        run_backtest(SEASON, FLAT, warmup=-1)


def test_compared_season_defaults_to_the_latest_one_with_lines():
    older = [played(i, "lal", "okc", 100, 104, season=2026) for i in range(3)]
    newest_without_lines = [played(9, "lal", "okc", 100, 104, season=2028)]
    result = run_backtest(older + SEASON + newest_without_lines, FLAT, warmup=0)
    assert list(result.by_season) == [2026, 2027, 2028]
    assert result.by_season[2026].games == 3
    assert result.season == 2027 and result.model.games == 4
    assert run_backtest(older + SEASON, FLAT, season=2026, warmup=0).model is None


def test_without_any_line_only_the_model_is_reported():
    games = [played(i, "lal", "okc", 100, 104) for i in range(3)] + [upcoming(7, "lal", "okc")]
    result = run_backtest(games, FLAT)
    assert result.by_season[2027].games == 3
    assert result.season is None
    assert result.model is None and result.closing is None and result.margin_vs_closing is None


def test_games_missing_half_a_line_are_left_out_of_the_comparison():
    games = SEASON + [played(4, "lal", "okc", 100, 104, line=line(-3.5, None))]
    result = run_backtest(games, FLAT, warmup=0)
    assert result.by_season[2027].games == 5
    assert result.closing.games == result.model.games == 4


def test_overtime_counts_in_the_result_but_not_in_what_is_learned():
    # Level at 108 after four quarters, 121-117 after overtime.
    game = played(0, "lal", "okc", 108, 108, overtime=(9, 13), line=line(-1.5, 219.5))
    result = run_backtest([game], FLAT, warmup=0)
    assert result.closing.margin_bias == pytest.approx(4.0 - 1.5)
    assert result.closing.total_bias == pytest.approx(238.0 - 219.5)
    assert result.model.total_bias == pytest.approx(238.0 - MODEL_TOTAL)
    assert result.margin_vs_closing is None  # one game is not enough for a slope


# --- line-ups ----------------------------------------------------------------------


#: What the made-up sportsbook does with a line-up: points of spread per point of
#: quality, points of total per point of scoring, and how much of it the opener has.
PER_QUALITY, PER_SCORING, IN_OPENER = 0.5, 0.2, 0.25


def lineup_season():
    """A season whose lines are the flat model's forecast plus the line-up, and its shifts."""
    results, boxes = season_boxes()
    rotations = Rotations(EXACT)
    games, quality, scoring = [], [], []
    for number, away, home, away_points, home_points in results:
        lines = boxes[str(1000 + number)]
        shift_home, shift_away = (
            rotations.shift(team, [p.athlete_id for p in lines if p.team == team])
            for team in (home, away)
        )
        q = shift_home.quality - shift_away.quality
        s = shift_home.scoring + shift_away.scoring
        book = line(
            -(MODEL_MARGIN + PER_QUALITY * q),
            MODEL_TOTAL + PER_SCORING * s + 3.0,
            -(MODEL_MARGIN + IN_OPENER * PER_QUALITY * q),
            MODEL_TOTAL + IN_OPENER * PER_SCORING * s + 3.0,
        )
        game = played(number, away, home, away_points, home_points, line=book)
        rotations.update_game(game, lines)
        games.append(game)
        quality.append(q)
        scoring.append(s)
    return games, boxes, quality, scoring


@pytest.fixture(scope="module")
def lineups():
    games, boxes, quality, scoring = lineup_season()
    result = run_backtest(games, FLAT, warmup=0, boxes=boxes, player_settings=EXACT)
    return result, quality, scoring


def test_line_up_check_recovers_what_the_line_does_with_a_line_up(lineups):
    result, quality, scoring = lineups
    check = result.players
    assert check.games == len(quality) == 18
    assert any(q > 5 for q in quality) and any(q < -5 for q in quality)
    assert check.margin_per_quality.value == pytest.approx(PER_QUALITY)
    assert check.margin_per_quality.error == pytest.approx(0.0, abs=1e-9)
    # The total's line sits three points off the model whatever the line-up: taken out.
    assert check.total_per_scoring.value == pytest.approx(PER_SCORING)


def test_line_up_check_measures_the_gap_before_and_after(lineups):
    result, quality, _ = lineups
    before, after = result.players.margin_gap
    assert before == pytest.approx(rms([PER_QUALITY * q for q in quality]))
    assert after == pytest.approx(rms([(PER_QUALITY - MARGIN_PER_QUALITY) * q for q in quality]))
    assert after < before
    total_before, total_after = result.players.total_gap
    _, _, _, scoring = lineup_season()
    assert total_before == pytest.approx(rms([3.0 + PER_SCORING * s for s in scoring]))
    assert total_after != pytest.approx(total_before)


def test_line_up_check_scores_the_adjusted_model(lineups):
    result, quality, _ = lineups
    check = result.players
    games, *_ = lineup_season()
    moves = [MARGIN_PER_QUALITY * q for q in quality]
    misses = [g.home_score - g.away_score - MODEL_MARGIN for g in games]
    assert check.accuracy.games == 18
    assert check.accuracy.margin_rmse == pytest.approx(
        rms([miss - move for miss, move in zip(misses, moves)])
    )
    # How much of each adjustment the results bore out, as a slope through the origin.
    borne_out = sum(x * y for x, y in zip(moves, misses)) / sum(x * x for x in moves)
    assert check.margin_in_results.value == pytest.approx(borne_out)
    assert check.margin_vs_closing is not None and check.total_vs_closing is not None


def test_line_up_check_says_how_much_was_news_after_the_opener(lineups):
    result, _, _ = lineups
    check = result.players
    # The opener had a quarter of the line's move; the rest came by the close.
    arrived = (1 - IN_OPENER) * PER_QUALITY / MARGIN_PER_QUALITY
    assert check.margin_news.value == pytest.approx(arrived)
    assert check.margin_vs_opening is not None and check.total_vs_opening is not None
    assert check.total_news is not None


def test_no_box_scores_no_line_up_check():
    games, boxes, _, _ = lineup_season()
    assert run_backtest(games, FLAT, warmup=0).players is None
    assert run_backtest(games, FLAT, warmup=0, boxes={}).players is None
    # Box scores for two of the compared games only: too few to say anything.
    few = {id_: boxes[id_] for id_ in ("1000", "1001")}
    assert run_backtest(games, FLAT, warmup=0, boxes=few).players is None


def test_line_up_check_without_opening_lines_leaves_those_parts_out():
    games, boxes, _, _ = lineup_season()
    closing_only = [
        replace(g, line=BookLine("DraftKings", g.line.home_spread, g.line.total)) for g in games
    ]
    check = run_backtest(closing_only, FLAT, warmup=0, boxes=boxes, player_settings=EXACT).players
    assert check.margin_per_quality.value == pytest.approx(PER_QUALITY)
    assert (check.margin_news, check.total_news, check.margin_vs_opening) == (None, None, None)


def test_line_ups_are_judged_only_on_what_was_known_before_each_game():
    games, boxes, quality, _ = lineup_season()
    # The Rockets' scorer sits out game 6 for the first time. That game carries the shift,
    # no earlier one does, and it is measured against the line-up they had used until then.
    assert quality[:6] == [0.0] * 6
    assert (games[6].away, games[6].home) == ("phx", "hou")
    assert "hou1" not in {player.athlete_id for player in boxes["1006"]}
    assert quality[6] == pytest.approx(-11.25)
    # Two games later they are away, still without him: the same loss, on the other side,
    # a little smaller because one game without him is already part of their usual line-up.
    assert games[8].away == "hou"
    assert 0 < quality[8] < 11.25
