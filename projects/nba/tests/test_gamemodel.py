import math
from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
from leagues import closing_of, league

from nbapoly.gamemodel import (
    STATS,
    Closing,
    GameModel,
    GameRow,
    ModelSettings,
    rms,
    run,
)
from nbapoly.historydb import PLAYER_STATS

FAST = ModelSettings(min_fit_games=40)


def test_a_closing_line_in_points_for_each_side():
    line = Closing(home_spread=-5.0, total=220.0)
    assert (line.margin, line.home_points, line.away_points) == (5.0, 112.5, 107.5)


def test_a_game_belongs_to_the_american_day_and_overtime_adds_five_minutes():
    game = GameRow("1", 2017, 2, datetime(2016, 11, 2, 3, 0, tzinfo=timezone.utc), "aaa", "bbb",
                   False, 120, 118, 110, 110, 5)  # fmt: skip
    assert game.day.isoformat() == "2016-11-01"
    assert game.minutes == 53.0


def test_players_never_seen_sit_wholly_on_the_league_average():
    features = GameModel().side_features({"x": 30.0, "y": 18.0}, 2017)
    assert np.allclose(features[: len(STATS)], 0.0)
    assert features[len(STATS)] == 5.0  # five players' worth of minutes, all on the prior


def test_the_model_learns_what_the_line_expects():
    data = league(150)
    closing = closing_of(data)
    late = run(data, closing, FAST)[-100:]
    assert rms(p.margin - closing[p.game.espn_id].margin for p in late) < 0.5
    assert rms(p.total - closing[p.game.espn_id].total for p in late) < 0.6


def test_a_forecast_uses_earlier_days_only():
    data = league(60)
    closing = closing_of(data)
    before = {p.game.espn_id: p for p in run(data, closing, FAST)}

    target = data.games[80]  # a game in the middle; its partner shares the day
    partner = next(g for g in data.games if g.day == target.day and g is not target)
    data.players[target.espn_id] = [
        (team, athlete, stats * np.where(np.array(PLAYER_STATS) == "minutes", 1.0, 3.0))
        for team, athlete, stats in data.players[target.espn_id]
    ]
    closing[target.espn_id] = Closing(-30.0, 300.0)
    data.games[80] = replace(target, home_score=150, away_score=90)
    after = {p.game.espn_id: p for p in run(data, closing, FAST)}

    for game in data.games:
        if game.day <= target.day:
            assert after[game.espn_id] == replace(before[game.espn_id], game=game), game
    assert after[partner.espn_id] == before[partner.espn_id]
    later = [g for g in data.games if g.day > target.day]
    assert any(after[g.espn_id].total != before[g.espn_id].total for g in later)


def test_the_run_stops_at_the_given_day():
    data = league(30)
    end = data.games[19].day
    predictions = run(data, closing_of(data), FAST, until=end)
    assert predictions and max(p.game.day for p in predictions) == end


def test_a_box_score_with_a_stat_missing_is_left_out_of_what_players_have_shown():
    data = league(40)
    first = data.games[0].espn_id
    team, athlete, stats = data.players[first][0]
    broken = stats.copy()
    broken[PLAYER_STATS.index("pts")] = math.nan
    data.players[first][0] = (team, athlete, broken)
    predictions = run(data, closing_of(data), FAST)
    assert all(math.isfinite(p.home_points) and math.isfinite(p.away_points) for p in predictions)


def _empty_box(data, game):
    """What ESPN shows for some old games: everyone listed, nobody with a minute."""
    data.players[game.espn_id] = [
        (team, athlete, np.zeros_like(stats)) for team, athlete, stats in data.players[game.espn_id]
    ]
    data.possessions[game.espn_id] = 0.0


def test_a_game_without_a_box_score_teaches_the_weights_and_the_teams_nothing():
    from nbapoly.gamemodel import lineup_known

    data = league(80)
    blank = data.games[90]
    _empty_box(data, blank)
    assert not lineup_known(data, blank) and lineup_known(data, data.games[89])
    closing = closing_of(data)
    before = {p.game.espn_id: p for p in run(data, closing, FAST)}
    assert not before[blank.espn_id].lineup_known
    assert all(p.lineup_known for gid, p in before.items() if gid != blank.espn_id)

    closing[blank.espn_id] = Closing(-40.0, 300.0)  # whatever its line said, nothing moves
    after = {p.game.espn_id: p for p in run(data, closing, FAST)}
    assert after == before


def test_a_home_game_away_from_the_teams_usual_venue_is_neutral():
    from nbapoly.gamemodel import _away_from_home, _usual_venues

    rows = [(2020, "lal", "1")] * 30 + [(2020, "lal", "4066")] * 8 + [(2020, "mia", "2")] * 33
    usual = _usual_venues(rows)
    assert usual == {(2020, "lal"): "1", (2020, "mia"): "2"}
    assert _away_from_home(usual, 2020, "lal", "4066")  # the 2020 bubble
    assert not _away_from_home(usual, 2020, "lal", "1")
    assert not _away_from_home(usual, 2020, "lal", None)  # no venue on record: as ESPN says
