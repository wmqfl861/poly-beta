from nbapoly.stints import (
    SUBSTITUTION,
    Stint,
    game_stints,
    pair_half_substitutions,
    period_starters,
)

HOME = ["h1", "h2", "h3", "h4", "h5", "h6", "h7"]
AWAY = ["a1", "a2", "a3", "a4", "a5", "a6"]
TEAM_OF = {**{a: "hom" for a in HOME}, **{a: "awy" for a in AWAY}}
STARTERS = {"hom": HOME[:5], "awy": AWAY[:5]}


def play(period, clock, athletes, home, away, kind=0, text=""):
    """One play in ``PLAY_FIELDS`` order: period, seconds left, who, and the score after it."""
    return [0, period, clock, "", kind, False, False, 0, False, home, away, athletes, 0, 0, text]


def sub(period, clock, coming, going, home, away):
    return play(period, clock, [coming, going], home, away, SUBSTITUTION, f"{coming} enters")


def everyone(period, clock, players, home, away):
    """A play naming each of ``players`` once (a shot, a rebound...), the score unchanged."""
    return [play(period, clock, [a], home, away) for a in players]


def test_a_substitution_closes_a_stint_and_the_points_go_where_they_were_scored():
    plays = [
        play(1, 700, ["h1"], 2, 0),
        sub(1, 600, "h6", "h5", 2, 0),
        play(1, 500, ["a1"], 2, 3),
        play(1, 0, [], 2, 3),
        *everyone(2, 715, ["h1", "h2", "h3", "h4", "h6", "a1", "a2", "a3", "a4", "a5"], 2, 3),
        play(2, 300, ["h2"], 4, 3),
    ]
    found = game_stints("g", plays, TEAM_OF, STARTERS, "hom", "awy")
    assert found.problems == ()
    first, second, third = found.stints
    assert first == Stint(tuple(HOME[:5]), tuple(AWAY[:5]), 120.0, 2, 0)
    assert second == Stint(("h1", "h2", "h3", "h4", "h6"), tuple(AWAY[:5]), 600.0, 0, 3)
    # The second period starts with those seen first in it, h6 among them.
    assert third == Stint(("h1", "h2", "h3", "h4", "h6"), tuple(AWAY[:5]), 720.0, 2, 0)


def test_a_player_silent_for_a_whole_period_is_taken_from_the_five_before():
    plays = [
        play(1, 100, ["h1"], 0, 0),
        play(1, 0, [], 0, 0),
        # h5 does nothing in the second period: four are seen, h5 is the one left over.
        *everyone(2, 700, ["h1", "h2", "h3", "h4", "a1", "a2", "a3", "a4", "a5"], 0, 0),
    ]
    found = game_stints("g", plays, TEAM_OF, STARTERS, "hom", "awy")
    assert found.problems == ()
    assert found.stints[-1].home == tuple(HOME[:5])


def test_a_substitution_of_someone_not_on_the_floor_stops_the_period():
    plays = [sub(1, 600, "h6", "h7", 0, 0), play(1, 300, ["h1"], 2, 0)]
    found = game_stints("g", plays, TEAM_OF, STARTERS, "hom", "awy")
    assert found.problems == ("第 1 节有一次换人对不上场上的人",)
    assert [s.seconds for s in found.stints] == [120.0]


def test_a_period_whose_five_cannot_be_made_out_is_a_problem():
    plays = [*everyone(2, 700, ["h1", "h2", "h3", "a1", "a2", "a3", "a4", "a5"], 0, 0)]
    found = game_stints("g", plays, TEAM_OF, STARTERS, "hom", "awy")
    assert found.stints == ()
    assert found.problems == ("第 2 节开局阵容认不出（hom 3 人）",)


def test_technical_fouls_do_not_put_a_player_on_the_floor():
    plays = [
        play(2, 710, ["h7"], 0, 0, text="h7 technical foul"),
        *everyone(2, 700, ["h1", "h2", "h3", "h4", "h5"], 0, 0),
    ]
    assert period_starters(plays, TEAM_OF, "hom") == HOME[:5]


def test_half_substitutions_are_put_back_together():
    plays = [
        play(1, 400, ["h6"], 0, 0, SUBSTITUTION, "h6 enters the game for "),
        play(1, 400, ["h5"], 0, 0, SUBSTITUTION, "enters the game for h5"),
    ]
    (merged,) = pair_half_substitutions(plays, TEAM_OF)
    assert merged[11] == ["h6", "h5"]
    found = game_stints("g", plays, TEAM_OF, STARTERS, "hom", "awy")
    assert found.problems == ()
    assert found.stints[-1].home == ("h1", "h2", "h3", "h4", "h6")
