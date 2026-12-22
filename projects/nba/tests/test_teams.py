import pytest

from nbapoly.teams import BY_CODE, BY_ESPN_ID, BY_NICKNAME, TEAMS, from_espn_id, matchup


def test_thirty_teams_each_known_by_one_code_id_and_nickname():
    assert len(TEAMS) == 30
    assert len(BY_CODE) == len(BY_ESPN_ID) == len(BY_NICKNAME) == 30
    assert sorted(BY_ESPN_ID) == list(range(1, 31))
    assert all(len(team.code) == 3 and team.code.islower() for team in TEAMS)
    assert len({team.zh for team in TEAMS}) == 30


@pytest.mark.parametrize(
    "code, espn_abbr, nickname",
    [
        # Where Polymarket's slug code and ESPN's abbreviation differ.
        ("gsw", "GS", "Warriors"),
        ("nyk", "NY", "Knicks"),
        ("sas", "SA", "Spurs"),
        ("nop", "NO", "Pelicans"),
        ("uta", "UTAH", "Jazz"),
        ("was", "WSH", "Wizards"),
    ],
)
def test_polymarket_codes_map_to_espn_s_names(code, espn_abbr, nickname):
    team = BY_CODE[code]
    assert (team.espn_abbr, team.nickname) == (espn_abbr, nickname)
    assert BY_NICKNAME[nickname] is team and BY_ESPN_ID[team.espn_id] is team


def test_espn_ids_arrive_as_text_or_numbers():
    assert from_espn_id("25").code == "okc"
    assert from_espn_id(13).code == "lal"


@pytest.mark.parametrize("value", [None, "", "abc", 0, 31, "112233"])
def test_anything_else_is_not_an_nba_team(value):
    assert from_espn_id(value) is None


def test_matchup_reads_away_at_home_and_survives_an_unknown_code():
    assert matchup("phx", "hou") == "太阳 @ 火箭"
    assert matchup("phx", "xyz") == "太阳 @ XYZ"
