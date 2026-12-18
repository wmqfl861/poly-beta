from datetime import datetime, timezone

import pytest
from fakes import FakeHttp
from samples import (
    CELTICS_PISTONS_FINAL,
    CELTICS_PISTONS_SUMMARY,
    INJURIES,
    MURRAY_TRADE,
    SUNS_ROCKETS_ODDS,
    SUNS_ROCKETS_UPCOMING,
    espn_article,
    espn_event,
    espn_injury,
)

from nbapoly.espn import (
    BASE_URL,
    NEWS_LIMIT,
    EspnClient,
    NewsItem,
    american_to_probability,
    parse_box,
    parse_event,
    parse_injuries,
    parse_news,
    parse_roster,
    parse_scoreboard,
    parse_summary_line,
)


def test_finished_game_gives_final_and_regulation_scores():
    game = parse_event(CELTICS_PISTONS_FINAL)
    assert (game.espn_id, game.away, game.home) == ("401909452", "bos", "det")
    assert game.start == datetime(2026, 12, 6, 0, 30, tzinfo=timezone.utc)
    assert (game.season, game.season_type, game.neutral) == (2027, 2, False)
    assert game.completed and game.status == "STATUS_FINAL"
    assert (game.away_score, game.home_score) == (117, 103)
    assert (game.away_regulation, game.home_regulation) == (117, 103)
    assert game.periods == 4 and game.overtime is False
    assert game.line is None


def test_overtime_game_separates_regulation_from_final():
    event = espn_event(
        "1", "2026-11-03T01:00Z", away_id=13, home_id=25,
        away_periods=[30, 25, 28, 27, 9], home_periods=[27, 28, 30, 25, 13], status="STATUS_FINAL",
    )  # fmt: skip
    game = parse_event(event)
    assert (game.away, game.home) == ("lal", "okc")
    assert (game.away_regulation, game.home_regulation) == (110, 110)
    assert (game.away_score, game.home_score) == (119, 123)
    assert game.periods == 5 and game.overtime is True


def test_upcoming_game_carries_the_sportsbook_line():
    game = parse_event(SUNS_ROCKETS_UPCOMING)
    assert (game.away, game.home, game.completed) == ("phx", "hou", False)
    assert game.home_score is None and game.periods is None and game.overtime is None
    line = game.line
    assert line.provider == "DraftKings"
    assert (line.home_spread, line.total) == (-9.5, 221.5)
    assert (line.home_spread_open, line.total_open) == (-8.5, 220.5)
    # -111 against -108, and -107 against -113, with the book's margin taken out.
    assert line.p_home_cover == pytest.approx(0.5033, abs=1e-4)
    assert line.p_over == pytest.approx(0.4935, abs=1e-4)


def test_line_falls_back_to_the_plain_fields():
    odds = [{"provider": {"name": "ESPN BET"}, "spread": 2.5, "overUnder": 224.5}]
    line = parse_event(espn_event("1", "2026-12-07T00:00Z", 13, 25, odds=odds)).line
    assert (line.provider, line.home_spread, line.total) == ("ESPN BET", 2.5, 224.5)
    assert (line.home_spread_open, line.total_open) == (None, None)
    assert (line.p_home_cover, line.p_over) == (0.5, 0.5)


def test_line_whose_two_sides_disagree_is_not_trusted():
    odds = [
        {
            "provider": {"name": "DraftKings"},
            "pointSpread": {
                "home": {"close": {"line": "-9.5"}},
                "away": {"close": {"line": "+8.5"}},
            },
            "total": {
                "over": {"close": {"line": "o221.5"}},
                "under": {"close": {"line": "u220.5"}},
            },
        }
    ]
    assert parse_event(espn_event("1", "2026-12-07T00:00Z", 21, 10, odds=odds)).line is None


@pytest.mark.parametrize(
    "odds, probability",
    [
        ("-110", 110 / 210),
        (-110, 110 / 210),
        ("+165", 100 / 265),
        ("-197", 197 / 297),
        ("EVEN", 0.5),
    ],
)
def test_american_odds_to_break_even_probability(odds, probability):
    assert american_to_probability(odds) == pytest.approx(probability)


@pytest.mark.parametrize("odds", [None, "", "abc", "50", "-99"])
def test_unreadable_american_odds(odds):
    assert american_to_probability(odds) is None


@pytest.mark.parametrize(
    "change, reason",
    [
        (dict(home_id=111), "not a game between two NBA teams"),
        (dict(home_periods=[28, 31, 23]), "only 3 periods"),
        (dict(home_periods=[28, 31, 23, 21, 9]), "different numbers of periods"),
        (dict(home_periods=[25, 26, 38, 28]), "do not fit together"),
    ],
)
def test_events_that_do_not_add_up_are_rejected(change, reason):
    args = dict(
        away_id=2, home_id=8, away_periods=[25, 26, 38, 28], home_periods=[28, 31, 23, 21],
        status="STATUS_FINAL",
    )  # fmt: skip
    args.update(change)
    with pytest.raises(ValueError, match=reason):
        parse_event(espn_event("1", "2026-12-06T00:30Z", **args))


def test_final_score_must_match_the_period_scores():
    event = espn_event(
        "1", "2026-12-06T00:30Z", away_id=2, home_id=8,
        away_periods=[25, 26, 38, 28], home_periods=[28, 31, 23, 21], status="STATUS_FINAL",
    )  # fmt: skip
    event["competitions"][0]["competitors"][0]["score"] = "104"
    with pytest.raises(ValueError, match="add up to 103, final says 104"):
        parse_event(event)


def test_scoreboard_keeps_good_games_and_explains_the_rest():
    all_star = espn_event("9", "2027-02-15T01:00Z", away_id=111, home_id=112)
    games, skipped = parse_scoreboard(
        {"events": [CELTICS_PISTONS_FINAL, all_star, SUNS_ROCKETS_UPCOMING]}
    )
    assert [g.espn_id for g in games] == ["401909452", "401909460"]
    assert len(skipped) == 1 and skipped[0].startswith("9 ")
    assert parse_scoreboard({}) == ([], [])


def test_summary_gives_the_closing_and_opening_line():
    line = parse_summary_line(CELTICS_PISTONS_SUMMARY)
    # Boston, the away side, closed as a 5.5-point favourite after opening at 1.5.
    assert (line.home_spread, line.home_spread_open) == (5.5, 1.5)
    assert (line.total, line.total_open) == (205.5, 212.5)
    assert parse_summary_line({"pickcenter": []}) is None
    assert parse_summary_line({}) is None


def test_box_score_teams_and_possessions():
    teams, _ = parse_box(CELTICS_PISTONS_SUMMARY)
    celtics, pistons = teams
    assert (celtics.team, celtics.fga, celtics.fta, celtics.oreb, celtics.tov) == (
        "bos",
        84,
        21,
        11,
        17,
    )
    assert (pistons.team, pistons.fgm, pistons.fg3a, pistons.pf) == ("det", 40, 33, 24)
    # 84 shots - 11 offensive rebounds + 17 turnovers + 0.44 * 21 free throws.
    assert celtics.possessions == pytest.approx(99.24)
    assert pistons.possessions == pytest.approx(94.16)


def test_box_score_players_including_those_who_did_not_play():
    _, players = parse_box(CELTICS_PISTONS_SUMMARY)
    tatum, conley, cenac = players
    assert (tatum.name, tatum.team, tatum.starter, tatum.played) == (
        "Jayson Tatum",
        "bos",
        True,
        True,
    )
    assert (tatum.minutes, tatum.points, tatum.fga, tatum.fta, tatum.plus_minus) == (
        37.0,
        27,
        20,
        4,
        10,
    )
    assert (conley.played, conley.reason, conley.minutes) == (False, "COACH'S DECISION", 0.0)
    # Dressed but never came on: ESPN fills the line with dashes.
    assert (cenac.played, cenac.minutes, cenac.points) == (False, 0.0, 0)


def test_missing_box_score_is_an_error():
    with pytest.raises(ValueError, match="expected two team box scores"):
        parse_box({"boxscore": {"teams": []}})
    broken = {"boxscore": {"teams": [{"team": {"id": "2"}, "statistics": []}]}}
    with pytest.raises(ValueError, match="unreadable team box score for bos"):
        parse_box(broken)


def test_client_asks_for_a_day_or_a_month():
    http = FakeHttp(lambda url, params: {"events": [SUNS_ROCKETS_UPCOMING]})
    games, skipped = EspnClient(http).scoreboard("20261206")
    assert [g.home for g in games] == ["hou"] and skipped == []
    EspnClient(http).scoreboard("202612")
    assert http.calls == [
        (
            "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
            {"dates": "20261206", "limit": 500},
        ),
        (
            "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard",
            {"dates": "202612", "limit": 500},
        ),
    ]
    with pytest.raises(ValueError):
        EspnClient(http).scoreboard("20261201-20261207")


def test_client_fetches_a_summary_by_game_id():
    http = FakeHttp(lambda url, params: CELTICS_PISTONS_SUMMARY)
    assert EspnClient(http).summary("401909452") is CELTICS_PISTONS_SUMMARY
    assert http.calls == [
        (
            "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary",
            {"event": "401909452"},
        )
    ]
    assert SUNS_ROCKETS_ODDS[0]["details"] == "HOU -9.5"


# --- injuries -------------------------------------------------------------------


def test_injury_list_is_read_team_by_team():
    injuries, skipped = parse_injuries(INJURIES)
    assert skipped == []
    assert [(i.team, i.name, i.status) for i in injuries] == [
        ("hou", "Tari Eason", "Day-To-Day"),
        ("hou", "Fred VanVleet", "Out"),
        ("phx", "Dejounte Murray", "Out"),
    ]
    eason, vanvleet, murray = injuries
    assert eason.athlete_id == "4433137"  # found in the link to his page
    assert eason.updated == datetime(2026, 12, 5, 23, 10, tzinfo=timezone.utc)
    assert (eason.body_part, eason.detail, eason.return_date) == ("Illness", None, "2026-12-06")
    assert eason.comment.startswith("Eason (illness) is questionable")
    assert not eason.out_for_season
    assert vanvleet.out_for_season and (vanvleet.body_part, vanvleet.detail) == ("Knee", "Surgery")
    assert vanvleet.comment is None
    # "Out" on the list, yet flagged as a game-time decision and questionable in the news.
    assert (eason.game_time, vanvleet.game_time, murray.game_time) == (True, False, True)
    assert murray.comment.startswith("Murray is questionable for Sunday's game")


def test_incomplete_injury_entries_are_skipped_with_a_reason():
    no_id = espn_injury("1", "Nameless Link", "Out")
    no_id["athlete"]["links"] = [{"href": "https://www.espn.com/nba/players"}]
    no_status = espn_injury("2", "No Status", "")
    payload = {
        "injuries": [
            {"id": "10", "displayName": "Houston Rockets", "injuries": [no_id, no_status]},
            # A side that is not an NBA team.
            {
                "id": "99",
                "displayName": "Team World",
                "injuries": [espn_injury("3", "Guest", "Out")],
            },
        ]
    }
    injuries, skipped = parse_injuries(payload)
    assert injuries == []
    assert len(skipped) == 3 and "Houston Rockets / Nameless Link" in skipped[0]
    assert parse_injuries({}) == ([], [])


def test_odd_dates_in_an_injury_entry_are_left_blank_not_guessed():
    entry = espn_injury("4433137", "Tari Eason", "Out", date="soon", return_date="mid-December")
    (injury,), _ = parse_injuries({"injuries": [{"id": "10", "injuries": [entry]}]})
    assert injury.updated is None and injury.return_date is None


def test_an_explicit_athlete_id_is_preferred_over_the_links():
    entry = espn_injury("4433137", "Tari Eason", "Out")
    entry["athlete"]["id"] = 777
    (injury,), _ = parse_injuries({"injuries": [{"id": "10", "injuries": [entry]}]})
    assert injury.athlete_id == "777"


def test_client_asks_for_the_injury_list():
    http = FakeHttp(lambda url, params: INJURIES)
    injuries, skipped = EspnClient(http).injuries()
    assert len(injuries) == 3 and skipped == []
    assert http.calls == [
        ("https://site.api.espn.com/apis/site/v2/sports/basketball/nba/injuries", {})
    ]


# --- news ---------------------------------------------------------------------


def test_news_article_is_read_with_the_teams_and_players_it_is_filed_under():
    items, skipped = parse_news({"articles": [MURRAY_TRADE]})
    assert skipped == []
    assert items == [
        NewsItem(
            id="50670615",
            kind="HeadlineNews",
            headline="Sources: Suns trading Jalen Green to Pelicans for Dejounte Murray",
            published=datetime(2026, 12, 3, 21, 17, 50, tzinfo=timezone.utc),
            description="The Suns are trading Jalen Green to the Pelicans for Dejounte Murray, "
            "a second-round pick and a second-round swap, sources told ESPN.",
            link="https://www.espn.com/nba/story/_/id/50670615/sources-suns-trading-jalen-green",
            teams=("nop", "phx"),
            athletes=(("3907497", "Dejounte Murray"), ("4437244", "Jalen Green")),
        )
    ]


def test_news_filed_under_a_team_outside_the_league_keeps_only_the_nba_teams():
    # A college game at Madison Square Garden: filed under Syracuse (twice) and the Knicks.
    article = espn_article(
        50512345,
        "Syracuse star Kiyan Anthony scores 17 points in Madison Square Garden debut",
        "2026-11-16T13:01:10Z",
        teams=(183, 183, 18),
        athletes=((5041955, "Kiyan Anthony"),),
    )
    (item,), skipped = parse_news({"articles": [article]})
    assert skipped == []
    assert item.teams == ("nyk",)
    assert item.athletes == (("5041955", "Kiyan Anthony"),)
    assert item.description is None and item.link is None


@pytest.mark.parametrize(
    "change, named",
    [
        ({"id": None}, "Curry back at practice"),
        ({"headline": ""}, "50690001"),
        ({"published": "yesterday"}, "Curry back at practice"),
        ({"published": None}, "Curry back at practice"),
    ],
)
def test_incomplete_news_articles_are_skipped_with_a_reason(change, named):
    good = espn_article(
        50690002, "Hawks' Lu Dort exits with shoulder contusion", "2026-12-05T17:23:00Z"
    )
    bad = {**espn_article(50690001, "Curry back at practice", "2026-12-05T13:23:00Z"), **change}
    items, skipped = parse_news({"articles": [bad, good]})
    assert [item.id for item in items] == ["50690002"]
    assert skipped == [f"{named}: incomplete article"]


def test_news_answer_without_articles_is_empty():
    assert parse_news({}) == ([], [])
    assert parse_news({"articles": None}) == ([], [])


def test_client_asks_for_the_leagues_news_or_one_teams():
    http = FakeHttp(lambda url, params: {"articles": [MURRAY_TRADE]})
    client = EspnClient(http)

    items, _ = client.news()
    assert [item.id for item in items] == ["50670615"]
    suns, _ = client.news("phx")
    assert suns == items
    url = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/news"
    assert http.calls == [(url, {"limit": NEWS_LIMIT}), (url, {"limit": NEWS_LIMIT, "team": 21})]

    with pytest.raises(ValueError, match="unknown team code"):
        client.news("sea")
    assert len(http.calls) == 2


def roster_payload(team_id: str = "17") -> dict:
    return {
        "team": {"id": team_id, "abbreviation": "BKN"},
        "athletes": [
            {"id": "4397688", "fullName": "Trey Murphy III", "displayName": "Trey Murphy III"},
            {"id": "4277956", "displayName": "Jordan Poole"},
            {"fullName": "No Id"},
            {"id": "1", "fullName": ""},
            "junk",
        ],
    }


def test_roster_gives_the_team_and_its_players():
    assert parse_roster(roster_payload()) == (
        "bkn",
        {"4397688": "Trey Murphy III", "4277956": "Jordan Poole"},
    )
    assert parse_roster({"team": {"id": "99"}, "athletes": []}) == (None, {})


def test_client_asks_for_a_roster_by_the_team_espn_id():
    http = FakeHttp(lambda url, params: roster_payload())
    players = EspnClient(http).roster("bkn")
    assert http.calls == [(f"{BASE_URL}/teams/17/roster", {})]
    assert players == {"4397688": "Trey Murphy III", "4277956": "Jordan Poole"}
    with pytest.raises(ValueError, match="asked for 'nop'"):
        EspnClient(FakeHttp(lambda url, params: roster_payload())).roster("nop")
    with pytest.raises(ValueError, match="unknown team code"):
        EspnClient(http).roster("xyz")
