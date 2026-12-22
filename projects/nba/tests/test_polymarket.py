from datetime import datetime, timedelta, timezone

import pytest

from nbapoly import NO_FEE, SPORTS, UnsupportedMarket, parse_market, parse_markets


def test_spread_where_the_away_team_gives_the_points(spread_away):
    market = parse_market(spread_away)

    assert market.kind == "spread"
    assert market.slug == "nba-lal-okc-2026-12-06-spread-away-2pt5"
    assert market.question == "Spread: Lakers (-2.5)"
    assert (market.game.slug, market.game.away, market.game.home, market.game.date) == (
        "nba-lal-okc-2026-12-06",
        "lal",
        "okc",
        "2026-12-06",
    )
    lakers, thunder = market.outcomes
    assert (lakers.token_id, lakers.name, lakers.team, lakers.line) == (
        "1001",
        "Lakers",
        "away",
        -2.5,
    )
    assert (thunder.token_id, thunder.name, thunder.team, thunder.line) == (
        "1002",
        "Thunder",
        "home",
        2.5,
    )
    assert lakers.direction is None and thunder.direction is None
    assert (lakers.label, thunder.label) == ("Lakers -2.5", "Thunder +2.5")


def test_spread_where_the_home_team_gives_the_points(spread_home):
    market = parse_market(spread_home)

    assert (market.game.away, market.game.home) == ("sas", "mem")
    grizzlies, spurs = market.outcomes
    assert (grizzlies.name, grizzlies.team, grizzlies.line) == ("Grizzlies", "home", -20.5)
    assert (spurs.name, spurs.team, spurs.line) == ("Spurs", "away", 20.5)
    assert (grizzlies.label, spurs.label) == ("Grizzlies -20.5", "Spurs +20.5")


def test_game_total(total):
    market = parse_market(total)

    assert market.kind == "total"
    assert market.game.slug == "nba-phx-hou-2026-12-06"
    over, under = market.outcomes
    assert (over.token_id, over.direction, over.line, over.team) == ("3001", "over", 220.5, None)
    assert (under.token_id, under.direction, under.line, under.team) == (
        "3002",
        "under",
        220.5,
        None,
    )
    assert (over.label, under.label) == ("全场大 220.5", "全场小 220.5")


def test_team_total_of_the_away_team(team_total_away):
    market = parse_market(team_total_away)

    assert market.kind == "team_total"
    assert market.game.slug == "nba-mem-por-2026-12-05"
    over, under = market.outcomes
    assert (over.team, over.direction, over.line) == ("away", "over", 109.5)
    assert (under.team, under.direction, under.line) == ("away", "under", 109.5)
    assert (over.label, under.label) == ("Grizzlies 大 109.5", "Grizzlies 小 109.5")


def test_team_total_of_the_home_team(team_total_home):
    over, under = parse_market(team_total_home).outcomes
    assert (over.team, under.team) == ("home", "home")
    assert over.label == "Trail Blazers 大 114.5"


def test_trading_terms_are_read_from_the_market(spread_away):
    market = parse_market(spread_away)
    assert market.fees == SPORTS
    assert market.accepting_orders is True
    assert market.min_shares == 5.0
    assert market.start == datetime(2026, 12, 7, 0, 0, tzinfo=timezone.utc)
    assert market.start.utcoffset() == timedelta(0)


@pytest.mark.parametrize(
    "stated, tick",
    [
        (0.01, 0.01),
        (0.001, 0.001),
        ("0.001", 0.001),
        (None, 0.01),
        ("?", 0.01),
        (0, 0.01),
        (5, 0.01),
    ],
)
def test_price_step_comes_from_the_market_with_whole_cents_as_fallback(spread_away, stated, tick):
    spread_away["orderPriceMinTickSize"] = stated
    assert parse_market(spread_away).tick == tick


def test_market_without_fees_or_paused(spread_away):
    spread_away["feesEnabled"] = False
    spread_away["acceptingOrders"] = False
    market = parse_market(spread_away)
    assert market.fees == NO_FEE
    assert market.accepting_orders is False


@pytest.mark.parametrize("value", [None, "", "not a time", "2026-12-07 00:00:00"])
def test_missing_or_ambiguous_start_time_is_left_empty(spread_away, value):
    # A time without a UTC offset could be hours off, so it is not trusted.
    spread_away["gameStartTime"] = value
    assert parse_market(spread_away).start is None


def test_list_fields_may_arrive_as_real_lists(total):
    total["outcomes"] = ["Over", "Under"]
    total["clobTokenIds"] = ["3001", "3002"]
    over, under = parse_market(total).outcomes
    assert (over.token_id, under.token_id) == ("3001", "3002")


def test_under_listed_first_is_still_read_correctly(total):
    total["outcomes"] = '["Under", "Over"]'
    first, second = parse_market(total).outcomes
    assert (first.token_id, first.direction) == ("3001", "under")
    assert (second.token_id, second.direction) == ("3002", "over")


def test_spread_without_a_handicap_in_the_question_uses_the_negative_line(spread_away):
    spread_away["question"] = "Lakers vs. Thunder: Spread"
    lakers, thunder = parse_market(spread_away).outcomes
    assert (lakers.line, thunder.line) == (-2.5, 2.5)


def test_question_decides_the_sign_when_the_first_outcome_gets_points(spread_away):
    spread_away["question"] = "Spread: Lakers (+2.5)"
    spread_away["line"] = 2.5
    lakers, thunder = parse_market(spread_away).outcomes
    assert (lakers.line, thunder.line) == (2.5, -2.5)
    assert (lakers.label, thunder.label) == ("Lakers +2.5", "Thunder -2.5")


@pytest.mark.parametrize("market_type", ["moneyline", "points", "first_half_spreads", None])
def test_other_market_types_are_unsupported(spread_away, market_type):
    spread_away["sportsMarketType"] = market_type
    with pytest.raises(UnsupportedMarket, match="unsupported market type"):
        parse_market(spread_away)


@pytest.mark.parametrize(
    "slug",
    [
        "nfl-kc-buf-2026-12-06-total-45pt5",
        "nba-finals-winner-2027",
        "",
    ],
)
def test_slug_that_is_not_an_nba_game_is_unsupported(total, slug):
    total["slug"] = slug
    with pytest.raises(UnsupportedMarket, match="not an NBA game market slug"):
        parse_market(total)


def test_line_that_disagrees_with_the_slug_is_unsupported(total, spread_away, team_total_away):
    total["line"] = 221.5
    spread_away["line"] = -3.5
    spread_away["question"] = "Spread: Lakers (-3.5)"
    team_total_away["line"] = 110.5
    for raw in (total, spread_away, team_total_away):
        with pytest.raises(UnsupportedMarket, match="does not match the slug"):
            parse_market(raw)


def test_question_that_disagrees_with_the_line_is_unsupported(spread_away):
    spread_away["question"] = "Spread: Lakers (-3.5)"
    with pytest.raises(UnsupportedMarket, match="question handicap disagrees"):
        parse_market(spread_away)


def test_spread_with_no_way_to_tell_the_favourite_is_unsupported(spread_away):
    spread_away["question"] = "Lakers vs. Thunder: Spread"
    spread_away["line"] = 2.5
    with pytest.raises(UnsupportedMarket, match="cannot tell which side gives the points"):
        parse_market(spread_away)


@pytest.mark.parametrize("line", [220, 220.0, 220.25])
def test_line_that_is_not_a_half_point_is_unsupported(total, line):
    # A whole-number line can push, and this tool has no rule for pricing that.
    total["line"] = line
    with pytest.raises(UnsupportedMarket, match="not a half-point line"):
        parse_market(total)


def test_missing_line_is_unsupported(total):
    del total["line"]
    with pytest.raises(UnsupportedMarket, match="no line"):
        parse_market(total)


@pytest.mark.parametrize(
    "outcomes, tokens",
    [
        ('["Yes", "No"]', '["3001", "3002"]'),
        ('["Over", "Over"]', '["3001", "3002"]'),
    ],
)
def test_total_whose_outcomes_are_not_over_and_under_is_unsupported(total, outcomes, tokens):
    total["outcomes"] = outcomes
    total["clobTokenIds"] = tokens
    with pytest.raises(UnsupportedMarket, match="not Over and Under"):
        parse_market(total)


@pytest.mark.parametrize(
    "outcomes, tokens",
    [
        ('["Over", "Under", "Push"]', '["3001", "3002", "3003"]'),
        ('["Over", "Under"]', '["3001"]'),
        ("not json", '["3001", "3002"]'),
        (None, None),
    ],
)
def test_market_without_exactly_two_outcomes_and_tokens_is_unsupported(total, outcomes, tokens):
    total["outcomes"] = outcomes
    total["clobTokenIds"] = tokens
    with pytest.raises(UnsupportedMarket, match="expected two outcomes"):
        parse_market(total)


def test_team_total_for_a_team_not_in_the_game_is_unsupported(team_total_away):
    team_total_away["slug"] = "nba-mem-por-2026-12-05-team-total-lal-109pt5"
    with pytest.raises(UnsupportedMarket, match="is not in the game slug"):
        parse_market(team_total_away)


def test_slug_shape_must_match_the_market_type(total, spread_away, team_total_away):
    spread_away["slug"] = "nba-lal-okc-2026-12-06-spread-2pt5"
    with pytest.raises(UnsupportedMarket, match="spread slug not recognised"):
        parse_market(spread_away)
    team_total_away["slug"] = "nba-mem-por-2026-12-05-total-109pt5"
    with pytest.raises(UnsupportedMarket, match="team-total slug not recognised"):
        parse_market(team_total_away)
    # A team total mislabelled as a game total must not be priced as one.
    total["slug"] = "nba-phx-hou-2026-12-06-team-total-phx-220pt5"
    with pytest.raises(UnsupportedMarket, match="total slug not recognised"):
        parse_market(total)


def test_parse_markets_keeps_the_supported_and_explains_the_rest(
    spread_away, spread_home, total, team_total_away, team_total_home
):
    moneyline = dict(spread_away, slug="nba-lal-okc-2026-12-06", sportsMarketType="moneyline")
    broken = dict(total, line=221.5)

    markets, skipped = parse_markets(
        [spread_away, moneyline, spread_home, total, broken, team_total_away, team_total_home]
    )

    assert [m.kind for m in markets] == ["spread", "spread", "total", "team_total", "team_total"]
    assert len(skipped) == 2
    assert "unsupported market type 'moneyline'" in skipped[0]
    assert "does not match the slug" in skipped[1]
