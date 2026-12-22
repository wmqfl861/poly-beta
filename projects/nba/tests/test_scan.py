from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest
from boxes import SCORER_QUALITY, SCORER_SCORING, says_swing, settled
from ladder import ladder

from nbapoly import Level, OrderBook, ScoreModel, Settings, Snapshot, parse_market, simulate
from nbapoly.espn import BookLine, EspnGame, Injury
from nbapoly.players import MARGIN_PER_QUALITY, Absence
from nbapoly.pricing import evaluate_market
from nbapoly.scan import (
    MAX_MARGIN_GAP,
    PENDING_MARGIN,
    PENDING_TOTAL,
    UNCHECKED,
    GameScan,
    central_mids,
    fit_to_market,
    fit_to_prices,
    market_gap,
    price_gap,
    scan,
    swing_text,
)
from nbapoly.scoredist import implied_by_lines

T0 = datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc)
TIP = datetime(2026, 12, 6, 20, 30, tzinfo=timezone.utc)
GAME = "nba-phx-hou-2026-12-06"

#: What the sportsbook says about Suns at Rockets: Rockets by 9.5, 221.5 points.
LINE = BookLine("DraftKings", -9.5, 221.5)
ANCHOR = implied_by_lines(LINE.home_spread, LINE.total)

SPREADS = (-19.5, -13.5, -11.5, -10.5, -9.5, -8.5, -7.5, -5.5)
TOTALS = (211.5, 216.5, 219.5, 221.5, 223.5, 226.5, 231.5)

#: Fewer simulated games than the default keep the tests quick; the anchors
#: are still fitted on 100,000.
SIMULATIONS = 100_000


def sportsbook_game(line: BookLine | None = LINE, *, start: datetime = TIP) -> EspnGame:
    return EspnGame(
        espn_id="401909460",
        start=start,
        season=2027,
        season_type=2,
        home="hou",
        away="phx",
        neutral=False,
        status="STATUS_SCHEDULED",
        completed=False,
        line=line,
    )


def snapshot_of(markets: list[dict], books: dict[str, OrderBook]) -> Snapshot:
    return Snapshot(taken_at=T0, markets=[parse_market(raw) for raw in markets], books=books)


def suns_rockets(*, margin_shift: float = 0.0, total_shift: float = 0.0, **options):
    """A ladder priced consistently with the sportsbook line, or a set distance from it."""
    return ladder(
        "phx",
        "hou",
        "2026-12-06",
        TIP,
        mu_home=ANCHOR.mu_home + (total_shift + margin_shift) / 2,
        mu_away=ANCHOR.mu_away + (total_shift - margin_shift) / 2,
        home_spreads=SPREADS,
        totals=TOTALS,
        **options,
    )


@pytest.fixture(scope="module")
def consistent():
    return suns_rockets(team_totals=(("hou", 115.5), ("phx", 105.5)))


def test_game_is_anchored_on_the_sportsbook_line(consistent):
    markets, books = consistent
    result = scan(snapshot_of(markets, books), [sportsbook_game()], simulations=SIMULATIONS)

    assert result.taken_at == T0
    (game,) = result.games
    assert (game.game.slug, game.start, game.line) == (GAME, TIP, LINE)
    assert game.model == ANCHOR
    # Rockets by 9.5 with 221.5 points: about 115.5 to 106.
    assert game.model.mu_home - game.model.mu_away == pytest.approx(9.6, abs=0.3)
    assert game.model.mu_home + game.model.mu_away == pytest.approx(220.4, abs=0.5)
    # Two outcomes for each of the 17 markets, team totals included.
    assert len(game.recommendations) == 2 * len(markets) == 34
    assert game.note is None


def test_ladder_that_agrees_with_the_sportsbook_shows_no_gap_and_no_bets(consistent):
    markets, books = consistent
    result = scan(snapshot_of(markets, books), [sportsbook_game()], simulations=SIMULATIONS)
    (game,) = result.games
    assert game.margin_gap == pytest.approx(0.0, abs=0.1)
    assert game.total_gap == pytest.approx(0.0, abs=0.1)
    assert not game.disputed
    assert result.bets == []
    # Fairly priced outcomes cost their fair value plus half the spread and the fee.
    assert all(-0.03 < rec.raw_edge < 0.0 for rec in result.recommendations)


def test_one_line_out_of_step_with_the_rest_is_a_bet(consistent):
    markets, books = consistent
    cheap = f"{GAME}-spread-home-19pt5:0"
    assert books[cheap].mid == pytest.approx(0.226, abs=0.01)  # what the ladder says it is worth
    books = {**books, cheap: OrderBook(bids=[Level(0.12, 900)], asks=[Level(0.13, 900)])}

    result = scan(snapshot_of(markets, books), [sportsbook_game()], simulations=SIMULATIONS)
    (bet,) = result.bets
    assert (bet.quote.game, bet.quote.label) == (GAME, "Rockets -19.5")
    assert bet.model_prob == pytest.approx(0.226, abs=0.01)
    assert bet.edge >= 0.03
    assert bet.stake <= Settings().bankroll * Settings().max_bet_fraction + 1e-6
    # A tail price does not move the anchors.
    assert not result.games[0].disputed
    assert result.closest(1) == [bet]
    # The bet names its token, to be looked up and settled by; nothing was held back.
    assert bet.quote.token_id == cheap
    assert (result.games[0].held, result.games[0].held_reason) == ((), None)


def test_sportsbook_line_that_missed_the_news_does_not_produce_bets():
    # A Rockets starter is ruled out. Polymarket's whole ladder drops four
    # points; the sportsbook line reaching us still says Rockets by 9.5.
    markets, books = suns_rockets(margin_shift=-4.0)
    snapshot = snapshot_of(markets, books)

    # Priced off the stale line alone, the Rockets look cheap all over.
    stale = simulate(ANCHOR, n=SIMULATIONS, seed=0)
    fooled = [
        rec
        for market in snapshot.markets
        for rec in evaluate_market(stale, market, books)
        if rec.action == "bet"
    ]
    assert len(fooled) >= 3
    assert all(rec.quote.label.startswith("Rockets") for rec in fooled)

    result = scan(snapshot, [sportsbook_game()], simulations=SIMULATIONS)
    (game,) = result.games
    assert result.bets == []
    assert game.margin_gap == pytest.approx(-4.0, abs=0.15)
    assert game.total_gap == pytest.approx(0.0, abs=0.15)
    assert abs(game.margin_gap) > MAX_MARGIN_GAP and game.disputed
    # Polymarket's own central lines now imply Rockets by about 5.6.
    assert game.market_model.mu_home - game.market_model.mu_away == pytest.approx(
        ANCHOR.mu_home - ANCHOR.mu_away - 4.0, abs=0.15
    )
    # Nothing on either side is priced above what the less favourable anchor gives it.
    assert all(rec.raw_edge < 0.0 for rec in result.recommendations)


def test_totals_disagreement_is_flagged_too():
    markets, books = suns_rockets(total_shift=3.5)
    result = scan(snapshot_of(markets, books), [sportsbook_game()], simulations=SIMULATIONS)
    (game,) = result.games
    assert game.total_gap == pytest.approx(3.5, abs=0.15)
    assert game.margin_gap == pytest.approx(0.0, abs=0.15)
    assert game.disputed and result.bets == []


def test_small_disagreement_is_normal_and_not_flagged():
    markets, books = suns_rockets(margin_shift=0.6, total_shift=-0.8)
    (game,) = scan(snapshot_of(markets, books), [sportsbook_game()], simulations=SIMULATIONS).games
    assert game.margin_gap == pytest.approx(0.6, abs=0.15)
    assert game.total_gap == pytest.approx(-0.8, abs=0.15)
    assert not game.disputed


def test_thinly_quoted_game_is_priced_off_the_sportsbook_alone():
    # Six cents between bid and ask everywhere: no line says where the middle is.
    markets, books = suns_rockets(half_spread=0.03)
    (game,) = scan(snapshot_of(markets, books), [sportsbook_game()], simulations=SIMULATIONS).games
    assert game.model == ANCHOR
    assert game.market_model is None and game.margin_gap is None and game.total_gap is None
    assert not game.disputed
    assert "只按博彩公司盘口定价" in game.note
    assert len(game.recommendations) == 2 * len(markets)
    assert all(rec.action == "pass" for rec in game.recommendations)


def test_without_polymarkets_own_central_lines_nothing_is_bet():
    # Tight spreads but no totals at all: where Polymarket puts the game cannot
    # be read, so nothing checks the sportsbook line, and the line that looks
    # cheap against it is not bet.
    markets, books = suns_rockets()
    spreads = [raw for raw in markets if raw["sportsMarketType"] == "spreads"]
    cheap = f"{GAME}-spread-home-19pt5:0"
    books = {**books, cheap: OrderBook(bids=[Level(0.12, 900)], asks=[Level(0.13, 900)])}

    result = scan(snapshot_of(spreads, books), [sportsbook_game()], simulations=SIMULATIONS)
    (game,) = result.games
    assert game.market_model is None
    assert "不记模拟下注" in game.note
    assert result.bets == []
    held = result.closest(1)[0]
    assert (held.quote.label, held.action, held.reasons) == ("Rockets -19.5", "pass", (UNCHECKED,))
    assert held.stake == 0.0 and held.raw_edge > 0.03
    # What would have been bet is kept, as it stood, with the reason.
    (would_be,) = game.held
    assert (would_be.quote.label, would_be.action) == ("Rockets -19.5", "bet")
    assert would_be.stake > 0.0 and would_be.edge >= 0.03
    assert game.held_reason == UNCHECKED


@pytest.mark.parametrize(
    "games, note",
    [
        ([], "没有找到博彩公司的盘口线"),
        ([sportsbook_game(None)], "没有找到博彩公司的盘口线"),
        # Same teams the next night: a different game.
        ([sportsbook_game(start=TIP + timedelta(hours=24))], "没有找到博彩公司的盘口线"),
        ([sportsbook_game(BookLine("DraftKings", -9.5, None))], "博彩公司的让分或大小分缺失"),
        ([sportsbook_game(BookLine("DraftKings", -9.5, 221.5, p_over=0.995))], "盘口线无法使用"),
    ],
)
def test_game_that_cannot_be_anchored_is_reported_not_priced(consistent, games, note):
    markets, books = consistent
    (game,) = scan(snapshot_of(markets, books), games, simulations=SIMULATIONS).games
    assert game.model is None and game.recommendations == []
    assert note in game.note


def test_home_and_away_must_match_not_just_the_two_teams(consistent):
    markets, books = consistent
    swapped = replace(sportsbook_game(), home="phx", away="hou")
    (game,) = scan(snapshot_of(markets, books), [swapped], simulations=SIMULATIONS).games
    assert game.model is None


def test_tip_off_times_may_differ_a_little_between_the_two_sources(consistent):
    markets, books = consistent
    late = sportsbook_game(start=TIP + timedelta(minutes=10))
    (game,) = scan(snapshot_of(markets, books), [late], simulations=SIMULATIONS).games
    assert game.model == ANCHOR


def test_each_game_gets_its_own_anchor(consistent):
    markets, books = consistent
    other_tip = TIP + timedelta(hours=3)
    more_markets, more_books = ladder(
        "lal", "okc", "2026-12-06", other_tip,
        mu_home=111.0, mu_away=112.5, home_spreads=(-1.5, 1.5, 2.5), totals=(222.5, 224.5),
    )  # fmt: skip
    lakers_thunder = replace(
        sportsbook_game(BookLine("DraftKings", 1.5, 223.5), start=other_tip),
        espn_id="401909461", home="okc", away="lal",
    )  # fmt: skip
    result = scan(
        snapshot_of(markets + more_markets, {**books, **more_books}),
        [lakers_thunder, sportsbook_game()],
        simulations=SIMULATIONS,
    )
    first, second = result.games
    assert (first.game.slug, second.game.slug) == (GAME, "nba-lal-okc-2026-12-06")
    assert first.model == ANCHOR
    assert second.model.mu_away > second.model.mu_home  # the Lakers are favoured on the road
    assert len(result.recommendations) == 2 * (len(markets) + len(more_markets))


def test_closest_ranks_by_how_far_below_fair_value_the_offer_is(consistent):
    markets, books = consistent
    result = scan(snapshot_of(markets, books), [sportsbook_game()], simulations=SIMULATIONS)
    nearest = result.closest(4)
    edges = [rec.raw_edge for rec in nearest]
    assert len(nearest) == 4 and edges == sorted(edges, reverse=True)
    assert edges[0] == max(rec.raw_edge for rec in result.recommendations)


# --- reading the gap off the ladder -------------------------------------------


def test_gap_signs_follow_the_home_side_and_the_over():
    model = ScoreModel(mu_home=111.0, mu_away=112.5)
    sample = simulate(model, n=SIMULATIONS, seed=0)
    # Polymarket has the home side 2 points better and the game 3 points lower.
    # The Lakers, away, give the points on some lines and get them on others.
    markets, books = ladder(
        "lal", "okc", "2026-12-06", TIP,
        mu_home=111.0 + (-3.0 + 2.0) / 2, mu_away=112.5 + (-3.0 - 2.0) / 2,
        home_spreads=(-2.5, -1.5, 1.5, 2.5, 4.5), totals=(219.5, 221.5, 223.5, 225.5),
    )  # fmt: skip
    parsed = [parse_market(raw) for raw in markets]
    assert {market.outcomes[0].team for market in parsed if market.kind == "spread"} == {
        "home",
        "away",
    }
    margin, total = market_gap(model, sample, parsed, books)
    assert margin == pytest.approx(2.0, abs=0.2)
    assert total == pytest.approx(-3.0, abs=0.2)

    fitted, _, margin, total = fit_to_market(model, sample, parsed, books, simulations=SIMULATIONS)
    assert (margin, total) == (pytest.approx(2.0, abs=0.1), pytest.approx(-3.0, abs=0.1))
    assert fitted.mu_home == pytest.approx(110.5, abs=0.1)
    assert fitted.mu_away == pytest.approx(110.0, abs=0.1)
    assert (fitted.sd_home, fitted.rho) == (model.sd_home, model.rho)


def test_total_listed_under_first_reads_the_same():
    model = ScoreModel(mu_home=111.0, mu_away=112.5)
    sample = simulate(model, n=SIMULATIONS, seed=0)
    markets, books = ladder(
        "lal", "okc", "2026-12-06", TIP, mu_home=112.5, mu_away=114.0, totals=(224.5,)
    )
    (raw,) = markets
    over, under = raw["clobTokenIds"]
    flipped = {**raw, "outcomes": ["Under", "Over"], "clobTokenIds": [under, over]}
    as_listed = market_gap(model, sample, [parse_market(raw)], books)
    under_first = market_gap(model, sample, [parse_market(flipped)], books)
    assert as_listed == (None, pytest.approx(3.0, abs=0.3))
    assert under_first[1] == pytest.approx(as_listed[1], abs=0.05)


def test_one_odd_quote_does_not_move_the_gap(consistent):
    markets, books = consistent
    sample = simulate(ANCHOR, n=SIMULATIONS, seed=0)
    parsed = [parse_market(raw) for raw in markets]
    odd = f"{GAME}-spread-home-8pt5:0"
    books = {**books, odd: OrderBook(bids=[Level(0.44, 50)], asks=[Level(0.45, 50)])}
    margin, total = market_gap(ANCHOR, sample, parsed, books)
    assert margin == pytest.approx(0.0, abs=0.15)
    assert total == pytest.approx(0.0, abs=0.15)


def test_only_tight_central_lines_are_read(consistent):
    markets, books = consistent
    sample = simulate(ANCHOR, n=SIMULATIONS, seed=0)
    spreads = [parse_market(raw) for raw in markets if raw["sportsMarketType"] == "spreads"]
    tail = [market for market in spreads if market.slug.endswith("19pt5")]
    assert market_gap(ANCHOR, sample, tail, books) == (None, None)  # priced near 0.24
    assert market_gap(ANCHOR, sample, spreads, {}) == (None, None)  # no books at all
    one_sided = {token: OrderBook(bids=book.bids, asks=()) for token, book in books.items()}
    assert market_gap(ANCHOR, sample, spreads, one_sided) == (None, None)
    team_totals = [parse_market(raw) for raw in markets if raw["sportsMarketType"] == "team_totals"]
    assert market_gap(ANCHOR, sample, team_totals, books) == (None, None)


def test_the_gap_can_be_read_from_bare_prices_as_from_books(consistent):
    markets, books = consistent
    sample = simulate(ANCHOR, n=SIMULATIONS, seed=0)
    parsed = [parse_market(raw) for raw in markets]
    mids = central_mids(parsed, books)
    # Every market's first outcome is quoted a cent wide here: all of them have a middle.
    assert set(mids) == {market.outcomes[0].token_id for market in parsed}
    assert price_gap(ANCHOR, sample, parsed, mids) == market_gap(ANCHOR, sample, parsed, books)
    wide = f"{GAME}-spread-home-9pt5:0"
    loose = {**books, wide: OrderBook(bids=[Level(0.45, 50)], asks=[Level(0.55, 50)])}
    assert wide not in central_mids(parsed, loose)  # ten cents apart: not a price
    assert price_gap(ANCHOR, sample, parsed, {}) == (None, None)

    # Prices from somewhere else, here a total two points higher than the anchor's.
    higher = simulate(replace(ANCHOR, mu_home=ANCHOR.mu_home + 2.0), n=SIMULATIONS, seed=0)
    prices = {}
    for market in parsed:
        first = market.outcomes[0]
        if market.kind == "spread":
            prices[first.token_id] = higher.cover(first.team, first.line).win
        elif market.kind == "total":
            prices[first.token_id] = higher.total_over(first.line).win
    margin, total = price_gap(ANCHOR, sample, parsed, prices)  # one reading: a first step
    assert (margin, total) == (pytest.approx(2.0, abs=0.2), pytest.approx(2.0, abs=0.2))
    _, _, margin, total = fit_to_prices(ANCHOR, sample, parsed, prices, simulations=SIMULATIONS)
    assert (margin, total) == (pytest.approx(2.0, abs=0.1), pytest.approx(2.0, abs=0.1))
    totals_only = {token: price for token, price in prices.items() if "-total-" in token}
    assert fit_to_prices(ANCHOR, sample, parsed, totals_only, simulations=SIMULATIONS) is None


# --- injuries ------------------------------------------------------------------------

CHEAP = f"{GAME}-spread-home-19pt5:0"


@pytest.fixture(scope="module")
def with_cheap_line(consistent):
    """The consistent ladder with one outcome offered far below its worth: a bet."""
    markets, books = consistent
    return markets, {**books, CHEAP: OrderBook(bids=[Level(0.12, 900)], asks=[Level(0.13, 900)])}


def scan_with(ladder_, injuries, *, rotations=None, sportsbook=None):
    markets, books = ladder_
    return scan(
        snapshot_of(markets, books),
        [sportsbook_game()] if sportsbook is None else sportsbook,
        simulations=SIMULATIONS,
        rotations=settled("hou", "phx") if rotations is None else rotations,
        injuries=injuries,
    )


def test_listed_players_of_both_teams_are_valued_away_side_first(consistent):
    injuries = [
        Injury("hou", "hou1", "Rockets Scorer", "Out"),
        Injury("phx", "phx2", "Suns Starter", "Day-To-Day"),
        Injury("bos", "bos1", "A Celtic", "Out"),
    ]
    (game,) = scan_with(consistent, injuries).games
    assert [a.injury.name for a in game.absences] == ["Suns Starter", "Rockets Scorer"]
    starter, scorer = game.absences
    assert scorer.margin == pytest.approx(MARGIN_PER_QUALITY * 11.25)
    assert (starter.undecided, starter.margin) == (True, 0.0)
    # The scorer is ruled out and the doubtful man moves nothing: no one to wait for.
    assert game.pending == ()


def test_an_undecided_player_who_matters_holds_the_games_bets(with_cheap_line):
    doubtful = [Injury("hou", "hou1", "Rockets Scorer", "Day-To-Day")]
    result = scan_with(with_cheap_line, doubtful)
    (game,) = result.games
    assert [a.injury.name for a in game.pending] == ["Rockets Scorer"]
    assert result.bets == []
    held = result.closest(1)[0]  # still the outcome furthest below its fair value
    assert (held.quote.label, held.action) == ("Rockets -19.5", "pass")
    (reason,) = held.reasons
    assert reason.startswith("关键球员状态未定，等消息：Rockets Scorer（让分 ")
    assert reason.endswith(" 分）") and says_swing(reason, SCORER_QUALITY, SCORER_SCORING)
    assert (held.shares, held.stake, held.cost_per_share, held.edge) == (0.0, 0.0, None, None)
    # What would have been bet is kept, as it stood, with the reason.
    (would_be,) = game.held
    assert (would_be.quote.label, would_be.action) == ("Rockets -19.5", "bet")
    assert would_be.stake > 0.0 and would_be.edge >= 0.03
    assert game.held_reason == reason
    # Every other outcome keeps the reason it already had.
    others = [rec for rec in game.recommendations if rec is not held]
    assert all(rec.action == "pass" and "等消息" not in rec.reasons[0] for rec in others)


def test_a_player_whose_status_is_settled_holds_nothing(with_cheap_line):
    result = scan_with(with_cheap_line, [Injury("hou", "hou1", "Rockets Scorer", "Out")])
    assert [bet.quote.label for bet in result.bets] == ["Rockets -19.5"]
    assert result.games[0].pending == ()


SATURDAY_EVENING = T0 - timedelta(hours=10)  # the game is on Sunday the 6th


def scorer_with_news(status: str, comment: str, **fields) -> list[Injury]:
    return [
        Injury(
            "hou",
            "hou1",
            "Rockets Scorer",
            status,
            updated=SATURDAY_EVENING,
            comment=comment,
            **fields,
        )
    ]


def test_a_player_shown_as_out_but_questionable_for_this_game_holds_its_bets(with_cheap_line):
    due_back = scorer_with_news(
        "Out", "Scorer is questionable for Sunday's game against the Suns.", game_time=True
    )
    result = scan_with(with_cheap_line, due_back)
    (scorer,) = result.games[0].pending
    assert (scorer.standing, scorer.injury.status) == ("questionable", "Out")
    assert result.bets == []


@pytest.mark.parametrize(
    "comment, standing",
    [
        ("Scorer (illness) has been ruled out for Sunday's game against the Suns.", "out"),
        ("Scorer (illness) is doubtful for Sunday's game against the Suns.", "doubtful"),
        ("Scorer (illness) is probable for Sunday's game against the Suns.", "probable"),
        ("Scorer (illness) will play in Sunday's game against the Suns.", "available"),
    ],
)
def test_a_day_to_day_player_the_news_has_settled_holds_nothing(with_cheap_line, comment, standing):
    result = scan_with(with_cheap_line, scorer_with_news("Day-To-Day", comment))
    (scorer,) = result.games[0].absences
    assert scorer.standing == standing and result.games[0].pending == ()
    assert [bet.quote.label for bet in result.bets] == ["Rockets -19.5"]


def test_news_of_another_game_settles_nothing(with_cheap_line):
    stale = scorer_with_news("Day-To-Day", "Scorer (illness) is out for Friday's game.")
    result = scan_with(with_cheap_line, stale)
    assert [a.standing for a in result.games[0].pending] == ["open"]
    assert result.bets == []


def test_a_doubtful_player_who_moves_little_holds_nothing(with_cheap_line):
    result = scan_with(with_cheap_line, [Injury("hou", "hou2", "Rockets Starter", "Day-To-Day")])
    assert len(result.bets) == 1
    (starter,) = result.games[0].absences
    assert starter.margin < PENDING_MARGIN and abs(starter.total) < PENDING_TOTAL


def test_a_big_swing_in_the_total_alone_is_enough_to_wait():
    scorer = Absence(
        Injury("hou", "1", "Scorer", "Day-To-Day"), None, "open", margin=0.4, total=-2.6
    )
    ruled_out = replace(scorer, standing="out")
    unknown = replace(scorer, margin=None, total=None)
    markets, _ = suns_rockets()
    game = GameScan(
        parse_market(markets[0]).game, TIP, None, None, absences=(scorer, ruled_out, unknown)
    )
    assert game.pending == (scorer,)


def test_without_rotations_or_without_a_list_nothing_is_valued(with_cheap_line):
    markets, books = with_cheap_line
    doubtful = [Injury("hou", "hou1", "Rockets Scorer", "Day-To-Day")]
    for options in ({"injuries": doubtful}, {"rotations": settled("hou", "phx")}, {}):
        result = scan(
            snapshot_of(markets, books), [sportsbook_game()], simulations=SIMULATIONS, **options
        )
        assert result.games[0].absences == ()
        assert len(result.bets) == 1


def test_a_game_that_cannot_be_priced_still_carries_its_listed_players(consistent):
    doubtful = [Injury("hou", "hou1", "Rockets Scorer", "Day-To-Day")]
    (game,) = scan_with(consistent, doubtful, sportsbook=[sportsbook_game(None)]).games
    assert game.model is None and game.note == "没有找到博彩公司的盘口线"
    assert [a.injury.name for a in game.pending] == ["Rockets Scorer"]


def test_a_player_never_seen_anywhere_is_listed_without_a_value(consistent):
    (game,) = scan_with(consistent, [Injury("phx", "9", "New Sun", "Day-To-Day")]).games
    (new,) = game.absences
    assert (new.form, new.margin, new.total) == (None, None, None)
    assert game.pending == ()
    assert swing_text(new) == ""


def test_a_scorer_new_to_the_team_and_still_undecided_holds_the_games_bets(with_cheap_line):
    # The Celtics' scorer is on the Rockets' list. He has yet to play for them, and is
    # valued by the part he took in Boston.
    traded = [Injury("hou", "bos1", "New Rocket", "Day-To-Day")]
    result = scan_with(with_cheap_line, traded, rotations=settled("hou", "phx", "bos"))
    (new,) = result.games[0].pending
    assert new.carried and new.margin == pytest.approx(MARGIN_PER_QUALITY * 8.75)
    assert result.bets == []


def test_swing_in_words():
    scorer = Absence(Injury("hou", "1", "Scorer", "Out"), None, "out", margin=3.4875, total=-5.22)
    assert swing_text(scorer) == "让分 3.5 分，总分 -5.2 分"
    assert swing_text(replace(scorer, margin=0.0, total=0.74)) == "让分 0.0 分，总分 +0.7 分"
    assert swing_text(replace(scorer, total=-0.04)) == "让分 3.5 分，总分 +0.0 分"
