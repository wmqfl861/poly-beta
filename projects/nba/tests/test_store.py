from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest
from games import played, upcoming

from nbapoly import Level, OrderBook, Quote, Recommendation, Store, parse_market
from nbapoly.espn import BookLine, Injury, NewsItem, PlayerBox, TeamBox
from nbapoly.store import Anchor, LoggedBet

T0 = datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc)


def book(bid: float, ask: float) -> OrderBook:
    return OrderBook(bids=[Level(bid, 100), Level(bid - 0.01, 250.5)], asks=[Level(ask, 80)])


@pytest.fixture
def store():
    with Store(":memory:") as opened:
        yield opened


def test_a_write_waits_a_minute_for_another_process_to_finish_its_own(tmp_path):
    with Store(tmp_path / "scan.sqlite") as opened:
        assert opened._db.execute("PRAGMA busy_timeout").fetchone() == (60_000,)


def test_the_rosters_read_at_a_scan_are_kept_as_read(tmp_path):
    read = {"bkn": {"4433134": "Trey Murphy III", "3": "Jordan Poole"}, "sac": {"9": "One"}}
    with Store(tmp_path / "scan.sqlite") as opened:
        opened.record_rosters(T0, read)
    with Store(tmp_path / "scan.sqlite") as opened:  # opened again, nothing lost
        assert opened.rosters_at(T0) == read
        assert opened.rosters_at(T0 + timedelta(hours=2)) == {}


def test_market_and_its_outcomes_are_recorded(store, total):
    store.record_market(parse_market(total), total, T0)
    assert store.counts() == {"markets": 1, "outcomes": 2, "books": 0}
    assert store.market_seen("nba-phx-hou-2026-12-06-total-220pt5") == (T0, T0)
    assert store.market_seen("no-such-market") is None


def test_seeing_a_market_again_keeps_first_seen_and_moves_last_seen(store, total):
    market = parse_market(total)
    later = T0 + timedelta(hours=3)
    store.record_market(market, total, T0)
    store.record_market(market, total, later)
    assert store.counts()["markets"] == 1
    assert store.market_seen(market.slug) == (T0, later)
    # An out-of-order write must not move last_seen backwards.
    store.record_market(market, total, T0 + timedelta(hours=1))
    assert store.market_seen(market.slug) == (T0, later)


def test_book_round_trips(store):
    store.record_book("3001", book(0.51, 0.52), T0)
    taken_at, restored = store.latest_book("3001")
    assert taken_at == T0
    assert [(lv.price, lv.size) for lv in restored.bids] == [(0.51, 100), (0.50, 250.5)]
    assert [(lv.price, lv.size) for lv in restored.asks] == [(0.52, 80)]


def test_latest_book_can_be_asked_as_of_a_moment(store):
    store.record_book("3001", book(0.49, 0.50), T0)
    store.record_book("3001", book(0.51, 0.52), T0 + timedelta(hours=2))
    store.record_book("3001", book(0.55, 0.56), T0 + timedelta(hours=4))
    store.record_book("9999", book(0.10, 0.11), T0 + timedelta(hours=5))

    assert store.latest_book("3001")[1].best_ask == 0.56
    # The closing price for a game tipping off three hours in.
    closing = store.latest_book("3001", at_or_before=T0 + timedelta(hours=3))
    assert closing[0] == T0 + timedelta(hours=2)
    assert closing[1].best_ask == 0.52
    assert store.latest_book("3001", at_or_before=T0 - timedelta(minutes=1)) is None
    assert store.latest_book("no-such-token") is None


def test_the_books_and_markets_of_one_snapshot_can_be_read_back(store, total, spread_away):
    hour = timedelta(hours=1)
    listed, over = parse_market(total), parse_market(total).outcomes[0].token_id
    store.record_market(listed, total, T0)
    store.record_market(listed, total, T0 + 2 * hour)
    store.record_market(parse_market(spread_away), spread_away, T0 + 2 * hour)  # listed later
    store.record_book(over, book(0.49, 0.50), T0)
    store.record_book(over, book(0.51, 0.52), T0 + 2 * hour)
    store.record_book("another-token", book(0.10, 0.11), T0 + 2 * hour)

    assert {token: b.best_ask for token, b in store.books_at(T0).items()} == {over: 0.50}
    assert set(store.books_at(T0 + 2 * hour)) == {over, "another-token"}
    assert store.books_at(T0 + hour) == {}  # no snapshot was taken then
    # A market counts from the first snapshot that listed it to the last.
    assert [m.slug for m in store.markets_at(T0)] == [listed.slug]
    assert [m.slug for m in store.markets_at(T0 + hour)] == [listed.slug]
    assert len(store.markets_at(T0 + 2 * hour)) == 2
    assert store.markets_at(T0 - hour) == [] and store.markets_at(T0 + 3 * hour) == []
    assert store.markets_at(T0)[0] == listed


def test_closing_prices_are_kept_by_token_for_the_tip_off_they_were_read_for(store, total):
    tip = datetime(2026, 12, 6, 20, 30, tzinfo=timezone.utc)
    at = tip - timedelta(minutes=1)
    store.record_closes({"3001": (0.515, at), "3002": (0.485, at)}, tip, tip + timedelta(hours=3))
    assert store.closing_price("3001", tip) == (0.515, at)
    assert store.closing_price("3002", tip) == (0.485, at)
    assert store.closing_price("3003", tip) is None
    # Read for a game that has since been moved, it is not the close of the game as it now stands.
    assert store.closing_price("3001", tip + timedelta(days=1)) is None
    with pytest.raises(ValueError, match="between 0 and 1"):
        store.record_closes({"3001": (1.5, at)}, tip, tip)
    with pytest.raises(ValueError, match="timezone-aware"):
        store.record_closes({"3001": (0.5, at.replace(tzinfo=None))}, tip, tip)


def test_markets_wait_for_a_close_from_tip_off_until_one_is_on_record(store, total, spread_away):
    over, lakers = parse_market(total), parse_market(spread_away)
    store.record_market(over, total, T0)  # tips off at 20:30
    store.record_market(lakers, spread_away, T0)  # at 00:00 the next day
    tip = over.start
    assert store.markets_awaiting_close(tip - timedelta(minutes=1)) == []
    assert store.markets_awaiting_close(tip) == [over]
    assert store.markets_awaiting_close(lakers.start) == [over, lakers]  # soonest first

    at = tip - timedelta(minutes=2)
    store.record_closes({"3001": (0.515, at)}, tip, tip)
    assert store.markets_awaiting_close(tip) == [over]  # its other outcome has none yet
    # No price to be had is an answer too: the market is not asked about again.
    store.record_closes({"3002": None}, tip, tip)
    assert store.markets_awaiting_close(tip) == []
    assert store.closing_price("3002", tip) is None


def test_a_game_that_was_moved_waits_for_its_close_again(store, total):
    market = parse_market(total)
    store.record_market(market, total, T0)
    at = market.start - timedelta(minutes=1)
    store.record_closes({"3001": (0.515, at), "3002": (0.485, at)}, market.start, market.start)
    assert store.markets_awaiting_close(market.start + timedelta(days=2)) == []

    moved = dict(total, gameStartTime="2026-12-07 20:30:00+00")
    store.record_market(parse_market(moved), moved, T0 + timedelta(hours=1))
    assert store.markets_awaiting_close(market.start + timedelta(hours=1)) == []  # not yet played
    (waiting,) = store.markets_awaiting_close(market.start + timedelta(days=2))
    assert waiting.start == market.start + timedelta(days=1)
    # The new close takes the old one's place.
    later = waiting.start - timedelta(minutes=1)
    store.record_closes({"3001": (0.6, later), "3002": (0.4, later)}, waiting.start, waiting.start)
    assert store.closing_price("3001", waiting.start) == (0.6, later)
    assert store.closing_price("3001", market.start) is None


def test_moments_in_other_time_zones_are_compared_correctly(store):
    auckland = timezone(timedelta(hours=13))
    store.record_book("3001", book(0.49, 0.50), T0)
    # 21:30 in Auckland is 08:30 UTC, half an hour after the snapshot.
    asked = datetime(2026, 12, 6, 21, 30, tzinfo=auckland)
    assert store.latest_book("3001", at_or_before=asked)[0] == T0


def test_empty_book_is_recorded_as_empty(store):
    store.record_book("3001", OrderBook(bids=(), asks=()), T0)
    _, restored = store.latest_book("3001")
    assert restored.best_bid is None and restored.best_ask is None


def test_only_the_best_levels_of_a_deep_book_are_kept():
    deep = OrderBook(
        bids=[Level(0.50 - n / 100, 10 + n) for n in range(25)],
        asks=[Level(0.51 + n / 100, 20 + n) for n in range(25)],
    )
    with Store(":memory:", depth=3) as shallow:
        shallow.record_book("3001", deep, T0)
        _, restored = shallow.latest_book("3001")
    assert [lv.price for lv in restored.bids] == [0.50, 0.49, 0.48]
    assert [lv.price for lv in restored.asks] == [0.51, 0.52, 0.53]
    with pytest.raises(ValueError):
        Store(":memory:", depth=0)


def test_bulky_market_fields_are_left_out_of_the_archive(store, total):
    total.update(description="long settlement rules", events=[{"title": "Suns vs. Rockets"}])
    store.record_market(parse_market(total), total, T0)
    archived = store.market_raw("nba-phx-hou-2026-12-06-total-220pt5")
    assert "description" not in archived and "events" not in archived
    assert archived["question"] == "Suns vs. Rockets: O/U 220.5"
    assert archived["clobTokenIds"] == '["3001", "3002"]'
    assert store.market_raw("no-such-market") is None


def test_naive_timestamps_are_rejected(store):
    with pytest.raises(ValueError):
        store.record_book("3001", book(0.49, 0.50), datetime(2026, 12, 6, 8, 0))


def test_database_file_and_its_folder_are_created(tmp_path, total):
    path = tmp_path / "data" / "nbapoly.sqlite"
    with Store(path) as store:
        store.record_market(parse_market(total), total, T0)
        store.record_book("3001", book(0.51, 0.52), T0)
    with Store(path) as reopened:
        assert reopened.counts() == {"markets": 1, "outcomes": 2, "books": 1}
        assert reopened.latest_book("3001")[1].best_bid == 0.51


# --- games, lines and box scores ------------------------------------------------


def finished(number=0, *, line=None, season=2027, season_type=2):
    return replace(
        played(number, "bos", "det", 117, 103, line=line), season=season, season_type=season_type
    )


DRAFTKINGS = BookLine("DraftKings", 5.5, 205.5, 1.5, 212.5)


def test_game_round_trips_with_its_scores_and_line(store):
    game = replace(
        played(0, "lal", "okc", 108, 108, overtime=(9, 13), line=DRAFTKINGS), neutral=True
    )
    store.record_game(game, T0)
    (restored,) = store.games()
    # The probabilities taken from the book's prices are not kept, only the lines.
    assert restored == game
    assert restored.overtime and (restored.home_score, restored.home_regulation) == (121, 108)


def test_game_without_a_line_comes_back_without_one(store):
    store.record_game(finished(), T0)
    assert store.games()[0].line is None


def test_line_seen_before_tip_off_survives_the_final_score(store):
    scheduled = replace(
        upcoming(0, "bos", "det"), line=BookLine("DraftKings", 5.5, 205.5, 1.5, 212.5)
    )
    store.record_game(scheduled, T0)
    # ESPN drops the line from the scoreboard once the game is over.
    store.record_game(replace(finished(), espn_id=scheduled.espn_id, start=scheduled.start), T0)
    (game,) = store.games()
    assert game.completed and game.home_score == 103
    assert game.line == DRAFTKINGS


def test_newer_line_replaces_the_older_one(store):
    store.record_game(
        replace(upcoming(0, "bos", "det"), line=BookLine("DraftKings", 4.5, 207.5)), T0
    )
    store.record_game(
        replace(upcoming(0, "bos", "det"), line=BookLine("DraftKings", 5.5, 205.5)), T0
    )
    assert store.games()[0].line.home_spread == 5.5
    store.record_line("1000", BookLine("DraftKings", 6.5, 204.5, 1.5, 212.5))
    line = store.games()[0].line
    assert (line.home_spread, line.total, line.home_spread_open, line.total_open) == (
        6.5, 204.5, 1.5, 212.5,
    )  # fmt: skip


def test_games_come_back_in_order_and_can_be_filtered(store):
    store.record_game(finished(2), T0)
    store.record_game(upcoming(5, "lal", "okc"), T0)
    store.record_game(finished(1, season=2026), T0)
    store.record_game(finished(3, season_type=3), T0)
    assert [g.espn_id for g in store.games()] == ["1001", "1002", "1003", "1005"]
    assert [g.espn_id for g in store.games(season=2027)] == ["1002", "1003", "1005"]
    assert [g.espn_id for g in store.games(completed=False)] == ["1005"]
    assert [g.espn_id for g in store.games(season_types=(3, 5))] == ["1003"]
    assert [g.espn_id for g in store.games(season=2027, completed=True, season_types=(2,))] == [
        "1002"
    ]


def box(team, **stats) -> TeamBox:
    base = dict(fgm=40, fga=85, fg3m=12, fg3a=33, ftm=15, fta=20, oreb=10, dreb=32,
                ast=25, stl=7, blk=5, tov=13, pf=19)  # fmt: skip
    return TeamBox(team=team, **{**base, **stats})


def player(athlete_id, name, team, *, minutes=0.0, points=0, played=True, reason=None):
    return PlayerBox(
        team=team, athlete_id=athlete_id, name=name, starter=minutes >= 28, played=played,
        reason=reason, minutes=minutes, points=points,
    )  # fmt: skip


def test_box_score_round_trips_and_is_replaced_when_recorded_again(store):
    store.record_game(finished(), T0)
    store.record_box("1000", [box("bos", fga=84), box("det", fga=87)], [player("1", "A", "bos")])
    boxes = store.team_boxes("1000")
    assert set(boxes) == {"bos", "det"}
    assert boxes["bos"] == box("bos", fga=84)
    assert boxes["bos"].possessions == pytest.approx(84 - 10 + 13 + 0.44 * 20)
    store.record_box("1000", [box("bos", fga=90), box("det", fga=87)], [])
    assert store.team_boxes("1000")["bos"].fga == 90
    assert store.team_boxes("no-such-game") == {}


def test_finished_games_still_missing_a_box_score_are_listed(store):
    store.record_game(finished(0), T0)
    store.record_game(finished(1), T0)
    store.record_game(upcoming(2, "bos", "det"), T0)
    store.record_game(finished(3, season=2026), T0)
    store.record_box("1001", [box("bos"), box("det")], [])
    assert store.games_without_box(2027) == ["1000"]
    assert store.games_without_box(2026) == ["1003"]


def test_player_usage_averages_over_games_actually_played(store):
    for number in range(3):
        store.record_game(finished(number), T0)
    store.record_game(finished(9, season=2026), T0)
    store.record_box("1000", [], [player("7", "Jayson Tatum", "bos", minutes=36, points=30)])
    store.record_box(
        "1001", [], [player("7", "Jayson Tatum", "bos", played=False, reason="REST"),
                     player("8", "Cade Cunningham", "det", minutes=34, points=22)],
    )  # fmt: skip
    # Traded before the third game: the latest side is the one reported.
    store.record_box("1002", [], [player("7", "Jayson Tatum", "det", minutes=32, points=20)])
    store.record_box("1009", [], [player("7", "Jayson Tatum", "bos", minutes=10, points=2)])

    usage = store.player_usage(2027)
    assert set(usage) == {"7", "8"}
    tatum = usage["7"]
    assert (tatum.name, tatum.team, tatum.games) == ("Jayson Tatum", "det", 2)
    assert (tatum.minutes, tatum.points) == (34.0, 25.0)
    assert store.player_usage(2025) == {}


# --- what each scan was priced from ---------------------------------------------


def test_anchor_round_trips_and_keeps_every_scan(store):
    game = "nba-phx-hou-2026-12-06"
    line = BookLine("DraftKings", -9.5, 221.5, p_home_cover=0.5035, p_over=0.4925)
    first = Anchor(game, T0, line, 115.07, 105.42, 0.16, -0.07)
    moved = Anchor(game, T0 + timedelta(hours=6), replace(line, home_spread=-8.5), 114.6, 105.9,
                   None, None)  # fmt: skip
    store.record_anchor(moved)
    store.record_anchor(first)
    store.record_anchor(first)  # the same scan recorded twice is still one row
    assert store.anchors(game) == [first, moved]
    assert store.anchors("nba-lal-okc-2026-12-06") == []
    with pytest.raises(ValueError):
        store.record_anchor(replace(first, line=BookLine("DraftKings", -9.5, None)))
    # Each scan that priced a game is on record once, however many games it priced.
    store.record_anchor(replace(first, game="nba-lal-okc-2026-12-06"))
    assert store.scan_times() == [T0, T0 + timedelta(hours=6)]


INJURED = [
    Injury("hou", "4433137", "Tari Eason", "Day-To-Day",
           updated=datetime(2026, 12, 5, 23, 10, tzinfo=timezone.utc), body_part="Illness",
           return_date="2026-12-06", comment="Eason (illness) is questionable."),
    Injury("atl", "5105571", "Henri Veesaar", "Out", body_part="Knee", out_for_season=True),
]  # fmt: skip


def test_injury_list_is_archived_only_when_it_changes(store):
    assert store.latest_injury_report() is None
    assert store.record_injury_report(INJURED, T0) is True
    # The same list an hour later, in another order, is not stored again.
    assert store.record_injury_report(INJURED[::-1], T0 + timedelta(hours=1)) is False
    ruled_out = [replace(INJURED[0], status="Out"), INJURED[1]]
    assert store.record_injury_report(ruled_out, T0 + timedelta(hours=2)) is True

    seen_at, latest = store.latest_injury_report()
    assert seen_at == T0 + timedelta(hours=2)
    assert sorted(latest, key=lambda i: i.name) == sorted(ruled_out, key=lambda i: i.name)
    # What was known at an earlier moment can be read back, the cleared players too.
    seen_at, earlier = store.latest_injury_report(at_or_before=T0 + timedelta(minutes=90))
    assert seen_at == T0
    assert {i.name: i.status for i in earlier} == {
        "Tari Eason": "Day-To-Day",
        "Henri Veesaar": "Out",
    }
    assert store.latest_injury_report(at_or_before=T0 - timedelta(hours=1)) is None
    assert store.record_injury_report([], T0 + timedelta(hours=3)) is True
    assert store.latest_injury_report() == (T0 + timedelta(hours=3), [])


def test_player_lines_come_back_by_game_for_one_season_or_all(store):
    this_year, last_year = finished(0), finished(1, season=2026)
    for game in (this_year, last_year):
        store.record_game(game, game.start)
    store.record_box(
        this_year.espn_id,
        [],
        [
            player("1", "Scorer", "det", minutes=34.0, points=31),
            player("2", "Reserve", "det", played=False, reason="COACH'S DECISION"),
            player("3", "Visitor", "bos", minutes=28.0, points=9),
        ],
    )
    store.record_box(last_year.espn_id, [], [player("1", "Scorer", "det", minutes=30.0, points=20)])

    boxes = store.player_boxes(2027)
    assert list(boxes) == [this_year.espn_id]
    scorer, reserve, visitor = sorted(boxes[this_year.espn_id], key=lambda line: line.athlete_id)
    assert (scorer.team, scorer.played, scorer.minutes, scorer.points) == ("det", True, 34.0, 31)
    assert (reserve.played, reserve.reason, reserve.minutes) == (False, "COACH'S DECISION", 0.0)
    assert visitor.team == "bos"
    assert set(store.player_boxes()) == {this_year.espn_id, last_year.espn_id}
    assert store.player_boxes(2025) == {}


def test_previous_anchor_is_the_latest_one_strictly_before_a_moment(store):
    def at(hours: float, spread: float) -> Anchor:
        return Anchor(
            game="nba-phx-hou-2026-12-06",
            taken_at=T0 + timedelta(hours=hours),
            line=BookLine("DraftKings", spread, 221.5),
            mu_home=115.0,
            mu_away=105.5,
            margin_gap=None,
            total_gap=None,
        )

    for anchor in (at(0, -8.5), at(2, -9.5), at(4, -10.5)):
        store.record_anchor(anchor)
    game = "nba-phx-hou-2026-12-06"
    assert store.previous_anchor(game, T0) is None
    assert store.previous_anchor(game, T0 + timedelta(hours=2)).line.home_spread == -8.5
    assert store.previous_anchor(game, T0 + timedelta(hours=3)).line.home_spread == -9.5
    assert store.previous_anchor(game, T0 + timedelta(days=1)).line.home_spread == -10.5
    assert store.previous_anchor("nba-lal-okc-2026-12-06", T0 + timedelta(days=1)) is None


# --- bets ---------------------------------------------------------------------

SUNS_ROCKETS = "nba-phx-hou-2026-12-06"


def bet(label: str = "Rockets -19.5", token: str = "tok-19pt5", **changes) -> Recommendation:
    quote = Quote(
        game=SUNS_ROCKETS, kind="spread", label=label, book=book(0.12, 0.13), token_id=token
    )
    advised = Recommendation(
        quote, "bet", (),
        model_prob=0.226, market_prob=0.125, final_prob=0.17, taker_limit=0.14, maker_limit=0.13,
        shares=150.0, stake=20.0, avg_price=0.13, cost_per_share=0.1333,
    )  # fmt: skip
    return replace(advised, **changes)


def test_bets_are_logged_as_they_were_advised(store):
    store.record_bets([bet(), bet("Over 221.5", "tok-over", market_prob=None)], T0)
    spread = LoggedBet(
        "tok-19pt5", T0, SUNS_ROCKETS, "spread", "Rockets -19.5",
        model_prob=0.226, market_prob=0.125, final_prob=0.17,
        shares=150.0, stake=20.0, avg_price=0.13, cost_per_share=0.1333, taker_limit=0.14,
    )  # fmt: skip
    over = replace(spread, token_id="tok-over", label="Over 221.5", market_prob=None)
    assert store.bets() == [over, spread]
    assert store.bets(SUNS_ROCKETS) == [over, spread]
    assert store.bets("nba-lal-okc-2026-12-06") == []
    # The next scan advises it again at another price: a second entry, the first untouched.
    later = T0 + timedelta(hours=3)
    store.record_bets([bet(avg_price=0.14, cost_per_share=0.1433)], later)
    assert store.bets() == [
        over,
        spread,
        replace(spread, taken_at=later, avg_price=0.14, cost_per_share=0.1433),
    ]
    store.record_bets([], later)
    assert len(store.bets()) == 3


def test_a_bet_held_back_is_logged_with_the_reason(store):
    store.record_bets([bet()], T0, held="关键球员状态未定，等消息：Tari Eason")
    (logged,) = store.bets()
    assert logged.held == "关键球员状态未定，等消息：Tari Eason"
    assert (logged.stake, logged.shares) == (20.0, 150.0)  # what it would have been


@pytest.mark.parametrize(
    "broken, message",
    [
        (dict(action="pass"), "is not a bet"),
        (dict(final_prob=None), "has no price"),
        (dict(cost_per_share=None), "has no price"),
    ],
)
def test_what_is_not_a_priced_bet_is_not_logged(store, broken, message):
    with pytest.raises(ValueError, match=message):
        store.record_bets([bet(), bet("Over 221.5", "tok-over", **broken)], T0)
    assert store.bets() == []  # all or nothing


def test_a_bet_that_names_no_token_is_not_logged(store):
    with pytest.raises(ValueError, match="names no token"):
        store.record_bets([bet(token="")], T0)


# --- news ---------------------------------------------------------------------


def article(item_id: str, headline: str = "Curry back at practice", *, hours: float = 0.0, **more):
    return NewsItem(
        id=item_id,
        kind="HeadlineNews",
        headline=headline,
        published=T0 - timedelta(hours=hours),
        **more,
    )


def test_news_round_trips_with_whom_it_is_filed_under(store):
    trade = article(
        "50670615",
        "Sources: Suns trading Jalen Green to Pelicans for Dejounte Murray",
        hours=61.0,
        description="The Suns are trading Jalen Green to the Pelicans, sources told ESPN.",
        link="https://www.espn.com/nba/story/_/id/50670615/suns-trading-jalen-green",
        teams=("nop", "phx"),
        athletes=(("3907497", "Dejounte Murray"), ("4437244", "Jalen Green")),
    )
    bare = article("50690001")
    assert store.record_news([trade, bare], T0) == [trade, bare]
    assert store.news() == [(bare, T0), (trade, T0)]  # latest published first
    assert store.news(published_since=T0 - timedelta(hours=1)) == [(bare, T0)]


def test_news_seen_again_keeps_when_it_was_first_seen_and_takes_the_new_wording(store):
    first = [article("1", hours=2.0), article("2", "Dort exits with shoulder contusion", hours=1.0)]
    assert store.record_news(first, T0) == first

    later = T0 + timedelta(hours=3)
    edited = replace(
        first[0], headline="Stephen Curry back at Warriors practice as he nears return"
    )
    third = article("3", "Pistons' Cade Cunningham ruled out vs. Celtics")
    # A rewritten headline is news too. The same new article met in two feeds is new once.
    assert store.record_news([edited, third, third], later) == [edited, third]
    assert store.news() == [(third, later), (first[1], T0), (edited, T0)]
    # Each wording is kept with the moment it was first seen.
    assert store.news_wordings("1") == [
        ("Curry back at practice", T0),
        ("Stephen Curry back at Warriors practice as he nears return", later),
    ]
    assert store.news_wordings("3") == [(third.headline, later)]
    assert store.record_news([edited, third, first[1]], later + timedelta(hours=1)) == []
    assert store.record_news([], later) == []
    assert store.news_wordings("nobody") == []


def test_a_headline_changed_back_is_news_again_and_keeps_its_first_sighting(store):
    doubt = article("1", "Rockets' Tari Eason questionable vs. Suns")
    out = replace(doubt, headline="Rockets rule Tari Eason out vs. Suns")
    hour = timedelta(hours=1)
    assert store.record_news([doubt], T0) == [doubt]
    assert store.record_news([out], T0 + hour) == [out]
    assert store.record_news([doubt], T0 + 2 * hour) == [doubt]
    assert store.news_wordings("1") == [(doubt.headline, T0), (out.headline, T0 + hour)]
    assert store.news() == [(doubt, T0)]


def test_news_archived_before_wordings_were_kept_gets_its_one_wording(tmp_path):
    path = tmp_path / "nbapoly.sqlite"
    old = article("1")
    with Store(path) as store:
        store.record_news([old], T0)
        store._db.execute("DELETE FROM news_wordings")  # as the archive was before
    with Store(path) as store:
        assert store.news_wordings("1") == [(old.headline, T0)]
        # Seen again in the same words, it is not news.
        assert store.record_news([old], T0 + timedelta(hours=3)) == []


def test_news_with_a_naive_date_is_rejected(store):
    naive = replace(article("1"), published=datetime(2026, 12, 6, 8, 0))
    with pytest.raises(ValueError, match="timezone-aware"):
        store.record_news([naive], T0)
    assert store.news() == []
