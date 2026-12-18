from dataclasses import replace
from datetime import timedelta

import pytest
from boxes import line, night, settled
from test_scan import (
    ANCHOR,
    GAME,
    LINE,
    SIMULATIONS,
    T0,
    snapshot_of,
    sportsbook_game,
    suns_rockets,
)

from nbapoly import scan
from nbapoly.changes import MOVED, compare
from nbapoly.espn import BookLine, Injury
from nbapoly.players import MARGIN_PER_QUALITY
from nbapoly.store import Anchor

EARLIER = T0 - timedelta(hours=6)


@pytest.fixture(scope="module")
def now():
    markets, books = suns_rockets()
    return scan(snapshot_of(markets, books), [sportsbook_game()], simulations=SIMULATIONS)


def anchor(*, margin: float = 0.0, total: float = 0.0, line: BookLine = LINE, **gaps) -> Anchor:
    """What an earlier scan saw: the sportsbook that far, in points, from where it is now."""
    return Anchor(
        game=GAME,
        taken_at=EARLIER,
        line=line,
        mu_home=ANCHOR.mu_home + (total + margin) / 2,
        mu_away=ANCHOR.mu_away + (total - margin) / 2,
        margin_gap=gaps.get("margin_gap", 0.0),
        total_gap=gaps.get("total_gap", 0.0),
    )


def test_nothing_moved(now):
    (change,) = compare(now, {GAME: anchor()})
    assert (change.game.slug, change.since) == (GAME, EARLIER)
    assert (change.line_before, change.line_after) == (LINE, LINE)
    assert change.book_margin == pytest.approx(0.0) and change.book_total == pytest.approx(0.0)
    assert abs(change.market_margin) < MOVED and abs(change.market_total) < MOVED
    assert not change.lines_moved and change.quiet


def test_sportsbook_and_polymarket_moves_are_measured_separately(now):
    # Six hours ago the sportsbook had the Rockets two points less ahead and the total three
    # points higher, and Polymarket's lines sat a point further toward the Rockets than it.
    earlier = anchor(
        margin=-2.0, total=3.0, line=BookLine("DraftKings", -7.5, 224.5), margin_gap=1.0
    )
    (change,) = compare(now, {GAME: earlier})
    assert (change.line_before.home_spread, change.line_after.home_spread) == (-7.5, -9.5)
    assert change.book_margin == pytest.approx(2.0)
    assert change.book_total == pytest.approx(-3.0)
    # Polymarket was already halfway there.
    assert change.market_margin == pytest.approx(1.0, abs=0.15)
    assert change.market_total == pytest.approx(-3.0, abs=0.15)
    assert change.lines_moved and not change.quiet


def test_a_line_moved_with_its_prices_changes_the_quote_but_not_the_view(now):
    # A point lower on the total six hours ago, at prices that implied the same scores.
    (change,) = compare(now, {GAME: anchor(line=BookLine("DraftKings", -9.5, 220.5))})
    assert change.line_changed
    assert not change.lines_moved
    assert not change.quiet  # worth a line in the report all the same
    assert not compare(now, {GAME: anchor()})[0].line_changed


def test_a_move_of_polymarket_alone_counts(now):
    (change,) = compare(now, {GAME: anchor(total_gap=-1.5)})
    assert change.book_total == pytest.approx(0.0)
    assert change.market_total == pytest.approx(1.5, abs=0.15)
    assert change.lines_moved


def test_polymarket_moves_are_unknown_when_its_lines_could_not_be_read(now):
    (change,) = compare(now, {GAME: anchor(margin=-2.0, margin_gap=None, total_gap=None)})
    assert (change.market_margin, change.market_total) == (None, None)
    assert change.lines_moved  # the sportsbook still did
    thin = replace(now, games=[replace(now.games[0], margin_gap=None, total_gap=None)])
    (change,) = compare(thin, {GAME: anchor()})
    assert (change.market_margin, change.market_total) == (None, None)
    assert change.quiet


def test_games_without_an_earlier_scan_or_without_a_price_are_left_out(now):
    assert compare(now, {}) == []
    assert compare(now, {"nba-lal-okc-2026-12-06": anchor()}) == []
    unpriced = replace(now, games=[replace(now.games[0], model=None)])
    assert compare(unpriced, {GAME: anchor()}) == []


# --- the injury list -----------------------------------------------------------------

THEN = [
    Injury("hou", "hou1", "Scorer", "Day-To-Day", comment="questionable"),
    Injury("hou", "hou2", "Starter", "Out"),
    Injury("hou", "hou3", "Steady", "Out", comment="out again"),
    Injury("phx", "phx1", "Suns Scorer", "Out"),
    Injury("bos", "bos1", "A Celtic", "Out"),
]
NOW = [
    Injury("hou", "hou1", "Scorer", "Out", comment="ruled out"),
    Injury("hou", "hou3", "Steady", "Out", comment="still out", updated=T0),
    Injury("phx", "phx1", "Suns Scorer", "Out", out_for_season=True),
    Injury("phx", "phx4", "New Worry", "Day-To-Day"),
    Injury("bos", "bos2", "Another Celtic", "Out"),
]


def test_changes_of_status_are_listed_away_side_first_costliest_first(now):
    (change,) = compare(now, {GAME: anchor()}, THEN, NOW, settled("hou", "phx"))
    assert [(s.team, s.name) for s in change.statuses] == [
        ("phx", "Suns Scorer"),
        ("phx", "New Worry"),
        ("hou", "Scorer"),
        ("hou", "Starter"),
    ]
    season_over, worry, scorer, starter = change.statuses
    assert (season_over.before.out_for_season, season_over.after.out_for_season) == (False, True)
    assert (worry.before, worry.after.status) == (None, "Day-To-Day")
    assert (scorer.before.status, scorer.after.status) == ("Day-To-Day", "Out")
    assert (starter.before.status, starter.after) == ("Out", None)  # off the list: he is back
    # A new comment or timestamp alone is not a change, and Boston is not in this game.
    assert "Steady" not in {s.name for s in change.statuses}
    assert not change.quiet and not change.lines_moved


def test_each_change_carries_what_the_player_is_worth(now):
    (change,) = compare(now, {GAME: anchor()}, THEN, NOW, settled("hou", "phx"))
    worth = {s.name: s.absence for s in change.statuses}
    # Valued on the list he is on now: the Rockets are otherwise at full strength bar one.
    assert worth["Scorer"].margin > MARGIN_PER_QUALITY * 11.25
    assert worth["Scorer"].undecided is False
    # The man who came off the list is valued on the list he was last on.
    assert worth["Starter"].injury.status == "Out"
    assert worth["Starter"].margin == 0.0


def test_players_with_a_small_role_are_left_out_when_roles_are_known(now):
    rotations = settled("hou", "phx")
    for _ in range(5):  # a reserve who plays ten minutes a night
        rotations.update("hou", night("hou") + [line("hou", "hou9", 10, 4)])
    assert rotations.player("hou", "hou9").role == 10.0
    then = [Injury("hou", "hou9", "Reserve", "Day-To-Day")]
    (change,) = compare(now, {GAME: anchor()}, then, [], rotations)
    assert change.statuses == () and change.quiet
    (listed,) = compare(now, {GAME: anchor()}, then, [], rotations, min_role=5.0)[0].statuses
    assert listed.name == "Reserve"
    # A player the team has no minutes for is left out too, unless there are no rotations
    # to judge by, in which case every change is listed.
    stranger = [Injury("hou", "77", "Stranger", "Out")]
    assert compare(now, {GAME: anchor()}, [], stranger, rotations)[0].statuses == ()
    (listed,) = compare(now, {GAME: anchor()}, [], stranger)[0].statuses
    assert (listed.name, listed.absence) == ("Stranger", None)


SATURDAY_EVENING = T0 - timedelta(hours=10)  # the game is on Sunday the 6th


def word(comment: str, status: str = "Day-To-Day", *, hours_later: float = 0.0) -> list[Injury]:
    written = SATURDAY_EVENING + timedelta(hours=hours_later)
    return [Injury("hou", "hou1", "Scorer", status, updated=written, comment=comment)]


def test_a_change_is_a_change_in_how_he_stands_for_this_game(now):
    rotations = settled("hou", "phx")
    questionable = word("Scorer (illness) is questionable for Sunday's game against the Suns.")

    # Ruled out in the news while the list still shows him day-to-day.
    ruled_out = word("Scorer (illness) has been ruled out for Sunday's game.", hours_later=9)
    (change,) = compare(now, {GAME: anchor()}, questionable, ruled_out, rotations)
    (status,) = change.statuses
    assert (status.before.status, status.after.status) == ("Day-To-Day", "Day-To-Day")
    assert status.day.isoformat() == "2026-12-06"
    assert status.absence.standing == "out" and not change.quiet

    # The same word again, in a newer line or under another status: nothing to report.
    again = word("Scorer remains questionable for Sunday's game.", "Out", hours_later=9)
    (change,) = compare(now, {GAME: anchor()}, questionable, again, rotations)
    assert change.statuses == () and change.quiet

    # Out on the list both times, but now due back and probable for this game.
    was_out = word("Scorer (knee) has been ruled out for Friday's game.", "Out", hours_later=-30)
    due_back = word("Scorer (knee) is probable for Sunday's game.", "Out")
    (change,) = compare(now, {GAME: anchor()}, was_out, due_back, rotations)
    (status,) = change.statuses
    assert status.absence.standing == "probable"


def test_injury_changes_need_both_lists(now):
    rotations = settled("hou", "phx")
    for then, current in ((None, NOW), (THEN, None), (None, None)):
        (change,) = compare(now, {GAME: anchor()}, then, current, rotations)
        assert change.statuses == ()
