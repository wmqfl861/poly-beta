from datetime import date, datetime, timezone

import pytest

from nbapoly.availability import ABSENT, UNDECIDED, said_about, standing
from nbapoly.espn import Injury

#: Saturday 2026-12-05, 17:07 in New York: when most of Sunday's designations were written.
SATURDAY_EVENING = datetime(2026, 12, 5, 22, 7, tzinfo=timezone.utc)
SATURDAY, SUNDAY, MONDAY = date(2026, 12, 5), date(2026, 12, 6), date(2026, 12, 7)


def listed(status="Day-To-Day", comment=None, *, written=SATURDAY_EVENING, **fields) -> Injury:
    return Injury("hou", "1", "Someone", status, updated=written, comment=comment, **fields)


# --- the list's own status and flag --------------------------------------------------


@pytest.mark.parametrize(
    "status, fields, expected",
    [
        ("Out", {}, "out"),
        ("Suspension", {}, "out"),
        (" out ", {}, "out"),
        ("Day-To-Day", {}, "open"),
        ("Questionable", {}, "open"),  # anything not known to settle it leaves it open
        ("Day-To-Day", {"out_for_season": True}, "out"),
        # Out so far, but due back: ESPN flags a game-time decision and keeps the status.
        ("Out", {"game_time": True}, "open"),
        ("Out", {"game_time": True, "out_for_season": True}, "out"),
    ],
)
def test_without_news_of_the_game_the_flag_and_the_status_decide(status, fields, expected):
    assert standing(listed(status, **fields), SUNDAY) == expected
    assert standing(listed(status, **fields)) == expected  # no game in mind either


def test_which_standings_wait_and_which_count_as_missing():
    assert UNDECIDED == {"questionable", "open"}
    assert ABSENT == {"out", "doubtful"}


# --- lines of news as ESPN carried them on 2026-12-06 --------------------------------

#: (status, game-time flag, written, line of news, standing for Sunday the 6th, for Monday the 7th)
SEEN = [
    ("Day-To-Day", True, "2026-12-05T22:07Z",
     "Allen (oblique) is listed as questionable for Sunday's game versus Orlando.",
     "questionable", "open"),
    ("Day-To-Day", True, "2026-12-05T23:18Z",
     "Crawford (knee) is listed as questionable Sunday's game against Phoenix.",
     "questionable", "open"),
    ("Out", True, "2026-12-05T23:29Z",
     "Murray is questionable for Sunday's game against the Rockets due to return to "
     "competition reconditioning.",
     "questionable", "open"),
    ("Out", True, "2026-12-05T23:55Z",
     "Jakucionis (ankle) is listed as probable for Sunday's game against Utah.",
     "probable", "open"),
    ("Out", True, "2026-12-05T21:07Z",
     "Head coach Steve Kerr said Saturday that Curry (abdomen) will be listed as questionable "
     "for Monday's game against the Pelicans, Luca Evans of the San Francisco Chronicle reports.",
     "open", "questionable"),
    ("Day-To-Day", True, "2026-12-05T19:31Z",
     "Head coach Jamahl Mosley said Saturday that the plan is for Green (illness) to make his "
     "Pelicans debut in Monday's game against Golden State.",
     "open", "probable"),
    ("Out", False, "2026-12-05T22:10Z",
     "Ball (ankle) has been ruled out for Sunday's game against the Clippers.",
     "out", "out"),
    # Lines about games already played say nothing of the next one.
    ("Day-To-Day", True, "2026-12-03T05:38Z",
     "McConnell (hamstring) is out for Wednesday's game against Atlanta.",
     "open", "open"),
    ("Day-To-Day", True, "2026-12-05T07:00Z",
     "Dort (shoulder) won't return to Friday's game against the 76ers.",
     "open", "open"),
    ("Day-To-Day", True, "2026-12-06T04:12Z",
     "Reed (ankle) did not return to Saturday's 117-103 loss to Boston.",
     "open", "open"),
    ("Out", True, "2026-11-30T23:18Z",
     "Wagner (knee) has been ruled out for Wednesday's game against the Thunder.",
     "open", "open"),
    # A practice is not a game, and a transfer is not a designation.
    ("Day-To-Day", True, "2026-12-05T17:41Z",
     "Larsson (ankle) was a limited participant in Saturday's practice.",
     "open", "open"),
    ("Out", True, "2026-12-04T15:06Z",
     "Harris was assigned to the G League's Austin Spurs and recalled Thursday.",
     "open", "open"),
    # Cleared for a game long gone, and suspended since.
    ("Suspension", False, "2026-11-29T22:24Z",
     "Okpara (illness) is available for Friday's game against Toronto.",
     "out", "out"),
    # Nowhere near cleared, whatever the last three words say.
    ("Out", False, "2026-12-05T17:57Z",
     "Head coach Darko Rajakovic said Saturday that Barrett (hamstring) is progressing well in "
     "his recovery but still has a few more steps to complete before being cleared to play.",
     "out", "out"),
]  # fmt: skip


@pytest.mark.parametrize("status, flag, written, comment, sunday, monday", SEEN)
def test_lines_of_news_seen_on_the_list(status, flag, written, comment, sunday, monday):
    moment = datetime.fromisoformat(written.replace("Z", "+00:00"))
    injury = listed(status, comment, written=moment, game_time=flag)
    assert (standing(injury, SUNDAY), standing(injury, MONDAY)) == (sunday, monday)


# --- what a line can say, and of which game ------------------------------------------


@pytest.mark.parametrize(
    "comment, expected",
    [
        ("He has been ruled out for Sunday's game.", "out"),
        ("He is out for Sunday's game.", "out"),
        ("He won't play in Sunday's game.", "out"),
        ("He will not play in Sunday’s game.", "out"),  # a curly apostrophe
        ("He will miss Sunday's game.", "out"),
        ("He will sit out Sunday's game for rest.", "out"),
        ("He won't be available for Sunday's game.", "out"),
        ("He is not available for Sunday's game.", "out"),
        ("He is unavailable for Sunday's game.", "out"),
        ("He remains out for Sunday's game.", "out"),
        ("He is doubtful for Sunday's game.", "doubtful"),
        ("He is not expected to play in Sunday's game.", "doubtful"),
        ("He isn't expected to play in Sunday's game.", "doubtful"),
        ("He is unlikely to play in Sunday's game.", "doubtful"),
        ("He is questionable for Sunday's game.", "questionable"),
        ("He will be a game-time decision for Sunday's game.", "questionable"),
        ("He is iffy for Sunday's home tilt.", "questionable"),
        ("He is probable for Sunday's game.", "probable"),
        ("He is expected to play in Sunday's game.", "probable"),
        ("He is likely to play in Sunday's game.", "probable"),
        ("He is available for Sunday's game.", "available"),
        ("He will play in Sunday's game.", "available"),
        ("He will return for Sunday's game.", "available"),
        ("He has been cleared for Sunday's game.", "available"),
        ("He will start Sunday's game.", "available"),
        ("He will make his season debut in Sunday's game.", "available"),
        # The word nearest before the game is the one meant.
        ("He has been upgraded from questionable to probable for Sunday's game.", "probable"),
        ("He has been downgraded from questionable to out for Sunday's game.", "out"),
        ("Listed as questionable earlier, he has been ruled out for Sunday's game.", "out"),
        # Said after the game is named, when nothing is said before it.
        ("For Sunday's game against the Suns, he is questionable.", "questionable"),
        # Nothing about his chances, or nothing about a game.
        ("He scored 20 points in Sunday's game.", None),
        ("He is out of the walking boot ahead of Sunday's game.", None),
        ("He is questionable.", None),
        ("He will miss at least two weeks.", None),
        ("", None),
    ],
)
def test_what_a_line_says_of_the_game_it_names(comment, expected):
    assert said_about(comment, SATURDAY_EVENING, SUNDAY) == expected


def test_a_line_that_names_two_games_speaks_of_each():
    comment = "He was ruled out of Saturday's game and is questionable for Sunday's."
    assert said_about(comment, SATURDAY_EVENING, SATURDAY) == "out"
    assert said_about(comment, SATURDAY_EVENING, SUNDAY) == "questionable"
    assert said_about(comment, SATURDAY_EVENING, MONDAY) is None


@pytest.mark.parametrize(
    "comment, day, expected",
    [
        ("He won't play Sunday against the Suns.", SUNDAY, "out"),
        ("He is questionable Sunday.", SUNDAY, "questionable"),
        ("He won't play tonight.", SATURDAY, "out"),
        ("He is questionable for tonight.", SUNDAY, None),
        ("He will play tomorrow.", SUNDAY, "available"),
        ("He will play tomorrow.", SATURDAY, None),
        # A bare day is as often when something was said as when a game is played:
        # only what comes before it is about it.
        ("The coach said Saturday that he will be out Monday.", SATURDAY, None),
        ("The coach said Saturday that he will be out Monday.", MONDAY, "out"),
    ],
)
def test_a_day_named_on_its_own_counts_when_no_day_owns_a_game(comment, day, expected):
    assert said_about(comment, SATURDAY_EVENING, day) == expected


def test_a_day_that_owns_a_game_outranks_a_bare_one():
    comment = "The coach said Sunday he is questionable for Monday's game."
    assert said_about(comment, SATURDAY_EVENING, SUNDAY) is None
    assert said_about(comment, SATURDAY_EVENING, MONDAY) == "questionable"


@pytest.mark.parametrize(
    "written, day",
    [
        # Half past midnight in New York on Sunday: "Saturday's game" was last night's.
        (datetime(2026, 12, 6, 5, 30, tzinfo=timezone.utc), SATURDAY),
        # Late on Saturday evening it is tonight's.
        (datetime(2026, 12, 6, 3, 30, tzinfo=timezone.utc), SATURDAY),
        # On the Monday before, it is the coming Saturday's.
        (datetime(2026, 11, 30, 18, 0, tzinfo=timezone.utc), SATURDAY),
        # A week earlier still, it was another Saturday altogether.
        (datetime(2026, 11, 27, 18, 0, tzinfo=timezone.utc), date(2026, 11, 28)),
    ],
)
def test_a_weekday_means_the_one_nearest_the_day_the_line_was_written(written, day):
    comment = "He has been ruled out for Saturday's game."
    assert said_about(comment, written, day) == "out"
    other = SUNDAY if day == SATURDAY else SATURDAY
    assert said_about(comment, written, other) is None


def test_news_needs_a_date_and_a_game_to_be_read():
    ruled_out = "He has been ruled out for Sunday's game."
    assert standing(listed(comment=ruled_out), SUNDAY) == "out"
    assert standing(listed(comment=ruled_out)) == "open"  # which game is being asked about?
    assert standing(listed(comment=ruled_out, written=None), SUNDAY) == "open"
    assert standing(listed(comment=ruled_out), MONDAY) == "open"


def test_a_season_that_is_over_is_over_whatever_the_line_says():
    hopeful = listed("Out", "He is questionable for Sunday's game.", out_for_season=True)
    assert standing(hopeful, SUNDAY) == "out"
