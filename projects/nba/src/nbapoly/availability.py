"""Read an injury-list entry as a player's standing for one particular game.

ESPN's list says three things about a player: a status ("Out", "Day-To-Day",
"Suspension"), a flag for a game-time decision, and a line of news that
usually names the game it is about: "Allen (oblique) is listed as questionable
for Sunday's game versus Orlando."

The status alone misleads in both directions. On 2026-12-06 the list had 93
players. Of the 77 shown as "Out", 6 carried the game-time flag: they had been
out and were due back, among them Stephen Curry ("will be listed as
questionable for Monday's game") and Dejounte Murray ("questionable for
Sunday's game"). Of the 15 shown as "Day-To-Day", 5 had a line of news saying
they were out, each of them about a game already played. None of the "Out"
players without the flag was expected back within two days.

So the line of news is believed when it names the day of the game in question,
and the flag and the status otherwise. Free text can be misread ("has a few
more steps to complete before being cleared to play"), which is why a line
that names no game day is not used at all: such a line never has to settle
anything, because the flag is there to fall back on.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from .espn import Injury

#: How a player stands for a game, from surely missing it to surely playing.
#: "open" is a game-time decision nobody has put a word on yet.
Standing = Literal["out", "doubtful", "questionable", "probable", "available", "open"]

#: Standings that leave it a coin toss whether he plays.
UNDECIDED: frozenset[str] = frozenset({"questionable", "open"})
#: Standings counted as not playing when a line-up is projected.
ABSENT: frozenset[str] = frozenset({"out", "doubtful"})

#: News lines name game days as the United States calls them, and so do
#: Polymarket's game slugs: a game tipping off at 00:00 UTC on the 7th is
#: "Sunday's game" of the 6th.
EASTERN = ZoneInfo("America/New_York")

#: Statuses that settle the matter when nothing more specific is known.
_SETTLED = frozenset({"out", "suspension"})

_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_DAY = r"(?P<day>" + "|".join(_WEEKDAYS) + r")"
#: "Sunday's game", "Saturday's 117-103 loss", "for Friday's": a day that owns
#: anything but a practice.
_GAME_OF_DAY = re.compile(
    _DAY + r"['’]s(?!\s+(?:practice|shootaround|workout|session|walkthrough|scrimmage|film))",
    re.IGNORECASE,
)
#: Any other mention of a day, or of today and tomorrow.
_ANY_DAY = re.compile(
    r"\b(?:"
    + _DAY
    + r"|(?P<today>tonight|today|this evening|this afternoon)|(?P<next>tomorrow))\b",
    re.IGNORECASE,
)

#: What a line of news can say, most specific wording first: within one
#: standing, and across them, a longer phrase must be tried before a shorter
#: one it contains ("won't be available" before "available").
_SAYS = re.compile(
    r"(?P<out>ruled out|\bis out\b(?! of)|\bout for\b|remains? out|will be out"
    r"|won['’]t play|will not play|won['’]t suit up|will not suit up"
    r"|won['’]t be available|will not be available|\bnot available\b|\bunavailable\b"
    r"|will miss|will sit\b|won['’]t return|will not return|did not return|didn['’]t return"
    r"|will be held out|been shut down|\bsuspended\b)"
    r"|(?P<doubtful>\bdoubtful\b|not expected to play|isn['’]t expected to play|unlikely to play)"
    r"|(?P<questionable>\bquestionable\b|game-time (?:decision|call)|\biffy\b)"
    r"|(?P<probable>\bprobable\b|expected to play|expects to play|likely to play"
    r"|plan is for|on track to (?:play|return))"
    r"|(?P<available>\bavailable\b|will play|will return|will suit up|good to go"
    r"|been cleared|cleared to play|will start|will be active|off the injury report"
    r"|will make his)",
    re.IGNORECASE,
)


def standing(injury: Injury, day: date | None = None) -> Standing:
    """How ``injury`` leaves the player for his team's game on ``day``.

    ``day`` is the game's date in the United States. Without it, or without a
    line of news about that game, the list's flag and status decide.
    """
    if injury.out_for_season:
        return "out"
    if day is not None and injury.comment and injury.updated is not None:
        said = said_about(injury.comment, injury.updated, day)
        if said is not None:
            return said
    if injury.game_time:
        return "open"
    return "out" if injury.status.strip().lower() in _SETTLED else "open"


def said_about(comment: str, written: datetime, day: date) -> Standing | None:
    """What a line of news written at ``written`` says of the game on ``day``.

    None when it names another game or none, or says nothing of his chances.
    Where a line names several games, what is said of each is what stands
    nearest before its name: "ruled out of Wednesday's game, is questionable
    for Friday's".
    """
    wrote_on = written.astimezone(EASTERN).date()
    says = [(match.start(), match.lastgroup) for match in _SAYS.finditer(comment)]
    games, owned = _games_named(comment, wrote_on)
    for index, (position, about) in enumerate(games):
        if about != day:
            continue
        earliest = games[index - 1][0] if index else -1
        latest = games[index + 1][0] if index + 1 < len(games) else len(comment)
        before = [said for at, said in says if earliest < at < position]
        if before:
            return before[-1]  # type: ignore[return-value]
        # "For Sunday's game he is questionable." A bare day gets no such
        # reading: "said Saturday that he will be out Monday" is not about Saturday.
        after = [said for at, said in says if position < at < latest]
        if owned and after:
            return after[0]  # type: ignore[return-value]
    return None


def _games_named(comment: str, wrote_on: date) -> tuple[list[tuple[int, date]], bool]:
    """Where in ``comment`` a game day is named and which date each is, in order.

    Days that own a game ("Sunday's game") are the ones meant, and the second
    value says that such were found. Only when there is none does a bare day
    count ("out Sunday", "won't play tonight"), since a bare day is as often
    when something was said as when a game is played.
    """
    owned = [
        (match.start(), _date_of(match.group("day"), wrote_on))
        for match in _GAME_OF_DAY.finditer(comment)
    ]
    if owned:
        return owned, True
    named = []
    for match in _ANY_DAY.finditer(comment):
        if match.group("day"):
            named.append((match.start(), _date_of(match.group("day"), wrote_on)))
        else:
            ahead = 1 if match.group("next") else 0
            named.append((match.start(), wrote_on + timedelta(days=ahead)))
    return named, False


def _date_of(weekday: str, wrote_on: date) -> date:
    """The date a weekday in a line of news means: yesterday at the earliest, five days on at most."""
    wanted = _WEEKDAYS.index(weekday.lower())
    for ahead in range(-1, 6):
        candidate = wrote_on + timedelta(days=ahead)
        if candidate.weekday() == wanted:
            return candidate
    raise AssertionError("seven days in a row cover every weekday")
