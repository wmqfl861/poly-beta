"""Which of the day's headlines bear on a game.

News comes in the way injuries do: as something to check before a bet, not
as a correction to a probability. The backtest gave the model the night's
real line-up, which is more than any headline can say, and it still knew
nothing the closing line did not (``backtest.py``). What a headline can do
is explain why a line has moved, and name what the injury list does not
carry: a trade, a signing, a suspension, a coach fired.

The source is ESPN's news feed (``espn.py``). Only its reporting counts
("HeadlineNews", about five articles a day across the league), not previews,
recaps, video or features. A headline's topic is read off its wording with a
few patterns. Tried on the 151 headlines the 30 team feeds held on 2026-12-06,
five weeks of them, they sorted 84 into a topic and left 67 alone. None of
the 67 belonged in one. Five of the 84 did not: a feature on a player's past
injuries, a college player's "debut", an assistant coach who "returns", a
game won "missing starters", and a trade mentioned in passing. That is good
enough for a list a person reads with the headline in front of them. It is
not good enough to act on unread, so nothing here changes a recommendation.

Whom a headline concerns comes from ESPN's own filing, not from its words. A
headline about a player's fitness or a suspension belongs to the team the
player is with now, wherever else it was filed: "Trail Blazers rule Avdija out
vs. Timberwolves" is filed under both teams and says nothing about Minnesota.
A trade, a signing or a change of coach belongs to every team it is filed
under.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import timedelta
from typing import Iterable, Literal, Mapping

from .espn import Injury, NewsItem
from .polymarket import Game
from .scan import Scan
from .store import PlayerUsage

Topic = Literal["availability", "discipline", "move", "coach"]

#: ESPN's type for reporting, as against previews, recaps, video and features.
REPORTING = "HeadlineNews"

#: Topics that are about a player, and so belong to the team he is with.
PLAYER_TOPICS: frozenset[Topic] = frozenset({"availability", "discipline"})

#: How far back a headline is still worth a line in a report.
MAX_AGE = timedelta(hours=72)
#: Most headlines listed for one game.
PER_GAME = 6
#: A player who averages fewer minutes than this does not make a headline matter.
MIN_MINUTES = 15.0

_BODY = (
    "ankle|knee|hip|hamstring|calf|foot|back|illness|oblique|achilles|quad|groin|shoulder"
    "|wrist|hand|toe|heel|thumb|finger|elbow|neck|rib|ribs|concussion|rest|personal"
)
_AVAILABILITY = re.compile(
    # sitting out, in the forms headlines use; "calls out" and "blows out" are not among them
    r"\bruled? out\b|\brules? .{1,60}? out\b"
    r"|\bout (for|vs\.?|against|with|at least|another|indefinitely|until|through|\d)"
    r"|\bto out\b|\bout[,;]|\bout$|\b(sits?|sat|sitting) out\b"
    r"|\bto miss\b|\bmiss(es|ed)? (time|win|loss|games?|second|third|fourth|fifth|next|rest|remainder|\d)"
    r"|\bmissing (\d|a |an |month|week|starters)|\babsence\b"
    # injuries and their vocabulary
    r"|\b(injur(y|ies|ed)|surgery|undergo(es|ing)?|sprain(s|ed)?|strain(s|ed)?|fractur(e|es|ed)"
    r"|torn|tear|contusion|sore(ness)?|illness|concussion|re-?evaluated|sidelined|limps?|exits"
    r"|hurt(s|ing)?|pain|swelling|bruise|tightness|ACL|MCL|meniscus|rehab(bing)?"
    r"|season-ending|shut down|load management|minutes restriction|resting)\b"
    r"|\btight (" + _BODY + r")\b|\((" + _BODY + r")\)"
    # the injury report's own words
    r"|\b(questionable|doubtful|probable|downgrad(e|es|ed)|upgrad(e|es|ed)|MRI"
    r"|game-time decision|day-to-day|week-to-week|no call yet)\b"
    # coming back; "in return to Milwaukee" is a visit, "swats back at" an argument
    r"|(?<!in )\breturn(s|ing)?\b|\bexpect\w* .{0,40}\bback\b"
    r"|\bback (vs\.?|against|in (the )?lineup|from|on (the )?court)\b|\bback at .{0,20}practice\b"
    r"|\b(cleared|available|rejoins?|debut|activated)\b",
    re.IGNORECASE,
)
_DISCIPLINE = re.compile(
    r"\b(suspend(s|ed)?|suspension|ejected)\b|\bban(s|ned)?\b.{0,40}\bgames?\b", re.IGNORECASE
)
_MOVE = re.compile(
    r"\b(trad(e|es|ed|ing)|acquir(e|es|ed|ing)|waiv(e|es|ed|ing)|buyout|retires?|two-way|10-day)\b"
    r"|\bsign(s|ed|ing)\b(?! of)",
    re.IGNORECASE,
)
_COACH = re.compile(
    r"(?<!on )(?<!catches )(?<!catch )\bfires?\b(?! (up|back|away))|\bfired\b(?! up)|\bfiring\b"
    r"|\binterim\b|\bcoaching change\b"
    r"|\bcoach\w*\b.{0,60}\b(step(s|ping)? down|resign(s|ed)?|hir(e|es|ed|ing))\b"
    r"|\b(step(s|ping)? down|resign(s|ed)?|hir(e|es|ed|ing))\b.{0,60}\bcoach",
    re.IGNORECASE,
)
#: Tried in this order; the first to match names the topic. A firing or a
#: trade is named before the injury words a long headline may also carry.
_RULES: tuple[tuple[Topic, re.Pattern[str]], ...] = (
    ("coach", _COACH),
    ("move", _MOVE),
    ("discipline", _DISCIPLINE),
    ("availability", _AVAILABILITY),
)


def topic(item: NewsItem) -> Topic | None:
    """What a piece of reporting is about, if it is one of the things that move a line.

    None for anything that is not reporting, and for reporting about
    something else: a big night, a record, a fine, an argument.
    """
    if item.kind != REPORTING:
        return None
    for name, pattern in _RULES:
        if pattern.search(item.headline):
            return name
    return None


@dataclass(frozen=True)
class Headline:
    """A piece of news that bears on one game of a scan."""

    game: Game
    item: NewsItem
    topic: Topic
    #: The players it is filed under whom the tool knows, as (athlete id,
    #: name): for a player topic those with one of the game's two teams, for
    #: a team topic all of them.
    players: tuple[tuple[str, str], ...] = ()


def headlines(
    scan: Scan,
    items: Iterable[NewsItem],
    *,
    injuries: Iterable[Injury] | None = None,
    usage: Mapping[str, PlayerUsage] | None = None,
    max_age: timedelta = MAX_AGE,
    per_game: int = PER_GAME,
) -> list[Headline]:
    """The recent news about each game of ``scan``, games in scan order, newest first.

    ``usage`` and ``injuries`` say which team a player is with (the injury
    list wins: it follows a trade at once, the box scores only once he has
    played) and how much he plays. With neither, a headline about a player
    goes by the teams it is filed under, like any other.
    """
    team_of: dict[str, str] = {}
    if usage is not None:
        team_of.update({athlete_id: played.team for athlete_id, played in usage.items()})
    if injuries is not None:
        team_of.update({injury.athlete_id: injury.team for injury in injuries})

    recent: dict[str, tuple[NewsItem, Topic]] = {}
    for item in items:
        age = scan.taken_at - item.published
        said = topic(item)
        if said is not None and timedelta(0) <= age <= max_age:
            recent.setdefault(item.id, (item, said))
    ordered = sorted(
        recent.values(), key=lambda pair: (pair[0].published, pair[0].id), reverse=True
    )

    found: list[Headline] = []
    for scanned in scan.games:
        teams = {scanned.game.away, scanned.game.home}
        listed = 0
        for item, said in ordered:
            known = tuple(tagged for tagged in item.athletes if tagged[0] in team_of)
            if said in PLAYER_TOPICS and team_of:
                players = tuple(tagged for tagged in known if team_of[tagged[0]] in teams)
                concerned = any(_plays_enough(athlete_id, usage) for athlete_id, _ in players)
            else:
                players = known
                concerned = bool(teams.intersection(item.teams))
            if not concerned:
                continue
            found.append(Headline(scanned.game, item, said, players))
            listed += 1
            if listed >= per_game:
                break
    return found


def _plays_enough(athlete_id: str, usage: Mapping[str, PlayerUsage] | None) -> bool:
    """Whether a player's minutes make news of him matter; yes when they are not known.

    One the box scores have not seen this season is known only from the
    injury list, and may be a starter on his way back.
    """
    played = usage.get(athlete_id) if usage is not None else None
    return played is None or played.minutes >= MIN_MINUTES
