"""Hand-made box score lines for the player tests.

The standard team has eight players who share a game equally, thirty minutes
each. The first of them scores a point a minute and the rest two points every
five minutes, which makes 114 a night.
"""

from __future__ import annotations

import re

from nbapoly.espn import PlayerBox
from nbapoly.players import MARGIN_PER_QUALITY, TOTAL_PER_SCORING, PlayerSettings, Rotations

#: No prior: a player's rate is exactly what he has scored, which keeps the
#: arithmetic in the tests exact.
EXACT = PlayerSettings(prior_minutes=0.0)

#: What the standard team's scorer takes with him when he alone sits, in the
#: units of ``players.py``: the other seven go from 30 minutes to 240/7 each.
SCORER_QUALITY = 11.25
SCORER_SCORING = -18.0
#: The same with one of the others already out: six share the game without the
#: scorer, at 40 minutes each, and seven with him.
SHORT_HANDED_QUALITY = (30 * 240 / 7 - 6 * 12 * (40 - 240 / 7)) / 48
SHORT_HANDED_SCORING = -240 / 7 + 6 * 0.4 * (40 - 240 / 7)


_SWING = re.compile(r"让分 (\d+\.\d) 分，总分 ([+-]\d+\.\d) 分")


def says_swing(text: str, quality: float, scoring: float) -> bool:
    """Whether ``text`` puts a line-up change of this size into the reports' words.

    Compared as numbers, to the tenth of a point the words carry: a value
    that falls on a rounding edge may be worded either way.
    """
    found = _SWING.search(text)
    if found is None:
        return False
    margin, total = MARGIN_PER_QUALITY * quality, TOTAL_PER_SCORING * scoring
    return abs(float(found[1]) - margin) < 0.051 and abs(float(found[2]) - total) < 0.051


def line(
    team: str,
    athlete_id: str,
    minutes: float,
    points: float,
    *,
    reason: str | None = None,
) -> PlayerBox:
    """A box score line; zero minutes means he sat, by the coach's decision unless told otherwise."""
    played = minutes > 0
    return PlayerBox(
        team=team,
        athlete_id=athlete_id,
        name=f"Player {athlete_id}",
        starter=False,
        played=played,
        reason=None if played else (reason or "COACH'S DECISION"),
        minutes=float(minutes),
        points=points,  # type: ignore[arg-type]
    )


def ids(team: str, count: int = 8) -> list[str]:
    return [f"{team}{number}" for number in range(1, count + 1)]


def night(team: str, *, missing: tuple[str, ...] = ()) -> list[PlayerBox]:
    """The standard team's box score; a missing player's minutes are shared by the others."""
    playing = [athlete_id for athlete_id in ids(team) if athlete_id not in missing]
    minutes = 240.0 / len(playing)
    return [
        line(team, athlete_id, minutes, minutes * (1.0 if athlete_id == f"{team}1" else 0.4))
        for athlete_id in playing
    ]


def settled(*teams: str, games: int = 10, settings: PlayerSettings = EXACT) -> Rotations:
    """Rotations after ``games`` standard nights for each team."""
    rotations = Rotations(settings)
    for _ in range(games):
        for team in teams:
            rotations.update(team, night(team))
    return rotations


#: A short schedule between four standard teams (away side first), and who sat out which game.
SCHEDULE = [("phx", "hou"), ("lal", "bos"), ("hou", "lal"), ("bos", "phx"), ("hou", "bos"),
            ("phx", "lal")] * 3  # fmt: skip
#: Game 6 is the Rockets' fourth, at home to the Suns, and their first without their scorer.
SAT_OUT = {6: "hou1", 8: "hou1", 9: "phx1", 12: "hou1", 15: "phx1", 16: "bos1"}


def season_boxes() -> tuple[list[tuple[int, str, str, int, int]], dict[str, list[PlayerBox]]]:
    """The schedule as (number, away, home, away points, home points), and every box score.

    Box scores are keyed the way ``games.played`` numbers its games.
    """
    results, boxes = [], {}
    for number, (away, home) in enumerate(SCHEDULE):
        missing = (SAT_OUT[number],) if number in SAT_OUT else ()
        lines = night(away, missing=missing) + night(home, missing=missing)
        points = {
            team: round(sum(line.points for line in lines if line.team == team))
            for team in (away, home)
        }
        results.append((number, away, home, points[away], points[home]))
        boxes[str(1000 + number)] = lines
    return results, boxes
