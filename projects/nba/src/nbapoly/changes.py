"""What moved between two scans of the same games.

A line that has moved, next to an injury list that has changed, is the
quickest way to see whether a piece of news is in the prices yet. Half of
what a line-up is worth reaches the sportsbook line only after it opens
(``players.py``), and when it does, the sportsbook and Polymarket do not move
in the same second. This module lays the three movements side by side for
each game: the sportsbook line, Polymarket's own central lines, and the
injury list, with what each changed player is worth.

It says what moved. Whether a price has yet to follow is for the reader to
judge: the list does not say how likely a doubtful player was to play, so how
far a line should have moved on his being ruled out cannot be computed, only
bounded by what his absence costs in full.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Iterable, Mapping

from .availability import Standing, standing
from .espn import BookLine, Injury
from .players import Absence, Rotations, team_absences
from .polymarket import Game
from .scan import Scan, game_day
from .store import Anchor

#: Movements of a line smaller than this, in points, are quote noise.
MOVED = 0.25


@dataclass(frozen=True)
class StatusChange:
    """A player who stands differently for the game than he did at the earlier scan."""

    team: str
    name: str
    #: His entry at the earlier scan and now; None where he was not on the list.
    before: Injury | None
    after: Injury | None
    #: What his sitting out costs, from the list he was last on; None if unknown.
    absence: Absence | None
    #: The day of the game, which his standing is read for.
    day: date | None = None


@dataclass(frozen=True)
class GameChange:
    game: Game
    #: When the scan this is compared with was taken.
    since: datetime
    #: The anchors' lines; None after (and the line columns of the earlier
    #: anchor only the fair value's) when the game is priced from our own
    #: model (``ownmodel``), which has no line of its own to move.
    line_before: BookLine
    line_after: BookLine | None
    #: Points the sportsbook's expected home margin and total have moved,
    #: reading each line together with its prices. A book often moves a line
    #: half a point or a point and shifts the prices the other way, which
    #: leaves what it expects where it was.
    book_margin: float
    book_total: float
    #: Points Polymarket's central lines have moved; None when they were not
    #: readable at one of the two scans.
    market_margin: float | None
    market_total: float | None
    statuses: tuple[StatusChange, ...] = ()

    @property
    def line_changed(self) -> bool:
        """Whether the sportsbook quotes a different spread or total than it did."""
        before, after = self.line_before, self.line_after
        if after is None:
            return False
        return (before.home_spread, before.total) != (after.home_spread, after.total)

    @property
    def lines_moved(self) -> bool:
        """Whether either side expects something different from before."""
        moves = (self.book_margin, self.book_total, self.market_margin, self.market_total)
        return any(move is not None and abs(move) >= MOVED for move in moves)

    @property
    def quiet(self) -> bool:
        """Whether nothing worth a line in a report has happened."""
        return not self.lines_moved and not self.line_changed and not self.statuses


def compare(
    scan: Scan,
    earlier: Mapping[str, Anchor],
    injuries_then: Iterable[Injury] | None = None,
    injuries_now: Iterable[Injury] | None = None,
    rotations: Rotations | None = None,
    *,
    min_role: float = 15.0,
) -> list[GameChange]:
    """Set each priced game of ``scan`` against its earlier anchor.

    ``earlier`` maps a game's slug to the anchor of the scan to compare with;
    games without one are left out. Injury list changes are reported only
    when both lists are given, and only for players whose role is at least
    ``min_role`` minutes when ``rotations`` can tell. A change is a change in
    how the player stands for this game: a fresh line of news that says the
    same as the last one is not reported.
    """
    then = list(injuries_then) if injuries_then is not None else None
    now = list(injuries_now) if injuries_now is not None else None
    changes = []
    for scanned in scan.games:
        anchor = earlier.get(scanned.game.slug)
        if anchor is None or scanned.model is None:
            continue
        if scanned.line is None and scanned.own is None:
            continue
        margin_now = scanned.model.mu_home - scanned.model.mu_away
        total_now = scanned.model.mu_home + scanned.model.mu_away
        margin_then = anchor.mu_home - anchor.mu_away
        total_then = anchor.mu_home + anchor.mu_away
        market_margin = market_total = None
        if scanned.margin_gap is not None and anchor.margin_gap is not None:
            market_margin = (margin_now + scanned.margin_gap) - (margin_then + anchor.margin_gap)
        if scanned.total_gap is not None and anchor.total_gap is not None:
            market_total = (total_now + scanned.total_gap) - (total_then + anchor.total_gap)
        statuses: tuple[StatusChange, ...] = ()
        if then is not None and now is not None:
            statuses = tuple(
                change
                for team in (scanned.game.away, scanned.game.home)
                for change in _status_changes(
                    team, then, now, rotations, min_role, game_day(scanned.game)
                )
            )
        changes.append(
            GameChange(
                game=scanned.game,
                since=anchor.taken_at,
                line_before=anchor.line,
                line_after=scanned.line,
                book_margin=margin_now - margin_then,
                book_total=total_now - total_then,
                market_margin=market_margin,
                market_total=market_total,
                statuses=statuses,
            )
        )
    return changes


def _said(injury: Injury | None, day: date | None) -> tuple[Standing, bool] | None:
    """What the list says of a player for the game, leaving out everything that is only commentary."""
    return None if injury is None else (standing(injury, day), injury.out_for_season)


def _status_changes(
    team: str,
    then: list[Injury],
    now: list[Injury],
    rotations: Rotations | None,
    min_role: float,
    day: date | None,
) -> list[StatusChange]:
    before = {injury.athlete_id: injury for injury in then if injury.team == team}
    after = {injury.athlete_id: injury for injury in now if injury.team == team}
    worth_then: dict[str, Absence] = {}
    worth_now: dict[str, Absence] = {}
    if rotations is not None:
        worth_then = {a.injury.athlete_id: a for a in team_absences(rotations, team, then, day)}
        worth_now = {a.injury.athlete_id: a for a in team_absences(rotations, team, now, day)}
    changes = []
    for athlete_id in sorted(before.keys() | after.keys()):
        was, is_ = before.get(athlete_id), after.get(athlete_id)
        if _said(was, day) == _said(is_, day):
            continue
        absence = worth_now.get(athlete_id) or worth_then.get(athlete_id)
        if rotations is not None:
            role = absence.form.role if absence is not None and absence.form is not None else None
            if role is None or role < min_role:
                continue
        entry = is_ if is_ is not None else was
        assert entry is not None
        changes.append(StatusChange(team, entry.name, was, is_, absence, day))
    return sorted(
        changes, key=lambda c: (-((c.absence.margin or 0.0) if c.absence else 0.0), c.name)
    )
