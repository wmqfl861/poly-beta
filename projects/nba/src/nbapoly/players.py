"""What a team gains or loses, in points, with the players it has tonight.

The team ratings follow results slowly, so they know a team as it has usually
lined up lately. A sportsbook line knows who plays tonight. This module
estimates the difference from box scores alone, and it is fitted to the line
rather than to results: the question it answers is "how far does the market
move a line when this player sits", which is what the tool needs in order to
tell whether a piece of injury news is already in a price.

Every player carries three numbers, each learned only from games already
played:

* ``usual``: his minutes per team game lately, games he missed counted as
  zero. This is the line-up the team's recent results were made with.
* ``role``: the minutes he plays when he is fit to. Games he sat out by the
  coach's choice count as zero; games he missed do not count at all.
* ``rate``: his points per minute, pulled toward the league's rate until he
  has played enough for it to mean something.

For a given set of available players, the game's minutes are shared out among
them starting from their roles, and the line-up then differs from the usual
one in two ways:

* ``quality``: the sum over players of points per game (role x rate) times
  the change in his share of a game. It moves the margin.
* ``scoring``: the sum over players of points per minute times the change in
  his minutes. It moves the total.

Measured on 2026-12-06 on two sets of games (``python -m nbapoly backtest``
with ``--season 2026`` and ``--season 2027`` reproduces it): the 1,069 games
of 2025-26 that ESPN still has a sportsbook line for, and the 269 games of
2026-27 played once the ratings had settled.

* The closing spread sits 0.27 +/- 0.01 points from the team model for every
  point of quality in 2025-26 and 0.31 +/- 0.02 in 2026-27. Weighed by their
  precision the two give 0.28, the value used. Allowing for the line-up takes
  the gap between closing line and team model from 3.92 points root mean
  square to 2.98, and from 3.20 to 2.38.
* The closing total moves 0.25 +/- 0.02 and 0.29 +/- 0.04 points for every
  point of scoring; 0.26 is used.
* Of the margin adjustment, 0.88 +/- 0.17 turns up in the final margin in
  2025-26 (0.73 +/- 0.44 in 2026-27): it is real, and most of it at least.
* As it should, the adjusted model says nothing the closing line does not
  already know: where the two differ, results side with the model by -0.07
  +/- 0.15 and -0.60 +/- 0.35 of the difference.
* What it does show is how much of this is news: 0.43 +/- 0.02 of the margin
  adjustment in 2025-26, and 0.60 +/- 0.09 in 2026-27, was not in the opening
  line and had arrived by the close.

By this measure the league's highest scorers are worth three and a half to
five and a half points of margin each, a good second option between one and
two, and a role player next to nothing.

A player with no minutes for his team this season, because he was traded
since his last game or has been out since before it began, is valued in the
role he had where he last played: with another team this season, failing that
with any team the season before. He counts as an addition to his team's usual
line-up, which has done without him. A team stops counting on a player as soon
as the injury list shows him with another.

Scoring is a crude measure of a player. It undervalues a defender or a
playmaker, and it has no idea who guards whom. It is here because it is the
measure the box scores on hand support, not because it is a good one.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Iterable, Mapping, Sequence

from .availability import ABSENT, UNDECIDED, Standing, standing
from .espn import EspnGame, Injury, PlayerBox

#: Points of home margin per point of line-up quality gained over the usual line-up.
MARGIN_PER_QUALITY = 0.28
#: Points of game total per point of line-up scoring gained over the usual line-up.
TOTAL_PER_SCORING = 0.26

#: Player-minutes in a regulation game.
TEAM_MINUTES = 240.0

#: A player still counts as with the team if he was fit to play in one of
#: its last few games. Longer than that and he has more likely left, or is on
#: the injury list, which says so itself.
ACTIVE_WITHIN = 3


@dataclass(frozen=True)
class PlayerSettings:
    #: Share of the way ``usual`` moves toward each new game's minutes; the
    #: pace at which the team ratings themselves follow results.
    usual_rate: float = 0.05
    #: Share of the way ``role`` moves toward each new game's minutes.
    role_rate: float = 0.2
    #: Minutes of league-average scoring mixed into every player's rate.
    prior_minutes: float = 150.0
    #: Most minutes a player is projected for.
    minutes_cap: float = 42.0
    #: League points per player-minute before any game is seen (113 a team over 240 minutes).
    league_rate: float = 0.47

    def __post_init__(self) -> None:
        for name in ("usual_rate", "role_rate"):
            if not 0.0 < getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in (0, 1], got {getattr(self, name)}")
        if self.prior_minutes < 0:
            raise ValueError("prior_minutes must be >= 0")
        if self.minutes_cap <= 0:
            raise ValueError("minutes_cap must be positive")


@dataclass(frozen=True)
class PlayerForm:
    """What is known of a player with a team, before its next game."""

    athlete_id: str
    name: str
    team: str
    usual: float  # minutes per team game lately, missed games as zero
    role: float | None  # minutes when fit to play; None until he has been
    rate: float  # points per minute
    games: int  # games played for this team

    @property
    def points(self) -> float | None:
        """Points he scores in a game he plays his usual part in."""
        return None if self.role is None else self.role * self.rate


@dataclass(frozen=True)
class Shift:
    """How a line-up differs from the team's usual one."""

    quality: float
    scoring: float


@dataclass(frozen=True)
class Absence:
    """A player on the injury list, and what his sitting out costs."""

    injury: Injury
    form: PlayerForm | None
    #: How the list leaves him for the game in question (``availability.py``).
    standing: Standing
    #: Points of margin his team loses when he sits rather than plays; None
    #: when he has no minutes on record with this team.
    margin: float | None
    #: Change to the game's total when he sits; negative means fewer points.
    total: float | None

    @property
    def undecided(self) -> bool:
        """Whether it is a coin toss that he plays."""
        return self.standing in UNDECIDED

    @property
    def carried(self) -> bool:
        """Whether his cost rests on a role he had elsewhere or in an earlier season.

        True of a player who has yet to play for this team this season: the
        number is a guess at the part he will play, not a record of it.
        """
        return self.margin is not None and self.form is not None and self.form.games == 0


def fit_to_play(line: PlayerBox) -> bool:
    """Whether a box score line shows the player was available that night.

    He was if he played, or if he sat by the coach's decision. A line with any
    other reason is an injured or suspended player in street clothes.
    """
    return line.played or (line.reason is not None and "COACH" in line.reason.upper())


class _State:
    __slots__ = ("name", "weighted", "role", "games", "idle", "seen")

    def __init__(self, name: str) -> None:
        self.name = name
        self.weighted = 0.0  # running average of minutes, before its early bias is taken out
        self.role: float | None = None
        self.games = 0
        self.idle = 0  # team games in a row he was not fit for
        self.seen = 0  # when he was last fit to play, as a count of the games learned from


class Rotations:
    """Minutes and scoring of every player seen so far, by team.

    One season's games at a time: the usual line-up is the one the team's
    results this season were made with. ``earlier`` is the season before, and
    is asked one thing only, by ``joined_by``: what part a player took who has
    not played in this one.
    """

    def __init__(
        self, settings: PlayerSettings = PlayerSettings(), earlier: "Rotations | None" = None
    ) -> None:
        self.settings = settings
        self.earlier = earlier
        self._teams: dict[str, dict[str, _State]] = {}
        self._team_games: dict[str, int] = {}
        #: Minutes and points of each player, across every team he has played for.
        self._tally: dict[str, list[float]] = {}
        self._league = [0.0, 0.0]
        self._clock = 0  # team games learned from so far

    @classmethod
    def fit(
        cls,
        games: Iterable[EspnGame],
        boxes: Mapping[str, Sequence[PlayerBox]],
        settings: PlayerSettings = PlayerSettings(),
        earlier: "Rotations | None" = None,
    ) -> "Rotations":
        """Rotations after every game in ``games`` that has a box score, in order of tip-off."""
        rotations = cls(settings, earlier)
        for game in sorted(games, key=lambda g: (g.start, g.espn_id)):
            lines = boxes.get(game.espn_id)
            if lines:
                rotations.update_game(game, lines)
        return rotations

    def update_game(self, game: EspnGame, lines: Sequence[PlayerBox]) -> None:
        """Learn from one finished game: both teams' box score lines."""
        for team in (game.home, game.away):
            self.update(team, [line for line in lines if line.team == team])

    def update(self, team: str, lines: Iterable[PlayerBox]) -> None:
        """Learn from one finished game of ``team``."""
        s = self.settings
        roster = self._teams.setdefault(team, {})
        self._team_games[team] = self._team_games.get(team, 0) + 1
        self._clock += 1
        seen: set[str] = set()
        for line in lines:
            state = roster.get(line.athlete_id)
            if state is None:
                state = roster[line.athlete_id] = _State(line.name)
            state.name = line.name
            seen.add(line.athlete_id)
            minutes = line.minutes if line.played else 0.0
            state.weighted += s.usual_rate * (minutes - state.weighted)
            if fit_to_play(line):
                state.role = (
                    minutes
                    if state.role is None
                    else state.role + s.role_rate * (minutes - state.role)
                )
                state.idle = 0
                state.seen = self._clock
            else:
                state.idle += 1
            if minutes > 0:
                state.games += 1
                tally = self._tally.setdefault(line.athlete_id, [0.0, 0.0])
                tally[0] += minutes
                tally[1] += line.points
                self._league[0] += minutes
                self._league[1] += line.points
        for athlete_id, state in roster.items():
            if athlete_id not in seen:
                state.weighted *= 1.0 - s.usual_rate
                state.idle += 1

    # --- what is known of the players ---------------------------------------

    def rate(self, athlete_id: str) -> float:
        """A player's points per minute, pulled toward the league's rate."""
        s = self.settings
        league_minutes, league_points = self._league
        league = (league_points + s.league_rate * TEAM_MINUTES) / (league_minutes + TEAM_MINUTES)
        minutes, points = self._tally.get(athlete_id, (0.0, 0.0))
        weight = minutes + s.prior_minutes
        return league if weight <= 0 else (points + s.prior_minutes * league) / weight

    def player(self, team: str, athlete_id: str) -> PlayerForm | None:
        state = self._teams.get(team, {}).get(athlete_id)
        if state is None:
            return None
        return PlayerForm(
            athlete_id=athlete_id,
            name=state.name,
            team=team,
            usual=self._usual(team, state),
            role=state.role,
            rate=self.rate(athlete_id),
            games=state.games,
        )

    def joined_by(self, team: str, newcomers: Mapping[str, str]) -> "Rotations":
        """These rotations with players new to ``team`` on its books, in the roles they last had.

        ``newcomers`` maps athlete id to name. One who has been fit to play
        for the team this season keeps the role he has with it, whatever it
        is. Any other is given the role he had where he last played: this
        season if he has played in it, otherwise the season before, and then
        his scoring of that season comes with him. One never seen changes
        nothing. The result shares everything else with these rotations and
        is for reading only.
        """
        roster = self._teams.get(team, {})
        carried: dict[str, _State] = {}
        scoring: dict[str, list[float]] = {}
        for athlete_id, name in newcomers.items():
            known = roster.get(athlete_id)
            if known is not None and known.role is not None:
                continue
            role = self._last_role(athlete_id)
            if role is None and self.earlier is not None:
                role = self.earlier._last_role(athlete_id)
                if athlete_id not in self._tally and athlete_id in self.earlier._tally:
                    scoring[athlete_id] = self.earlier._tally[athlete_id]
            if role:
                state = carried[athlete_id] = _State(name)
                state.role = role
        if not carried:
            return self
        view = Rotations(self.settings, self.earlier)
        view._teams = {**self._teams, team: {**roster, **carried}}
        view._team_games = self._team_games
        view._tally = {**self._tally, **scoring} if scoring else self._tally
        view._league = self._league
        view._clock = self._clock
        return view

    def _last_role(self, athlete_id: str) -> float | None:
        """A player's role with the team he was last fit to play for; None if he never was."""
        last: _State | None = None
        for states in self._teams.values():
            state = states.get(athlete_id)
            if state is not None and state.role is not None:
                if last is None or state.seen > last.seen:
                    last = state
        return None if last is None else last.role

    def players(self, team: str) -> list[PlayerForm]:
        """Everyone seen with ``team``, biggest usual minutes first."""
        forms = [self.player(team, athlete_id) for athlete_id in self._teams.get(team, {})]
        return sorted((f for f in forms if f is not None), key=lambda f: (-f.usual, f.name))

    def active(self, team: str) -> set[str]:
        """Players taken to be with the team now: fit to play in one of its last few games."""
        return {
            athlete_id
            for athlete_id, state in self._teams.get(team, {}).items()
            if state.role is not None and state.idle < ACTIVE_WITHIN
        }

    # --- line-ups ------------------------------------------------------------

    def minutes(self, team: str, available: Iterable[str]) -> dict[str, float]:
        """Minutes each available player is projected for.

        Everyone starts from his role. Whatever that leaves of the game
        unfilled is shared out equally among them, and an overfull game is
        trimmed the same way; nobody goes above the cap or below zero. Equal
        shares mean a missing starter's minutes go mostly to the bench in
        relative terms, which fits the line better than stretching every
        role by the same factor (``backtest`` gap 2.37 against 2.46).
        """
        roster = self._teams.get(team, {})
        cap = self.settings.minutes_cap
        minutes: dict[str, float] = {
            athlete_id: role
            for athlete_id in set(available)
            if athlete_id in roster and (role := roster[athlete_id].role)
        }
        for _ in range(len(minutes) + 1):
            unfilled = TEAM_MINUTES - sum(minutes.values())
            if abs(unfilled) < 1e-9:
                break
            if unfilled > 0:
                free = [a for a, played in minutes.items() if played < cap - 1e-9]
            else:
                free = [a for a, played in minutes.items() if played > 1e-9]
            if not free:
                break
            share = unfilled / len(free)
            for athlete_id in free:
                minutes[athlete_id] = min(cap, max(0.0, minutes[athlete_id] + share))
        return minutes

    def shift(self, team: str, available: Iterable[str]) -> Shift:
        """How the line-up of ``available`` players differs from the team's usual one."""
        roster = self._teams.get(team, {})
        minutes = self.minutes(team, available)
        quality = scoring = 0.0
        for athlete_id, state in roster.items():
            change = minutes.get(athlete_id, 0.0) - self._usual(team, state)
            rate = self.rate(athlete_id)
            scoring += rate * change
            quality += (state.role or 0.0) * rate * change / 48.0
        return Shift(quality, scoring)

    def absence(
        self, team: str, athlete_id: str, others: Iterable[str]
    ) -> tuple[float, float] | None:
        """What it costs ``team`` when a player sits, given the ``others`` available.

        Returns the points of margin the team loses and the change to the
        game's total, or None when the player has no minutes on record with
        the team. The margin is never counted as a gain: a starter who scores
        little would otherwise look like an improvement to lose, which says
        more about measuring players by their scoring than about him.
        """
        state = self._teams.get(team, {}).get(athlete_id)
        if state is None or not state.role:
            return None
        without = set(others) - {athlete_id}
        playing = self.shift(team, without | {athlete_id})
        sitting = self.shift(team, without)
        margin = max(0.0, MARGIN_PER_QUALITY * (playing.quality - sitting.quality))
        total = TOTAL_PER_SCORING * (sitting.scoring - playing.scoring)
        return margin, total

    def _usual(self, team: str, state: _State) -> float:
        games = self._team_games.get(team, 0)
        seen = 1.0 - (1.0 - self.settings.usual_rate) ** games
        return state.weighted / seen if seen > 0 else 0.0


def margin_effect(home: Shift, away: Shift) -> float:
    """Points the home margin moves for tonight's two line-ups."""
    return MARGIN_PER_QUALITY * (home.quality - away.quality)


def total_effect(home: Shift, away: Shift) -> float:
    """Points the total moves for tonight's two line-ups, before the usual level is taken out.

    Line-ups run a little short of the usual scoring on an average night, so
    whoever uses this for a forecast should subtract what it has averaged.
    """
    return TOTAL_PER_SCORING * (home.scoring + away.scoring)


def team_absences(
    rotations: Rotations, team: str, injuries: Iterable[Injury], day: date | None = None
) -> list[Absence]:
    """Every listed player of ``team`` with what his absence costs, costliest first.

    ``day`` is the date of the game in question, as the United States counts
    it; with it, a line of news about that game outranks the list's status.
    Each cost is worked out with the players who are out or doubtful missing
    and everyone else playing. Players whose cost is not known come last.

    The list also says who is with which team now. A player it shows with
    ``team`` who has not played for it this season is valued in the role he
    last had (``Rotations.joined_by``), and one it shows with another team no
    longer counts as with this one.
    """
    everyone = list(injuries)
    listed = [injury for injury in everyone if injury.team == team]
    left = {injury.athlete_id for injury in everyone if injury.team != team}
    rotations = rotations.joined_by(team, {injury.athlete_id: injury.name for injury in listed})
    standings = {injury.athlete_id: standing(injury, day) for injury in listed}
    missing = {athlete_id for athlete_id, said in standings.items() if said in ABSENT}
    with_team = (rotations.active(team) - left) | {injury.athlete_id for injury in listed}
    available = with_team - missing
    absences = []
    for injury in listed:
        cost = rotations.absence(team, injury.athlete_id, available)
        absences.append(
            Absence(
                injury=injury,
                form=rotations.player(team, injury.athlete_id),
                standing=standings[injury.athlete_id],
                margin=None if cost is None else cost[0],
                total=None if cost is None else cost[1],
            )
        )
    return sorted(absences, key=lambda a: (a.margin is None, -(a.margin or 0.0), a.injury.name))
