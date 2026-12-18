"""Second version, totals rebuilt ("model B"): team pace and efficiency as the base.

Gate 1 failed the first second-version game model on totals: totals added up
from the players' box-score values wandered by 8 to 10 points from season to
season (``docs/results/gate1.md``). This model starts from the teams instead,
and lets the players say only how tonight's line-up differs from the usual
one. ``docs/preregistration/totals-b.md`` registers how it is tested: on games
from 2026-12-07 only, none of which existed when it was built.

* **League.** Possessions per 48 minutes and points per 100 possessions, each
  moved a share ``league_rate`` of every game's surprise.
* **Teams.** Each team's pace (possessions above the league's) and its offence
  and defence (points per 100 possessions scored and allowed above the
  league's), corrected for the opponent: after every game each moves a share
  (``pace_rate``, ``efficiency_rate``) of how far the game was from what was
  expected of it. ``season_carry`` of every team number survives the summer.
* **Base total** = (league pace + both teams' pace) x (twice the league
  efficiency + both teams' offence and defence) / 100, plus the recent average
  of points scored after regulation.
* **Line-up.** The first version's line-up term (:mod:`nbapoly.players`): the
  points per minute of the players available tonight against the team's usual
  minutes, times ``TOTAL_PER_SCORING``, less its running average this season.
* **Calibration.** At the start of every month the closing totals of the
  latest ``calibration_games`` games are regressed on [1, base total, line-up
  term, playoff game, sides on the second night of a back-to-back]; the
  forecast is the fitted combination.

Everything walks forward: a game is forecast from the days before it, and a
forecast for a moment before tip-off (gate 2) from the games that had started
three hours or more before that moment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from .espn import PlayerBox
from .gamemodel import Closing, GameRow, HistoryData
from .players import TOTAL_PER_SCORING, PlayerSettings, Rotations, fit_to_play

REGULATION_MINUTES = 48.0


@dataclass(frozen=True)
class TotalsSettings:
    """Chosen on games before 2026-12-07 (``docs/results/totals-b.md``), then frozen."""

    pace_rate: float = 0.08
    efficiency_rate: float = 0.03
    league_rate: float = 0.01
    season_carry: float = 0.6
    overtime_rate: float = 0.003
    #: Games the calibration is fitted on (the latest with a closing total).
    calibration_games: int = 3000
    #: No calibration (and no forecast that counts) before this many.
    min_calibration_games: int = 500
    start_pace: float = 98.0
    start_efficiency: float = 110.0
    start_overtime: float = 1.1


FROZEN = TotalsSettings()


# --- the team numbers -------------------------------------------------------------------


class PaceEfficiency:
    """League and team pace and efficiency, walked forward game by game."""

    def __init__(self, settings: TotalsSettings = FROZEN) -> None:
        self.s = settings
        self.league_pace = settings.start_pace
        self.league_efficiency = settings.start_efficiency
        self.overtime = settings.start_overtime
        self.pace: dict[str, float] = {}
        self.offence: dict[str, float] = {}
        self.defence: dict[str, float] = {}  # points per 100 allowed above the league's
        self.season: dict[str, int] = {}

    def _carry(self, team: str, season: int) -> float:
        return self.s.season_carry if self.season.get(team) not in (None, season) else 1.0

    def base_total(self, game: GameRow) -> float:
        """Expected total points, overtime included, before line-up and calibration."""
        pace = self.league_pace
        efficiency = 2.0 * self.league_efficiency
        for team in (game.home, game.away):
            carry = self._carry(team, game.season)
            pace += carry * self.pace.get(team, 0.0)
            efficiency += carry * (self.offence.get(team, 0.0) + self.defence.get(team, 0.0))
        return pace * efficiency / 100.0 + self.overtime

    def learn(self, game: GameRow, possessions: float | None) -> None:
        s = self.s
        for team in (game.home, game.away):
            carry = self._carry(team, game.season)
            if carry != 1.0:
                for table in (self.pace, self.offence, self.defence):
                    if team in table:
                        table[team] *= carry
            self.season[team] = game.season
        regulation = game.home_regulation + game.away_regulation
        self.overtime += s.overtime_rate * (
            game.home_score + game.away_score - regulation - self.overtime
        )
        if possessions is None or not possessions > 0:
            return
        h, a = game.home, game.away
        poss = possessions * REGULATION_MINUTES / game.minutes  # regulation possessions
        surprise = poss - (self.league_pace + self.pace.get(h, 0.0) + self.pace.get(a, 0.0))
        for team in (h, a):
            self.pace[team] = self.pace.get(team, 0.0) + s.pace_rate * surprise
        self.league_pace += s.league_rate * surprise
        home_eff = self.league_efficiency + self.offence.get(h, 0.0) + self.defence.get(a, 0.0)
        away_eff = self.league_efficiency + self.offence.get(a, 0.0) + self.defence.get(h, 0.0)
        home_miss = 100.0 * game.home_regulation / poss - home_eff
        away_miss = 100.0 * game.away_regulation / poss - away_eff
        rate = s.efficiency_rate
        self.offence[h] = self.offence.get(h, 0.0) + rate * home_miss
        self.defence[a] = self.defence.get(a, 0.0) + rate * home_miss
        self.offence[a] = self.offence.get(a, 0.0) + rate * away_miss
        self.defence[h] = self.defence.get(h, 0.0) + rate * away_miss
        self.league_efficiency += s.league_rate * (home_miss + away_miss) / 2.0


# --- the line-up --------------------------------------------------------------------------


class LineupTerm:
    """The first version's line-up term for totals, one season's rotations at a time."""

    def __init__(self, settings: PlayerSettings = PlayerSettings()) -> None:
        self.settings = settings
        self.season: int | None = None
        self.rotations = Rotations(settings)
        self._sum = 0.0
        self._count = 0

    def _start(self, season: int) -> None:
        if season != self.season:
            self.season = season
            self.rotations = Rotations(self.settings)
            self._sum = 0.0
            self._count = 0

    def usual_level(self) -> float:
        return self._sum / self._count if self._count else 0.0

    def raw(
        self, home: str, home_available: Iterable[str], away: str, away_available: Iterable[str]
    ) -> float:
        scoring = self.rotations.shift(home, home_available).scoring
        scoring += self.rotations.shift(away, away_available).scoring
        return TOTAL_PER_SCORING * scoring

    def term(self, game: GameRow, available: Callable[[str], Iterable[str]]) -> float:
        """Points the total moves for the given line-ups, against the usual level."""
        self._start(game.season)
        return (
            self.raw(game.home, available(game.home), game.away, available(game.away))
            - self.usual_level()
        )

    def learn_day(self, games: Sequence[GameRow], boxes: Mapping[str, Sequence[PlayerBox]]) -> None:
        """Learn a finished day: the running level first, then the rotations."""
        raws = []
        for game in games:
            self._start(game.season)
            lines = boxes.get(game.espn_id)
            if lines:
                raws.append((game, lines, self.raw(*_fit_sides(game, lines))))
        for game, lines, raw in raws:
            self._sum += raw
            self._count += 1
            self.rotations.update(game.home, [line for line in lines if line.team == game.home])
            self.rotations.update(game.away, [line for line in lines if line.team == game.away])


def _fit_sides(game: GameRow, lines: Sequence[PlayerBox]) -> tuple[str, list[str], str, list[str]]:
    def fit(team: str) -> list[str]:
        return [line.athlete_id for line in lines if line.team == team and fit_to_play(line)]

    return game.home, fit(game.home), game.away, fit(game.away)


# --- calibration and the forecast ------------------------------------------------------------


@dataclass(frozen=True)
class Features:
    base: float
    lineup: float
    playoff: float
    b2b: float  # sides on the second night of a back-to-back: 0, 1 or 2

    def row(self) -> np.ndarray:
        return np.array([1.0, self.base, self.lineup, self.playoff, self.b2b])


@dataclass(frozen=True)
class TotalsForecast:
    game: GameRow
    features: Features
    #: The calibrated total; None before the calibration has enough games.
    total: float | None
    #: Whether the line-up came from the game's own box score (gate 1).
    lineup_known: bool = True


def back_to_back(data: HistoryData) -> Callable[[GameRow], float]:
    """How many of a game's two sides played the day before (from the schedule)."""
    last: dict[str, date] = {}
    count: dict[str, float] = {}
    for game in data.games:
        n = 0.0
        for team in (game.home, game.away):
            if team in last and (game.day - last[team]).days == 1:
                n += 1.0
            last[team] = game.day
        count[game.espn_id] = n
    return lambda game: count.get(game.espn_id, 0.0)


def fit_calibration(examples: Sequence[tuple[Features, float]]) -> np.ndarray:
    x = np.vstack([f.row() for f, _ in examples])
    y = np.array([target for _, target in examples])
    return np.linalg.lstsq(x, y, rcond=None)[0]


#: A request for a forecast made before tip-off: the game, the moment, and who
#: is out by what was known then (athlete ids per team).
Target = tuple[GameRow, datetime]
Absent = Callable[[GameRow, str, datetime], set[str]]


@dataclass(frozen=True)
class EarlyForecast:
    game: GameRow
    moment: datetime
    features: Features
    total: float | None


@dataclass
class TotalsRun:
    forecasts: list[TotalsForecast]
    early: list[EarlyForecast] = field(default_factory=list)


def run_totals(
    data: HistoryData,
    closing: Mapping[str, Closing],
    boxes: Mapping[str, Sequence[PlayerBox]],
    settings: TotalsSettings = FROZEN,
    *,
    until: date | None = None,
    targets: Sequence[Target] = (),
    known_through: Callable[[datetime], date | None] | None = None,
    absent: Absent | None = None,
    b2b: Callable[[GameRow], float] | None = None,
) -> TotalsRun:
    """Forecast every game from the days before it; and each target as of its moment.

    A game's own forecast takes its line-up from its box score (the players fit
    to play), as gate 1 does. A target (gate 2) is forecast from the state after
    ``known_through(moment)``, the last day whose games had all started three
    hours before; its line-up is the team's active players less ``absent``.
    ``b2b`` counts a game's sides on the second night of a back-to-back; by
    default from the games in ``data``, which a game not yet played is not in
    (``nbapoly.livetotals`` passes one that knows the schedule).
    """
    ratings = PaceEfficiency(settings)
    lineups = LineupTerm()
    b2b = b2b if b2b is not None else back_to_back(data)
    by_day: dict[date, list[GameRow]] = {}
    for game in data.games:
        if until is not None and game.day > until:
            break
        by_day.setdefault(game.day, []).append(game)
    waiting: dict[date | None, list[Target]] = {}
    for game, moment in targets:
        through = known_through(moment) if known_through is not None else None
        waiting.setdefault(through, []).append((game, moment))
    examples: list[tuple[Features, float]] = []
    coefficients: np.ndarray | None = None
    fitted: tuple[int, int] | None = None
    run = TotalsRun(forecasts=[])

    def calibrated(features: Features) -> float | None:
        return None if coefficients is None else float(coefficients @ features.row())

    for day in sorted(by_day):
        month = (day.year, day.month)
        if month != fitted:
            recent = examples[-settings.calibration_games :]
            if len(recent) >= settings.min_calibration_games:
                coefficients = fit_calibration(recent)
            fitted = month
        todays = by_day[day]
        for game in todays:
            lines = boxes.get(game.espn_id)
            known = bool(lines) and _has_both(game, lines)
            if known:
                _, home_fit, _, away_fit = _fit_sides(game, lines)
                sides = {game.home: home_fit, game.away: away_fit}
                lineup = lineups.term(game, sides.__getitem__)
            else:
                lineup = 0.0
            features = Features(
                base=ratings.base_total(game),
                lineup=lineup,
                playoff=1.0 if game.season_type == 3 else 0.0,
                b2b=b2b(game),
            )
            run.forecasts.append(TotalsForecast(game, features, calibrated(features), known))
            line = closing.get(game.espn_id)
            if line is not None and known:
                examples.append((features, line.total))
        lineups.learn_day(todays, boxes)
        for game in todays:
            ratings.learn(game, data.possessions.get(game.espn_id))
        for game, moment in waiting.pop(day, []):
            run.early.append(_early(game, moment, ratings, lineups, b2b, absent, calibrated))
    return run


def _has_both(game: GameRow, lines: Sequence[PlayerBox]) -> bool:
    teams = {line.team for line in lines if line.played}
    return game.home in teams and game.away in teams


def _early(
    game: GameRow,
    moment: datetime,
    ratings: PaceEfficiency,
    lineups: LineupTerm,
    b2b: Callable[[GameRow], float],
    absent: Absent | None,
    calibrated: Callable[[Features], float | None],
) -> EarlyForecast:
    def available(team: str) -> set[str]:
        out = absent(game, team, moment) if absent is not None else set()
        return lineups.rotations.active(team) - out if lineups.season == game.season else set()

    if lineups.season == game.season:
        lineup = lineups.term(game, available)
    else:
        lineup = 0.0  # a team's first game of a season: no rotations yet, usual line-up
    features = Features(
        base=ratings.base_total(game),
        lineup=lineup,
        playoff=1.0 if game.season_type == 3 else 0.0,
        b2b=b2b(game),
    )
    return EarlyForecast(game, moment, features, calibrated(features))


def rms(values: Iterable[float]) -> float:
    items = list(values)
    return math.sqrt(sum(v * v for v in items) / len(items)) if items else float("nan")
