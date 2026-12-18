"""Joint distribution of the two teams' final scores.

One simulated sample of (home points, away points) prices all three market
types, so the spread, total and team-total probabilities for a game are always
consistent with each other. Regulation ties go to simulated overtime because
Polymarket settles these markets on the final score including overtime.

Where the numbers come from (ESPN results, measured on 2026-12-06):

* ``TEAM_SD`` and ``RHO`` describe how far regulation scores land from what
  the sportsbook closing line implied, over the 329 games of 2026-27 played so
  far: the margin missed the closing spread by 13.7 points (standard
  deviation, give or take 0.5) and the total missed the closing total by 17.4
  (give or take 0.6). They are the right spread for expected scores taken from
  a market line. A model's own expected scores are less accurate and need a
  wider spread; see ``ratings.py``.
* ``MARGIN_KURTOSIS`` says the margin is not quite normal: more games land
  close to the spread, and more far from it, than a normal curve of the same
  standard deviation allows, at the expense of those in between. Over the
  1,307 regular-season games of 2025-26 and 2026-27 with a closing line on
  record, the regulation margin's miss of the closing spread had an excess
  kurtosis of 0.38 (give or take 0.14), in every range of spread alike. A
  normal curve whose variance differs from game to game (``_draw``), fitted
  by maximum likelihood, puts it at 0.54, between 0.24 and 0.82, and fits
  better than the plain normal by 6.0 in twice the log likelihood. 0.5 is
  used. Polymarket's spread ladders say the same thing, and they were not
  used in the fit: over 43 games its traded lines sat 0.3 to 0.9 points of
  probability below a normal margin's fair values, most 3 to 9 points off
  the middle, and sit within 0.3 of them now everywhere but right next to
  the middle (``scripts/market_check.py``). The total's miss shows no
  kurtosis (-0.02, give or take 0.14).
* The two seasons together put the margin's standard deviation at 14.0 (give
  or take 0.3) rather than 13.7, and with the kurtosis in, results more than
  18 points from the spread run 1.3 to 1.9 standard errors above the
  simulation. Polymarket's ladders imply 13.8. ``TEAM_SD`` and ``RHO`` are
  left where they were until more games say which it is.
* ``TIE_PULL`` and ``OT_PACE`` come from the 2,791 regular-season games of
  2024-25 to 2026-27. 4.6% were level after regulation, about twice what
  rounding a smooth distribution gives, and mostly at the expense of one-point
  games: teams play for the tie late. In overtime a team scored 10.95 points
  per period, 93% of its regulation rate.

All of it should be refitted as more games are played.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from statistics import NormalDist

import numpy as np

from .types import Team

#: Standard deviation of one team's regulation score around its expectation.
TEAM_SD = 11.1
#: Correlation between the two teams' scores (shared pace lifts both).
RHO = 0.24
#: Excess kurtosis of the regulation margin around its expectation.
MARGIN_KURTOSIS = 0.5

#: The most the way games are drawn can produce (``_draw``).
MAX_MARGIN_KURTOSIS = 6.0

#: An overtime period is 5 minutes against 48 of regulation.
OT_FRACTION = 5.0 / 48.0
#: Scoring rate in overtime relative to regulation.
OT_PACE = 0.93
#: Games still level after this many simulated periods are settled by one point.
MAX_OT_PERIODS = 8
#: (margin, chance) pairs: a regulation game decided by this many points ends
#: level instead, with this chance, by the trailing team scoring the difference.
TIE_PULL: tuple[tuple[int, float], ...] = ((1, 0.30), (2, 0.05), (3, 0.05))


@dataclass(frozen=True)
class ScoreModel:
    """Expected regulation scores and how far real scores stray from them."""

    mu_home: float
    mu_away: float
    sd_home: float = TEAM_SD
    sd_away: float = TEAM_SD
    rho: float = RHO
    #: Excess kurtosis of the margin; 0 is a normal curve. The total keeps a
    #: normal one, and both standard deviations stay what they are.
    margin_kurtosis: float = MARGIN_KURTOSIS

    def __post_init__(self) -> None:
        if self.mu_home <= 0 or self.mu_away <= 0:
            raise ValueError("expected scores must be positive")
        if self.sd_home <= 0 or self.sd_away <= 0:
            raise ValueError("score standard deviations must be positive")
        if not -1.0 < self.rho < 1.0:
            raise ValueError(f"rho must be strictly between -1 and 1, got {self.rho}")
        if not 0.0 <= self.margin_kurtosis <= MAX_MARGIN_KURTOSIS:
            raise ValueError(
                f"margin_kurtosis must be between 0 and {MAX_MARGIN_KURTOSIS:g}, "
                f"got {self.margin_kurtosis}"
            )

    @classmethod
    def from_efficiency(
        cls,
        *,
        pace: float,
        off_home: float,
        def_home: float,
        off_away: float,
        def_away: float,
        league_avg: float,
        home_edge: float = 0.0,
        **spread: float,
    ) -> "ScoreModel":
        """Expected scores from pace and per-100-possession ratings.

        Each team is expected to score its own offensive rating plus the
        opponent's defensive rating minus the league average, per 100
        possessions, over ``pace`` possessions. ``home_edge`` is the home
        court advantage in points of margin, split evenly between the sides.
        """
        if pace <= 0:
            raise ValueError(f"pace must be positive, got {pace}")
        mu_home = pace / 100.0 * (off_home + def_away - league_avg) + home_edge / 2.0
        mu_away = pace / 100.0 * (off_away + def_home - league_avg) - home_edge / 2.0
        return cls(mu_home=mu_home, mu_away=mu_away, **spread)

    @property
    def margin_sd(self) -> float:
        """Standard deviation of the regulation margin (home minus away)."""
        return math.sqrt(
            self.sd_home**2 + self.sd_away**2 - 2.0 * self.rho * self.sd_home * self.sd_away
        )

    @property
    def total_sd(self) -> float:
        """Standard deviation of the regulation total."""
        return math.sqrt(
            self.sd_home**2 + self.sd_away**2 + 2.0 * self.rho * self.sd_home * self.sd_away
        )


@dataclass(frozen=True)
class OutcomeProb:
    """Probability that an outcome wins, and that it lands exactly on the line.

    Polymarket lists half-point lines, where ``push`` is always 0.
    """

    win: float
    push: float = 0.0

    @property
    def lose(self) -> float:
        return 1.0 - self.win - self.push


class ScoreSample:
    """Simulated final scores of one game."""

    def __init__(self, home: np.ndarray, away: np.ndarray, overtime: np.ndarray) -> None:
        if not (home.shape == away.shape == overtime.shape) or home.ndim != 1 or home.size == 0:
            raise ValueError("home, away and overtime must be equal-length 1-D arrays")
        self.home = home
        self.away = away
        self.overtime = overtime

    @property
    def n(self) -> int:
        return int(self.home.size)

    @property
    def overtime_rate(self) -> float:
        """Share of simulated games that needed overtime."""
        return float(self.overtime.mean())

    def _points(self, team: Team) -> np.ndarray:
        if team == "home":
            return self.home
        if team == "away":
            return self.away
        raise ValueError(f"team must be 'home' or 'away', got {team!r}")

    @staticmethod
    def _over(values: np.ndarray, line: float) -> OutcomeProb:
        return OutcomeProb(win=float((values > line).mean()), push=float((values == line).mean()))

    @staticmethod
    def _under(values: np.ndarray, line: float) -> OutcomeProb:
        return OutcomeProb(win=float((values < line).mean()), push=float((values == line).mean()))

    def cover(self, team: Team, line: float) -> OutcomeProb:
        """Probability that ``team`` beats the spread ``line``.

        ``line`` is the handicap added to the team's own score: -2.5 means the
        team must win by 3 or more, +2.5 means it may lose by up to 2.
        """
        own = self._points(team)
        other = self.away if team == "home" else self.home
        return self._over(own - other, -line)

    def total_over(self, line: float) -> OutcomeProb:
        return self._over(self.home + self.away, line)

    def total_under(self, line: float) -> OutcomeProb:
        return self._under(self.home + self.away, line)

    def team_total_over(self, team: Team, line: float) -> OutcomeProb:
        return self._over(self._points(team), line)

    def team_total_under(self, team: Team, line: float) -> OutcomeProb:
        return self._under(self._points(team), line)


def simulate(
    model: ScoreModel, n: int = 200_000, seed: int = 0, *, overtime: bool = True
) -> ScoreSample:
    """Simulate ``n`` games.

    Scores are drawn as a correlated pair and rounded to whole points: the
    total from a normal curve, the margin from one with fatter tails
    (``_draw``). With ``overtime`` (the default) some close games are pulled
    level the way real ones are (``TIE_PULL``), and tied games play extra
    periods until one side leads. Turning it off gives plain regulation
    scores, ties included, which is only useful for checking the simulation
    against closed-form numbers.

    The same ``seed`` reuses the same random draws, so probabilities for
    different lines of one game come from the same simulated games, and two
    models that differ a little give probabilities that differ a little.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    rng = np.random.default_rng(seed)
    home, away = _draw(rng, model, n, scale=1.0)
    if overtime:
        # One uniform draw per game decides the pull, whatever the margin, so
        # the random stream does not depend on the model.
        pull = rng.random(n)
        margin = home - away
        for points, chance in TIE_PULL:
            pulled = (np.abs(margin) == points) & (pull < chance)
            home[pulled & (margin < 0)] += points
            away[pulled & (margin > 0)] += points
    went_to_ot = home == away
    if overtime:
        tied = np.flatnonzero(went_to_ot)
        periods = 0
        while tied.size and periods < MAX_OT_PERIODS:
            extra_home, extra_away = _draw(rng, model, tied.size, scale=OT_FRACTION * OT_PACE)
            home[tied] += extra_home
            away[tied] += extra_away
            tied = tied[home[tied] == away[tied]]
            periods += 1
        if tied.size:
            home_wins = rng.random(tied.size) < 0.5
            home[tied] += home_wins
            away[tied] += ~home_wins
    return ScoreSample(home=home, away=away, overtime=went_to_ot)


def _draw(
    rng: np.random.Generator, model: ScoreModel, n: int, *, scale: float
) -> tuple[np.ndarray, np.ndarray]:
    """Draw whole-point scores for a stretch of play ``scale`` regulations long.

    The two scores start as a correlated normal pair. Each game then has its
    margin stretched or shrunk about its expectation by a factor of its own,
    the total left as it is: some games stay closer than the average game and
    a few run away. The factor's square is ``1 + c * (z * z - 1)`` for a
    standard normal ``z``, which averages 1, so the margin keeps its standard
    deviation and gains an excess kurtosis of ``6 * c * c``.

    Three normal draws a game whatever the model, so that the random stream
    does not depend on it.
    """
    z_home = rng.standard_normal(n)
    z_other = rng.standard_normal(n)
    z_wild = rng.standard_normal(n)
    root = math.sqrt(scale)
    home = model.sd_home * root * z_home
    away = model.sd_away * root * (model.rho * z_home + math.sqrt(1.0 - model.rho**2) * z_other)
    c = math.sqrt(model.margin_kurtosis / 6.0)
    if c > 0:
        factor = np.sqrt(1.0 + c * (z_wild * z_wild - 1.0))
        shift = (factor - 1.0) * (home - away) / 2.0
        home += shift
        away -= shift
    return (
        np.maximum(np.rint(model.mu_home * scale + home), 0).astype(np.int64),
        np.maximum(np.rint(model.mu_away * scale + away), 0).astype(np.int64),
    )


def implied_by_lines(
    home_spread: float,
    total: float,
    *,
    p_home_cover: float = 0.5,
    p_over: float = 0.5,
    sd_home: float = TEAM_SD,
    sd_away: float = TEAM_SD,
    rho: float = RHO,
    margin_kurtosis: float = MARGIN_KURTOSIS,
    n: int = 100_000,
    seed: int = 0,
    tolerance: float = 5e-4,
) -> ScoreModel:
    """Expected scores that make a spread and a total fair.

    ``home_spread`` is the handicap on the home team (-9.5: favoured by 9.5)
    and is covered with probability ``p_home_cover``; the game goes over
    ``total`` with probability ``p_over``. Both are matched in the full
    simulation, overtime included, so that every other line of the game can be
    priced consistently with these two.
    """
    for name, value in (("p_home_cover", p_home_cover), ("p_over", p_over)):
        if not 0.02 <= value <= 0.98:
            raise ValueError(f"{name} must be between 0.02 and 0.98, got {value}")
    z = NormalDist().inv_cdf
    shape = ScoreModel(
        mu_home=100.0,
        mu_away=100.0,
        sd_home=sd_home,
        sd_away=sd_away,
        rho=rho,
        margin_kurtosis=margin_kurtosis,
    )
    margin = -home_spread + shape.margin_sd * z(p_home_cover)
    points = total + shape.total_sd * z(p_over)
    model = shape
    for _ in range(12):
        if points - abs(margin) <= 2.0:
            raise ValueError(f"lines {home_spread:+g} and {total:g} do not describe a game")
        model = replace(shape, mu_home=(points + margin) / 2.0, mu_away=(points - margin) / 2.0)
        sample = simulate(model, n=n, seed=seed)
        cover = min(max(sample.cover("home", home_spread).win, 1e-4), 1 - 1e-4)
        over = min(max(sample.total_over(total).win, 1e-4), 1 - 1e-4)
        if abs(cover - p_home_cover) <= tolerance and abs(over - p_over) <= tolerance:
            break
        margin += shape.margin_sd * (z(p_home_cover) - z(cover))
        points += shape.total_sd * (z(p_over) - z(over))
    return model
