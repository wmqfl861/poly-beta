"""Team strength from scores alone: the baseline any richer model has to beat.

Every team carries two numbers, in points per game against an average
opponent: how many more than the league average it scores (offence) and how
many more it lets the other side score (defence; lower is better). A game is
forecast from what was known before tip-off, and afterwards each number
involved moves a fraction ``k`` of the way toward what the game showed.

Only regulation scores are used. Overtime points say nothing more about how
good a team is, and they would make a game that went to overtime count for
more than one that did not.

Measured on 2026-12-06 (``python -m nbapoly backtest`` reproduces it): over 269
games of 2026-27, with the default settings, this misses the final margin by
14.1 points (root mean square) where the sportsbook closing line misses by
13.6, and adds nothing to the closing line. It is a yardstick and a fallback,
not a reason to bet.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .espn import EspnGame
from .scoredist import ScoreModel

#: How far one team's regulation score strays from this model's forecast, and
#: how the two sides' misses move together. Wider than ``scoredist.TEAM_SD``,
#: which is for forecasts taken from a sportsbook line.
MODEL_TEAM_SD = 11.5
MODEL_RHO = 0.21


@dataclass(frozen=True)
class RatingSettings:
    #: Share of a game's surprise that the ratings absorb.
    k: float = 0.05
    #: Share of a rating that survives the summer.
    carry: float = 0.5
    #: Home court advantage in points of regulation margin.
    home_edge: float = 1.7
    #: Share of a game's surprise that the league average absorbs.
    league_k: float = 0.01
    #: League average of regulation points per team before any game is seen.
    league_start: float = 113.0

    def __post_init__(self) -> None:
        if not 0.0 < self.k <= 1.0:
            raise ValueError(f"k must be in (0, 1], got {self.k}")
        if not 0.0 <= self.carry <= 1.0:
            raise ValueError(f"carry must be in [0, 1], got {self.carry}")
        if not 0.0 <= self.league_k <= 1.0:
            raise ValueError(f"league_k must be in [0, 1], got {self.league_k}")


@dataclass(frozen=True)
class Forecast:
    """What the ratings expected of a game before it was played."""

    game: EspnGame
    mu_home: float  # expected regulation points
    mu_away: float

    @property
    def margin(self) -> float:
        """Expected home margin."""
        return self.mu_home - self.mu_away

    @property
    def total(self) -> float:
        """Expected regulation total."""
        return self.mu_home + self.mu_away


class Ratings:
    """Offence and defence ratings of every team seen so far."""

    def __init__(self, settings: RatingSettings = RatingSettings()) -> None:
        self.settings = settings
        self.offence: dict[str, float] = {}
        self.defence: dict[str, float] = {}
        self.league = settings.league_start
        self.season: int | None = None
        #: Games each team has played in the current season.
        self.played: dict[str, int] = {}

    @classmethod
    def fit(
        cls, games: Iterable[EspnGame], settings: RatingSettings = RatingSettings()
    ) -> "Ratings":
        """Ratings after every finished game in ``games``, taken in order of tip-off."""
        ratings = cls(settings)
        for game in sorted(games, key=lambda g: (g.start, g.espn_id)):
            if _usable(game):
                ratings.update(game)
        return ratings

    def expected(
        self, home: str, away: str, *, season: int | None = None, neutral: bool = False
    ) -> tuple[float, float]:
        """Expected regulation points of the home and the away side.

        Pass ``season`` for a game of a season the ratings have not seen yet;
        last season's ratings are then pulled toward average first.
        """
        fade = self.settings.carry if self._is_new(season) else 1.0
        edge = 0.0 if neutral else self.settings.home_edge
        off, deff = self.offence, self.defence
        mu_home = self.league + fade * (off.get(home, 0.0) + deff.get(away, 0.0)) + edge / 2.0
        mu_away = self.league + fade * (off.get(away, 0.0) + deff.get(home, 0.0)) - edge / 2.0
        return mu_home, mu_away

    def score_model(
        self, home: str, away: str, *, season: int | None = None, neutral: bool = False
    ) -> ScoreModel:
        """The forecast as a score distribution, as wide as this model's misses are."""
        mu_home, mu_away = self.expected(home, away, season=season, neutral=neutral)
        return ScoreModel(
            mu_home=mu_home,
            mu_away=mu_away,
            sd_home=MODEL_TEAM_SD,
            sd_away=MODEL_TEAM_SD,
            rho=MODEL_RHO,
        )

    def update(self, game: EspnGame) -> Forecast:
        """Forecast a finished game from what was known before it, then learn from it."""
        if not _usable(game):
            raise ValueError(f"game {game.espn_id} has no regulation score to learn from")
        if self._is_new(game.season):
            for ratings in (self.offence, self.defence):
                for team in ratings:
                    ratings[team] *= self.settings.carry
            self.played = {}
        self.season = game.season

        mu_home, mu_away = self.expected(game.home, game.away, neutral=game.neutral)
        miss_home = game.home_regulation - mu_home  # type: ignore[operator]
        miss_away = game.away_regulation - mu_away  # type: ignore[operator]
        k = self.settings.k
        for ratings, team, miss in (
            (self.offence, game.home, miss_home),
            (self.defence, game.away, miss_home),
            (self.offence, game.away, miss_away),
            (self.defence, game.home, miss_away),
        ):
            ratings[team] = ratings.get(team, 0.0) + k * miss
        self.league += self.settings.league_k * (miss_home + miss_away) / 2.0
        for team in (game.home, game.away):
            self.played[team] = self.played.get(team, 0) + 1
        return Forecast(game, mu_home, mu_away)

    def net(self, team: str) -> float:
        """Points per game by which a team beats an average one."""
        return self.offence.get(team, 0.0) - self.defence.get(team, 0.0)

    def _is_new(self, season: int | None) -> bool:
        return season is not None and self.season is not None and season != self.season


def walk_forward(
    games: Iterable[EspnGame], settings: RatingSettings = RatingSettings()
) -> list[Forecast]:
    """Forecast every finished game from the games before it only."""
    ratings = Ratings(settings)
    return [
        ratings.update(game)
        for game in sorted(games, key=lambda g: (g.start, g.espn_id))
        if _usable(game)
    ]


def _usable(game: EspnGame) -> bool:
    return game.completed and game.home_regulation is not None and game.away_regulation is not None
