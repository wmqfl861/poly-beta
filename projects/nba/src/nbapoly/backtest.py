"""Measure a forecast against results, and against the sportsbook line.

The closing line of a large sportsbook is the best public forecast of an NBA
game. A model earns a say in what this tool recommends only by adding
something to that line, so the question asked here is not "how close does the
model get" but "when the model and the line disagree, how much of the
disagreement turns up in the result". A slope of 0 means none of it: the line
already knew everything the model knows. A slope of 1 would mean the model is
right every time it differs.

Everything is walk-forward: each game is forecast from earlier games only.

With box scores, the same questions are asked of the model once tonight's
line-ups are allowed for (``players.py``), together with the one that module
is built to answer: how much of the gap between the team model and the line
is simply the line knowing who plays.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Callable, Iterable, Mapping, Sequence

from .espn import EspnGame, PlayerBox
from .players import (
    PlayerSettings,
    Rotations,
    Shift,
    fit_to_play,
    margin_effect,
    total_effect,
)
from .ratings import Forecast, RatingSettings, walk_forward

#: Points that overtime adds to an average game's total: 4.6% of games go to
#: overtime and score 23.9 more points when they do (2024-25 to 2026-27).
OVERTIME_POINTS = 1.1


@dataclass(frozen=True)
class Accuracy:
    """How far a set of forecasts landed from the final scores."""

    games: int
    margin_rmse: float
    margin_mae: float
    margin_bias: float  # mean of result minus forecast
    total_rmse: float
    total_mae: float
    total_bias: float


@dataclass(frozen=True)
class Slope:
    """Least-squares slope through the origin, and its standard error."""

    value: float
    error: float
    games: int


@dataclass(frozen=True)
class Record:
    wins: int
    losses: int
    pushes: int

    @property
    def rate(self) -> float | None:
        """Share of decided bets won."""
        decided = self.wins + self.losses
        return self.wins / decided if decided else None


@dataclass(frozen=True)
class PlayerCheck:
    """The team model with each night's line-up allowed for, on the same games."""

    games: int
    #: Points the closing spread sits from the team model for every point of
    #: line-up quality, and the closing total for every point of line-up
    #: scoring. These are what ``players.MARGIN_PER_QUALITY`` and
    #: ``players.TOTAL_PER_SCORING`` were set from.
    margin_per_quality: Slope | None
    total_per_scoring: Slope | None
    #: Root mean square gap between the closing line and the model, before
    #: and after the line-up is allowed for.
    margin_gap: tuple[float, float]
    total_gap: tuple[float, float]
    #: Share of the line-up adjustment that turns up in the final margin.
    margin_in_results: Slope | None
    #: The adjusted model against results, and against the line.
    accuracy: Accuracy
    margin_vs_closing: Slope | None
    total_vs_closing: Slope | None
    margin_vs_opening: Slope | None = None
    total_vs_opening: Slope | None = None
    #: Share of the line-up adjustment that the line itself moved by between
    #: the opener and the close: absences that became known in between.
    margin_news: Slope | None = None
    total_news: Slope | None = None


@dataclass(frozen=True)
class Backtest:
    #: The model's accuracy in every season on record, all finished games.
    by_season: dict[int, Accuracy]
    #: Season the comparison with the sportsbook is made on, and how many of
    #: its first games were left out while the ratings settled.
    season: int | None
    warmup: int
    #: The three forecasts on the same games.
    model: Accuracy | None = None
    closing: Accuracy | None = None
    opening: Accuracy | None = None
    #: Share of the model's disagreement with the line that shows up in results.
    margin_vs_closing: Slope | None = None
    total_vs_closing: Slope | None = None
    margin_vs_opening: Slope | None = None
    total_vs_opening: Slope | None = None
    #: Share of the model's disagreement with the opening line that the line
    #: itself had moved by the close.
    margin_move: Slope | None = None
    total_move: Slope | None = None
    #: Betting the model's side of every opening line, at even stakes.
    spread_record: Record | None = None
    total_record: Record | None = None
    #: The same comparison with line-ups allowed for; None without box scores.
    players: PlayerCheck | None = None


def run_backtest(
    games: Iterable[EspnGame],
    settings: RatingSettings = RatingSettings(),
    *,
    season: int | None = None,
    warmup: int = 60,
    boxes: Mapping[str, Sequence[PlayerBox]] | None = None,
    player_settings: PlayerSettings = PlayerSettings(),
) -> Backtest:
    """Forecast every finished game and score the forecasts.

    The comparison with the sportsbook uses ``season`` (by default the latest
    one in which any game has a closing line), without that season's first
    ``warmup`` games. ``boxes`` are the player box score lines of that
    season's games by game id; with them the line-up check is run as well.
    """
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    forecasts = walk_forward(games, settings)
    by_season: dict[int, list[Forecast]] = {}
    for forecast in forecasts:
        by_season.setdefault(forecast.game.season, []).append(forecast)
    seasons = {
        year: _accuracy(group, _model_margin, _model_total)
        for year, group in sorted(by_season.items())
    }

    if season is None:
        with_lines = [year for year, group in by_season.items() if any(map(_closing, group))]
        season = max(with_lines, default=None)
    scored = [f for f in by_season.get(season, [])[warmup:] if _closing(f)] if season else []
    if not scored:
        return Backtest(by_season=seasons, season=season, warmup=warmup)

    result = Backtest(
        by_season=seasons,
        season=season,
        warmup=warmup,
        model=_accuracy(scored, _model_margin, _model_total),
        closing=_accuracy(scored, _closing_margin, _closing_total),
        margin_vs_closing=_slope(scored, _margin, _model_margin, _closing_margin),
        total_vs_closing=_slope(scored, _total, _model_total, _closing_total),
        players=_player_check(by_season[season], scored, boxes, player_settings) if boxes else None,
    )
    opened = [f for f in scored if _opening(f)]
    if not opened:
        return result
    spread_bets = [
        _settle(_margin(f) - _opening_margin(f), _model_margin(f) - _opening_margin(f))
        for f in opened
    ]
    total_bets = [
        _settle(_total(f) - _opening_total(f), _model_total(f) - _opening_total(f)) for f in opened
    ]
    return replace(
        result,
        opening=_accuracy(opened, _opening_margin, _opening_total),
        margin_vs_opening=_slope(opened, _margin, _model_margin, _opening_margin),
        total_vs_opening=_slope(opened, _total, _model_total, _opening_total),
        margin_move=_slope(opened, _closing_margin, _model_margin, _opening_margin),
        total_move=_slope(opened, _closing_total, _model_total, _opening_total),
        spread_record=_record(spread_bets),
        total_record=_record(total_bets),
    )


# --- line-ups ----------------------------------------------------------------


def _player_check(
    season: Sequence[Forecast],
    scored: Sequence[Forecast],
    boxes: Mapping[str, Sequence[PlayerBox]],
    settings: PlayerSettings,
) -> PlayerCheck | None:
    """Score the model again with each game's line-up allowed for.

    Who was available is read off the game's own box score, so this is the
    adjustment with perfect knowledge of the line-up: what the closing line
    had, not what anyone had a day earlier.
    """
    shifts = _lineups(season, boxes, settings)
    plain = [f for f in scored if f.game.espn_id in shifts]
    if len(plain) < 3:
        return None
    margin_move = {id_: margin_effect(home, away) for id_, (home, away, _) in shifts.items()}
    total_move = {
        id_: total_effect(home, away) - usual for id_, (home, away, usual) in shifts.items()
    }
    adjusted = [
        Forecast(
            f.game,
            f.mu_home + (total_move[f.game.espn_id] + margin_move[f.game.espn_id]) / 2.0,
            f.mu_away + (total_move[f.game.espn_id] - margin_move[f.game.espn_id]) / 2.0,
        )
        for f in plain
    ]
    quality = [shifts[f.game.espn_id][0].quality - shifts[f.game.espn_id][1].quality for f in plain]
    scoring = [shifts[f.game.espn_id][0].scoring + shifts[f.game.espn_id][1].scoring for f in plain]
    margin_gap = [_closing_margin(f) - _model_margin(f) for f in plain]
    total_gap = [_closing_total(f) - _model_total(f) for f in plain]
    check = PlayerCheck(
        games=len(plain),
        margin_per_quality=_through_origin(quality, margin_gap),
        total_per_scoring=_through_origin(_centred(scoring), _centred(total_gap)),
        margin_gap=(
            _rms(margin_gap),
            _rms([_closing_margin(f) - _model_margin(f) for f in adjusted]),
        ),
        total_gap=(
            _rms(total_gap),
            _rms([_closing_total(f) - _model_total(f) for f in adjusted]),
        ),
        margin_in_results=_through_origin(
            [margin_move[f.game.espn_id] for f in plain],
            [_margin(f) - _model_margin(f) for f in plain],
        ),
        accuracy=_accuracy(adjusted, _model_margin, _model_total),
        margin_vs_closing=_slope(adjusted, _margin, _model_margin, _closing_margin),
        total_vs_closing=_slope(adjusted, _total, _model_total, _closing_total),
    )
    opened = [f for f in adjusted if _opening(f)]
    if not opened:
        return check
    return replace(
        check,
        margin_vs_opening=_slope(opened, _margin, _model_margin, _opening_margin),
        total_vs_opening=_slope(opened, _total, _model_total, _opening_total),
        margin_news=_through_origin(
            [margin_move[f.game.espn_id] for f in opened],
            [_closing_margin(f) - _opening_margin(f) for f in opened],
        ),
        total_news=_through_origin(
            [total_move[f.game.espn_id] for f in opened],
            [_closing_total(f) - _opening_total(f) for f in opened],
        ),
    )


def _lineups(
    season: Sequence[Forecast],
    boxes: Mapping[str, Sequence[PlayerBox]],
    settings: PlayerSettings,
) -> dict[str, tuple[Shift, Shift, float]]:
    """Each game's two line-up shifts as known before it, and the usual level of the total's.

    A line-up runs a little short of the usual scoring on an average night;
    the third number is what ``total_effect`` had averaged over the games
    before this one, which is what a forecast has to take out.
    """
    rotations = Rotations(settings)
    shifts: dict[str, tuple[Shift, Shift, float]] = {}
    seen = running = 0.0
    for forecast in season:
        game = forecast.game
        lines = boxes.get(game.espn_id)
        if not lines:
            continue
        home, away = (
            rotations.shift(
                team, [line.athlete_id for line in lines if line.team == team and fit_to_play(line)]
            )
            for team in (game.home, game.away)
        )
        shifts[game.espn_id] = (home, away, running / seen if seen else 0.0)
        running += total_effect(home, away)
        seen += 1
        rotations.update_game(game, lines)
    return shifts


# --- what each forecast says, and what happened ------------------------------

_Reading = Callable[[Forecast], float]


def _margin(f: Forecast) -> float:
    return float(f.game.home_score - f.game.away_score)  # type: ignore[operator]


def _total(f: Forecast) -> float:
    return float(f.game.home_score + f.game.away_score)  # type: ignore[operator]


def _model_margin(f: Forecast) -> float:
    return f.margin


def _model_total(f: Forecast) -> float:
    return f.total + OVERTIME_POINTS


def _closing(f: Forecast) -> bool:
    line = f.game.line
    return (
        line is not None
        and line.home_spread is not None
        and line.total is not None
        and f.game.home_score is not None
        and f.game.away_score is not None
    )


def _opening(f: Forecast) -> bool:
    line = f.game.line
    return line is not None and line.home_spread_open is not None and line.total_open is not None


def _closing_margin(f: Forecast) -> float:
    return -f.game.line.home_spread  # type: ignore[union-attr,operator]


def _closing_total(f: Forecast) -> float:
    return f.game.line.total  # type: ignore[union-attr,return-value]


def _opening_margin(f: Forecast) -> float:
    return -f.game.line.home_spread_open  # type: ignore[union-attr,operator]


def _opening_total(f: Forecast) -> float:
    return f.game.line.total_open  # type: ignore[union-attr,return-value]


# --- arithmetic ---------------------------------------------------------------


def _accuracy(forecasts: Sequence[Forecast], margin: _Reading, total: _Reading) -> Accuracy:
    played = [
        f for f in forecasts if f.game.home_score is not None and f.game.away_score is not None
    ]
    margin_miss = [_margin(f) - margin(f) for f in played]
    total_miss = [_total(f) - total(f) for f in played]
    return Accuracy(
        games=len(played),
        margin_rmse=_rms(margin_miss),
        margin_mae=_mean([abs(x) for x in margin_miss]),
        margin_bias=_mean(margin_miss),
        total_rmse=_rms(total_miss),
        total_mae=_mean([abs(x) for x in total_miss]),
        total_bias=_mean(total_miss),
    )


def _slope(
    forecasts: Sequence[Forecast], outcome: _Reading, model: _Reading, line: _Reading
) -> Slope | None:
    """Regress (outcome - line) on (model - line), through the origin."""
    return _through_origin(
        [model(f) - line(f) for f in forecasts], [outcome(f) - line(f) for f in forecasts]
    )


def _through_origin(xs: Sequence[float], ys: Sequence[float]) -> Slope | None:
    """Least-squares slope of ``ys`` on ``xs`` through the origin; None if it cannot be had."""
    sxx = sum(x * x for x in xs)
    if len(xs) < 3 or sxx <= 0:
        return None
    value = sum(x * y for x, y in zip(xs, ys)) / sxx
    residual = sum((y - value * x) ** 2 for x, y in zip(xs, ys)) / (len(xs) - 1)
    return Slope(value=value, error=math.sqrt(residual / sxx), games=len(xs))


def _centred(values: Sequence[float]) -> list[float]:
    mean = _mean(values)
    return [value - mean for value in values]


def _settle(result_vs_line: float, model_vs_line: float) -> int | None:
    """+1 won, -1 lost, 0 push, for a bet on the model's side of a line; None if it has no side."""
    if model_vs_line == 0:
        return None
    if result_vs_line == 0:
        return 0
    return 1 if (result_vs_line > 0) == (model_vs_line > 0) else -1


def _record(bets: Sequence[int | None]) -> Record:
    return Record(wins=bets.count(1), losses=bets.count(-1), pushes=bets.count(0))


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def _rms(values: Sequence[float]) -> float:
    return math.sqrt(_mean([x * x for x in values])) if values else float("nan")
