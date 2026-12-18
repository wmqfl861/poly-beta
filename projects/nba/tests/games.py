"""Hand-made finished games for the ratings and backtest tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from nbapoly.espn import BookLine, EspnGame

OPENING_NIGHT = datetime(2026, 10, 20, 23, 30, tzinfo=timezone.utc)


def played(
    number: int,
    away: str,
    home: str,
    away_points: int,
    home_points: int,
    *,
    season: int = 2027,
    neutral: bool = False,
    overtime: tuple[int, int] | None = None,
    line: BookLine | None = None,
) -> EspnGame:
    """Game ``number`` of the schedule, one a day, with its regulation score.

    ``overtime`` is the (away, home) points scored after regulation.
    """
    extra_away, extra_home = overtime or (0, 0)
    return EspnGame(
        espn_id=str(1000 + number),
        start=OPENING_NIGHT + timedelta(days=number, weeks=52 * (season - 2027)),
        season=season,
        season_type=2,
        home=home,
        away=away,
        neutral=neutral,
        status="STATUS_FINAL",
        completed=True,
        home_score=home_points + extra_home,
        away_score=away_points + extra_away,
        home_regulation=home_points,
        away_regulation=away_points,
        periods=5 if overtime else 4,
        line=line,
    )


def upcoming(number: int, away: str, home: str, *, season: int = 2027) -> EspnGame:
    return EspnGame(
        espn_id=str(1000 + number),
        start=OPENING_NIGHT + timedelta(days=number),
        season=season,
        season_type=2,
        home=home,
        away=away,
        neutral=False,
        status="STATUS_SCHEDULED",
        completed=False,
    )
