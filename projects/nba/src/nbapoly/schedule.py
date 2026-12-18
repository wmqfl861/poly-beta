"""When the scheduled scans run, as set up on 2026-12-06.

Two scans a day at 13:20 and 18:20 US Eastern time, and since stage 0 of the
second version one every 2 hours at 47 past from 19:47 to 05:47 UTC, to catch
Polymarket's spread and total ladders soon after they are listed. A backtest
that bets "at the first scan" uses these moments.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Iterator
from zoneinfo import ZoneInfo

EASTERN = ZoneInfo("America/New_York")
EASTERN_SCANS = (time(13, 20), time(18, 20))
UTC_SCANS = (time(1, 47), time(3, 47), time(5, 47), time(19, 47), time(21, 47), time(23, 47))


def scan_moments(first: date, last: date) -> list[datetime]:
    """Every scan from ``first`` to ``last`` (UTC dates, both included), in order, in UTC."""
    out: list[datetime] = []
    day = first - timedelta(days=1)
    while day <= last + timedelta(days=1):
        for at in EASTERN_SCANS:
            out.append(datetime.combine(day, at, tzinfo=EASTERN).astimezone(timezone.utc))
        for at in UTC_SCANS:
            out.append(datetime.combine(day, at, tzinfo=timezone.utc))
        day += timedelta(days=1)
    return sorted(m for m in out if first <= m.date() <= last)


def scans_between(start: datetime, end: datetime) -> Iterator[datetime]:
    """The scans at or after ``start`` and before ``end``."""
    for moment in scan_moments(
        start.astimezone(timezone.utc).date(), end.astimezone(timezone.utc).date()
    ):
        if start <= moment < end:
            yield moment
