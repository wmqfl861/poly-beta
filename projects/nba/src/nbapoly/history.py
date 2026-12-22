"""Every NBA game since 2015-16 from ESPN: the data the second version is built on.

Two steps, so the slow download happens once and the parsing can change freely:

* :func:`fetch` lists each season's games month by month from the scoreboard and
  saves the ``/summary`` answer of every finished game, gzipped, as
  ``<raw>/<season>/<espn_id>.json.gz``. A game whose file is there is skipped,
  so an interrupted download resumes where it stopped. Each season's listing is
  kept beside the answers as ``games.json.gz``.
* :func:`load` (in :mod:`nbapoly.historydb`) reads the saved answers into a
  database of its own, apart from the scan archive.

Observed on 2026-12-06: an answer is 330 to 410 KB (35 KB gzipped) and takes
about half a second. Every season since 2015-16 has the play-by-play with the
substitutions, the full box score and the officials. Sportsbook lines are in
``pickcenter``: ``consensus`` and ``numberfire`` in 2015-16, ``numberfire`` and
``teamrankings`` in 2018-19, none in 2023-24, and DraftKings with its opening
and closing numbers from 2025-26.
"""

from __future__ import annotations

import gzip
import json
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Collection, Iterable, TextIO

from .espn import BASE_URL, PLAY_IN, PLAYOFFS, REGULAR_SEASON, parse_event
from .http import BlockedHost, HttpError

#: ESPN's season year of the first season fetched: 2016 is 2015-16.
FIRST_SEASON = 2016
SEASON_TYPES = (REGULAR_SEASON, PLAYOFFS, PLAY_IN)
LISTING = "games.json.gz"
#: More failed summaries than this in a row means something is wrong; stop.
MAX_FAILURES_IN_A_ROW = 20


def season_of(day: datetime) -> int:
    """ESPN's season year for a date: a season is named after the year it ends in."""
    return day.year + 1 if day.month >= 8 else day.year


def season_months(season: int) -> list[str]:
    """The months to list for a season, as ``YYYYMM``: September before to October of.

    Wider than any season needs (2019-20 ended in October, 2020-21 began in
    December), so the listing can keep only events that ESPN files under the
    season and lose none.
    """
    months: list[str] = []
    year, month = season - 1, 9
    while (year, month) <= (season, 10):
        months.append(f"{year}{month:02d}")
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


def season_dir(raw: Path, season: int) -> Path:
    return raw / str(season)


def summary_path(raw: Path, season: int, espn_id: str) -> Path:
    return season_dir(raw, season) / f"{espn_id}.json.gz"


def write_gzip_json(path: Path, payload: Any) -> None:
    """Write atomically, so a file that exists is always complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".part")
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=6) as handle:
        json.dump(payload, handle, separators=(",", ":"), ensure_ascii=False)
    os.replace(temporary, path)


def read_gzip_json(path: Path) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def list_season(
    http: Any, season: int, *, pause: float, sleep: Callable[[float], None]
) -> list[dict]:
    """The season's games of the kinds that count, as raw scoreboard events, by date.

    Events that are not games between two NBA teams (All-Star games), of
    another season or of another kind (preseason) are left out.
    """
    events: dict[str, dict] = {}
    for month in season_months(season):
        payload = http.get(f"{BASE_URL}/scoreboard", {"dates": month, "limit": 500})
        for event in (payload or {}).get("events") or []:
            try:
                game = parse_event(event)
            except ValueError:
                continue
            if game.season == season and game.season_type in SEASON_TYPES:
                events[game.espn_id] = event
        sleep(pause)
    return sorted(events.values(), key=lambda event: (str(event.get("date")), str(event["id"])))


def read_listing(raw: Path, season: int) -> list[dict] | None:
    path = season_dir(raw, season) / LISTING
    if not path.exists():
        return None
    return list(read_gzip_json(path)["events"])


def _finished(event: dict) -> bool:
    try:
        return parse_event(event).completed
    except ValueError:
        return False


@dataclass
class FetchResult:
    seasons: dict[int, int] = field(default_factory=dict)  # season -> finished games listed
    saved: int = 0
    already: int = 0
    failed: list[str] = field(default_factory=list)


def fetch(
    http: Any,
    raw: Path,
    seasons: Iterable[int],
    *,
    current: int,
    pause: float = 0.3,
    sleep: Callable[[float], None] = time.sleep,
    out: TextIO | None = None,
    clock: Callable[[], float] = time.monotonic,
    skip: Collection[str] = (),
) -> FetchResult:
    """Save every finished game's summary of the given seasons under ``raw``.

    A season's listing is read from the scoreboard unless it is saved already
    and the season is over (``season < current``); the current season is
    listed afresh each time, since its games keep finishing. Games in ``skip``
    (ESPN ids: those already read into the history database) are not fetched
    again, whether or not ``raw`` still has their file. Stops at once if the
    network policy blocks ESPN, and after too many failures in a row; the
    summaries saved by then are kept, one whole file a game.
    """
    result = FetchResult()
    for season in seasons:
        listing = read_listing(raw, season)
        if listing is None or season >= current:
            listing = list_season(http, season, pause=pause, sleep=sleep)
            write_gzip_json(
                season_dir(raw, season) / LISTING,
                {"season": season, "listed_at": datetime.now(timezone.utc).isoformat(),
                 "events": listing},
            )  # fmt: skip
        finished = [event for event in listing if _finished(event)]
        result.seasons[season] = len(finished)
        todo = [
            event
            for event in finished
            if str(event["id"]) not in skip
            and not summary_path(raw, season, str(event["id"])).exists()
        ]
        result.already += len(finished) - len(todo)
        _say(out, f"{season}: {len(finished)} finished games, {len(todo)} to fetch")
        started = clock()
        in_a_row = 0
        for done, event in enumerate(todo, start=1):
            espn_id = str(event["id"])
            try:
                payload = http.get(f"{BASE_URL}/summary", {"event": espn_id})
                if not isinstance(payload, dict) or "boxscore" not in payload:
                    raise ValueError("answer has no box score")
            except BlockedHost:
                raise
            except (HttpError, ValueError) as exc:
                result.failed.append(f"{season}/{espn_id}: {exc}")
                in_a_row += 1
                if in_a_row > MAX_FAILURES_IN_A_ROW:
                    raise RuntimeError(
                        f"{in_a_row} summaries failed in a row; last: {exc}"
                    ) from exc
                sleep(pause)
                continue
            in_a_row = 0
            write_gzip_json(summary_path(raw, season, espn_id), payload)
            result.saved += 1
            if done % 200 == 0 or done == len(todo):
                rate = done / max(clock() - started, 1e-9)
                left = (len(todo) - done) / rate if rate else 0.0
                _say(
                    out, f"  {season}: {done}/{len(todo)} ({rate:.2f}/s, {left / 60:.0f} min left)"
                )
            sleep(pause)
    return result


def _say(out: TextIO | None, line: str) -> None:
    if out is not None:
        print(line, file=out, flush=True)
