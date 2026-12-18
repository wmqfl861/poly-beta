"""The NBA's official injury report, read from the league's archive of PDFs.

Before every game each team tells the league who may miss it, and the league
publishes the list for all games as one PDF, named by US Eastern date and time:

    https://ak-static.cms.nba.com/referee/injury/Injury-Report_2025-01-15_05PM.pdf
    https://ak-static.cms.nba.com/referee/injury/Injury-Report_2026-12-05_05_00PM.pdf

Probed on 2026-12-06: the archive reaches back to December 2019 at least, with a
report for every hour of every day; from 09:00 on 2025-12-22 there is one for
every 15 minutes, named with the minute as well. A name that was never
published answers 403.

The file name gives the slot a report belongs to; the time printed in its title
says when it was made, and for the hourly reports of 2021-22 that was half past
("..._2021-12-01_05PM.pdf" is titled "Injury Report: 12/01/21 05:30 PM"). The
title is what counts as the moment the report was known.

The report is a table: game date, game time, matchup, team, player, current
status, reason. A blank cell repeats the one above it, across pages too. A
reason too long for its cell wraps onto lines above and below the player's
line. A team that has not sent its list yet shows "NOT YET SUBMITTED" in place
of players.
"""

from __future__ import annotations

import re
import sqlite3
import time
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable, Sequence
from zoneinfo import ZoneInfo

import requests

from .http import RETRIED
from .teams import TEAMS

ARCHIVE = "https://ak-static.cms.nba.com/referee/injury"
EASTERN = ZoneInfo("America/New_York")
#: The first report of the quarter-hourly archive; before it, one an hour.
QUARTER_HOURLY_FROM = datetime(2025, 12, 22, 9, 0, tzinfo=EASTERN)
STATUSES = ("Out", "Doubtful", "Questionable", "Probable", "Available")
NOT_SUBMITTED = "NOT YET SUBMITTED"

_CODES = {team.code for team in TEAMS}
_TITLE = re.compile(r"Injury Report:\s*(\d{1,2})/(\d{1,2})/(\d{2,4})\s+(\d{1,2}):(\d{2})\s*([AP]M)")
_PAGE = re.compile(r"^Page\s*\d+\s*of\s*\d+$")
_DATE = re.compile(r"^(\d{2})/(\d{2})/(\d{4})$")
_MATCHUP = re.compile(r"^([A-Z]{2,3})@([A-Z]{2,3})$")
#: Column headings, in order; each column starts at its heading's left edge.
_HEADINGS = ("Game Date", "Game Time", "Matchup", "Team", "Player Name", "Current Status", "Reason")
_COLUMNS = ("date", "time", "matchup", "team", "player", "status", "reason")


# --- where the reports are ---------------------------------------------------


def slot_of(moment: datetime) -> datetime:
    """The archive slot ``moment`` falls in: its hour, or quarter hour from 2025-12-22 09:00 on."""
    local = moment.astimezone(EASTERN).replace(second=0, microsecond=0)
    if local >= QUARTER_HOURLY_FROM:
        return local.replace(minute=local.minute - local.minute % 15)
    return local.replace(minute=0)


def previous_slot(slot: datetime) -> datetime:
    """The slot before ``slot`` (which must be one)."""
    return slot_of(slot - timedelta(minutes=1))


def file_name(slot: datetime) -> str:
    """The archive's name for the report of ``slot``."""
    local = slot.astimezone(EASTERN)
    hour = local.hour % 12 or 12
    half = "AM" if local.hour < 12 else "PM"
    if local >= QUARTER_HOURLY_FROM:
        return f"Injury-Report_{local:%Y-%m-%d}_{hour:02d}_{local.minute:02d}{half}.pdf"
    return f"Injury-Report_{local:%Y-%m-%d}_{hour:02d}{half}.pdf"


def report_url(slot: datetime) -> str:
    return f"{ARCHIVE}/{file_name(slot)}"


#: How long after the time in its title a report counts as known. The time in
#: the title is when it was made; publishing takes a few minutes.
KNOWN_AFTER = timedelta(minutes=15)


def expected_made(slot: datetime) -> datetime:
    """When the report of ``slot`` is made: half past for the hourly ones (checked
    on reports from 2021-22 to 2025-26), on the slot for the quarter-hourly ones."""
    local = slot.astimezone(EASTERN)
    return local if local >= QUARTER_HOURLY_FROM else local + timedelta(minutes=30)


def known_slot(moment: datetime, lag: timedelta = KNOWN_AFTER) -> datetime:
    """The slot of the newest report known at ``moment``."""
    cutoff = moment - lag
    slot = slot_of(cutoff)
    while expected_made(slot) > cutoff:
        slot = previous_slot(slot)
    return slot


# --- what a report says ------------------------------------------------------


@dataclass(frozen=True)
class Entry:
    """One line of the report: a player and his status for one game, or a team not yet heard from."""

    game_date: date
    tip: str  # "07:30 (ET)"
    away: str  # team codes, as everywhere in this tool: "bos"
    home: str
    team: str
    player: str | None  # "Cunningham, Cade"; None for a team that has not submitted
    status: str | None  # one of STATUSES; None for a team that has not submitted
    reason: str

    @property
    def submitted(self) -> bool:
        return self.player is not None


@dataclass(frozen=True)
class Report:
    made: datetime  # the time in the title, US Eastern
    entries: tuple[Entry, ...]
    #: Lines that could not be read as an entry, kept so that a change of layout shows.
    unread: tuple[str, ...] = ()


@dataclass(frozen=True)
class Word:
    page: int
    x0: float
    top: float
    text: str


def read_words(path: str | Path) -> list[Word]:
    """The words of a report PDF with their positions (needs pdfplumber)."""
    import pdfplumber  # only the archive needs it; the model does not

    words: list[Word] = []
    with pdfplumber.open(str(path)) as pdf:
        for number, page in enumerate(pdf.pages):
            for word in page.extract_words(x_tolerance=1.5, y_tolerance=2):
                words.append(Word(number, float(word["x0"]), float(word["top"]), word["text"]))
    return words


_BBOX_PAGE = re.compile(r"<page\b")
_BBOX_WORD = re.compile(
    r'<word xMin="([0-9.]+)" yMin="([0-9.]+)" xMax="[0-9.]+" yMax="[0-9.]+">([^<]*)</word>'
)


def read_words_fast(path: str | Path) -> list[Word]:
    """The same words as :func:`read_words`, from poppler's ``pdftotext -bbox``: ten times faster."""
    import html
    import subprocess

    done = subprocess.run(
        ["pdftotext", "-bbox", str(path), "-"], capture_output=True, text=True, check=True
    )
    words: list[Word] = []
    page = -1
    for line in done.stdout.splitlines():
        if _BBOX_PAGE.search(line):
            page += 1
            continue
        found = _BBOX_WORD.search(line)
        if found:
            x0, top, text = found.groups()
            words.append(Word(page, float(x0), float(top), html.unescape(text)))
    return words


def read_report(path: str | Path) -> Report:
    """Read a report PDF, with poppler when it is installed, else with pdfplumber."""
    import shutil

    if shutil.which("pdftotext"):
        return parse_words(read_words_fast(path))
    return parse_words(read_words(path))


@dataclass
class _Line:
    page: int
    top: float
    cells: dict[str, str]
    text: str


def _lines(words: Sequence[Word], tolerance: float = 2.0) -> list[tuple[int, float, list[Word]]]:
    """Words grouped into printed lines, in reading order."""
    out: list[tuple[int, float, list[Word]]] = []
    for word in sorted(words, key=lambda w: (w.page, w.top, w.x0)):
        if out and out[-1][0] == word.page and abs(out[-1][1] - word.top) <= tolerance:
            out[-1][2].append(word)
        else:
            out.append((word.page, word.top, [word]))
    for _, _, members in out:
        members.sort(key=lambda w: w.x0)
    return out


def _column_edges(lines: list[tuple[int, float, list[Word]]]) -> list[float] | None:
    """Left edge of each column, from the line of headings."""
    for _, _, members in lines:
        text = " ".join(w.text for w in members)
        if "Matchup" not in text or "Reason" not in text:
            continue
        edges = []
        position = 0
        for heading in _HEADINGS:
            first = heading.split()[0]
            while position < len(members) and members[position].text != first:
                position += 1
            if position == len(members):
                return None
            edges.append(members[position].x0 - 2.0)
            position += len(heading.split())
        return edges
    return None


def parse_words(words: Sequence[Word]) -> Report:
    """Read the table out of a report's words."""
    lines = _lines(words)
    made = None
    for _, _, members in lines:
        match = _TITLE.search(" ".join(w.text for w in members))
        if match:
            made = _title_time(match)
            break
    if made is None:
        raise ValueError("no 'Injury Report: <date> <time>' title found")
    edges = _column_edges(lines)
    if edges is None:
        raise ValueError("no line of column headings found")

    table: list[_Line] = []
    for page, top, members in lines:
        text = " ".join(w.text for w in members)
        if _TITLE.search(text) or _PAGE.match(text) or ("Matchup" in text and "Reason" in text):
            continue
        cells: dict[str, list[str]] = {}
        for word in members:
            column = _COLUMNS[0]
            for name, edge in zip(_COLUMNS, edges):
                if word.x0 >= edge:
                    column = name
            cells.setdefault(column, []).append(word.text)
        table.append(_Line(page, top, {k: " ".join(v) for k, v in cells.items()}, text))

    # A line with a status, or a team not heard from, is an entry. Every other
    # line holds pieces of cells that did not fit on the entry's line: a
    # wrapped reason, or a team, matchup or date printed level with the first
    # line of a wrapped reason. Each belongs to the nearest entry line on its page.
    anchors = [
        i
        for i, line in enumerate(table)
        if line.cells.get("status") in STATUSES or NOT_SUBMITTED in line.text
    ]
    pieces: dict[int, list[_Line]] = {i: [] for i in anchors}
    unread: list[str] = []
    for i, line in enumerate(table):
        if i in pieces:
            continue
        same_page = [a for a in anchors if table[a].page == line.page]
        if "player" in line.cells or "status" in line.cells or not same_page:
            unread.append(line.text)
            continue
        nearest = min(same_page, key=lambda a: (abs(table[a].top - line.top), -a))
        pieces[nearest].append(line)

    entries: list[Entry] = []
    current = {"date": None, "time": "", "matchup": None, "team": None}
    for i in anchors:
        line = table[i]
        parts = sorted(pieces[i] + [line], key=lambda part: part.top)
        for key in current:
            found = line.cells.get(key) or next(
                (part.cells[key] for part in parts if part.cells.get(key)), None
            )
            if found:
                current[key] = found
        reason = " ".join(part.cells["reason"] for part in parts if part.cells.get("reason"))
        try:
            entry = _entry(current, line.cells, reason)
        except ValueError as exc:
            unread.append(f"{line.text} ({exc})")
            continue
        entries.append(entry)
    return Report(made, tuple(entries), tuple(unread))


def _title_time(match: re.Match) -> datetime:
    month, day, year, hour, minute, half = match.groups()
    year_number = int(year) + (2000 if len(year) == 2 else 0)
    hour_number = int(hour) % 12 + (12 if half == "PM" else 0)
    return datetime(year_number, int(month), int(day), hour_number, int(minute), tzinfo=EASTERN)


def _entry(current: dict, cells: dict[str, str], reason: str) -> Entry:
    found = _DATE.match(current["date"] or "")
    if not found:
        raise ValueError(f"no game date: {current['date']!r}")
    game_date = date(int(found.group(3)), int(found.group(1)), int(found.group(2)))
    teams = _MATCHUP.match(current["matchup"] or "")
    if not teams:
        raise ValueError(f"no matchup: {current['matchup']!r}")
    away, home = teams.group(1).lower(), teams.group(2).lower()
    if away not in _CODES or home not in _CODES:
        raise ValueError(f"unknown team in matchup {current['matchup']!r}")
    team = team_code(current["team"] or "")
    if team not in (away, home):
        raise ValueError(f"team {current['team']!r} is not in {current['matchup']}")
    if NOT_SUBMITTED in reason or NOT_SUBMITTED in " ".join(cells.values()):
        return Entry(game_date, current["time"], away, home, team, None, None, NOT_SUBMITTED)
    player = cells.get("player")
    if not player:
        raise ValueError("status without a player")
    return Entry(game_date, current["time"], away, home, team, player, cells["status"], reason)


def team_code(name: str) -> str | None:
    """The team a report's full team name means ("LA Clippers" -> "lac")."""
    clean = " ".join(name.split())
    for team in TEAMS:
        if clean == team.name or clean.endswith(" " + team.nickname):
            return team.code
    return None


# --- reasons -------------------------------------------------------------------

#: What a reason says about why a player is listed, coarsely.
REASONS = ("injury", "rest", "g_league", "personal", "suspension", "other")


def reason_kind(reason: str) -> str:
    text = reason.lower()
    if text.startswith("g league"):
        return "g_league"
    if "suspension" in text:
        return "suspension"
    if text.startswith("rest") or "; rest" in text or "- rest" in text:
        return "rest"
    if "management" in text and "injury/illness" in text:
        return "rest"  # "Injury Management": held out to rest an old injury
    if text.startswith("injury/illness") or "protocol" in text:
        return "injury"
    if "personal" in text or "not with team" in text:
        return "personal"
    return "other"


# --- player names --------------------------------------------------------------

_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def name_key(name: str) -> str:
    """A player's name reduced for matching: "Pippen Jr., Scotty" and "Scotty Pippen Jr." agree.

    A report name ("Last, First") is turned around first. Accents, dots,
    apostrophes, hyphens and generational suffixes are dropped.
    """
    if "," in name:
        last, first = name.split(",", 1)
        name = f"{first} {last}"
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    plain = re.sub(r"[.'’`]", "", plain.lower())
    plain = re.sub(r"[^a-z]+", " ", plain)
    return " ".join(part for part in plain.split() if part not in _SUFFIXES)


def match_names(listed: Iterable[str], roster: dict[str, str]) -> dict[str, str]:
    """Report names matched to athlete ids, from ``roster`` (athlete id -> name).

    The full name first; then first initial and last name; then the last name
    alone when only one player on the roster has it. A name that matches
    nobody, or more than one player, is left out.
    """
    by_key: dict[str, set[str]] = {}
    by_initial: dict[str, set[str]] = {}
    by_last: dict[str, set[str]] = {}
    for athlete, name in roster.items():
        key = name_key(name)
        if not key:
            continue
        parts = key.split()
        by_key.setdefault(key, set()).add(athlete)
        by_initial.setdefault(f"{parts[0][0]} {parts[-1]}", set()).add(athlete)
        by_last.setdefault(parts[-1], set()).add(athlete)
    out: dict[str, str] = {}
    for name in listed:
        key = name_key(name)
        if not key:
            continue
        parts = key.split()
        for table, probe in (
            (by_key, key),
            (by_initial, f"{parts[0][0]} {parts[-1]}"),
            (by_last, parts[-1]),
        ):
            found = table.get(probe, set())
            if len(found) == 1:
                out[name] = next(iter(found))
                break
            if len(found) > 1:
                break
    return out


# --- fetching and keeping ------------------------------------------------------


class ArchiveError(RuntimeError):
    pass


def fetch(
    session: requests.Session,
    url: str,
    *,
    attempts: int = 3,
    timeout: float = 30.0,
    sleep: Callable[[float], None] = time.sleep,
) -> bytes | None:
    """The PDF at ``url``, or None when the archive has no such report (403 or 404).

    A refusal by the network proxy is an error, not a missing report. A
    connection that fails, stalls or breaks off while the body is read, and an
    answer that is not a PDF, are tried again (``http.RETRIED``).
    """
    problem = "no attempt made"
    for attempt in range(attempts):
        if attempt:
            sleep(2.0**attempt)
        try:
            response = session.get(url, timeout=timeout)
        except requests.exceptions.ProxyError as exc:
            raise ArchiveError(f"the network proxy refused {url}: {exc}") from exc
        except RETRIED as exc:
            problem = f"{type(exc).__name__}: {exc}"
            continue
        if response.status_code in (403, 404):
            return None
        if response.status_code == 429 or response.status_code >= 500:
            problem = f"HTTP {response.status_code}"
            continue
        if response.status_code != 200:
            raise ArchiveError(f"HTTP {response.status_code} for {url}")
        body = response.content
        if not body.startswith(b"%PDF"):
            problem = "the answer is not a PDF"
            continue
        return body
    raise ArchiveError(f"{url} failed after {attempts} attempts: {problem}")


SCHEMA = """
CREATE TABLE IF NOT EXISTS reports (
    slot    TEXT PRIMARY KEY,   -- UTC ISO time of the archive slot
    made    TEXT,               -- UTC ISO time in the report's title; NULL when not published
    entries INTEGER NOT NULL,
    unread  INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS entries (
    slot      TEXT NOT NULL,
    game_date TEXT NOT NULL,
    tip       TEXT NOT NULL,
    away      TEXT NOT NULL,
    home      TEXT NOT NULL,
    team      TEXT NOT NULL,
    player    TEXT,
    status    TEXT,
    reason    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS entries_by_slot ON entries(slot);
CREATE INDEX IF NOT EXISTS reports_by_made ON reports(made);
"""


@dataclass(frozen=True)
class Known:
    """A report as stored: when it was made and what it said."""

    slot: datetime
    made: datetime
    entries: tuple[Entry, ...]


class InjuryArchive:
    """The reports fetched so far, in SQLite; a slot never published is remembered too."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(self.path))
        self.db.executescript(SCHEMA)

    def __enter__(self) -> "InjuryArchive":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self.db.commit()
        self.db.close()

    def has(self, slot: datetime) -> bool:
        row = self.db.execute("SELECT 1 FROM reports WHERE slot = ?", (_utc(slot),)).fetchone()
        return row is not None

    def add(self, slot: datetime, report: Report | None) -> None:
        key = _utc(slot)
        self.db.execute("DELETE FROM entries WHERE slot = ?", (key,))
        if report is None:
            self.db.execute("INSERT OR REPLACE INTO reports VALUES (?, NULL, 0, 0)", (key,))
            return
        self.db.execute(
            "INSERT OR REPLACE INTO reports VALUES (?, ?, ?, ?)",
            (key, _utc(report.made), len(report.entries), len(report.unread)),
        )
        self.db.executemany(
            "INSERT INTO entries VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    key,
                    e.game_date.isoformat(),
                    e.tip,
                    e.away,
                    e.home,
                    e.team,
                    e.player,
                    e.status,
                    e.reason,
                )  # fmt: skip
                for e in report.entries
            ],
        )

    def commit(self) -> None:
        self.db.commit()

    def made_times(self) -> list[tuple[datetime, datetime]]:
        """(made, slot) of every published report, in order of making."""
        rows = self.db.execute(
            "SELECT made, slot FROM reports WHERE made IS NOT NULL ORDER BY made"
        ).fetchall()
        return [(_parse(made), _parse(slot)) for made, slot in rows]

    def report(self, slot: datetime) -> Known | None:
        key = _utc(slot)
        row = self.db.execute("SELECT made FROM reports WHERE slot = ?", (key,)).fetchone()
        if row is None or row[0] is None:
            return None
        entries = tuple(
            Entry(date.fromisoformat(d), tip, away, home, team, player, status, reason)
            for d, tip, away, home, team, player, status, reason in self.db.execute(
                "SELECT game_date, tip, away, home, team, player, status, reason"
                " FROM entries WHERE slot = ? ORDER BY rowid",
                (key,),
            )
        )
        return Known(_parse(key), _parse(row[0]), entries)


def _utc(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat()


def _parse(text: str) -> datetime:
    return datetime.fromisoformat(text)


@dataclass
class FetchResult:
    fetched: int = 0
    missing: int = 0
    failed: int = 0
    unread_lines: int = 0
    skipped: int = 0


def fetch_slots(
    archive: InjuryArchive,
    slots: Iterable[datetime],
    *,
    session: requests.Session | None = None,
    keep_pdfs: Path | None = None,
    pause: float = 0.05,
    progress: Callable[[str], None] | None = None,
    reader: Callable[[Path], Report] = read_report,
    scratch: Path | None = None,
) -> FetchResult:
    """Fetch and read every slot not yet in ``archive``.

    The PDF is written to ``keep_pdfs`` when given (else to a scratch file
    that is overwritten), read, and stored. A PDF that cannot be read counts
    as failed and is not stored, so that it is tried again next time.
    """
    session = session if session is not None else requests.Session()
    result = FetchResult()
    todo = sorted({slot_of(s) for s in slots})
    work = scratch if scratch is not None else Path("data") / "injury_scratch.pdf"
    work.parent.mkdir(parents=True, exist_ok=True)
    for number, slot in enumerate(todo, 1):
        if archive.has(slot):
            result.skipped += 1
            continue
        body = fetch(session, report_url(slot))
        if body is None:
            archive.add(slot, None)
            result.missing += 1
        else:
            target = keep_pdfs / file_name(slot) if keep_pdfs is not None else work
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(body)
            try:
                report = reader(target)
            except Exception as exc:  # noqa: BLE001 - a layout we cannot read is reported, not fatal
                result.failed += 1
                if progress:
                    progress(f"  {file_name(slot)}: {exc}")
                continue
            archive.add(slot, report)
            result.fetched += 1
            result.unread_lines += len(report.unread)
        if number % 50 == 0:
            archive.commit()
            if progress:
                progress(
                    f"{number}/{len(todo)} slots: {result.fetched} read, {result.missing} missing,"
                    f" {result.failed} failed, {result.skipped} already had"
                )
        if pause:
            time.sleep(pause)
    archive.commit()
    return result


def latest_known(
    made_times: Sequence[tuple[datetime, datetime]], moment: datetime, lag: timedelta
) -> tuple[datetime, datetime] | None:
    """(made, slot) of the last report made at least ``lag`` before ``moment``, if any."""
    from bisect import bisect_right

    cutoff = moment - lag
    index = bisect_right([made for made, _ in made_times], cutoff)
    return made_times[index - 1] if index else None
