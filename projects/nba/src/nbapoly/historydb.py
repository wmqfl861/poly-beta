"""The game history of the second version: ESPN summaries read into a database of their own.

``load`` reads what :mod:`nbapoly.history` saved under ``<raw>/<season>/`` into
``data/history.sqlite``, apart from the scan archive so that a scan's backup
stays small. One row per game in ``games``; the sportsbook lines ESPN kept, one
per provider, in ``lines``; the officials; the team and the full player box
scores; and the play-by-play, compressed, in ``plays``.

Loading again is cheap: a game whose saved file has not changed since it was
loaded is skipped. Every game that could not be read is listed with the
reason, and nothing is guessed.
"""

from __future__ import annotations

import json
import re
import sqlite3
import zlib
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, TextIO

from .espn import EspnGame, parse_event
from .history import LISTING, read_gzip_json, read_listing, season_dir, summary_path
from .teams import from_espn_id

SCHEMA = """
CREATE TABLE IF NOT EXISTS games (
    espn_id         TEXT PRIMARY KEY,
    season          INTEGER NOT NULL,
    season_type     INTEGER NOT NULL,
    start           TEXT NOT NULL,
    home            TEXT NOT NULL,
    away            TEXT NOT NULL,
    neutral         INTEGER NOT NULL,
    home_score      INTEGER NOT NULL,
    away_score      INTEGER NOT NULL,
    home_regulation INTEGER NOT NULL,
    away_regulation INTEGER NOT NULL,
    periods         INTEGER NOT NULL,
    venue_id        TEXT,
    attendance      INTEGER
);
CREATE INDEX IF NOT EXISTS games_by_start ON games(start);
CREATE TABLE IF NOT EXISTS lines (
    espn_id          TEXT NOT NULL,
    provider         TEXT NOT NULL,
    home_spread      REAL,
    total            REAL,
    home_spread_open REAL,
    total_open       REAL,
    PRIMARY KEY (espn_id, provider)
);
CREATE TABLE IF NOT EXISTS officials (
    espn_id  TEXT NOT NULL,
    position INTEGER NOT NULL,
    name     TEXT NOT NULL,
    PRIMARY KEY (espn_id, position)
);
CREATE TABLE IF NOT EXISTS team_box (
    espn_id TEXT NOT NULL,
    team    TEXT NOT NULL,
    fgm INTEGER, fga INTEGER, fg3m INTEGER, fg3a INTEGER, ftm INTEGER, fta INTEGER,
    oreb INTEGER, dreb INTEGER, ast INTEGER, stl INTEGER, blk INTEGER,
    tov INTEGER, team_tov INTEGER, pf INTEGER,
    PRIMARY KEY (espn_id, team)
);
CREATE TABLE IF NOT EXISTS player_box (
    espn_id    TEXT NOT NULL,
    team       TEXT NOT NULL,
    athlete_id TEXT NOT NULL,
    name       TEXT NOT NULL,
    position   TEXT,
    starter    INTEGER NOT NULL,
    played     INTEGER NOT NULL,
    reason     TEXT,
    minutes REAL, pts INTEGER, fgm INTEGER, fga INTEGER, fg3m INTEGER, fg3a INTEGER,
    ftm INTEGER, fta INTEGER, oreb INTEGER, dreb INTEGER, ast INTEGER, stl INTEGER,
    blk INTEGER, tov INTEGER, pf INTEGER, plus_minus INTEGER,
    PRIMARY KEY (espn_id, athlete_id)
);
CREATE INDEX IF NOT EXISTS player_box_by_athlete ON player_box(athlete_id);
CREATE TABLE IF NOT EXISTS plays (
    espn_id TEXT PRIMARY KEY,
    count   INTEGER NOT NULL,
    data    BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS loaded (
    espn_id  TEXT PRIMARY KEY,
    season   INTEGER NOT NULL,
    mtime    REAL NOT NULL,
    problems TEXT NOT NULL
);
"""

#: Player box-score keys as ESPN names them, and the columns they fill.
_PAIRS = {
    "fieldGoalsMade-fieldGoalsAttempted": ("fgm", "fga"),
    "threePointFieldGoalsMade-threePointFieldGoalsAttempted": ("fg3m", "fg3a"),
    "freeThrowsMade-freeThrowsAttempted": ("ftm", "fta"),
}
_COUNTS = {
    "points": "pts",
    "offensiveRebounds": "oreb",
    "defensiveRebounds": "dreb",
    "assists": "ast",
    "steals": "stl",
    "blocks": "blk",
    "turnovers": "tov",
    "fouls": "pf",
    "plusMinus": "plus_minus",
}
PLAYER_STATS = ("minutes", "pts", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
                "ast", "stl", "blk", "tov", "pf", "plus_minus")  # fmt: skip
_CLOCK = re.compile(r"^(?:(\d+):)?(\d+(?:\.\d+)?)$")


@dataclass(frozen=True)
class PlayerLine:
    team: str
    athlete_id: str
    name: str
    position: str | None
    starter: bool
    played: bool
    reason: str | None
    stats: tuple[float, ...]  # in the order of PLAYER_STATS; zeros when he did not play


def parse_players(payload: Mapping[str, Any]) -> list[PlayerLine]:
    """Every player listed in the box score, with all his counting stats."""
    out: list[PlayerLine] = []
    for entry in (payload.get("boxscore") or {}).get("players") or []:
        team = from_espn_id((entry.get("team") or {}).get("id"))
        if team is None:
            continue
        for block in entry.get("statistics") or []:
            keys = list(block.get("keys") or [])
            for row in block.get("athletes") or []:
                athlete = row.get("athlete") or {}
                if not athlete.get("id"):
                    continue
                line = dict(zip(keys, row.get("stats") or []))
                minutes = _float(line.get("minutes"))
                played = bool(line) and not row.get("didNotPlay") and minutes is not None
                values = dict.fromkeys(PLAYER_STATS, 0.0)
                if played:
                    values["minutes"] = minutes
                    for key, (made, tried) in _PAIRS.items():
                        values[made], values[tried] = _pair(line.get(key))
                    for key, column in _COUNTS.items():
                        values[column] = _count(line.get(key))
                position = (athlete.get("position") or {}).get("abbreviation")
                out.append(
                    PlayerLine(
                        team=team.code,
                        athlete_id=str(athlete["id"]),
                        name=str(athlete.get("displayName") or ""),
                        position=str(position) if position else None,
                        starter=bool(row.get("starter")),
                        played=played,
                        reason=None if played else (str(row.get("reason") or "") or None),
                        stats=tuple(float(values[name]) for name in PLAYER_STATS),
                    )
                )
    return out


def parse_team_box(payload: Mapping[str, Any]) -> dict[str, dict[str, int]]:
    """Each team's totals: shots, rebounds, assists, steals, blocks, turnovers, fouls."""
    out: dict[str, dict[str, int]] = {}
    for entry in (payload.get("boxscore") or {}).get("teams") or []:
        team = from_espn_id((entry.get("team") or {}).get("id"))
        if team is None:
            raise ValueError("box score for a side that is not an NBA team")
        stats = {s.get("name"): s.get("displayValue") for s in entry.get("statistics") or []}
        row: dict[str, int] = {}
        for key, (made, tried) in _PAIRS.items():
            row[made], row[tried] = _pair(stats.get(key))
        for key, column in (("offensiveRebounds", "oreb"), ("defensiveRebounds", "dreb"),
                            ("assists", "ast"), ("steals", "stl"), ("blocks", "blk"),
                            ("totalTurnovers", "tov"), ("teamTurnovers", "team_tov"),
                            ("fouls", "pf")):  # fmt: skip
            row[column] = _count(stats.get(key))
        out[team.code] = row
    if len(out) != 2:
        raise ValueError(f"expected two team box scores, found {len(out)}")
    return out


@dataclass(frozen=True)
class Line:
    provider: str
    home_spread: float | None
    total: float | None
    home_spread_open: float | None = None
    total_open: float | None = None


def parse_lines(payload: Mapping[str, Any]) -> list[Line]:
    """Every provider's line in ``pickcenter``: the home side's handicap and the total.

    Providers with an opening and a closing number (DraftKings) give both;
    the others give one number each, whose timing ESPN does not say.
    """
    out: list[Line] = []
    seen: set[str] = set()
    for entry in payload.get("pickcenter") or []:
        if not isinstance(entry, Mapping):
            continue
        provider = str((entry.get("provider") or {}).get("name") or "").strip()
        if not provider or provider in seen:
            continue
        spread = entry.get("pointSpread") or {}
        total = entry.get("total") or {}
        home_spread = _side_line(spread, "home", "close")
        if home_spread is None:
            home_spread = _float(entry.get("spread"))
        over_under = _side_total(total, "close")
        if over_under is None:
            over_under = _float(entry.get("overUnder"))
        if home_spread is None and over_under is None:
            continue
        seen.add(provider)
        out.append(
            Line(
                provider=provider,
                home_spread=home_spread,
                total=over_under,
                home_spread_open=_side_line(spread, "home", "open"),
                total_open=_side_total(total, "open"),
            )
        )
    return out


def _side_line(spread: Mapping[str, Any], side: str, when: str) -> float | None:
    text = str(((spread.get(side) or {}).get(when) or {}).get("line") or "").strip()
    if not text:
        return None
    if text.lower() in ("pk", "even", "ev"):
        return 0.0
    return _float(text.replace("+", ""))


def _side_total(total: Mapping[str, Any], when: str) -> float | None:
    text = str(((total.get("over") or {}).get(when) or {}).get("line") or "").strip().lower()
    if not text.startswith("o"):
        return None
    return _float(text[1:])


def parse_officials(payload: Mapping[str, Any]) -> list[str]:
    officials = (payload.get("gameInfo") or {}).get("officials") or []
    ordered = sorted(
        (o for o in officials if isinstance(o, Mapping)), key=lambda o: o.get("order") or 0
    )
    return [
        str(o.get("displayName") or o.get("fullName"))
        for o in ordered
        if o.get("displayName") or o.get("fullName")
    ]


def clock_seconds(text: Any) -> float | None:
    """Seconds left in the period from ESPN's clock text: "11:45", or "44.0" in the last minute."""
    match = _CLOCK.match(str(text or "").strip())
    if match is None:
        return None
    minutes = int(match.group(1)) if match.group(1) else 0
    return minutes * 60 + float(match.group(2))


#: Fields of a compact play, in order.
PLAY_FIELDS = ("seq", "period", "clock", "team", "type", "scoring", "shooting", "value",
               "attempted", "home_score", "away_score", "athletes", "x", "y", "text")  # fmt: skip


def compact_plays(payload: Mapping[str, Any]) -> list[list[Any]]:
    """The play-by-play as short lists (see ``PLAY_FIELDS``), in ESPN's order.

    Coordinates are kept for shots only: other plays carry a placeholder.
    """
    out: list[list[Any]] = []
    for play in payload.get("plays") or []:
        if not isinstance(play, Mapping):
            continue
        shooting = bool(play.get("shootingPlay"))
        coordinate = play.get("coordinate") or {}
        out.append(
            [
                _int(play.get("sequenceNumber")),
                _int((play.get("period") or {}).get("number")),
                clock_seconds((play.get("clock") or {}).get("displayValue")),
                _int((play.get("team") or {}).get("id")),
                _int((play.get("type") or {}).get("id")),
                int(bool(play.get("scoringPlay"))),
                int(shooting),
                _int(play.get("scoreValue")),
                _int(play.get("pointsAttempted")),
                _int(play.get("homeScore")),
                _int(play.get("awayScore")),
                [
                    _int((p.get("athlete") or {}).get("id"))
                    for p in play.get("participants") or []
                    if isinstance(p, Mapping)
                ],
                coordinate.get("x") if shooting else None,
                coordinate.get("y") if shooting else None,
                str(play.get("text") or ""),
            ]
        )
    return out


def pack_plays(plays: list[list[Any]]) -> bytes:
    return zlib.compress(json.dumps(plays, separators=(",", ":")).encode("utf-8"), 6)


def unpack_plays(blob: bytes) -> list[list[Any]]:
    return json.loads(zlib.decompress(blob).decode("utf-8"))


class HistoryDB:
    """The game history database."""

    def __init__(self, path: str | Path) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path))
        self._db.executescript(SCHEMA)

    def __enter__(self) -> "HistoryDB":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._db.close()

    @property
    def db(self) -> sqlite3.Connection:
        return self._db

    def loaded_mtime(self, espn_id: str) -> float | None:
        row = self._db.execute("SELECT mtime FROM loaded WHERE espn_id = ?", (espn_id,)).fetchone()
        return row[0] if row else None

    def store(
        self,
        game: EspnGame,
        payload: Mapping[str, Any],
        mtime: float,
    ) -> list[str]:
        """Read one summary into the tables, replacing what was there; returns the problems."""
        problems: list[str] = []
        espn_id = game.espn_id
        info = payload.get("gameInfo") or {}
        venue = info.get("venue") or {}
        try:
            teams = parse_team_box(payload)
        except (ValueError, TypeError) as exc:
            teams = {}
            problems.append(f"team box: {exc}")
        try:
            players = parse_players(payload)
        except (ValueError, TypeError) as exc:
            players = []
            problems.append(f"player box: {exc}")
        if not players:
            problems.append("no player lines")
        plays = compact_plays(payload)
        if not plays:
            problems.append("no play-by-play")
        with self._db:
            for table in ("games", "lines", "officials", "team_box", "player_box", "plays"):
                self._db.execute(f"DELETE FROM {table} WHERE espn_id = ?", (espn_id,))
            self._db.execute(
                "INSERT INTO games VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    espn_id, game.season, game.season_type,
                    game.start.isoformat(timespec="seconds"), game.home, game.away,
                    int(game.neutral), game.home_score, game.away_score,
                    game.home_regulation, game.away_regulation, game.periods,
                    str(venue.get("id")) if venue.get("id") else None,
                    _int(info.get("attendance")),
                ),
            )  # fmt: skip
            self._db.executemany(
                "INSERT INTO lines VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (espn_id, line.provider, line.home_spread, line.total,
                     line.home_spread_open, line.total_open)
                    for line in parse_lines(payload)
                ],
            )  # fmt: skip
            self._db.executemany(
                "INSERT INTO officials VALUES (?, ?, ?)",
                [(espn_id, i, name) for i, name in enumerate(parse_officials(payload), start=1)],
            )
            self._db.executemany(
                "INSERT INTO team_box VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (espn_id, team, row["fgm"], row["fga"], row["fg3m"], row["fg3a"],
                     row["ftm"], row["fta"], row["oreb"], row["dreb"], row["ast"], row["stl"],
                     row["blk"], row["tov"], row["team_tov"], row["pf"])
                    for team, row in teams.items()
                ],
            )  # fmt: skip
            self._db.executemany(
                f"INSERT OR REPLACE INTO player_box VALUES ({','.join('?' * (8 + len(PLAYER_STATS)))})",
                [
                    (espn_id, p.team, p.athlete_id, p.name, p.position, int(p.starter),
                     int(p.played), p.reason, *p.stats)
                    for p in players
                ],
            )  # fmt: skip
            if plays:
                self._db.execute(
                    "INSERT INTO plays VALUES (?, ?, ?)", (espn_id, len(plays), pack_plays(plays))
                )
            self._db.execute(
                "INSERT OR REPLACE INTO loaded VALUES (?, ?, ?, ?)",
                (espn_id, game.season, mtime, json.dumps(problems, ensure_ascii=False)),
            )
        return problems

    def plays(self, espn_id: str) -> list[list[Any]]:
        row = self._db.execute("SELECT data FROM plays WHERE espn_id = ?", (espn_id,)).fetchone()
        return unpack_plays(row[0]) if row else []

    def counts(self) -> dict[str, int]:
        return {
            table: self._db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("games", "lines", "officials", "team_box", "player_box", "plays")
        }


@dataclass
class LoadResult:
    loaded: int = 0
    unchanged: int = 0
    missing: int = 0
    unreadable: list[str] | None = None
    with_problems: int = 0

    def __str__(self) -> str:
        bad = self.unreadable or []
        return (
            f"读入 {self.loaded} 场，未变 {self.unchanged} 场，缺原始摘要 {self.missing} 场，"
            f"读不了 {len(bad)} 场，有缺项的 {self.with_problems} 场。"
        )


def loaded_ids(path: str | Path) -> set[str]:
    """The games already read into the history database at ``path``; none if there is none.

    Opened read-only, so that asking leaves no database behind.
    """
    if not Path(path).is_file():
        return set()
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        try:
            return {str(row[0]) for row in db.execute("SELECT espn_id FROM loaded")}
        except sqlite3.OperationalError:  # a database without the table has loaded nothing
            return set()


def load(
    raw: Path,
    path: Path,
    seasons: Iterable[int],
    *,
    out: TextIO | None = None,
) -> LoadResult:
    """Read every saved summary of the given seasons into the history database."""
    result = LoadResult(unreadable=[])
    with HistoryDB(path) as history:
        for season in seasons:
            listing = read_listing(raw, season)
            if listing is None:
                if out is not None:
                    print(f"{season}: 没有 {season_dir(raw, season) / LISTING}", file=out)
                continue
            for _event, game in _finished_games(listing):
                file = summary_path(raw, season, game.espn_id)
                if not file.exists():
                    result.missing += 1
                    continue
                mtime = file.stat().st_mtime
                if history.loaded_mtime(game.espn_id) == mtime:
                    result.unchanged += 1
                    continue
                try:
                    payload = read_gzip_json(file)
                    problems = history.store(game, payload, mtime)
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    result.unreadable.append(f"{season}/{game.espn_id}: {exc}")
                    continue
                result.loaded += 1
                result.with_problems += bool(problems)
            if out is not None:
                print(f"{season}: 完成（累计读入 {result.loaded} 场）", file=out, flush=True)
    return result


def _finished_games(listing: list[dict]) -> Iterator[tuple[dict, EspnGame]]:
    for event in listing:
        try:
            game = parse_event(event)
        except ValueError:
            continue
        if game.completed and game.home_score is not None:
            yield event, game


def _pair(value: Any) -> tuple[int, int]:
    text = str(value if value is not None else "").strip()
    if not text or text == "--":
        return 0, 0
    made, tried = text.split("-")
    return int(made), int(tried)


def _count(value: Any) -> int:
    text = str(value if value is not None else "").strip().replace("+", "")
    return 0 if text in ("", "--") else int(float(text))


def _float(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0
