"""The record: what was quoted, what was bet on paper, how it closed and what it paid."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path

from .contracts import Contract

SCHEMA = """
CREATE TABLE IF NOT EXISTS scans(
  id INTEGER PRIMARY KEY, at TEXT NOT NULL, version TEXT NOT NULL, code TEXT NOT NULL,
  matches INTEGER, priced INTEGER, note TEXT);
CREATE TABLE IF NOT EXISTS matches(
  key TEXT PRIMARY KEY, league TEXT NOT NULL, home TEXT NOT NULL, away TEXT NOT NULL,
  kickoff TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS contracts(
  yes TEXT PRIMARY KEY, no TEXT NOT NULL, match TEXT NOT NULL, condition TEXT NOT NULL,
  kind TEXT NOT NULL, side TEXT NOT NULL, line REAL, period TEXT NOT NULL, score TEXT,
  listed INTEGER NOT NULL, family TEXT NOT NULL, title TEXT NOT NULL, rate REAL NOT NULL, exponent REAL NOT NULL,
  close REAL, close_from TEXT, close_at TEXT, paid REAL, paid_at TEXT);
CREATE TABLE IF NOT EXISTS anchors(
  scan INTEGER NOT NULL, match TEXT NOT NULL, home REAL, away REAL, rho REAL, miss REAL,
  markets INTEGER, note TEXT, PRIMARY KEY(scan, match));
CREATE TABLE IF NOT EXISTS quotes(
  yes TEXT NOT NULL, version TEXT NOT NULL, slot INTEGER NOT NULL, scan INTEGER NOT NULL,
  at TEXT NOT NULL, hours REAL NOT NULL, bid REAL, ask REAL, fair REAL NOT NULL, error REAL NOT NULL,
  later REAL, later_at TEXT,
  PRIMARY KEY(yes, version, slot));
CREATE TABLE IF NOT EXISTS bets(
  id INTEGER PRIMARY KEY, version TEXT NOT NULL, scan INTEGER NOT NULL, match TEXT NOT NULL,
  yes TEXT NOT NULL, token TEXT NOT NULL, side TEXT NOT NULL, style TEXT NOT NULL DEFAULT 'make',
  at TEXT NOT NULL, until TEXT, hours REAL NOT NULL, price REAL NOT NULL, fee REAL NOT NULL DEFAULT 0, shares REAL NOT NULL,
  fair REAL NOT NULL, error REAL NOT NULL, value REAL NOT NULL, queue REAL NOT NULL,
  filled REAL, close REAL, paid REAL, state TEXT NOT NULL DEFAULT 'open', settled_at TEXT);
CREATE INDEX IF NOT EXISTS bets_by_match ON bets(match);
CREATE INDEX IF NOT EXISTS contracts_by_match ON contracts(match);
"""

ADDED = {"style": "TEXT NOT NULL DEFAULT 'make'", "fee": "REAL NOT NULL DEFAULT 0"}
"""Columns of ``bets`` that a file begun under anchor-2 does not have yet. It only knew bids,
which pay no fee, so what is filled in is what was meant."""


def stamp(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat(timespec="seconds")


def moment(text: str) -> datetime:
    return datetime.fromisoformat(text)


def contract_of(row: sqlite3.Row) -> Contract:
    score = tuple(json.loads(row["score"])) if row["score"] else None
    return Contract(row["kind"], row["side"], row["line"], row["period"], score, row["listed"])


class Store:
    def __init__(self, path: str | Path) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), timeout=30)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        if self._missing():
            self.db.execute("BEGIN IMMEDIATE")  # another run may be opening the same file
            for name in self._missing():
                self.db.execute(f"ALTER TABLE bets ADD COLUMN {name} {ADDED[name]}")
            self.db.commit()

    def _missing(self) -> list[str]:
        have = {row["name"] for row in self.rows("PRAGMA table_info(bets)")}
        return [name for name in ADDED if name not in have]

    def close(self) -> None:
        self.db.close()

    def rows(self, sql: str, values: Sequence[object] = ()) -> list[sqlite3.Row]:
        return self.db.execute(sql, values).fetchall()

    def add(self, table: str, *, replace: bool = False, **values: object) -> int:
        names = ", ".join(values)
        marks = ", ".join("?" for _ in values)
        verb = "INSERT OR REPLACE" if replace else "INSERT"
        done = self.db.execute(f"{verb} INTO {table}({names}) VALUES({marks})", tuple(values.values()))
        return int(done.lastrowid or 0)

    def change(self, sql: str, values: Iterable[object] = ()) -> int:
        return self.db.execute(sql, tuple(values)).rowcount

    def save(self) -> None:
        self.db.commit()

    def undo(self) -> None:
        self.db.rollback()
