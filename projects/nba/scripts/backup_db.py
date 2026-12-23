"""Copy a SQLite database to a backup path safely.

    python scripts/backup_db.py data/nbapoly.sqlite /mnt/project-files/nba-poly-data/nbapoly.sqlite
    python scripts/backup_db.py --allow-shrink SOURCE DESTINATION   # after checking by hand

Takes a consistent copy with SQLite's own backup (safe while another process
writes), checks it, and only then puts it in place of the old backup, so a
failed copy never replaces a good one. The destination may be a slow network
mount: the copy is read back a few seconds later to make sure it landed whole.

The databases backed up here only grow, so an empty database made where one
was lost must not replace its backup. A source that is missing or empty is
refused (and is not created by trying), and so is a copy less than half the
size of the backup it would replace: the old backup is kept, the script says
``backup refused: ...`` and exits 3. ``--allow-shrink`` lets a smaller copy
through once someone has looked. The same copy puts a backup back where a
database is missing (``routine_scan.sh``, with ``--settle 0``).

Two machines can both hold a copy of the archive (a cloud container that was
replaced, and one that woke up again). Each backup is therefore given a mark,
kept in a small file beside it (``nbapoly.sqlite.mark``) and beside the database
it was made from. A copy whose mark is not the backup's own is from a machine
that has not seen the latest backup: it is refused, because it would take away
what the other machine recorded. ``--restore`` copies a backup back with its
mark; with ``--if-behind`` only when another machine has backed up since, and
then the database that was there is kept beside it as ``....superseded-TIME``.

It says how big the copy is and how long it took (the wait for the mount to
settle not counted). With ``--warn-over MB`` a copy bigger than that gets a
line of its own, so that a backup outgrowing this way of copying is seen.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

#: The exit status of a refused copy; any other failure exits 1.
REFUSED = 3


class Refused(Exception):
    """A copy that would put a worse backup in place of the one there."""


def integrity(path: Path) -> str:
    """SQLite's verdict on a database file: ``ok``, or what is wrong with it."""
    with closing(sqlite3.connect(path)) as check:
        return check.execute("PRAGMA integrity_check").fetchone()[0]


def _mark_file(database: Path) -> Path:
    return database.with_name(database.name + ".mark")


def mark(database: Path) -> str | None:
    """The mark of the backup this file is, or was last copied to or from; None if it has none."""
    try:
        return _mark_file(database).read_text(encoding="ascii").strip() or None
    except FileNotFoundError:
        return None


def _set_mark(database: Path, value: str) -> None:
    file = _mark_file(database)
    partial = file.with_name(f"{file.name}.{os.getpid()}.part")
    partial.write_text(value + "\n", encoding="ascii")
    os.replace(partial, file)


def behind(database: Path, backup_file: Path) -> bool:
    """Whether another machine has backed up since ``database`` last saw the backup."""
    latest = mark(backup_file)
    return backup_file.exists() and latest is not None and latest != mark(database)


def restore(
    backup_file: Path, database: Path, *, settle: float = 0.0, only_if_behind: bool = False
) -> tuple[int, Path | None]:
    """Put the backup in place of ``database``: the size copied (0 when there was no need)
    and where the database that was there is kept."""
    kept = None
    present = database.exists() and database.stat().st_size > 0
    if only_if_behind and present and not behind(database, backup_file):
        return 0, None
    if present:
        kept = database.with_name(
            f"{database.name}.superseded-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}"
        )
        copy(database, kept, settle=0.0, allow_shrink=True)
    size = copy(backup_file, database, settle=settle, allow_shrink=True)
    latest = mark(backup_file)
    if latest is not None:
        _set_mark(database, latest)
    return size, kept


def backup(
    source: Path, destination: Path, *, settle: float = 10.0, allow_shrink: bool = False
) -> int:
    """Copy ``source`` over the backup ``destination``, unless another machine's is newer."""
    if source.is_file() and not allow_shrink and behind(source, destination):
        raise Refused(
            f"another machine has backed up to {destination} since {source} was last in step "
            "with it; the backup is kept (--restore --if-behind takes it over here)"
        )
    size = copy(source, destination, settle=settle, allow_shrink=allow_shrink)
    fresh = uuid.uuid4().hex
    _set_mark(destination, fresh)
    _set_mark(source, fresh)
    return size


def copy(
    source: Path, destination: Path, *, settle: float = 10.0, allow_shrink: bool = False
) -> int:
    """Copy ``source`` over ``destination``, checked; the size of the copy in bytes."""
    if not source.is_file() or source.stat().st_size == 0:
        raise Refused(f"{source} is missing or empty")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(f"{destination.name}.{os.getpid()}.part")
    try:
        # Read-only: opening a database that has gone missing must not create an empty one.
        uri = source.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as src:
            with closing(sqlite3.connect(partial)) as dst:
                src.backup(dst)
        verdict = integrity(partial)
        if verdict != "ok":
            raise RuntimeError(f"backup copy failed its integrity check: {verdict}")
        size = partial.stat().st_size
        if destination.exists() and not allow_shrink:
            before = destination.stat().st_size
            if size < before / 2:
                raise Refused(
                    f"the copy of {source} is {size / 1e6:.1f} MB, less than half of the "
                    f"{before / 1e6:.1f} MB backup it would replace; the backup is kept "
                    "(--allow-shrink to replace it after checking by hand)"
                )
        os.replace(partial, destination)
    finally:
        partial.unlink(missing_ok=True)
    time.sleep(settle)
    landed = destination.stat().st_size
    if landed != size:
        raise RuntimeError(f"backup is {landed} bytes after settling, expected {size}")
    return size


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Copy a SQLite database to a backup path safely.")
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument(
        "--allow-shrink",
        action="store_true",
        help="replace the backup even with a copy less than half its size",
    )
    parser.add_argument(
        "--settle",
        type=float,
        default=10.0,
        help="seconds to wait before reading the copy back (default 10, for a network mount)",
    )
    parser.add_argument(
        "--warn-over",
        type=float,
        default=None,
        metavar="MB",
        help="say so on a line of its own when the copy is bigger than this many MB",
    )
    parser.add_argument(
        "--restore",
        action="store_true",
        help="SOURCE is the backup: copy it back to DESTINATION, keeping what was there beside it",
    )
    parser.add_argument(
        "--if-behind",
        action="store_true",
        help="with --restore, only when another machine has backed up since",
    )
    args = parser.parse_args(argv)
    started = time.monotonic()
    if args.restore:
        try:
            size, kept = restore(
                Path(args.source),
                Path(args.destination),
                settle=args.settle,
                only_if_behind=args.if_behind,
            )
        except Refused as exc:
            print(f"restore refused: {exc}")
            return REFUSED
        if size:
            print(f"restored: {args.destination} ({size / 1e6:.1f} MB, integrity ok)")
        if kept is not None:
            print(f"kept what was there as {kept}")
        return 0
    try:
        written = backup(
            Path(args.source),
            Path(args.destination),
            settle=args.settle,
            allow_shrink=args.allow_shrink,
        )
    except Refused as exc:
        print(f"backup refused: {exc}")
        return REFUSED
    took = max(time.monotonic() - started - args.settle, 0.0)
    print(f"backup: {args.destination} ({written / 1e6:.1f} MB, {took:.1f} s, integrity ok)")
    if args.warn_over is not None and written > args.warn_over * 1e6:
        print(
            f"large database: {args.source} is {written / 1e6:.1f} MB, over {args.warn_over:g} MB;"
            f" its backup took {took:.1f} s"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
