"""The backup script is not part of the package; it is loaded from its file."""

import importlib.util
import os
import re
import sqlite3
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "backup_db.py"
_spec = importlib.util.spec_from_file_location("backup_db", SCRIPT)
backup_db = importlib.util.module_from_spec(_spec)
sys.modules["backup_db"] = backup_db
_spec.loader.exec_module(backup_db)


def database(path: Path, rows: int) -> Path:
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE kept (id INTEGER PRIMARY KEY, note TEXT)")
        db.executemany("INSERT INTO kept (note) VALUES (?)", [("x" * 500,)] * rows)
    db.close()
    return path


def rows(path: Path) -> int:
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        count = db.execute("SELECT COUNT(*) FROM kept").fetchone()[0]
    db.close()
    return count


def leftovers(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir() if path.name.endswith(".part"))


def test_a_backup_is_a_checked_copy_that_replaces_the_old_one(tmp_path, capsys):
    source = database(tmp_path / "nbapoly.sqlite", 400)
    (tmp_path / "backup").mkdir()
    destination = database(tmp_path / "backup" / "nbapoly.sqlite", 300)
    assert backup_db.main([str(source), str(destination), "--settle", "0"]) == 0
    assert rows(destination) == 400
    size = destination.stat().st_size
    out = capsys.readouterr().out
    assert re.fullmatch(
        re.escape(f"backup: {destination} ({size / 1e6:.1f} MB, ") + r"\d+\.\d s, integrity ok\)\n",
        out,
    )
    assert leftovers(destination.parent) == []
    # The first backup has nothing to be compared with.
    first = tmp_path / "elsewhere" / "nbapoly.sqlite"
    assert backup_db.backup(source, first, settle=0) == first.stat().st_size


def test_a_missing_source_is_refused_and_not_created(tmp_path, capsys):
    destination = database(tmp_path / "backup.sqlite", 300)
    before = destination.read_bytes()
    missing = tmp_path / "data" / "history.sqlite"
    with pytest.raises(backup_db.Refused, match="missing or empty"):
        backup_db.backup(missing, destination, settle=0)
    assert not missing.exists() and destination.read_bytes() == before
    assert backup_db.main([str(missing), str(destination), "--settle", "0"]) == backup_db.REFUSED
    assert capsys.readouterr().out.startswith("backup refused: ")
    assert not missing.exists() and destination.read_bytes() == before


def test_an_empty_source_is_refused(tmp_path):
    empty = tmp_path / "history.sqlite"
    empty.touch()
    destination = database(tmp_path / "backup.sqlite", 300)
    with pytest.raises(backup_db.Refused):
        backup_db.backup(empty, destination, settle=0)
    assert rows(destination) == 300


def test_a_copy_less_than_half_the_backup_is_refused_unless_allowed(tmp_path, capsys):
    destination = database(tmp_path / "backup.sqlite", 400)
    before = destination.read_bytes()
    fresh = database(tmp_path / "fresh.sqlite", 1)  # what a new, empty archive looks like
    with pytest.raises(backup_db.Refused, match="less than half"):
        backup_db.backup(fresh, destination, settle=0)
    assert destination.read_bytes() == before and leftovers(tmp_path) == []
    assert backup_db.main([str(fresh), str(destination), "--settle", "0"]) == backup_db.REFUSED
    out = capsys.readouterr().out
    assert out.startswith("backup refused: the copy of ") and "--allow-shrink" in out
    assert destination.read_bytes() == before

    # A little smaller is not refused: half of the backup is the bar.
    database(tmp_path / "most.sqlite", 300)
    backup_db.backup(tmp_path / "most.sqlite", destination, settle=0)
    assert rows(destination) == 300
    assert backup_db.main([str(fresh), str(destination), "--allow-shrink", "--settle", "0"]) == 0
    assert rows(destination) == 1


def test_a_copy_that_fails_its_check_leaves_the_old_backup(tmp_path, monkeypatch):
    source = database(tmp_path / "nbapoly.sqlite", 400)
    destination = database(tmp_path / "backup.sqlite", 300)
    checked = []

    def broken(path: Path) -> str:
        checked.append(path.name)
        return "*** in database main ***\nPage 3: btreeInitPage() returns error code 11"

    monkeypatch.setattr(backup_db, "integrity", broken)
    with pytest.raises(RuntimeError, match="integrity check"):
        backup_db.backup(source, destination, settle=0)
    assert rows(destination) == 300 and leftovers(tmp_path) == []
    # The copy is made under a name of this process's own.
    assert checked == [f"backup.sqlite.{os.getpid()}.part"]


def test_a_copy_that_does_not_land_whole_is_reported(tmp_path, monkeypatch):
    source = database(tmp_path / "nbapoly.sqlite", 400)
    destination = tmp_path / "backup.sqlite"

    def cut_short(seconds: float) -> None:
        with open(destination, "r+b") as landed:
            landed.truncate(4096)

    monkeypatch.setattr(backup_db.time, "sleep", cut_short)
    with pytest.raises(RuntimeError, match="after settling"):
        backup_db.backup(source, destination)


def test_a_copy_over_the_size_given_says_so_on_a_line_of_its_own(tmp_path, capsys):
    source = database(tmp_path / "nbapoly.sqlite", 400)
    destination = tmp_path / "backup" / "nbapoly.sqlite"
    argv = [str(source), str(destination), "--settle", "0"]
    assert backup_db.main([*argv, "--warn-over", "0.1"]) == 0
    first, large = capsys.readouterr().out.splitlines()
    assert first.startswith("backup: ")
    size = destination.stat().st_size / 1e6
    assert re.fullmatch(
        re.escape(f"large database: {source} is {size:.1f} MB, over 0.1 MB; its backup took ")
        + r"\d+\.\d s",
        large,
    )
    assert backup_db.main([*argv, "--warn-over", "500"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 1


def test_a_machine_that_fell_behind_cannot_replace_the_newer_backup(tmp_path, capsys):
    """Two containers on one backup: what the second recorded must survive the first waking up."""
    shared = tmp_path / "shared.sqlite"
    old = database(tmp_path / "old.sqlite", 300)
    assert backup_db.main(["--settle", "0", str(old), str(shared)]) == 0
    new = tmp_path / "new.sqlite"
    assert backup_db.main(["--restore", "--settle", "0", str(shared), str(new)]) == 0
    with sqlite3.connect(new) as db:
        db.execute("INSERT INTO kept (note) VALUES ('a bet only the new container saw')")
    db.close()
    assert backup_db.main(["--settle", "0", str(new), str(shared)]) == 0
    capsys.readouterr()

    assert backup_db.main(["--settle", "0", str(old), str(shared)]) == backup_db.REFUSED
    assert "another machine has backed up" in capsys.readouterr().out
    assert rows(shared) == 301

    # The one behind takes the newer copy over, keeps its own, and can back up again.
    assert backup_db.main(["--restore", "--if-behind", str(shared), str(old)]) == 0
    assert rows(old) == 301
    kept = [path for path in tmp_path.iterdir() if ".superseded-" in path.name]
    assert [rows(path) for path in kept] == [300]
    assert backup_db.main(["--settle", "0", str(old), str(shared)]) == 0
    capsys.readouterr()
    assert backup_db.main(["--restore", "--if-behind", str(shared), str(old)]) == 0
    assert capsys.readouterr().out == ""  # in step: nothing to do


def test_backups_made_before_there_were_marks_go_on_as_they_were(tmp_path):
    source = database(tmp_path / "nbapoly.sqlite", 300)
    shared = database(tmp_path / "shared.sqlite", 290)
    assert not backup_db.behind(source, shared)
    assert backup_db.main(["--settle", "0", str(source), str(shared)]) == 0
    assert rows(shared) == 300 and backup_db.mark(source) == backup_db.mark(shared) is not None
