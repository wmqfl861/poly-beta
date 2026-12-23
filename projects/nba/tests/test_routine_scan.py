"""The scheduled run, ``scripts/routine_scan.sh``, with every nbapoly command faked.

The script is copied into a tree of its own (it works from the folder above
its own) with a ``python`` first on its PATH (``fake_python.py``) that writes
down every call and answers it with fixed output. The scheduled tasks rely on
the script's arguments and on its last lines: ``report: <path>``, then the
report's first three lines, which hold the summary of the paper bets.
"""

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pytest

from nbapoly.history import season_of

ROOT = Path(__file__).resolve().parents[1]
FAKE = Path(__file__).resolve().with_name("fake_python.py")
pytestmark = pytest.mark.skipif(shutil.which("bash") is None, reason="the script needs bash")

SCAN = [
    "-m", "nbapoly", "scan", "--bankroll", "1000", "--hours", "48",
    "--db", "data/nbapoly.sqlite", "--own", "--players", "--morale", "--tz", "Asia/Shanghai",
]  # fmt: skip
SUMMARY = "模拟盘这次记了：第一版已停；自建模型 1 笔；球员模型 0 笔。全部只记录，不是下注建议。"


@dataclass
class Run:
    status: int
    lines: list[str]
    calls: list[dict]
    tree: Path
    reports: Path
    backup: Path
    #: The commands run with a time limit, as ``timeout`` was given them.
    limited: list[str]
    #: What ``flock`` was given, once a run.
    locked: list[str]

    @property
    def commands(self) -> list[str]:
        return [call["command"] for call in self.calls]

    def call(self, command: str) -> list[str]:
        (found,) = [call["argv"] for call in self.calls if call["command"] == command]
        return found

    def backups(self) -> list[str]:
        """The arguments of each backup, source and destination."""
        return [call["argv"][1:] for call in self.calls if call["command"] == "backup_db.py"]


def database(path: Path, rows: int = 50) -> None:
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE kept (id INTEGER PRIMARY KEY, note TEXT)")
        db.executemany("INSERT INTO kept (note) VALUES (?)", [("x" * 200,)] * rows)
    db.close()


def tree_at(tmp_path: Path) -> Path:
    """A copy of the scripts, and data/ with the three databases and the totals price records."""
    tree = tmp_path / "tree"
    (tree / "scripts").mkdir(parents=True)
    for name in ("routine_scan.sh", "backup_db.py"):
        shutil.copy2(ROOT / "scripts" / name, tree / "scripts" / name)
    (tree / "data" / "early_totals").mkdir(parents=True)
    (tree / "data" / "early_totals" / "history.jsonl").write_text("{}\n")
    for name in ("nbapoly", "history", "injuries"):
        database(tree / "data" / f"{name}.sqlite")
    return tree


REAL_FLOCK = shutil.which("flock")


def run(
    tmp_path: Path, *flags: str, fail=(), env=None, tree: Path | None = None, lock: bool = True
) -> Run:
    tree = tree if tree is not None else tree_at(tmp_path)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    launcher = bin_dir / "python"
    launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE}" "$@"\n')
    launcher.chmod(0o755)
    # The commands given a time limit are written down, and run without one.
    limiter = bin_dir / "timeout"
    limiter.write_text('#!/bin/sh\necho "$*" >> "$FAKE_TIMEOUT_LOG"\nshift\nexec "$@"\n')
    limiter.chmod(0o755)
    # The real flock takes the lock, waiting a second rather than 15 minutes.
    locker = bin_dir / "flock"
    locker.unlink(missing_ok=True)
    if lock and REAL_FLOCK is not None:
        locker.write_text(
            f'#!/bin/sh\necho "$*" >> "$FAKE_FLOCK_LOG"\nshift 2\nexec "{REAL_FLOCK}" -w 1 "$@"\n'
        )
        locker.chmod(0o755)
    log = tmp_path / "calls.jsonl"
    log.unlink(missing_ok=True)
    limits = tmp_path / "limits.txt"
    limits.unlink(missing_ok=True)
    locks = tmp_path / "locks.txt"
    locks.unlink(missing_ok=True)
    environment = {
        "PATH": f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}",
        "HOME": str(tmp_path),
        "PYTHONPATH": str(ROOT / "src"),
        "FAKE_PYTHON_LOG": str(log),
        "FAKE_PYTHON_FAIL": ",".join(fail),
        "FAKE_TIMEOUT_LOG": str(limits),
        "FAKE_FLOCK_LOG": str(locks),
        **(env or {}),
    }
    reports, backup = tmp_path / "reports", tmp_path / "backup"
    done = subprocess.run(
        [str(tree / "scripts" / "routine_scan.sh"), str(reports), str(backup), *flags],
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    limited = limits.read_text().splitlines() if limits.exists() else []
    locked = locks.read_text().splitlines() if locks.exists() else []
    return Run(
        done.returncode, done.stdout.splitlines(), calls, tree, reports, backup, limited, locked
    )


def ending(result: Run) -> list[str]:
    """What the scheduled tasks read: the report's path and its first three lines."""
    (at,) = [n for n, line in enumerate(result.lines) if line.startswith("report: ")]
    path = Path(result.lines[at].removeprefix("report: "))
    assert path.parent == result.reports and path.name.endswith("-scan.md")
    assert result.lines[at:] == [f"report: {path}", *path.read_text().splitlines()[:3]]
    return result.lines[at + 1 :]


SEASON = str(season_of(datetime.now(timezone.utc)))
FETCH = ["--first-season", SEASON, "--skip-loaded", "data/history.sqlite"]


def test_a_run_takes_each_step_in_order_and_ends_with_the_report(tmp_path):
    result = run(tmp_path)
    assert result.status == 0
    assert result.commands == [
        "ingest", "-c", "history fetch", "history load", "morale collect", "morale score",
        "scan", "backup_db.py", "ledger",
    ]  # fmt: skip
    assert result.call("ingest") == ["-m", "nbapoly", "ingest", "--db", "data/nbapoly.sqlite"]
    # The history is brought up to date before every scan, each step within 3 minutes.
    assert result.call("history fetch")[4:] == FETCH
    assert result.call("history load")[4:] == ["--first-season", SEASON]
    assert [line.split()[:2] for line in result.limited] == [["180", "python"]] * 2
    assert [line.split()[5] for line in result.limited] == ["fetch", "load"]
    assert result.call("morale collect")[4:] == ["--db", "data/nbapoly.sqlite"]
    assert result.call("morale score")[4:] == ["--db", "data/nbapoly.sqlite"]
    assert result.call("scan") == SCAN
    # The archive's backup says so when it passes 500 MB.
    archive = ["--warn-over", "500", "data/nbapoly.sqlite", f"{result.backup}/nbapoly.sqlite"]
    assert result.backups() == [archive]
    ledger = ["--db", "data/nbapoly.sqlite", "--tz", "Asia/Shanghai", "--csv"]
    assert result.call("ledger")[3:] == [*ledger, f"{result.reports}/.ledger.csv.tmp"]

    first = ending(result)
    assert first[0].startswith("# NBA 盘口扫描") and SUMMARY in first[2]
    assert not any(line.startswith("closing prices incomplete") for line in result.lines)
    # Only the archive is backed up, and it is whole; the ledger is in place.
    assert sorted(path.name for path in result.backup.iterdir()) == [
        "nbapoly.sqlite", "nbapoly.sqlite.mark",
    ]
    with sqlite3.connect(result.backup / "nbapoly.sqlite") as copy:
        assert copy.execute("SELECT COUNT(*) FROM kept").fetchone() == (50,)
    names = sorted(path.name for path in result.reports.iterdir())
    assert names[-2:] == ["模拟盘账本.csv", "模拟盘账本.md"] and len(names) == 3
    assert (result.reports / "模拟盘账本.md").read_text().startswith("# 模拟盘账本")


def test_a_failed_scan_still_ends_with_the_report_lines(tmp_path):
    result = run(tmp_path, fail=("scan",))
    assert result.status == 1
    assert "scan failed:" in result.lines
    assert "scan failed: Traceback (most recent call last)" in result.lines
    first = ending(result)
    assert first == ["# NBA 盘口扫描（2026-12-14 13:49 CST）", ""]
    assert result.commands[-2:] == ["backup_db.py", "ledger"]  # the run goes on


def test_failures_are_named_and_the_run_goes_on(tmp_path):
    result = run(tmp_path, fail=("ingest", "morale collect", "morale score", "ledger"))
    assert result.status == 1
    for prefix in ("ingest failed:", "news collection failed:", "news scoring failed:"):
        assert prefix in result.lines
    assert "ledger failed:" in result.lines
    assert result.call("scan") == SCAN
    # No ledger is written, and none of its temporary files is left behind.
    assert sorted(p.name for p in result.reports.iterdir() if not p.name.endswith("-scan.md")) == []
    assert ending(result)[2].endswith("全部只记录，不是下注建议。")


def test_closing_prices_the_ingest_could_not_read_are_passed_on(tmp_path):
    result = run(tmp_path, env={"FAKE_PYTHON_INCOMPLETE": "1"})
    (line,) = [line for line in result.lines if line.startswith("closing prices incomplete: ")]
    assert line.removeprefix("closing prices incomplete: ").startswith("收盘价这次没取全：")
    (line,) = [line for line in result.lines if line.startswith("payouts incomplete: ")]
    assert line.endswith("结算这次没取全：HTTP 502。下次运行会再取。")
    ending(result)


def test_the_news_key_is_read_from_the_backup_folder_when_the_environment_has_none(tmp_path):
    backup = tmp_path / "backup"
    backup.mkdir()
    (backup / "glm_key").write_text(" test-key \n")
    result = run(tmp_path)
    keys = {call["command"]: call["key"] for call in result.calls}
    assert keys["ingest"] is None
    assert keys["morale collect"] == keys["morale score"] == keys["scan"] == "test-key"
    # A key in the environment is left as it is.
    again = run(tmp_path, env={"NBAPOLY_GLM_API_KEY": "from-the-environment"}, tree=result.tree)
    assert {call["key"] for call in again.calls} == {"from-the-environment"}


def test_daily_also_backs_up_the_history_and_every_other_database(tmp_path):
    result = run(tmp_path, "--daily")
    assert result.status == 0
    assert result.commands == [
        "ingest", "-c", "history fetch", "history load", "morale collect", "morale score",
        "scan", "backup_db.py", "players stints", "injuries fetch", "early_totals.py",
        "backup_db.py", "backup_db.py", "ledger",
    ]  # fmt: skip
    assert result.call("history fetch")[4:] == FETCH
    assert result.call("injuries fetch")[4] == "--from"
    assert result.call("early_totals.py")[1:4] == ["fetch", "--db", "data/nbapoly.sqlite"]
    backup = result.backup
    assert result.backups() == [
        ["data/history.sqlite", f"{backup}/history.sqlite"],
        ["data/injuries.sqlite", f"{backup}/injuries.sqlite"],
        ["--warn-over", "500", "data/nbapoly.sqlite", f"{backup}/nbapoly.sqlite"],
    ]
    assert sorted(path.name for path in backup.iterdir() if path.suffix != ".mark") == [
        "early_totals.tar.gz", "history.sqlite", "injuries.sqlite", "nbapoly.sqlite",
    ]  # fmt: skip
    ending(result)


def test_what_a_failed_history_download_saved_is_still_loaded_before_the_scan(tmp_path):
    result = run(tmp_path, fail=("history fetch",))
    assert result.status == 0
    (at,) = [n for n, line in enumerate(result.lines) if line == "history update failed:"]
    assert result.lines[at + 1] == "history fetch failed: Traceback (most recent call last)"
    assert result.commands[2:5] == ["history fetch", "history load", "morale collect"]
    assert result.call("scan") == SCAN
    ending(result)
    # A failed load is said the same way, and the scan goes on.
    result = run(tmp_path, fail=("history load",), tree=result.tree)
    assert "history update failed:" in result.lines and result.call("scan") == SCAN


def test_a_history_step_that_runs_out_of_time_is_said_and_the_scan_goes_on(tmp_path):
    result = run(tmp_path, fail=("history fetch=124",))  # what timeout exits with
    (at,) = [n for n, line in enumerate(result.lines) if line == "history update failed:"]
    assert result.lines[at + 1] == "history fetch was stopped after 180 s"
    assert "history load" in result.commands and result.call("scan") == SCAN
    ending(result)


def test_without_a_history_database_none_is_started_and_the_scan_goes_on(tmp_path):
    tree = tree_at(tmp_path)
    (tree / "data" / "history.sqlite").unlink()
    result = run(tmp_path, tree=tree)
    (at,) = [n for n, line in enumerate(result.lines) if line == "history update failed:"]
    assert result.lines[at + 1] == "data/history.sqlite is missing"
    assert not [command for command in result.commands if command.startswith("history")]
    assert not (tree / "data" / "history.sqlite").exists()
    assert result.call("scan") == SCAN
    ending(result)


# --- the databases' backups and their restore ----------------------------------------


def rows(path: Path) -> int:
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        count = db.execute("SELECT COUNT(*) FROM kept").fetchone()[0]
    db.close()
    return count


def test_a_missing_archive_is_restored_from_the_backup_before_anything_else(tmp_path):
    tree = tree_at(tmp_path)
    backup = tmp_path / "backup"
    backup.mkdir()
    shutil.move(tree / "data" / "nbapoly.sqlite", backup / "nbapoly.sqlite")
    result = run(tmp_path, tree=tree)
    assert result.status == 0
    assert "restored data/nbapoly.sqlite from the backup" in result.lines
    assert result.commands[:2] == ["backup_db.py", "ingest"]
    restore = ["--restore", "--if-behind", "--settle", "0"]
    restore += [f"{backup}/nbapoly.sqlite", "data/nbapoly.sqlite"]
    assert result.backups()[0] == restore
    assert rows(tree / "data" / "nbapoly.sqlite") == 50
    ending(result)


def test_an_archive_that_cannot_be_restored_stops_the_run(tmp_path):
    tree = tree_at(tmp_path)
    backup, reports = tmp_path / "backup", tmp_path / "reports"
    backup.mkdir()
    reports.mkdir()
    (tree / "data" / "nbapoly.sqlite").unlink()
    (backup / "nbapoly.sqlite").write_bytes(b"not a database " * 100)
    (reports / "模拟盘账本.md").write_text("# 模拟盘账本\n")
    result = run(tmp_path, tree=tree)
    assert result.status == 1
    assert "archive restore failed:" in result.lines
    # Nothing is scanned, backed up or rewritten, and there is no report to read.
    assert result.commands == ["backup_db.py"]
    assert not any(line.startswith("report: ") for line in result.lines)
    assert (backup / "nbapoly.sqlite").read_bytes() == b"not a database " * 100
    assert not (tree / "data" / "nbapoly.sqlite").exists()
    assert [path.name for path in reports.iterdir()] == ["模拟盘账本.md"]


def test_the_other_databases_are_restored_when_they_can_be_and_the_scan_goes_on(tmp_path):
    tree = tree_at(tmp_path)
    backup = tmp_path / "backup"
    backup.mkdir()
    shutil.move(tree / "data" / "history.sqlite", backup / "history.sqlite")
    (tree / "data" / "injuries.sqlite").write_bytes(b"")  # an empty file is as good as none
    (backup / "injuries.sqlite").write_bytes(b"not a database " * 100)
    result = run(tmp_path, tree=tree)
    assert result.status == 0
    assert "restored data/history.sqlite from the backup" in result.lines
    assert "injuries restore failed:" in result.lines
    assert rows(tree / "data" / "history.sqlite") == 50
    assert result.call("scan") == SCAN
    ending(result)


def test_an_archive_that_shrank_does_not_replace_its_backup(tmp_path):
    backup = tmp_path / "backup"
    backup.mkdir()
    database(backup / "nbapoly.sqlite", rows=2000)  # the backup of a longer archive
    before = (backup / "nbapoly.sqlite").read_bytes()
    result = run(tmp_path)
    assert any(line.startswith("backup refused: the copy of ") for line in result.lines)
    assert "archive backup failed" in result.lines
    assert (backup / "nbapoly.sqlite").read_bytes() == before
    ending(result)


def test_daily_backs_up_only_the_databases_there_are(tmp_path):
    tree = tree_at(tmp_path)
    (tree / "data" / "injuries.sqlite").unlink()
    result = run(tmp_path, "--daily", tree=tree)
    assert [backup[-2] for backup in result.backups()] == [
        "data/history.sqlite",
        "data/nbapoly.sqlite",
    ]
    assert "injuries backup failed" not in result.lines
    ending(result)


@pytest.mark.skipif(REAL_FLOCK is None, reason="needs flock")
def test_a_run_that_finds_another_still_going_skips_and_the_next_one_runs(tmp_path):
    import fcntl

    tree = tree_at(tmp_path)
    with open(tree / "data" / ".routine.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)  # another run holds data/
        result = run(tmp_path, tree=tree)
    assert result.status == 0
    assert result.lines == ["another run is still going: skipped"]
    assert result.calls == [] and list(result.reports.iterdir()) == []
    assert result.locked == ["-w 900 9"]  # it waited 15 minutes for it (here, a second)
    after = run(tmp_path, tree=tree)
    assert after.status == 0 and after.call("scan") == SCAN
    ending(after)


def test_without_flock_the_run_goes_on_unlocked(tmp_path):
    tools = tmp_path / "tools"
    tools.mkdir()
    for name in ("bash", "dirname", "mkdir", "date", "tail", "grep", "sed", "tr", "mv", "rm"):
        found = shutil.which(name)
        if found is None:
            pytest.skip(f"needs {name}")
        (tools / name).symlink_to(found)
    result = run(tmp_path, lock=False, env={"PATH": f"{tmp_path / 'bin'}{os.pathsep}{tools}"})
    assert result.status == 0 and result.locked == []
    assert not (result.tree / "data" / ".routine.lock").exists()
    assert result.call("scan") == SCAN
    ending(result)
