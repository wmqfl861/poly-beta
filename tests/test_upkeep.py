from __future__ import annotations

import io
import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from polybeta import cli, upkeep
from polybeta.registry import find

NOW = datetime(2026, 12, 23, 12, tzinfo=timezone.utc)


def log(folder, *runs, project="soccer"):
    """(command, hours ago, exit code) each."""
    folder.mkdir(exist_ok=True)
    with (folder / f"{project}.jsonl").open("w") as out:
        for command, ago, code in runs:
            began = (NOW - timedelta(hours=ago)).isoformat()
            out.write(json.dumps({"project": project, "command": command, "began": began, "seconds": 5, "code": code}) + "\n")


def health(path):
    out = io.StringIO()
    return upkeep.health(out=out, now=NOW, folder=path), out.getvalue()


# -------------------------------------------------------------------- the run log
@pytest.mark.parametrize(
    "argv, word",
    [
        (["scan", "--db", "x"], "scan"),
        (["--leagues", "epl", "scan"], "scan"),
        (["--db", "data/x.sqlite", "report"], "report"),
        (["--kickoff-within", "9"], "（无）"),
        ([], "（无）"),
    ],
)
def test_the_command_among_the_arguments(argv, word):
    assert upkeep.command_word(argv) == word


def test_every_run_leaves_a_line_without_its_arguments(tmp_path):
    def runner(cmd, *, cwd, env):
        return 3

    code = cli.main(["soccer", "--db", "/home/me/secret.sqlite", "scan"], out=io.StringIO(), runner=runner)
    assert code == 3
    (run,) = upkeep.runs()
    assert (run.project, run.command, run.code) == ("soccer", "scan", 3)
    assert "secret" not in (upkeep.LOGS / "soccer.jsonl").read_text()
    cli.main(["soccer", "--help"], out=io.StringIO(), runner=runner)
    assert len(upkeep.runs()) == 1


def test_a_log_that_cannot_be_written_stops_nothing(tmp_path, monkeypatch):
    blocked = tmp_path / "file"
    blocked.write_text("")
    monkeypatch.setattr(upkeep, "LOGS", blocked)
    assert cli.main(["soccer", "scan"], out=io.StringIO(), runner=lambda *a, **k: 0) == 0


# ------------------------------------------------------------------------- health
def test_all_well(tmp_path):
    path = tmp_path / "r"
    log(path, *(("scan", h, 0) for h in range(10, 0, -1)))
    code, text = health(path)
    assert code == 0 and "都正常" in text


def test_a_failing_command_is_said_with_its_last_success(tmp_path):
    path = tmp_path / "r"
    log(path, ("scan", 5, 0), ("scan", 4, 1), ("scan", 3, 2), ("settle", 2, 0))
    code, text = health(path)
    assert code == 1 and "最近连续 2 次没跑好（退出码 2），上次成功是 12-23 07:00 UTC" in text and "1 项有问题" in text


def test_a_command_that_stopped_coming_is_said(tmp_path):
    path = tmp_path / "r"
    log(path, *(("scan", 3 * n, 0) for n in range(30, 2, -1)))
    code, text = health(path)
    assert code == 1 and "已经 9.0 小时没跑，正常最多隔 8.0 小时" in text and "1 项有问题" in text
    log(path, *(("scan", 3 * n + 7, 0) for n in range(30, -1, -1)))
    assert health(path)[0] == 0  # one run missed is no news yet
    log(path, *(("settle", 24 * n, 0) for n in range(5, 0, -1)))
    assert health(path)[0] == 0
    log(path, *(("settle", 24 * n, 0) for n in range(6, 1, -1)))
    assert "已经 48.0 小时没跑" in health(path)[1]
    log(path, *(("scan", 24 * 40 + h, 0) for h in range(70, 0, -1)))
    assert health(path)[0] == 0  # given up long ago


def test_the_nba_pause_over_the_american_morning_is_no_alarm(tmp_path):
    path = tmp_path / "r"
    hours = (18.33, 19.8, 21.8, 23.33, 1.8, 3.8, 5.8)  # UTC, the schedule in its README
    now = [((NOW - timedelta(hours=12)).replace(hour=0) - timedelta(days=d) + timedelta(hours=h)) for d in range(9) for h in hours]
    ago = sorted(((NOW - t).total_seconds() / 3600 for t in now), reverse=True)
    log(path, *(("routine", h, 0) for h in ago if h > 0), project="nba")
    assert health(path)[0] == 0
    log(path, *(("routine", h, 0) for h in ago if h > 24), project="nba")
    assert "没跑，正常最多隔 16.0 小时" in health(path)[1]


def test_a_hole_is_said_by_the_run_after_it(tmp_path):
    path = tmp_path / "r"
    before = [("scan", 125 + 3 * n, 0) for n in range(30, 0, -1)]
    log(path, *before, ("scan", 0.1, 0))
    code, text = health(path)
    assert code == 1 and "断过 127.9 小时" in text
    since = [("scan", h, 0) for h in range(24, 0, -3)]
    log(path, *before, *since)
    assert "断过 104.0 小时" in health(path)[1]  # the daily look comes after several runs
    log(path, *before, ("scan", 30, 0), ("scan", 27, 0), *since)
    assert health(path)[0] == 0


def test_earlier_outages_do_not_hide_the_next(tmp_path):
    path = tmp_path / "r"
    runs = [h for h in range(24 * 35, 0, -3) if not (240 < h < 290 or 120 < h < 170)]
    log(path, *(("scan", h, 0) for h in runs))
    assert health(path)[0] == 0
    log(path, *(("scan", h + 9, 0) for h in runs))
    assert "没跑" in health(path)[1]


@pytest.mark.parametrize("command", ["fit", "report", "study", "news"])
def test_other_commands_are_only_spoken_of_when_they_failed(tmp_path, command):
    """Weekly with retries, free weekends, a look a day: nothing here says what is usual."""
    path = tmp_path / "r"
    log(path, *((command, h, 0) for h in (504, 336, 168.4, 168.2, 168, 60, 59.9)))
    assert health(path)[0] == 0
    log(path, *((command, h, int(h == 20)) for h in (504, 336, 168, 20)))
    assert "最近连续 1 次没跑好" in health(path)[1]


def test_nothing_is_said_for_ever(tmp_path):
    path = tmp_path / "r"
    log(path, *(("settle", 24 * n, int(n == 32)) for n in range(40, 31, -1)))
    assert health(path)[0] == 0
    log(path, *(("settle", 24 * n, int(n == 5)) for n in range(12, 4, -1)))
    assert health(path)[0] == 1
    log(path, *(("report", 24 * n, int(n == 5)) for n in range(12, 4, -1)))
    assert health(path)[0] == 0


def test_a_few_tries_by_hand_are_no_schedule(tmp_path):
    path = tmp_path / "r"
    log(path, *(("scan", 72 + n / 10, 0) for n in range(6, 0, -1)))
    assert health(path)[0] == 0


def test_a_try_by_hand_long_ago_is_no_alarm(tmp_path):
    path = tmp_path / "r"
    log(path, ("study", 24 * 9, 1))
    assert health(path)[0] == 0
    log(path, ("study", 5, 1))
    assert health(path)[0] == 1


def test_a_torn_line_is_passed_over(tmp_path, monkeypatch):
    path = tmp_path / "r"
    log(path, ("scan", 1, 0))
    file = path / "soccer.jsonl"
    with file.open("ab") as out:
        out.write('{"project": "soccer", "command": "（无'.encode()[:-1])  # in the middle of a character
    assert len(upkeep.runs(path)) == 1 and health(tmp_path / "none")[0] == 0
    monkeypatch.setattr(upkeep, "LOGS", path)
    upkeep.note_run("soccer", ["scan"], NOW, 1)  # is not glued to it
    assert [r.code for r in upkeep.runs()] == [0, 1] and health(path)[0] == 1
    good = json.loads(file.read_text(errors="replace").splitlines()[0])
    odd = [json.dumps(good | {"began": "2026-12-23T10:00:00"}), json.dumps(good | {"code": 1e999}), "[" * 100_000]
    file.write_text("\n".join([*odd, json.dumps(good)]) + "\n")
    assert len(upkeep.runs()) == 1


# ------------------------------------------------------------------------- backup
def database(path, bets: int):
    db = sqlite3.connect(path)
    db.executescript("DROP TABLE IF EXISTS bets; CREATE TABLE bets(id INTEGER PRIMARY KEY)")
    db.executemany("INSERT INTO bets VALUES (?)", [(i,) for i in range(bets)])
    db.commit()
    db.close()


def count(path) -> int:
    db = sqlite3.connect(path)
    try:
        return db.execute("SELECT COUNT(*) FROM bets").fetchone()[0]
    finally:
        db.close()


def test_backup_keeps_the_newest_and_yesterdays(tmp_path):
    source, target = tmp_path / "live.sqlite", tmp_path / "backup" / "live.sqlite"
    older = target.with_name("live.sqlite.prev")
    database(source, 3)
    assert upkeep.keep(source, target, ("bets",), NOW) == "bets 3"
    database(source, 5)
    upkeep.keep(source, target, ("bets",), NOW)
    assert (count(target), count(older)) == (5, 3)
    database(source, 6)
    upkeep.keep(source, target, ("bets",), NOW + timedelta(hours=5))
    assert (count(target), count(older)) == (6, 3)  # the older one stays for a day
    database(source, 7)
    upkeep.keep(source, target, ("bets",), NOW + timedelta(hours=30))
    assert (count(target), count(older)) == (7, 6)
    assert sorted(os.listdir(target.parent)) == ["live.sqlite", "live.sqlite.mark", "live.sqlite.prev"]


def test_backup_refuses_an_older_record(tmp_path):
    source, target = tmp_path / "live.sqlite", tmp_path / "copy.sqlite"
    database(source, 9)
    upkeep.keep(source, target, ("bets",), NOW)
    database(source, 2)
    with pytest.raises(ValueError, match="bets 2 比 9 少"):
        upkeep.keep(source, target, ("bets",), NOW)
    assert count(target) == 9 and not (tmp_path / "copy.sqlite.new").exists()


def test_backup_refuses_a_record_that_does_not_go_on_from_it(tmp_path):
    """Two machines take the same backup and each adds one row: the second would undo the first."""
    kept, tables = tmp_path / "kept.sqlite", ("bets",)
    one, two = tmp_path / "one.sqlite", tmp_path / "two.sqlite"
    database(one, 3)
    upkeep.keep(one, kept, tables, NOW)
    upkeep._bring(kept, two, tables)
    for path in (one, two):
        database(path, 4)
    upkeep.keep(two, kept, tables, NOW)
    with pytest.raises(ValueError, match="不是接着备份里那份写的"):
        upkeep.keep(one, kept, tables, NOW)
    upkeep.keep(two, kept, tables, NOW)  # the one that goes on from it still may
    database(tmp_path / "new.sqlite", 50)  # begun afresh, without bringing the old one in
    with pytest.raises(ValueError, match="没先取回来"):
        upkeep.keep(tmp_path / "new.sqlite", kept, tables, NOW)


def test_a_backup_cut_short_does_not_lock_the_next_one_out(tmp_path, monkeypatch):
    source, kept = tmp_path / "s.sqlite", tmp_path / "kept.sqlite"
    database(source, 3)
    upkeep.keep(source, kept, ("bets",), NOW)
    real = os.replace

    def cut(a, b):
        if str(b) == str(kept):
            raise OSError("disk full")
        real(a, b)

    monkeypatch.setattr(upkeep.os, "replace", cut)
    with pytest.raises(OSError):
        upkeep.keep(source, kept, ("bets",), NOW)
    monkeypatch.setattr(upkeep.os, "replace", real)
    upkeep.keep(source, kept, ("bets",), NOW)
    assert upkeep._marks(kept)[0] in upkeep._marks(source)


def test_backup_of_a_table_file(tmp_path):
    source, target = tmp_path / "p.csv", tmp_path / "b" / "p.csv"
    source.write_text("a\n1\n2\n")
    assert upkeep.keep(source, target, (), NOW) == "行 3"
    source.write_text("a\n1\n")
    with pytest.raises(ValueError):
        upkeep.keep(source, target, (), NOW)


def test_the_command_backs_up_what_is_there(tmp_path, monkeypatch):
    project = find("soccer")
    source = tmp_path / "s.sqlite"
    db = sqlite3.connect(source)
    db.executescript("CREATE TABLE scans(id); CREATE TABLE quotes(id); CREATE TABLE bets(id); INSERT INTO bets VALUES (1)")
    db.close()
    monkeypatch.setitem(upkeep.RECORDS, "soccer", {str(source): ("scans", "quotes", "bets")})
    out = io.StringIO()
    assert upkeep.backup(tmp_path / "to", [project, find("nba")], out=out, now=NOW) == 0
    assert "s.sqlite 备份好了（scans 0，quotes 0，bets 1）" in out.getvalue() and "poly nba routine" in out.getvalue()
    assert (tmp_path / "to" / "soccer" / "s.sqlite").exists()


def test_a_container_that_comes_and_goes(tmp_path, monkeypatch):
    """Each run starts on an empty disk: bring the record in, add to it, put it back."""
    project, keep = find("soccer"), tmp_path / "kept"
    out = io.StringIO()
    assert upkeep.restore(keep, [project], out=out) == 1 and "没有这个备份目录" in out.getvalue()
    assert upkeep.health(out=io.StringIO()) == 1
    keep.mkdir()
    monkeypatch.setattr(upkeep, "RECORDS", {"soccer": {"/nowhere/s.sqlite": ("bets",)}})
    assert upkeep.restore(keep, [project], out=io.StringIO()) == 0  # now that the folder is there
    assert upkeep.health(out=io.StringIO()) == 0
    for day in range(3):
        source = tmp_path / f"box{day}" / "data" / "s.sqlite"
        monkeypatch.setitem(upkeep.RECORDS, "soccer", {str(source): ("bets",)})
        monkeypatch.setattr(upkeep, "LOGS", tmp_path / f"box{day}" / "logs")
        out, now = io.StringIO(), NOW + timedelta(days=day)
        assert upkeep.restore(keep, [project], out=out, now=now) == 0
        assert ("取回来了" if day else "从头开始记") in out.getvalue()
        source.parent.mkdir(parents=True, exist_ok=True)
        assert (count(source) if source.exists() else 0) == day
        database(source, day + 1)
        upkeep.note_run("soccer", ["scan"], now, 0)
        assert upkeep.backup(keep, [project], out=io.StringIO(), now=now) == 0
    commands = [r.command for r in upkeep.runs()]
    assert commands.count("scan") == commands.count("backup") == commands.count("restore") == 3


def test_a_missed_nba_run_is_known_on_machines_that_come_and_go(tmp_path, monkeypatch):
    """Its ledger has a backup of its own; its run log comes along here."""
    nba, keep = find("nba"), tmp_path / "kept"
    keep.mkdir()
    codes = []
    for box, hours in enumerate((0, 6, 12, 24, 36, 48, 60, 90, 100)):
        monkeypatch.setattr(upkeep, "LOGS", tmp_path / f"box{box}")
        now = NOW + timedelta(hours=hours)
        assert upkeep.restore(keep, [nba], out=io.StringIO(), now=now) == 0
        upkeep.note_run("nba", ["routine"], now, 0)
        assert upkeep.backup(keep, [nba], out=io.StringIO(), now=now) == 0
        codes.append(upkeep.health(out=io.StringIO(), now=now))
    assert codes == [0] * 7 + [1, 1] and len(upkeep.runs()) == 9
    (keep / "nba" / "runs.jsonl").unlink()
    (keep / "nba" / "runs.jsonl").mkdir()
    out = io.StringIO()
    assert upkeep.backup(keep, [nba], out=out, now=NOW) == 1 and "运行记录没备份" in out.getvalue()


def test_a_backup_that_fails_is_known_to_health(tmp_path, monkeypatch):
    project, source = find("soccer"), tmp_path / "s.sqlite"
    monkeypatch.setitem(upkeep.RECORDS, "soccer", {str(source): ("bets",)})
    database(source, 5)
    blocked = tmp_path / "kept"
    blocked.write_text("a file where the folder should be")
    assert upkeep.backup(blocked, [project], out=io.StringIO()) == 1
    out = io.StringIO()
    assert upkeep.health(out=out) == 1 and "| soccer | backup | 1 |" in out.getvalue()


def test_no_backup_inside_the_public_repository(monkeypatch, tmp_path):
    source = tmp_path / "s.sqlite"
    database(source, 1)
    monkeypatch.setitem(upkeep.RECORDS, "soccer", {str(source): ("bets",)})
    monkeypatch.setitem(upkeep.RECORDS, "italy", {str(tmp_path / "none.csv"): ()})
    out, inside = io.StringIO(), upkeep.ROOT / "tests"
    assert upkeep.backup(inside, [find("soccer")], out=out) == 2 and "公开" in out.getvalue()
    assert upkeep.health(out=io.StringIO()) == 1  # the refusal is a failed step
    assert upkeep.restore(inside, [find("soccer")], out=out) == 1
    # Only where the step has something to do: a failure nothing can follow would stay for ever.
    assert upkeep.backup(inside, [find("nba"), find("italy")], out=out) == 2
    assert {r.project for r in upkeep.runs()} == {"soccer"}


def test_run_logs_are_added_up(tmp_path, monkeypatch):
    """A log begun here before the old one was brought in locks neither out."""
    project, source, keep = find("soccer"), tmp_path / "s.sqlite", tmp_path / "kept"
    monkeypatch.setitem(upkeep.RECORDS, "soccer", {str(source): ("bets",)})
    database(source, 5)
    upkeep.note_run("soccer", ["scan"], NOW - timedelta(days=1), 0)
    upkeep.backup(keep, [project], out=io.StringIO(), now=NOW)
    source.unlink()
    monkeypatch.setattr(upkeep, "LOGS", tmp_path / "another")
    typo = tmp_path / "typo"
    assert upkeep.restore(typo, [project], out=io.StringIO(), now=NOW + timedelta(seconds=30)) == 1
    assert upkeep.restore(keep, [project], out=io.StringIO(), now=NOW + timedelta(minutes=1)) == 0
    assert upkeep.backup(keep, [project], out=io.StringIO(), now=NOW + timedelta(minutes=2)) == 0
    assert [r.command for r in upkeep.runs()] == ["scan", "backup", "restore", "restore", "backup"]
    with (upkeep.LOGS / "soccer.jsonl").open("ab") as torn:
        torn.write("（无".encode()[:-1])
    for _ in range(2):
        assert upkeep.backup(keep, [project], out=io.StringIO(), now=NOW + timedelta(minutes=3)) == 0
    assert (upkeep.LOGS / "soccer.jsonl").read_bytes().count(b"backup") == 4
    kept = (keep / "soccer" / "runs.jsonl").read_text().splitlines()
    assert set(kept) == set(upkeep._lines(upkeep.LOGS / "soccer.jsonl"))


def test_restore_never_replaces_what_is_here(tmp_path, monkeypatch):
    project, source, keep = find("soccer"), tmp_path / "s.sqlite", tmp_path / "kept"
    monkeypatch.setitem(upkeep.RECORDS, "soccer", {str(source): ("bets",)})
    database(source, 5)
    upkeep.backup(keep, [project], out=io.StringIO(), now=NOW)
    database(source, 7)
    out = io.StringIO()
    assert upkeep.restore(keep, [project], out=out) == 0 and out.getvalue() == ""  # newer here
    database(source, 2)
    assert upkeep.restore(keep, [project], out=out) == 1 and "没有动它" in out.getvalue()
    assert count(source) == 2
    source.unlink()
    (tmp_path / "s.sqlite-wal").write_bytes(b"left over")  # would be read into the restored one
    assert upkeep.restore(keep, [project], out=out) == 1 and not source.exists()
    (tmp_path / "s.sqlite-wal").unlink()
    (tmp_path / "s.sqlite.new").write_bytes(b"half a copy from last time" * 99)
    assert upkeep.restore(keep, [project], out=out) == 0 and count(source) == 5
    (keep / "soccer" / "s.sqlite.mark").write_bytes(b"\xff\xfe\x80")
    assert upkeep.restore(keep, [project], out=out) == 1 and "没取回来" in out.getvalue()


def test_the_commands_are_there(tmp_path):
    out = io.StringIO()
    assert cli.main(["health"], out=out) == 0 and "还没有运行记录" in out.getvalue()
    assert cli.main(["backup"], out=io.StringIO()) == cli.main(["restore"], out=io.StringIO()) == 2
    assert cli.main(["restore", str(tmp_path / "none"), "soccer"], out=out) == 1
    assert cli.main(["results", "nobody"], out=io.StringIO()) == 2


def test_what_is_backed_up_is_what_the_projects_write():
    """The tables named here exist in the projects' own schemas."""
    import re

    schemas = {
        "soccer": "polysoccer/store.py", "england": "engpoly/storage.py",
        "spain": "lpoly/storage.py", "france": "ligue_poly/store.py",
    }  # fmt: skip
    for key, file in schemas.items():
        text = (find(key).path / file).read_text(encoding="utf-8")
        made = set(re.findall(r"CREATE TABLE IF NOT EXISTS (\w+)", text))
        for tables in upkeep.RECORDS[key].values():
            assert set(tables) <= made, key
