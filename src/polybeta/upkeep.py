"""Keeping scheduled runs honest: which ones ran, which ones stopped, and a second copy of
what they recorded.

A paper record is only worth something when its gaps are known. Every ``poly <项目> ...``
leaves one line in ``logs/runs/<项目>.jsonl`` (which command, when, how long, how it ended; no
arguments, since those may name private things). ``poly health`` reads them and says what
failed last time and which scheduled command stayed away longer than it should.

``poly backup`` and ``poly restore`` are for machines that come and go: a scheduled run in a
fresh container brings the record in, adds to it and puts it back. Both are in the log too.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import uuid
from collections.abc import Iterable, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TextIO

from .registry import ROOT, Project, find

LOGS = ROOT / "logs" / "runs"
#: The longest each scheduled command may stay away, by the schedules in docs/moving.md. Written down, not guessed from the log: repeats by hand, free
#: weekends and earlier outages all look like a schedule or hide one. A command that is not
#: here is only spoken of when it failed.
EVERY = {
    ("soccer", "scan"): timedelta(hours=8),  # every 3 hours, or every 6 at the least
    ("soccer", "settle"): timedelta(hours=30),
    ("soccer", "backup"): timedelta(hours=30),
    ("nba", "routine"): timedelta(hours=16),  # up to 12.5 hours apart, over the American morning
}
#: Fewest runs, over how many days at least, that make a schedule: four tries in one
#: afternoon are none.
ENOUGH, SPAN = 4, timedelta(days=2)
#: When a command that stopped coming counts as given up.
GONE = timedelta(days=30)
#: How long a hole that is over is still spoken of: until the next daily look has seen it.
HOLE_NEWS = timedelta(hours=25)


def command_word(argv: Sequence[str]) -> str:
    """The command among the arguments: the first plain word that is no option's value."""
    for place, word in enumerate(argv):
        if re.fullmatch(r"[a-z][a-z0-9_-]*", word) and not (place and argv[place - 1].startswith("-")):
            return word
    return "（无）"


def note_run(project: str, argv: Sequence[str], began: datetime, code: int) -> None:
    """One line about a run. Trouble with the log never stops a run or changes how it ended."""
    path = LOGS / f"{project}.jsonl"
    ended = datetime.now(timezone.utc)
    line = {
        "project": project,
        "command": command_word(argv),
        "began": began.isoformat(timespec="seconds"),
        "seconds": round((ended - began).total_seconds(), 1),
        "code": code,
    }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("ab+") as log:
            # After a line cut short this one starts afresh, or both would be lost.
            torn = log.seek(0, os.SEEK_END) and (log.seek(-1, os.SEEK_END), log.read(1))[1] != b"\n"
            log.write(b"\n" * bool(torn) + json.dumps(line, ensure_ascii=False).encode() + b"\n")
    except OSError:
        pass


@dataclass(frozen=True)
class Run:
    project: str
    command: str
    began: datetime
    seconds: float
    code: int


def _lines(path: Path) -> list[str]:
    """Of a log that may have been cut off in the middle of a character."""
    return path.read_text(encoding="utf-8", errors="replace").splitlines()


def runs(folder: Path | None = None) -> list[Run]:
    lines = []
    for path in sorted((folder or LOGS).glob("*.jsonl")):
        lines += _lines(path)
    out = []
    for line in lines:
        try:
            row = json.loads(line)
            began = datetime.fromisoformat(row["began"])
            if began.tzinfo is None:
                raise ValueError("no time zone")
            out.append(
                Run(str(row["project"]), str(row["command"]), began, float(row["seconds"]), int(row["code"]))
            )
        except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
            continue  # a line cut short by a machine that went away
    return sorted(out, key=lambda run: run.began)


def scheduled(times: Sequence[datetime]) -> bool:
    """Whether these runs (oldest first) are a schedule, not a few tries by hand."""
    return len(times) >= ENOUGH and times[-1] - times[0] >= SPAN


def _hours(gap: timedelta) -> str:
    return f"{gap.total_seconds() / 3600:.1f} 小时"


def trouble(history: Sequence[Run], now: datetime) -> str:
    """What is wrong with one command, from its runs (oldest first); empty when nothing is."""
    failed = 0
    for run in reversed(history):
        if run.code == 0:
            break
        failed += 1
    if failed:
        last_good = next((r.began for r in reversed(history) if r.code == 0), None)
        since = f"，上次成功是 {last_good:%m-%d %H:%M} UTC" if last_good else "，还没有成功过"
        return f"最近连续 {failed} 次没跑好（退出码 {history[-1].code}）{since}"
    most = EVERY.get((history[-1].project, history[-1].command))
    times = [run.began for run in history]
    if most is None or not scheduled(times):
        return ""
    if now - times[-1] > most:
        return f"已经 {_hours(now - times[-1])}没跑，正常最多隔 {_hours(most)}"
    # A hole that is over is said too: a machine that checks after its own runs, or once a
    # day, would otherwise never hear of it.
    for place in range(len(times) - 1, 0, -1):
        if now - times[place] > HOLE_NEWS:
            break
        hole = times[place] - times[place - 1]
        if hole > most and scheduled(times[:place]):
            when = f"{times[place - 1]:%m-%d %H:%M} 到 {times[place]:%m-%d %H:%M} UTC"
            return f"断过 {_hours(hole)}（{when}），正常最多隔 {_hours(most)}"
    return ""


def health(*, out: TextIO, now: datetime | None = None, folder: Path | None = None) -> int:
    """Every scheduled command and what is wrong with it. 1 when something is, for an alarm."""
    now = now or datetime.now(timezone.utc)
    groups: dict[tuple[str, str], list[Run]] = {}
    for run in runs(folder):
        groups.setdefault((run.project, run.command), []).append(run)
    if not groups:
        print("还没有运行记录：poly <项目> <命令> 每跑一次记一行。", file=out)
        return 0
    print("| 项目 | 命令 | 次数 | 上次开始（UTC） | 用时（秒） | 情况 |", file=out)
    print("| --- | --- | --- | --- | --- | --- |", file=out)
    bad = 0
    for (project, command), history in sorted(groups.items()):
        # What was tried by hand and failed is worth a word for two days, and nothing for ever.
        said, away = trouble(history, now), now - history[-1].began
        by_hand = (project, command) not in EVERY or not scheduled([r.began for r in history])
        if away > (SPAN if by_hand else GONE):
            said = ""
        bad += bool(said)
        last = history[-1]
        print(
            f"| {project} | {command} | {len(history)} | {last.began:%m-%d %H:%M} | {last.seconds:.0f} | "
            f"{said or '正常'} |",
            file=out,
        )
    print(f"\n{bad} 项有问题。" if bad else "\n都正常。", file=out)
    return 1 if bad else 0


# ------------------------------------------------------------------------------- backup
#: Per project the files that cannot be made again, and in a database the tables that only
#: ever grow: a copy with fewer rows in one of them is an older record, not a newer one.
RECORDS: dict[str, dict[str, tuple[str, ...]]] = {
    "soccer": {"data/soccer.sqlite": ("scans", "quotes", "bets")},
    "england": {"data/engpoly.db": ("orders", "shadow_records")},
    "spain": {"data/lpoly.sqlite": ("bets", "quotes")},
    "germany": {
        "data/paper/experimental.csv": (),
        "data/paper/sim_trades.csv": (),
        "data/paper/shadow.csv": (),
        "data/paper/news_moves_v2.csv": (),
    },
    "italy": {"data/paper_trades.csv": ()},
    "france": {"data/ligue_poly.sqlite": ("signals", "ledger")},
}
RUNS = "runs.jsonl"
"""What the run log is called beside a project's copies."""
NBA = "nba：账本用它自己的备份（poly nba routine 报告目录 备份目录），会认出过期的副本；这里只带运行记录"
OLDER, MARK = ".prev", ".mark"


def _sizes(path: Path, tables: Sequence[str]) -> dict[str, int]:
    """Rows per table, or lines of a text file."""
    if not tables:
        with path.open("rb") as text:
            return {"行": sum(1 for _ in text)}
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=30)) as db:
        there = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        return {
            table: db.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0] if table in there else 0
            for table in tables
        }


def _copy(source: Path, target: Path, tables: Sequence[str]) -> None:
    if not tables:
        shutil.copyfile(source, target)
        return
    # The database's own copy: whole, also while a scan is writing.
    with (
        closing(sqlite3.connect(f"{source.resolve().as_uri()}?mode=ro", uri=True, timeout=60)) as live,
        closing(sqlite3.connect(target)) as copy,
    ):
        live.backup(copy)
        copy.execute("PRAGMA journal_mode=DELETE")
        said = copy.execute("PRAGMA quick_check").fetchone()[0]
        if said != "ok":
            raise sqlite3.DatabaseError(f"复制出来的数据库不完整：{said}")


def _marks(path: Path) -> list[str]:
    """The marks beside a record: which backup it was last written to or taken from (newest
    first; two of them when that backup may not have been finished)."""
    try:
        return path.with_name(path.name + MARK).read_text(encoding="utf-8").split()
    except FileNotFoundError:
        return []


def _set_marks(path: Path, marks: Sequence[str]) -> None:
    fresh = path.with_name(path.name + MARK + ".new")
    fresh.write_text("\n".join(marks) + "\n", encoding="utf-8")
    os.replace(fresh, path.with_name(path.name + MARK))


def keep(source: Path, target: Path, tables: Sequence[str], now: datetime) -> str:
    """Copy one record to ``target``, the one there before moving to ``.prev`` once a day.

    Refused when the copy there is not the one this record goes on from: another machine has
    written to it since, or this one was begun afresh, and what is there would be lost.
    Every backup gets a new mark, kept beside both, to tell. Refused too when it has fewer
    rows than the copy: something is missing here."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fresh = target.with_name(target.name + ".new")
    fresh.unlink(missing_ok=True)
    try:
        _copy(source, fresh, tables)
        sizes = _sizes(fresh, tables)
        theirs, mine = _marks(target)[:1], _marks(source)
        if target.exists():
            if theirs and theirs[0] not in mine:
                raise ValueError(
                    "这里的账本不是接着备份里那份写的（另一处也在写，或者没先取回来），没有覆盖。"
                    f"确定要用这一份，就先把备份里的 {target.name} 和 {target.name}{MARK} 改名"
                )
            fewer = [
                f"{name} {sizes[name]} 比 {count} 少"
                for name, count in _sizes(target, tables).items()
                if sizes[name] < count
            ]
            if fewer:
                raise ValueError("备份里的更新，这份像是过期的（" + "，".join(fewer) + "），没有覆盖")
            older = target.with_name(target.name + OLDER)
            day_old = now.timestamp() - 86400
            if not older.exists() or older.stat().st_mtime < day_old:
                shutil.copy2(target, older)
                os.utime(older, (now.timestamp(), now.timestamp()))
        # This side first, with the old mark still good: cut short here, the next one passes.
        new = uuid.uuid4().hex
        _set_marks(source, [new, *theirs])
        os.replace(fresh, target)
        _set_marks(target, [new])
    finally:
        fresh.unlink(missing_ok=True)
    return "，".join(f"{name} {count}" for name, count in sizes.items())


def backup(folder: Path, projects: Iterable[Project], *, out: TextIO, now: datetime | None = None) -> int:
    now = now or datetime.now(timezone.utc)
    if not _fit(folder, projects := list(projects), "backup", now, out):
        return 2
    status = 0
    for project in projects:
        if project.key == "nba":
            print(NBA, file=out)
            status |= _carry_log("backup", folder, project, out)
            continue
        records = [r for r in _records(folder, project) if r[0].exists()]
        bad = 0
        for source, kept, tables in records:
            try:
                said = keep(source, kept, tables, now)
                print(f"{project.key}：{source.name} 备份好了（{said}）", file=out)
            except (OSError, sqlite3.Error, ValueError) as error:
                print(f"{project.key}：{source.name} 没备份成：{error}", file=out)
                bad = 1
        if records:
            status |= bad | _finish("backup", folder, project, bad, now, out)
    return status


def _fit(folder: Path, projects: Sequence[Project], command: str, now: datetime, out: TextIO) -> bool:
    """Whether copies can live in this folder. A no is a failed step in the run log."""
    if ROOT.resolve() in (folder.resolve(), *folder.resolve().parents):
        print("备份目录不要放在仓库里：账本会跟着被提交，仓库是公开的", file=out)
    elif command == "restore" and not folder.is_dir():
        print(f"没有这个备份目录：{folder}。第一次用就先建好它", file=out)
    else:
        return True
    for project in projects:
        # Only where the step has something to do, and so says later that it went well.
        records = _records(folder, project)
        if records if command == "restore" else any(here.exists() for here, _, _ in records):
            note_run(project.key, [command], now, 1)
    return False


def _add_lines(source: Path, target: Path) -> None:
    """The lines of one run log that the other lacks. Logs are added up, not replaced: two
    of them are never one too old and one too new."""
    if not source.exists():
        return
    lines = dict.fromkeys([*(_lines(target) if target.exists() else ()), *_lines(source)])
    target.parent.mkdir(parents=True, exist_ok=True)
    fresh = target.with_name(target.name + ".new")
    fresh.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    os.replace(fresh, target)


def _finish(command: str, folder: Path, project: Project, bad: int, now: datetime, out: TextIO) -> int:
    """The step's own line in the run log, for ``poly health``, and the log itself."""
    note_run(project.key, [command], now, bad)
    return _carry_log(command, folder, project, out)


def _carry_log(command: str, folder: Path, project: Project, out: TextIO) -> int:
    """The run log brought in or put away. Without it a machine that comes and goes knows
    only its own runs, and none that was missed."""
    log, kept = LOGS / f"{project.key}.jsonl", folder / project.key / RUNS
    try:
        _add_lines(*((log, kept) if command == "backup" else (kept, log)))
    except OSError as error:
        print(f"{project.key}：运行记录没{'备份' if command == 'backup' else '取回来'}：{error}", file=out)
        return 1
    return 0


def _records(folder: Path, project: Project) -> list[tuple[Path, Path, tuple[str, ...]]]:
    """Each ledger of a project: where it lives, where its copy does, its tables."""
    return [
        (project.path / relative, folder / project.key / Path(relative).name, tables)
        for relative, tables in RECORDS.get(project.key, {}).items()
    ]


def _bring(kept: Path, target: Path, tables: Sequence[str]) -> None:
    left = [n for n in ("-wal", "-journal") if target.with_name(target.name + n).exists()]
    if left:
        raise OSError(f"旁边还有以前那份的 {target.name}{left[0]}，先把它挪开")
    target.parent.mkdir(parents=True, exist_ok=True)
    fresh = target.with_name(target.name + ".new")
    fresh.unlink(missing_ok=True)
    _copy(kept, fresh, tables)
    # The mark last: cut short before it, this ledger is refused as a backup, not trusted.
    target.with_name(target.name + MARK).unlink(missing_ok=True)
    os.replace(fresh, target)
    if marks := _marks(kept):
        _set_marks(target, marks[:1])


def restore(
    folder: Path, projects: Iterable[Project], *, out: TextIO, now: datetime | None = None
) -> int:
    """Bring in the copies of records this machine does not have. One it has is never
    replaced: when the backup has been written to by another machine since, or knows more,
    that is said, and somebody has to choose."""
    now = now or datetime.now(timezone.utc)
    if not _fit(folder, projects := list(projects), "restore", now, out):
        return 1
    status = 0
    for project in projects:
        if project.key == "nba":
            print(NBA, file=out)
            status |= _carry_log("restore", folder, project, out)
            continue
        records = [r for r in _records(folder, project) if r[1].exists()]
        if not records:
            print(f"{project.key}：备份里还没有它的账本，从头开始记", file=out)
        bad = 0
        for target, kept, tables in records:
            try:
                if not target.exists():
                    _bring(kept, target, tables)
                    print(f"{project.key}：{target.name} 从备份取回来了", file=out)
                    continue
                theirs, mine = _marks(kept)[:1], _marks(target)
                here, there = _sizes(target, tables), _sizes(kept, tables)
                fewer = any(here[name] < count for name, count in there.items())
                if fewer or (theirs and theirs[0] not in mine):
                    print(
                        f"{project.key}：这里的 {target.name} 不是接着备份里那份写的，没有动它。"
                        f"先把它和旁边的 {target.name}{MARK} 改名留着，再取一次",
                        file=out,
                    )
                    bad = 1
            except (OSError, sqlite3.Error, ValueError) as error:
                print(f"{project.key}：{target.name} 没取回来：{error}", file=out)
                bad = 1
        status |= bad | _finish("restore", folder, project, bad, now, out)
    return status


def chosen(words: Sequence[str], everything: Sequence[Project]) -> list[Project] | str:
    """The projects the words name (all of them without any), or the word that names none."""
    out = []
    for word in words:
        project = find(word)
        if project is None:
            return word
        out.append(project)
    return out or list(everything)
