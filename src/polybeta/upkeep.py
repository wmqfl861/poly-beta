"""Keeping scheduled runs honest: which ones ran, which ones stopped, and a second copy of
what they recorded.

A paper record is only worth something when its gaps are known. Every ``poly <项目> ...``
leaves one line in ``logs/runs/<项目>.jsonl`` (which command, when, how long, how it ended; no
arguments, since those may name private things). ``poly health`` reads them and says what
failed last time or has not come by for much longer than it used to.

``poly backup`` and ``poly restore`` are for machines that come and go: a scheduled run in a
fresh container brings the record in, adds to it and puts it back.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import statistics
from collections.abc import Iterable, Sequence
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TextIO

from .registry import ROOT, Project, find

LOGS = ROOT / "logs" / "runs"
#: A command is late when it has been away this many times its usual gap ...
LATE = 3.0
#: ... and at least this long.
AT_LEAST = timedelta(hours=2)
#: Fewest runs that say what the usual gap is.
ENOUGH = 4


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
        with path.open("a", encoding="utf-8") as log:
            log.write(json.dumps(line, ensure_ascii=False) + "\n")
    except OSError:
        pass


@dataclass(frozen=True)
class Run:
    project: str
    command: str
    began: datetime
    seconds: float
    code: int


def runs(folder: Path | None = None) -> list[Run]:
    lines = []
    for path in sorted((folder or LOGS).glob("*.jsonl")):
        lines += path.read_text(encoding="utf-8").splitlines()
    out = []
    for line in lines:
        try:
            row = json.loads(line)
            out.append(
                Run(
                    str(row["project"]), str(row["command"]), datetime.fromisoformat(row["began"]),
                    float(row["seconds"]), int(row["code"]),
                )
            )  # fmt: skip
        except (ValueError, KeyError, TypeError):
            continue  # a line cut short by a machine that went away
    return sorted(out, key=lambda run: run.began)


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
    recent = [run.began for run in history[-21:]]
    if len(recent) >= ENOUGH:
        gap = statistics.median(b - a for a, b in zip(recent, recent[1:], strict=False))
        away = now - recent[-1]
        if away > max(gap * LATE, AT_LEAST):
            return (
                f"平常隔 {gap.total_seconds() / 3600:.1f} 小时跑一次，"
                f"现在已经 {away.total_seconds() / 3600:.1f} 小时没跑"
            )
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
        # A command tried by hand once or twice is no schedule: only its failure in the last
        # two days is worth a word.
        said = trouble(history, now)
        if said and len(history) < ENOUGH and now - history[-1].began > timedelta(days=2):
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
NBA = "nba：用它自己的备份（poly nba routine 报告目录 备份目录），会认出过期的副本"
OLDER = ".prev"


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


def keep(source: Path, target: Path, tables: Sequence[str], now: datetime) -> str:
    """Copy one record to ``target``, the one there before moving to ``.prev`` once a day.

    Refused when the copy there knows more: then this machine works from an old record."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fresh = target.with_name(target.name + ".new")
    fresh.unlink(missing_ok=True)
    try:
        _copy(source, fresh, tables)
        sizes = _sizes(fresh, tables)
        if target.exists():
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
        os.replace(fresh, target)
    finally:
        fresh.unlink(missing_ok=True)
    return "，".join(f"{name} {count}" for name, count in sizes.items())


def backup(
    folder: Path, projects: Iterable[Project], *, out: TextIO, now: datetime | None = None
) -> int:
    now = now or datetime.now(timezone.utc)
    status = 0
    for project in projects:
        if project.key == "nba":
            print(NBA, file=out)
            continue
        for source, kept, tables in _records(folder, project):
            if not source.exists():
                continue
            try:
                said = keep(source, kept, tables, now)
                print(f"{project.key}：{source.name} 备份好了（{said}）", file=out)
            except (OSError, sqlite3.Error, ValueError) as error:
                print(f"{project.key}：{source.name} 没备份成：{error}", file=out)
                status = 1
    return status


def _records(folder: Path, project: Project) -> list[tuple[Path, Path, tuple[str, ...]]]:
    """Each file of a project worth keeping: where it lives, where its copy does, its tables."""
    home = folder / project.key
    out = [
        (project.path / relative, home / Path(relative).name, tables)
        for relative, tables in RECORDS.get(project.key, {}).items()
    ]
    return [*out, (LOGS / f"{project.key}.jsonl", home / "runs.jsonl", ())] if out else out


def restore(folder: Path, projects: Iterable[Project], *, out: TextIO) -> int:
    """Bring in the copies of records this machine does not have. One it has is never
    replaced: when the copy knows more, that is said, and somebody has to choose."""
    status = 0
    for project in projects:
        if project.key == "nba":
            print(NBA, file=out)
            continue
        for target, kept, tables in _records(folder, project):
            if not kept.exists():
                continue
            try:
                left = [n for n in ("-wal", "-journal") if target.with_name(target.name + n).exists()]
                if not target.exists() and left:
                    raise OSError(f"旁边还有以前那份的 {target.name}{left[0]}，先把它挪开")
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    fresh = target.with_name(target.name + ".new")
                    _copy(kept, fresh, tables)
                    os.replace(fresh, target)
                    print(f"{project.key}：{target.name} 从备份取回来了", file=out)
                    continue
                here, there = _sizes(target, tables), _sizes(kept, tables)
                if any(here[name] < count for name, count in there.items()):
                    print(
                        f"{project.key}：这里的 {target.name} 比备份旧，没有动它。"
                        "先把这一份改名留着，再取一次",
                        file=out,
                    )
                    status = 1
            except (OSError, sqlite3.Error) as error:
                print(f"{project.key}：{target.name} 没取回来：{error}", file=out)
                status = 1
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
