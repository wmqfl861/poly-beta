"""Void the paper records of the games that have not started, so that the next scan records them again.

    python scripts/void_calls.py --db data/nbapoly.sqlite --reason "WHY" [--dry-run]

On 2026-12-18 at 22:29 Beijing time (14:29 UTC) Ak asked for the paper bets recorded
so far to be void and for a new scan ("之前的模拟单作废，重新扫描一下，给我推荐和模拟单").
Each rule records a game once, at the first scan from 36 to 1 hours before tip-off, so
a new scan records nothing for a game recorded before. This moves every record of the
rules still recording (:data:`NAMES`: own-spread, own-total, players-3pt and those added
since, with or without a bet) of each game that has not started, and the
player model's record of the game that goes with players-3pt (player_calls), into
tables of their own, voided_totals_b_calls and voided_player_calls, with when and why.
Nothing is deleted and no table or column is dropped or renamed: the scans, the ledger
and the registered tests no longer see the voided records, and the next scan records
those games again as if for the first time.
Games that have started keep their records and are settled as recorded. The stopped
rules' records and the news (morale_calls, which places no bets) are left as they are.

It prints what it moved, the paper bets first. ``--dry-run`` only prints.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

#: The rules that still record (docs/results/paper.md).
NAMES = {
    "own-spread": "自建模型·让分",
    "own-total": "自建模型·总分",
    "own-total-form": "自建模型·总分（加近期状态）",
    "own-spread-form": "自建模型·让分（新算法）",
    "own-spread-news": "自建模型·让分（加新闻）",
    "players-3pt": "球员模型·让分",
    "players-total-4pt": "球员模型·总分",
    "own-team-total-away": "自建模型·单队大小分",
    "own-team-total-home": "自建模型·单队大小分",
    "own-team-total-form-away": "自建模型·单队大小分（新算法）",
    "own-team-total-form-home": "自建模型·单队大小分（新算法）",
    "players-team-total-3pt-away": "球员模型·单队大小分",
    "players-team-total-3pt-home": "球员模型·单队大小分",
}
RULES = tuple(NAMES)
#: Each table and the voided records' table beside it.
VOIDED = {"totals_b_calls": "voided_totals_b_calls", "player_calls": "voided_player_calls"}
BEIJING = ZoneInfo("Asia/Shanghai")


def _columns(db: sqlite3.Connection, table: str) -> list[tuple[str, str]]:
    return [(row[1], row[2]) for row in db.execute(f"PRAGMA table_info({table})")]


def _voided_table(db: sqlite3.Connection, table: str) -> str:
    """The voided records' table of ``table``: its columns, then voided_at and reason."""
    voided = VOIDED[table]
    columns = _columns(db, table)
    have = {name for name, _ in _columns(db, voided)}
    if not have:
        listed = ", ".join(f'"{name}" {kind}'.strip() for name, kind in columns)
        db.execute(
            f"CREATE TABLE {voided} ({listed}, voided_at TEXT NOT NULL, reason TEXT NOT NULL)"
        )
    else:  # a column added to the table since: add it here too
        for name, kind in columns:
            if name not in have:
                db.execute(f'ALTER TABLE {voided} ADD COLUMN "{name}" {kind}')
    return voided


def _unstarted(db: sqlite3.Connection, table: str, now: datetime, rules: bool) -> list[dict]:
    db.row_factory = sqlite3.Row
    query = f"SELECT * FROM {table}"
    if rules:
        query += f" WHERE rule IN ({','.join('?' * len(RULES))})"
    rows = [dict(row) for row in db.execute(query, RULES if rules else ())]
    db.row_factory = None
    return [row for row in rows if datetime.fromisoformat(row["start"]) > now]


def void(
    path: Path, reason: str, now: datetime, *, dry_run: bool = False
) -> tuple[list[dict], list[dict]]:
    """Move the records of the games not started at ``now``: the rules' and the player model's."""
    with closing(sqlite3.connect(path)) as db:
        calls = _unstarted(db, "totals_b_calls", now, rules=True)
        players = _unstarted(db, "player_calls", now, rules=False)
        if dry_run or not (calls or players):
            return calls, players
        stamp = now.isoformat(timespec="seconds")
        with db:
            for table, rows, key in (
                ("totals_b_calls", calls, ("rule", "game")),
                ("player_calls", players, ("game",)),
            ):
                if not rows:
                    continue
                voided = _voided_table(db, table)
                names = [name for name, _ in _columns(db, table)]
                listed = ", ".join(f'"{name}"' for name in names)
                db.executemany(
                    f"INSERT INTO {voided} ({listed}, voided_at, reason)"
                    f" VALUES ({','.join('?' * (len(names) + 2))})",
                    [[row[name] for name in names] + [stamp, reason] for row in rows],
                )
                where = " AND ".join(f"{name} = ?" for name in key)
                db.executemany(
                    f"DELETE FROM {table} WHERE {where}",
                    [[row[name] for name in key] for row in rows],
                )
        return calls, players


def _beijing(stamp: str) -> str:
    return datetime.fromisoformat(stamp).astimezone(BEIJING).strftime("%m-%d %H:%M")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--reason", required=True, help="why, kept with every record voided")
    parser.add_argument("--dry-run", action="store_true", help="only print what would be voided")
    args = parser.parse_args(argv)
    if not args.db.is_file():
        print(f"{args.db} is missing", file=sys.stderr)
        return 1
    now = datetime.now(timezone.utc).replace(microsecond=0)
    calls, players = void(args.db, args.reason, now, dry_run=args.dry_run)
    bets = [row for row in calls if row["token_id"]]
    games = {row["game"] for row in calls}
    verb = "would void" if args.dry_run else "voided"
    print(
        f"{verb} {len(calls)} rule records of {len(games)} games not started at"
        f" {now:%Y-%m-%d %H:%M} UTC ({len(bets)} of them paper bets)"
        f" and {len(players)} of the player model's game records"
    )
    print("| 规则 | 比赛 | 开赛（北京时间） | 记录时间（北京时间） | 买入 | 卖价 | 金额 |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for row in sorted(bets, key=lambda r: (r["start"], r["game"], r["rule"])):
        print(
            f"| {NAMES[row['rule']]} | {row['game']} | {_beijing(row['start'])} |"
            f" {_beijing(row['taken_at'])} | {row['label']} | {row['best_ask']:.3f} |"
            f" ${row['stake']:.2f} |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
