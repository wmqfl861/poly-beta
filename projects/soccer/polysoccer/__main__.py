"""``poly soccer scan | settle | report | study``: paper only, nothing here can place an order."""

from __future__ import annotations

import argparse
import sqlite3
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from polybeta.core import Client, Unavailable

from . import VERSION, report
from .contracts import LEAGUES
from .scan import scan
from .settle import settle
from .store import Store
from .study import HORIZONS, study

DATA = Path(__file__).resolve().parents[1] / "data"


def _leagues(text: str) -> list[str]:
    codes = [c.strip().lower() for c in text.split(",") if c.strip()]
    wrong = [c for c in codes if c not in LEAGUES]
    if wrong or not codes:
        raise argparse.ArgumentTypeError(f"不认识的联赛 {'、'.join(wrong)}；可用：{', '.join(LEAGUES)}")
    return codes


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="poly soccer", description="十个足球联赛：用 Polymarket 的主盘给同场其他盘口定价（模拟盘）"
    )
    parser.add_argument("--db", type=Path, default=DATA / "soccer.sqlite", help="记录存在哪个文件")
    parser.add_argument("--leagues", type=_leagues, default=list(LEAGUES), help="只看这些联赛，逗号分隔")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("scan", help="看一遍未来 36 小时的比赛，记报价和模拟注单（每 30 到 60 分钟跑一次）")
    commands.add_parser("settle", help="补收盘价、查挂单成交、按 Polymarket 的结算结清（每天一两次）")
    show = commands.add_parser("report", help="成绩：价格往不往算出来的方向走、模拟注单赚不赚")
    show.add_argument("--version", default=VERSION, help=f"看哪个规则编号的样本（现在是 {VERSION}）")
    old = commands.add_parser("study", help="用已经踢完的比赛检验同一件事（要读很多历史价，断了可以接着跑）")
    old.add_argument("--days", type=int, default=60)
    old.add_argument("--matches", type=int, default=200, help="最多看多少场（从最近的开始）")
    return parser


def _problems(problems: list[str]) -> int:
    for problem in problems:
        print(f"没读到：{problem}", file=sys.stderr)
    return 1 if problems else 0


def main(argv: Sequence[str] | None = None, client: Client | None = None, now: datetime | None = None) -> int:
    args = _parser().parse_args(argv)
    clock = None if now else lambda: datetime.now(UTC)
    client, now = client or Client(), now or datetime.now(UTC)
    if args.command == "study":
        result = study(client, DATA / "study", now, days=args.days, leagues=args.leagues, limit=args.matches)
        print(f"# 历史检验：{result.matches} 场\n")
        for hours in HORIZONS:
            rows = [r for r in result.rows if r["hours"] == hours]
            if rows:
                print(f"## 开球前 {hours} 小时\n\n" + "\n".join(report.movement_table(rows)) + "\n")
        if result.rows:
            print(report.MOVEMENT_NOTE)
        return _problems(result.problems)
    if args.command != "scan" and not args.db.exists():
        print(f"没有这个记录文件：{args.db}（先跑 poly soccer scan）", file=sys.stderr)
        return 2
    store = Store(args.db)
    try:
        if args.command == "report":
            print(report.report(store, args.version), end="")
            return 0
        if args.command == "settle":
            done = settle(store, client, now)
            print(
                f"收盘价 {done.closes} 个，挂单成交 {done.fills} 笔、没成交 {done.unfilled} 笔"
                f"{f'、查不到作废 {done.void} 笔' if done.void else ''}，"
                f"有结果的合约 {done.paid} 个（还在等 {done.waiting} 个），结清注单 {done.bets} 笔"
            )
            return _problems(done.problems)
        try:
            seen = scan(store, client, now, args.leagues, clock)
        except (Unavailable, sqlite3.OperationalError) as error:
            store.undo()
            print(f"这次扫描没做成，什么都没记：{error}", file=sys.stderr)
            return 2
        print(
            f"{seen.matches} 场在 36 小时内开球，{seen.priced} 场定了价；"
            f"新报价 {seen.quotes} 条，吃单 {seen.takes} 笔，挂单 {seen.bids} 笔，撤单 {seen.withdrawn} 笔"
        )
        for line in seen.lines:
            print(line)
        if seen.skipped:
            print("没用上：" + "，".join(f"{why} {n}" for why, n in seen.skipped.most_common()))
        return _problems(seen.problems)
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
