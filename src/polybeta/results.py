"""``poly results``: every project's paper record, judged by one yardstick.

Each project keeps its ledger in a form of its own, and its own report counts it in its own
way. Here every ledger is read into the same few numbers per bet: what a share cost with the
fee, what it closed at, what it paid. Then the same two questions are asked of each rule: is
the closing price above the cost, and what came back. Ledgers are opened for reading only.
"""

from __future__ import annotations

import csv
import io
import math
import sqlite3
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TextIO

from .core import evidence
from .registry import ROOT, Project

SECOND_LOOK, TOO_LATE = timedelta(hours=2.75), timedelta(hours=12)
"""How long after a first price the second look at it is taken. After half a day most of what
the market did would lie between the two and not be counted."""
WIDEST = 0.12
"""A wider book has no middle price worth the name."""
UNREADABLE = (sqlite3.Error, csv.Error, OSError, LookupError, ValueError, TypeError, ArithmeticError)
USEFUL = 0.10
"""Share of the gap below which a model counts as knowing nothing (as in ``poly soccer``)."""


@dataclass(frozen=True)
class Bet:
    """One settled paper bet."""

    rule: str
    """The rule or sample it counts for; samples are never added together."""
    match: str
    cost: float
    """Per share, fee included."""
    stake: float
    profit: float
    close: float | None = None
    """The closing middle price of what was bought."""
    when: str = ""
    """When it was settled, or the start of play where a ledger does not say."""


@dataclass(frozen=True)
class View:
    """A fair price on record beside the market's then, some hours later and at the close."""

    rule: str
    match: str
    fair: float
    mid: float
    later: float
    close: float
    when: str = ""


def _number(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _rows(path: Path, sql: str) -> list[sqlite3.Row]:
    # immutable is not used: a ledger may be written to by a scan at the same moment.
    db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=30)
    try:
        db.row_factory = sqlite3.Row
        return db.execute(sql).fetchall()
    finally:
        db.close()


def _bet(
    rule: object, match: object, cost: object, stake: object, profit: object, close: object, when: object
) -> Bet | None:
    price, spent, won = _number(cost), _number(stake), _number(profit)
    if price is None or not 0 < price < 1.2 or not spent or spent <= 0 or won is None:
        return None
    return Bet(str(rule or "没写"), str(match), price, spent, won, _number(close), str(when or ""))


@dataclass(frozen=True)
class Reading:
    """A look at one token's price, with what a model made of it if one was asked."""

    token: str
    match: str
    at: datetime
    kickoff: datetime
    mid: float
    close: float | None = None
    rule: str = ""
    fair: float | None = None
    known: str = ""
    """When the close was known."""


def _views(readings: Iterable[Reading]) -> Iterator[View]:
    """Per rule and token the first fair price, against a second look at the market hours
    later: what was off in one look alone must not count as the market coming round."""
    looks: dict[str, list[Reading]] = {}
    for reading in readings:
        looks.setdefault(reading.token, []).append(reading)
    for several in looks.values():
        several.sort(key=lambda r: r.at)
        done = set()
        for first in several:
            if first.fair is None or first.close is None or first.rule in done:
                continue
            done.add(first.rule)
            later = next((r for r in several if r.at >= first.at + SECOND_LOOK), None)
            # Within the last hour it would be the close itself.
            if later is not None and later.at <= min(first.at + TOO_LATE, first.kickoff - timedelta(hours=1)):
                yield View(first.rule, first.match, first.fair, first.mid, later.mid, first.close, first.known)


def _middle(row: Mapping | sqlite3.Row) -> float | None:
    bid, ask = _number(row["bid"]), _number(row["ask"])
    return (bid + ask) / 2 if bid is not None and ask is not None and 0 < ask - bid <= WIDEST else None


# ------------------------------------------------------------- one reader per ledger
def _soccer(path: Path) -> Iterator[Bet | View | None]:
    """Its bets, offers taken and bids that were hit apart. How far prices came round is in
    its own report."""
    for r in _rows(
        path,
        "SELECT b.*, c.close_at FROM bets b JOIN contracts c ON c.yes=b.yes WHERE b.state='settled'",
    ):
        # A file that only the program of before offers were taken has opened knows bids only.
        taken = "style" in r.keys() and r["style"] == "take"
        cost = r["price"] + (r["fee"] if taken else 0.0)
        spent = r["filled"] * cost
        known = max(r["settled_at"] or "", r["close_at"] or "")
        rule = f"{r['version']} {'吃单' if taken else '挂单'}"
        yield _bet(rule, r["match"], cost, spent, r["filled"] * r["paid"] - spent, r["close"], known)


def _england(path: Path) -> Iterator[Bet | View | None]:
    """Its paper orders, by engine and by how fills were judged: before 1.2 some were filled
    that would not have been. Its model's prices have no second look within half a day."""
    for r in _rows(path, "SELECT * FROM orders WHERE mode='paper' AND pnl IS NOT NULL AND filled_size > 0"):
        cost = (_number(r["price"]) or 0.0) + (_number(r["fee_per_share"]) or 0.0)
        rule = f"引擎 {r['engine_version'] or '没写'} {r['fill_rule'] or '没写'}"
        spent, known = cost * r["filled_size"], r["settled_utc"] or r["kickoff_utc"]
        yield _bet(rule, r["match_key"], cost, spent, r["pnl"], r["closing_price"], known)


def _spain(path: Path) -> Iterator[Bet | View | None]:
    # As in its own report: what Polymarket settled otherwise is left out, and the small bets
    # on wide disagreements are an experiment of their own.
    for r in _rows(
        path,
        "SELECT * FROM bets WHERE status IN ('won','lost') AND mode='paper' AND COALESCE(settle_mismatch, 0)=0",
    ):
        rule = f"{r['strategy'] or '没写'} {'挂单' if r['maker'] else '吃单'}{' 大分歧' if r['tag'] else ''}"
        shares = _number(r["shares"])
        cost = (_number(r["stake"]) or 0) / shares if shares else None
        yield _bet(rule, r["match_key"], cost, r["stake"], r["pnl"], r["close_price"], r["settled_at"])
    # is_first: the first of a market's two tokens. The other one says the same again.
    yield from _views(
        Reading(
            r["token_id"], r["match_key"], datetime.fromisoformat(r["created"]),
            datetime.fromisoformat(r["kickoff"]), mid, _number(r["close_mid"]),
            str(r["strategy"] or "没写"), _number(r["q"]), str(r["settled_at"] or ""),
        )
        for r in _rows(path, "SELECT * FROM quotes WHERE is_first=1")
        if (mid := _middle(r)) is not None
    )  # fmt: skip


def _france(path: Path) -> Iterator[Bet | View | None]:
    # One entry policy: the others hold the same shares at other moments. The middle of its
    # last scan, there until the minute prices are in, may be of the very scan that bet.
    for r in _rows(path, "SELECT * FROM ledger WHERE policy='last' AND settled_at IS NOT NULL"):
        keys = r.keys()
        sample = (r["sample"] if "sample" in keys else None) or "旧账本"
        shadow = "影子" if "shadow" in keys and r["shadow"] else "推荐"
        rule = f"{sample} {shadow}"
        close = r["close_mid"] if r["close_src"] == "pm_1m" else None
        yield _bet(rule, r["match_key"], r["eff_price"], 1.0, r["pnl_flat"], close, r["settled_at"])


def _table(path: Path) -> Iterator[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as text:
        yield from csv.DictReader(text)


def _germany(path: Path) -> Iterator[Bet | View | None]:
    for r in _table(path):
        if r.get("status") != "settled":
            continue
        band = "" if str(r.get("in_band")).lower() != "false" else " 区间外"
        rule = f"ruleset {(r.get('ruleset') or '').split('.')[0] or '没写'}{band}"
        bid, ask = _number(r.get("close_bid")), _number(r.get("close_ask"))
        hours = _number(r.get("close_hrs"))
        fresh = bid is not None and ask is not None and 0 < ask - bid <= 0.10 and (hours or 99) <= 3
        match = f"{r['league']}|{r['home']}|{r['away']}|{r['kickoff_utc'][:16]}"
        close = (bid + ask) / 2 if fresh else None  # type: ignore[operator]
        yield _bet(rule, match, r["cost"], 1.0, r["pnl"], close, r["kickoff_utc"])


def _italy(path: Path) -> Iterator[Bet | View | None]:
    for r in _table(path):
        filled = (_number(r["份数"]) or 0.0) * (_number(r["成交比例"]) or 0.0)
        if r["状态"] != "已结算" or not filled:
            continue
        rule = f"{r['规则']} {r['动作']}"
        spent = filled * (_number(r["单价"]) or 0.0)
        match = f"{r['主队']}|{r['客队']}|{r['开球'][:10]}"
        yield _bet(rule, match, r["单价"], spent, r["盈亏"], r["开赛价"], r["结算时间"])


def _nba(path: Path) -> Iterator[Bet | View | None]:
    """Settling an NBA bet takes the project's own review code, so its own ledger is asked.
    That opens the archive for writing, so it is given a copy."""
    project = ROOT / "projects" / "nba"
    with tempfile.TemporaryDirectory() as folder:
        out, copy = Path(folder) / "ledger.csv", Path(folder) / "copy.sqlite"
        with (
            closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=60)) as live,
            closing(sqlite3.connect(copy)) as twin,
        ):
            live.backup(twin)
        subprocess.run(
            [sys.executable, "-m", "nbapoly", "ledger", "--db", str(copy), "--csv", str(out)],
            cwd=project,
            env={**_environment(), "PYTHONPATH": str(project / "src")},
            check=True,
            capture_output=True,
        )
        text = out.read_text(encoding="utf-8-sig")
    for r in csv.DictReader(io.StringIO(text)):
        if r["盈亏"]:
            yield _bet(r["规则"], r["比赛代码"], r["每份成本"], r["金额"], r["盈亏"], r["收盘价"], r["开赛"])


def _environment() -> dict[str, str]:
    import os

    return dict(os.environ)


#: Where each project keeps its paper ledger unless told otherwise, and how to read it.
LEDGERS: dict[str, tuple[str, Callable[[Path], Iterable[Bet | View | None]]]] = {
    "soccer": ("data/soccer.sqlite", _soccer),
    "nba": ("data/nbapoly.sqlite", _nba),
    "england": ("data/engpoly.db", _england),
    "spain": ("data/lpoly.sqlite", _spain),
    "germany": ("data/paper/experimental.csv", _germany),
    "italy": ("data/paper_trades.csv", _italy),
    "france": ("data/ligue_poly.sqlite", _france),
}


def read(project: str, path: Path) -> tuple[list[Bet], list[View], int]:
    """Settled bets, prices with a close, and how many records could not be used."""
    bets, views, unusable = [], [], 0
    for item in LEDGERS[project][1](path):
        if isinstance(item, Bet):
            bets.append(item)
        elif isinstance(item, View):
            views.append(item)
        else:
            unusable += 1
    return bets, views, unusable


def _shown(e: evidence.Estimate, digits: int = 1) -> str:
    if not e.n or not math.isfinite(e.value):
        return "—"
    text = f"{100 * e.value:+.{digits}f}"
    return text if not math.isfinite(e.error) else f"{text}（{100 * e.low:+.{digits}f} 到 {100 * e.high:+.{digits}f}）"


def _groups(items: Iterable, key: str = "rule") -> dict[str, list]:
    out: dict[str, list] = {}
    for item in items:
        out.setdefault(getattr(item, key), []).append(item)
    return dict(sorted(out.items()))


def _order(items: Iterable[Bet | View]) -> list[float]:
    """Their moments as numbers: only which came first matters."""
    times = [item.when for item in items]
    place = {t: float(n) for n, t in enumerate(sorted(set(times)))}
    return [place[t] for t in times]


def closing_value(bets: Iterable[Bet]) -> evidence.Estimate:
    """Closing price less cost, per share bought."""
    bets = list(bets)
    shares = [b.stake / b.cost for b in bets]
    gained = [n * (b.close - b.cost) for n, b in zip(shares, bets, strict=True)]  # type: ignore[operator]
    return evidence.ratio(gained, shares, [b.match for b in bets])


def came_round(views: Iterable[View]) -> evidence.Estimate:
    views = list(views)
    return evidence.movement(*([getattr(v, k) for v in views] for k in ("fair", "mid", "later", "close", "match")))


def _said(items: list, estimate: Callable[[list], evidence.Estimate], floor: float = 0.0) -> str:
    return evidence.verdict(
        lambda keep: estimate([x for x, k in zip(items, keep, strict=True) if k]),
        [x.match for x in items], _order(items), floor=floor,
    )  # fmt: skip


def bet_lines(name: str, bets: Iterable[Bet]) -> list[str]:
    lines = []
    for rule, group in _groups(bets).items():
        closed = [b for b in group if b.close is not None]
        back = evidence.ratio([b.profit for b in group], [b.stake for b in group], [b.match for b in group])
        said = _said(closed, closing_value)
        if len(closed) < 0.8 * len(group):
            said = f"收盘价不全（{len(closed)}/{len(group)}）"
        lines.append(
            f"| {name} | {rule} | {len(group)} | {len({b.match for b in group})} | "
            f"{_shown(closing_value(closed))} | {_shown(back)} | {said} |"
        )
    return lines


def view_lines(name: str, views: Iterable[View]) -> list[str]:
    lines = []
    for rule, group in _groups(views).items():
        slope = came_round(group)
        said = _said(group, came_round, USEFUL)
        lines.append(f"| {name} | {rule} | {len(group)} | {slope.groups} | {_shown(slope, 0)} | {said} |")
    return lines


def results(projects: Iterable[Project], *, out: TextIO, paths: Mapping[str, Path] | None = None) -> int:
    """The two tables over the ledgers that are there. 1 when one is there and cannot be read."""
    paths = paths or {}
    bets: list[str] = []
    views: list[str] = []
    notes: list[str] = []
    status = 0
    for project in projects:
        if project.key not in LEDGERS:
            continue
        path = paths.get(project.key) or project.path / LEDGERS[project.key][0]
        if not path.exists():
            notes.append(f"{project.name}：还没有账本（{path}）")
            continue
        try:
            found, seen, unusable = read(project.key, path)
        except (*UNREADABLE, subprocess.CalledProcessError) as error:
            detail = error.stderr.decode(errors="replace").strip().splitlines()[-1:] if isinstance(
                error, subprocess.CalledProcessError) and error.stderr else [str(error)]
            notes.append(f"{project.name}：账本读不了（{type(error).__name__}: {''.join(detail)}）")
            status = 1
            continue
        bets += bet_lines(project.name, found)
        views += view_lines(project.name, seen)
        if not found:
            notes.append(f"{project.name}：还没有已结算的模拟单")
        if unusable:
            notes.append(f"{project.name}：{unusable} 笔缺成本、金额或盈亏，没算进来")
    print("# 模拟盘成绩：同一把尺子\n", file=out)
    if bets:
        print("## 模拟单\n", file=out)
        print("| 项目 | 规则或样本 | 已结算 | 场次 | 收盘价 − 成本（分/份） | 收益率 % | 结论 |", file=out)
        print("| --- | --- | --- | --- | --- | --- | --- |", file=out)
        print("\n".join(bets) + "\n", file=out)
    if views:
        print("## 算出来的价，市场后来追了多少\n", file=out)
        print("| 项目 | 规则或样本 | 合约 | 场次 | 到收盘追回 % | 结论 |", file=out)
        print("| --- | --- | --- | --- | --- | --- |", file=out)
        print("\n".join(views) + "\n", file=out)
        print(
            "从 3 到 12 小时后的第二次报价算起，没有这样一次报价的合约没算。追回不到 "
            f"{100 * USEFUL:.0f}% 就算没有用。足球新程序的这一项看 poly soccer report。\n",
            file=out,
        )
    print(
        "成本含手续费，括号里是 95% 区间，按比赛算。结论看收盘价，只看最先结算的 "
        f"{' / '.join(str(c) for c in evidence.CHECKPOINTS)} 场；不同规则和样本不合计。"
        "旧项目的收盘价有时晚几天才补上，补上时结论可能跟着变。"
        "规则列得多，碰运气也会有个别显示有优势，单独一条不要当真。",
        file=out,
    )
    for note in notes:
        print(f"- {note}", file=out)
    return status
