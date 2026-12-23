"""Whether the fitted prices know anything, one version of the rules at a time."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

from polybeta.core import evidence

from . import VERSION
from .scan import LAST
from .settle import of_this_kickoff
from .store import Store, moment

FAMILIES = {
    "team_over": "单队进球",
    "btts": "双方进球",
    "spread": "让球",
    "half": "上半场",
    "score": "准确比分",
    "first": "谁先进球",
}

def _points(value: float, digits: int = 1) -> str:
    return "—" if not math.isfinite(value) else f"{100 * value:+.{digits}f}"


def _estimate(e: evidence.Estimate, unit: str = "") -> str:
    if not e.n:
        return "—"
    if not math.isfinite(e.error):
        return f"{_points(e.value)}{unit}"
    return f"{_points(e.value)}{unit}（{_points(e.low)} 到 {_points(e.high)}）"


def movement_rows(store: Store, version: str = VERSION) -> list[dict]:
    """Per contract its earliest two-sided quote, the fitted price then, the close and the
    payout. One quote each: later ones of the same contract would only repeat it, and those
    of the last hour are the close itself."""
    first: dict[str, dict] = {}
    for row in store.rows(
        "SELECT q.*, c.family, c.match, c.close, c.paid, m.kickoff"
        " FROM quotes q JOIN contracts c ON c.yes=q.yes JOIN matches m ON m.key=c.match"
        " WHERE q.version=? AND q.bid IS NOT NULL AND q.ask IS NOT NULL ORDER BY q.at",
        (version,),
    ):
        if row["slot"] == LAST or row["yes"] in first or row["bid"] >= row["ask"]:
            continue
        if of_this_kickoff(row["at"], row["hours"], moment(row["kickoff"])):
            first[row["yes"]] = {**dict(row), "mid": (row["bid"] + row["ask"]) / 2}
    return list(first.values())


def movement_table(rows: Sequence[dict]) -> list[str]:
    """How much of the gap the price made up by kickoff, and by the result."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups["全部"].append(row)
        groups[FAMILIES.get(row["family"], row["family"])].append(row)
    lines = [
        "| 盘口 | 场次 | 合约 | 平均差多少分 | 收盘时追回 % | 结果追回 % | 结论 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, group in groups.items():
        closed = [r for r in group if r["close"] is not None]
        paid = [r for r in group if r["paid"] is not None]
        to_close, to_paid = (
            evidence.movement(
                [r["fair"] for r in part], [r["mid"] for r in part], [r[end] for r in part],
                [r["match"] for r in part],
            )
            for part, end in ((closed, "close"), (paid, "paid"))
        )  # fmt: skip
        gap = sum(abs(r["fair"] - r["mid"]) for r in group) / len(group)
        lines.append(
            f"| {name} | {len({r['match'] for r in group})} | {len(group)} | {100 * gap:.1f} | "
            f"{_estimate(to_close)} | {_estimate(to_paid)} | {evidence.verdict(to_close)} |"
        )
    return lines


def bet_rows(store: Store, version: str = VERSION) -> list[dict]:
    return [
        dict(row)
        for row in store.rows(
            "SELECT b.*, c.family FROM bets b JOIN contracts c ON c.yes=b.yes WHERE b.version=?", (version,)
        )
    ]


def bet_table(rows: Sequence[dict]) -> list[str]:
    lines = [
        "| 方式 | 记下 | 没成交 | 等结算 | 已结算 | 场次 | 扣费后收盘价值（分/份） | 收益率 % | 结论 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for style, name in (("take", "吃单"), ("make", "挂单")):
        group = [r for r in rows if r["style"] == style]
        done = [r for r in group if r["state"] == "settled"]
        closed = [r for r in done if r["close"] is not None]
        value = evidence.mean([r["close"] - r["cost"] for r in closed], [r["match"] for r in closed])
        spent = [r["filled"] * r["cost"] for r in done]
        won = [r["filled"] * (r["paid"] - r["cost"]) for r in done]
        back = evidence.ratio(won, spent, [r["match"] for r in done]) if done else evidence.EMPTY
        states = [r["state"] for r in group]
        lines.append(
            f"| {name} | {len(group)} | {states.count('unfilled')} | {states.count('open')} | {len(done)} | "
            f"{len({r['match'] for r in done})} | {_estimate(value)} | {_estimate(back)} | "
            f"{evidence.verdict(value)} |"
        )
    return lines


def report(store: Store, version: str = VERSION) -> str:
    scans = store.rows("SELECT COUNT(*) n, MIN(at) first, MAX(at) last FROM scans WHERE version=?", (version,))[0]
    head = [f"# 足球：用主盘给其他盘口定价（规则 {version}）", ""]
    if not scans["n"]:
        return "\n".join([*head, "还没有扫描记录。", ""])
    codes = [r["code"] for r in store.rows("SELECT DISTINCT code FROM scans WHERE version=?", (version,))]
    head += [f"扫描 {scans['n']} 次，{scans['first'][:16]} 到 {scans['last'][:16]}（UTC）。", ""]
    if len(codes) > 1:
        head += [f"注意：这份样本里有 {len(codes)} 份不同的代码（{'、'.join(codes)}），改过代码要换规则编号。", ""]
    rows = movement_rows(store, version)
    parts = [*head, "## 价格有没有往算出来的方向走", ""]
    if rows:
        parts += [
            "每个合约只取第一次看到的报价。追回 0% 说明算出来的价没有用，50% 以上才够现在的下注规则用。"
            "这里只看算出来的价有没有信息；付完差价和手续费还赚不赚，看下面的模拟下注。",
            "",
            *movement_table(rows),
        ]
    else:
        parts.append("还没有报价记录。")
    parts += ["", "## 模拟下注", "", *bet_table(bet_rows(store, version)), ""]
    parts.append(
        f"结论只在 {' / '.join(str(c) for c in evidence.CHECKPOINTS)} 场时下一次。"
        "括号里是 95% 区间，按比赛算，同一场的合约不当成独立样本。"
    )
    return "\n".join(parts) + "\n"
