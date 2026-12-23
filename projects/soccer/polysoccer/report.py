"""Whether the fitted prices know anything, one version of the rules at a time."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

from polybeta.core import evidence

from . import VERSION
from .rules import MAX_SPREAD, TRUST
from .scan import LAST
from .settle import CLOSE_FROM_SCAN, of_this_kickoff
from .store import Store, moment

FAMILIES = {
    "team_over": "单队进球",
    "btts": "双方进球",
    "spread": "让球",
    "half": "上半场",
    "score": "准确比分",
    "first": "谁先进球",
}

USEFUL = 0.10
"""Share of the gap below which the fitted price counts as knowing nothing. With hundreds of
matches even a point or two stands clear of zero, and rounding to whole cents makes that."""


def _points(value: float, digits: int = 1) -> str:
    return "—" if not math.isfinite(value) else f"{100 * value:+.{digits}f}"


def _estimate(e: evidence.Estimate, unit: str = "") -> str:
    if not e.n:
        return "—"
    if not math.isfinite(e.error):
        return f"{_points(e.value)}{unit}"
    return f"{_points(e.value)}{unit}（{_points(e.low)} 到 {_points(e.high)}）"


def movement_rows(store: Store, version: str = VERSION) -> list[dict]:
    """Per contract its earliest quote in a book that is not too wide, the fitted price then,
    the next reading of the price, the close and the payout. One quote each: later ones of
    the same contract would only repeat it, and those of the last hour are the close itself."""
    first: dict[str, dict] = {}
    for row in store.rows(
        "SELECT q.*, c.family, c.match, c.close, c.close_at, c.paid, m.kickoff"
        " FROM quotes q JOIN contracts c ON c.yes=q.yes JOIN matches m ON m.key=c.match"
        " WHERE q.version=? AND q.bid IS NOT NULL AND q.ask IS NOT NULL ORDER BY q.at",
        (version,),
    ):
        if row["slot"] == LAST or row["yes"] in first or not 0 < row["ask"] - row["bid"] <= MAX_SPREAD + 1e-9:
            continue
        kickoff = moment(row["kickoff"])
        if not of_this_kickoff(row["at"], row["hours"], kickoff):
            continue
        kept = {**dict(row), "mid": (row["bid"] + row["ask"]) / 2}
        # A second reading that is itself the close would say nothing about the way there.
        if row["later_at"] and (kickoff - moment(row["later_at"])).total_seconds() <= CLOSE_FROM_SCAN * 3600:
            kept["later"] = None
        kept["when"] = moment(row["close_at"]).timestamp() if row["close_at"] else math.nan
        first[row["yes"]] = kept
    return list(first.values())


def _came_round(rows: Sequence[dict], end: str) -> evidence.Estimate:
    used = [r for r in rows if r["later"] is not None and r[end] is not None]
    values = ([r[k] for r in used] for k in ("fair", "mid", "later", end, "match"))
    return evidence.movement(*values)


def movement_table(rows: Sequence[dict]) -> list[str]:
    """How much of the gap the price made up by kickoff, and by the result."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups["全部"].append(row)
        groups[FAMILIES.get(row["family"], row["family"])].append(row)
    lines = [
        "| 盘口 | 场次 | 合约 | 平均差多少分 | 收盘时追回 % | 结果追回 % |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, group in groups.items():
        gap = sum(abs(r["fair"] - r["mid"]) for r in group) / len(group)
        lines.append(
            f"| {name} | {len({r['match'] for r in group})} | {len(group)} | {100 * gap:.1f} | "
            f"{_estimate(_came_round(group, 'close'))} | {_estimate(_came_round(group, 'paid'))} |"
        )
    return lines


def movement_verdict(rows: Sequence[dict]) -> str:
    """One verdict, on all markets together: with one for each of seven rows, luck would
    find an edge in one of them soon enough."""
    used = [r for r in rows if r["later"] is not None and r["close"] is not None]
    return evidence.verdict(
        lambda keep: _came_round([r for r, k in zip(used, keep, strict=True) if k], "close"),
        [r["match"] for r in used],
        [r["when"] for r in used],
        floor=USEFUL,
    )


def bet_rows(store: Store, version: str = VERSION) -> list[dict]:
    return [
        dict(row)
        for row in store.rows(
            "SELECT b.*, c.family, c.close_at FROM bets b JOIN contracts c ON c.yes=b.yes WHERE b.version=?",
            (version,),
        )
    ]


def closing_value(rows: Sequence[dict]) -> evidence.Estimate:
    """Closing price less cost per share bought: a bid that was hit for a fifth of its size
    counts for a fifth."""
    return evidence.ratio(
        [r["filled"] * (r["close"] - r["cost"]) for r in rows],
        [r["filled"] for r in rows],
        [r["match"] for r in rows],
    )


def bet_table(rows: Sequence[dict]) -> list[str]:
    lines = [
        "| 方式 | 记下 | 没成交 | 等结算 | 已结算 | 场次 | 扣费后收盘价值（分/份） | 收益率 % | 结论 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for style, name in (("take", "吃单"), ("make", "挂单")):
        group = [r for r in rows if r["style"] == style]
        done = [r for r in group if r["state"] == "settled"]
        closed = [r for r in done if r["close"] is not None]
        spent = [r["filled"] * r["cost"] for r in done]
        won = [r["filled"] * (r["paid"] - r["cost"]) for r in done]
        back = evidence.ratio(won, spent, [r["match"] for r in done]) if done else evidence.EMPTY
        states = [r["state"] for r in group]
        said = evidence.verdict(
            lambda keep, closed=closed: closing_value([r for r, k in zip(closed, keep, strict=True) if k]),
            [r["match"] for r in closed],
            [moment(max(r["settled_at"], r["close_at"] or "")).timestamp() for r in closed],
        )
        lines.append(
            f"| {name} | {len(group)} | {states.count('unfilled')} | {states.count('open')} | {len(done)} | "
            f"{len({r['match'] for r in done})} | {_estimate(closing_value(closed))} | {_estimate(back)} | "
            f"{said} |"
        )
    void = sum(r["state"] == "void" for r in rows)
    if void:
        lines += ["", f"另有 {void} 张挂单一周都查不到成交记录，不知道成没成交，两边都不算。"]
    return lines


MOVEMENT_NOTE = (
    "起点是每个合约第一次看到的报价（买卖价差不超过 12 分）。追回多少从大约 3 小时后读到的价格算起："
    "第一次报价里碰巧偏掉的部分自己会回去，不能算成算得准。偏了更久才回去的分不出来，仍会算进去，"
    "所以这张表只说明值不值得往下看，能不能赚以模拟下注为准。"
)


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
            MOVEMENT_NOTE,
            "",
            *movement_table(rows),
            "",
            f"结论（全部盘口合在一起）：{movement_verdict(rows)}。追回不到 {100 * USEFUL:.0f}% 就算没有用，"
            f"现在的下注规则按 {100 * TRUST:.0f}% 算。这里只看算出来的价有没有信息；"
            "付完差价和手续费还赚不赚，看下面的模拟下注。",
        ]
    else:
        parts.append("还没有报价记录。")
    parts += ["", "## 模拟下注", "", *bet_table(bet_rows(store, version)), ""]
    parts.append(
        "挂单的收盘价值里有买卖价差：没有任何信息的挂单，只要成交对手也没有信息，照样是正的。"
        "所以挂单有优势只说明这样挂能赚到差价，算出来的价准不准看上面那张表。"
    )
    parts += [
        "",
        f"结论只看最先有结果的 {' / '.join(str(c) for c in evidence.CHECKPOINTS)} 场，中间不变。"
        "括号里是 95% 区间，按比赛算，同一场的合约不当成独立样本。",
    ]
    return "\n".join(parts) + "\n"
