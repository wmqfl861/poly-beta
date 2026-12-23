"""Whether the fitted prices know anything, one version of the rules at a time."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence

from polybeta.core import evidence

from . import VERSION
from .contracts import LEAGUES
from .rules import MAKE_EDGE, MAX_SPREAD, PRICES, STAKE, TRUST, bets_on, worth_taking
from .scan import LAST
from .settle import CLOSE_FROM_SCAN, MIN_SHARES, of_this_kickoff
from .store import Store, moment
from .study import Study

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
        if not PRICES[0] <= row["fair"] <= PRICES[1]:
            continue  # nothing is bet there, and a close cannot be told from half an offer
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


def _family(row: dict) -> str:
    return FAMILIES.get(row["family"], row["family"])


def movement_table(rows: Sequence[dict], by: Callable[[dict], str] = _family, head: str = "盘口") -> list[str]:
    """How much of the gap the price made up by kickoff, and by the result."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups["全部"].append(row)
        groups[by(row)].append(row)
    lines = [
        f"| {head} | 场次 | 合约 | 平均差多少分 | 收盘时追回 % | 结果追回 % |",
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
        [r["filled"] * (r["close"] - r["price"] - r["fee"]) for r in rows],
        [r["filled"] for r in rows],
        [r["match"] for r in rows],
    )


STYLES = {"take": "吃单", "make": "挂单"}


def _bet_line(name: str, rows: Sequence[dict]) -> str:
    states = [r["state"] for r in rows]
    done = [r for r in rows if r["state"] == "settled"]
    closed = [r for r in done if r["close"] is not None]
    spent = [r["filled"] * (r["price"] + r["fee"]) for r in done]
    won = [r["filled"] * (r["paid"] - r["price"] - r["fee"]) for r in done]
    back = evidence.ratio(won, spent, [r["match"] for r in done]) if done else evidence.EMPTY
    said = evidence.verdict(
        lambda keep: closing_value([r for r, k in zip(closed, keep, strict=True) if k]),
        [r["match"] for r in closed],
        [moment(max(r["settled_at"], r["close_at"] or "")).timestamp() for r in closed],
    )
    return (
        f"| {name} | {len(rows)} | {states.count('unfilled')} | {states.count('open')} | {len(done)} | "
        f"{len({r['match'] for r in done})} | {_estimate(closing_value(closed))} | {_estimate(back)} | {said} |"
    )


def bet_table(rows: Sequence[dict]) -> list[str]:
    """A line for each way of buying, which are never added together."""
    lines = [
        "| 方式 | 记下 | 没成交 | 等结算 | 已结算 | 场次 | 扣费后收盘价值（分/份） | 收益率 % | 结论 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        *(_bet_line(name, [r for r in rows if r["style"] == style]) for style, name in STYLES.items()),
    ]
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
            f"现在的挂单规则按 {100 * TRUST:.0f}% 算。这里只看算出来的价有没有信息；"
            "付完差价和手续费还赚不赚，看下面的模拟下注。",
        ]
    else:
        parts.append("还没有报价记录。")
    parts += ["", "## 模拟下注", "", *bet_table(bet_rows(store, version)), ""]
    parts.append(
        "两种各记各的，互不影响：同一个合约可以既吃过又挂着，各最多一份。"
        "吃单要付差价和手续费，扣完还赚，才说明算出来的价比市场准。"
        "挂单的收盘价值里有买卖价差：没有任何信息的挂单，只要成交对手也没有信息，照样是正的。"
        "所以挂单有优势只说明这样挂能赚到差价，算出来的价准不准看上面那张表。"
    )
    parts += [
        "",
        f"结论只看最先有结果的 {' / '.join(str(c) for c in evidence.CHECKPOINTS)} 场，中间不变。"
        "括号里是 95% 区间，按比赛算，同一场的合约不当成独立样本。",
    ]
    return "\n".join(parts) + "\n"


STUDY_NOTE = (
    "历史价格是盘口的中间价，只有一边挂单时把缺的一边当成 0 或 1，所以离算出来的价超过 4 分的不用："
    "两边都有挂单的盘口里没见过差这么远的。5 分以下和 95 分以上分不清，也不用。追回多少从 3 小时后的价格算起，碰巧偏掉的部分不算。"
)
TRADES_NOTE = (
    "每笔成交都从不着急的那一边看：他挂的价比算出来的价便宜多少，到收盘值多少，最后赔多少（分/份）。"
    "对面吃单的人正好反过来，还要付手续费。同一个合约的同一边在一档里只算一次。挂单要排队，"
    "排在后面的只碰得上大单，所以这是能挂到最前面的人的成绩。"
)
_BANDS = (0.0, 0.005, 0.01, 0.015, 0.02, 0.03)


def _band(row: dict) -> int:
    return sum(row["fair"] - row["bid"] > edge for edge in _BANDS)


def trades_table(trades: Sequence[dict]) -> list[str]:
    """What a bid that was hit was worth, by how far below the fitted price it stood."""
    held: dict[int, dict[tuple, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in trades:
        held[_band(row)][row["yes"], row["side"]].append(row)
    lines = [
        "| 比算出来的价便宜 | 场次 | 合约 | 收盘时值（分） | 最后赔付（分） | 吃单手续费（分） |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for band in sorted(held):
        low = f"{100 * _BANDS[band - 1]:g}" if band else ""
        high = f"{100 * _BANDS[band]:g}" if band < len(_BANDS) else ""
        name = f"{low} 到 {high} 分" if low and high else f"超过 {low} 分" if low else "比它还贵"
        groups = list(held[band].values())
        gains = []
        for end in ("close", "paid"):
            each = [[r[end] - r["bid"] for r in g if r[end] is not None] for g in groups]
            known = [(sum(e) / len(e), g[0]["match"]) for e, g in zip(each, groups, strict=True) if e]
            gains.append(evidence.mean([v for v, _ in known], [m for _, m in known]))
        fee = sum(sum(r["fee"] for r in g) / len(g) for g in groups) / len(groups)
        lines.append(
            f"| {name} | {len({g[0]['match'] for g in groups})} | {len(groups)} | {_estimate(gains[0])} | "
            f"{_estimate(gains[1])} | {100 * fee:.1f} |"
        )
    return lines


def trust(trades: Sequence[dict]) -> tuple[evidence.Estimate, evidence.Estimate]:
    """How much of (middle - bid) and of (fitted - middle) the close bears out. Every side of
    a contract weighs the same, however busy it was."""
    used = [r for r in trades if r["close"] is not None]
    busy = Counter((r["yes"], r["side"]) for r in used)
    spread, gap = evidence.slopes(
        [r["close"] - r["bid"] for r in used],
        [[r["mid"] - r["bid"] for r in used], [r["fair"] - r["mid"] for r in used]],
        [r["match"] for r in used],
        [1 / busy[r["yes"], r["side"]] for r in used],
    )
    return spread, gap


def replay(trades: Sequence[dict], tick: float = 0.01) -> list[dict]:
    """What the bids would have bought from these sales, for whoever came first at his price.

    The history has no books, so what ``rules.make`` would have bid is known only from
    above: here every bid stands at the most a share is worth to it. That pays more than the
    real bid would, and takes sales after a fall that the real one would have been too low
    for, so on this count what comes out is rather too low than too high. As in the ledger a contract keeps
    the side it began on, at the first look and bought or not, gets one stake, and fewer than
    ``MIN_SHARES`` are no purchase."""
    held: dict[str, list[dict]] = defaultdict(list)
    for row in sorted(trades, key=lambda r: -r["hours"]):
        if row["seen_mid"] is None or row["seen_fair"] < row["seen_mid"] or not bets_on(row["family"]):
            continue
        if row["first_fair"] < row["first_mid"]:
            continue
        value = row["seen_mid"] + TRUST * (row["seen_fair"] - row["seen_mid"])
        price = math.floor((value - MAKE_EDGE) / tick + 1e-9) * tick
        if not PRICES[0] <= price <= PRICES[1]:
            continue
        left = STAKE - sum(r["filled"] * r["price"] for r in held[row["yes"]])
        if price >= row["bid"] - 1e-9 and left > 1e-9:
            # The fee is paid by whoever sells to the bid.
            held[row["yes"]].append({**row, "price": price, "fee": 0.0, "filled": min(row["size"], left / price)})
    return [r for rows in held.values() if sum(r["filled"] for r in rows) >= MIN_SHARES for r in rows]


def replay_takes(trades: Sequence[dict], looked: bool = True) -> list[dict]:
    """What the rules would have taken, as far as the trades can prove it: the first offer on
    each contract that was cheap enough and that somebody else took.

    ``looked``: only those that the program must have found when it last looked, since the
    price did not move from then until the trade. Offers that stood there and were never
    taken by anybody leave no trace, so there were more. The size is that of the trade."""
    held: dict[str, dict] = {}
    for row in sorted(trades, key=lambda r: -r["hours"]):
        if row["yes"] in held or not bets_on(row["family"]) or (looked and not row["stood"]):
            continue
        price, fair = 1 - row["bid"], 1 - row["seen_fair" if looked else "fair"]
        if row["size"] < MIN_SHARES or not worth_taking(fair, price, row["fee"]):
            continue
        cost = price + row["fee"]
        ends = {end: None if row[end] is None else 1 - row[end] for end in ("close", "paid")}
        held[row["yes"]] = {**row, **ends, "price": price, "filled": min(row["size"], STAKE / cost)}
    return list(held.values())


def _per_hundred(rows: Sequence[dict], end: str) -> evidence.Estimate:
    """Gained by then for a hundred dollars spent, fee included."""
    known = [r for r in rows if r[end] is not None]
    cost = [r["price"] + r["fee"] for r in known]
    return evidence.ratio(
        [r["filled"] * (r[end] - c) for r, c in zip(known, cost, strict=True)],
        [r["filled"] * c for r, c in zip(known, cost, strict=True)],
        [r["match"] for r in known],
    )


def takes_text(trades: Sequence[dict], matches: int) -> str:
    said = []
    for looked, what in (
        (False, "照现在的规则够便宜、当时真有人吃掉的卖单"),
        (True, "其中上次看盘到被吃掉之间价格没动过、每 3 小时看一次盘一定吃得到的"),
    ):
        rows = replay_takes(trades, looked)
        if not rows:
            said.append(f"{what}一个也没有。")
            continue
        said.append(
            f"{what}有 {len(rows)} 个合约，分在 {len({r['match'] for r in rows})} 场（一共 {matches} 场）："
            f"扣掉手续费，每 100 美元到收盘时赚 {_estimate(_per_hundred(rows, 'close'))} 美元，"
            f"按最后赔付算 {_estimate(_per_hundred(rows, 'paid'))} 美元。"
        )
    return "".join(said) + "没人碰过的卖单在历史里看不到，所以实际能吃到的比这多。"


def replay_text(trades: Sequence[dict], matches: int) -> str:
    hit = replay(trades)
    if not hit:
        return "照现在的规则，这些成交一笔也碰不上。"
    ends = {end: _per_hundred(hit, end) for end in ("close", "paid")}
    bids, spent = len({r["yes"] for r in hit}), sum(r["filled"] * r["price"] for r in hit)
    return (
        f"照现在的规则每 3 小时看一次盘、每次都排在最前面，会买到 {bids} 个合约，分在 "
        f"{len({r['match'] for r in hit})} 场（一共 {matches} 场），花 {spent:.0f} 美元。"
        f"每 100 美元到收盘时赚 {_estimate(ends['close'])} 美元，按最后赔付算 {_estimate(ends['paid'])} 美元。"
        "历史里没有盘口，挂单价一律按规则肯出的最高价算，这一点偏保守；每次都排在最前面，这一点偏乐观。"
    )


def study_text(result: Study) -> str:
    """The whole of ``poly soccer study``, what could not be used included."""
    parts = [
        f"# 历史检验：{result.matches} 场",
        "",
        f"这些天踢完 {result.listed} 场，用上 {result.matches} 场，{result.empty} 场什么价格都没有。",
        "",
    ]
    if result.rows:
        parts += ["## 价格有没有往算出来的方向走", "", STUDY_NOTE, ""]
        for by, head in (
            (lambda r: f"开球前 {r['hours']} 小时", "时间"),
            (_family, "盘口"),
            (lambda r: LEAGUES.get(r["league"], r["league"]), "联赛"),
        ):
            parts += [*movement_table(result.rows, by, head), ""]
    if result.trades:
        parts += ["## 开球前的真实成交", "", TRADES_NOTE, "", *trades_table(result.trades), ""]
        spread, gap = trust(result.trades)
        parts += [
            f"挂在中间价下面的部分，收盘时还值 {_estimate(spread)} %；算出来的价比中间价高出的部分，"
            f"收盘时跟过来 {_estimate(gap)} %。挂单按 {100 * TRUST:.0f}% 算，因为它用的是上次看盘时的价，"
            "旧一点，跟过来的也少一点。",
            "",
            "**挂单**：" + replay_text(result.trades, result.matches),
            "",
            "**吃单**：" + takes_text(result.trades, result.matches),
            "",
        ]
    known = Counter({why: n for why, n in result.skipped.items() if not why.startswith("不做的盘口")})
    left = [f"{why} {n}" for why, n in (result.left_out + known).most_common()]
    if left:
        parts += ["没用上：" + "，".join(left), ""]
    return "\n".join(parts)
