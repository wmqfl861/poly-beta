"""The registered tests of the player model and of the news morale index, on what the scans recorded.

``docs/preregistration/players.md`` and ``docs/preregistration/news-morale.md``
say what is tested, on which games and against what bar; this module only
works the numbers out from the scan database:

* the record of each game (``player_calls``, ``morale_calls``): the signal at
  the scan that recorded it, and Polymarket's home margin then;
* Polymarket's home margin at the close, read off the closing prices of its
  spread and total lines the way the review reads them
  (:func:`nbapoly.review._market_close`), or what the last scan before tip-off
  read when no closing price is on record;
* the final score.

Every slope comes with a standard error that counts the games of one US game
day together (``CR1``), since games of one night share news and market moods.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable, Collection, Mapping, Sequence

import numpy as np

#: The registered window: US game days from ...
FIRST_DAY = date(2026, 12, 8)
#: ... to.
LAST_DAY = date(2027, 2, 6)
#: The one-sided bar on every registered slope.
MIN_T = 2.33
#: Fewest recorded games the player model's movement test is judged on.
MIN_PLAYER_GAMES = 200
#: Fewest recorded games with a morale signal (not zero) the morale tests are judged on.
MIN_MORALE_GAMES = 60

_DAY_SHIFT = timedelta(hours=8)


def us_day(start: datetime) -> date:
    return (start - _DAY_SHIFT).date()


@dataclass(frozen=True)
class Slope:
    games: int
    days: int
    slope: float
    error: float  # standard error, games of one day counted together

    @property
    def t(self) -> float:
        return self.slope / self.error if self.error > 0 else float("nan")


def clustered_slope(x: Sequence[float], y: Sequence[float], days: Sequence[date]) -> Slope | None:
    """The slope of ``y`` on ``x`` (with an intercept), and its day-clustered standard error."""
    n = len(x)
    groups = sorted(set(days))
    if n < 3 or len(groups) < 2:
        return None
    a = np.column_stack([np.ones(n), np.asarray(x, dtype=float)])
    b = np.asarray(y, dtype=float)
    xtx = a.T @ a
    if abs(np.linalg.det(xtx)) < 1e-12:
        return None
    bread = np.linalg.inv(xtx)
    beta = bread @ a.T @ b
    residual = b - a @ beta
    meat = np.zeros((2, 2))
    index = {day: i for i, day in enumerate(groups)}
    sums = np.zeros((len(groups), 2))
    for row, day in enumerate(days):
        sums[index[day]] += a[row] * residual[row]
    for s in sums:
        meat += np.outer(s, s)
    g = len(groups)
    scale = g / (g - 1) * (n - 1) / (n - 2)
    variance = bread @ meat @ bread * scale
    return Slope(n, g, float(beta[1]), float(math.sqrt(max(variance[1, 1], 0.0))))


@dataclass(frozen=True)
class Row:
    """One recorded game: the signal then, and how the line and the game went."""

    game: str
    start: datetime
    taken_at: datetime
    signal: float
    polymarket: float  # Polymarket's home margin at the record
    close: float | None  # ... at the close
    close_source: str | None  # "history" (closing prices) or "scan" (the last scan's reading)
    result: float | None  # final home margin

    @property
    def day(self) -> date:
        return us_day(self.start)


def outcomes(store: Any, slugs: Sequence[str], *, simulations: int = 100_000) -> dict[str, tuple]:
    """Game slug -> (Polymarket's closing home margin, its source, final home margin)."""
    from .review import _Closing, _finals, _market_close

    wanted = set(slugs)
    markets: dict[str, list[Any]] = {}
    for market, _terms in store.all_markets():
        if market.game.slug in wanted:
            markets.setdefault(market.game.slug, []).append(market)
    closing = _Closing(store)
    final = _finals(store)
    out: dict[str, tuple] = {}
    for slug in slugs:
        group = markets.get(slug, [])
        start = next((m.start for m in group if m.start is not None), None)
        if start is None:
            out[slug] = (None, None, None)
            continue
        anchors = [
            anchor
            for anchor in store.anchors(slug)
            if anchor.taken_at <= start
            and anchor.margin_gap is not None
            and anchor.total_gap is not None
        ]
        close = source = None
        if anchors:
            margin, _total, _at, source = _market_close(
                anchors[-1], group, start, closing, simulations
            )
            close = margin
        score = final(group[0].game, start)
        result = None if score is None else float(score[0] - score[1])
        out[slug] = (close, source, result)
    return out


def rows_from(
    calls: Mapping[str, Mapping[str, Any]],
    signal: Callable[[Mapping[str, Any]], float],
    found: Mapping[str, tuple],
    first: date = FIRST_DAY,
    last: date = LAST_DAY,
) -> list[Row]:
    out = []
    for slug, call in calls.items():
        start = datetime.fromisoformat(str(call["start"]))
        if not first <= us_day(start) <= last:
            continue
        close, source, result = found.get(slug, (None, None, None))
        out.append(
            Row(
                game=slug,
                start=start,
                taken_at=datetime.fromisoformat(str(call["taken_at"])),
                signal=signal(call),
                polymarket=float(call["polymarket"]),
                close=close,
                close_source=source,
                result=result,
            )
        )
    return sorted(out, key=lambda r: (r.start, r.game))


def movement(rows: Sequence[Row]) -> Slope | None:
    """How far Polymarket moved from the record to the close, against the signal."""
    used = [r for r in rows if r.close is not None]
    return clustered_slope(
        [r.signal for r in used], [r.close - r.polymarket for r in used], [r.day for r in used]
    )


def results(rows: Sequence[Row], signal: Callable[[Row], float] | None = None) -> Slope | None:
    """How far the final margin landed from Polymarket's close, against the signal."""
    used = [r for r in rows if r.close is not None and r.result is not None]
    pick = signal or (lambda r: r.signal)
    return clustered_slope(
        [pick(r) for r in used], [r.result - r.close for r in used], [r.day for r in used]
    )


def _slope_line(name: str, found: Slope | None) -> str:
    if found is None:
        return f"| {name} | — | — | — | — | 数据不够 |"
    verdict = "达标" if found.t >= MIN_T else "不达标"
    return (
        f"| {name} | {found.games} | {found.days} | {found.slope:+.3f} ± {found.error:.3f} "
        f"| {found.t:+.2f} | {verdict} |"
    )


_HEADER = [
    "| 检验 | 场次 | 比赛日 | 斜率 ± 标准误差 | t（要 ≥ 2.33） | 结论 |",
    "|---|---|---|---|---|---|",
]


@dataclass(frozen=True)
class PaperResult:
    bets: int
    settled: int
    staked: float
    profit: float
    error: float  # of the profit per dollar staked, bets of one day counted together

    @property
    def per_dollar(self) -> float:
        return self.profit / self.staked if self.staked > 0 else float("nan")

    @property
    def t(self) -> float:
        return self.per_dollar / self.error if self.error > 0 else float("nan")


def paper_result(
    settled: Sequence[Any], first: date = FIRST_DAY, last: date = LAST_DAY
) -> PaperResult:
    """The paper bets settled in the window: profit per dollar staked and its clustered error."""
    rows = [
        s
        for s in settled
        if s.start is not None and first <= us_day(s.start) <= last and s.profit is not None
    ]
    staked = sum(s.bet.stake for s in rows)
    profit = sum(s.profit for s in rows)
    error = float("nan")
    if len(rows) >= 2 and staked > 0:
        mean = profit / staked
        by_day: dict[date, float] = {}
        for s in rows:
            day = us_day(s.start)
            by_day[day] = by_day.get(day, 0.0) + (s.profit - mean * s.bet.stake)
        g = len(by_day)
        if g >= 2:
            variance = sum(v * v for v in by_day.values()) / staked**2 * g / (g - 1)
            error = math.sqrt(variance)
    return PaperResult(len(settled), len(rows), staked, profit, error)


def players_markdown(
    rows: Sequence[Row],
    paper: PaperResult | None,
    first: date = FIRST_DAY,
    last: date = LAST_DAY,
    *,
    title: str = "# 球员模型：事先登记的检验",
    note: str | None = None,
    registered: bool = True,
) -> str:
    """The player model's registered test (docs/preregistration/players.md), as it stands.

    With ``registered`` off it is the same reckoning on a part of the games, shown
    for reference: the rule for too few games is left out.
    """
    used = [r for r in rows if r.close is not None]
    out = [title, ""]
    if note:
        out += [note, ""]
    out += [
        f"比赛日 {first} 到 {last}（美国日期），扫描记录的比赛 {len(rows)} 场，"
        f"其中 {len(used)} 场有 Polymarket 收盘时的让分主盘"
        f"（{sum(1 for r in used if r.close_source == 'history')} 场来自收盘价，"
        f"其余用开赛前最后一次扫描）。",
        "",
    ]
    out += _HEADER
    out.append(
        _slope_line(
            "主检验：收盘 − 记录时的 Polymarket，对 模型 − 记录时的 Polymarket", movement(rows)
        )
    )
    out.append(
        _slope_line(
            "附带：赛果 − 收盘，对 模型 − 收盘（不参与结论）",
            results(rows, lambda r: r.signal + r.polymarket - (r.close or 0.0)),
        )
    )
    out.append("")
    if registered and len(used) < MIN_PLAYER_GAMES:
        out += [
            f"有收盘的比赛不到 {MIN_PLAYER_GAMES} 场：按登记，延到常规赛结束再判。",
            "",
        ]
    if paper is not None:
        if paper.settled:
            out.append(
                f"模拟盘（模型和 Polymarket 差 3 分以上就跟模型，按卖价）：{paper.bets} 笔，已结算 "
                f"{paper.settled} 笔，投入 {paper.staked:.2f} 美元，盈亏 {paper.profit:+.2f} 美元，"
                f"每投 1 美元 {paper.per_dollar:+.3f} ± {paper.error:.3f}（t = {paper.t:+.2f}，"
                f"要 ≥ {MIN_T} 才值得考虑小额实盘）。"
            )
        else:
            out.append(f"模拟盘：{paper.bets} 笔，还没有结算的。")
    return "\n".join(out)


def morale_markdown(
    rows: Sequence[Row], scorer: str, first: date = FIRST_DAY, last: date = LAST_DAY
) -> str:
    """The morale index's registered tests (docs/preregistration/news-morale.md), as they stand."""
    signalled = [r for r in rows if r.signal != 0]
    out = [
        "# 新闻士气：事先登记的检验",
        "",
        f"打分模型 {scorer}；比赛日 {first} 到 {last}（美国日期），扫描记录的比赛 {len(rows)} 场，"
        f"其中 {len(signalled)} 场两队指数不相等（信号不为 0）。",
        "",
    ]
    out += _HEADER
    out.append(
        _slope_line("检验 1：收盘 − 记录时的 Polymarket，对 主队指数 − 客队指数", movement(rows))
    )
    out.append(_slope_line("检验 2：赛果 − 收盘，对 主队指数 − 客队指数", results(rows)))
    out.append("")
    if len(signalled) < MIN_MORALE_GAMES:
        out.append(f"信号不为 0 的比赛不到 {MIN_MORALE_GAMES} 场：按登记，延到常规赛结束再判。")
    return "\n".join(out)


# --- the records again, stretch by stretch between the player model's changes -------------


@dataclass(frozen=True)
class Change:
    """A change to the player model after its first record, as the change logs give it."""

    #: What changed, in the change logs' words.
    name: str
    #: When its change-log entry was written, as the entry says.
    written: str
    #: The commit or pull request that made it.
    via: str
    #: The UTC time of the first scan that used it; None until that scan is known.
    effective: datetime | None


#: The player model's changes since its first record, as Ak counted them on 2026-12-14,
#: and the one made since (players.md and own-model.md, change logs). The own model's
#: margin and total come from the player model, so they are the own model's changes too;
#: the closing prices' change of source is not one. Each is in force from the first
#: scheduled scan that used it, and the records are split there; while that scan's time
#: is None here, they are not.
CHANGES: tuple[Change, ...] = (
    # The fix was committed at 18:31 UTC, after the 18:21:27 scan that recorded the
    # neutral-site game the old way; the next scan, at 19:49:18, gave that game a home
    # margin 1.31 points below the 18:21 one, the home edge (1.30 by the change logs),
    # and the other 13 games of both scans much the same margins (within 0.01).
    Change(
        "中立场的比赛不再加主场优势",
        "2026-12-10 约 19:00 UTC",
        "提交 1cdbeb6",
        datetime(2026, 12, 10, 19, 49, 18, tzinfo=timezone.utc),
    ),
    # PR 13 was merged into claude/updates at 2026-12-16 04:40:07 UTC and PR 14 at 05:16:14,
    # after the 03:49:49 scan, the last on the code before both. The scheduled run that fired
    # at 05:48 pulled the PR 14 merge (4097682) and scanned at 05:50:04, with no scan between:
    # the first ESPN rosters in the archive (the rosters table) are that scan's, its report
    # says whom they moved and which injury report it went by, and it rated from the games
    # through 2026-12-15 (players.md, change log of 2026-12-16).
    Change(
        "交易、签约后的球员按 ESPN 现在的名单算在新球队",
        "2026-12-13 约 14:30 UTC",
        "PR 13",
        datetime(2026, 12, 16, 5, 50, 4, tzinfo=timezone.utc),
    ),
    Change(
        "每次扫描前先更新比赛资料；背靠背按完整的赛程算",
        "2026-12-14 约 08:40 UTC",
        "PR 14",
        datetime(2026, 12, 16, 5, 50, 4, tzinfo=timezone.utc),
    ),
    # PR 9 of poly-beta was merged into its main at 2026-12-25 01:18:08 UTC, after the scan of
    # 2026-12-24 23:49:43, the last on the code before it. The scheduled run that fired at
    # 01:48 used the merge (07ce643) and scanned at 01:49:34, with no scan between
    # (players.md, change log of 2026-12-25).
    Change(
        "AI 只凭 ESPN 的预计复出日期说会打的，不算新消息",
        "2026-12-24 约 18:40 UTC",
        "poly-beta 的 PR 9",
        datetime(2026, 12, 25, 1, 49, 34, tzinfo=timezone.utc),
    ),
)

SPLIT_HEADING = "## 附带：球员模型改动前后分开再报（不参与结论）"


def _utc(moment: datetime) -> str:
    return f"{moment.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC"


@dataclass(frozen=True)
class Stretch:
    """Recording time from one change in force to the next: from ``since``, before ``until``."""

    since: datetime | None
    until: datetime | None

    def holds(self, taken_at: datetime) -> bool:
        return (self.since is None or self.since <= taken_at) and (
            self.until is None or taken_at < self.until
        )

    @property
    def title(self) -> str:
        if self.since is None:
            return "全部记录" if self.until is None else f"{_utc(self.until)} 之前记下的"
        if self.until is None:
            return f"{_utc(self.since)} 起记下的"
        return f"{_utc(self.since)} 起、{_utc(self.until)} 之前记下的"


def stretches(changes: Sequence[Change] = CHANGES) -> list[Stretch]:
    """The stretches of recording time between the changes whose first scan is known."""
    known = sorted({change.effective for change in changes if change.effective is not None})
    bounds: list[datetime | None] = [None, *known, None]
    return [Stretch(since, until) for since, until in zip(bounds, bounds[1:])]


def split_intro(changes: Sequence[Change] = CHANGES) -> list[str]:
    """The opening of the section on the stretches: what it is, and where it splits."""
    out = [
        SPLIT_HEADING,
        "",
        "按记录时间分段，每段从一次改动起用（第一次用上它的那次定时扫描）到下一次改动起用之前；"
        "各段记下的比赛用和上面同样的统计再算一次，只报数，不按段判定，不参与结论。"
        "球员模型的改动（自建模型的净胜分和总分来自它；见 `docs/preregistration/players.md` "
        "和 `own-model.md` 的修改记录）：",
        "",
    ]
    for change in changes:
        when = (
            f"{_utc(change.effective)} 那次扫描起用"
            if change.effective is not None
            else "起用时间待补，补上之前不在这里分段"
        )
        out.append(f"- {change.name}（修改记录 {change.written}，{change.via}）：{when}。")
    return out


def _plain_slope_line(name: str, found: Slope | None) -> str:
    """A slope as the registered tables give it, without the verdict."""
    if found is None:
        return f"| {name} | — | — | — | — |"
    return (
        f"| {name} | {found.games} | {found.days} | {found.slope:+.3f} ± {found.error:.3f} "
        f"| {found.t:+.2f} |"
    )


def _spread(value: float) -> str:
    """`` ± error``, or nothing when there is too little to work it out."""
    return "" if math.isnan(value) else f" ± {value:.3f}"


def players_split_markdown(
    rows: Sequence[Row],
    settled: Sequence[Any],
    first: date = FIRST_DAY,
    last: date = LAST_DAY,
    *,
    earlier_play: Collection[str] = (),
    changes: Sequence[Change] = CHANGES,
) -> str:
    """The player model's test once more for each stretch between its changes, not judged.

    ``rows`` and ``settled`` are the registered test's records and paper bets, each put in
    the stretch of the scan that recorded it. ``earlier_play`` names the games recorded
    before the chance of playing went by the report's state and the news (players.md,
    change log of 2026-12-07), which the section before this one leaves out.
    """
    out = split_intro(changes)
    for stretch in stretches(changes):
        part = [row for row in rows if stretch.holds(row.taken_at)]
        bets = [s for s in settled if stretch.holds(s.bet.taken_at)]
        out += ["", f"### {stretch.title}", ""]
        if not part and not bets:
            out.append("这段时间没有记录的比赛。")
            continue
        used = [row for row in part if row.close is not None]
        line = (
            f"扫描记录的比赛 {len(part)} 场，其中 {len(used)} 场有 Polymarket 收盘时的让分主盘"
            f"（{sum(1 for row in used if row.close_source == 'history')} 场来自收盘价，"
            "其余用开赛前最后一次扫描）。"
        )
        before = sum(1 for row in part if row.game in earlier_play)
        if before:
            line += f"这 {len(part)} 场里有 {before} 场是上场概率改动之前记下的（上一节不算它们）。"
        out += [line, "", "| 统计 | 场次 | 比赛日 | 斜率 ± 标准误差 | t |", "|---|---|---|---|---|"]
        out.append(
            _plain_slope_line(
                "主检验的量：收盘 − 记录时的 Polymarket，对 模型 − 记录时的 Polymarket",
                movement(part),
            )
        )
        out.append(
            _plain_slope_line(
                "赛果 − 收盘，对 模型 − 收盘",
                results(part, lambda r: r.signal + r.polymarket - (r.close or 0.0)),
            )
        )
        paper = paper_result(bets, first, last)
        out.append("")
        if not paper.bets:
            out.append("模拟盘：这段时间没有下注。")
        elif not paper.settled:
            out.append(f"模拟盘：{paper.bets} 笔，还没有结算的。")
        else:
            t = "" if math.isnan(paper.t) else f"（t = {paper.t:+.2f}）"
            out.append(
                f"模拟盘（模型和 Polymarket 差 3 分以上就跟模型，按卖价）：{paper.bets} 笔，已结算 "
                f"{paper.settled} 笔，投入 {paper.staked:.2f} 美元，盈亏 {paper.profit:+.2f} 美元，"
                f"每投 1 美元 {paper.per_dollar:+.3f}{_spread(paper.error)}{t}。"
            )
    return "\n".join(out)
