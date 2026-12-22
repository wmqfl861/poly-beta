"""The second version's gates, measured exactly as registered in ``docs/preregistration/``.

Gate 0 asks whether Polymarket's early price can actually be bought: at the
first archived scan after a game's spreads or totals are listed (within three
hours of it), is the main line's spread at most two cents, with at least one
bet's worth (20 USD, 2% of a 1,000 bankroll) offered at the best ask on both
sides? The gate is judged once 60 games of a kind have such an early look, and
passes for that kind if at least 75% of them could be bought.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone
from statistics import NormalDist, median
from typing import Any, Literal, Mapping, Sequence

import numpy as np

from .orderbook import OrderBook
from .polymarket import Market
from .scoredist import ScoreModel, simulate
from .store import Anchor, Store

GateKind = Literal["spread", "total"]
KINDS: tuple[GateKind, ...] = ("spread", "total")

#: An early look is the first archived scan no later than this after listing.
EARLY_WINDOW = timedelta(hours=3)
#: One bet: 2% of a 1,000 USD bankroll, the first version's cap per bet.
STAKE_USD = 20.0
MAX_SPREAD = 0.02
MINIMUM_GAMES = 60
PASS_SHARE = 0.75
_EPS = 1e-9


def listing_time(raw: Mapping[str, Any]) -> datetime | None:
    """When a market started taking orders; when it was created if that is not given."""
    for key in ("acceptingOrdersTimestamp", "createdAt"):
        value = raw.get(key)
        if not value:
            continue
        try:
            moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        except ValueError:
            continue
        if moment.tzinfo is not None:
            return moment.astimezone(timezone.utc)
    return None


@dataclass(frozen=True)
class EarlyLook:
    """The main line of one game's spreads or totals at the first scan after listing."""

    game: str
    kind: GateKind
    listed_at: datetime
    taken_at: datetime
    line: float  # the first outcome's handicap, or the total
    bid: float
    ask: float
    #: USD offered at the best ask of the first and of the second outcome.
    depth: tuple[float, float]
    market: Market | None = field(default=None, compare=False, repr=False)

    @property
    def spread(self) -> float:
        return self.ask - self.bid

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0

    @property
    def delay(self) -> timedelta:
        return self.taken_at - self.listed_at

    @property
    def buyable(self) -> bool:
        return self.spread <= MAX_SPREAD + _EPS and min(self.depth) >= STAKE_USD - _EPS


@dataclass(frozen=True)
class LateLook:
    """A game whose spreads or totals were first archived too long after listing, or never."""

    game: str
    kind: GateKind
    listed_at: datetime
    first_seen: datetime | None


def early_looks(
    store: Store, *, window: timedelta = EARLY_WINDOW
) -> tuple[list[EarlyLook], list[LateLook]]:
    """Each game's early look at its spreads and at its totals, and the games seen too late."""
    groups: dict[tuple[str, GateKind], list[tuple[Market, datetime | None]]] = {}
    for market, raw in store.all_markets():
        if market.kind in KINDS:
            groups.setdefault((market.game.slug, market.kind), []).append(
                (market, listing_time(raw))
            )

    looks: list[EarlyLook] = []
    late: list[LateLook] = []
    for (game, kind), members in sorted(groups.items()):
        listed = [moment for _, moment in members if moment is not None]
        if not listed:
            continue
        listed_at = min(listed)
        markets = [market for market, _ in members]
        tokens = [outcome.token_id for market in markets for outcome in market.outcomes]
        first = store.first_book_time(tokens)
        if first is None or first - listed_at > window:
            late.append(LateLook(game, kind, listed_at, first))
            continue
        look = _main_line(game, kind, listed_at, first, markets, store.books_of(first, tokens))
        if look is not None:
            looks.append(look)
    return looks, late


def _main_line(
    game: str,
    kind: GateKind,
    listed_at: datetime,
    taken_at: datetime,
    markets: list[Market],
    books: Mapping[str, OrderBook],
) -> EarlyLook | None:
    """The line whose first outcome has a two-sided book with its middle closest to 0.50."""
    best: tuple[float, float, EarlyLook] | None = None
    for market in markets:
        first, second = market.outcomes
        book = books.get(first.token_id)
        if book is None or book.best_bid is None or book.best_ask is None:
            continue
        bid, ask = book.best_bid, book.best_ask
        depth = (_depth(book), _depth(books.get(second.token_id)))
        look = EarlyLook(game, kind, listed_at, taken_at, first.line, bid, ask, depth, market)
        key = (abs((bid + ask) / 2 - 0.5), first.line)
        if best is None or key < best[:2]:
            best = (*key, look)
    return best[2] if best is not None else None


def _depth(book: OrderBook | None) -> float:
    """USD offered at the best ask."""
    if book is None or not book.asks:
        return 0.0
    level = book.asks[0]
    return level.price * level.size


@dataclass(frozen=True)
class Gate0:
    """Where gate 0 stands for one kind of market."""

    kind: GateKind
    games: int
    buyable: int
    status: Literal["waiting", "pass", "fail"]
    #: Median, first and third quartile of the main line's spread, in dollars.
    spread: tuple[float, float, float] | None
    #: Median USD at the best ask of the thinner side.
    depth: float | None

    @property
    def share(self) -> float | None:
        return self.buyable / self.games if self.games else None


def gate0(looks: list[EarlyLook], kind: GateKind) -> Gate0:
    """Judge gate 0 for one kind once enough games are in, as registered."""
    mine = sorted((look for look in looks if look.kind == kind), key=lambda look: look.taken_at)
    judged = mine[:MINIMUM_GAMES] if len(mine) >= MINIMUM_GAMES else mine
    buyable = sum(look.buyable for look in judged)
    if len(mine) < MINIMUM_GAMES:
        status: Literal["waiting", "pass", "fail"] = "waiting"
    else:
        status = "pass" if buyable >= PASS_SHARE * MINIMUM_GAMES - _EPS else "fail"
    spreads = sorted(look.spread for look in judged)
    return Gate0(
        kind=kind,
        games=len(judged),
        buyable=buyable,
        status=status,
        spread=_quartiles(spreads) if spreads else None,
        depth=median(min(look.depth) for look in judged) if judged else None,
    )


def _quartiles(values: list[float]) -> tuple[float, float, float]:
    n = len(values)

    def at(q: float) -> float:
        position = q * (n - 1)
        low = int(position)
        high = min(low + 1, n - 1)
        return values[low] + (values[high] - values[low]) * (position - low)

    return at(0.5), at(0.25), at(0.75)


_STATUS = {"waiting": "样本未满，未判定", "pass": "通过", "fail": "不通过"}
_KIND_ZH = {"spread": "让分", "total": "总分"}


def gate0_markdown(looks: list[EarlyLook], late: list[LateLook], now: datetime) -> str:
    """The state of gate 0 as a short report."""
    lines = [
        f"# 关卡 0：早盘买不买得到（{now.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC）",
        "",
        "按 `docs/preregistration/gate0.md` 事先登记的规则统计：挂盘后 3 小时内第一次扫描时的主盘，"
        f"价差不超过 2 美分、两边卖一价上都至少有 {STAKE_USD:.0f} 美元，算买得到。"
        f"每类攒够 {MINIMUM_GAMES} 场后判定，至少 {PASS_SHARE:.0%} 买得到算通过。",
        "",
        "| 盘口 | 早盘样本 | 买得到 | 比例 | 状态 | 价差中位数（四分位） | 较薄一边卖一价上的金额（中位数） |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for kind in KINDS:
        result = gate0(looks, kind)
        share = f"{result.share:.0%}" if result.share is not None else "—"
        spread = (
            "—"
            if result.spread is None
            else f"{result.spread[0] * 100:.1f} 美分（{result.spread[1] * 100:.1f} 到 {result.spread[2] * 100:.1f}）"
        )
        depth = "—" if result.depth is None else f"{result.depth:,.0f} 美元"
        lines.append(
            f"| {_KIND_ZH[kind]} | {result.games} / {MINIMUM_GAMES} | {result.buyable} | {share} "
            f"| {_STATUS[result.status]} | {spread} | {depth} |"
        )
    lines.append("")
    for kind in KINDS:
        mine = [item for item in late if item.kind == kind]
        never = sum(item.first_seen is None for item in mine)
        hours: dict[int, int] = {}
        for item in mine:
            hours[item.listed_at.hour] = hours.get(item.listed_at.hour, 0) + 1
        spread_hours = "、".join(f"{h} 点 {n} 场" for h, n in sorted(hours.items())) or "无"
        lines.append(
            f"{_KIND_ZH[kind]}：挂盘后超过 3 小时才第一次扫到、因而不进样本的有 {len(mine) - never} 场，"
            f"没有扫到订单簿的 {never} 场；这些比赛的挂盘时间（UTC）：{spread_hours}。"
        )
    recent = sorted(looks, key=lambda look: look.taken_at)[-10:]
    if recent:
        lines += [
            "",
            "最近 10 个早盘样本：",
            "",
            "| 比赛 | 盘口 | 挂盘（UTC） | 扫描时已挂盘 | 主盘 | 买一 / 卖一 | 两边卖一价上的金额 | 买得到 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for look in recent:
            minutes = look.delay.total_seconds() / 60
            lines.append(
                f"| {look.game} | {_KIND_ZH[look.kind]} | {look.listed_at:%m-%d %H:%M} | {minutes:.0f} 分钟 "
                f"| {look.line:g} | {look.bid:.2f} / {look.ask:.2f} "
                f"| {look.depth[0]:,.0f} / {look.depth[1]:,.0f} 美元 | {'是' if look.buyable else '否'} |"
            )
    return "\n".join(lines)


# --- the question beside gate 0: does Polymarket trail the sportsbook? -------

#: Judged at 100 games of a kind, and once more at 200 if the first look is undecided.
LAG_GAMES = (100, 200)
#: From 2026-12-08 the scans read no sportsbook (``docs/preregistration/gate0.md``,
#: change log of 2026-12-14): the question takes no more games.
LAG_ENDED = "2026-12-08 起不读博彩公司盘口，这个问题不再累计。"
#: Polymarket "trails" when at least half of an early gap closes by tip-off.
LAG_SLOPE = 0.5
_Z = NormalDist().inv_cdf
_DAY_SHIFT = timedelta(hours=8)


@dataclass(frozen=True)
class LagPoint:
    """One game's early gap between the sportsbook and Polymarket, and Polymarket's later move."""

    game: str
    kind: GateKind
    day: date  # the game's day, as the United States counts it
    #: The sportsbook's expectation minus Polymarket's main line's, at the early look, in points.
    gap: float
    #: Polymarket's expectation at the close minus at the early look, in points.
    move: float


def lag_points(
    store: Store, looks: Sequence[EarlyLook], *, simulations: int = 100_000
) -> list[LagPoint]:
    """The early gap and the later move of every early look with both readings, as registered.

    The sportsbook's expectation is that of the scan's anchor; Polymarket's at
    the early look is the main line's middle price turned into points against
    that anchor; Polymarket's at the close is read off its closing prices the
    way the first version's review reads it. Looks without an anchor at the
    same scan, or without closing prices on record, are left out.

    Only sportsbook anchors are read. From 2026-12-08 the scans are anchored on
    our own model's fair value (``ownmodel.PROVIDER``), which is no sportsbook
    line and is itself drawn toward Polymarket's: the question ends with
    DraftKings (gate0.md, change log of 2026-12-14).
    """
    from .ownmodel import PROVIDER
    from .review import _Closing, _market_close

    listings: dict[str, list[Market]] = {}
    for market, _raw in store.all_markets():
        listings.setdefault(market.game.slug, []).append(market)
    closing = _Closing(store)
    out: list[LagPoint] = []
    for look in looks:
        market = look.market
        if market is None or market.start is None:
            continue
        anchors = [a for a in store.anchors(look.game) if a.line.provider != PROVIDER]
        early = next((a for a in anchors if a.taken_at == look.taken_at), None)
        last = [
            a
            for a in anchors
            if a.taken_at <= market.start and a.margin_gap is not None and a.total_gap is not None
        ]
        if early is None or not last:
            continue
        model = ScoreModel(mu_home=early.mu_home, mu_away=early.mu_away)
        shift = implied_shift(model, market, look.mid, simulations=simulations)
        if shift is None:
            continue
        book = _expected(early, look.kind)
        try:
            margin, total, _at, source = _market_close(
                last[-1], listings[look.game], market.start, closing, simulations
            )
        except (AssertionError, ValueError):
            continue
        if source != "history":
            continue
        closed = margin if look.kind == "spread" else total
        out.append(
            LagPoint(
                game=look.game,
                kind=look.kind,
                day=(market.start - _DAY_SHIFT).date(),
                gap=-shift,
                move=closed - (book + shift),
            )
        )
    return out


def _expected(anchor: Anchor, kind: GateKind) -> float:
    if kind == "spread":
        return anchor.mu_home - anchor.mu_away
    return anchor.mu_home + anchor.mu_away


def implied_shift(
    model: ScoreModel,
    market: Market,
    price: float,
    *,
    simulations: int = 100_000,
    rounds: int = 4,
    tolerance: float = 0.02,
) -> float | None:
    """Points to move the expected home margin (spreads) or total (totals) so the line is fair at ``price``.

    The scan's way of reading a price, for one line: step by the standard
    deviation times the gap in z-scores, simulate again, repeat.
    """
    outcome = market.outcomes[0]
    if not 0.02 <= price <= 0.98 or market.kind not in KINDS:
        return None
    if market.kind == "spread" and outcome.team not in ("home", "away"):
        return None
    shift = 0.0
    sample = simulate(model, n=simulations, seed=0)
    for _ in range(rounds):
        if market.kind == "spread":
            fair = sample.cover(outcome.team, outcome.line).win  # type: ignore[arg-type]
            step = model.margin_sd * (_Z(price) - _Z(_inside(fair)))
            step = step if outcome.team == "home" else -step
        else:
            over = outcome.direction == "over"
            fair = (sample.total_over if over else sample.total_under)(outcome.line).win
            step = model.total_sd * (_Z(price) - _Z(_inside(fair)))
            step = step if over else -step
        if abs(step) <= tolerance:
            break
        shift += step
        if market.kind == "spread":
            mu_home, mu_away = model.mu_home + shift / 2, model.mu_away - shift / 2
        else:
            mu_home, mu_away = model.mu_home + shift / 2, model.mu_away + shift / 2
        if mu_home <= 1.0 or mu_away <= 1.0:
            return None
        sample = simulate(replace(model, mu_home=mu_home, mu_away=mu_away), n=simulations, seed=0)
    return shift


def _inside(probability: float) -> float:
    return min(max(probability, 1e-4), 1.0 - 1e-4)


@dataclass(frozen=True)
class LagFit:
    kind: GateKind
    games: int
    days: int
    slope: float
    se: float  # clustered by game day
    intercept: float

    @property
    def trails(self) -> bool:
        return self.slope >= LAG_SLOPE and self.slope - 2 * self.se > 0

    @property
    def does_not_trail(self) -> bool:
        return self.slope + 2 * self.se < LAG_SLOPE

    @property
    def verdict(self) -> str:
        if self.games < LAG_GAMES[0]:
            return "样本未满，未下结论"
        if self.trails:
            return "慢半拍：Polymarket 早盘明显跟着博彩公司走"
        if self.does_not_trail:
            return "不是简单的慢半拍"
        if self.games < LAG_GAMES[1]:
            return "没有定论，样本加到 200 场再看一次"
        return "到 200 场仍没有定论"


def lag_fit(points: Sequence[LagPoint], kind: GateKind) -> LagFit | None:
    """Move on gap, as registered: the first 100 games of the kind, in order of play.

    If those leave it undecided, the first 200 once there are 200, under the
    same rule. Least squares with an intercept, standard error clustered by
    game day. Before 100 games, the fit on what there is, marked as waiting.
    """
    mine = sorted((p for p in points if p.kind == kind), key=lambda p: (p.day, p.game))
    if len(mine) < 3:
        return None
    if len(mine) < LAG_GAMES[0]:
        return _lag_fit(mine, kind)
    first = _lag_fit(mine[: LAG_GAMES[0]], kind)
    if first.trails or first.does_not_trail or len(mine) < LAG_GAMES[1]:
        return first
    return _lag_fit(mine[: LAG_GAMES[1]], kind)


def _lag_fit(points: Sequence[LagPoint], kind: GateKind) -> LagFit:
    x = np.array([p.gap for p in points])
    y = np.array([p.move for p in points])
    design = np.column_stack([np.ones_like(x), x])
    bread = np.linalg.pinv(design.T @ design)
    beta = bread @ design.T @ y
    residual = y - design @ beta
    days = sorted({p.day for p in points})
    meat = np.zeros((2, 2))
    for day in days:
        rows = [i for i, p in enumerate(points) if p.day == day]
        score = design[rows].T @ residual[rows]
        meat += np.outer(score, score)
    n, groups = len(points), len(days)
    correction = groups / (groups - 1) * (n - 1) / (n - 2) if groups > 1 and n > 2 else 1.0
    cov = correction * bread @ meat @ bread
    return LagFit(
        kind=kind,
        games=n,
        days=groups,
        slope=float(beta[1]),
        se=float(np.sqrt(max(cov[1, 1], 0.0))),
        intercept=float(beta[0]),
    )


def lag_markdown(points: Sequence[LagPoint]) -> str:
    lines = [
        "## 附带的问题：Polymarket 是不是比博彩公司慢半拍",
        "",
        "早盘扫描时博彩公司的预期减 Polymarket 主盘的预期（差距），对 Polymarket 收盘时减早盘时的预期"
        "（走势）回归，带截距，标准误差按比赛日分组。攒到 100 场下结论。",
        "",
        "| 盘口 | 样本 | 比赛日 | 斜率 ± 标准误差 | 截距 | 结论 |",
        "| --- | ---: | ---: | --- | ---: | --- |",
    ]
    for kind in KINDS:
        fit = lag_fit(points, kind)
        if fit is None:
            count = sum(p.kind == kind for p in points)
            lines.append(f"| {_KIND_ZH[kind]} | {count} | — | — | — | 样本太少 |")
            continue
        lines.append(
            f"| {_KIND_ZH[kind]} | {fit.games} | {fit.days} | {fit.slope:.2f} ± {fit.se:.2f} "
            f"| {fit.intercept:+.2f} | {fit.verdict} |"
        )
    lines += ["", LAG_ENDED]
    return "\n".join(lines)
