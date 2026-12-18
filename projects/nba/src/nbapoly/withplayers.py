"""The earlier rules with the player model in them: versions run beside the originals, paper only.

On 2026-12-07 Ak asked for the player model (:mod:`nbapoly.liveplayers`) to
be part of the decisions of every rule that was there before it. Each such
rule now runs twice at every scan: as it was, recorded as before, and with the
player model, recorded under a rule name of its own, so that the two can be
set against each other on the same games
(``docs/preregistration/with-players.md``). Both are paper trading, not
advice.

**How much the model counts.** In development the player model was a worse
guess of the result than the closing line, for margins and for totals alike,
but from Polymarket's early prices, about a day before tip-off, the lines went
on to close part of the way to the model's: :data:`PULL` of the way to its
home margin (0.134 ± 0.025 over 1,377 games) and :data:`PULL_TOTAL` of the
way to its total (0.097 ± 0.014 over 1,099 games; ``docs/results/players.md``).
So a version with the model moves each line it works from that share of the
way to the player model's, and no further (:func:`pulled`).

* **First version + player model** (:data:`FIRST_RULE`): both anchors, the
  sportsbook's line and Polymarket's own central lines, are moved, margin and
  total; every outcome (spreads, game totals, team totals) is then priced off
  the moved anchors and judged, held and sized exactly as the first version
  does (:func:`nbapoly.scan.price_game`).
* **Totals model B + player model** (:data:`TOTALS_RULE`): the movement model
  takes the player model's total as a fourth input, fitted each month on the
  past games as the original's is (:func:`nbapoly.livetotals.forecast` with
  ``players``); calls, lines and stakes as the original's.
* **Following DraftKings + player model** (:data:`SPREADS_RULE`): the line
  followed is DraftKings' moved toward the player model's margin; a game is
  called once that line is a point or more from Polymarket's, on that line's
  side, priced off it (:func:`nbapoly.livespreads.make_calls` with ``players``).

The player model's own rule (``players-3pt``) is the model at full weight and
is not run again. A game the player model has no view of is not priced by
these versions; nothing they do changes what the original rules record.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import date, datetime, tzinfo
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .orderbook import OrderBook
from .polymarket import Market
from .recommend import Recommendation, Settings
from .scan import GameScan, Scan, price_game
from .scoredist import ScoreModel, simulate
from .teams import BY_CODE, matchup

#: Share of the way from a line to the player model's home margin that a version moves it:
#: the slope of DraftKings' closing margin less Polymarket's early one on the model's less
#: Polymarket's early one, 0.134 ± 0.025 over 1,377 games from 2025-11-25 to 2026-12-06. Frozen.
PULL = 0.13
#: The same for the total: DraftKings' closing total less Polymarket's early one on the
#: player model's less Polymarket's, 0.097 ± 0.014 over 1,099 games. Frozen.
PULL_TOTAL = 0.10
#: The first version with the player model, as its bets are kept in ``rule_bets``.
FIRST_RULE = "first-players"
#: Totals model B with the player model, as its calls are kept in ``totals_b_calls``.
TOTALS_RULE = "paper-1pt-players"
#: Following DraftKings with the player model, as its calls are kept in ``totals_b_calls``.
SPREADS_RULE = "spreads-dk-players"
#: The scan report's sections, and their names in its summary line.
FIRST_HEADING = "## 第一版+球员模型 模拟盘（只记录，不建议下注）"
FIRST_NAME = "第一版+球员模型"
SPREADS_HEADING = "## 让分模拟盘：跟 DraftKings+球员模型（只记录，不建议下注）"
SPREADS_NAME = "让分跟 DK+球员模型"
TOTALS_HEADING = "## 总分新模型+球员模型 模拟盘（只记录，不建议下注）"
TOTALS_NAME = "总分新模型+球员模型"
#: The review's sections.
FIRST_REVIEW_HEADING = "## 第一版+球员模型 模拟盘的成绩（只记录，不建议下注）"
SPREADS_REVIEW_HEADING = "## 让分模拟盘（跟 DraftKings+球员模型）的成绩（只记录，不建议下注）"
TOTALS_REVIEW_HEADING = "## 总分新模型+球员模型 模拟盘的成绩（只记录，不建议下注）"

_WHY = (
    f"开发数据里，模型和 Polymarket 早盘的差距到开赛时平均被市场补上：净胜分约 {PULL:.0%}，"
    f"总分约 {PULL_TOTAL:.0%}；模型本身猜赛果不如收盘线准，所以只挪这么多。"
)
FIRST_RULE_TEXT = (
    "规则（第一版+球员模型）：和第一版一样定价、下注、搁置，只是博彩公司盘口和 Polymarket 主盘两个基准"
    f"先往球员模型挪：主队净胜分挪 {PULL:.0%}，总分挪 {PULL_TOTAL:.0%}（单队得分跟着两者变）。"
    + _WHY
)
TOTALS_INTRO = (
    "**这是模拟盘，不是下注建议。** 和“总分新模型”并行记的版本：走势模型多一个输入，"
    "球员模型的总分（按球员的进攻、防守评分和今晚的分钟算），和原版一样每月用之前的比赛重新拟合。"
)
TOTALS_RULE_TEXT = (
    "规则（总分新模型+球员模型）：和总分新模型一样，每场比赛只在开赛前 36 到 1 小时之间、第一次从真实盘口"
    "读得出 Polymarket 总分主盘的那次扫描判断一次；走势模型（多了球员模型总分这个输入）预计收盘总分比 "
    "Polymarket 高（或低）1 分以上，就在价格 0.30 到 0.70 的线里挑优势最大的一条模拟买大（或小），"
    "按卖价记成交，扣掉手续费后还要留 1 个百分点的优势，金额是八分之一凯利、最多本金的 1%。"
    "球员模型算不出的比赛不记。"
)
SPREADS_INTRO = (
    "**这是模拟盘，不是下注建议，也没有被证明有用。** 和“让分跟 DraftKings”并行记的版本："
    f"跟的线是 DraftKings 的主队净胜分往球员模型挪 {PULL:.0%} 之后的线（表里叫“DK+球员模型”），"
    "看加入球员模型前后成绩有没有差别。"
)
SPREADS_RULE_TEXT = (
    "规则（让分跟 DK+球员模型）：每场比赛只记一次：开赛前 36 到 1 小时之间，第一次有扫描发现 Polymarket 的"
    "让分主盘（只认买卖价差 4 美分以内的报价）和“DK+球员模型”的线差 1 分以上，就站到这条线那边："
    "在价格 0.30 到 0.70 的让分线里，按这条线挑优势最大的一条，按订单簿上的卖价记成交，"
    "扣掉手续费后还要留 1 个百分点的优势，金额是八分之一凯利、最多本金的 1%。"
    "有关键球员出战未定、或球员模型算不出时不记。" + _WHY
)
#: How the tables name the line this version of following DraftKings follows.
SPREADS_TARGET = "DK+球员模型"


def pulled(
    model: ScoreModel,
    margin: float,
    total: float | None = None,
    *,
    pull: float = PULL,
    pull_total: float = PULL_TOTAL,
) -> ScoreModel:
    """``model`` with its home margin moved ``pull`` of the way to ``margin``.

    With ``total``, its total moves ``pull_total`` of the way there too;
    without, the total stays where it was. A score model's means are
    regulation's, so ``total`` must be too.
    """
    move = pull * (margin - (model.mu_home - model.mu_away))
    more = 0.0 if total is None else pull_total * (total - (model.mu_home + model.mu_away))
    return replace(
        model,
        mu_home=model.mu_home + (more + move) / 2.0,
        mu_away=model.mu_away + (more - move) / 2.0,
    )


def first_version(
    result: Scan,
    markets: Sequence[Market],
    books: Mapping[str, OrderBook],
    margins: Mapping[str, float],
    settings: Settings,
    *,
    totals: Mapping[str, float] | None = None,
    simulations: int = 200_000,
) -> Scan:
    """The scan's first version again, both anchors moved toward the player model.

    ``margins`` (and ``totals``) are the player model's home margin (and
    regulation total, overtime left out as the anchors' expected scores leave
    it) by game slug; games without a margin, and games the first version could
    not anchor, are left out. A game without a total keeps its anchors' totals.
    """
    by_game: dict[str, list[Market]] = {}
    for market in markets:
        by_game.setdefault(market.game.slug, []).append(market)
    games: list[GameScan] = []
    for scanned in result.games:
        margin = margins.get(scanned.game.slug)
        if scanned.model is None or margin is None:
            continue
        total = None if totals is None else totals.get(scanned.game.slug)
        model = pulled(scanned.model, margin, total)
        market_model = (
            pulled(scanned.market_model, margin, total)
            if scanned.market_model is not None
            else None
        )
        anchors = [model] if market_model is None else [model, market_model]
        views = [simulate(anchor, n=simulations, seed=0) for anchor in anchors]
        moved = replace(scanned, model=model, market_model=market_model)
        games.append(price_game(moved, views, by_game.get(scanned.game.slug, []), books, settings))
    return Scan(taken_at=result.taken_at, games=games)


# --- the scan report --------------------------------------------------------------------


def _zh(code: str) -> str:
    return BY_CODE[code].zh if code in BY_CODE else code.upper()


def _margin(scanned: GameScan, margin: float) -> str:
    """A home margin as a handicap on the favourite: "森林狼 -5.5"."""
    game = scanned.game
    if abs(margin) < 0.05:
        return "平手"
    if margin >= 0:
        return f"{_zh(game.home)} {-margin:+.1f}"
    return f"{_zh(game.away)} {margin:+.1f}"


def _bets(scan: Scan) -> list[Recommendation]:
    return sorted(scan.bets, key=lambda rec: -(rec.edge or 0.0))


def first_markdown(
    variant: Scan,
    original: Scan,
    margins: Mapping[str, float],
    tz: tzinfo,
    *,
    totals: Mapping[str, float] | None = None,
    problem: str | None = None,
) -> str:
    """The scan report's section on the first version with the player model."""
    out = [
        FIRST_HEADING,
        "",
        "**这是模拟盘，不是下注建议。** 和第一版并行记的版本，只差在两个基准先往球员模型挪一点；"
        "每一笔按订单簿上的卖价记成交，开赛后记输赢，成绩见每周复盘。",
        "",
    ]
    if problem is not None:
        out += [f"球员模型这次没算成，这一版没有定价：{problem}", ""]
    names = {g.game.slug: matchup(g.game.away, g.game.home) for g in original.games}
    first = {rec.quote.token_id for rec in original.bets}
    bets = _bets(variant)
    if bets:
        out += [
            "| 比赛 | 模拟买入 | 公平概率 | 最终概率 | 每份成本 | 优势 | 模拟金额 | 第一版 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for rec in bets:
            out.append(
                f"| {names.get(rec.quote.game, rec.quote.game)} | {rec.quote.label} "
                f"| {rec.model_prob:.1%} | {(rec.final_prob or 0.0):.1%} "
                f"| {(rec.cost_per_share or 0.0):.4f} | {(rec.edge or 0.0) * 100:+.1f} 点 "
                f"| ${rec.stake:.2f} | {'也买了' if rec.quote.token_id in first else '没买'} |"
            )
        out.append("")
    elif problem is None:
        out += ["这次没有新的模拟下注。", ""]
    mine = {rec.quote.token_id for rec in variant.bets}
    only_first = [rec for rec in _bets(original) if rec.quote.token_id not in mine]
    if only_first and problem is None:
        out.append(
            "第一版这次记了、这一版没记的："
            + "；".join(
                f"{names.get(r.quote.game, r.quote.game)} {r.quote.label}" for r in only_first
            )
            + "。"
        )
        out.append("")
    moved = [g for g in variant.games if g.model is not None]
    if moved:
        out += [
            "| 开赛 | 比赛 | 让分：博彩公司 → 挪后 | 球员模型 | 总分：博彩公司 → 挪后 | 球员模型 |",
            "|---|---|---|---|---|---|",
        ]
        by_slug = {g.game.slug: g for g in original.games}
        for g in sorted(moved, key=lambda g: (g.start or variant.taken_at, g.game.slug)):
            before = by_slug[g.game.slug].model
            assert before is not None and g.model is not None
            when = g.start.astimezone(tz).strftime("%m-%d %H:%M") if g.start else ""
            total = None if totals is None else totals.get(g.game.slug)
            out.append(
                f"| {when} | {names[g.game.slug]} "
                f"| {_margin(g, before.mu_home - before.mu_away)} → "
                f"{_margin(g, g.model.mu_home - g.model.mu_away)} "
                f"| {_margin(g, margins[g.game.slug])} "
                f"| {before.mu_home + before.mu_away:.1f} → {g.model.mu_home + g.model.mu_away:.1f} "
                f"| {'—' if total is None else f'{total:.1f}'} |"
            )
        out += [
            "",
            "（按常规时间预期得分算；Polymarket 那个基准挪的比例一样。球员模型的总分没有对着市场校准，"
            "这一版只用它离盘口多远。）",
            "",
        ]
    unpriced = sum(1 for g in original.games if g.model is not None and g.game.slug not in margins)
    if unpriced and problem is None:
        out += [f"有 {unpriced} 场球员模型这次算不出，这一版没定价。", ""]
    out.append(FIRST_RULE_TEXT)
    return "\n".join(out)


def totals_markdown(
    calls: Sequence[Any],
    skipped: Sequence[Any],
    earlier: Mapping[str, Mapping[str, object]],
    books: Mapping[str, OrderBook],
    now: datetime,
    tz: tzinfo,
    *,
    problem: str | None = None,
) -> str:
    """The scan report's section on totals model B with the player model."""
    from .livetotals import markdown

    return markdown(
        calls,
        skipped,
        earlier,
        books,
        now,
        tz,
        problem=problem,
        heading=TOTALS_HEADING,
        intro=TOTALS_INTRO,
        rule=TOTALS_RULE_TEXT,
    )


def spreads_markdown(
    calls: Sequence[Any],
    unclaimed: Any,
    earlier: Mapping[str, Mapping[str, object]],
    books: Mapping[str, OrderBook],
    now: datetime,
    tz: tzinfo,
    *,
    problem: str | None = None,
) -> str:
    """The scan report's section on following DraftKings with the player model."""
    from .livespreads import markdown

    return markdown(
        calls,
        unclaimed,
        earlier,
        books,
        now,
        tz,
        problem=problem,
        heading=SPREADS_HEADING,
        intro=SPREADS_INTRO,
        rule=SPREADS_RULE_TEXT,
        target=SPREADS_TARGET,
    )


# --- the review -------------------------------------------------------------------------


def first_results_markdown(store: Any, tz: tzinfo, since: datetime | None = None) -> str:
    """The review's section on the first version with the player model: its bets, settled."""
    from .report import _bet_rows, _bets_summary, _table
    from .review import _Closing, _finals, _settle

    logged = [bet for bet in store.rule_bets(FIRST_RULE) if since is None or bet.taken_at >= since]
    out = [FIRST_REVIEW_HEADING, ""]
    if not logged:
        out.append("还没有模拟下注。")
        return "\n".join(out)
    final, closing = _finals(store), _Closing(store)
    taken = _settle(store, [bet for bet in logged if bet.held is None], final, closing)
    held = _settle(store, [bet for bet in logged if bet.held is not None], final, closing)
    header = [
        "记录时间", "比赛", "盘口", "买入均价", "每份成本", "金额",
        "收盘价", "收盘价 − 成本", "赛果", "盈亏（美元）",
    ]  # fmt: skip
    if taken:
        out += _table(header, _bet_rows(taken, tz, held=False))
        out += ["", "同一个结果被多次选中只算第一次。" + _bets_summary(taken)]
    else:
        out.append("还没有模拟下注。")
    if held:
        out += ["", "搁置的（有关键球员出战未定，或读不出 Polymarket 主盘）：", ""]
        out += _table([*header, "搁置原因"], _bet_rows(held, tz, held=True))
        out += ["", _bets_summary(held)]
    return "\n".join(out)


def totals_results_markdown(store: Any, tz: tzinfo) -> str | None:
    """The review's section on totals model B with the player model; None before any call."""
    from .livetotals import call_results, results_markdown

    calls = store.totals_b_calls(TOTALS_RULE)
    if not calls:
        return None
    return results_markdown(
        call_results(calls, store.games()), len(calls), tz, heading=TOTALS_REVIEW_HEADING
    )


def spreads_results_markdown(store: Any, tz: tzinfo) -> str | None:
    """The review's section on following DraftKings with the player model; None before any call."""
    from .livespreads import results_markdown

    calls = store.totals_b_calls(SPREADS_RULE)
    if not calls:
        return None
    return results_markdown(store, calls, tz, heading=SPREADS_REVIEW_HEADING)


def record(store: Any, variant: Scan) -> None:
    """Keep the first version with the player model's bets, and those it held, as the first version's."""
    for game in variant.games:
        store.record_rule_bets(
            FIRST_RULE,
            [rec for rec in game.recommendations if rec.action == "bet"],
            variant.taken_at,
        )
        store.record_rule_bets(FIRST_RULE, game.held, variant.taken_at, held=game.held_reason)


def games_with(views: Iterable[tuple[str, Any]]) -> dict[str, float]:
    """The player model's home margin by game slug, from (slug, view) pairs."""
    return {slug: float(view.margin) for slug, view in views}


# --- the registered comparison (docs/preregistration/with-players.md) --------------------

#: Fewest settled paper bets, both rules of a pair together, that a pair is judged on.
MIN_SETTLED = 30
#: The pairs, as the comparison names them: (name, the original's rule, the version's rule).
PAIRS = (
    ("第一版", "bets", FIRST_RULE),
    ("总分新模型", "paper-1pt", TOTALS_RULE),
    ("让分跟 DraftKings", "spreads-dk-1pt", SPREADS_RULE),
)


@dataclass(frozen=True)
class Side:
    """One rule's paper bets in the comparison: those in the window that count."""

    bets: int
    settled: int  # games final
    staked: float  # of the settled bets
    profit: float
    profit_error: float  # of the profit per dollar, bets of one US game day counted together
    priced: int  # bets with a closing price
    edge: float  # closing price less the cost per share, averaged weighting each bet by its stake
    edge_error: float  # ... its standard error, bets of one day counted together
    #: The closing-price edge in dollars (shares times the edge per share), by US game day.
    by_day: dict[date, float]

    @property
    def per_dollar(self) -> float:
        return self.profit / self.staked if self.staked > 0 else float("nan")


def _ratio_error(rows: Sequence[tuple[date, float, float]], mean: float) -> float:
    """The day-clustered standard error of a ratio of sums: rows of (day, numerator, weight)."""
    weight = sum(w for _, _, w in rows)
    by_day: dict[date, float] = {}
    for day, value, w in rows:
        by_day[day] = by_day.get(day, 0.0) + value - mean * w
    g = len(by_day)
    if g < 2 or weight <= 0:
        return float("nan")
    return math.sqrt(sum(v * v for v in by_day.values()) / weight**2 * g / (g - 1))


def side(settled: Sequence[Any]) -> Side:
    """A rule's settled paper bets (``review.SettledBet``, already cut to the window)."""
    from .recordtest import us_day

    final = [s for s in settled if s.profit is not None]
    staked = sum(s.bet.stake for s in final)
    profit = sum(s.profit for s in final)
    profit_rows = [(us_day(s.start), s.profit, s.bet.stake) for s in final]
    per_dollar = profit / staked if staked > 0 else float("nan")
    priced = [s for s in settled if s.beat_close is not None]
    weight = sum(s.bet.stake for s in priced)
    edge_rows = [(us_day(s.start), s.beat_close * s.bet.stake, s.bet.stake) for s in priced]
    edge = sum(v for _, v, _ in edge_rows) / weight if weight > 0 else float("nan")
    by_day: dict[date, float] = {}
    for s in priced:
        day = us_day(s.start)
        by_day[day] = by_day.get(day, 0.0) + s.bet.shares * s.beat_close
    return Side(
        bets=len(settled),
        settled=len(final),
        staked=staked,
        profit=profit,
        profit_error=_ratio_error(profit_rows, per_dollar) if final else float("nan"),
        priced=len(priced),
        edge=edge,
        edge_error=_ratio_error(edge_rows, edge) if priced else float("nan"),
        by_day=by_day,
    )


@dataclass(frozen=True)
class Pair:
    """A rule and its version with the player model, on the same window."""

    name: str
    original: Side
    version: Side
    days: int  # US game days on which either side has a bet with a closing price
    difference: float  # mean over those days of the version's edge in dollars less the original's
    error: float  # its standard error, days counted as independent
    #: Bets on games only one side bet on: (how many, their stake-weighted edge per share).
    only_original: tuple[int, float]
    only_version: tuple[int, float]

    @property
    def t(self) -> float:
        return self.difference / self.error if self.error > 0 else float("nan")

    @property
    def enough(self) -> bool:
        return self.original.settled + self.version.settled >= MIN_SETTLED

    @property
    def better(self) -> bool:
        """The version's edge is higher and the daily differences clear the bar."""
        from .recordtest import MIN_T

        return (
            self.enough
            and self.version.edge > self.original.edge
            and not math.isnan(self.t)
            and self.t >= MIN_T
        )


def _only(mine: Sequence[Any], theirs: Sequence[Any]) -> tuple[int, float]:
    games = {s.bet.game for s in theirs}
    alone = [s for s in mine if s.bet.game not in games and s.beat_close is not None]
    weight = sum(s.bet.stake for s in alone)
    edge = sum(s.beat_close * s.bet.stake for s in alone) / weight if weight > 0 else float("nan")
    return len(alone), edge


def pair(name: str, original: Sequence[Any], version: Sequence[Any]) -> Pair:
    """Compare two rules' settled paper bets (``review.SettledBet``, cut to the window)."""
    a, b = side(original), side(version)
    days = sorted(set(a.by_day) | set(b.by_day))
    differences = [b.by_day.get(day, 0.0) - a.by_day.get(day, 0.0) for day in days]
    mean = sum(differences) / len(differences) if differences else float("nan")
    error = float("nan")
    if len(differences) >= 2:
        spread = sum((d - mean) ** 2 for d in differences) / (len(differences) - 1)
        error = math.sqrt(spread / len(differences))
    return Pair(
        name, a, b, len(days), mean, error, _only(original, version), _only(version, original)
    )


def counted(bets: Sequence[Any], modelled: set[tuple[str, datetime]]) -> list[Any]:
    """The logged bets (``store.LoggedBet``) a comparison counts, before settling.

    Only bets made at a scan where the player model worked out their game
    (``modelled``: game slug and scan time, from ``player_margins``): the
    version never judged the others, so the original's do not count either.
    """
    return [bet for bet in bets if (bet.game, bet.taken_at) in modelled]


def in_window(settled: Sequence[Any], first: date, last: date) -> list[Any]:
    """The settled bets (``review.SettledBet``) on games of the window's US game days."""
    from .recordtest import us_day

    return [s for s in settled if s.start is not None and first <= us_day(s.start) <= last]


def moves(
    original: Mapping[str, Mapping[str, Any]],
    version: Mapping[str, Mapping[str, Any]],
    games: Sequence[Any],
    first: date,
    last: date,
) -> tuple[int, float, float]:
    """The totals pair's movement models against the sportsbook's closing totals.

    On the games both judged in the window with a closing total: how many,
    and the correlation of each model's predicted move with the move that
    followed (closing total less Polymarket's at the call).
    """
    from .livetotals import espn_game
    from .recordtest import us_day

    rows = []
    for slug, call in original.items():
        other = version.get(slug)
        if other is None:
            continue
        start = datetime.fromisoformat(str(call["start"]))
        if not first <= us_day(start) <= last:
            continue
        game = espn_game(slug, start, games)
        if game is None or game.line is None or game.line.total is None:
            continue
        close = float(game.line.total)
        rows.append(
            (
                float(call["move"]),
                close - float(call["polymarket"]),
                float(other["move"]),
                close - float(other["polymarket"]),
            )
        )
    if len(rows) < 3:
        return len(rows), float("nan"), float("nan")

    def corr(x: Sequence[float], y: Sequence[float]) -> float:
        if np.std(x) == 0 or np.std(y) == 0:
            return float("nan")
        return float(np.corrcoef(x, y)[0, 1])

    a, a_move, b, b_move = (list(column) for column in zip(*rows))
    return len(rows), corr(a, a_move), corr(b, b_move)


def _per(value: float, error: float, digits: int = 3) -> str:
    if math.isnan(value):
        return "—"
    if math.isnan(error):
        return f"{value:+.{digits}f}"
    return f"{value:+.{digits}f} ± {error:.{digits}f}"


def comparison_markdown(
    main: Any,
    main_games: int,
    pairs: Sequence[Pair],
    totals_moves: tuple[int, float, float],
    first: date,
    last: date,
) -> str:
    """The registered comparison as it stands: the player model's main test, then each pair.

    ``main`` is the main test's slope (``recordtest.Slope`` or None) and
    ``main_games`` how many recorded games have Polymarket's close.
    """
    from .recordtest import MIN_PLAYER_GAMES, MIN_T

    out = [
        "# 球员模型并进之前的规则：事先登记的成对比较",
        "",
        f"比赛日 {first} 到 {last}（美国日期），按 `docs/preregistration/with-players.md`："
        "球员模型的主检验过了，才比每一对；全部是模拟盘，不是下注建议。",
        "",
    ]
    if main is None:
        verdict = "数据不够，算不出"
    else:
        verdict = (
            f"斜率 {main.slope:+.3f} ± {main.error:.3f}，t = {main.t:+.2f}（要 ≥ {MIN_T}），"
            f"{main.games} 场、{main.days} 个比赛日"
        )
    if main_games < MIN_PLAYER_GAMES:
        state = "postponed"
        out.append(
            f"球员模型的主检验：{verdict}。有收盘的比赛不到 {MIN_PLAYER_GAMES} 场，按登记延到常规赛"
            "结束再判，这里也一起延后；下面的数只作记录，不判替换。"
        )
    elif main is not None and main.t >= MIN_T:
        state = "passed"
        out.append(f"球员模型的主检验：{verdict}。**通过**，下面逐对判。")
    else:
        state = "failed"
        out.append(
            f"球员模型的主检验：{verdict}。**没过**：三个并行版本按登记停掉，原规则照常；"
            "下面的数只作记录，不判替换。"
        )
    out += [
        "",
        "| 一对 | 规则 | 下注 | 已结算 | 投入（美元） | 盈亏（美元） | 每投 1 美元 | 有收盘价 "
        "| 收盘价优势（每份） |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for p in pairs:
        for label, s in (("原规则", p.original), ("+球员模型", p.version)):
            out.append(
                f"| {p.name} | {label} | {s.bets} | {s.settled} | {s.staked:.2f} "
                f"| {s.profit:+.2f} | {_per(s.per_dollar, s.profit_error)} | {s.priced} "
                f"| {_per(s.edge, s.edge_error)} |"
            )
    out += [
        "",
        "| 一对 | 比赛日 | 逐日差（美元，并行版本 − 原规则） | t（要 ≥ 2.33） | 结论 |",
        "|---|---|---|---|---|",
    ]
    for p in pairs:
        if state != "passed":
            verdict = "不判（主检验没过）" if state == "failed" else "不判（延后）"
        elif not p.enough:
            verdict = f"样本不够，下不了结论（两边已结算 {p.original.settled + p.version.settled} 笔，要 {MIN_SETTLED}）"
        elif p.better:
            verdict = "并行版本更好：问 Ak 要不要用它替换原规则（仍是模拟盘）"
        else:
            verdict = "没有更好：两边接着记到常规赛结束（2027-04-12）再按同样标准判一次"
        t = "—" if math.isnan(p.t) else f"{p.t:+.2f}"
        out.append(f"| {p.name} | {p.days} | {_per(p.difference, p.error, 2)} | {t} | {verdict} |")
    n, before, after = totals_moves
    only = "；".join(
        f"{p.name}：原规则 {p.only_original[0]} 笔 {_per(p.only_original[1], float('nan'))}，"
        f"+球员模型 {p.only_version[0]} 笔 {_per(p.only_version[1], float('nan'))}"
        for p in pairs
    )
    out += [
        "",
        "附带（不参与结论）：",
        "",
        f"- 总分新模型那一对，两边都判断过、有收盘总分的 {n} 场：预计走势和收盘总分实际走势的相关系数，"
        f"原规则 {_corr(before)}，+球员模型 {_corr(after)}。",
        f"- 只有一边下注的比赛，各自的收盘价优势（每份）：{only}。",
        "",
        "同一个结果多次选中只算第一次；只算记录那次扫描球员模型算得出这场比赛的下注（算不出的，并行版本"
        "没判断，原规则那边也不算）。收盘价优势是收盘价减每份成本（含手续费），按金额加权；标准误差把同一"
        "美国比赛日的下注算一组。逐日差只算至少一边有带收盘价的下注的比赛日。",
    ]
    return "\n".join(out)


def _corr(value: float) -> str:
    return "—" if math.isnan(value) else f"{value:.3f}"
