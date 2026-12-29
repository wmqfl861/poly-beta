"""Each side's points against Polymarket's team totals (单队大小分): a paper rule for each of three models.

On 2026-12-29 Ak asked for team totals of both sides, with recommendations, from our own
model, from the player model and from the new algorithm ("自建模型，球员模型，和新算法，都要
加上比赛两队的单队大小分的模型，并给推荐"). Until then team totals were read, priced and
settled, and no paper rule bought them.

**A side's points are half the game's total plus or minus half the margin**, overtime
included (:func:`points`). A model's spread, game total and team totals then say one thing,
and nothing is fitted here but the player rule's threshold. The other ways tried on the games
of 2017-18 to 2026-12-06 came no closer to the results (``docs/preregistration/team-totals.md``).

* :data:`OWN`, 自建模型: the fair distribution every line of a game is priced from
  (:mod:`nbapoly.ownmodel`), Polymarket's main lines moved a tenth of the way to the model's
  margin and three tenths of the way to its total.
* :data:`FORM`, 新算法: the same from the new algorithms' numbers (:func:`by_new`): the total
  corrected for what it has been missing lately (:mod:`nbapoly.recentform`), and the margin
  rated from cleaned scores (:mod:`nbapoly.spreadform`), of which it takes 15%.
* :data:`PLAYERS`, 球员模型: the player model's points as they are, with the wider spread of
  the results around them (:func:`nbapoly.playertotals.score_model`). It bets only when they
  are :data:`THRESHOLD` or more from Polymarket's, and only on the model's side of them.

**The rule.** Each side of a game is recorded once under each model, at the first scan from 36
to 1 hours before tip-off at which Polymarket's spread and total can be read (``own-total``'s
reading) and the side has a team total priced 0.30 to 0.70 and quoted within 4 cents.
Polymarket lists team totals on the day of the game, about 11 hours before tip-off, so this is
later than for the other rules. Of the side's lines priced 0.30 to 0.70 the one with the
largest edge over the ask and the fee is bought on paper when that is 1% or more: an eighth of
Kelly, at most 1% of the bankroll a side. All of these are ``own-model.md``'s numbers.

Polymarket's points for a side are read off its spread and total, not off its team totals. The
two agree to a third of a point, and the main lines are the ones with the money in them.

A game's total and its two team totals are priced from the same two numbers: bets on them in
the same direction are one opinion, and their stakes are not to be added up. Record only, not
advice; what the records are used for is in the registration.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, tzinfo
from typing import Any

from . import ownmodel
from .ownmodel import CENTRAL, MIN_EDGE, SEASON_END, W_MARGIN, W_TOTAL, OwnGame
from .orderbook import EPS
from .playertotals import score_model
from .polymarket import Market
from .pricing import evaluate_market
from .recommend import Recommendation, Settings
from .recordtest import LAST_DAY
from .scan import CENTRAL_MAX_SPREAD, GameScan
from .scoredist import ScoreModel, ScoreSample, simulate
from .snapshot import Snapshot
from .spreadform import SHARE as W_NEW_MARGIN
from .spreadform import with_margin

KIND = "team_total"
SIDES = ("away", "home")


@dataclass(frozen=True)
class Model:
    """One of the three models, and what its paper rule is called."""

    rule: str
    name: str  # in the scan's report
    ledger: str  # in the ledger, for both sides together

    def rule_of(self, side: str) -> str:
        """What a side's records are kept under in the scan database's ``totals_b_calls``,
        which has room for one record a rule and game."""
        return f"{self.rule}-{side}"


OWN = Model("own-team-total", "自建模型", "自建模型·单队大小分")
FORM = Model("own-team-total-form", "新算法", "自建模型·单队大小分（新算法）")
PLAYERS = Model("players-team-total-3pt", "球员模型", "球员模型·单队大小分")
#: In the order they are shown. A change to anything a model's points are made of gets its
#: rule a new name.
MODELS = (OWN, FORM, PLAYERS)
#: Every rule the records are kept under, and whose it is.
RULES: dict[str, Model] = {model.rule_of(side): model for model in MODELS for side in SIDES}

#: The player rule's threshold, in points of one side. The results take about a quarter of
#: such a gap, so three points are worth what a share costs over its fair price; and it is
#: the player model's threshold on spreads.
THRESHOLD = 3.0

#: The first day the report's numbers may be worked out: a side's points are the total and
#: the margin that the tests of that day are on.
OPENS = LAST_DAY + timedelta(days=2)
#: The day the records are reported, once.
REPORTED = SEASON_END + timedelta(days=2)
#: The paper bets' t before Ak is asked about money, as for the other rules.
MIN_T = 2.33

NAME = "单队大小分"
HEADING = "## 单队大小分模拟盘（三个模型，只记录，不建议下注）"
REVIEW_HEADING = "## 单队大小分模拟盘的成绩（三个模型，只记录，不建议下注）"
REPORT_HEADING = "## 单队大小分：三个模型的模拟盘"


def points(total: float, margin: float, side: str) -> float:
    """A side's points in a game of ``total`` points that the home side wins by ``margin``."""
    return (total + margin if side == "home" else total - margin) / 2.0


def by_new(priced: OwnGame, total: float, margin: float) -> OwnGame:
    """The game by the new algorithms: ``total`` corrected for the recent misses
    (:func:`nbapoly.recentform.corrected`) and the ``margin`` of
    :class:`nbapoly.spreadform.Margins`, each moved toward Polymarket as in its own rule.
    Polymarket's main lines stay where they were read."""
    assert priced.polymarket_total is not None
    corrected = replace(priced.own, total=total)
    return with_margin(
        OwnGame(corrected, priced.margin_gap, priced.polymarket_total - total), margin
    )


def distribution(model: Model, reading: OwnGame) -> ScoreModel:
    """The scores a model prices a game's team totals from."""
    return score_model(reading.own) if model is PLAYERS else ownmodel.fair_model(reading)


@dataclass(frozen=True)
class SideCall:
    """What a model's rule said of one side's points, at the scan that recorded it."""

    by: Model
    side: str  # "home" or "away"
    game: Any  # nbapoly.polymarket.Game
    start: datetime
    taken_at: datetime
    polymarket: float  # the side's points by Polymarket's spread and total, overtime included
    model: float  # by the model, not moved toward Polymarket
    fair: float  # what the lines were priced from: moved toward it, or as they are (PLAYERS)
    bet: Recommendation | None
    note: str
    b2b: float = 0.0

    @property
    def rule(self) -> str:
        return self.by.rule_of(self.side)

    @property
    def move(self) -> float:
        """Points from Polymarket's to the model's."""
        return self.model - self.polymarket

    @property
    def team(self) -> str:
        return self.game.home if self.side == "home" else self.game.away


def lines_of(markets: Iterable[Market]) -> dict[tuple[str, str], list[Market]]:
    """The team totals listed, by game slug and side."""
    out: dict[tuple[str, str], list[Market]] = {}
    for market in markets:
        if market.kind == KIND and market.outcomes[0].team is not None:
            out.setdefault((market.game.slug, market.outcomes[0].team), []).append(market)
    return out


def _central(book: Any) -> bool:
    return book is not None and book.mid is not None and CENTRAL[0] <= book.mid <= CENTRAL[1]


def quoted(markets: Iterable[Market], books: Mapping[str, Any]) -> bool:
    """Whether one of a side's lines priced 0.30 to 0.70 can be bought and is quoted within 4 cents."""
    return any(
        market.accepting_orders
        and _central(book := books.get(outcome.token_id))
        and book.spread is not None
        and book.spread <= CENTRAL_MAX_SPREAD + EPS
        for market in markets
        for outcome in market.outcomes
    )


def _choose(
    model: Model,
    sample: ScoreSample,
    markets: Iterable[Market],
    books: Mapping[str, Any],
    judged: Settings,
    move: float,
) -> tuple[Recommendation | None, str]:
    """The line of a side that a rule buys, or None and why."""
    sides = ("over", "under")
    if model is PLAYERS:
        if abs(move) < THRESHOLD:
            return None, f"模型和 Polymarket 差 {move:+.1f} 分，不到 {THRESHOLD:.0f} 分"
        sides = ("over",) if move > 0 else ("under",)
    options = [
        rec
        for market in markets
        for outcome, rec in zip(market.outcomes, evaluate_market(sample, market, books, judged))
        if outcome.direction in sides and _central(books.get(outcome.token_id))
    ]
    bets = [rec for rec in options if rec.action == "bet"]
    if bets:
        bet = max(bets, key=lambda rec: rec.edge or 0.0)
        return bet, bet.quote.label
    if not options:
        return None, "这一边没有价格在 0.30 到 0.70 之间的线"
    nearest = max(options, key=lambda rec: rec.raw_edge if rec.raw_edge is not None else -1.0)
    return None, f"{nearest.quote.label}：{'；'.join(nearest.reasons)}"


def make_calls(
    model: Model,
    games: Iterable[GameScan],
    readings: Mapping[str, OwnGame],
    snapshot: Snapshot,
    called: Mapping[str, Collection[str]],
    *,
    bankroll: float,
    simulations: int = 200_000,
) -> list[SideCall]:
    """Record every side in the window, not recorded before, whose lines can be read and bought.

    ``games`` are the own model's scan of ``snapshot`` (:func:`nbapoly.ownmodel.scan_own`),
    ``readings`` how ``model`` has each of them, by Polymarket game slug; ``called`` gives the
    games recorded before by rule. The other sides wait for a later scan.
    """
    now, judged = snapshot.taken_at, ownmodel.settings(bankroll)
    lines = lines_of(snapshot.markets)
    calls: list[SideCall] = []
    for scanned in sorted(games, key=lambda g: (g.start or now, g.game.slug)):
        slug, reading = scanned.game.slug, readings.get(scanned.game.slug)
        if scanned.start is None or not ownmodel.in_window(scanned.start, now):
            continue
        if reading is None or not reading.readable:
            continue
        ready = [
            side
            for side in SIDES
            if slug not in called.get(model.rule_of(side), ())
            and quoted(lines.get((slug, side), ()), snapshot.books)
        ]
        if not ready:
            continue
        market_total, market_margin = reading.polymarket_total, reading.polymarket_margin
        assert market_total is not None and market_margin is not None
        # The draws of ownmodel.scan_own, so that the own model's prices are that scan's.
        sample = simulate(distribution(model, reading), n=simulations, seed=0)
        for side in ready:
            polymarket = points(market_total, market_margin, side)
            ours = points(reading.own.total, reading.own.margin, side)
            fair = ours
            if model is not PLAYERS:
                fair = points(reading.fair_total, reading.fair_margin, side)
            bet, note = _choose(
                model, sample, lines[slug, side], snapshot.books, judged, ours - polymarket
            )
            calls.append(
                SideCall(
                    model,
                    side,
                    scanned.game,
                    scanned.start,
                    now,
                    polymarket,
                    ours,
                    fair,
                    bet,
                    note,
                    reading.own.b2b,
                )
            )
    return calls


# --- the reports ------------------------------------------------------------------------


def _score(reading: OwnGame | None, model: Model | None) -> str:
    """A game as a model has it, "away–home"; Polymarket's own reading without a model."""
    if reading is None:
        return "—"
    if model is PLAYERS:
        total, margin = reading.own.total, reading.own.margin
    elif not reading.readable:
        return "—"
    elif model is None:
        assert reading.polymarket_total is not None and reading.polymarket_margin is not None
        total, margin = reading.polymarket_total, reading.polymarket_margin
    else:
        total, margin = reading.fair_total, reading.fair_margin
    return "–".join(f"{points(total, margin, side):.1f}" for side in SIDES)


def _state(slug: str, new: Collection[str], done: Collection[str], listed: Collection[str]) -> str:
    if slug in new:
        return "这次记了"
    if slug in done:
        return "已记过"
    return "等报价" if slug in listed else "还没挂出"


RULE_TEXT = (
    "规则：每队得分 =（全场总分 ± 主队净胜分）÷ 2，所以同一个模型的让分、全场大小分和单队大小分说的是同一件事。"
    f"自建模型的公平值是 Polymarket 往模型挪总分差距的 {W_TOTAL:.0%}、净胜分差距的 {W_MARGIN:.0%}；"
    f"新算法用总分新算法的总分和让分新算法的净胜分，分别挪 {W_TOTAL:.0%} 和 {W_NEW_MARGIN:.0%}。"
    "球员模型不收缩，一队的得分和 Polymarket 差 "
    f"{THRESHOLD:.0f} 分以上才跟，高就买大、低就买小。"
    "每个模型每队只记一次：开赛前 36 到 1 小时之间，第一次读得出让分和总分主盘、这队又有价格在 0.30 到 0.70、"
    "买卖价差 4 美分以内的单队盘口的那次扫描。在这队价格 0.30 到 0.70 的线里挑扣掉卖价和手续费后优势最大的一条，"
    f"至少 {MIN_EDGE:.0%} 才下，八分之一凯利，每队最多本金的 {ownmodel.MAX_BET:.0%}。"
    "回测没有证明哪个模型能赚钱，看过什么、以后怎么看见 docs/preregistration/team-totals.md。"
)


def markdown(
    games: Iterable[GameScan],
    readings: Mapping[Model, Mapping[str, OwnGame]],
    calls: Sequence[SideCall],
    earlier: Mapping[str, Collection[str]],
    listed: Collection[str],
    tz: tzinfo,
    *,
    problems: Mapping[Model, str] | None = None,
) -> str:
    """The scan report's section: both sides' points in every game of the window, and the new bets.

    ``games`` are the window's, ``readings`` how each model has them by slug, ``earlier`` the
    games recorded before by rule, ``listed`` the games with team totals on Polymarket.
    ``problems`` says why a model recorded nothing at this scan.
    """
    from .ownmodel import _zh

    out = [
        HEADING,
        "",
        "**只记录，不是下注建议。** 三个模型各给每队算一个得分，各记各的模拟盘。同一场的全场大小分和两队的单队大小分，"
        "方向一样的是同一个判断，要跟只选一笔，金额不要相加。",
        "",
    ]
    whose: dict[str, list[str]] = {}
    for model, why in (problems or {}).items():
        whose.setdefault(why, []).append(model.name)
    for why, names in whose.items():
        out += [f"{'、'.join(names)}这次没记：{why}。", ""]
    shown = sorted(games, key=lambda g: (g.start, g.game.slug))
    if not shown:
        return "\n".join([*out, "开赛前 36 小时内没有比赛。", "", RULE_TEXT])
    out += [
        f"| 比赛 | 开赛 | Polymarket | {' | '.join(model.name for model in MODELS)} | 单队盘口 |",
        f"|---|---|---|{'---|' * len(MODELS)}---|",
    ]
    new = {call.game.slug for call in calls}
    done = {slug for slugs in earlier.values() for slug in slugs}
    for scanned in shown:
        slug, game = scanned.game.slug, scanned.game
        cells = [_score(readings.get(model, {}).get(slug), model) for model in MODELS]
        out.append(
            f"| {_zh(game.away)} @ {_zh(game.home)} | {scanned.start.astimezone(tz):%m-%d %H:%M} "
            f"| {_score(scanned.own, None)} | {' | '.join(cells)} "
            f"| {_state(slug, new, done, listed)} |"
        )
    out += [
        "",
        "每格是 客队得分–主队得分（含加时的平均）。自建模型和新算法写的是往 Polymarket 收缩后的公平值，"
        "球员模型是它自己算的，没有收缩。",
        "",
    ]
    if any(_state(g.game.slug, new, done, listed) == "还没挂出" for g in shown):
        out += [
            "Polymarket 在比赛当天才挂出单队大小分，一般是开赛前 8 到 14 小时；还没挂出的等之后的扫描再记。",
            "",
        ]
    bets = [call for call in calls if call.bet is not None]
    if not calls:
        out += ["这次没有新记录的球队。", ""]
    else:
        sides = len({(call.game.slug, call.side) for call in calls})
        out.append(
            f"这次新记录 {len(new)} 场比赛的 {sides} 队，"
            + (f"三个模型合计 {len(bets)} 笔模拟下注：" if bets else "三个模型都没有模拟下注。")
        )
        out.append("")
    if bets:
        out += [
            "| 比赛 | 球队 | 模型 | Polymarket | 模型算 | 公平值 | 模拟买入 | 卖价 | 公平概率 | 金额（美元） |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        ordered = sorted(
            bets, key=lambda c: (c.start, c.game.slug, SIDES.index(c.side), MODELS.index(c.by))
        )
        for call in ordered:
            bet = call.bet
            assert bet is not None
            out.append(
                f"| {_zh(call.game.away)} @ {_zh(call.game.home)} | {_zh(call.team)} | {call.by.name} "
                f"| {call.polymarket:.1f} | {call.model:.1f} "
                f"| {'不收缩' if call.by is PLAYERS else f'{call.fair:.1f}'} | {bet.quote.label} "
                f"| {bet.quote.book.best_ask:.2f} | {bet.final_prob:.3f} | {bet.stake:.2f} |"
            )
        out.append("")
    return "\n".join([*out, RULE_TEXT])


def _calls(store: Any) -> dict[Model, dict[str, dict[str, dict[str, Any]]]]:
    """Every record: by model, side and game slug."""
    return {
        model: {side: store.totals_b_calls(model.rule_of(side)) for side in SIDES}
        for model in MODELS
    }


def results_markdown(store: Any, tz: tzinfo) -> str | None:
    """The review's section on the rules: each bet with its closing price and result."""
    from .report import _bet_rows, _bets_summary, _table
    from .review import _Closing, _finals, _settle

    found = _calls(store)
    if not any(calls for sides in found.values() for calls in sides.values()):
        return None
    out = [REVIEW_HEADING, ""]
    final, closing = _finals(store), _Closing(store)
    header = [
        "记录时间", "比赛", "盘口", "买入均价", "每份成本", "金额",
        "收盘价", "收盘价 − 成本", "赛果", "盈亏（美元）",
    ]  # fmt: skip
    for model, sides in found.items():
        called = f"{model.name}：记录了 {sum(map(len, sides.values()))} 队次"
        logged = sorted(
            (bet for calls in sides.values() for bet in ownmodel.logged_bets(calls, KIND)),
            key=lambda bet: (bet.taken_at, bet.game, bet.label),
        )
        if not logged:
            out += [f"{called}，还没有模拟下注。", ""]
            continue
        settled = _settle(store, logged, final, closing)
        out += [f"**{model.name}**", ""]
        out += _table(header, _bet_rows(settled, tz, held=False))
        out += ["", f"{called}，其中 {len(logged)} 队次记了模拟下注。" + _bets_summary(settled), ""]
    return "\n".join(out).rstrip("\n")


def report_markdown(store: Any, now: datetime) -> str | None:
    """The registered report (docs/preregistration/team-totals.md) as it stands at ``now``;
    None while there is no record. Before :data:`OPENS` it says only that it is too early."""
    from .ledger import lines
    from .recordtest import paper_result, us_day

    records = [
        line
        for line in lines(store)
        if line.rule in RULES and line.start is not None and us_day(line.start) <= SEASON_END
    ]
    if not records:
        return None
    out = [REPORT_HEADING, ""]
    if us_day(now) < OPENS:
        out.append(
            f"{OPENS} 之前不算。一队的得分就是全场总分和净胜分各取一半，而这两样登记的检验那天才判，提前算这里等于偷看它们。"
        )
        return "\n".join(out)
    first = min(us_day(line.start) for line in records)
    out += [
        f"比赛日 {first} 到 {SEASON_END}（美国日期）。只报告，不另判模型准不准：总分和净胜分准不准，"
        f"以 `own-model.md`、`players-total.md`、`players.md` 和 `own-total-form.md` 的检验为准。{REPORTED} 报告一次。",
        "",
        f"| 模型 | 记录（队次） | 模拟下注 | 已结算 | 投入 | 盈亏（美元） | 每投 1 美元 | t（问 Ak 要 ≥ {MIN_T}） "
        "| 收盘价 − 每份成本 | 模型离赛果 | Polymarket 离赛果 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for model in MODELS:
        mine = [line for line in records if RULES[line.rule] is model]
        settled = [line.settled for line in mine if line.settled is not None]
        result = paper_result(settled, first, SEASON_END)
        beat = ownmodel._beat_close(settled)
        per_dollar = t = "—"
        if result.settled:
            per_dollar = f"{result.per_dollar:+.3f}{ownmodel._error(result.error)}"
            t = "—" if math.isnan(result.t) else f"{result.t:+.2f}"
        closed = "—"
        if beat is not None:
            count, mean, error = beat
            closed = f"{100 * mean:+.1f}{ownmodel._error(100 * error, 1)} 点（{count} 笔）"
        out.append(
            f"| {model.name} | {len(mine)} | {len(settled)} | {result.settled} | {result.staked:.2f} "
            f"| {result.profit:+.2f} | {per_dollar} | {t} | {closed} "
            f"| {_missed(mine, lambda line: line.model)} "
            f"| {_missed(mine, lambda line: line.polymarket)} |"
        )
    out += [
        "",
        "离赛果是每队得分的均方根误差；模型写的是它自己算的得分（自建模型和球员模型的是同一个数），不是收缩后的公平值。",
    ]
    return "\n".join(out)


def _missed(records: Sequence[Any], of: Any) -> str:
    """The root mean square distance of ``of`` a side's record from the points it scored."""
    off = [
        line.score[0 if line.rule.endswith("-home") else 1] - of(line)
        for line in records
        if line.score is not None
    ]
    return f"{math.sqrt(sum(d * d for d in off) / len(off)):.2f} 分" if off else "—"
