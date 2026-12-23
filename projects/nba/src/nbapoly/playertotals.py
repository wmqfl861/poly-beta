"""The player model's own paper rule on game totals (大小球): its total against Polymarket's.

On 2026-12-22 Ak asked for over/under from the player model too
("我现在需要球员模型也建大小球"). Its rule until then, ``players-3pt``
(:mod:`nbapoly.liveplayers`), bets spreads only; its total went to our own
model alone, which moves it 70% of the way to Polymarket's
(:mod:`nbapoly.ownmodel`). Here it bets game totals on that total as it is:

* **Total.** :func:`nbapoly.liveplayers.points`, the number our own model
  starts from: each side's offence against the other side's defence, weighted
  by the minutes, at the league's recent scoring, plus its points after
  regulation. Fitted on results of 2017-18 to 2026-12-06 it needs no scale and
  no rest effect (``docs/results/players-total.md`` in nba-poly), so none is applied.
* **Distribution.** Our own model's, with the wider spread of the results
  around this total (:data:`TEAM_SD`): 19.0 points on a game's total.
* **Rule.** Each game is recorded once, at the first scan from 36 to 1 hours
  before tip-off at which both Polymarket's main lines can be read: the moment
  and the reading of ``own-total``. When the model's total is
  :data:`THRESHOLD` points or more from Polymarket's, the game total on the
  model's side (over when the model has more points) with the largest edge
  over the ask and the fee, priced 0.30 to 0.70, is bought on paper, an eighth
  of Kelly, at most :data:`MAX_BET` of the bankroll. As with every rule here a
  line is left alone when its book is wider than :data:`MAX_SPREAD`, or its
  price further than :data:`MAX_DISAGREEMENT` from the model's chance: a gap
  that wide says the model has missed some news.

``docs/preregistration/players-total.md`` says how the records are checked.
Record only, not advice. Team totals are not bet: there are no past prices to
test a rule on them with.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta, tzinfo
from typing import Any, Iterable, Mapping, Sequence

from .livespreads import best_line
from .ownmodel import Own, in_window
from .recommend import Recommendation, Settings
from .scoredist import ScoreModel
from .teams import BY_CODE

#: A paper bet when the model's total is this many points from Polymarket's.
THRESHOLD = 4.0
#: Edge, in probability, every share bought must leave after the fee.
MIN_EDGE = 0.01
#: The widest book a line is bought from, and the furthest its middle may be from the
#: model's chance (20 points of probability: about 10 of total near even odds).
MAX_SPREAD = 0.04
MAX_DISAGREEMENT = 0.20
#: Paper stakes: this share of the Kelly stake ...
KELLY = 0.125
#: ... and at most this share of the bankroll.
MAX_BET = 0.01
#: Each side's regulation points around the model's: with overtime simulated they give the
#: spread of results around its total at the rule's moment, 19.0 points (our own model's
#: narrower ones are around a total moved toward Polymarket's).
TEAM_SD = 11.5
#: The rule the calls are kept under in the scan database's ``totals_b_calls``.
RULE = "players-total-4pt"
#: The part of the scan report's player model section on totals.
HEADING = "### 大小球（全场总分）"
REVIEW_HEADING = "## 球员模型大小球模拟盘的成绩（只记录，不建议下注）"

_SIDE_ZH = {"over": "大", "under": "小"}


def _zh(code: str) -> str:
    return BY_CODE[code].zh if code in BY_CODE else code.upper()


def side_of(move: float) -> str | None:
    """The side the rule takes when the model's total is ``move`` points above Polymarket's."""
    if move >= THRESHOLD:
        return "over"
    if move <= -THRESHOLD:
        return "under"
    return None


@dataclass(frozen=True)
class TotalCall:
    """What the rule said of one game's total, at the scan that recorded it."""

    game: Any  # nbapoly.polymarket.Game
    start: datetime
    taken_at: datetime
    polymarket: float  # Polymarket's total, overtime included, read off its central lines
    model: float  # the player model's, overtime included
    bet: Recommendation | None
    note: str
    b2b: float = 0.0

    @property
    def move(self) -> float:
        """Points from Polymarket's total to the model's."""
        return self.model - self.polymarket

    @property
    def side(self) -> str | None:
        return side_of(self.move)


def polymarket_total(scanned: Any) -> float | None:
    """Polymarket's total of a scanned game, overtime included; None if its main lines are unread.

    ``scanned`` is the scan's :class:`nbapoly.scan.GameScan`. Priced from our
    own model it is the total ``own-total`` records; anchored on a sportsbook,
    the sportsbook's moved by the gap Polymarket's central lines show.
    """
    if scanned.own is not None:
        return scanned.own.polymarket_total
    if scanned.line is None or scanned.line.total is None or scanned.total_gap is None:
        return None
    return scanned.line.total + scanned.total_gap


def score_model(own: Own) -> ScoreModel:
    """Regulation scores around the player model's margin and total, as far as results fell from them."""
    return replace(own.model, sd_home=TEAM_SD, sd_away=TEAM_SD)


def make_calls(
    games: Iterable[Any],
    markets: Sequence[Any],
    books: Mapping[str, Any],
    owns: Mapping[str, Own],
    now: datetime,
    called: Iterable[str] = (),
    settings: Settings | None = None,
    *,
    simulations: int = 200_000,
) -> tuple[list[TotalCall], int]:
    """Record every game in the window, not recorded before, that the model and Polymarket price.

    ``games`` are the scan's :class:`nbapoly.scan.GameScan`; ``owns`` the
    player model's expectation of each (:class:`nbapoly.ownmodel.Own`) by
    Polymarket game slug. Returns the calls, and how many games in the window
    wait for a later scan (no total from the model, or Polymarket's main lines
    not readable).
    """
    done = set(called)
    totals: dict[str, list[Any]] = {}
    for market in markets:
        if market.kind == "total":
            totals.setdefault(market.game.slug, []).append(market)
    sized = replace(
        settings if settings is not None else Settings(),
        model_weight=1.0,
        min_edge=MIN_EDGE,
        kelly_multiplier=KELLY,
        max_bet_fraction=MAX_BET,
        max_spread=MAX_SPREAD,
        max_disagreement=MAX_DISAGREEMENT,
    )
    calls: list[TotalCall] = []
    waiting = 0
    for scanned in sorted(games, key=lambda g: (g.start or now, g.game.slug)):
        slug = scanned.game.slug
        if slug in done or scanned.start is None or not in_window(scanned.start, now):
            continue
        own, polymarket = owns.get(slug), polymarket_total(scanned)
        if own is None or polymarket is None:
            waiting += 1
            continue
        call = TotalCall(
            scanned.game, scanned.start, now, polymarket, own.total, None, "", b2b=own.b2b
        )
        if call.side is None:
            note = f"模型和 Polymarket 差 {call.move:+.1f} 分，不到 {THRESHOLD:.0f} 分"
            calls.append(replace(call, note=note))
            continue
        priced = replace(scanned, model=score_model(own))
        bet, why = best_line(totals.get(slug, ()), books, priced, call.side, sized, simulations)
        calls.append(replace(call, bet=bet, note=bet.quote.label if bet is not None else why))
    return calls, waiting


# --- the reports ------------------------------------------------------------------------


def _plain(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}"


def _leaning(move: float | None) -> str:
    """Which side the model is on, in words, for the table of every game."""
    if move is None:
        return "—"
    side = side_of(move)
    return f"差不到 {THRESHOLD:.0f} 分" if side is None else _SIDE_ZH[side]


def markdown(
    games: Iterable[Any],
    owns: Mapping[str, Own],
    calls: Sequence[TotalCall],
    earlier: Mapping[str, Mapping[str, Any]],
    tz: tzinfo,
    *,
    waiting: int = 0,
    problem: str | None = None,
) -> str:
    """The scan report's part on totals: every game in the window (``games``), and the new calls."""
    out = [HEADING, ""]
    out.append(
        "模型的总分是两队得分合计（含加时的平均），由每名球员的进攻、防守评分按今晚的分钟加起来，"
        "和自建模型用的是同一个数；自建模型把它往 Polymarket 收缩到 30%，这里按它自己算，不收缩。"
    )
    out.append("")
    if problem is not None:
        return "\n".join(out + [f"这次没算成：{problem}", ""])
    out.append("| 比赛 | 开赛 | 模型：总分 | Polymarket | 模型 − Polymarket | 看大还是看小 |")
    out.append("|---|---|---|---|---|---|")
    for scanned in sorted(games, key=lambda g: (g.start, g.game.slug)):
        own, polymarket = owns.get(scanned.game.slug), polymarket_total(scanned)
        move = None if own is None or polymarket is None else own.total - polymarket
        out.append(
            f"| {_zh(scanned.game.away)} @ {_zh(scanned.game.home)} "
            f"| {scanned.start.astimezone(tz):%m-%d %H:%M} "
            f"| {_plain(None if own is None else own.total)} | {_plain(polymarket)} "
            f"| {'—' if move is None else f'{move:+.1f}'} | {_leaning(move)} |"
        )
    out.append("")
    if calls:
        bets = sum(1 for call in calls if call.bet is not None)
        out += [f"这次新记录 {len(calls)} 场，其中 {bets} 场记了模拟下注：", ""]
        out.append(
            "| 比赛 | 模型 − Polymarket | 模拟买入 | 卖价 | 公平概率 | 金额（美元） | 说明 |"
        )
        out.append("|---|---|---|---|---|---|---|")
        for call in calls:
            bet = call.bet
            ask = None if bet is None else bet.quote.book.best_ask
            out.append(
                f"| {_zh(call.game.away)} @ {_zh(call.game.home)} | {call.move:+.1f} "
                f"| {'—' if bet is None else bet.quote.label} "
                f"| {'—' if ask is None else f'{ask:.2f}'} "
                f"| {'—' if bet is None or bet.final_prob is None else f'{bet.final_prob:.3f}'} "
                f"| {'—' if bet is None else f'{bet.stake:.2f}'} | {call.note} |"
            )
        out.append("")
    else:
        out += ["这次没有新记录的比赛。", ""]
    if waiting:
        out += [
            f"还有 {waiting} 场在窗口里没记录：Polymarket 的让分和总分主盘这次没有都读出来，"
            "或模型算不出总分。",
            "",
        ]
    if earlier:
        out += [f"之前已记录 {len(earlier)} 场（每场只记一次）。", ""]
    out.append(
        "规则：和自建模型的总分同一个时刻，每场只记一次：开赛前 36 到 1 小时之间，第一次能读出 "
        "Polymarket 的让分和总分主盘（只认买卖价差 4 美分以内的报价）、模型也算得出的那次扫描。"
        f"模型的总分和 Polymarket 差 {THRESHOLD:.0f} 分以上，高就买大、低就买小：在价格 0.30 到 0.70 "
        "的全场大小分线里，按模型挑优势最大的一条，按订单簿上的卖价记成交，扣掉手续费后还要留 "
        f"{MIN_EDGE * 100:.0f} 个百分点的优势，金额是八分之一凯利、最多本金的 {MAX_BET:.0%}；"
        f"模型的概率和中间价差 {MAX_DISAGREEMENT * 100:.0f} 个百分点以上的线不买，多半是模型漏了消息。"
        "用 2025-10-21 到 2026-12-06 的比赛回测（392 笔），每投 1 美元 +1.3%，标准误差 5 个百分点，"
        "等于不赚不赔；事先登记的检验见 docs/preregistration/players-total.md。"
    )
    return "\n".join(out)


def results_markdown(store: Any, tz: tzinfo) -> str | None:
    """The review's section on the rule: each bet with its closing price and result."""
    from .ownmodel import logged_bets
    from .report import _bet_rows, _bets_summary, _table
    from .review import _Closing, _finals, _settle

    calls = store.totals_b_calls(RULE)
    if not calls:
        return None
    out = [REVIEW_HEADING, ""]
    logged = logged_bets(calls, "total")
    called = f"记录了 {len(calls)} 场比赛"
    if not logged:
        return "\n".join(out + [f"{called}，还没有模拟下注。"])
    settled = _settle(store, logged, _finals(store), _Closing(store))
    header = [
        "记录时间", "比赛", "盘口", "买入均价", "每份成本", "金额",
        "收盘价", "收盘价 − 成本", "赛果", "盈亏（美元）",
    ]  # fmt: skip
    out += _table(header, _bet_rows(settled, tz, held=False))
    out += [
        "",
        f"{called}，其中 {len(logged)} 场模型和 Polymarket 差 {THRESHOLD:.0f} 分以上、记了模拟下注。"
        + _bets_summary(settled),
    ]
    return "\n".join(out)


# --- the registered check (docs/preregistration/players-total.md) -----------------------

#: The test takes US game days from the first record to this one ...
LAST_DAY = date(2027, 2, 6)
#: ... moved on by as many days as the first record came after this one.
LATE_START = date(2026, 12, 31)
#: With too few games by then, on to the end of the regular season.
SEASON_END = date(2027, 4, 12)
#: The one-sided bar on the movement slope, 1%; and on the paper bets before asking Ak about money.
MIN_T = 2.33
#: Fewest games with a closing total the test is judged on.
MIN_GAMES = 200


def first_day(store: Any) -> date | None:
    """The US game day of the first game recorded."""
    from .recordtest import us_day

    starts = [datetime.fromisoformat(str(c["start"])) for c in store.totals_b_calls(RULE).values()]
    return min(us_day(start) for start in starts) if starts else None


def last_day(first: date) -> date:
    """The test's last US game day, for records that began on ``first``."""
    return LAST_DAY + timedelta(days=max(0, (first - LATE_START).days))


def _after_close(rows: Sequence[Any]) -> Any:
    """How far the final total landed from Polymarket's close, against the model less the close."""
    from .recordtest import clustered_slope

    used = [row for row in rows if row.close is not None and row.result is not None]
    return clustered_slope(
        [row.model - row.close for row in used],
        [row.result - row.close for row in used],
        [row.day for row in used],
    )


_MAIN = "收盘 − 记录时的 Polymarket，对 模型 − 记录时的 Polymarket"
_RESULTS = "赛果 − 记录时的 Polymarket，对 模型 − 记录时的 Polymarket"
_AFTER_CLOSE = "赛果 − 收盘，对 模型 − 收盘"


def _slope_row(name: str, slope: Any, verdict: str | None = None) -> str:
    cells = (
        "— | — | — | —"
        if slope is None
        else f"{slope.games} | {slope.days} | {slope.slope:+.3f} ± {slope.error:.3f} | {slope.t:+.2f}"
    )
    return f"| {name} | {cells} |" + ("" if verdict is None else f" {verdict} |")


def _side_items(rows: Sequence[Any]) -> list[str]:
    """The slopes that are not judged, and how far each line was from the results."""
    from .ownmodel import misses, results_slope

    out = [
        "| 统计 | 场次 | 比赛日 | 斜率 ± 标准误差 | t |",
        "|---|---|---|---|---|",
        _slope_row(
            f"{_RESULTS}（和 `own-model.md` 对总分的主检验是同一个问题，以那边的结论为准）",
            results_slope(rows),
        ),
        _slope_row(_AFTER_CLOSE, _after_close(rows)),
        "",
    ]
    missed = misses(rows, "total")
    if missed is None:
        return out + ["还没有赛果。"]
    games, _fair, polymarket, model = missed
    return out + [
        f"离赛果多远（均方根，{games} 场）：记录时的 Polymarket {polymarket:.2f} 分，"
        f"模型 {model:.2f} 分。"
    ]


def _paper(settled: Sequence[Any], first: date, last: date) -> str:
    """The paper bets on games of US days first to last, as the check reports them."""
    from .ownmodel import _in_days, _paper_item
    from .recordtest import paper_result

    bets = _in_days(settled, first, last)
    if not bets:
        return "模拟盘（只记录，按卖价）：没有模拟下注。"
    overs = sum(1 for s in bets if s.bet.label.startswith("全场大"))
    text = _paper_item(
        f"模拟盘（只记录，按卖价；买大 {overs} 笔、买小 {len(bets) - overs} 笔）", bets, first, last
    )
    t = paper_result(bets, first, last).t
    return text if math.isnan(t) else f"{text}每投 1 美元盈亏的 t = {t:+.2f}。"


def check_markdown(
    store: Any,
    first: date,
    last: date,
    *,
    changes: Sequence[Any] | None = None,
    simulations: int = 100_000,
) -> str:
    """The registered check (docs/preregistration/players-total.md), as it stands.

    For US game days ``first`` to ``last``. ``changes`` are the player model's
    (:data:`nbapoly.recordtest.CHANGES`): when one came after the first record,
    the same numbers follow for the records before and after it, not judged.
    """
    from .ownmodel import check_rows, logged_bets, movement_slope
    from .recordtest import CHANGES, split_intro, stretches
    from .review import _Closing, _finals, _settle

    calls = store.totals_b_calls(RULE)
    rows = [
        row
        for row in check_rows(store, "total", rule=RULE, simulations=simulations)
        if first <= row.day <= last
    ]
    logged = logged_bets(calls, "total")
    settled = _settle(store, logged, _finals(store), _Closing(store)) if logged else []
    with_close = sum(1 for row in rows if row.close is not None)
    postponed = last > last_day(first)
    main = movement_slope(rows)
    if main is None:
        verdict = "数据不够"
    elif with_close < MIN_GAMES and not postponed:
        verdict = "场次不够"
    else:
        verdict = "达标" if main.t >= MIN_T else "不达标"
    out = [
        "# 球员模型的大小球：事先登记的检验",
        "",
        f"比赛日 {first} 到 {last}（美国日期），扫描记录的比赛 {len(rows)} 场，其中 {with_close} 场有 "
        "Polymarket 收盘时的总分。按 `docs/preregistration/players-total.md`：只判主检验，斜率除以标准误差"
        f"（同一比赛日的比赛算一组）不小于 {MIN_T} 才达标。",
        "",
        f"| 检验 | 场次 | 比赛日 | 斜率 ± 标准误差 | t（要 ≥ {MIN_T}） | 结论 |",
        "|---|---|---|---|---|---|",
        _slope_row(f"主检验：{_MAIN}", main, verdict),
        "",
    ]
    if with_close < MIN_GAMES and not postponed:
        out += [
            f"有收盘总分的比赛不到 {MIN_GAMES} 场：按登记，等常规赛结束（{SEASON_END}）再判。",
            "",
        ]
    out += ["**附带（不参与结论）**", "", *_side_items(rows), "", _paper(settled, first, last)]
    began = min((datetime.fromisoformat(str(c["taken_at"])) for c in calls.values()), default=None)
    since = [
        change
        for change in (CHANGES if changes is None else changes)
        if began is not None and (change.effective is None or change.effective > began)
    ]
    if not since:
        return "\n".join(out)
    out += ["", *split_intro(since)]
    for stretch in stretches(since):
        part = [row for row in rows if stretch.holds(row.taken_at)]
        bets = [s for s in settled if stretch.holds(s.bet.taken_at)]
        out += ["", f"### {stretch.title}", ""]
        if not part:
            out.append("这段时间没有记录的比赛。")
            continue
        out += [
            "| 主检验的量 | 场次 | 比赛日 | 斜率 ± 标准误差 | t |",
            "|---|---|---|---|---|",
            _slope_row(_MAIN, movement_slope(part)),
            "",
            *_side_items(part),
            "",
            _paper(bets, first, last),
        ]
    return "\n".join(out)
