"""Spreads at a scan: the paper bet of following DraftKings when Polymarket is a point away.

On 2026-12-07 (Asia/Shanghai) the person asked for every market to be paper
trading, spreads included. The spreads recheck at the ask
(``docs/results/spreads-ask.md``) found no spread rule that beats the cost;
the one direction it left open is following the sportsbooks, which it
rechecks on the scans' archive on 2027-01-11. This rule records that as paper
bets, never advice:

* A game is called once: at the first scan from 36 hours to 1 hour before
  tip-off at which Polymarket's main spread, read from books quoted within
  4 cents (:func:`nbapoly.scan.central_mids`, which keeps out the placeholder
  quotes of a new listing), puts the home margin :data:`THRESHOLD` points or
  more away from DraftKings' line (``GameScan.margin_gap``), unless an
  undecided player holds the game (``GameScan.pending``).
* The bet is on DraftKings' side, priced by DraftKings' line alone
  (:func:`nbapoly.scoredist.implied_by_lines`), not by the less favourable
  of the two anchors as the first version prices: the rule bets that
  Polymarket will move to the sportsbook.
* Of the lines on that side whose book's middle is 0.30 to 0.70, the one with
  the largest edge is bought at the ask, at a price that leaves
  :data:`MIN_EDGE` after the fee; the stake is :data:`KELLY` of the Kelly
  stake and at most :data:`MAX_BET` of the bankroll, as totals model B's paper
  bets. A call with no line worth buying is kept too, without a bet, so the
  review can count how often a scan finds the gap at all.

ESPN's DraftKings line can be late: in the recheck, Polymarket fifteen minutes
before tip-off was a better guess of the close than the line ESPN recorded.
Some of these gaps will be Polymarket being right. Each call keeps the scan's
time, which is also the time of the anchor (``anchors.taken_at``) it was made
from.

Calls are kept with totals model B's, in the scan database's
``totals_b_calls`` table under :data:`RULE`; there ``polymarket`` and
``model`` are Polymarket's and DraftKings' home margins and ``move`` the
points from the first to the second.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, tzinfo
from typing import Any, Iterable, Mapping, Sequence

from .espn import BookLine
from .livetotals import in_window
from .orderbook import OrderBook
from .polymarket import Game, Market
from .pricing import evaluate_market
from .recommend import Recommendation, Settings
from .scan import CENTRAL_PRICES, GameScan
from .scoredist import simulate
from .store import LoggedBet
from .teams import BY_CODE, matchup

#: Call a game when Polymarket's main spread is this many points from DraftKings'.
THRESHOLD = 1.0
#: Edge, in probability, every share bought must leave after the fee.
MIN_EDGE = 0.01
#: Paper stakes: this share of the Kelly stake ...
KELLY = 0.125
#: ... and at most this share of the bankroll.
MAX_BET = 0.01
#: The rule a call was made under, kept with it.
RULE = "spreads-dk-1pt"
#: The heading of the scan report's section.
HEADING = "## 让分模拟盘：跟 DraftKings（只记录，不建议下注）"
#: The heading of the review's section.
REVIEW_HEADING = "## 让分模拟盘（跟 DraftKings）的成绩（只记录，不建议下注）"
#: What the scan report's section says first.
INTRO = (
    "**这是模拟盘，不是下注建议，也没有被证明有用。** 让分按真实卖价重查过，"
    "没有找到赢得过成本的规则（`docs/results/spreads-ask.md`）；"
    "这里记下“Polymarket 让分主盘和 DraftKings 差 1 分以上就跟 DraftKings”会怎么买，看新比赛上成绩如何。"
)
#: The rule, as the scan report's section states it last.
RULE_TEXT = (
    "规则：每场比赛只记一次：开赛前 36 到 1 小时之间，第一次有扫描发现 Polymarket 的让分主盘"
    f"（只认买卖价差 4 美分以内的报价）和 DraftKings 的让分差 {THRESHOLD:.0f} 分以上，就站到 DraftKings 那边："
    "在价格 0.30 到 0.70 的让分线里，按 DraftKings 的盘口挑优势最大的一条，按订单簿上的卖价记成交，"
    f"扣掉手续费后还要留 1 个百分点的优势，金额是八分之一凯利、最多本金的 {MAX_BET:.0%}。"
    "有关键球员出战未定时不记。ESPN 转来的 DraftKings 盘口可能滞后，差得多时往往是出了新消息、"
    "Polymarket 先动了。成绩见每周复盘。"
)


def _zh(code: str) -> str:
    return BY_CODE[code].zh if code in BY_CODE else code.upper()


@dataclass(frozen=True)
class SpreadsCall:
    """What the rule said of one game, at the scan that called it."""

    game: Game
    start: datetime
    taken_at: datetime
    #: Polymarket's home margin: DraftKings' moved by the gap its central lines show.
    polymarket: float
    model: float  # DraftKings' home margin: minus its home spread
    #: The line to buy, sized; None when there is no bet.
    bet: Recommendation | None
    #: Why there is no bet, or the bet's line in words.
    note: str
    #: DraftKings' line, as ESPN gave it.
    line: BookLine | None = None
    #: Kept for the table the calls share with totals model B's.
    b2b: float = 0.0

    @property
    def move(self) -> float:
        """Points from Polymarket's home margin to DraftKings'."""
        return self.model - self.polymarket

    @property
    def side(self) -> str:
        """The team whose cover DraftKings rates higher than Polymarket does."""
        return "home" if self.move > 0 else "away"


@dataclass(frozen=True)
class Unclaimed:
    """How many games in the calling window this scan did not call, and why."""

    close: int = 0  # the two lines less than THRESHOLD apart
    unread: int = 0  # no sportsbook line, or no tight central spread line on Polymarket
    waiting: int = 0  # an undecided player holds the game
    unmodelled: int = 0  # the player model had no view of the game (its versions only)

    @property
    def total(self) -> int:
        return self.close + self.unread + self.waiting + self.unmodelled


def make_calls(
    games: Iterable[GameScan],
    markets: Sequence[Market],
    books: Mapping[str, OrderBook],
    now: datetime,
    called: Iterable[str] = (),
    settings: Settings = Settings(),
    *,
    simulations: int = 200_000,
    players: Mapping[str, float] | None = None,
    pull: float = 0.0,
) -> tuple[list[SpreadsCall], Unclaimed]:
    """Call every game in the window, not called before, whose lines are far enough apart.

    With ``players`` (the player model's home margin by game slug), the line
    followed is DraftKings' moved ``pull`` of the way to the player model's
    (:func:`nbapoly.withplayers.pulled`), and a game the model has no margin
    for is not called.
    """
    from .withplayers import pulled

    done = set(called)
    spreads: dict[str, list[Market]] = {}
    for market in markets:
        if market.kind == "spread":
            spreads.setdefault(market.game.slug, []).append(market)
    sized = replace(
        settings,
        model_weight=1.0,
        min_edge=MIN_EDGE,
        kelly_multiplier=KELLY,
        max_bet_fraction=MAX_BET,
    )
    calls: list[SpreadsCall] = []
    close = unread = waiting = unmodelled = 0
    for scanned in sorted(games, key=lambda g: (g.start or now, g.game.slug)):
        slug = scanned.game.slug
        if slug in done or scanned.start is None or not in_window(scanned.start, now):
            continue
        if scanned.model is None or scanned.margin_gap is None or slug not in spreads:
            unread += 1
            continue
        if scanned.pending:
            waiting += 1
            continue
        if scanned.line is not None and scanned.line.home_spread is not None:
            book = -scanned.line.home_spread
        else:
            book = scanned.model.mu_home - scanned.model.mu_away
        polymarket = book + scanned.margin_gap
        model, move = book, -scanned.margin_gap
        if players is not None:
            if slug not in players:
                unmodelled += 1
                continue
            model = book + pull * (players[slug] - book)
            move = model - polymarket
            scanned = replace(scanned, model=pulled(scanned.model, players[slug], pull))
        if abs(move) < THRESHOLD:
            close += 1
            continue
        call = SpreadsCall(
            scanned.game,
            scanned.start,
            now,
            polymarket=polymarket,
            model=model,
            bet=None,
            note="",
            line=scanned.line,
        )
        bet, why = best_line(spreads[slug], books, scanned, call.side, sized, simulations)
        calls.append(replace(call, bet=bet, note=bet.quote.label if bet is not None else why))
    return calls, Unclaimed(close=close, unread=unread, waiting=waiting, unmodelled=unmodelled)


def best_line(
    markets: Iterable[Market],
    books: Mapping[str, OrderBook],
    scanned: GameScan,
    side: str,
    settings: Settings,
    simulations: int = 200_000,
) -> tuple[Recommendation | None, str]:
    """The line on ``side`` worth most by the game's model, and why not if none.

    ``side`` is a team ("home" or "away") among spreads, or "over" or "under" among
    game totals; ``markets`` are of the one kind.
    """
    assert scanned.model is not None
    sample = simulate(scanned.model, n=simulations, seed=0)
    options = []
    for market in markets:
        for outcome, rec in zip(market.outcomes, evaluate_market(sample, market, books, settings)):
            book = books.get(outcome.token_id)
            if side not in (outcome.team, outcome.direction) or book is None or book.mid is None:
                continue
            if CENTRAL_PRICES[0] <= book.mid <= CENTRAL_PRICES[1]:
                options.append(rec)
    bets = [r for r in options if r.action == "bet"]
    if bets:
        return max(bets, key=lambda r: r.edge or -1.0), ""
    if not options:
        return None, "这一边没有价格在 0.30 到 0.70 之间的线"
    nearest = max(options, key=lambda r: r.raw_edge if r.raw_edge is not None else -1.0)
    return None, f"{nearest.quote.label}：{'；'.join(nearest.reasons)}"


# --- the report -------------------------------------------------------------------------------


def _margin(game: Game, margin: float) -> str:
    """A home margin in words, as a handicap on the favourite: "森林狼 -5.5"."""
    if margin >= 0:
        return f"{_zh(game.home)} {-margin:+.1f}"
    return f"{_zh(game.away)} {margin:+.1f}"


def _slug_game(slug: str) -> str:
    parts = slug.split("-")
    return matchup(parts[1], parts[2]) if len(parts) > 3 else slug


def _price(value: object) -> str:
    return "" if value is None else f"{float(value):.2f}"  # type: ignore[arg-type]


def markdown(
    calls: Sequence[SpreadsCall],
    unclaimed: Unclaimed,
    earlier: Mapping[str, Mapping[str, object]],
    books: Mapping[str, OrderBook],
    now: datetime,
    tz: tzinfo,
    *,
    problem: str | None = None,
    heading: str = HEADING,
    intro: str = INTRO,
    rule: str = RULE_TEXT,
    target: str = "DraftKings",
) -> str:
    """The scan report's section for the spreads rule (or its version with the player model).

    ``target`` names the line the rule follows, as the tables show it.
    """

    def when(start: datetime) -> str:
        return start.astimezone(tz).strftime("%m-%d %H:%M")

    out = [heading, "", intro, ""]
    if problem is not None:
        out += [f"这次没算成：{problem}", ""]
    bets = [c for c in calls if c.bet is not None]
    if bets:
        out += [
            f"| 比赛 | 开赛 | 模拟买入 | 模拟成交价（卖价） | 模拟金额（美元） | Polymarket 主盘 → {target} |",
            "|---|---|---|---|---|---|",
        ]
        for c in bets:
            assert c.bet is not None
            out.append(
                f"| {matchup(c.game.away, c.game.home)} | {when(c.start)} | {c.bet.quote.label} | "
                f"{_price(c.bet.avg_price)} | {c.bet.stake:.0f} | "
                f"{_margin(c.game, c.polymarket)} → {_margin(c.game, c.model)} |"
            )
        out.append("")
    elif problem is None:
        out += ["这次没有新的模拟下注。", ""]
    passes = [c for c in calls if c.bet is None]
    if passes:
        out.append("这次判断过、不模拟下注的比赛：")
        out += [
            f"- {matchup(c.game.away, c.game.home)}（{when(c.start)}）：Polymarket 主盘 "
            f"{_margin(c.game, c.polymarket)}，{target} {_margin(c.game, c.model)}；{c.note}"
            for c in passes
        ]
        out.append("")
    standing = [
        row
        for _, row in sorted(earlier.items(), key=lambda item: str(item[1]["start"]))
        if row.get("token_id") and datetime.fromisoformat(str(row["start"])) > now
    ]
    if standing:
        out += [
            "之前记下、还没开赛的模拟下注（每场只判断一次；现在的卖一价只看市场往哪边走）：",
            "",
            "| 比赛 | 开赛 | 模拟买入 | 记下时间 | 模拟成交价 | 模拟金额（美元） | 现在的卖一 |",
            "|---|---|---|---|---|---|---|",
        ]
        for row in standing:
            book = books.get(str(row["token_id"]))
            ask = None if book is None else book.best_ask
            out.append(
                f"| {_slug_game(str(row['game']))} | {when(datetime.fromisoformat(str(row['start'])))} | "
                f"{row['label']} | {when(datetime.fromisoformat(str(row['taken_at'])))} | "
                f"{_price(row.get('avg_price'))} | {float(row['stake'] or 0):.0f} | "  # type: ignore[arg-type]
                f"{'没有卖单' if ask is None else f'{ask:.2f}'} |"
            )
        out.append("")
    if unclaimed.total:
        parts = []
        if unclaimed.close:
            parts.append(f"{unclaimed.close} 场两边差不到 {THRESHOLD:.0f} 分")
        if unclaimed.unread:
            parts.append(f"{unclaimed.unread} 场读不出 Polymarket 的让分主盘或缺 DraftKings 的线")
        if unclaimed.waiting:
            parts.append(f"{unclaimed.waiting} 场在等伤病消息")
        if unclaimed.unmodelled:
            parts.append(f"{unclaimed.unmodelled} 场球员模型这次算不出")
        out += [f"开赛前 36 到 1 小时之间还没判断的比赛：{'，'.join(parts)}。", ""]
    out.append(rule)
    return "\n".join(out)


def add_to_report(text: str, section: str, new_bets: int) -> str:
    """The scan report with the section after the other paper rules', and its count."""
    from .report import add_paper_section

    return add_paper_section(text, section, "让分跟 DraftKings", new_bets)


# --- how the calls turned out -------------------------------------------------------------


def logged_bets(calls: Mapping[str, Mapping[str, Any]]) -> list[LoggedBet]:
    """The calls with a bet, as the first version's paper bets are logged; oldest first."""
    out = []
    for row in calls.values():
        if not row.get("token_id"):
            continue
        shares = float(row["shares"])
        stake = float(row["stake"])
        fair = float(row["fair"])
        out.append(
            LoggedBet(
                token_id=str(row["token_id"]),
                taken_at=datetime.fromisoformat(str(row["taken_at"])),
                game=str(row["game"]),
                kind="spread",
                label=str(row["label"]),
                model_prob=fair,
                market_prob=None,
                final_prob=fair,
                shares=shares,
                stake=stake,
                avg_price=float(row["avg_price"]),
                cost_per_share=stake / shares if shares else 0.0,
                taker_limit=None if row.get("taker_limit") is None else float(row["taker_limit"]),
            )
        )
    return sorted(out, key=lambda bet: (bet.taken_at, bet.game))


def results_markdown(
    store: Any,
    calls: Mapping[str, Mapping[str, Any]],
    tz: tzinfo,
    *,
    heading: str = REVIEW_HEADING,
) -> str:
    """The review's section on the spreads rule: each bet with its closing price and result."""
    from .report import _bet_rows, _bets_summary, _table
    from .review import _Closing, _finals, _settle

    out = [heading, ""]
    logged = logged_bets(calls)
    called = f"有 {len(calls)} 场比赛扫描时两边差 {THRESHOLD:.0f} 分以上"
    if not logged:
        out.append(f"{called}，还没有模拟下注。")
        return "\n".join(out)
    settled = _settle(store, logged, _finals(store), _Closing(store))
    header = [
        "记录时间", "比赛", "盘口", "买入均价", "每份成本", "金额",
        "收盘价", "收盘价 − 成本", "赛果", "盈亏（美元）",
    ]  # fmt: skip
    out += _table(header, _bet_rows(settled, tz, held=False))
    out += ["", f"{called}，其中 {len(logged)} 场记了模拟下注。" + _bets_summary(settled)]
    return "\n".join(out)
