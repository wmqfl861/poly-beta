"""Totals model B at a scan: the paper bet its rule makes on games not yet played.

On 2026-12-07 (Asia/Shanghai) the person asked for advice from this model
straight away, on the strength of a backtest on games before 2026-12-07,
rather than after the registered test (``docs/preregistration/totals-b.md``),
which still runs on the games from 2026-12-07 on. That first rule was
withdrawn the same morning: its backtest had read Polymarket's price record
where the ladders held placeholder quotes. Read only from real ladders, the
test's 2.0-point threshold made no bet on those games, and the person chose a
small-stake trial at 1.0 point instead: the rule below. Recomputed at the ask
once the reading of real ladders was tightened, its backtest made 4 bets and
lost, so the trial never started. The person then chose paper trading
(``docs/results/totals-live.md``): each scan calls the games the rule says,
records the bet it would place at the ask, and the review settles it, all
marked as not advice. The rule:

* A game is called once: at the first scan from 36 hours to 1 hour before
  tip-off at which Polymarket's total can be read from a real ladder
  (:func:`nbapoly.gatetotals.read_total`).
* The model's total is model B as it stands then: games whose results were
  known three hours before, and the players listed out or doubtful on the
  newest official injury report made at least 15 minutes before.
* The movement model (:func:`nbapoly.gate2.fit_movement`), fitted at the start
  of the month on every earlier game Polymarket priced since 2025-11-25,
  predicts how far the sportsbook's closing total will end up from
  Polymarket's total now.
* A predicted move of :data:`THRESHOLD` points or more is a bet on that side.

Which line to buy, at what price and how much, follows the first version.
The chance of each line is that of a normal total centred on the predicted
close, with the spread Polymarket's lines are read with
(:data:`nbapoly.gatetotals.TOTAL_SD`). Of the lines on the bet's side priced
from 0.30 to 0.70, the one with the largest edge is bought at the ask, at a
price that leaves :data:`MIN_EDGE` after the fee; the stake is
:data:`KELLY` of the Kelly stake and at most :data:`MAX_BET` of the bankroll
(:func:`nbapoly.recommend.evaluate`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from statistics import NormalDist
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from . import gate2, gatetotals
from .fees import SPORTS, FeeSchedule
from .espn import EspnGame, PlayerBox
from .gamemodel import Closing, GameRow, HistoryData
from .injuryreport import InjuryArchive, Report
from .history import season_of
from .minutes import Knowledge
from .orderbook import OrderBook
from .polymarket import Game, Market
from .recommend import Quote, Recommendation, Settings, evaluate
from .sizing import stake_fraction
from .totals import back_to_back, run_totals

#: A game is called from this long before tip-off ...
EARLIEST = gate2.HISTORY
#: ... until this long before.
LATEST = gate2.LAST_BET
#: Edge, in probability, every share bought must leave after the fee.
MIN_EDGE = 0.01
#: A line's book must be this tight for its middle to count as a price.
MAX_SPREAD = 0.04
#: Bet when the predicted move is at least this many points. The registered test
#: bets at :data:`nbapoly.gatetotals.THRESHOLD` (2.0), which, read from real
#: ladders only, made no bet on the games before 2026-12-07; the person chose a
#: trial at 1.0, knowing it was picked after seeing those games.
THRESHOLD = 1.0
#: Paper stakes: this share of the Kelly stake ...
KELLY = 0.125
#: ... and at most this share of the bankroll, half the first version's.
MAX_BET = 0.01
#: The rule a call was made under, kept with it: paper trading at 1.0 point.
#: The calls of the first rule, the withdrawn advice, are kept as ``"withdrawn"``.
RULE = "paper-1pt"
#: The scan report's section: its heading, what it says first, and the rule it ends with.
HEADING = "## 总分新模型模拟盘（只记录，不建议下注）"
INTRO = (
    "**这是模拟盘，不是下注建议。** 只认真实盘口重算后，这个模型在回测里没有优势；这里按规则记下它会怎么买，"
    "看新比赛上成绩如何（`docs/results/totals-live.md`）。"
)
RULE_TEXT = (
    "规则：每场比赛只在开赛前 36 到 1 小时之间、第一次从真实盘口读得出 Polymarket 总分主盘的那次扫描判断一次"
    "（刚挂出、每条线都是占位价的盘口不算）。走势模型预计博彩公司的收盘总分会比 Polymarket 现在的总分"
    f"高（或低）{THRESHOLD:.0f} 分以上，就模拟买大（或小）：在价格 0.30 到 0.70 的线里挑优势最大的一条，"
    f"按订单簿上的卖价记成交，扣掉手续费后还要留 1 个百分点的优势，金额是八分之一凯利、最多本金的 {MAX_BET:.0%}。"
    f"{THRESHOLD:.0f} 分门槛是看过回测结果才定的。成绩见每周复盘；2026-12-07 以后的比赛同时在做登记过的检验"
    "（门槛 2 分）。"
)
#: Ids of the games built for calls, so they cannot be mistaken for ESPN's.
LIVE = "live:"
#: The US day of a tip-off, as ``GameRow.day`` reckons it.
_DAY_SHIFT = timedelta(hours=8)
_NORMAL = NormalDist()


def us_day(start: datetime) -> date:
    return (start - _DAY_SHIFT).date()


def fair_over(line: float, centre: float, sd: float = gatetotals.TOTAL_SD) -> float:
    """The chance a total centred on ``centre`` goes over ``line``."""
    return 1.0 - _NORMAL.cdf((line - centre) / sd)


@dataclass(frozen=True)
class TotalsCall:
    """What the rule said of one game, at the scan that called it."""

    game: Game
    start: datetime
    taken_at: datetime
    polymarket: float  # Polymarket's total, read from its central lines
    model: float  # model B's total
    move: float  # predicted: the sportsbook's closing total minus ``polymarket``
    b2b: float
    #: The line to buy, sized; None when there is no bet.
    bet: Recommendation | None
    #: Why there is no bet, or the bet's line in words.
    note: str
    #: The player model's total, when the movement model took it in (the version with it).
    player: float | None = None

    @property
    def side(self) -> str | None:
        if abs(self.move) < THRESHOLD:
            return None
        return "over" if self.move > 0 else "under"

    @property
    def close(self) -> float:
        """Where the movement model expects the closing total."""
        return self.polymarket + self.move


@dataclass(frozen=True)
class Skipped:
    """A game in the calling window that could not be called at this scan."""

    game: Game
    start: datetime
    reason: str


# --- reading Polymarket ------------------------------------------------------------------


def total_markets(markets: Iterable[Market]) -> list[Market]:
    return [m for m in markets if m.kind == "total"]


def over_prices(
    markets: Iterable[Market], books: Mapping[str, OrderBook]
) -> list[tuple[float, float]]:
    """(line, middle of the over's book) of each game-total line quoted tightly."""
    out = []
    for market in total_markets(markets):
        over = next((o for o in market.outcomes if o.direction == "over"), None)
        book = books.get(over.token_id) if over is not None else None
        if over is None or book is None or book.mid is None or book.spread is None:
            continue
        if book.spread <= MAX_SPREAD + 1e-9:
            out.append((over.line, book.mid))
    return out


def polymarket_total(markets: Iterable[Market], books: Mapping[str, OrderBook]) -> float | None:
    """Polymarket's total, read as the registered test reads it; None unless the ladder is real."""
    return gatetotals.read_total(over_prices(markets, books))


def best_line(
    markets: Iterable[Market],
    books: Mapping[str, OrderBook],
    close: float,
    side: str,
    settings: Settings,
) -> tuple[Recommendation | None, str]:
    """The line on ``side`` worth most at a total centred on ``close``, and why not if none."""
    options = []
    for market in total_markets(markets):
        outcome = next((o for o in market.outcomes if o.direction == side), None)
        book = books.get(outcome.token_id) if outcome is not None else None
        if outcome is None or book is None or book.mid is None:
            continue
        if not gate2.CENTRAL_PRICES[0] <= book.mid <= gate2.CENTRAL_PRICES[1]:
            continue
        over = fair_over(outcome.line, close)
        fair = over if side == "over" else 1.0 - over
        quote = Quote(
            game=market.game.slug,
            kind="total",
            label=outcome.label,
            book=book,
            fees=market.fees,
            tick=market.tick,
            token_id=outcome.token_id,
        )
        options.append(evaluate(quote, fair, settings, tradable=market.accepting_orders))
    bets = [r for r in options if r.action == "bet"]
    if bets:
        return max(bets, key=lambda r: r.edge or -1.0), ""
    if not options:
        return None, "这一边没有价格在 0.30 到 0.70 之间的线"
    nearest = max(options, key=lambda r: r.raw_edge if r.raw_edge is not None else -1.0)
    return None, f"{nearest.quote.label}：{'；'.join(nearest.reasons)}"


# --- the model ---------------------------------------------------------------------------


def live_game(game: Game, start: datetime, *, neutral: bool = False) -> GameRow:
    """A game not yet played, in the shape the model takes.

    ``neutral`` when ESPN lists it at a neutral site (the NBA Cup final, games
    abroad): the models then give the "home" team no home edge, as in the fits.
    """
    return GameRow(
        espn_id=LIVE + game.slug,
        season=season_of(start),
        season_type=2,
        start=start,
        home=game.home,
        away=game.away,
        neutral=neutral,
        home_score=0,
        away_score=0,
        home_regulation=0,
        away_regulation=0,
        periods=4,
    )


def schedule_b2b(
    data: HistoryData, schedule: Iterable[tuple[str, datetime]]
) -> Callable[[GameRow], float]:
    """Back-to-back counts: from ``data`` for games played, from the schedule for the rest.

    ``schedule`` is (team, tip-off) of games known to be on, played or not.
    """
    played = back_to_back(data)
    days: dict[str, set[date]] = {}
    for game in data.games:
        for team in (game.home, game.away):
            days.setdefault(team, set()).add(game.day)
    for team, start in schedule:
        days.setdefault(team, set()).add(us_day(start))

    def count(game: GameRow) -> float:
        if not game.espn_id.startswith(LIVE):
            return played(game)
        before = game.day - timedelta(days=1)
        return float(sum(before in days.get(team, set()) for team in (game.home, game.away)))

    return count


def past_cases(
    data: HistoryData,
    closing: Mapping[str, Closing],
    ladders: Sequence[gate2.Ladder],
) -> tuple[list[tuple[GameRow, datetime]], dict[str, float]]:
    """The games Polymarket priced since 2025-11-25, at their bet time, as the test takes them."""
    targets: list[tuple[GameRow, datetime]] = []
    lines: dict[str, float] = {}
    for ladder in ladders:
        game = gate2.match_game(ladder, data.games)
        if game is None or game.season_type not in (2, 3) or game.day < gatetotals.LADDERS_FROM:
            continue
        if game.espn_id not in closing:
            continue
        bet = gatetotals.first_total(ladder)
        if bet is None:
            continue
        targets.append((game, bet[0]))
        lines[game.espn_id] = bet[1]
    return targets, lines


@dataclass(frozen=True)
class PlayerCase(gate2.Case):
    """A past game at its bet time with the player model's total then: one more input."""

    player: float

    def features(self) -> np.ndarray:
        return np.array(
            [1.0, self.model - self.polymarket, self.b2b, self.player - self.polymarket]
        )


#: The player model's total of a game as of a moment; None when it cannot be worked out.
PlayerTotal = Callable[[GameRow, datetime], "float | None"]


@dataclass(frozen=True)
class Forecasts:
    """Model B's totals for the games asked about, and the movement model in force."""

    totals: dict[str, tuple[float, float]]  # live id -> (model total, b2b)
    weights: np.ndarray | None
    cases: int  # games the movement model was fitted on
    through: date | None  # the last game day the model has learnt from
    #: live id -> the player model's total, when the movement model takes it in.
    players: dict[str, float] = field(default_factory=dict)


def forecast(
    data: HistoryData,
    closing: Mapping[str, Closing],
    boxes: Mapping[str, Sequence[PlayerBox]],
    knowledge: Knowledge,
    ladders: Sequence[gate2.Ladder],
    games: Sequence[tuple[Game, datetime]],
    now: datetime,
    schedule: Iterable[tuple[str, datetime]] = (),
    players: PlayerTotal | None = None,
) -> Forecasts:
    """Model B's total for each of ``games`` as of ``now``, and this month's movement model.

    With ``players``, the movement model takes the player model's total as a
    fourth input (:class:`PlayerCase`), fitted the same way on the past games
    it can be worked out for; the games asked about get it too.
    """
    targets, lines = past_cases(data, closing, ladders)
    live = [(live_game(game, start), now) for game, start in games]
    through = gate2.known_through(data)
    run = run_totals(
        data,
        closing,
        boxes,
        targets=targets + live,
        known_through=through,
        absent=gatetotals.absent_from(knowledge),
        b2b=schedule_b2b(data, schedule),
    )
    cases = [
        gate2.Case(
            game=e.game,
            moment=e.moment,
            polymarket=lines[e.game.espn_id],
            model=e.total,
            close=closing[e.game.espn_id].total,
            b2b=e.features.b2b,
        )
        for e in run.early
        if e.total is not None and e.game.espn_id in lines
    ]
    month = datetime(now.year, now.month, 1, tzinfo=timezone.utc)
    earlier = [c for c in cases if c.game.start < month]
    live_early = [e for e in run.early if e.game.espn_id.startswith(LIVE) and e.total is not None]
    known: dict[str, float] = {}
    if players is not None:
        with_player = []
        for case in earlier:
            value = players(case.game, case.moment)
            if value is not None:
                with_player.append(PlayerCase(*_case_fields(case), player=value))
        earlier = with_player
        for e in live_early:
            value = players(e.game, e.moment)
            if value is not None:
                known[e.game.espn_id] = value
    weights = gate2.fit_movement(earlier) if len(earlier) >= gate2.MIN_FIT else None
    totals = {e.game.espn_id: (e.total, e.features.b2b) for e in live_early}
    return Forecasts(totals, weights, len(earlier), through(now), known)


def _case_fields(case: gate2.Case) -> tuple[object, ...]:
    return (case.game, case.moment, case.polymarket, case.model, case.close, case.b2b)


def predicted_move(
    weights: np.ndarray, model: float, polymarket: float, b2b: float, player: float | None = None
) -> float:
    """The movement model's predicted move; ``player`` is needed when it has four inputs."""
    features = [1.0, model - polymarket, b2b]
    if len(weights) == 4:
        if player is None:
            raise ValueError("this movement model takes the player model's total")
        features.append(player - polymarket)
    return float(weights @ np.array(features))


# --- the calls ---------------------------------------------------------------------------


def in_window(start: datetime, now: datetime) -> bool:
    return now + LATEST <= start <= now + EARLIEST


def due(
    markets: Sequence[Market], now: datetime, called: Iterable[str] = ()
) -> list[tuple[Game, datetime, list[Market]]]:
    """Games in the calling window not called before, with their game-total markets."""
    done = set(called)
    by_game: dict[str, list[Market]] = {}
    for market in total_markets(markets):
        by_game.setdefault(market.game.slug, []).append(market)
    out = []
    for slug, group in by_game.items():
        start = next((m.start for m in group if m.start is not None), None)
        if slug in done or start is None or not in_window(start, now):
            continue
        out.append((group[0].game, start, group))
    return sorted(out, key=lambda item: (item[1], item[0].slug))


def make_calls(
    due_games: Sequence[tuple[Game, datetime, list[Market]]],
    books: Mapping[str, OrderBook],
    model: Callable[[Sequence[tuple[Game, datetime]]], Forecasts],
    now: datetime,
    settings: Settings = Settings(),
) -> tuple[list[TotalsCall], list[Skipped]]:
    """Call every due game whose Polymarket total can be read; say why for the others."""
    readable, skipped = [], []
    for game, start, markets in due_games:
        centre = polymarket_total(markets, books)
        if centre is None:
            skipped.append(Skipped(game, start, "Polymarket 的总分主盘读不出，下次扫描再看"))
        else:
            readable.append((game, start, markets, centre))
    if not readable:
        return [], skipped
    forecasts = model([(game, start) for game, start, _, _ in readable])
    sized = replace(
        settings,
        model_weight=1.0,
        min_edge=MIN_EDGE,
        kelly_multiplier=KELLY,
        max_bet_fraction=MAX_BET,
    )
    calls = []
    for game, start, markets, centre in readable:
        known = forecasts.totals.get(LIVE + game.slug)
        if known is None or forecasts.weights is None:
            skipped.append(Skipped(game, start, "模型这次算不出这场（历史数据不够新或不全）"))
            continue
        total, b2b = known
        player = forecasts.players.get(LIVE + game.slug)
        if len(forecasts.weights) == 4 and player is None:
            skipped.append(Skipped(game, start, "球员模型这次算不出这场的总分"))
            continue
        move = predicted_move(forecasts.weights, total, centre, b2b, player)
        call = TotalsCall(game, start, now, centre, total, move, b2b, None, "", player)
        if call.side is None:
            calls.append(
                replace(
                    call,
                    note=f"预计收盘总分变动 {move:+.2f} 分，不到 {THRESHOLD:.1f} 分",
                )
            )
            continue
        bet, why = best_line(markets, books, call.close, call.side, sized)
        calls.append(replace(call, bet=bet, note=bet.quote.label if bet is not None else why))
    return calls, skipped


# --- what the rule would have made on the games before ------------------------------------


@dataclass(frozen=True)
class PastBet:
    game: GameRow
    moment: datetime
    line: float
    side: str
    fair: float
    price: float  # paid per share: the middle of the book then, plus half a spread
    cost: float  # with the fee
    stake: float
    won: bool

    @property
    def profit(self) -> float:
        return self.stake * ((1.0 if self.won else 0.0) / self.cost - 1.0)


#: Polymarket's price records give the middle of a book, and a bet pays the ask.
#: On 2026-12-06 the asks of 1,601 central totals lines quoted no wider than 4
#: cents, 1 to 36 hours before tip-off, were 1.0 cent above the middle on
#: average and never more than 2: a past bet pays the middle plus the most.
ASK_OVER_MID = 0.02


def past_bets(
    predicted: Sequence[gate2.Predicted],
    ladders: Sequence[gate2.Ladder],
    data: HistoryData,
    *,
    bankroll: float = 1000.0,
    fees: FeeSchedule = SPORTS,
) -> list[PastBet]:
    """The bets the rule would have placed on games already played, settled on the result.

    The price of a line is its ask: the middle of its book at the bet time as
    Polymarket's price record has it, plus :data:`ASK_OVER_MID`, plus today's
    taker fee. Stakes are :data:`KELLY` of the Kelly stake, at most
    :data:`MAX_BET`, of a bankroll that stays the same.
    """
    by_game: dict[str, gate2.Ladder] = {}
    for ladder in ladders:
        game = gate2.match_game(ladder, data.games)
        if game is not None:
            by_game[game.espn_id] = ladder
    out = []
    for p in predicted:
        if abs(p.move) < THRESHOLD:
            continue
        game, moment = p.case.game, p.case.moment
        ladder = by_game.get(game.espn_id)
        if ladder is None:
            continue
        side = "over" if p.move > 0 else "under"
        close = p.case.polymarket + p.move
        best: tuple[float, float, float, float] | None = None  # edge, line, fair, price
        for rung in ladder.rungs:
            over = gate2.price_at(ladder.history.get(rung.token) or (), moment)
            if over is None or not gate2.CENTRAL_PRICES[0] <= over <= gate2.CENTRAL_PRICES[1]:
                continue
            mid = over if side == "over" else 1.0 - over
            price = min(mid + ASK_OVER_MID, 0.99)
            fair_up = fair_over(rung.line, close)
            fair = fair_up if side == "over" else 1.0 - fair_up
            edge = fair - fees.cost_per_share(price)
            if edge >= MIN_EDGE and (best is None or edge > best[0]):
                best = (edge, rung.line, fair, price)
        if best is None:
            continue
        _, line, fair, price = best
        cost = fees.cost_per_share(price)
        stake = bankroll * stake_fraction(fair, cost, kelly_multiplier=KELLY, max_fraction=MAX_BET)
        final = game.home_score + game.away_score
        won = final > line if side == "over" else final < line
        out.append(PastBet(game, moment, line, side, fair, price, cost, stake, won))
    return out


def past_bets_markdown(bets: Sequence[PastBet], *, bankroll: float = 1000.0) -> str:
    rows = [
        "| 赛季 | 下注 | 赢 | 胜率 | 平均买价（含手续费） | 下注总额 | 盈亏 | 回报率 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    groups: dict[str, list[PastBet]] = {}
    for bet in bets:
        groups.setdefault(f"{bet.game.season - 1}-{bet.game.season % 100:02d}", []).append(bet)
    groups["合计"] = list(bets)
    for name, group in groups.items():
        if not group:
            continue
        staked = sum(b.stake for b in group)
        profit = sum(b.profit for b in group)
        wins = sum(b.won for b in group)
        rows.append(
            f"| {name} | {len(group)} | {wins} | {wins / len(group):.1%} | "
            f"{np.mean([b.cost for b in group]):.3f} | {staked:,.0f} | {profit:+,.0f} | "
            f"{profit / staked:+.1%} |"
        )
    spread = _profit_error(bets)
    out = rows + [
        "",
        f"本金 {bankroll:,.0f} 美元不复利，每注八分之一凯利、最多 1%。买价按卖价算：价格记录只有盘口中间价，"
        f"加上 {ASK_OVER_MID * 100:.0f} 美分（2026-12-06 的真实盘口里，卖价比中间价平均高 1 美分、最多高 2 美分），"
        f"再加现在的吃单手续费。盈亏的标准误差约 ±{spread:,.0f} 美元（同一比赛日的下注算一组）。",
    ]
    return "\n".join(out)


def _profit_error(bets: Sequence[PastBet]) -> float:
    if len(bets) < 2:
        return float("nan")
    days: dict[date, float] = {}
    for bet in bets:
        days[bet.game.day] = days.get(bet.game.day, 0.0) + bet.profit
    values = np.array(list(days.values()))
    return float(math.sqrt(len(values)) * values.std(ddof=1))


# --- the newest injury report ---------------------------------------------------------------


def fetch_latest_report(
    archive: InjuryArchive,
    now: datetime,
    *,
    session: object | None = None,
    tries: int = 4,
    scratch: Path | None = None,
    reader: Callable[[Path], Report] | None = None,
    get: Callable[..., bytes | None] | None = None,
) -> datetime | None:
    """Fetch the newest official injury report known at ``now``; the slot it filled, if any.

    Starts at the slot that should be out by now and steps back an earlier
    slot at a time. Unlike the backfill, a slot that is not out yet is not
    remembered as never published: it may only be late.
    """
    import requests

    from .injuryreport import fetch, known_slot, previous_slot, read_report, report_url

    session = session if session is not None else requests.Session()
    reader = reader or read_report
    get = get or fetch
    work = scratch if scratch is not None else Path("data") / "injury_latest.pdf"
    slot = known_slot(now)
    for _ in range(tries):
        if archive.report(slot) is not None:
            return slot
        body = get(session, report_url(slot))
        if body is not None:
            work.parent.mkdir(parents=True, exist_ok=True)
            work.write_bytes(body)
            archive.add(slot, reader(work))
            archive.commit()
            return slot
        slot = previous_slot(slot)
    return None


# --- the report -------------------------------------------------------------------------------


def _price(value: float | None) -> str:
    return "" if value is None else f"{value:.2f}"


def markdown(
    calls: Sequence[TotalsCall],
    skipped: Sequence[Skipped],
    earlier: Mapping[str, Mapping[str, object]],
    books: Mapping[str, OrderBook],
    now: datetime,
    tz: tzinfo,
    *,
    problem: str | None = None,
    heading: str = HEADING,
    intro: str = INTRO,
    rule: str | None = None,
) -> str:
    """The scan report's section for totals model B (or its version with the player model)."""
    from .teams import matchup

    def when(start: datetime) -> str:
        return start.astimezone(tz).strftime("%m-%d %H:%M")

    out = [heading, "", intro, ""]
    if problem is not None:
        out += [f"这次没算成：{problem}", ""]

    def player(c: TotalsCall) -> str:
        return "" if c.player is None else f"，球员模型 {c.player:.1f}"

    bets = [c for c in calls if c.bet is not None]
    if bets:
        out += [
            "| 比赛 | 开赛 | 模拟买入 | 模拟成交价（卖价） | 模拟金额（美元） | Polymarket 总分 → 预计收盘 | 模型总分 |",
            "|---|---|---|---|---|---|---|",
        ]
        for c in bets:
            assert c.bet is not None
            out.append(
                f"| {matchup(c.game.away, c.game.home)} | {when(c.start)} | {c.bet.quote.label} | "
                f"{_price(c.bet.avg_price)} | {c.bet.stake:.0f} | {c.polymarket:.1f} → {c.close:.1f} | "
                f"{c.model:.1f}{player(c)} |"
            )
        out.append("")
    elif problem is None:
        out += ["这次没有新的模拟下注。", ""]
    passes = [c for c in calls if c.bet is None]
    if passes:
        out.append("这次判断过、不模拟下注的比赛：")
        out += [
            f"- {matchup(c.game.away, c.game.home)}（{when(c.start)}）：Polymarket {c.polymarket:.1f}，"
            f"模型 {c.model:.1f}{player(c)}，{c.note}"
            for c in passes
        ]
        out.append("")
    standing = [
        row
        for slug, row in sorted(earlier.items(), key=lambda item: str(item[1]["start"]))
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
            slug = str(row["game"])
            parts = slug.split("-")
            game = matchup(parts[1], parts[2]) if len(parts) > 3 else slug
            book = books.get(str(row["token_id"]))
            ask = None if book is None else book.best_ask
            out.append(
                f"| {game} | {when(datetime.fromisoformat(str(row['start'])))} | {row['label']} | "
                f"{when(datetime.fromisoformat(str(row['taken_at'])))} | "
                f"{_price(row.get('avg_price'))} | "  # type: ignore[arg-type]
                f"{float(row['stake'] or 0):.0f} | {'没有卖单' if ask is None else f'{ask:.2f}'} |"  # type: ignore[arg-type]
            )
        out.append("")
    if skipped:
        out.append("这次没判断的比赛：")
        out += [
            f"- {matchup(s.game.away, s.game.home)}（{when(s.start)}）：{s.reason}" for s in skipped
        ]
        out.append("")
    out.append(RULE_TEXT if rule is None else rule)
    return "\n".join(out)


def add_to_report(text: str, section: str, new_bets: int) -> str:
    """The scan report with the section after the first version's paper bets.

    The report's summary line (the third, which the scheduled runs print)
    also says how many paper bets totals model B made.
    """
    from .report import add_paper_section

    return add_paper_section(text, section, "总分新模型", new_bets)


# --- how the calls turned out -------------------------------------------------------------


@dataclass(frozen=True)
class CallResult:
    """A bet totals model B advised, with the game's outcome once it is final."""

    game: str  # Polymarket game slug
    taken_at: datetime
    start: datetime
    label: str  # "全场大 220.5"
    line: float
    side: str
    avg_price: float
    shares: float
    stake: float  # fees included
    polymarket: float  # Polymarket's total when the call was made
    close: float | None  # the sportsbook's closing total
    final: int | None  # points scored, overtime included; None until the game is final

    @property
    def won(self) -> bool | None:
        if self.final is None:
            return None
        return self.final > self.line if self.side == "over" else self.final < self.line

    @property
    def profit(self) -> float | None:
        if self.won is None:
            return None
        return (self.shares if self.won else 0.0) - self.stake

    @property
    def clv(self) -> float | None:
        """Points the closing total moved the bet's way from Polymarket's total at the call."""
        if self.close is None:
            return None
        sign = 1.0 if self.side == "over" else -1.0
        return sign * (self.close - self.polymarket)


def espn_game(slug: str, start: datetime, games: Sequence[EspnGame]) -> EspnGame | None:
    """ESPN's record of a Polymarket game (``nba-<away>-<home>-<date>``) tipping off at ``start``."""
    parts = slug.split("-")
    return next(
        (
            g
            for g in games
            if len(parts) > 3
            and g.away == parts[1]
            and g.home == parts[2]
            and abs((g.start - start).total_seconds()) <= 6 * 3600
        ),
        None,
    )


def call_results(
    calls: Mapping[str, Mapping[str, object]], games: Sequence[EspnGame]
) -> list[CallResult]:
    """The bets among ``calls`` (rows of the scan database), matched to ESPN's games."""
    out = []
    for slug, row in calls.items():
        if not row.get("token_id"):
            continue
        start = datetime.fromisoformat(str(row["start"]))
        label = str(row["label"])
        line = float(label.split()[-1])
        side = "over" if "大" in label.split()[0] else "under"
        game = espn_game(slug, start, games)
        final = None
        if game is not None and game.completed and game.home_score is not None:
            final = game.home_score + (game.away_score or 0)
        close = game.line.total if game is not None and game.line is not None else None
        out.append(
            CallResult(
                game=slug,
                taken_at=datetime.fromisoformat(str(row["taken_at"])),
                start=start,
                label=label,
                line=line,
                side=side,
                avg_price=float(row["avg_price"]),  # type: ignore[arg-type]
                shares=float(row["shares"]),  # type: ignore[arg-type]
                stake=float(row["stake"]),  # type: ignore[arg-type]
                polymarket=float(row["polymarket"]),  # type: ignore[arg-type]
                close=close,
                final=final,
            )
        )
    return sorted(out, key=lambda r: (r.start, r.game))


def results_markdown(
    results: Sequence[CallResult],
    calls: int,
    tz: tzinfo,
    *,
    heading: str = "## 总分新模型模拟盘的成绩（只记录，不建议下注）",
) -> str:
    """The review's section on totals model B's advice (or its version with the player model)."""
    from .teams import matchup

    out = [heading, ""]
    if not results:
        out.append(f"判断过 {calls} 场比赛，还没有模拟下注。")
        return "\n".join(out)
    done = [r for r in results if r.won is not None]
    if done:
        staked = sum(r.stake for r in done)
        profit = sum(r.profit or 0.0 for r in done)
        wins = sum(1 for r in done if r.won)
        out.append(
            f"判断过 {calls} 场比赛，模拟下注 {len(results)} 笔；已结束 {len(done)} 笔，赢 {wins} 笔，"
            f"按模拟的成交价和金额盈亏 {profit:+,.0f} 美元（下注 {staked:,.0f} 美元，回报 {profit / staked:+.1%}）。"
            "场次很少的时候，这个数说明不了什么。"
        )
    else:
        out.append(f"判断过 {calls} 场比赛，模拟下注 {len(results)} 笔，都还没结束。")
    out += [
        "",
        "| 比赛 | 开赛 | 买了什么 | 均价 | 金额 | 当时 Polymarket 总分 | 收盘总分 | 实际总分 | 结果 | 盈亏 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        parts = r.game.split("-")
        game = matchup(parts[1], parts[2]) if len(parts) > 3 else r.game
        outcome = "未结束" if r.won is None else ("赢" if r.won else "输")
        out.append(
            f"| {game} | {r.start.astimezone(tz).strftime('%m-%d %H:%M')} | {r.label} | "
            f"{r.avg_price:.2f} | {r.stake:.0f} | {r.polymarket:.1f} | "
            f"{'' if r.close is None else f'{r.close:.1f}'} | {'' if r.final is None else r.final} | "
            f"{outcome} | {'' if r.profit is None else f'{r.profit:+.0f}'} |"
        )
    return "\n".join(out)
