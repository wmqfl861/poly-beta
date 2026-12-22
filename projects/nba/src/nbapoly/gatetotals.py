"""Totals model B: its two registered tests (``docs/preregistration/totals-b.md``).

Both are scored on games from :data:`TEST_FIRST` to :data:`TEST_LAST` only,
none of which had been played when the model was frozen.

* **Gate 1.** With the line-up each game actually had, the model's total is
  no further than :data:`MAX_RMS` points (root mean square) from the closing
  total, and no further from the final scores than the first version's.
* **Gate 2.** At the first scheduled scan from 36 hours to 1 hour before
  tip-off at which Polymarket's total can be read from a real ladder
  (:func:`read_total`, as amended before the test began), the model (as it stood then,
  with the players out by the injury report known then) foresees where the
  sportsbook's closing total ends up: correlation of predicted and actual moves
  at least :data:`MIN_CORRELATION`, bets on at least :data:`MIN_BET_SHARE` of
  the games, and an average closing-line value of at least :data:`MIN_CLV`
  points. The movement model is that of gate 2 for spreads
  (:func:`nbapoly.gate2.walk_forward`), fitted on every earlier game
  Polymarket priced since 2025-11-25.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime
from statistics import NormalDist
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from . import gate2
from .availability import ABSENT
from .espn import PlayerBox
from .gamemodel import Closing, GameRow, HistoryData
from .minutes import Knowledge
from .totals import EarlyForecast, TotalsRun, rms, run_totals

#: The registered test: games of these US days (both included).
TEST_FIRST = date(2026, 12, 7)
TEST_LAST = date(2027, 2, 6)
#: Polymarket's totals: spread of the final total around its centre, for reading a rung.
TOTAL_SD = 17.5
#: Rungs whose reading is this far from the median make the ladder unsound.
TOTAL_SOUND = 2.0
#: A ladder is read only where it is real (amended before the test began; see the
#: registration's change log): at least this many lines priced 0.30 to 0.70 ...
MIN_RUNGS = 3
#: ... at least this many points apart, their prices falling as the line rises,
#: every reading within :data:`TOTAL_SOUND` of the median ...
MIN_SPAN = 3.0
#: ... and the readings rising or falling by no more than this many points a point
#: of line. A newly listed ladder often quotes the same price on every line (bid
#: 0.01, ask 0.99: a middle of 0.50), or only offers (bid 0.01, ask 0.6x: a middle
#: near 0.33); its readings then move with the line, where a real ladder's stay put.
MAX_SLOPE = 0.4
#: Bet when the predicted move is at least this many points: the bar for the average
#: closing-line value. Chosen on the games before 2026-12-07 (1.0 to 3.0 compared,
#: ``docs/results/totals-b.md``); the cost of a bet is about 1.0 point.
THRESHOLD = 2.0
#: Fewer games than this in the window and the verdict waits (a lockout, say).
MIN_GAMES = 300
#: Gate 1.
MAX_RMS = 3.5
#: Gate 2.
MIN_CORRELATION = 0.35
MIN_BET_SHARE = 0.10
MIN_CLV = 2.0
#: Polymarket's totals were fetched from here (the cases the movement model learns from).
LADDERS_FROM = gate2.FIRST_DAY


# --- gate 1 ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Gate1Score:
    games: int
    rms_close: float
    rms_result: float
    v1_rms_result: float
    v1_rms_close: float

    @property
    def passes(self) -> bool:
        return (
            self.games > 0 and self.rms_close <= MAX_RMS and self.rms_result <= self.v1_rms_result
        )


def in_window(game: GameRow, first: date, last: date) -> bool:
    return game.season_type in (2, 3) and first <= game.day <= last


def gate1_score(
    run: TotalsRun,
    closing: Mapping[str, Closing],
    v1: Mapping[str, tuple[float, float]],
    first: date = TEST_FIRST,
    last: date = TEST_LAST,
) -> Gate1Score:
    close, result, v1_result, v1_close = [], [], [], []
    for f in run.forecasts:
        g = f.game
        line = closing.get(g.espn_id)
        if (
            not in_window(g, first, last)
            or line is None
            or f.total is None
            or not f.lineup_known
            or g.espn_id not in v1
        ):
            continue
        final = g.home_score + g.away_score
        close.append(f.total - line.total)
        result.append(f.total - final)
        v1_result.append(v1[g.espn_id][1] - final)
        v1_close.append(v1[g.espn_id][1] - line.total)
    return Gate1Score(len(close), rms(close), rms(result), rms(v1_result), rms(v1_close))


# --- gate 2 ---------------------------------------------------------------------------------


_Z = NormalDist().inv_cdf


def read_total(prices: Iterable[tuple[float, float]]) -> float | None:
    """Polymarket's total from (line, price of the over) pairs; None unless the ladder is real.

    The lines priced 0.30 to 0.70 must number at least :data:`MIN_RUNGS`, span
    at least :data:`MIN_SPAN` points, and be priced lower the higher the line.
    Their readings (each line plus :data:`TOTAL_SD` times the normal quantile
    of its price) must all lie within :data:`TOTAL_SOUND` of their median, with
    a fitted slope against the line within :data:`MAX_SLOPE`. The total is then
    read as gate 2 reads a line (:func:`nbapoly.gate2.read_line`): the median.
    """
    low, high = gate2.CENTRAL_PRICES
    central = sorted((line, price) for line, price in prices if low <= price <= high)
    if len(central) < MIN_RUNGS:
        return None
    lines = np.array([line for line, _ in central])
    if lines.max() - lines.min() < MIN_SPAN - 1e-9:
        return None
    if any(higher[1] >= lower[1] for lower, higher in zip(central, central[1:])):
        return None
    readings = np.array([line + TOTAL_SD * _Z(price) for line, price in central])
    if np.abs(readings - np.median(readings)).max() > TOTAL_SOUND + 1e-9:
        return None
    if abs(float(np.polyfit(lines, readings, 1)[0])) > MAX_SLOPE:
        return None
    return gate2.read_line(central, sd=TOTAL_SD, sound=TOTAL_SOUND)


def total_at(ladder: gate2.Ladder, moment: datetime) -> float | None:
    """Polymarket's total at ``moment`` from the ladder's price records, if it can be read."""
    prices = []
    for rung in ladder.rungs:
        price = gate2.price_at(ladder.history.get(rung.token) or (), moment)
        if price is not None:
            prices.append((rung.line, price))
    return read_total(prices)


def first_total(ladder: gate2.Ladder) -> tuple[datetime, float] | None:
    """The first scan at which a totals ladder can be read, and Polymarket's total then."""
    for moment in gate2.scans_between(ladder.start - gate2.HISTORY, ladder.start - gate2.LAST_BET):
        total = total_at(ladder, moment)
        if total is not None:
            return moment, total
    return None


def absent_from(knowledge: Knowledge) -> Callable[[GameRow, str, datetime], set[str]]:
    """Players out or doubtful for ``game`` by the injury report known at ``moment``."""

    def absent(game: GameRow, team: str, moment: datetime) -> set[str]:
        state, listed = knowledge.listing(game, team, moment)
        if state != "listed":
            return set()
        return {athlete for athlete, (status, _kind) in listed.items() if status in ABSENT}

    return absent


@dataclass(frozen=True)
class Gate2Score:
    games: int
    correlation: float
    bets: int
    clv: float
    clv_error: float

    @property
    def bet_share(self) -> float:
        return self.bets / self.games if self.games else 0.0

    @property
    def passes(self) -> bool:
        return (
            self.games > 2
            and self.correlation >= MIN_CORRELATION
            and self.bet_share >= MIN_BET_SHARE
            and self.clv >= MIN_CLV
        )


def clv(p: gate2.Predicted) -> float:
    return math.copysign(1.0, p.move) * p.case.move


def gate2_score(predicted: Sequence[gate2.Predicted]) -> Gate2Score:
    moves = np.array([p.case.move for p in predicted])
    guesses = np.array([p.move for p in predicted])
    correlation = float(np.corrcoef(guesses, moves)[0, 1]) if len(predicted) > 2 else float("nan")
    bets = [p for p in predicted if abs(p.move) >= THRESHOLD]
    mean = float(np.mean([clv(p) for p in bets])) if bets else float("nan")
    return Gate2Score(len(predicted), correlation, len(bets), mean, _clustered(bets))


def _clustered(bets: Sequence[gate2.Predicted]) -> float:
    """Standard error of the mean closing-line value, bets of one game day as one cluster."""
    if len(bets) < 2:
        return float("nan")
    values = np.array([clv(p) for p in bets])
    mean = values.mean()
    clusters: dict[date, float] = {}
    for p, v in zip(bets, values):
        clusters[p.case.game.day] = clusters.get(p.case.game.day, 0.0) + (v - mean)
    n, g = len(values), len(clusters)
    return math.sqrt(sum(s * s for s in clusters.values()) / n**2 * (g / max(g - 1, 1)))


# --- both, on one run -----------------------------------------------------------------------


@dataclass
class TotalsGates:
    first: date
    last: date
    gate1: Gate1Score
    gate2: Gate2Score
    counts: dict[str, int]
    cases: list[gate2.Case]
    predicted: list[gate2.Predicted]  # every case the movement model predicted
    scored: list[gate2.Predicted]  # those in the window
    early: list[EarlyForecast]


def run_gates(
    data: HistoryData,
    closing: Mapping[str, Closing],
    boxes: Mapping[str, Sequence[PlayerBox]],
    v1: Mapping[str, tuple[float, float]],
    knowledge: Knowledge,
    ladders: Sequence[gate2.Ladder],
    first: date = TEST_FIRST,
    last: date = TEST_LAST,
) -> TotalsGates:
    counts = {"unmatched": 0, "outside": 0, "no_close": 0, "unreadable": 0}
    targets: list[tuple[GameRow, datetime]] = []
    lines: dict[str, float] = {}
    for ladder in ladders:
        game = gate2.match_game(ladder, data.games)
        if game is None:
            counts["unmatched"] += 1
            continue
        if game.season_type not in (2, 3) or not LADDERS_FROM <= game.day <= last:
            counts["outside"] += 1
            continue
        if game.espn_id not in closing:
            counts["no_close"] += 1
            continue
        bet = first_total(ladder)
        if bet is None:
            counts["unreadable"] += 1
            continue
        targets.append((game, bet[0]))
        lines[game.espn_id] = bet[1]
    run = run_totals(
        data,
        closing,
        boxes,
        until=last,
        targets=targets,
        known_through=gate2.known_through(data),
        absent=absent_from(knowledge),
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
        if e.total is not None
    ]
    predicted = gate2.walk_forward(cases)
    scored = [p for p in predicted if in_window(p.case.game, first, last)]
    return TotalsGates(
        first=first,
        last=last,
        gate1=gate1_score(run, closing, v1, first, last),
        gate2=gate2_score(scored),
        counts=counts,
        cases=cases,
        predicted=predicted,
        scored=scored,
        early=run.early,
    )


def markdown(result: TotalsGates, *, development: bool = False) -> str:
    g1, g2 = result.gate1, result.gate2
    passed1, passed2 = g1.passes, g2.passes
    out = []
    if development:
        out += [
            "**开发期试跑，不是检验。** 这些比赛在建模时都看过，成绩只说明模型在已知比赛上的样子，"
            "不能当作通过的证据。登记的检验只用 2026-12-07 以后的新比赛。",
            "",
        ]
    out += [
        f"比赛：美国比赛日 {result.first} 到 {result.last} 的常规赛和季后赛。",
        "",
        "## 关卡 1：离收盘总分多远（按当晚实际阵容）",
        "",
        "| 比赛 | 离收盘总分（≤ 3.5） | 对赛果 | 第一版对赛果（不能更小） | 第一版离收盘总分（参考） | 结论 |",
        "|---|---|---|---|---|---|",
        f"| {g1.games} | {g1.rms_close:.2f} | {g1.rms_result:.2f} | {g1.v1_rms_result:.2f} | "
        f"{g1.v1_rms_close:.2f} | {'达标' if passed1 else '不达标'} |",
        "",
        "## 关卡 2：能不能预见 Polymarket 总分早盘往哪走",
        "",
        "| 评分场次 | 相关系数（≥ 0.35） | 下注场次 | 下注占比（≥ 10%） | 平均收盘价优势（≥ 2.0 分） | 结论 |",
        "|---|---|---|---|---|---|",
        f"| {g2.games} | {g2.correlation:.3f} | {g2.bets} | {g2.bet_share:.1%} | "
        f"{g2.clv:+.2f} ± {g2.clv_error:.2f} | {'达标' if passed2 else '不达标'} |",
        "",
        "收盘价优势的标准误差把同一比赛日的下注算作一组。",
    ]
    c = result.counts
    leads = [(p.case.game.start - p.case.moment).total_seconds() / 3600 for p in result.scored]
    out += [
        "",
        f"- Polymarket 总分盘口：对不上 ESPN 比赛 {c['unmatched']} 场，不在范围内 {c['outside']} 场，"
        f"没有收盘线 {c['no_close']} 场，开赛前 36 到 1 小时之间读不出主盘 {c['unreadable']} 场。",
        f"- 走势模型用 {len(result.cases)} 场有下注时刻的比赛按月向前拟合（2025-11-25 起），"
        f"评分 {g2.games} 场。",
    ]
    if leads:
        out.append(
            f"- 下注时刻在开赛前 {np.percentile(leads, 10):.1f} / {np.median(leads):.1f} / "
            f"{np.percentile(leads, 90):.1f} 小时（10% / 中位数 / 90%）。"
        )
    if not development:
        if g1.games < MIN_GAMES:
            verdict = (
                f"评分期只有 {g1.games} 场有收盘总分和技术统计的比赛，不到 {MIN_GAMES} 场："
                "按登记推迟判定，这一次不算。"
            )
        elif passed1 and passed2:
            verdict = "两关都通过，总分进入阶段 3（模拟盘）。"
        elif not passed1:
            verdict = "关卡 1 没过，总分停在关卡 1。"
        else:
            verdict = "关卡 1 通过、关卡 2 没过，总分停在关卡 2。"
        out = ["## 结论", "", verdict, ""] + out
    return "\n".join(out)
