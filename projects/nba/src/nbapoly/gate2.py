"""Gate 2 for spreads: does the model foresee where Polymarket's early line goes?

``docs/preregistration/gate2.md`` registers the test; this module carries it out.

1. **Bet time.** For every game with a Polymarket spread ladder, the first
   scheduled scan (:mod:`nbapoly.schedule`) from 36 hours before tip-off (the
   start of the stored price history) to 1 hour before, at which the ladder
   gives a readable main line. The second try
   (``docs/preregistration/gate2-lists.md``) also waits until the injury report
   known at the scan has both teams' lists for the game.
2. **Polymarket's line** at that moment: each rung priced between 0.30 and
   0.70 says where Polymarket centres the home margin, given a normal spread of
   12.5 points around it; the median is believed, with the same soundness check
   as gate 0 and the first version.
3. **The model's line** at that moment: the game model of gate 1 (its settings
   frozen) as it stood after the last day whose games had all started 3 hours
   before the bet, with tonight's minutes from layer 1 (:mod:`nbapoly.minutes`):
   each player's chance of playing times his minutes, the doubtful regulars
   played and benched in turn.
4. **The move**: the sportsbook's closing margin minus Polymarket's line. The
   movement model predicts it from the model's line minus Polymarket's and
   which side is on a back-to-back, refitted at the start of every month on
   the games before.
5. **The score**, season by season: the correlation of predicted and actual
   moves, how many games the rule bets, and the average closing-line value of
   the bets in points.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import NormalDist, median
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from .gamemodel import Closing, GameModel, GameRow, HistoryData, ModelSettings, run
from .minutes import Knowledge, PlayModel, scenarios
from .schedule import scans_between

#: Settings of the game model chosen at gate 1 (docs/results/gate1.md).
GATE1_SETTINGS = ModelSettings(player_half_life=20, prior_poss=500, ridge=10, team_half_life=10)
#: Rungs priced in here are read (the scanner's own range).
CENTRAL_PRICES = (0.30, 0.70)
#: Spread of the home margin around Polymarket's centre, for reading a rung.
MARGIN_SD = 12.5
#: Rungs whose reading is this far from the median make the ladder unsound.
SOUND = 1.5
#: A price older than this is not a price at that moment.
MAX_AGE = timedelta(minutes=30)
#: The stored price history begins this long before tip-off.
HISTORY = timedelta(hours=36)
LAST_BET = timedelta(hours=1)
RESULT_DELAY = timedelta(hours=3)
#: The scored period: Polymarket spread ladders were fetched from here.
FIRST_DAY = date(2025, 11, 25)
LAST_DAY = date(2026, 12, 6)
#: The movement model is first fitted when this many earlier games are scored.
MIN_FIT = 150
RIDGE = 1.0
#: Bet when the predicted move is at least this many points (cost 0.7 + 1 point of a percent).
THRESHOLD = 1.0
#: The bar, each season on its own.
MIN_CORRELATION = 0.35
MIN_BET_SHARE = 0.10
MIN_CLV = 1.4

_Z = NormalDist().inv_cdf


# --- Polymarket's ladders ------------------------------------------------------------


@dataclass(frozen=True)
class Rung:
    line: float  # home margin line: the home side wins when the margin is above it
    token: str  # the home side's token


@dataclass(frozen=True)
class Ladder:
    slug: str
    away: str
    home: str
    start: datetime
    rungs: tuple[Rung, ...]
    #: token -> (timestamp, price) pairs, oldest first.
    history: Mapping[str, Sequence[Sequence[float]]]
    created: datetime | None


def load_ladders(listed_path: str | Path, history_path: str | Path) -> list[Ladder]:
    """The spread ladders saved by ``analysis-v2/spreads_fetch.py`` (``early_spreads.tar.gz``)."""
    listed = json.loads(Path(listed_path).read_text())["markets"]
    by_game: dict[str, list[dict]] = {}
    for record in listed.values():
        by_game.setdefault(record["game"], []).append(record)
    out = []
    with Path(history_path).open() as file:
        for raw in file:
            entry = json.loads(raw)
            records = by_game.get(entry["game"])
            if not records:
                continue
            first = records[0]
            created = [datetime.fromisoformat(r["created"]) for r in records if r.get("created")]
            out.append(
                Ladder(
                    slug=entry["game"],
                    away=first["away"],
                    home=first["home"],
                    start=datetime.fromisoformat(first["start"]),
                    rungs=tuple(
                        Rung(float(r["line"]), r["over"])
                        for r in sorted(records, key=lambda r: r["line"])
                    ),
                    history=entry["history"],
                    created=min(created) if created else None,
                )
            )
    return out


def price_at(history: Sequence[Sequence[float]], moment: datetime) -> float | None:
    stamp = moment.timestamp()
    index = bisect_right(history, stamp, key=lambda point: point[0])
    if index == 0:
        return None
    at, price = history[index - 1]
    return float(price) if stamp - at <= MAX_AGE.total_seconds() else None


def read_line(
    prices: Iterable[tuple[float, float]], *, sd: float = MARGIN_SD, sound: float = SOUND
) -> float | None:
    """Polymarket's line from (line, price of the side above it) pairs, or None.

    For spreads the line is the home margin and the side is the home side;
    for totals (``nbapoly.gatetotals``) the line is the total and the side is
    the over, read with that market's own ``sd`` and ``sound``.
    """
    readings = [
        line + sd * _Z(price)
        for line, price in prices
        if CENTRAL_PRICES[0] <= price <= CENTRAL_PRICES[1]
    ]
    if not readings:
        return None
    centre = median(readings)
    if not any(abs(r - centre) <= sound for r in readings):
        return None
    return centre


def line_at(
    ladder: Ladder, moment: datetime, *, sd: float = MARGIN_SD, sound: float = SOUND
) -> float | None:
    prices = []
    for rung in ladder.rungs:
        price = price_at(ladder.history.get(rung.token) or (), moment)
        if price is not None:
            prices.append((rung.line, price))
    return read_line(prices, sd=sd, sound=sound)


def first_bet(
    ladder: Ladder, *, sd: float = MARGIN_SD, sound: float = SOUND
) -> tuple[datetime, float] | None:
    """The first scan at which the ladder can be read, and Polymarket's line then."""
    for moment in scans_between(ladder.start - HISTORY, ladder.start - LAST_BET):
        line = line_at(ladder, moment, sd=sd, sound=sound)
        if line is not None:
            return moment, line
    return None


#: When to bet: at the first scan with a readable ladder (the registered test), or
#: at the first such scan after both teams' injury lists are in (the second try).
BET_RULES = ("first", "lists")


def lists_in(knowledge: Knowledge, game: GameRow, moment: datetime) -> bool:
    """Whether the report known at ``moment`` has both teams' lists for ``game``.

    The game must be on the report and neither team marked as not yet
    submitted; a team with no line at all for a game on the report has sent an
    empty list (as layer 1 reads it).
    """
    return all(
        knowledge.listing(game, team, moment)[0] == "listed" for team in (game.home, game.away)
    )


def bet_after_lists(
    ladder: Ladder, game: GameRow, knowledge: Knowledge
) -> tuple[str, tuple[datetime, float] | None]:
    """The first scan with both teams' lists in and a readable ladder, and Polymarket's line then.

    Returns ``("ok", (moment, line))``; ``("no_lists", None)`` when the lists
    were never both in before the last bet; ``("unreadable", None)`` when they
    were, but the ladder could not be read at any scan from then on.
    """
    seen = False
    for moment in scans_between(ladder.start - HISTORY, ladder.start - LAST_BET):
        if not lists_in(knowledge, game, moment):
            continue
        seen = True
        line = line_at(ladder, moment)
        if line is not None:
            return "ok", (moment, line)
    return ("unreadable" if seen else "no_lists"), None


def match_game(ladder: Ladder, games: Sequence[GameRow]) -> GameRow | None:
    """The game a ladder is about: same teams, tip-off within 6 hours."""
    found = [
        g
        for g in games
        if g.home == ladder.home
        and g.away == ladder.away
        and abs((g.start - ladder.start).total_seconds()) <= 6 * 3600
    ]
    return found[0] if len(found) == 1 else None


# --- the model at the moment of the bet --------------------------------------------------


def known_through(data: HistoryData) -> Callable[[datetime], date | None]:
    """For a moment: the last game day all of whose games had started 3 hours before it."""
    last_start: dict[date, datetime] = {}
    for game in data.games:
        day = game.day
        if day not in last_start or game.start > last_start[day]:
            last_start[day] = game.start
    days = sorted(last_start)
    # A later day can end earlier than an earlier one only in odd cases; keep it monotone.
    ends: list[datetime] = []
    for day in days:
        end = last_start[day]
        ends.append(max(end, ends[-1]) if ends else end)

    def through(moment: datetime) -> date | None:
        index = bisect_right(ends, moment - RESULT_DELAY)
        return days[index - 1] if index else None

    return through


@dataclass(frozen=True)
class BetTimeForecast:
    game: GameRow
    moment: datetime
    margin: float  # the model's expected home margin, doubtful regulars played and benched in turn
    margin_expected_minutes: float  # with everyone at chance times minutes
    scenarios: int


def bet_time_forecasts(
    data: HistoryData,
    closing: Mapping[str, Closing],
    knowledge: Knowledge,
    play: PlayModel,
    targets: Sequence[tuple[GameRow, datetime]],
    settings: ModelSettings = GATE1_SETTINGS,
) -> list[BetTimeForecast]:
    """The model's line for each (game, moment), as it stood at that moment."""
    through = known_through(data)
    game_days = sorted({g.day for g in data.games})
    waiting: dict[date, list[tuple[GameRow, datetime]]] = {}
    for game, moment in targets:
        last = through(moment)
        index = bisect_right(game_days, last) if last is not None else 0
        if index >= len(game_days):
            continue
        waiting.setdefault(game_days[index], []).append((game, moment))
    out: list[BetTimeForecast] = []
    until = max((g.day for g, _ in targets), default=None)

    def observe(day: date, model: GameModel) -> None:
        for game, moment in waiting.pop(day, []):
            out.append(_forecast(model, knowledge, play, game, moment))

    run(data, closing, settings, until=until, observe=observe)
    return out


def _forecast(
    model: GameModel, knowledge: Knowledge, play: PlayModel, game: GameRow, moment: datetime
) -> BetTimeForecast:
    home = [play.outlook(c) for c in knowledge.candidates(game, game.home, moment)]
    away = [play.outlook(c) for c in knowledge.candidates(game, game.away, moment)]
    ways = scenarios(home, away)
    margin = 0.0
    for probability, h, a in ways:
        f = model.features(game, lambda g, team, h=h, a=a: h if team == g.home else a)
        margin += probability * model.forecast(game, f).margin
    h_all = {o.athlete: o.chance * o.minutes for o in home if o.chance * o.minutes > 0}
    a_all = {o.athlete: o.chance * o.minutes for o in away if o.chance * o.minutes > 0}
    f = model.features(game, lambda g, team: h_all if team == g.home else a_all)
    return BetTimeForecast(game, moment, margin, model.forecast(game, f).margin, len(ways))


def b2b_difference(data: HistoryData) -> Callable[[GameRow], float]:
    """Away side on the second night of a back-to-back, minus the home side (1, 0 or -1)."""
    previous: dict[tuple[str, str], date] = {}
    last: dict[str, date] = {}
    for game in data.games:
        for team in (game.home, game.away):
            if team in last:
                previous[(team, game.espn_id)] = last[team]
            last[team] = game.day

    def b2b(team: str, game: GameRow) -> float:
        before = previous.get((team, game.espn_id))
        return 1.0 if before is not None and (game.day - before).days == 1 else 0.0

    return lambda game: b2b(game.away, game) - b2b(game.home, game)


# --- the movement model and the score ---------------------------------------------------------


@dataclass(frozen=True)
class Case:
    """One game at its bet time."""

    game: GameRow
    moment: datetime
    polymarket: float  # Polymarket's home margin line at the moment
    model: float  # the model's
    close: float  # the sportsbook's closing home margin line
    b2b: float

    @property
    def move(self) -> float:
        return self.close - self.polymarket

    def features(self) -> np.ndarray:
        return np.array([1.0, self.model - self.polymarket, self.b2b])


@dataclass(frozen=True)
class Predicted:
    case: Case
    move: float  # predicted

    @property
    def bet(self) -> bool:
        return abs(self.move) >= THRESHOLD

    @property
    def clv(self) -> float:
        """Points the bet's line beat the close by (negative when it did worse)."""
        return math.copysign(1.0, self.move) * self.case.move


def fit_movement(cases: Sequence[Case], ridge: float = RIDGE) -> np.ndarray:
    x = np.vstack([c.features() for c in cases])
    y = np.array([c.move for c in cases])
    penalty = np.diag([0.0] + [ridge] * (x.shape[1] - 1))
    return np.linalg.solve(x.T @ x + penalty, x.T @ y)


def walk_forward(cases: Sequence[Case]) -> list[Predicted]:
    """Predict each case's move from games that tipped off before its month began.

    The movement model is fitted again at the start of every month (UTC), on
    every case whose game had started by then; until there are
    :data:`MIN_FIT` of them, nothing is predicted.
    """
    ordered = sorted(cases, key=lambda c: (c.moment, c.game.espn_id))
    out = []
    month = None
    weights = None
    for case in ordered:
        key = (case.moment.year, case.moment.month)
        if key != month:
            month = key
            start = datetime(key[0], key[1], 1, tzinfo=timezone.utc)
            earlier = [c for c in ordered if c.game.start < start]
            weights = fit_movement(earlier) if len(earlier) >= MIN_FIT else None
        if weights is not None:
            out.append(Predicted(case, float(weights @ case.features())))
    return out


@dataclass(frozen=True)
class SeasonScore:
    season: int
    games: int
    correlation: float
    bets: int
    clv: float
    clv_error: float  # standard error, bets of one day counted together

    @property
    def bet_share(self) -> float:
        return self.bets / self.games if self.games else 0.0

    @property
    def passes(self) -> bool:
        return (
            self.correlation >= MIN_CORRELATION
            and self.bet_share >= MIN_BET_SHARE
            and self.clv >= MIN_CLV
        )


def score(predicted: Sequence[Predicted]) -> list[SeasonScore]:
    out = []
    for season in sorted({p.case.game.season for p in predicted}):
        rows = [p for p in predicted if p.case.game.season == season]
        moves = np.array([p.case.move for p in rows])
        guesses = np.array([p.move for p in rows])
        correlation = float(np.corrcoef(guesses, moves)[0, 1]) if len(rows) > 2 else float("nan")
        bets = [p for p in rows if p.bet]
        clv = float(np.mean([p.clv for p in bets])) if bets else float("nan")
        out.append(SeasonScore(season, len(rows), correlation, len(bets), clv, _clustered(bets)))
    return out


def _clustered(bets: Sequence[Predicted]) -> float:
    """Standard error of the mean closing-line value, bets of one game day as one cluster."""
    if len(bets) < 2:
        return float("nan")
    values = np.array([p.clv for p in bets])
    mean = values.mean()
    clusters: dict[date, float] = {}
    for p, v in zip(bets, values):
        clusters[p.case.game.day] = clusters.get(p.case.game.day, 0.0) + (v - mean)
    n, g = len(values), len(clusters)
    variance = sum(s * s for s in clusters.values()) / n**2 * (g / max(g - 1, 1))
    return math.sqrt(variance)


# --- putting it together ---------------------------------------------------------------------

#: Layer 1 is fitted on these seasons (2023-24, 2024-25) and then frozen.
TRAINING_SEASONS = (2024, 2025)
#: Scans this long before tip-off and later make layer 1's training rows.
TRAINING_WINDOW = timedelta(hours=48)


def training_moments(game: GameRow) -> list[datetime]:
    return list(scans_between(game.start - TRAINING_WINDOW, game.start - LAST_BET))


def frozen_play_model(data: HistoryData, knowledge: Knowledge) -> tuple[PlayModel, int]:
    """Layer 1's chance-of-playing model, fitted on the training seasons; and its row count."""
    from .gamemodel import lineup_known
    from .minutes import fit_play_model, training_rows

    games = [
        g
        for g in data.games
        if g.season in TRAINING_SEASONS and g.season_type in (2, 3) and lineup_known(data, g)
    ]
    x, y, _ = training_rows(knowledge, games, training_moments)
    return fit_play_model(x, y), len(y)


@dataclass
class Gate2:
    bet_at: str  # one of BET_RULES
    ladders: int
    counts: dict[str, int]
    cases: list[Case]
    forecasts: list[BetTimeForecast]
    predicted: list[Predicted]
    scores: list[SeasonScore]
    #: The same, the model's line with everyone at chance times minutes (a side result).
    plain_scores: list[SeasonScore]
    play: PlayModel
    play_rows: int


def run_gate2(
    data: HistoryData,
    closing: Mapping[str, Closing],
    knowledge: Knowledge,
    ladders: Sequence[Ladder],
    *,
    bet_at: str = "first",
    progress: Callable[[str], None] | None = None,
) -> Gate2:
    if bet_at not in BET_RULES:
        raise ValueError(f"bet_at must be one of {BET_RULES}, not {bet_at!r}")
    say = progress or (lambda line: None)
    play, rows = frozen_play_model(data, knowledge)
    say(f"layer 1 fitted on {rows} rows")
    counts = {"unmatched": 0, "outside": 0, "unreadable": 0, "no_close": 0, "no_lists": 0}
    targets: list[tuple[GameRow, datetime]] = []
    lines: dict[str, float] = {}
    for ladder in ladders:
        game = match_game(ladder, data.games)
        if game is None:
            counts["unmatched"] += 1
            continue
        if game.season_type not in (2, 3) or not FIRST_DAY <= game.day <= LAST_DAY:
            counts["outside"] += 1
            continue
        if game.espn_id not in closing:
            counts["no_close"] += 1
            continue
        if bet_at == "lists":
            outcome, bet = bet_after_lists(ladder, game, knowledge)
        else:
            bet = first_bet(ladder)
            outcome = "unreadable"
        if bet is None:
            counts[outcome] += 1
            continue
        targets.append((game, bet[0]))
        lines[game.espn_id] = bet[1]
    say(f"{len(targets)} games with a bet time")
    forecasts = bet_time_forecasts(data, closing, knowledge, play, targets)
    b2b = b2b_difference(data)

    def cases_of(margin: Callable[[BetTimeForecast], float]) -> list[Case]:
        return [
            Case(
                game=f.game,
                moment=f.moment,
                polymarket=lines[f.game.espn_id],
                model=margin(f),
                close=closing[f.game.espn_id].margin,
                b2b=b2b(f.game),
            )
            for f in forecasts
        ]

    cases = cases_of(lambda f: f.margin)
    predicted = walk_forward(cases)
    plain = walk_forward(cases_of(lambda f: f.margin_expected_minutes))
    return Gate2(
        bet_at=bet_at,
        ladders=len(ladders),
        counts=counts,
        cases=cases,
        forecasts=forecasts,
        predicted=predicted,
        scores=score(predicted),
        plain_scores=score(plain),
        play=play,
        play_rows=rows,
    )


def _season(year: int) -> str:
    return f"{year - 1}-{year % 100:02d}"


def scores_markdown(scores: Sequence[SeasonScore]) -> str:
    lines = [
        "| 赛季 | 评分场次 | 相关系数（≥ 0.35） | 下注场次 | 下注占比（≥ 10%） "
        "| 平均收盘价优势（≥ 1.4 分） | 结论 |",
        "|---|---|---|---|---|---|---|",
    ]
    for s in scores:
        lines.append(
            f"| {_season(s.season)} | {s.games} | {s.correlation:.3f} | {s.bets} | "
            f"{s.bet_share:.1%} | {s.clv:+.2f} ± {s.clv_error:.2f} | "
            f"{'达标' if s.passes else '不达标'} |"
        )
    return "\n".join(lines)


def gate2_markdown(result: Gate2) -> str:
    from .minutes import FEATURES

    passed = bool(result.scores) and all(s.passes for s in result.scores)
    c = result.counts
    lists = result.bet_at == "lists"
    if lists:
        rule = "下注时刻：两队这场的伤病名单都交了之后，第一次读得出主盘的扫描（第二次尝试）。"
        dropped = (
            f"两队名单到开赛前 1 小时还没齐 {c['no_lists']} 场，"
            f"名单齐了之后一直读不出主盘 {c['unreadable']} 场。"
        )
    else:
        rule = "下注时刻：开赛前 36 到 1 小时之间，第一次读得出主盘的扫描。"
        dropped = f"开赛前 36 到 1 小时之间没有一次扫描读得出主盘 {c['unreadable']} 场。"
    out = [
        "## 结论",
        "",
        f"让分{'（第二次尝试）' if lists else ''}{'通过' if passed else '没有通过'}关卡 2"
        + ("：两个赛季各自达标。" if passed else "：至少一个赛季有一项没达到标准。"),
        "",
        rule,
        "",
        "## 评分（按登记的规则）",
        "",
        scores_markdown(result.scores),
        "",
        "收盘价优势的标准误差把同一比赛日的下注算作一组。",
        "",
        "## 比赛",
        "",
        f"- Polymarket 让分盘口 {result.ladders} 场；对不上 ESPN 比赛 {c['unmatched']} 场，"
        f"不在评分期或不是常规赛和季后赛 {c['outside']} 场，没有收盘线 {c['no_close']} 场，"
        + dropped,
        f"- 有下注时刻的 {len(result.cases)} 场里，走势模型要先攒够 {MIN_FIT} 场才开始预测，"
        f"评分 {len(result.predicted)} 场。",
    ]
    leads = [(f.game.start - f.moment).total_seconds() / 3600 for f in result.forecasts]
    if leads:
        out.append(
            f"- 下注时刻在开赛前 {np.percentile(leads, 10):.1f} / {np.median(leads):.1f} / "
            f"{np.percentile(leads, 90):.1f} 小时（10% / 中位数 / 90%）。"
        )
    out += [
        "",
        "## 附带结果（不参与结论）",
        "",
        "比赛模型的线改用每名球员“出场概率 × 分钟”、不把成疑的主力分开算：",
        "",
        scores_markdown(result.plain_scores),
        "",
        f"出场模型（第 1 层）用 2023-24 和 2024-25 赛季的 {result.play_rows:,} 行拟合，系数：",
        "",
        "| 变量 | 系数 |",
        "|---|---|",
    ]
    out += [f"| {name} | {w:+.3f} |" for name, w in zip(FEATURES, result.play.weights)]
    return "\n".join(out)
