"""Price every Polymarket line of the upcoming games and pick out the bets.

Each game is anchored on a sportsbook's current spread and total: those two
lines fix the expected scores, the fitted score distribution turns them into a
fair probability for every other line, and each Polymarket outcome is then
judged against what it really costs to buy.

Why anchor on the sportsbook rather than on a model of our own: over the
1,069 games of 2025-26 that a closing line is on record for, a team-ratings
model missed the final margin by 14.8 points (root mean square) against 14.3
for the closing line, and over the 269 games of 2026-27 played by 2026-12-06
once the ratings had settled by 14.1 against 13.6. In neither season did it
add anything to the closing line in a regression, with or without the night's
line-up (``backtest.py``). Until a model beats that test, its opinion of the
main line is noise, and the useful question is whether Polymarket's many lines
are priced consistently with the best available main line.

A second anchor guards the first. The sportsbook line reaches us through a
free feed that may lag; if a player is ruled out, Polymarket's busiest lines
can move before the line we see does, and every outcome on the wrong side of
the news would then look cheap. So the expected scores are also fitted to
Polymarket's own central lines, and an outcome is priced at the lower of the
two probabilities. A bet has to look cheap whichever of the two is right.
When those central lines cannot be read there is no second anchor, and no
bet: quotes are thinnest just after news, which is when the sportsbook line
we see is most likely to be out of date. (All 70 game anchors archived on
2026-12-06, nine to seventeen hours before tip-off, had both.)

Injuries come in as a reason to wait, not as a correction. Both anchors
already price a doubtful player as some chance that he plays; the moment his
status is settled they jump, and whoever hears first trades against whoever
has not. So when the injury list leaves open a player whose absence would
move the game by more than the anchors normally differ (``players.py`` puts a
number on it), the game's bets are held until the list says which it is.
How a player stands for this particular game is read from the list's line of
news where it has one about the game, not from its status alone
(``availability.py``).

Since 2026-12-08 Ak prices without a sportsbook: the scheduled scans run with
``--own`` and anchor every game on our own model instead (``ownmodel.py``).
This module's sportsbook anchor is kept for scans run without it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from statistics import NormalDist, median
from typing import Any, Iterable, Mapping, Sequence

from .espn import BookLine, EspnGame, Injury
from .orderbook import OrderBook
from .players import Absence, Rotations, team_absences
from .polymarket import Game, Market
from .pricing import evaluate_market
from .recommend import Recommendation, Settings, apply_game_cap
from .scoredist import ScoreModel, ScoreSample, implied_by_lines, simulate
from .snapshot import Snapshot

#: A sportsbook game and a Polymarket game are the same game only if their
#: tip-off times agree this closely.
MAX_START_GAP = timedelta(hours=3)

#: Lines that say where the middle of a game's distribution is: quoted this
#: tightly, and priced inside this range.
CENTRAL_MAX_SPREAD = 0.04
CENTRAL_PRICES = (0.30, 0.70)

#: The two anchors normally agree to within a point. Gaps beyond these are
#: flagged: one side has probably not caught up with some news.
MAX_MARGIN_GAP = 1.5
MAX_TOTAL_GAP = 2.5

#: An undecided player whose absence would move the spread or the total by
#: this much holds the game's bets. The same sizes as the gaps above: a
#: swing the two anchors could not hide between them.
PENDING_MARGIN = MAX_MARGIN_GAP
PENDING_TOTAL = MAX_TOTAL_GAP

#: Why a bet is held when Polymarket's own central lines could not be read.
UNCHECKED = "Polymarket 的主盘报价不足，没有第二个基准可以核对"

_Z = NormalDist().inv_cdf


@dataclass(frozen=True)
class GameScan:
    game: Game
    start: datetime | None
    #: The sportsbook line the game was anchored on; None if it could not be.
    line: BookLine | None
    #: Expected regulation scores implied by that line.
    model: ScoreModel | None
    recommendations: list[Recommendation] = field(default_factory=list)
    #: Why the game was not priced, when it was not, or what to know about how it was.
    note: str | None = None
    #: Expected scores implied by Polymarket's own central lines; None when
    #: too few of them are quoted tightly.
    market_model: ScoreModel | None = None
    #: Points by which Polymarket's central lines put the home margin, and the
    #: total, above the sportsbook's.
    margin_gap: float | None = None
    total_gap: float | None = None
    #: The two teams' players on the injury list, away side first, each with
    #: what his absence costs; empty when the scan was given no injury list
    #: or no rotations to value it with.
    absences: tuple[Absence, ...] = ()
    #: The bets this game would have had, as they stood before it was held,
    #: and why it was: kept so that a later look can tell what holding cost.
    held: tuple[Recommendation, ...] = ()
    held_reason: str | None = None
    #: Priced from our own model instead of a sportsbook (``ownmodel.scan_own``):
    #: the model and how far Polymarket's main lines sat from it
    #: (``ownmodel.OwnGame``). ``line`` is then None, ``model`` the fair
    #: distribution, and the gaps Polymarket's lines less the fair value.
    own: Any = None

    @property
    def disputed(self) -> bool:
        """Whether the two anchors disagree by more than they normally do."""
        return (self.margin_gap is not None and abs(self.margin_gap) > MAX_MARGIN_GAP) or (
            self.total_gap is not None and abs(self.total_gap) > MAX_TOTAL_GAP
        )

    @property
    def pending(self) -> tuple[Absence, ...]:
        """Players whose status is open and who would move this game if they sat."""
        return tuple(absence for absence in self.absences if _decisive(absence))


@dataclass(frozen=True)
class Scan:
    taken_at: datetime
    games: list[GameScan]

    @property
    def recommendations(self) -> list[Recommendation]:
        return [rec for game in self.games for rec in game.recommendations]

    @property
    def bets(self) -> list[Recommendation]:
        return [rec for rec in self.recommendations if rec.action == "bet"]

    def closest(self, count: int = 5) -> list[Recommendation]:
        """The outcomes offered furthest below their fair value, bets included.

        Ranked by ``raw_edge``: the fair probability minus the all-in cost of
        the best ask, whatever the state of the rest of the book.
        """
        priced = [rec for rec in self.recommendations if rec.raw_edge is not None]
        return sorted(priced, key=lambda rec: -rec.raw_edge)[:count]  # type: ignore[operator]


def scan(
    snapshot: Snapshot,
    sportsbook: Iterable[EspnGame],
    settings: Settings = Settings(),
    *,
    simulations: int = 200_000,
    rotations: Rotations | None = None,
    injuries: Iterable[Injury] | None = None,
) -> Scan:
    """Evaluate every outcome in ``snapshot`` against sportsbook-anchored fair values.

    With ``rotations`` and ``injuries``, each game also carries what its
    listed players are worth, and a game waiting on a player who matters has
    its bets held.
    """
    lines = [game for game in sportsbook if game.line is not None]
    listed = list(injuries) if injuries is not None and rotations is not None else None
    by_game: dict[str, list[Market]] = {}
    for market in snapshot.markets:
        by_game.setdefault(market.game.slug, []).append(market)

    scanned: list[GameScan] = []
    for markets in by_game.values():
        game, start = markets[0].game, markets[0].start
        absences: tuple[Absence, ...] = ()
        if listed is not None and rotations is not None:
            absences = tuple(
                absence
                for team in (game.away, game.home)
                for absence in team_absences(rotations, team, listed, game_day(game))
            )
        match = _match(game, start, lines)
        if match is None or match.line is None:
            scanned.append(
                GameScan(
                    game, start, None, None, note="没有找到博彩公司的盘口线", absences=absences
                )
            )
            continue
        line = match.line
        if line.home_spread is None or line.total is None:
            scanned.append(
                GameScan(
                    game, start, line, None, note="博彩公司的让分或大小分缺失", absences=absences
                )
            )
            continue
        try:
            model = implied_by_lines(
                line.home_spread,
                line.total,
                p_home_cover=line.p_home_cover,
                p_over=line.p_over,
            )
        except ValueError as exc:
            scanned.append(
                GameScan(game, start, line, None, note=f"盘口线无法使用：{exc}", absences=absences)
            )
            continue
        sample = simulate(model, n=simulations, seed=0)
        views = [sample]
        fitted = fit_to_market(model, sample, markets, snapshot.books, simulations=simulations)
        note = None
        if fitted is None:
            market_model = margin_gap = total_gap = None
            note = "Polymarket 的主盘报价不足，只按博彩公司盘口定价，第一版不记模拟下注"
        else:
            market_model, market_sample, margin_gap, total_gap = fitted
            views.append(market_sample)
        anchored = GameScan(
            game,
            start,
            line,
            model,
            note=note,
            market_model=market_model,
            margin_gap=margin_gap,
            total_gap=total_gap,
            absences=absences,
        )
        scanned.append(price_game(anchored, views, markets, snapshot.books, settings))
    return Scan(taken_at=snapshot.taken_at, games=scanned)


def price_game(
    anchored: GameScan,
    views: Sequence[ScoreSample],
    markets: Iterable[Market],
    books: Mapping[str, OrderBook],
    settings: Settings,
) -> GameScan:
    """The first version's bets on a game, its anchors drawn as ``views``.

    Each outcome is priced at the lowest chance any view gives it, the game's
    stakes are capped, and the bets are held, with the reason, while a key
    player is undecided or Polymarket's own central lines could not be read.
    """
    recs = [rec for market in markets for rec in evaluate_market(views, market, books, settings)]
    priced = replace(
        anchored, recommendations=apply_game_cap(recs, settings), held=(), held_reason=None
    )
    reason = None
    if priced.pending:
        reason = _waiting_on(priced.pending)
    elif priced.market_model is None:
        reason = UNCHECKED
    if reason is not None:
        priced = replace(
            priced,
            recommendations=_held(priced.recommendations, reason),
            held=tuple(rec for rec in priced.recommendations if rec.action == "bet"),
            held_reason=reason,
        )
    return priced


def game_day(game: Game) -> date | None:
    """The day of ``game`` as the United States counts it, which is the date in its slug."""
    try:
        return date.fromisoformat(game.date)
    except ValueError:
        return None


def _decisive(absence: Absence) -> bool:
    """Whether the injury list leaves open a player who would move the game."""
    if not absence.undecided:
        return False
    return (absence.margin is not None and absence.margin >= PENDING_MARGIN) or (
        absence.total is not None and abs(absence.total) >= PENDING_TOTAL
    )


def swing_text(absence: Absence) -> str:
    """What a player's sitting out does to his game, in words; empty when it is not known."""
    if absence.margin is None or absence.total is None:
        return ""
    total = absence.total if abs(absence.total) >= 0.05 else 0.0  # no "-0.0"
    return f"让分 {absence.margin:.1f} 分，总分 {total:+.1f} 分"


def _waiting_on(pending: Iterable[Absence]) -> str:
    """Why a game's bets are held, naming whom the game is waiting on."""
    names = "、".join(f"{absence.injury.name}（{swing_text(absence)}）" for absence in pending)
    return f"关键球员状态未定，等消息：{names}"


def _held(recommendations: Iterable[Recommendation], reason: str) -> list[Recommendation]:
    """Turn a game's bets into passes for ``reason``."""
    return [
        replace(
            rec,
            action="pass",
            reasons=(reason,),
            shares=0.0,
            stake=0.0,
            avg_price=None,
            cost_per_share=None,
        )
        if rec.action == "bet"
        else rec
        for rec in recommendations
    ]


def central_mids(markets: Iterable[Market], books: Mapping[str, OrderBook]) -> dict[str, float]:
    """The middle of the book of each market's first outcome, where it is quoted tightly.

    These are the prices a centre can be read from; a wide book's middle is
    not a price.
    """
    mids: dict[str, float] = {}
    for market in markets:
        token = market.outcomes[0].token_id
        book = books.get(token)
        if book is None or book.mid is None or book.spread is None:
            continue
        if book.spread <= CENTRAL_MAX_SPREAD + 1e-9:
            mids[token] = book.mid
    return mids


def market_gap(
    model: ScoreModel,
    sample: ScoreSample,
    markets: Iterable[Market],
    books: Mapping[str, OrderBook],
) -> tuple[float | None, float | None]:
    """How far Polymarket's central lines sit from ``model``, in points.

    Returns the gap in home margin and the gap in total; positive means
    Polymarket expects more than the model does. Each central line gives one
    reading, and the median reading is taken, so a single odd quote changes
    nothing. A gap is None when no line of that kind is central.
    """
    markets = list(markets)
    return price_gap(model, sample, markets, central_mids(markets, books))


def price_gap(
    model: ScoreModel,
    sample: ScoreSample,
    markets: Iterable[Market],
    prices: Mapping[str, float],
) -> tuple[float | None, float | None]:
    """``market_gap`` from prices already known to be prices.

    ``prices`` gives the price of a market's first outcome by its token; a
    market without one, or priced away from the middle, gives no reading.
    """
    margin: list[float] = []
    total: list[float] = []
    low, high = CENTRAL_PRICES
    for market in markets:
        if market.kind not in ("spread", "total"):
            continue
        outcome = market.outcomes[0]
        price = prices.get(outcome.token_id)
        if price is None or not low <= price <= high:
            continue
        if market.kind == "spread":
            if outcome.team is None:
                continue
            fair = sample.cover(outcome.team, outcome.line).win
            shift = model.margin_sd * (_Z(price) - _Z(_inside(fair)))
            margin.append(shift if outcome.team == "home" else -shift)
        else:
            over = outcome.direction == "over"
            fair = (sample.total_over if over else sample.total_under)(outcome.line).win
            shift = model.total_sd * (_Z(price) - _Z(_inside(fair)))
            total.append(shift if over else -shift)
    return (median(margin) if margin else None, median(total) if total else None)


def fit_to_market(
    model: ScoreModel,
    sample: ScoreSample,
    markets: list[Market],
    books: Mapping[str, OrderBook],
    *,
    simulations: int = 200_000,
    rounds: int = 4,
    tolerance: float = 0.02,
) -> tuple[ScoreModel, ScoreSample, float, float] | None:
    """Move the expected scores until Polymarket's own central lines are fair.

    Returns the moved model, a sample of it, and how far it had to move in
    home margin and in total (points, positive when Polymarket expects more).
    None when Polymarket has no central spread line or no central total line.
    """
    return fit_to_prices(
        model,
        sample,
        markets,
        central_mids(markets, books),
        simulations=simulations,
        rounds=rounds,
        tolerance=tolerance,
    )


def fit_to_prices(
    model: ScoreModel,
    sample: ScoreSample,
    markets: list[Market],
    prices: Mapping[str, float],
    *,
    simulations: int = 200_000,
    rounds: int = 4,
    tolerance: float = 0.02,
) -> tuple[ScoreModel, ScoreSample, float, float] | None:
    """``fit_to_market`` from prices already known to be prices (see ``price_gap``)."""
    fitted, fitted_sample = model, sample
    margin_gap = total_gap = 0.0
    for _ in range(rounds):
        step_margin, step_total = price_gap(fitted, fitted_sample, markets, prices)
        if step_margin is None or step_total is None:
            return None
        if abs(step_margin) <= tolerance and abs(step_total) <= tolerance:
            break
        margin_gap += step_margin
        total_gap += step_total
        mu_home = model.mu_home + (total_gap + margin_gap) / 2.0
        mu_away = model.mu_away + (total_gap - margin_gap) / 2.0
        if mu_home <= 1.0 or mu_away <= 1.0:
            return None
        fitted = replace(model, mu_home=mu_home, mu_away=mu_away)
        fitted_sample = simulate(fitted, n=simulations, seed=0)
    return fitted, fitted_sample, margin_gap, total_gap


def _inside(probability: float) -> float:
    """Keep a simulated probability off 0 and 1, where it has no z-score."""
    return min(max(probability, 1e-4), 1.0 - 1e-4)


def _match(game: Game, start: datetime | None, lines: list[EspnGame]) -> EspnGame | None:
    """The sportsbook game with the same two teams, home and away, at the same time."""
    for candidate in lines:
        if (candidate.away, candidate.home) != (game.away, game.home):
            continue
        if start is None or abs(candidate.start - start) <= MAX_START_GAP:
            return candidate
    return None
