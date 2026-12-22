"""Set what past scans said against what happened next.

A scan says of every outcome what it is worth and what it costs. Whether
that was worth anything shows afterwards, in two ways: where the price stood
at the last look before tip-off, and how the game ended. The first is the
sharper test. A result is one toss of a coin; the closing price is the
market's last word with everything known, and bets that keep beating it are
good bets whichever way the coins fell.

Two things are read from the archive:

* the bets as they were advised (``Store.record_bets``), each settled against
  its closing price and its result;
* every outcome of every scan, priced again by ``replay``, to ask what the
  few bets cannot answer for a long time: when the tool rates an outcome
  cheap, does its price go on to rise?
* the two anchors of every scan (``Store.anchors``), to ask which of them to
  believe when they differ: does Polymarket's own line go on to move to
  where the sportsbook's stood?

The last two read only the scans anchored on a sportsbook. From 2026-12-08
the scans are anchored on our own model's fair value instead
(``ownmodel.PROVIDER``): ``replay`` would take it for a sportsbook line and
price those scans as the first version, which they were not, and the gap
between that fair value and Polymarket is not the sportsbook's. Those scans
are counted (``Review.excluded``) and left out; their paper rule is settled
on its own (``ownmodel.results_markdown``).

The closing price is the middle of the book in the last minutes before the
scheduled tip-off, as Polymarket has it on record (``ingest_closes`` says
which minutes, and why not the very last); ``ingest`` fetches it once the
game is under way. Until it has, the middle of the book at the last scan
before tip-off stands in, which is only as near the close as that scan was:
an outcome whose last look was the scan itself then has no close at all.

A middle is a price only while the book is tight. Outcomes whose book at the
scan was wider than ``PRICED_SPREAD`` are left out, and so is the close of an
outcome whose last archived book was: Polymarket's record gives a middle
even to a book with one side empty.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Iterable, Literal, Mapping, Sequence

import numpy as np

from .espn import EspnGame
from .orderbook import EPS, OrderBook
from .ownmodel import PROVIDER as OWN_PROVIDER
from .polymarket import Game, Market, Outcome, came_true
from .recommend import Settings
from .replay import replay
from .scan import MAX_START_GAP, fit_to_prices
from .scoredist import ScoreModel, simulate
from .store import Anchor, LoggedBet, Store
from .types import MarketKind

#: Where the gap between fair value and cost is cut into bands, as probabilities.
EDGES = (-0.05, -0.03, -0.01, 0.0, 0.01, 0.03, 0.06)
#: Fewest games a slope is worked out from; below it the clustering means nothing.
MIN_GAMES = 5
#: The widest book whose middle is taken for a price. Polymarket draws the
#: same line: with bid and ask more than ten cents apart it stops showing
#: the middle and shows the last trade.
PRICED_SPREAD = 0.10

#: Where a closing price was read: Polymarket's record of the last minutes
#: before tip-off, or the last scan to look before it.
CloseSource = Literal["history", "scan"]

#: What an anchor says of a game: its expected home margin, and its expected total.
LineKind = Literal["margin", "total"]
#: A gap between the two anchors, in points, big enough to be worth a look on its own.
BIG_GAP = 1.0


def priced(book: OrderBook) -> bool:
    """Whether the middle of ``book`` can be called the outcome's price."""
    return book.spread is not None and book.spread <= PRICED_SPREAD + EPS


@dataclass(frozen=True)
class Entry:
    """One outcome as one scan priced it, and what became of it."""

    token_id: str
    game: str
    kind: MarketKind
    label: str
    taken_at: datetime
    start: datetime | None
    #: The scan's fair probability, the lower of its two anchors.
    fair: float
    #: Middle of the book at the scan.
    mid: float
    #: All-in cost per share of the smallest order; None if the book could not fill one.
    cost: float | None
    #: The closing price, when it stood and where it was read; None when
    #: there is none on record from after the scan.
    close: float | None = None
    close_at: datetime | None = None
    close_source: CloseSource | None = None
    #: Whether it won; None until the game is final.
    won: bool | None = None

    @property
    def gap(self) -> float | None:
        """Fair value minus cost: what the scan ranked outcomes by."""
        return None if self.cost is None else self.fair - self.cost

    @property
    def move(self) -> float | None:
        """How far the price went on to move by the close."""
        return None if self.close is None else self.close - self.mid


@dataclass(frozen=True)
class SettledBet:
    """A bet from the log, with its closing price and its result as far as they are known."""

    bet: LoggedBet
    start: datetime | None
    close: float | None = None
    close_at: datetime | None = None
    close_source: CloseSource | None = None
    won: bool | None = None
    #: Later scans that advised the same outcome again. The first advice is the bet.
    repeats: int = 0

    @property
    def beat_close(self) -> float | None:
        """Closing price minus the all-in cost paid, per share."""
        return None if self.close is None else self.close - self.bet.cost_per_share

    @property
    def profit(self) -> float | None:
        """USDC won or lost; None until the game is final."""
        if self.won is None:
            return None
        return self.bet.shares - self.bet.stake if self.won else -self.bet.stake


@dataclass(frozen=True)
class Band:
    """The entries whose gap fell between two edges, and how they fared."""

    low: float | None
    high: float | None
    entries: int
    games: int
    #: Entries with a closing price, their mean move to it, and the mean of
    #: closing price minus cost.
    closed: int
    move: float | None
    beat_close: float | None
    #: Entries of finished games, and the mean of payout minus cost.
    settled: int
    profit: float | None


@dataclass(frozen=True)
class Drift:
    """How much of the distance from price to fair value the price went on to cover.

    The slope of the move to the close on (fair value - price at the scan):
    0 if the scan's fair value said nothing the price did not, 1 if the price
    closed all the way to it. Outcomes of one game move together, and the same
    outcome is met in scan after scan, so the error is worked out from whole
    games, not from single entries.
    """

    slope: float
    error: float
    games: int
    entries: int


@dataclass(frozen=True)
class Following:
    """A gap between the two anchors at one scan, and what Polymarket did about it.

    When the sportsbook and Polymarket's own central lines disagree, one of
    them has not caught up with the other. Which one shows afterwards: if
    Polymarket's line closes where the sportsbook's stood, the sportsbook led
    and the gap was an opening; if it stays, the sportsbook line we saw was
    the stale one, or went on to come across itself.
    """

    game: str
    kind: LineKind
    taken_at: datetime
    #: The sportsbook's expectation minus Polymarket's at the scan, in points.
    gap: float
    #: How far Polymarket's went on to rise by the close, in points.
    move: float
    #: Where Polymarket's closing line was read.
    source: CloseSource

    @property
    def followed(self) -> float:
        """Points Polymarket moved toward where the sportsbook stood; negative if away."""
        return self.move if self.gap >= 0 else -self.move


@dataclass(frozen=True)
class Review:
    #: Scans priced again: those anchored on a sportsbook.
    scans: int
    entries: list[Entry]
    bets: list[SettledBet]
    #: Bets the scans held back, settled the same way: what holding cost or saved.
    held: list[SettledBet]
    #: Every scan's gap between the anchors, margin and total, with what followed.
    followings: list[Following] = field(default_factory=list)
    #: Scans of the same stretch anchored on our own model: neither priced again nor followed.
    excluded: int = 0

    @property
    def bands(self) -> list[Band]:
        return bands(self.entries)

    @property
    def drift(self) -> Drift | None:
        return drift(self.entries)

    def lead(self, kind: LineKind) -> Drift | None:
        """Share of a gap between the anchors that Polymarket had closed by the close.

        The slope of ``Following.move`` on ``Following.gap``: near 1 if
        Polymarket ends up where the sportsbook was, near 0 if it does not
        budge. None with too few games.
        """
        mine = [following for following in self.followings if following.kind == kind]
        return _slope_by_game([(f.game, f.gap, f.move) for f in mine])


def review(
    store: Store,
    settings: Settings = Settings(),
    *,
    simulations: int = 200_000,
    since: datetime | None = None,
) -> Review:
    """Everything on record since ``since`` (or from the start), set against what followed.

    Only the scans anchored on a sportsbook are priced again and followed; the
    rest are counted in ``Review.excluded``.
    """

    def kept(moments: list[datetime]) -> list[datetime]:
        return [taken_at for taken_at in moments if since is None or taken_at >= since]

    every = kept(store.scan_times())
    times = kept(store.scan_times(excluding=OWN_PROVIDER))
    final = _finals(store)
    closing = _Closing(store)
    found: list[Entry] = []
    #: Each game's markets as its latest scan saw them.
    listings: dict[str, list[Market]] = {}
    for taken_at in times:
        markets = store.markets_at(taken_at)
        seen: dict[str, list[Market]] = {}
        for market in markets:
            seen.setdefault(market.game.slug, []).append(market)
        listings.update(seen)
        outcomes = {
            outcome.token_id: (market.game, market.start, outcome)
            for market in markets
            for outcome in market.outcomes
        }
        for rec in replay(store, taken_at, settings, simulations=simulations).recommendations:
            listed = outcomes.get(rec.quote.token_id)
            if rec.market_prob is None or listed is None or not priced(rec.quote.book):
                continue  # one side empty, or the two too far apart: nothing to call its price
            game, start, outcome = listed
            close = closing(outcome.token_id, start, after=taken_at)
            found.append(
                Entry(
                    token_id=outcome.token_id,
                    game=game.slug,
                    kind=outcome.kind,
                    label=outcome.label,
                    taken_at=taken_at,
                    start=start,
                    fair=rec.model_prob,
                    mid=rec.market_prob,
                    cost=rec.entry_cost(),
                    close=close.price if close else None,
                    close_at=close.at if close else None,
                    close_source=close.source if close else None,
                    won=_won(outcome, final(game, start)),
                )
            )
    logged = [bet for bet in store.bets() if since is None or bet.taken_at >= since]
    return Review(
        scans=len(times),
        entries=found,
        bets=_settle(store, [bet for bet in logged if bet.held is None], final, closing),
        held=_settle(store, [bet for bet in logged if bet.held is not None], final, closing),
        followings=_followings(store, listings, closing, since, simulations),
        excluded=len(every) - len(times),
    )


def bands(entries: Iterable[Entry], edges: Sequence[float] = EDGES) -> list[Band]:
    """Entries grouped by their gap, lowest band first; entries without a cost are left out."""
    limits = [None, *edges, None]
    grouped: list[list[Entry]] = [[] for _ in range(len(edges) + 1)]
    for entry in entries:
        if entry.gap is not None:
            grouped[sum(entry.gap >= edge for edge in edges)].append(entry)
    out = []
    for index, members in enumerate(grouped):
        closed = [entry for entry in members if entry.close is not None]
        settled = [entry for entry in members if entry.won is not None]
        out.append(
            Band(
                low=limits[index],
                high=limits[index + 1],
                entries=len(members),
                games=len({entry.game for entry in members}),
                closed=len(closed),
                move=_mean([entry.move for entry in closed]),
                beat_close=_mean([entry.close - entry.cost for entry in closed]),
                settled=len(settled),
                profit=_mean([float(entry.won) - entry.cost for entry in settled]),
            )
        )
    return out


def drift(entries: Iterable[Entry]) -> Drift | None:
    """The slope of the move to the close on the scan's view; None with too few games."""
    closed = [entry for entry in entries if entry.close is not None]
    return _slope_by_game([(entry.game, entry.fair - entry.mid, entry.move) for entry in closed])


def _slope_by_game(points: Sequence[tuple[str, float, float]]) -> Drift | None:
    """Least-squares slope of y on x, given (game, x, y), with an error from whole games.

    Points of one game move together, so each game counts as one draw: its
    points' errors are summed before they are squared. None with fewer than
    ``MIN_GAMES`` games, or when x does not vary.
    """
    games = sorted({game for game, _, _ in points})
    if len(games) < MIN_GAMES:
        return None
    x = np.array([x for _, x, _ in points])
    y = np.array([y for _, _, y in points])
    design = np.column_stack([np.ones_like(x), x])
    try:
        bread = np.linalg.inv(design.T @ design)
    except np.linalg.LinAlgError:
        return None
    beta = bread @ design.T @ y
    residual = y - design @ beta
    index = {game: number for number, game in enumerate(games)}
    scores = np.zeros((len(games), 2))
    for row, (game, _, _) in enumerate(points):
        scores[index[game]] += design[row] * residual[row]
    correction = len(games) / (len(games) - 1)
    variance = correction * bread @ (scores.T @ scores) @ bread
    return Drift(
        slope=float(beta[1]),
        error=math.sqrt(max(float(variance[1, 1]), 0.0)),
        games=len(games),
        entries=len(points),
    )


@dataclass(frozen=True)
class _Close:
    price: float
    at: datetime
    source: CloseSource


class _Closing:
    """The closing price of a token, from whichever record of it is nearest the tip-off.

    That is Polymarket's own, once ``ingest`` has fetched it, and otherwise
    the last book this archive holds from before tip-off. In both cases that
    last book has to have had a price: it is the only sight there is of
    whether the middle Polymarket recorded was the middle of anything.
    """

    def __init__(self, store: Store) -> None:
        self.store = store
        self._known: dict[str, _Close | None] = {}

    def __call__(self, token_id: str, start: datetime | None, *, after: datetime) -> _Close | None:
        """The close of ``token_id``, if it is from later than ``after``."""
        if start is None:
            return None
        if token_id not in self._known:
            self._known[token_id] = self._find(token_id, start)
        close = self._known[token_id]
        return close if close is not None and close.at > after else None

    def _find(self, token_id: str, start: datetime) -> _Close | None:
        last = self.store.latest_book(token_id, at_or_before=start)
        if last is None or not priced(last[1]):
            return None
        seen_at, book = last
        recorded = self.store.closing_price(token_id, start)
        if recorded is not None:
            return _Close(recorded[0], recorded[1], "history")
        assert book.mid is not None
        return _Close(book.mid, seen_at, "scan")


def _followings(
    store: Store,
    listings: Mapping[str, Sequence[Market]],
    closing: _Closing,
    since: datetime | None,
    simulations: int,
) -> list[Following]:
    """Every pre-game scan's gap between the anchors, with Polymarket's later move.

    Only sportsbook anchors are read: our own model's are not a second opinion
    Polymarket could follow, being its own main lines moved part of the way.
    """
    out: list[Following] = []
    for slug, markets in listings.items():
        start = markets[0].start
        if start is None:
            continue
        anchors = [
            anchor
            for anchor in store.anchors(slug)
            if anchor.taken_at <= start
            and anchor.line.provider != OWN_PROVIDER
            and (since is None or anchor.taken_at >= since)
            and anchor.margin_gap is not None
            and anchor.total_gap is not None
        ]
        if not anchors:
            continue
        margin, total, at, source = _market_close(anchors[-1], markets, start, closing, simulations)
        for anchor in anchors:
            if anchor.taken_at >= at:
                continue  # the scan that stands in for the close has nothing after it
            book_margin, book_total = _expected(anchor)
            for kind, gap, was, closed in (
                ("margin", anchor.margin_gap, book_margin, margin),
                ("total", anchor.total_gap, book_total, total),
            ):
                # ``gap`` is Polymarket above the sportsbook; a Following has it the other way.
                out.append(
                    Following(
                        game=slug,
                        kind=kind,  # type: ignore[arg-type]
                        taken_at=anchor.taken_at,
                        gap=-gap,
                        move=closed - (was + gap),
                        source=source,
                    )
                )
    return out


def _expected(anchor: Anchor) -> tuple[float, float]:
    """The home margin and the total the sportsbook line of an anchor implied."""
    return anchor.mu_home - anchor.mu_away, anchor.mu_home + anchor.mu_away


def _market_close(
    last: Anchor,
    markets: Sequence[Market],
    start: datetime,
    closing: _Closing,
    simulations: int,
) -> tuple[float, float, datetime, CloseSource]:
    """Polymarket's own expected home margin and total at the close, and when that was.

    Read off the closing prices of its central lines the way a scan reads
    them off the books, against the game's last anchor. Without closing
    prices on record, what that last scan read stands in.
    """
    book_margin, book_total = _expected(last)
    prices: dict[str, float] = {}
    stamps: list[datetime] = []
    for market in markets:
        if market.kind not in ("spread", "total"):
            continue
        token = market.outcomes[0].token_id
        close = closing(token, start, after=last.taken_at)
        if close is not None and close.source == "history":
            prices[token] = close.price
            stamps.append(close.at)
    if prices:
        model = ScoreModel(mu_home=last.mu_home, mu_away=last.mu_away)
        fitted = fit_to_prices(
            model,
            simulate(model, n=simulations, seed=0),
            list(markets),
            prices,
            simulations=simulations,
        )
        if fitted is not None:
            _, _, margin_gap, total_gap = fitted
            return book_margin + margin_gap, book_total + total_gap, max(stamps), "history"
    assert last.margin_gap is not None and last.total_gap is not None
    return book_margin + last.margin_gap, book_total + last.total_gap, last.taken_at, "scan"


def _finals(store: Store) -> Callable[[Game, datetime | None], tuple[int, int] | None]:
    """A lookup of final scores, (home, away), by the game Polymarket lists."""
    played: dict[tuple[str, str], list[EspnGame]] = {}
    for game in store.games(completed=True):
        if game.home_score is not None and game.away_score is not None:
            played.setdefault((game.away, game.home), []).append(game)

    def final(game: Game, start: datetime | None) -> tuple[int, int] | None:
        if start is None:
            return None
        for candidate in played.get((game.away, game.home), ()):
            if abs(candidate.start - start) <= MAX_START_GAP:
                return candidate.home_score, candidate.away_score
        return None

    return final


def _won(outcome: Outcome, score: tuple[int, int] | None) -> bool | None:
    return None if score is None else came_true(outcome, *score)


def _settle(
    store: Store,
    logged: Sequence[LoggedBet],
    final: Callable[[Game, datetime | None], tuple[int, int] | None],
    closing: _Closing,
) -> list[SettledBet]:
    """The first advice on each outcome, with its closing price and result; oldest first."""
    first: dict[str, LoggedBet] = {}
    repeats: dict[str, int] = {}
    for bet in logged:  # oldest first
        if bet.token_id in first:
            repeats[bet.token_id] = repeats.get(bet.token_id, 0) + 1
        else:
            first[bet.token_id] = bet
    out = []
    for bet in first.values():
        listed = store.outcome(bet.token_id)
        if listed is None:
            out.append(SettledBet(bet, None, repeats=repeats.get(bet.token_id, 0)))
            continue
        market, outcome = listed
        close = closing(bet.token_id, market.start, after=bet.taken_at)
        out.append(
            SettledBet(
                bet,
                market.start,
                close=close.price if close else None,
                close_at=close.at if close else None,
                close_source=close.source if close else None,
                won=_won(outcome, final(market.game, market.start)),
                repeats=repeats.get(bet.token_id, 0),
            )
        )
    return out


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None
