"""Would backing the team model on game totals have paid at Polymarket's early prices?

``python -m nbapoly backtest`` left one lead worth following: buying the
sportsbook's *opening* total in the direction of the team model won more
often than it lost. That is not yet a way to bet. An opening line cannot be
bought on Polymarket; the model in that test knew every result up to tip-off,
which whoever set the opener did not; and a bet costs the spread and the fee.
This script puts the question to Polymarket's own prices:

    Some hours before a game, when the model's total and Polymarket's
    disagree, does the result side with the model often enough to pay for
    the bet?

Polymarket still serves the price history of markets closed a year ago, so the
question can be asked of last season as well as this one.

Usage::

    python scripts/early_totals.py fetch --db data/nbapoly.sqlite
    python scripts/early_totals.py report --db data/nbapoly.sqlite

``fetch`` keeps what it downloads under ``data/early_totals`` and picks up
where it stopped: two seasons are just under 2,000 requests and ten minutes. Both
commands need the games in the database with their closing lines
(``python -m nbapoly ingest``).

How the test is run was fixed before any result was looked at:

* Polymarket's total at a moment is the sportsbook's closing total plus the
  median, over the lines priced from 0.30 to 0.70 at that moment, of how far
  each price puts the centre from there (the way ``scan`` reads a ladder).
* The model is the team ratings of ``nbapoly.ratings`` plus the average
  overtime points, as in the backtest, but fed only the games that had tipped
  off three hours or more before the moment of the bet.
* The bet: twelve hours before tip-off, if model and Polymarket differ by two
  points or more, buy the model's side of the line nearest Polymarket's
  total, at the middle of the book plus one cent plus the taker fee. Each
  season's first 60 games are left out while the ratings settle, as in the
  backtest.

Everything else the report shows (other moments, other thresholds, slopes,
controls) is there to say how far that one result can be trusted, not to
pick a better-looking one.

Limits. A price here is the middle of the book (``PolymarketClient.price_history``
says how that was checked), not a price anyone was sure to get, and the cent
added for the spread is what central total lines cost on 2026-12-06, not what
they cost a year earlier. The fee is today's, applied to both seasons.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from statistics import NormalDist, median
from typing import Any, Callable, Iterable, Mapping, Sequence

from nbapoly.backtest import OVERTIME_POINTS
from nbapoly.espn import EspnGame
from nbapoly.fees import FeeSchedule
from nbapoly.http import BlockedHost, HttpError, JsonClient
from nbapoly.polymarket import UnsupportedMarket, parse_market
from nbapoly.polymarket_client import GAMMA_URL, NBA_TAG_ID, token_prices
from nbapoly.ratings import Ratings, RatingSettings
from nbapoly.scan import CENTRAL_PRICES, MAX_START_GAP
from nbapoly.scoredist import implied_by_lines, simulate
from nbapoly.store import Store

#: The sportsbook lines in the database begin here.
FIRST_DAY = date(2025, 11, 24)

#: Hours before tip-off at which a bet is tried, and the one the test is about.
LEADS = (20, 12, 6, 3, 1)
PRIMARY_LEAD = 12
#: Points by which model and Polymarket must differ for a bet.
THRESHOLDS = (0.0, 2.0, 3.0, 4.0)
PRIMARY_THRESHOLD = 2.0
#: Key under which the last price before tip-off is kept, among the leads.
LAST = 0
#: The last price is read this long before tip-off: in the final minute the
#: quotes are being pulled (``nbapoly.ingest.CLOSE_UNTIL``).
LAST_LEAD = timedelta(minutes=2)
#: A price older than this at the moment it is read is not a price.
MAX_AGE = timedelta(minutes=30)

#: Lines this close to the sportsbook's closing total have their history fetched.
WINDOW = 12.5
#: How far back from tip-off the history goes, and its step in minutes.
HISTORY = timedelta(hours=36)
FIDELITY = 10
PAGE = 100

#: A result counts as known this long after the game tipped off.
RESULT_DELAY = timedelta(hours=3)
#: Games at the start of each season left out while the ratings settle.
WARMUP = 60
#: A line is bet only if its own price puts the centre this close, in points,
#: to where the ladder as a whole puts it.
SOUND = 1.5
#: What a taker pays above the middle of the book, and in fees.
HALF_SPREAD = 0.01
FEES = FeeSchedule()
#: Other guesses at the first of those, to show how much rides on it.
SPREADS_TRIED = (0.0, 0.005, 0.01, 0.02, 0.03)

_Z = NormalDist().inv_cdf


# --- fetching ------------------------------------------------------------------------


def fetch(
    cache: Path,
    games: Sequence[EspnGame],
    *,
    since: date = FIRST_DAY,
    until: date | None = None,
    http: JsonClient | None = None,
    pause: float = 0.1,
    sleep: Callable[[float], None] = time.sleep,
    out: Callable[[str], None] = print,
    now: datetime | None = None,
) -> None:
    """Download closed total markets tipping off from ``since`` to ``until``, and their prices.

    Days are UTC days. A day is listed once and for all only when it ended a
    day ago or more; later ones are listed again on every run, because a
    market closes some hours after its game.
    """
    http = http or JsonClient()
    now = now or datetime.now(timezone.utc)
    until = until or now.date()
    cache.mkdir(parents=True, exist_ok=True)
    listed = _read(cache / "listed.json", {"days": [], "markets": {}})
    done, unreadable, asked = set(listed["days"]), 0, 0
    day = since
    while day <= until:
        if day.isoformat() not in done:
            for raw in _closed_totals(http, day, pause, sleep):
                try:
                    slug, record = _record(raw)
                except UnsupportedMarket:
                    unreadable += 1
                    continue
                listed["markets"][slug] = record
            if _midnight(day) + timedelta(days=2) <= now:
                listed["days"].append(day.isoformat())
            asked += 1
            if asked % 20 == 0:
                _write(cache / "listed.json", listed)
                out(f"  listed up to {day}: {len(listed['markets'])} markets")
        day += timedelta(days=1)
    _write(cache / "listed.json", listed)
    out(f"{len(listed['markets'])} total markets on hand, {unreadable} unreadable ones skipped")

    path = cache / "history.jsonl"
    have = {entry["game"] for entry in _lines(path)}
    waiting = [
        (slug, ladder)
        for slug, ladder in sorted(_by_game(listed["markets"]).items())
        if slug not in have
    ]
    fetched = unmatched = failed = 0
    with path.open("a") as file:
        for slug, ladder in waiting:
            start = datetime.fromisoformat(ladder[0]["start"])
            game = find_game(games, ladder[0]["away"], ladder[0]["home"], start)
            if game is None or game.line is None or game.line.total is None:
                unmatched += 1
                continue
            tokens = [record["over"] for record in near(ladder, game.line.total)]
            history: dict[str, list[list[float]]] = {}
            try:
                for token in tokens:
                    sleep(pause)
                    history[token] = _history(http, token, start)
            except BlockedHost:
                raise
            except HttpError as exc:
                failed += 1
                out(f"  {slug}: {exc}")
                if failed > 20:
                    raise SystemExit(
                        "too many failures, stopping; run again to pick up from here"
                    ) from exc
                continue
            file.write(json.dumps({"game": slug, "history": history}) + "\n")
            fetched += 1
            if fetched % 100 == 0:
                file.flush()
                out(f"  price history: {fetched} of {len(waiting)} games")
    out(
        f"price history: {len(have)} games on hand, {fetched} fetched, "
        f"{unmatched} without a closing total in the database, {failed} failed"
    )


def _closed_totals(
    http: JsonClient, day: date, pause: float, sleep: Callable[[float], None]
) -> Iterable[Mapping[str, Any]]:
    """Closed total markets whose game tips off on this UTC day (a market ends at tip-off)."""
    begins = _midnight(day)
    offset = 0
    while True:
        sleep(pause)
        page = http.get(
            f"{GAMMA_URL}/markets",
            {
                "tag_id": NBA_TAG_ID,
                "sports_market_types": "totals",
                "closed": "true",
                "end_date_min": _zulu(begins),
                "end_date_max": _zulu(begins + timedelta(days=1)),
                "order": "id",
                "ascending": "true",
                "limit": PAGE,
                "offset": offset,
            },
        )
        if not isinstance(page, list):
            raise HttpError(f"Gamma returned {type(page).__name__}, expected a list of markets")
        yield from page
        if len(page) < PAGE:
            return
        offset += len(page)


def _record(raw: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """What is kept of a market: enough to find its game, its line and its prices."""
    market = parse_market(raw)
    over = next((o for o in market.outcomes if o.direction == "over"), None)
    if market.kind != "total" or over is None or market.start is None:
        raise UnsupportedMarket(f"{market.slug}: not a game total with a start time")
    tokens, paid = _listed(raw.get("clobTokenIds")), _listed(raw.get("outcomePrices"))
    won = None
    if over.token_id in tokens and len(paid) == len(tokens):
        price = float(paid[tokens.index(over.token_id)])
        won = True if price > 0.99 else False if price < 0.01 else None
    created = _moment(raw.get("createdAt"))
    return market.slug, {
        "game": market.game.slug,
        "away": market.game.away,
        "home": market.game.home,
        "start": market.start.isoformat(),
        "line": over.line,
        "over": over.token_id,
        "created": None if created is None else created.isoformat(),
        "volume": float(raw.get("volumeNum") or raw.get("volume") or 0.0),
        "won": won,
    }


def _history(http: JsonClient, token: str, start: datetime) -> list[list[float]]:
    """``[epoch seconds, price]`` of the token every ``FIDELITY`` minutes up to tip-off.

    From Polymarket's data API (``token_prices``): the CLOB's batch price
    history, which this read twenty tokens at a time, was retired in December 2026.
    """
    points = token_prices(http, token, start - HISTORY, start, bucket_seconds=FIDELITY * 60)
    return [[int(moment.timestamp()), price] for moment, price in points]


def near(ladder: Sequence[Mapping[str, Any]], total: float) -> list[Mapping[str, Any]]:
    """The lines of a game within ``WINDOW`` points of ``total``, nearest first.

    Lines listed after tip-off are for betting during the game and are left out.
    """
    close = [
        record
        for record in ladder
        if abs(record["line"] - total) <= WINDOW
        and (
            record["created"] is None
            or datetime.fromisoformat(record["created"]) < datetime.fromisoformat(record["start"])
        )
    ]
    return sorted(close, key=lambda record: (abs(record["line"] - total), record["line"]))


def find_game(games: Sequence[EspnGame], away: str, home: str, start: datetime) -> EspnGame | None:
    """The game on record between these teams tipping off at about this time."""
    for game in games:
        if (game.away, game.home) == (away, home) and abs(game.start - start) <= MAX_START_GAP:
            return game
    return None


def _by_game(markets: Mapping[str, Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    ladders: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in markets.values():
        ladders[record["game"]].append(record)
    return ladders


def _midnight(day: date) -> datetime:
    return datetime(day.year, day.month, day.day, tzinfo=timezone.utc)


def _zulu(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _listed(value: Any) -> list[Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return []
    return list(value) if isinstance(value, (list, tuple)) else []


def _moment(value: Any) -> datetime | None:
    text = str(value or "").strip().replace("Z", "+00:00").replace(" ", "T")
    if text.endswith("+00"):
        text += ":00"
    try:
        moment = datetime.fromisoformat(text)
    except ValueError:
        return None
    return moment if moment.tzinfo is not None else moment.replace(tzinfo=timezone.utc)


def _read(path: Path, default: Any) -> Any:
    return json.loads(path.read_text()) if path.exists() else default


def _write(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value))


def _lines(path: Path) -> Iterable[dict[str, Any]]:
    if not path.exists():
        return
    with path.open() as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


# --- reading a ladder ----------------------------------------------------------------


@dataclass(frozen=True)
class Quote:
    """Where Polymarket had a game's total at one moment, and the line to bet there."""

    #: Polymarket's total minus the sportsbook's closing total, in points.
    gap: float
    #: The line nearest Polymarket's total, and what its over cost.
    line: float
    over: float
    #: How many lines the reading rests on.
    lines: int


def price_at(
    history: Sequence[Sequence[float]], moment: float, max_age: timedelta = MAX_AGE
) -> float | None:
    """The last price at or before ``moment`` (a timestamp), if it is fresh enough.

    ``history`` is (timestamp, price) pairs, oldest first.
    """
    index = bisect_right(history, moment, key=lambda point: point[0])
    if index == 0:
        return None
    stamp, price = history[index - 1]
    return float(price) if moment - stamp <= max_age.total_seconds() else None


def read_ladder(
    prices: Iterable[tuple[float, float]],
    fair: Callable[[float], float],
    sd: float,
    close: float,
) -> Quote | None:
    """Read (line, price of the over) pairs taken at one moment.

    ``fair`` is the chance of going over a line if the sportsbook's closing
    total ``close`` is right, and ``sd`` the standard deviation of the total.
    Each line priced near the middle says where Polymarket has the centre;
    the median is believed. None if no line is priced near the middle, or if
    the lines that are contradict each other.
    """
    readings = [
        (line, price, sd * (_Z(price) - _Z(_inside(fair(line)))))
        for line, price in prices
        if CENTRAL_PRICES[0] <= price <= CENTRAL_PRICES[1]
    ]
    if not readings:
        return None
    gap = median(reading for _, _, reading in readings)
    sound = [(line, price) for line, price, reading in readings if abs(reading - gap) <= SOUND]
    if not sound:
        return None
    line, price = min(sound, key=lambda pair: (abs(pair[0] - (close + gap)), pair[0]))
    return Quote(gap=gap, line=line, over=price, lines=len(readings))


def _inside(probability: float) -> float:
    return min(max(probability, 1e-4), 1.0 - 1e-4)


# --- the model, as of a moment -------------------------------------------------------


def model_totals(
    played: Iterable[EspnGame],
    wanted: Iterable[tuple[datetime, EspnGame]],
    settings: RatingSettings = RatingSettings(),
) -> dict[str, float]:
    """The model's total for each wanted game, from games that tipped off by its cut-off.

    ``wanted`` pairs a cut-off with a game; the answer is keyed by game id.
    """
    known = sorted(
        (
            game
            for game in played
            if game.completed
            and game.home_regulation is not None
            and game.away_regulation is not None
        ),
        key=lambda game: (game.start, game.espn_id),
    )
    ratings = Ratings(settings)
    totals: dict[str, float] = {}
    index = 0
    for cutoff, game in sorted(wanted, key=lambda pair: (pair[0], pair[1].espn_id)):
        while index < len(known) and known[index].start <= cutoff:
            ratings.update(known[index])
            index += 1
        mu_home, mu_away = ratings.expected(
            game.home, game.away, season=game.season, neutral=game.neutral
        )
        totals[game.espn_id] = mu_home + mu_away + OVERTIME_POINTS
    return totals


def settled_in(games: Iterable[EspnGame], warmup: int = WARMUP) -> set[str]:
    """Ids of the games played after their season's first ``warmup`` games."""
    seen: dict[int, int] = defaultdict(int)
    kept = set()
    for game in sorted(games, key=lambda game: (game.start, game.espn_id)):
        if not game.completed or game.home_regulation is None or game.away_regulation is None:
            continue
        if seen[game.season] >= warmup:
            kept.add(game.espn_id)
        seen[game.season] += 1
    return kept


# --- one row per game ----------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    """A finished game, as the sportsbook, Polymarket and the model saw it."""

    slug: str
    game: EspnGame
    #: Hours before tip-off -> Polymarket's reading then; ``LAST`` for the
    #: last one before tip-off. A lead with no usable price is absent.
    quotes: Mapping[int, Quote]
    #: Hours before tip-off -> the model's total as of then.
    model: Mapping[int, float]
    #: Hours before tip-off at which the first line of the game was listed.
    listed: float | None
    #: Lines Polymarket settled, and how many it settled the way the score says.
    settled: int = 0
    agreed: int = 0

    @property
    def close(self) -> float:
        """The sportsbook's closing total."""
        return self.game.line.total  # type: ignore[union-attr,return-value]

    @property
    def final(self) -> int:
        return self.game.home_score + self.game.away_score  # type: ignore[operator]


def build_rows(
    markets: Mapping[str, Mapping[str, Any]],
    histories: Iterable[Mapping[str, Any]],
    games: Sequence[EspnGame],
    *,
    simulations: int = 100_000,
    leads: Sequence[int] = LEADS,
    warmup: int = WARMUP,
) -> list[Row]:
    """A row for every game with prices on hand, a closing line and a final score.

    Each season's first ``warmup`` games are left out.
    """
    ladders = _by_game(markets)
    kept = settled_in(games, warmup)
    pending: list[tuple[str, EspnGame, dict[int, Quote], float | None, int, int]] = []
    fair_values: dict[tuple[float, float], tuple[Callable[[float], float], float]] = {}
    for entry in histories:
        ladder = ladders.get(entry["game"])
        if not ladder:
            continue
        start = datetime.fromisoformat(ladder[0]["start"])
        game = find_game(games, ladder[0]["away"], ladder[0]["home"], start)
        if (
            game is None
            or game.espn_id not in kept
            or game.line is None
            or game.line.total is None
            or game.line.home_spread is None
            or game.home_score is None
            or game.away_score is None
        ):
            continue
        key = (game.line.home_spread, game.line.total)
        if key not in fair_values:
            model = implied_by_lines(*key)
            sample = simulate(model, n=simulations, seed=0)
            fair_values[key] = (lambda line, s=sample: s.total_over(line).win, model.total_sd)
        fair, sd = fair_values[key]
        tip = start.timestamp()
        moments = {lead: tip - lead * 3600.0 for lead in leads}
        moments[LAST] = tip - LAST_LEAD.total_seconds()
        quotes = {}
        for lead, moment in moments.items():
            prices = []
            for record in ladder:
                price = price_at(entry["history"].get(record["over"]) or (), moment)
                if price is not None:
                    prices.append((record["line"], price))
            quote = read_ladder(prices, fair, sd, game.line.total)
            if quote is not None:
                quotes[lead] = quote
        created = [
            datetime.fromisoformat(record["created"]) for record in ladder if record["created"]
        ]
        final = game.home_score + game.away_score
        settled = [record for record in ladder if record["won"] is not None]
        pending.append(
            (
                entry["game"],
                game,
                quotes,
                (start - min(created)).total_seconds() / 3600.0 if created else None,
                len(settled),
                sum(1 for record in settled if record["won"] == (final > record["line"])),
            )
        )
    models: dict[str, dict[int, float]] = defaultdict(dict)
    for lead in leads:
        cutoffs = [
            (game.start - timedelta(hours=lead) - RESULT_DELAY, game) for _, game, *_ in pending
        ]
        for espn_id, total in model_totals(games, cutoffs).items():
            models[espn_id][lead] = total
    return [
        Row(
            slug=slug,
            game=game,
            quotes=quotes,
            model=models[game.espn_id],
            listed=listed,
            settled=settled,
            agreed=agreed,
        )
        for slug, game, quotes, listed, settled, agreed in sorted(
            pending, key=lambda item: (item[1].start, item[0])
        )
    ]


# --- bets ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Bet:
    season: int
    #: The side's lean, in points: how far the model (or whatever picked the
    #: side) stood from Polymarket's total. Positive for the over.
    lean: float
    #: What a share cost, spread and fee included.
    cost: float
    won: bool

    @property
    def profit(self) -> float:
        """Per share."""
        return (1.0 if self.won else 0.0) - self.cost


@dataclass(frozen=True)
class Tally:
    bets: int
    wins: int
    #: Mean cost of a share, which is also the win rate that breaks even.
    cost: float
    #: Mean profit per share and its standard error.
    profit: float
    error: float

    @property
    def rate(self) -> float:
        return self.wins / self.bets

    @property
    def rate_error(self) -> float:
        return math.sqrt(self.rate * (1.0 - self.rate) / self.bets)


def place(
    row: Row, lead: int, lean: float, *, half_spread: float = HALF_SPREAD, fees: FeeSchedule = FEES
) -> Bet | None:
    """Buy the side ``lean`` points to at the line nearest Polymarket's total; None if no side."""
    quote = row.quotes.get(lead)
    if quote is None or lean == 0:
        return None
    over = lean > 0
    price = min((quote.over if over else 1.0 - quote.over) + half_spread, 0.99)
    return Bet(
        season=row.game.season,
        lean=lean,
        cost=price + fees.per_share(price),
        won=(row.final > quote.line) == over,
    )


def model_bets(
    rows: Iterable[Row], lead: int, threshold: float, *, half_spread: float = HALF_SPREAD
) -> list[Bet]:
    """The model's side of every game where it stands ``threshold`` points or more away."""
    bets = []
    for row in rows:
        quote, model = row.quotes.get(lead), row.model.get(lead)
        if quote is None or model is None:
            continue
        lean = model - (row.close + quote.gap)
        if abs(lean) >= threshold:
            bet = place(row, lead, lean, half_spread=half_spread)
            if bet is not None:
                bets.append(bet)
    return bets


def tally(bets: Sequence[Bet]) -> Tally | None:
    if not bets:
        return None
    profits = [bet.profit for bet in bets]
    mean = sum(profits) / len(profits)
    spread = (
        math.sqrt(sum((x - mean) ** 2 for x in profits) / (len(profits) - 1))
        if len(profits) > 1
        else 0.0
    )
    return Tally(
        bets=len(bets),
        wins=sum(1 for bet in bets if bet.won),
        cost=sum(bet.cost for bet in bets) / len(bets),
        profit=mean,
        error=spread / math.sqrt(len(profits)),
    )


def through_origin(xs: Sequence[float], ys: Sequence[float]) -> tuple[float, float] | None:
    """Least-squares slope of ``ys`` on ``xs`` through the origin, and its standard error."""
    sxx = sum(x * x for x in xs)
    if len(xs) < 3 or sxx <= 0:
        return None
    slope = sum(x * y for x, y in zip(xs, ys)) / sxx
    residual = sum((y - slope * x) ** 2 for x, y in zip(xs, ys)) / (len(xs) - 1)
    return slope, math.sqrt(residual / sxx)


def opener_record(
    games: Sequence[EspnGame], lead: timedelta | None
) -> tuple[int, int, int, tuple[float, float] | None]:
    """The backtest's lead again: the model's side of the sportsbook's opening total.

    Wins, losses, pushes and the share of the model's disagreement that turned
    up in the result. With ``lead`` None the model knows every game that
    tipped off before this one, as in the backtest; otherwise only those that
    tipped off ``RESULT_DELAY`` or more before ``lead`` ahead of tip-off.
    """
    kept = settled_in(games)
    # The games the backtest scores: an opening and a closing line, spread and total.
    opened = [
        game
        for game in games
        if game.espn_id in kept
        and game.line is not None
        and None
        not in (
            game.line.home_spread,
            game.line.total,
            game.line.home_spread_open,
            game.line.total_open,
            game.home_score,
            game.away_score,
        )
    ]
    cutoffs = [
        (
            game.start - timedelta(microseconds=1)
            if lead is None
            else game.start - lead - RESULT_DELAY,
            game,
        )
        for game in opened
    ]
    model = model_totals(games, cutoffs)
    wins = losses = pushes = 0
    leans, misses = [], []
    for game in opened:
        opening = game.line.total_open  # type: ignore[union-attr]
        lean = model[game.espn_id] - opening
        miss = game.home_score + game.away_score - opening  # type: ignore[operator]
        leans.append(lean)
        misses.append(miss)
        if lean == 0:
            continue
        if miss == 0:
            pushes += 1
        elif (miss > 0) == (lean > 0):
            wins += 1
        else:
            losses += 1
    return wins, losses, pushes, through_origin(leans, misses)


# --- the report ----------------------------------------------------------------------


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _sd(values: Sequence[float]) -> float:
    centre = _mean(values)
    return math.sqrt(sum((value - centre) ** 2 for value in values) / len(values))


def _table(header: Sequence[str], body: Iterable[Sequence[str]]) -> list[str]:
    def row(cells: Sequence[str]) -> str:
        return "| " + " | ".join(cells) + " |"

    return [row(header), row(["---"] * len(header)), *(row(cells) for cells in body)]


def _season(year: int) -> str:
    return f"{year - 1}-{year % 100:02d}"


def _when(lead: int) -> str:
    return "开赛前最后" if lead == LAST else f"开赛前 {lead} 小时"


def _slope(fit: tuple[float, float] | None) -> str:
    return "样本太少" if fit is None else f"{fit[0]:+.2f} ± {fit[1]:.2f}"


def _tally_cells(result: Tally | None) -> list[str]:
    if result is None:
        return ["0", "", "", "", ""]
    return [
        str(result.bets),
        f"{result.wins} 胜 {result.bets - result.wins} 负",
        f"{result.rate:.1%} ± {result.rate_error:.1%}",
        f"{result.cost:.1%}",
        f"{result.profit * 100:+.1f} ± {result.error * 100:.1f} 美分",
    ]


TALLY_HEADER = ["下注场次", "战绩", "胜率", "打平需要的胜率", "每份盈亏"]


def verdict(result: Tally | None) -> str:
    """What the test proper says, by a rule fixed beforehand: two standard errors."""
    if result is None:
        return "**结论：没有一场比赛够得上下注条件，检验做不了**。"
    profit, error = result.profit * 100, result.error * 100
    measured = f"合计每份 {profit:+.1f} ± {error:.1f} 美分"
    if profit - 2 * error > 0:
        return (
            f"**结论：通过**。{measured}，比零高出两个标准误差以上。"
            "这是过去的价格，而且是中间价加估计的成本，不保证以后还有。"
        )
    if profit + 2 * error < 0:
        return f"**结论：没有通过，而且是亏的**。{measured}，比零低出两个标准误差以上。"
    return (
        f"**结论：没有通过**。{measured}，和零分不开："
        "扣掉成本以后，按模型的方向买和随便买一边，看不出可靠的差别。"
    )


def report(rows: Sequence[Row], games: Sequence[EspnGame]) -> str:
    """Everything the rows say, as Markdown."""
    if not rows:
        return "没有可以检验的比赛：先运行 fetch，并确认数据库里有这些比赛的收盘线和比分。"
    seasons = sorted({row.game.season for row in rows})
    first, last = rows[0].game.start, rows[-1].game.start
    counts = "、".join(
        f"{_season(year)} 赛季 {sum(1 for row in rows if row.game.season == year)} 场"
        for year in seasons
    )
    out = [
        "# 按球队模型的方向买 Polymarket 早盘总分，行不行",
        "",
        f"{first:%Y-%m-%d} 到 {last:%Y-%m-%d} 的 {len(rows)} 场已结束比赛（{counts}），"
        "每场都有 Polymarket 的全场大小分盘口和价格记录、博彩公司的收盘线和最终比分。"
        f"每个赛季最开始的 {WARMUP} 场不算，和回测一样。",
        "",
        "做法在看结果之前就定好了：",
        "",
        f"- Polymarket 的总分，是把当时价格在 {CENTRAL_PRICES[0]:.2f} 到 {CENTRAL_PRICES[1]:.2f} "
        "之间的各条线换算成中心位置，取中位数，和扫描报告里的读法一样。",
        "- 模型是只看球队得失分的那个评分模型，和回测里的一样，"
        f"但只用下注时刻 {RESULT_DELAY.total_seconds() / 3600:.0f} 小时之前已经开打的比赛，不偷看之后的结果。",
        f"- 下注规则：开赛前 {PRIMARY_LEAD} 小时，模型和 Polymarket 相差 {PRIMARY_THRESHOLD:g} 分以上，"
        "就在离 Polymarket 中心最近的那条线上买模型的方向，"
        f"成本按买卖中间价加 {HALF_SPREAD * 100:g} 美分再加吃单手续费算。",
        "",
        "其余的表（别的时间点、别的门槛、对照）是用来判断这个结果靠不靠得住的，不是用来挑一个更好看的数字。",
    ]

    out += ["", "## 主要检验", ""]
    primary = model_bets(rows, PRIMARY_LEAD, PRIMARY_THRESHOLD)
    body = [
        [_season(year), *_tally_cells(tally([bet for bet in primary if bet.season == year]))]
        for year in seasons
    ]
    body.append(["合计", *_tally_cells(tally(primary))])
    out += _table(["赛季", *TALLY_HEADER], body)
    out += [
        "",
        verdict(tally(primary)),
        "",
        "每份盈亏是每买一份（赢了兑 1 美元）平均赚或亏多少，± 后面是一个标准误差；"
        "盈亏要比零高出两个标准误差以上，才不太像是运气。",
        "",
        "成本里那 1 美分是假设，换成别的数，合计的每份盈亏是："
        + "；".join(
            f"{half * 100:g} 美分时 {result.profit * 100:+.1f}"
            for half in SPREADS_TRIED
            if (
                result := tally(model_bets(rows, PRIMARY_LEAD, PRIMARY_THRESHOLD, half_spread=half))
            )
            is not None
        )
        + "。",
    ]

    out += ["", "## 换一个时间点、换一个门槛", ""]
    body = []
    for lead in LEADS:
        for threshold in THRESHOLDS:
            result = tally(model_bets(rows, lead, threshold))
            marker = (
                " （主要检验）" if (lead, threshold) == (PRIMARY_LEAD, PRIMARY_THRESHOLD) else ""
            )
            body.append([_when(lead), f"{threshold:g} 分{marker}", *_tally_cells(result)])
    out += _table(["时间", "相差至少", *TALLY_HEADER], body)
    out += [
        "",
        f"这张表有 {len(LEADS) * len(THRESHOLDS)} 个格子，总会有几格碰巧好看，"
        "单看其中一格不算数；要看的是整体有没有规律。",
    ]

    out += ["", "## 模型和 Polymarket 的分歧，有多少兑现了", ""]
    body = []
    for lead in LEADS:
        used = [row for row in rows if lead in row.quotes and lead in row.model]
        if len(used) < 3:
            continue
        leans = [row.model[lead] - (row.close + row.quotes[lead].gap) for row in used]
        result = [row.final - (row.close + row.quotes[lead].gap) for row in used]
        moved = [
            (lean, row.quotes[LAST].gap - row.quotes[lead].gap)
            for lean, row in zip(leans, used)
            if LAST in row.quotes
        ]
        body.append(
            [
                _when(lead),
                str(len(used)),
                f"{math.sqrt(_mean([lean * lean for lean in leans])):.1f} 分",
                _slope(through_origin(leans, result)),
                _slope(through_origin([lean for lean, _ in moved], [move for _, move in moved])),
            ]
        )
    out += _table(
        [
            "时间",
            "场次",
            "分歧的一般大小",
            "兑现在比赛结果里的比例",
            "Polymarket 自己后来挪过去的比例",
        ],
        body,
    )
    out += [
        "",
        "比例是 0 表示分歧一点都没兑现，Polymarket 当时的总分已经包含了模型知道的一切；"
        "是 1 表示每次都是模型对。",
    ]
    by_season = []
    for year in seasons:
        used = [
            row
            for row in rows
            if row.game.season == year and PRIMARY_LEAD in row.quotes and PRIMARY_LEAD in row.model
        ]
        leans = [
            row.model[PRIMARY_LEAD] - (row.close + row.quotes[PRIMARY_LEAD].gap) for row in used
        ]
        result = [row.final - (row.close + row.quotes[PRIMARY_LEAD].gap) for row in used]
        by_season.append(f"{_season(year)} 赛季 {_slope(through_origin(leans, result))}")
    out += ["", f"{_when(PRIMARY_LEAD)}兑现在比赛结果里的比例，分赛季看：{'，'.join(by_season)}。"]

    out += ["", "## Polymarket 的早盘总分在哪里", ""]
    body = []
    for lead in (*LEADS, LAST):
        used = [row for row in rows if lead in row.quotes]
        if len(used) < 3:
            continue
        gaps = [row.quotes[lead].gap for row in used]
        opened = [
            (
                row.close - row.game.line.total_open,
                row.close + row.quotes[lead].gap - row.game.line.total_open,
            )  # type: ignore[union-attr]
            for row in used
            if row.game.line.total_open is not None  # type: ignore[union-attr]
        ]
        body.append(
            [
                _when(lead),
                f"{len(used)}（{len(used) / len(rows):.0%}）",
                f"{median(row.quotes[lead].lines for row in used):g}",
                f"{_mean(gaps):+.2f}",
                f"{_sd(gaps):.2f}",
                f"{sum(1 for gap in gaps if abs(gap) > 3) / len(gaps):.0%}",
                _slope(through_origin([move for move, _ in opened], [got for _, got in opened])),
            ]
        )
    out += _table(
        [
            "时间",
            "读得出总分的场次",
            "每场用到的线（中位数）",
            "比博彩公司收盘线高多少（平均）",
            "标准差",
            "相差超过 3 分",
            "博彩公司从开盘到收盘的变动，这时已走完的比例",
        ],
        body,
    )
    listed = [row.listed for row in rows if row.listed is not None]
    settled, agreed = sum(row.settled for row in rows), sum(row.agreed for row in rows)
    out += [
        "",
        f"每场比赛第一条总分线挂出的时间，中位数是开赛前 {median(listed):.0f} 小时"
        f"（最早的 10% 在 {sorted(listed)[int(0.9 * len(listed))]:.0f} 小时以前，"
        f"最晚的 10% 在 {sorted(listed)[int(0.1 * len(listed))]:.0f} 小时以内）。"
        f"这些比赛里 Polymarket 已结算的 {settled} 条线，有 {agreed} 条和数据库里的比分算出来的一致。",
    ]

    out += ["", "## 对照", ""]
    body = []
    for lead in LEADS:
        used = [row for row in rows if lead in row.quotes]
        under = tally([bet for row in used if (bet := place(row, lead, -1.0)) is not None])
        hindsight = tally(
            [
                bet
                for row in used
                if abs(row.quotes[lead].gap) >= PRIMARY_THRESHOLD
                and (bet := place(row, lead, -row.quotes[lead].gap)) is not None
            ]
        )
        body.append(
            [
                _when(lead),
                *(
                    "没有"
                    if result is None
                    else f"{result.bets} 场，胜率 {result.rate:.1%}，"
                    f"每份 {result.profit * 100:+.1f} ± {result.error * 100:.1f} 美分"
                    for result in (under, hindsight)
                ),
            ]
        )
    out += _table(
        [
            "时间",
            "不看模型，每场都买小分",
            f"事后诸葛：往博彩公司收盘线的方向买（相差 {PRIMARY_THRESHOLD:g} 分以上）",
        ],
        body,
    )
    out += [
        "",
        "第一列看的是这段时间比分整体偏高还是偏低，模型的成绩里有多少只是跟着这个走。"
        "第二列用了下注时还不知道的收盘线，不是能用的办法，"
        "只用来确认这套算法在该赚钱的地方算得出赚钱。",
        "",
    ]
    body = []
    for label, lead in (
        ("和回测一样：知道开赛前的所有结果", None),
        ("只知道开赛 12 小时前的结果", timedelta(hours=12)),
        ("只知道开赛 24 小时前的结果", timedelta(hours=24)),
    ):
        wins, losses, pushes, fit = opener_record(games, lead)
        decided = wins + losses
        body.append(
            [
                label,
                f"{wins} 胜 {losses} 负" + (f" {pushes} 平" if pushes else ""),
                f"{wins / decided:.1%} ± {math.sqrt(wins * losses / decided**3):.1%}"
                if decided
                else "",
                _slope(fit),
            ]
        )
    out += _table(["模型知道多少", "按模型方向买博彩公司开盘总分", "胜率", "分歧兑现的比例"], body)
    out += [
        "",
        "这是回测里那条线索本身：开盘线买不到，这里没有算成本，只看方向。"
        f"后两行里，结果要在比赛开打 {RESULT_DELAY.total_seconds() / 3600:.0f} 小时之后才算知道。",
    ]
    return "\n".join(out)


# --- command line --------------------------------------------------------------------


def main(argv: Sequence[str] | None = None, out: Callable[[str], None] = print) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    fetching = commands.add_parser("fetch", help="下载已结束比赛的总分盘口和价格记录")
    reporting = commands.add_parser("report", help="检验按模型方向买早盘总分的结果")
    for command in (fetching, reporting):
        command.add_argument("--db", default="data/nbapoly.sqlite")
        command.add_argument("--cache", type=Path, default=Path("data/early_totals"))
    fetching.add_argument("--since", type=date.fromisoformat, default=FIRST_DAY)
    fetching.add_argument("--until", type=date.fromisoformat, default=None)
    args = parser.parse_args(argv)

    if not Path(args.db).exists():
        out(f"{args.db} 不存在，先运行 python -m nbapoly ingest。")
        return 1
    with Store(args.db) as store:
        games = store.games()
    if args.command == "fetch":
        fetch(args.cache, games, since=args.since, until=args.until, out=out)
        return 0
    markets = _read(args.cache / "listed.json", {"markets": {}})["markets"]
    if not markets:
        out(f"{args.cache} 里还没有盘口，先运行 fetch。")
        return 1
    out(report(build_rows(markets, _lines(args.cache / "history.jsonl"), games), games))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
