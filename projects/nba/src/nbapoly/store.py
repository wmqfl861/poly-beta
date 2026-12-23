"""SQLite archive of what the markets looked like, and when.

A prediction can only be judged later against the prices that were really on
offer at the time. Every run therefore records the markets it saw and the order
book of each outcome, so that closing prices and simulated fills can be
reconstructed afterwards.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from dataclasses import asdict, astuple, dataclass, fields

from .espn import BookLine, EspnGame, Injury, NewsItem, PlayerBox, TeamBox
from .orderbook import Level, OrderBook
from .polymarket import Market, Outcome, UnsupportedMarket, parse_market
from .recommend import Recommendation

_TOTALS_B_CALLS = """
-- Totals model B's call on each game under each advice rule (nbapoly.livetotals):
-- made once, at the first scan from 36 to 1 hours before tip-off that could read
-- Polymarket's total. token_id and what follows it are empty when the call was
-- no bet. The first rule's calls, withdrawn on 2026-12-06, are rule "withdrawn".
CREATE TABLE IF NOT EXISTS totals_b_calls (
    rule        TEXT NOT NULL,
    game        TEXT NOT NULL,
    taken_at    TEXT NOT NULL,
    start       TEXT NOT NULL,
    polymarket  REAL NOT NULL,
    model       REAL NOT NULL,
    move        REAL NOT NULL,
    b2b         REAL NOT NULL,
    note        TEXT NOT NULL,
    token_id    TEXT,
    label       TEXT,
    fair        REAL,
    best_ask    REAL,
    taker_limit REAL,
    shares      REAL,
    stake       REAL,
    avg_price   REAL,
    PRIMARY KEY (rule, game)
);
"""

_PLAYERS_AND_MORALE = """
-- The player model's record of each game (nbapoly.liveplayers): made once, at the
-- first scan from 36 to 1 hours before tip-off at which the model could be worked
-- out and Polymarket's main spread read. Home margins; players is JSON (each side's
-- candidates with chance of playing, minutes, rating and what sitting costs). The
-- column play (added later) names the chance of playing the record was made with
-- (nbapoly.liveplayers.PLAY_VERSION); records made before it was added have none.
-- Record only; the paper bet of rule players-3pt is in totals_b_calls.
CREATE TABLE IF NOT EXISTS player_calls (
    game        TEXT PRIMARY KEY,
    taken_at    TEXT NOT NULL,
    start       TEXT NOT NULL,
    home        TEXT NOT NULL,
    away        TEXT NOT NULL,
    model       REAL NOT NULL,
    sd          REAL NOT NULL,
    home_win    REAL NOT NULL,
    polymarket  REAL NOT NULL,
    draftkings  REAL,
    b2b         REAL NOT NULL,
    through     TEXT,
    players     TEXT NOT NULL
);
-- Articles the AI reads for the morale index (nbapoly.morale), as first seen.
CREATE TABLE IF NOT EXISTS morale_news (
    id          TEXT PRIMARY KEY,
    kind        TEXT NOT NULL,
    published   TEXT NOT NULL,
    headline    TEXT NOT NULL,
    description TEXT,
    teams       TEXT NOT NULL,
    athletes    TEXT NOT NULL,
    first_seen  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS morale_news_by_published ON morale_news(published);
-- Each time the news of the league and all 30 teams was read for the morale index.
CREATE TABLE IF NOT EXISTS morale_collections (
    at        TEXT PRIMARY KEY,
    articles  INTEGER NOT NULL,
    new       INTEGER NOT NULL,
    problems  TEXT NOT NULL
);
-- One scorer's reading of an article: status ok, refused or error; effects is JSON.
CREATE TABLE IF NOT EXISTS morale_scores (
    id                TEXT NOT NULL,
    scorer            TEXT NOT NULL,
    scored_at         TEXT NOT NULL,
    status            TEXT NOT NULL,
    summary           TEXT,
    is_new            INTEGER,
    availability_only INTEGER,
    effects           TEXT NOT NULL,
    input_tokens      INTEGER NOT NULL,
    output_tokens     INTEGER NOT NULL,
    raw               TEXT,
    PRIMARY KEY (id, scorer)
);
-- Each game's two morale indexes under one scorer, recorded once: at the first scan
-- from 36 to 1 hours before tip-off that could read Polymarket's main spread and had
-- every article that could count scored. articles is JSON (what made up each index).
CREATE TABLE IF NOT EXISTS morale_calls (
    game        TEXT NOT NULL,
    scorer      TEXT NOT NULL,
    taken_at    TEXT NOT NULL,
    start       TEXT NOT NULL,
    home        TEXT NOT NULL,
    away        TEXT NOT NULL,
    home_index  REAL NOT NULL,
    away_index  REAL NOT NULL,
    polymarket  REAL NOT NULL,
    draftkings  REAL,
    articles    TEXT NOT NULL,
    PRIMARY KEY (game, scorer)
);
"""

_WITH_PLAYERS = """
-- The bets of the first version with the player model (nbapoly.withplayers), at every
-- scan as the bets table keeps the first version's, under the version's rule.
CREATE TABLE IF NOT EXISTS rule_bets (
    rule           TEXT NOT NULL,
    token_id       TEXT NOT NULL,
    taken_at       TEXT NOT NULL,
    game           TEXT NOT NULL,
    kind           TEXT NOT NULL,
    label          TEXT NOT NULL,
    model_prob     REAL NOT NULL,
    market_prob    REAL,
    final_prob     REAL NOT NULL,
    shares         REAL NOT NULL,
    stake          REAL NOT NULL,
    avg_price      REAL NOT NULL,
    cost_per_share REAL NOT NULL,
    taker_limit    REAL,
    held           TEXT,
    PRIMARY KEY (rule, token_id, taken_at)
);
CREATE INDEX IF NOT EXISTS rule_bets_by_game ON rule_bets(rule, game, taken_at);
-- The player model's home margin of each game at each scan that worked it out
-- (nbapoly.liveplayers), what the versions with the player model moved their lines toward.
CREATE TABLE IF NOT EXISTS player_margins (
    game      TEXT NOT NULL,
    taken_at  TEXT NOT NULL,
    start     TEXT NOT NULL,
    margin    REAL NOT NULL,
    sd        REAL NOT NULL,
    home_win  REAL NOT NULL,
    PRIMARY KEY (game, taken_at)
);
-- The player model's expected points of a game as of a moment (nbapoly.liveplayers.points):
-- games of the scans (game "live:" + Polymarket slug, moment the scan's time) and the past
-- games totals model B's movement model learns from (ESPN id, moment its bet time), each
-- worked out once and kept.
CREATE TABLE IF NOT EXISTS player_totals (
    game    TEXT NOT NULL,
    moment  TEXT NOT NULL,
    home    REAL NOT NULL,
    away    REAL NOT NULL,
    total   REAL NOT NULL,
    PRIMARY KEY (game, moment)
);
"""

_NEWS_PLAY = """
-- What the AI read in the injury news of one player for one game (nbapoly.newsplay),
-- kept by what it was shown (digest): the same evidence is not read twice. evidence
-- is the text it was shown; basis is JSON (the ids of the pieces the verdict rests on).
CREATE TABLE IF NOT EXISTS news_reads (
    digest      TEXT PRIMARY KEY,
    reader      TEXT NOT NULL,
    read_at     TEXT NOT NULL,
    athlete     TEXT NOT NULL,
    game        TEXT NOT NULL,
    evidence    TEXT NOT NULL,
    status      TEXT NOT NULL,
    verdict     TEXT,
    minutes     REAL,
    limited     INTEGER NOT NULL,
    basis       TEXT NOT NULL,
    reason      TEXT NOT NULL,
    raw         TEXT NOT NULL,
    tokens_in   INTEGER NOT NULL,
    tokens_out  INTEGER NOT NULL
);
-- What the news did to each player's chance of playing at each scan: the report's
-- state and since when, the chance by the report alone, the verdict, the chance and
-- minutes cap it set (null when it did not count) and why.
CREATE TABLE IF NOT EXISTS player_news (
    game          TEXT NOT NULL,
    taken_at      TEXT NOT NULL,
    athlete       TEXT NOT NULL,
    team          TEXT NOT NULL,
    state         TEXT NOT NULL,
    since         TEXT,
    report_chance REAL,
    verdict       TEXT,
    chance        REAL,
    minutes       REAL,
    why           TEXT NOT NULL,
    basis_at      TEXT,
    digest        TEXT NOT NULL,
    PRIMARY KEY (game, taken_at, athlete)
);
-- The player model's expected points worked out with a named chance of playing (model:
-- nbapoly.liveplayers.PLAY_VERSION), for the same games and moments as player_totals,
-- whose rows (the first layer's) are kept as they are.
CREATE TABLE IF NOT EXISTS player_points (
    game    TEXT NOT NULL,
    moment  TEXT NOT NULL,
    model   TEXT NOT NULL,
    home    REAL NOT NULL,
    away    REAL NOT NULL,
    total   REAL NOT NULL,
    PRIMARY KEY (game, moment, model)
);
-- What the own model, fitted before a finished game, expected of its total from the minutes
-- played (nbapoly.recentform), each worked out once and kept under the model's name.
CREATE TABLE IF NOT EXISTS own_expected (
    game      TEXT NOT NULL,
    model     TEXT NOT NULL,
    expected  REAL NOT NULL,
    PRIMARY KEY (game, model)
);
-- The rosters the player model read from ESPN at a scan (nbapoly.cli._rosters), as read:
-- one row a player. A roster naming fewer than minutes.ROSTER_MINIMUM players was not
-- used, but is kept all the same; a team whose roster could not be read has no rows.
CREATE TABLE IF NOT EXISTS rosters (
    taken_at    TEXT NOT NULL,
    team        TEXT NOT NULL,
    athlete_id  TEXT NOT NULL,
    name        TEXT NOT NULL,
    PRIMARY KEY (taken_at, team, athlete_id)
);
"""

_SCHEMA = (
    """
CREATE TABLE IF NOT EXISTS markets (
    slug        TEXT PRIMARY KEY,
    kind        TEXT NOT NULL,
    game        TEXT NOT NULL,
    start       TEXT,
    question    TEXT NOT NULL,
    raw         TEXT NOT NULL,
    first_seen  TEXT NOT NULL,
    last_seen   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS outcomes (
    token_id    TEXT PRIMARY KEY,
    market_slug TEXT NOT NULL REFERENCES markets(slug),
    position    INTEGER NOT NULL,
    name        TEXT NOT NULL,
    team        TEXT,
    line        REAL NOT NULL,
    direction   TEXT,
    label       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS books (
    token_id    TEXT NOT NULL,
    taken_at    TEXT NOT NULL,
    best_bid    REAL,
    best_ask    REAL,
    bids        TEXT NOT NULL,
    asks        TEXT NOT NULL,
    PRIMARY KEY (token_id, taken_at)
);
CREATE INDEX IF NOT EXISTS markets_by_game ON markets(game);
CREATE INDEX IF NOT EXISTS outcomes_by_market ON outcomes(market_slug);

CREATE TABLE IF NOT EXISTS games (
    espn_id          TEXT PRIMARY KEY,
    start            TEXT NOT NULL,
    season           INTEGER NOT NULL,
    season_type      INTEGER NOT NULL,
    home             TEXT NOT NULL,
    away             TEXT NOT NULL,
    neutral          INTEGER NOT NULL,
    status           TEXT NOT NULL,
    completed        INTEGER NOT NULL,
    home_score       INTEGER,
    away_score       INTEGER,
    home_regulation  INTEGER,
    away_regulation  INTEGER,
    periods          INTEGER,
    line_provider    TEXT,
    home_spread      REAL,
    total            REAL,
    home_spread_open REAL,
    total_open       REAL,
    updated          TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS games_by_start ON games(start);
CREATE TABLE IF NOT EXISTS team_box (
    espn_id TEXT NOT NULL,
    team    TEXT NOT NULL,
    fgm INTEGER, fga INTEGER, fg3m INTEGER, fg3a INTEGER, ftm INTEGER, fta INTEGER,
    oreb INTEGER, dreb INTEGER, ast INTEGER, stl INTEGER, blk INTEGER, tov INTEGER, pf INTEGER,
    PRIMARY KEY (espn_id, team)
);
CREATE TABLE IF NOT EXISTS player_box (
    espn_id    TEXT NOT NULL,
    team       TEXT NOT NULL,
    athlete_id TEXT NOT NULL,
    name       TEXT NOT NULL,
    starter    INTEGER NOT NULL,
    played     INTEGER NOT NULL,
    reason     TEXT,
    minutes REAL, points INTEGER, fga INTEGER, fta INTEGER,
    reb INTEGER, ast INTEGER, tov INTEGER, plus_minus INTEGER,
    PRIMARY KEY (espn_id, athlete_id)
);
CREATE INDEX IF NOT EXISTS player_box_by_athlete ON player_box(athlete_id);

CREATE TABLE IF NOT EXISTS anchors (
    game         TEXT NOT NULL,
    taken_at     TEXT NOT NULL,
    provider     TEXT NOT NULL,
    home_spread  REAL NOT NULL,
    total        REAL NOT NULL,
    p_home_cover REAL NOT NULL,
    p_over       REAL NOT NULL,
    mu_home      REAL NOT NULL,
    mu_away      REAL NOT NULL,
    margin_gap   REAL,
    total_gap    REAL,
    PRIMARY KEY (game, taken_at)
);
CREATE TABLE IF NOT EXISTS injury_reports (
    seen_at TEXT PRIMARY KEY,
    entries TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS news (
    id          TEXT PRIMARY KEY,
    kind        TEXT NOT NULL,
    published   TEXT NOT NULL,
    headline    TEXT NOT NULL,
    description TEXT,
    link        TEXT,
    teams       TEXT NOT NULL,
    athletes    TEXT NOT NULL,
    first_seen  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS news_by_published ON news(published);
CREATE TABLE IF NOT EXISTS bets (
    token_id       TEXT NOT NULL,
    taken_at       TEXT NOT NULL,
    game           TEXT NOT NULL,
    kind           TEXT NOT NULL,
    label          TEXT NOT NULL,
    model_prob     REAL NOT NULL,
    market_prob    REAL,
    final_prob     REAL NOT NULL,
    shares         REAL NOT NULL,
    stake          REAL NOT NULL,
    avg_price      REAL NOT NULL,
    cost_per_share REAL NOT NULL,
    taker_limit    REAL,
    held           TEXT,
    PRIMARY KEY (token_id, taken_at)
);
CREATE INDEX IF NOT EXISTS bets_by_game ON bets(game, taken_at);
CREATE TABLE IF NOT EXISTS news_wordings (
    id       TEXT NOT NULL,
    headline TEXT NOT NULL,
    seen_at  TEXT NOT NULL,
    PRIMARY KEY (id, headline)
);
CREATE TABLE IF NOT EXISTS closes (
    token_id TEXT PRIMARY KEY,
    start    TEXT NOT NULL,
    price    REAL,
    at       TEXT,
    fetched  TEXT NOT NULL
);
-- What a share paid out on Polymarket, asked only for paper bets on games that never got a
-- final score: 0.5 when the game was called off.
CREATE TABLE IF NOT EXISTS payouts (
    token_id TEXT PRIMARY KEY,
    paid     REAL NOT NULL,
    fetched  TEXT NOT NULL
);
"""
    + _TOTALS_B_CALLS
    + _PLAYERS_AND_MORALE
    + _WITH_PLAYERS
    + _NEWS_PLAY
    + """-- Articles archived before wordings were kept: the one wording on record.
INSERT OR IGNORE INTO news_wordings (id, headline, seen_at)
    SELECT id, headline, first_seen FROM news;
"""
)


#: Bulky market fields that are the same for every line of a game, or only
#: decoration. Left out of the archive, they cut a market to about a third.
_DROPPED_RAW_FIELDS = frozenset({"events", "description", "image", "icon"})

#: Levels kept per side of a book. Ten levels cover far more size than this
#: tool would ever take, and keep a full snapshot of a game day small.
DEFAULT_DEPTH = 10
#: Seconds a write waits for another process's write to the same file to finish before
#: it fails (SQLite's own default is 5): a scheduled run and a scan by hand can overlap.
LOCK_WAIT = 60.0


def _stamp(moment: datetime) -> str:
    """UTC text that sorts in time order."""
    if moment.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def _levels(text: str) -> list[Level]:
    return [Level(price=price, size=size) for price, size in json.loads(text)]


def _bet_rows(
    bets: Iterable[Recommendation], taken_at: datetime, held: str | None
) -> list[tuple[Any, ...]]:
    """Bets as rows of the ``bets`` table; refuses anything that is not a priced bet."""
    stamp = _stamp(taken_at)
    rows = []
    for bet in bets:
        if bet.action != "bet":
            raise ValueError(f"{bet.quote.label} is not a bet")
        if not bet.quote.token_id:
            raise ValueError(f"the bet on {bet.quote.label} names no token")
        if bet.final_prob is None or bet.avg_price is None or bet.cost_per_share is None:
            raise ValueError(f"the bet on {bet.quote.label} has no price")
        rows.append(
            (bet.quote.token_id, stamp, bet.quote.game, bet.quote.kind, bet.quote.label,
             bet.model_prob, bet.market_prob, bet.final_prob, bet.shares, bet.stake,
             bet.avg_price, bet.cost_per_share, bet.taker_limit, held)
        )  # fmt: skip
    return rows


@dataclass(frozen=True)
class PlayerUsage:
    """How much a player has played in one season, from the box scores on record."""

    athlete_id: str
    name: str
    team: str  # the side he last played for
    games: int  # games he played in
    minutes: float  # per game played
    points: float  # per game played


@dataclass(frozen=True)
class Anchor:
    """The sportsbook line a game was priced from at one scan, and what it implied."""

    game: str
    taken_at: datetime
    line: BookLine
    mu_home: float
    mu_away: float
    #: Points by which Polymarket's own central lines sat above the sportsbook's.
    margin_gap: float | None
    total_gap: float | None


@dataclass(frozen=True)
class LoggedBet:
    """A bet as one scan advised it, or would have had its game not been held."""

    token_id: str
    taken_at: datetime
    game: str
    kind: str
    label: str
    model_prob: float
    market_prob: float | None
    final_prob: float
    shares: float
    stake: float  # USDC, fees included
    avg_price: float
    cost_per_share: float
    taker_limit: float | None
    #: Why the scan held the bet back; None for a bet it advised.
    held: str | None = None


class Store:
    """One SQLite file. Use as a context manager, or call ``close``."""

    def __init__(self, path: str | Path, *, depth: int = DEFAULT_DEPTH) -> None:
        if depth < 1:
            raise ValueError(f"depth must be at least 1, got {depth}")
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.depth = depth
        self._db = sqlite3.connect(str(path), timeout=LOCK_WAIT)
        self._db.executescript(_SCHEMA)
        self._upgrade_totals_b_calls()
        self._add_columns("player_margins", {"plain_margin": "REAL", "plain_home_win": "REAL"})
        self._add_columns("player_calls", {"play": "TEXT"})

    def _add_columns(self, table: str, columns: Mapping[str, str]) -> None:
        """Add the columns a table kept before them lacks; rows on record get nulls."""
        have = {row[1] for row in self._db.execute(f"PRAGMA table_info({table})")}
        with self._db:
            for name, kind in columns.items():
                if name not in have:
                    self._db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {kind}")

    def _upgrade_totals_b_calls(self) -> None:
        """Give calls kept before advice rules were named the rule they were made under.

        Those are the calls of totals model B's first rule, withdrawn on
        2026-12-06 because its backtest had read placeholder prices.
        """
        columns = [row[1] for row in self._db.execute("PRAGMA table_info(totals_b_calls)")]
        if "rule" in columns:
            return
        kept = ", ".join(columns)
        self._db.execute("BEGIN")
        try:
            self._db.execute("ALTER TABLE totals_b_calls RENAME TO totals_b_calls_unnamed")
            self._db.execute(_TOTALS_B_CALLS)
            self._db.execute(
                f"INSERT INTO totals_b_calls (rule, {kept}) "
                f"SELECT 'withdrawn', {kept} FROM totals_b_calls_unnamed"
            )
            self._db.execute("DROP TABLE totals_b_calls_unnamed")
        except BaseException:
            self._db.rollback()
            raise
        self._db.commit()

    def __enter__(self) -> "Store":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._db.commit()
        self._db.close()

    def record_market(self, market: Market, raw: Mapping[str, Any], seen_at: datetime) -> None:
        """Insert the market, or refresh it and move ``last_seen`` forward."""
        stamp = _stamp(seen_at)
        with self._db:
            self._db.execute(
                """
                INSERT INTO markets (slug, kind, game, start, question, raw, first_seen, last_seen)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(slug) DO UPDATE SET
                    start = excluded.start,
                    question = excluded.question,
                    raw = excluded.raw,
                    last_seen = MAX(last_seen, excluded.last_seen)
                """,
                (
                    market.slug,
                    market.kind,
                    market.game.slug,
                    _stamp(market.start) if market.start else None,
                    market.question,
                    json.dumps(
                        {k: v for k, v in raw.items() if k not in _DROPPED_RAW_FIELDS},
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                    stamp,
                    stamp,
                ),
            )
            self._db.executemany(
                """
                INSERT OR REPLACE INTO outcomes
                    (token_id, market_slug, position, name, team, line, direction, label)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (o.token_id, market.slug, i, o.name, o.team, o.line, o.direction, o.label)
                    for i, o in enumerate(market.outcomes)
                ],
            )

    def record_book(self, token_id: str, book: OrderBook, taken_at: datetime) -> None:
        """Archive the best ``depth`` levels of each side of ``book``."""
        with self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO books (token_id, taken_at, best_bid, best_ask, bids, asks)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (
                    token_id,
                    _stamp(taken_at),
                    book.best_bid,
                    book.best_ask,
                    json.dumps([[lv.price, lv.size] for lv in book.bids[: self.depth]]),
                    json.dumps([[lv.price, lv.size] for lv in book.asks[: self.depth]]),
                ),
            )

    def latest_book(
        self, token_id: str, at_or_before: datetime | None = None
    ) -> tuple[datetime, OrderBook] | None:
        """Most recent recorded book, optionally no later than a given moment.

        Asking for the book at tip-off gives the closing price a bet is judged
        against.
        """
        query = "SELECT taken_at, bids, asks FROM books WHERE token_id = ?"
        args: list[Any] = [token_id]
        if at_or_before is not None:
            query += " AND taken_at <= ?"
            args.append(_stamp(at_or_before))
        row = self._db.execute(query + " ORDER BY taken_at DESC LIMIT 1", args).fetchone()
        if row is None:
            return None
        taken_at, bids, asks = row
        return datetime.fromisoformat(taken_at), OrderBook(bids=_levels(bids), asks=_levels(asks))

    def books_at(self, taken_at: datetime) -> dict[str, OrderBook]:
        """Every book archived at one moment, by token: what one snapshot saw."""
        rows = self._db.execute(
            "SELECT token_id, bids, asks FROM books WHERE taken_at = ?", (_stamp(taken_at),)
        )
        return {
            token_id: OrderBook(bids=_levels(bids), asks=_levels(asks))
            for token_id, bids, asks in rows
        }

    def markets_at(self, moment: datetime) -> list[Market]:
        """The markets that were being seen at ``moment``, soonest game first.

        A market counts from the first snapshot that listed it to the last.
        Its terms are those of the last look, which is what they were all
        along: a line or a team does not change once a market is listed.
        """
        stamp = _stamp(moment)
        rows = self._db.execute(
            "SELECT raw FROM markets WHERE first_seen <= ? AND last_seen >= ? ORDER BY start, slug",
            (stamp, stamp),
        )
        markets = []
        for (raw,) in rows:
            try:
                markets.append(parse_market(json.loads(raw)))
            except UnsupportedMarket:
                continue  # stored by a version that read more kinds of market than this one
        return markets

    # --- closing prices ------------------------------------------------------

    def markets_awaiting_close(self, started_by: datetime) -> list[Market]:
        """Archived markets of games that tipped off by ``started_by`` with no close on record.

        A close read for another tip-off than the one now on record does not
        count: the game was moved, and its close is asked for again.
        """
        rows = self._db.execute(
            """
            SELECT m.raw FROM markets m
            WHERE m.start IS NOT NULL AND m.start <= ?
              AND EXISTS (
                  SELECT 1 FROM outcomes o
                  LEFT JOIN closes c ON c.token_id = o.token_id AND c.start = m.start
                  WHERE o.market_slug = m.slug AND c.token_id IS NULL
              )
            ORDER BY m.start, m.slug
            """,
            (_stamp(started_by),),
        )
        markets = []
        for (raw,) in rows:
            try:
                markets.append(parse_market(json.loads(raw)))
            except UnsupportedMarket:
                continue
        return markets

    def record_closes(
        self,
        closes: Mapping[str, tuple[float, datetime] | None],
        start: datetime,
        fetched: datetime,
    ) -> None:
        """Archive the closing prices of tokens whose game tipped off at ``start``.

        ``closes`` gives each token its price and the moment that price stood,
        or None when there was no price to be had: that is put on record too,
        so that it is not asked for again.
        """
        tip, stamp = _stamp(start), _stamp(fetched)
        rows = []
        for token_id, close in closes.items():
            if close is None:
                rows.append((token_id, tip, None, None, stamp))
                continue
            price, at = close
            if not 0.0 <= price <= 1.0:
                raise ValueError(f"a closing price must be between 0 and 1, got {price}")
            rows.append((token_id, tip, price, _stamp(at), stamp))
        with self._db:
            self._db.executemany("INSERT OR REPLACE INTO closes VALUES (?, ?, ?, ?, ?)", rows)

    def closing_price(self, token_id: str, start: datetime) -> tuple[float, datetime] | None:
        """The price a token closed at before the tip-off at ``start``, and when it stood.

        None when none is on record for that tip-off, or none was to be had.
        """
        row = self._db.execute(
            "SELECT price, at FROM closes WHERE token_id = ? AND start = ?",
            (token_id, _stamp(start)),
        ).fetchone()
        if row is None or row[0] is None:
            return None
        return row[0], datetime.fromisoformat(row[1])

    def record_payouts(self, paid: Mapping[str, float], fetched: datetime) -> None:
        """Archive what a share of each token paid out on Polymarket; the first answer stays."""
        rows = []
        for token_id, share in paid.items():
            if not 0.0 <= share <= 1.0:
                raise ValueError(f"a payout must be between 0 and 1, got {share}")
            rows.append((token_id, share, _stamp(fetched)))
        with self._db:
            self._db.executemany("INSERT OR IGNORE INTO payouts VALUES (?, ?, ?)", rows)

    def payouts(self) -> dict[str, float]:
        """Token to what a share of it paid out, for those on record."""
        return dict(self._db.execute("SELECT token_id, paid FROM payouts"))

    def counts(self) -> dict[str, int]:
        """Row counts per table."""
        return {
            table: self._db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("markets", "outcomes", "books")
        }

    # --- games, results and sportsbook lines (from ESPN) --------------------

    def record_game(self, game: EspnGame, seen_at: datetime) -> None:
        """Insert or refresh a game.

        A line already on record is kept when ``game`` carries none: ESPN drops
        the line from its scoreboard once a game is over, and the last one seen
        before tip-off is the one worth keeping.
        """
        line = game.line
        with self._db:
            self._db.execute(
                """
                INSERT INTO games (
                    espn_id, start, season, season_type, home, away, neutral, status, completed,
                    home_score, away_score, home_regulation, away_regulation, periods,
                    line_provider, home_spread, total, home_spread_open, total_open, updated
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(espn_id) DO UPDATE SET
                    start = excluded.start, season = excluded.season,
                    season_type = excluded.season_type, home = excluded.home,
                    away = excluded.away, neutral = excluded.neutral,
                    status = excluded.status, completed = excluded.completed,
                    home_score = excluded.home_score, away_score = excluded.away_score,
                    home_regulation = excluded.home_regulation,
                    away_regulation = excluded.away_regulation, periods = excluded.periods,
                    line_provider = COALESCE(excluded.line_provider, line_provider),
                    home_spread = COALESCE(excluded.home_spread, home_spread),
                    total = COALESCE(excluded.total, total),
                    home_spread_open = COALESCE(excluded.home_spread_open, home_spread_open),
                    total_open = COALESCE(excluded.total_open, total_open),
                    updated = excluded.updated
                """,
                (
                    game.espn_id, _stamp(game.start), game.season, game.season_type,
                    game.home, game.away, int(game.neutral), game.status, int(game.completed),
                    game.home_score, game.away_score, game.home_regulation,
                    game.away_regulation, game.periods,
                    line.provider if line else None,
                    line.home_spread if line else None,
                    line.total if line else None,
                    line.home_spread_open if line else None,
                    line.total_open if line else None,
                    _stamp(seen_at),
                ),
            )  # fmt: skip

    def record_line(self, espn_id: str, line: BookLine) -> None:
        """Set the sportsbook line of a game already on record."""
        with self._db:
            self._db.execute(
                "UPDATE games SET line_provider = ?, home_spread = ?, total = ?,"
                " home_spread_open = ?, total_open = ? WHERE espn_id = ?",
                (line.provider, line.home_spread, line.total, line.home_spread_open,
                 line.total_open, espn_id),
            )  # fmt: skip

    def games(
        self,
        *,
        season: int | None = None,
        completed: bool | None = None,
        season_types: tuple[int, ...] | None = None,
    ) -> list[EspnGame]:
        """Games on record in order of tip-off, optionally filtered."""
        query = (
            "SELECT espn_id, start, season, season_type, home, away, neutral, status, completed,"
            " home_score, away_score, home_regulation, away_regulation, periods,"
            " line_provider, home_spread, total, home_spread_open, total_open FROM games"
        )
        clauses, args = [], []
        if season is not None:
            clauses.append("season = ?")
            args.append(season)
        if completed is not None:
            clauses.append("completed = ?")
            args.append(int(completed))
        if season_types is not None:
            clauses.append(f"season_type IN ({','.join('?' * len(season_types))})")
            args.extend(season_types)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        out = []
        for row in self._db.execute(query + " ORDER BY start, espn_id", args):
            provider, spread, total, spread_open, total_open = row[14:]
            has_line = spread is not None or total is not None
            out.append(
                EspnGame(
                    espn_id=row[0],
                    start=datetime.fromisoformat(row[1]),
                    season=row[2],
                    season_type=row[3],
                    home=row[4],
                    away=row[5],
                    neutral=bool(row[6]),
                    status=row[7],
                    completed=bool(row[8]),
                    home_score=row[9],
                    away_score=row[10],
                    home_regulation=row[11],
                    away_regulation=row[12],
                    periods=row[13],
                    line=BookLine(provider or "", spread, total, spread_open, total_open)
                    if has_line
                    else None,
                )
            )
        return out

    def record_box(self, espn_id: str, teams: list[TeamBox], players: list[PlayerBox]) -> None:
        """Replace the box score on record for a game."""
        with self._db:
            self._db.execute("DELETE FROM team_box WHERE espn_id = ?", (espn_id,))
            self._db.execute("DELETE FROM player_box WHERE espn_id = ?", (espn_id,))
            self._db.executemany(
                f"INSERT INTO team_box VALUES ({','.join('?' * (len(fields(TeamBox)) + 1))})",
                [(espn_id, *astuple(team)) for team in teams],
            )
            self._db.executemany(
                "INSERT INTO player_box (espn_id, team, athlete_id, name, starter, played, reason,"
                " minutes, points, fga, fta, reb, ast, tov, plus_minus)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (espn_id, p.team, p.athlete_id, p.name, int(p.starter), int(p.played),
                     p.reason, p.minutes, p.points, p.fga, p.fta, p.reb, p.ast, p.tov,
                     p.plus_minus)
                    for p in players
                ],
            )  # fmt: skip

    def team_boxes(self, espn_id: str) -> dict[str, TeamBox]:
        """Team box scores of a game, by team code; empty if none on record."""
        rows = self._db.execute(
            "SELECT team, fgm, fga, fg3m, fg3a, ftm, fta, oreb, dreb, ast, stl, blk, tov, pf"
            " FROM team_box WHERE espn_id = ?",
            (espn_id,),
        )
        return {row[0]: TeamBox(*row) for row in rows}

    def games_without_box(self, season: int) -> list[str]:
        """Ids of finished games of a season whose box score is not on record yet."""
        rows = self._db.execute(
            "SELECT espn_id FROM games WHERE season = ? AND completed = 1"
            " AND espn_id NOT IN (SELECT espn_id FROM team_box) ORDER BY start",
            (season,),
        )
        return [row[0] for row in rows]

    def player_boxes(self, season: int | None = None) -> dict[str, list[PlayerBox]]:
        """Every player's box score line by game id, of one season or of all on record."""
        rows = self._db.execute(
            "SELECT p.espn_id, p.team, p.athlete_id, p.name, p.starter, p.played, p.reason,"
            " p.minutes, p.points, p.fga, p.fta, p.reb, p.ast, p.tov, p.plus_minus"
            " FROM player_box p JOIN games g ON g.espn_id = p.espn_id"
            + (" WHERE g.season = ?" if season is not None else "")
            + " ORDER BY g.start, g.espn_id, p.team, p.rowid",
            (season,) if season is not None else (),
        )
        boxes: dict[str, list[PlayerBox]] = {}
        for espn_id, team, athlete_id, name, starter, played, reason, *numbers in rows:
            minutes, *counts = numbers
            boxes.setdefault(espn_id, []).append(
                PlayerBox(
                    team,
                    athlete_id,
                    name,
                    bool(starter),
                    bool(played),
                    reason,
                    minutes or 0.0,
                    *(count or 0 for count in counts),
                )
            )
        return boxes

    def player_usage(self, season: int) -> dict[str, PlayerUsage]:
        """Games, minutes and points of every player who appeared in ``season``, by athlete id."""
        rows = self._db.execute(
            "SELECT p.athlete_id, p.name, p.team, p.minutes, p.points"
            " FROM player_box p JOIN games g ON g.espn_id = p.espn_id"
            " WHERE g.season = ? AND p.played = 1 ORDER BY g.start, g.espn_id",
            (season,),
        )
        totals: dict[str, list] = {}
        for athlete_id, name, team, minutes, points in rows:
            entry = totals.setdefault(athlete_id, [name, team, 0, 0.0, 0.0])
            entry[0], entry[1] = name, team  # the latest game wins
            entry[2] += 1
            entry[3] += minutes or 0.0
            entry[4] += points or 0
        return {
            athlete_id: PlayerUsage(athlete_id, name, team, games, minutes / games, points / games)
            for athlete_id, (name, team, games, minutes, points) in totals.items()
        }

    # --- what each scan was priced from ------------------------------------

    def record_anchor(self, anchor: Anchor) -> None:
        """Archive the sportsbook line a scan used for a game.

        Together with the order books of the same moment this is enough to
        reprice the scan later, and to see how quickly each side follows the
        other when a line moves.
        """
        line = anchor.line
        if line.home_spread is None or line.total is None:
            raise ValueError("an anchor needs both a spread and a total")
        with self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO anchors VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (anchor.game, _stamp(anchor.taken_at), line.provider, line.home_spread,
                 line.total, line.p_home_cover, line.p_over, anchor.mu_home, anchor.mu_away,
                 anchor.margin_gap, anchor.total_gap),
            )  # fmt: skip

    def anchors(self, game: str) -> list[Anchor]:
        """Every anchor on record for a game, oldest first."""
        rows = self._db.execute(
            "SELECT taken_at, provider, home_spread, total, p_home_cover, p_over,"
            " mu_home, mu_away, margin_gap, total_gap FROM anchors WHERE game = ?"
            " ORDER BY taken_at",
            (game,),
        )
        return [
            Anchor(
                game=game,
                taken_at=datetime.fromisoformat(row[0]),
                line=BookLine(row[1], row[2], row[3], p_home_cover=row[4], p_over=row[5]),
                mu_home=row[6],
                mu_away=row[7],
                margin_gap=row[8],
                total_gap=row[9],
            )
            for row in rows
        ]

    def scan_times(self, *, excluding: str | None = None) -> list[datetime]:
        """The moments of the scans that priced at least one game, oldest first.

        With ``excluding``, only the scans that priced no game from that source
        (the ``provider`` of an anchor).
        """
        if excluding is None:
            rows = self._db.execute("SELECT DISTINCT taken_at FROM anchors ORDER BY taken_at")
        else:
            rows = self._db.execute(
                "SELECT taken_at FROM anchors GROUP BY taken_at"
                " HAVING SUM(provider = ?) = 0 ORDER BY taken_at",
                (excluding,),
            )
        return [datetime.fromisoformat(row[0]) for row in rows]

    def previous_anchor(self, game: str, before: datetime) -> Anchor | None:
        """The latest anchor on record for a game from strictly before a moment."""
        earlier = [anchor for anchor in self.anchors(game) if anchor.taken_at < before]
        return earlier[-1] if earlier else None

    # --- bets ---------------------------------------------------------------

    def totals_b_rules(self) -> list[str]:
        """The rules with records in ``totals_b_calls``, in order of their first record."""
        rows = self._db.execute(
            "SELECT rule FROM totals_b_calls GROUP BY rule ORDER BY MIN(taken_at), rule"
        )
        return [str(row[0]) for row in rows]

    def totals_b_calls(self, rule: str) -> dict[str, dict[str, Any]]:
        """Every call totals model B has made under an advice rule, by Polymarket game slug."""
        cursor = self._db.execute("SELECT * FROM totals_b_calls WHERE rule = ?", (rule,))
        names = [d[0] for d in cursor.description]
        rows = [dict(zip(names, row)) for row in cursor.fetchall()]
        return {str(row["game"]): row for row in rows}

    def record_totals_b_call(self, call: Any, rule: str) -> None:
        """Keep a call (``nbapoly.livetotals.TotalsCall``) made under an advice rule.

        A game already called under that rule keeps its first call.
        """
        bet = call.bet
        with self._db:
            self._db.execute(
                "INSERT OR IGNORE INTO totals_b_calls (rule, game, taken_at, start, polymarket,"
                " model, move, b2b, note, token_id, label, fair, best_ask, taker_limit, shares,"
                " stake, avg_price) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    rule,
                    call.game.slug,
                    _stamp(call.taken_at),
                    _stamp(call.start),
                    call.polymarket,
                    call.model,
                    call.move,
                    call.b2b,
                    call.note,
                    None if bet is None else bet.quote.token_id,
                    None if bet is None else bet.quote.label,
                    None if bet is None else bet.final_prob,
                    None if bet is None else bet.quote.book.best_ask,
                    None if bet is None else bet.taker_limit,
                    None if bet is None else bet.shares,
                    None if bet is None else bet.stake,
                    None if bet is None else bet.avg_price,
                ),
            )

    # --- the player model's records ---------------------------------------------------

    def record_player_call(self, call: Any) -> None:
        """Keep the player model's record of a game (``nbapoly.liveplayers.PlayersCall``).

        A game already recorded keeps its first record.
        """
        from .liveplayers import players_json

        view = call.view
        with self._db:
            self._db.execute(
                "INSERT OR IGNORE INTO player_calls (game, taken_at, start, home, away, model, sd,"
                " home_win, polymarket, draftkings, b2b, through, players, play)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    call.game.slug,
                    _stamp(call.taken_at),
                    _stamp(call.start),
                    call.game.home,
                    call.game.away,
                    call.model,
                    view.sd,
                    view.home_win,
                    call.polymarket,
                    call.draftkings,
                    view.b2b,
                    None if view.ratings_through is None else view.ratings_through.isoformat(),
                    players_json(view),
                    view.play,
                ),
            )

    def player_calls(self) -> dict[str, dict[str, Any]]:
        """Every game the player model has recorded, by Polymarket game slug."""
        cursor = self._db.execute("SELECT * FROM player_calls")
        names = [d[0] for d in cursor.description]
        return {str(row[0]): dict(zip(names, row)) for row in cursor.fetchall()}

    # --- news for the morale index -------------------------------------------------------

    def record_morale_news(self, items: Iterable[NewsItem], seen_at: datetime) -> int:
        """Keep articles not seen before, as they read now; returns how many were new."""
        stamp = _stamp(seen_at)
        new = 0
        with self._db:
            for item in items:
                cursor = self._db.execute(
                    "INSERT OR IGNORE INTO morale_news (id, kind, published, headline, description,"
                    " teams, athletes, first_seen) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        item.id,
                        item.kind,
                        _stamp(item.published),
                        item.headline,
                        item.description,
                        json.dumps(list(item.teams)),
                        json.dumps([list(tagged) for tagged in item.athletes], ensure_ascii=False),
                        stamp,
                    ),
                )
                new += cursor.rowcount
        return new

    def record_morale_collection(
        self, at: datetime, articles: int, new: int, problems: Sequence[str]
    ) -> None:
        with self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO morale_collections (at, articles, new, problems)"
                " VALUES (?, ?, ?, ?)",
                (_stamp(at), articles, new, json.dumps(list(problems), ensure_ascii=False)),
            )

    def last_morale_collection(
        self, at_or_before: datetime
    ) -> tuple[datetime, int, list[str]] | None:
        """The latest reading of the news by then: when, how many articles, which feeds failed."""
        row = self._db.execute(
            "SELECT at, articles, problems FROM morale_collections WHERE at <= ?"
            " ORDER BY at DESC LIMIT 1",
            (_stamp(at_or_before),),
        ).fetchone()
        if row is None:
            return None
        return datetime.fromisoformat(row[0]), int(row[1]), list(json.loads(row[2]))

    def _morale_rows(self, where: str, args: Sequence[Any]) -> list[tuple[NewsItem, datetime]]:
        rows = self._db.execute(
            "SELECT n.id, n.kind, n.published, n.headline, n.description, n.teams, n.athletes,"
            " n.first_seen FROM morale_news n " + where + " ORDER BY n.published, n.id",
            list(args),
        )
        return [
            (
                NewsItem(
                    id=row[0],
                    kind=row[1],
                    published=datetime.fromisoformat(row[2]),
                    headline=row[3],
                    description=row[4],
                    link=None,
                    teams=tuple(json.loads(row[5])),
                    athletes=tuple((a, name) for a, name in json.loads(row[6])),
                ),
                datetime.fromisoformat(row[7]),
            )
            for row in rows
        ]

    def morale_pending(
        self, scorer: str, published_since: datetime, *, seen_by: datetime | None = None
    ) -> list[NewsItem]:
        """Articles published since ``published_since`` that ``scorer`` has not read; oldest first.

        With ``seen_by``, only those first seen by then.
        """
        where = (
            "WHERE n.published >= ? AND NOT EXISTS (SELECT 1 FROM morale_scores s"
            " WHERE s.id = n.id AND s.scorer = ?)"
        )
        args: list[Any] = [_stamp(published_since), scorer]
        if seen_by is not None:
            where += " AND n.first_seen <= ?"
            args.append(_stamp(seen_by))
        return [item for item, _ in self._morale_rows(where, args)]

    def record_morale_score(
        self, item_id: str, scorer: str, scored_at: datetime, scored: Any
    ) -> None:
        """Keep one scorer's reading of an article (``nbapoly.morale.Scored``); the first one stands."""
        reading = scored.reading
        effects = []
        if reading is not None:
            effects = [
                {
                    "team": e.team,
                    "category": e.category,
                    "points": e.points,
                    "intensity": e.intensity,
                    "confidence": e.confidence,
                    "reason": e.reason,
                }
                for e in reading.effects
            ]
        with self._db:
            self._db.execute(
                "INSERT OR IGNORE INTO morale_scores (id, scorer, scored_at, status, summary, is_new,"
                " availability_only, effects, input_tokens, output_tokens, raw)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    item_id,
                    scorer,
                    _stamp(scored_at),
                    scored.status,
                    None if reading is None else reading.summary,
                    None if reading is None else int(reading.is_new),
                    None if reading is None else int(reading.availability_only),
                    json.dumps(effects, ensure_ascii=False),
                    int(scored.input_tokens),
                    int(scored.output_tokens),
                    scored.raw,
                ),
            )

    def morale_articles(self, scorer: str, published_since: datetime) -> list[Any]:
        """The articles ``scorer`` read without trouble, published since then, with their readings."""
        from .morale import Effect, Reading, ScoredArticle

        rows = self._db.execute(
            "SELECT n.id, n.published, n.first_seen, s.summary, s.is_new, s.availability_only,"
            " s.effects FROM morale_news n JOIN morale_scores s ON s.id = n.id"
            " WHERE s.scorer = ? AND s.status = 'ok' AND n.published >= ?"
            " ORDER BY n.published, n.id",
            (scorer, _stamp(published_since)),
        )
        out = []
        for row in rows:
            effects = tuple(
                Effect(
                    team=e["team"],
                    category=e["category"],
                    points=float(e["points"]),
                    intensity=int(e["intensity"]),
                    confidence=float(e["confidence"]),
                    reason=e.get("reason", ""),
                )
                for e in json.loads(row[6])
            )
            out.append(
                ScoredArticle(
                    news_id=row[0],
                    published=datetime.fromisoformat(row[1]),
                    first_seen=datetime.fromisoformat(row[2]),
                    reading=Reading(row[3] or "", bool(row[4]), bool(row[5]), effects),
                )
            )
        return out

    def morale_usage(self, scorer: str, since: datetime) -> tuple[int, int, int, int]:
        """(articles read, of them read without trouble, input tokens, output tokens) since then."""
        row = self._db.execute(
            "SELECT COUNT(*), COALESCE(SUM(status = 'ok'), 0), COALESCE(SUM(input_tokens), 0),"
            " COALESCE(SUM(output_tokens), 0) FROM morale_scores WHERE scorer = ? AND scored_at >= ?",
            (scorer, _stamp(since)),
        ).fetchone()
        return int(row[0]), int(row[1]), int(row[2]), int(row[3])

    def record_morale_call(
        self,
        game: Any,
        scorer: str,
        taken_at: datetime,
        start: datetime,
        home_index: float,
        away_index: float,
        polymarket: float,
        draftkings: float | None,
        articles: str,
    ) -> None:
        """Keep a game's two morale indexes under ``scorer``; a game already recorded keeps its first."""
        with self._db:
            self._db.execute(
                "INSERT OR IGNORE INTO morale_calls (game, scorer, taken_at, start, home, away,"
                " home_index, away_index, polymarket, draftkings, articles)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    game.slug,
                    scorer,
                    _stamp(taken_at),
                    _stamp(start),
                    game.home,
                    game.away,
                    home_index,
                    away_index,
                    polymarket,
                    draftkings,
                    articles,
                ),
            )

    def morale_calls(self, scorer: str) -> dict[str, dict[str, Any]]:
        """Every game whose morale indexes were recorded under ``scorer``, by game slug."""
        cursor = self._db.execute("SELECT * FROM morale_calls WHERE scorer = ?", (scorer,))
        names = [d[0] for d in cursor.description]
        return {str(row[0]): dict(zip(names, row)) for row in cursor.fetchall()}

    def record_bets(
        self,
        bets: Iterable[Recommendation],
        taken_at: datetime,
        *,
        held: str | None = None,
    ) -> None:
        """Log the bets a scan advised, as it advised them; with ``held``, those it held back.

        This is the record a paper-trading result has to be worked out from:
        prices and sizes as they were given, not as a later version of the
        model would give them. A bet held back is logged too, with the reason,
        so that what holding cost or saved can be counted.
        """
        rows = _bet_rows(bets, taken_at, held)
        with self._db:
            self._db.executemany(
                "INSERT OR REPLACE INTO bets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    def bets(self, game: str | None = None) -> list[LoggedBet]:
        """The bets on record, of one game or of all; oldest first."""
        query = (
            "SELECT token_id, taken_at, game, kind, label, model_prob, market_prob, final_prob,"
            " shares, stake, avg_price, cost_per_share, taker_limit, held FROM bets"
        )
        args: list[Any] = []
        if game is not None:
            query += " WHERE game = ?"
            args.append(game)
        rows = self._db.execute(query + " ORDER BY taken_at, game, label", args)
        return [LoggedBet(row[0], datetime.fromisoformat(row[1]), *row[2:]) for row in rows]

    def record_rule_bets(
        self,
        rule: str,
        bets: Iterable[Recommendation],
        taken_at: datetime,
        *,
        held: str | None = None,
    ) -> None:
        """Log another rule's bets as ``record_bets`` logs the first version's, under ``rule``."""
        rows = [(rule, *row) for row in _bet_rows(bets, taken_at, held)]
        with self._db:
            self._db.executemany(
                "INSERT OR REPLACE INTO rule_bets VALUES"
                " (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    def rule_bets_rules(self) -> list[str]:
        """The rules with bets in ``rule_bets``, in order of their first bet."""
        rows = self._db.execute(
            "SELECT rule FROM rule_bets GROUP BY rule ORDER BY MIN(taken_at), rule"
        )
        return [str(row[0]) for row in rows]

    def rule_bets(self, rule: str, game: str | None = None) -> list[LoggedBet]:
        """``rule``'s bets on record, of one game or of all; oldest first."""
        query = (
            "SELECT token_id, taken_at, game, kind, label, model_prob, market_prob, final_prob,"
            " shares, stake, avg_price, cost_per_share, taker_limit, held FROM rule_bets"
            " WHERE rule = ?"
        )
        args: list[Any] = [rule]
        if game is not None:
            query += " AND game = ?"
            args.append(game)
        rows = self._db.execute(query + " ORDER BY taken_at, game, label", args)
        return [LoggedBet(row[0], datetime.fromisoformat(row[1]), *row[2:]) for row in rows]

    def record_player_margins(self, taken_at: datetime, margins: Iterable[tuple]) -> None:
        """The player model's view of games at a scan.

        Each is (game slug, tip-off, margin, sd, home win), and optionally the margin
        and home win without the injury news (``plain_margin``, ``plain_home_win``).
        """
        stamp = _stamp(taken_at)
        rows = []
        for game, start, margin, sd, home_win, *plain in margins:
            plain_margin, plain_home_win = plain if plain else (None, None)
            rows.append(
                (game, stamp, _stamp(start), margin, sd, home_win, plain_margin, plain_home_win)
            )
        with self._db:
            self._db.executemany(
                "INSERT OR REPLACE INTO player_margins (game, taken_at, start, margin, sd,"
                " home_win, plain_margin, plain_home_win) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    def record_player_totals(
        self, rows: Iterable[tuple[str, datetime, float, float, float]], model: str | None = None
    ) -> None:
        """The player model's expected points: (game, moment, home, away, total), under ``model``.

        Points of a named chance of playing go to ``player_points``, beside the
        first layer's in ``player_totals`` (``model`` None), which they never replace.
        """
        with self._db:
            if model is None:
                self._db.executemany(
                    "INSERT OR REPLACE INTO player_totals VALUES (?, ?, ?, ?, ?)",
                    [(game, _stamp(moment), h, a, t) for game, moment, h, a, t in rows],
                )
            else:
                self._db.executemany(
                    "INSERT OR REPLACE INTO player_points (game, moment, model, home, away, total)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    [(game, _stamp(moment), model, h, a, t) for game, moment, h, a, t in rows],
                )

    def player_totals(
        self, model: str | None = None
    ) -> dict[tuple[str, datetime], tuple[float, float, float]]:
        """The expected (home, away, total) on record under ``model``, by (game, moment).

        The first layer's, kept before chances of playing were named, are under None.
        """
        if model is None:
            rows = self._db.execute("SELECT game, moment, home, away, total FROM player_totals")
        else:
            rows = self._db.execute(
                "SELECT game, moment, home, away, total FROM player_points WHERE model = ?",
                (model,),
            )
        return {(g, datetime.fromisoformat(m)): (h, a, t) for g, m, h, a, t in rows}

    def own_expected(self, model: str) -> dict[str, float]:
        """The totals the own model expected of finished games, by ESPN id."""
        rows = self._db.execute("SELECT game, expected FROM own_expected WHERE model = ?", (model,))
        return {game: float(expected) for game, expected in rows}

    def record_own_expected(self, expected: Mapping[str, float], model: str) -> None:
        with self._db:
            self._db.executemany(
                "INSERT OR REPLACE INTO own_expected VALUES (?, ?, ?)",
                [(game, model, value) for game, value in expected.items()],
            )

    def record_news_read(self, evidence: Any, digest: str, reader: str, read: Any) -> None:
        """One reading of the injury news (``nbapoly.newsplay``), kept under its digest."""
        with self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO news_reads VALUES"
                " (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    digest,
                    reader,
                    _stamp(datetime.now(timezone.utc)),
                    evidence.athlete,
                    evidence.game.espn_id,
                    evidence.text(),
                    read.status,
                    read.verdict,
                    read.minutes,
                    int(read.limited),
                    json.dumps(list(read.basis)),
                    read.reason,
                    read.raw,
                    read.tokens_in,
                    read.tokens_out,
                ),
            )

    def news_read(self, digest: str) -> Any:
        """The reading kept under ``digest``, or None."""
        from .newsplay import Read

        row = self._db.execute(
            "SELECT status, verdict, minutes, limited, basis, reason, raw, tokens_in, tokens_out"
            " FROM news_reads WHERE digest = ?",
            (digest,),
        ).fetchone()
        if row is None:
            return None
        status, verdict, minutes, limited, basis, reason, raw, tokens_in, tokens_out = row
        return Read(
            status,
            verdict=verdict,
            minutes=minutes,
            limited=bool(limited),
            basis=tuple(json.loads(basis)),
            reason=reason,
            raw=raw,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
        )

    def news_reads(self) -> list[dict[str, Any]]:
        """Every reading on record, oldest first."""
        cursor = self._db.execute("SELECT * FROM news_reads ORDER BY read_at, digest")
        names = [d[0] for d in cursor.description]
        return [dict(zip(names, row)) for row in cursor.fetchall()]

    def record_rosters(self, taken_at: datetime, rosters: Mapping[str, Mapping[str, str]]) -> None:
        """The rosters read at a scan: team -> athlete id -> name."""
        stamp = _stamp(taken_at)
        with self._db:
            self._db.executemany(
                "INSERT OR REPLACE INTO rosters VALUES (?, ?, ?, ?)",
                [
                    (stamp, team, str(athlete), str(name))
                    for team, players in rosters.items()
                    for athlete, name in players.items()
                ],
            )

    def rosters_at(self, taken_at: datetime) -> dict[str, dict[str, str]]:
        """The rosters read at the scan of ``taken_at``: team -> athlete id -> name."""
        out: dict[str, dict[str, str]] = {}
        for team, athlete, name in self._db.execute(
            "SELECT team, athlete_id, name FROM rosters WHERE taken_at = ? ORDER BY team, rowid",
            (_stamp(taken_at),),
        ):
            out.setdefault(team, {})[athlete] = name
        return out

    def record_player_news(
        self, taken_at: datetime, rows: Iterable[tuple[str, Any, float | None]]
    ) -> None:
        """What the news did at a scan: (game slug, ``newsplay.Decision``, chance by the report)."""
        stamp = _stamp(taken_at)
        with self._db:
            self._db.executemany(
                "INSERT OR REPLACE INTO player_news VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        game,
                        stamp,
                        d.athlete,
                        d.team,
                        d.state,
                        _stamp(d.since) if d.since is not None else None,
                        report_chance,
                        d.verdict,
                        d.chance,
                        d.minutes,
                        d.why,
                        _stamp(d.basis_at) if d.basis_at is not None else None,
                        d.digest,
                    )
                    for game, d, report_chance in rows
                ],
            )

    def player_news(self, game: str | None = None) -> list[dict[str, Any]]:
        """The news's decisions on record, of one game or of all; oldest first."""
        query = "SELECT * FROM player_news"
        args: list[Any] = []
        if game is not None:
            query += " WHERE game = ?"
            args.append(game)
        cursor = self._db.execute(query + " ORDER BY taken_at, game, athlete", args)
        names = [d[0] for d in cursor.description]
        return [dict(zip(names, row)) for row in cursor.fetchall()]

    def player_margins(self, game: str | None = None) -> list[dict[str, Any]]:
        """The player model's margins on record, of one game or of all; oldest first."""
        query = "SELECT * FROM player_margins"
        args: list[Any] = []
        if game is not None:
            query += " WHERE game = ?"
            args.append(game)
        cursor = self._db.execute(query + " ORDER BY taken_at, game", args)
        names = [d[0] for d in cursor.description]
        return [dict(zip(names, row)) for row in cursor.fetchall()]

    def record_injury_report(self, injuries: list[Injury], seen_at: datetime) -> bool:
        """Archive the injury list, unless it is the same as the last one on record.

        Returns whether anything was stored. Whole lists are kept, not single
        changes, so that who had dropped off the list by a given moment can be
        read back as well.
        """
        entries = [
            {**asdict(injury), "updated": _stamp(injury.updated) if injury.updated else None}
            for injury in sorted(injuries, key=lambda i: (i.team, i.athlete_id))
        ]
        text = json.dumps(entries, ensure_ascii=False, sort_keys=True)
        last = self._db.execute(
            "SELECT entries FROM injury_reports ORDER BY seen_at DESC LIMIT 1"
        ).fetchone()
        if last is not None and last[0] == text:
            return False
        with self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO injury_reports VALUES (?, ?)", (_stamp(seen_at), text)
            )
        return True

    def latest_injury_report(
        self, at_or_before: datetime | None = None
    ) -> tuple[datetime, list[Injury]] | None:
        """The most recent injury list on record, optionally no later than a given moment."""
        query, args = "SELECT seen_at, entries FROM injury_reports", []
        if at_or_before is not None:
            query += " WHERE seen_at <= ?"
            args.append(_stamp(at_or_before))
        row = self._db.execute(query + " ORDER BY seen_at DESC LIMIT 1", args).fetchone()
        if row is None:
            return None
        injuries = [
            Injury(
                **{
                    **entry,
                    "updated": datetime.fromisoformat(entry["updated"])
                    if entry["updated"]
                    else None,
                }
            )
            for entry in json.loads(row[1])
        ]
        return datetime.fromisoformat(row[0]), injuries

    # --- news ---------------------------------------------------------------

    def record_news(self, items: Iterable[NewsItem], seen_at: datetime) -> list[NewsItem]:
        """Archive articles; returns those that say something not on record, in the order given.

        That is an article not seen before, or one whose headline has changed:
        ESPN rewrites a headline in place as a story develops ("Sources: ..."
        becomes the announcement, "questionable" becomes "out"). An article
        already on record keeps the moment it was first seen, and each of its
        headlines the moment that wording was (``news_wordings``): the earliest
        this tool could have known, which is what a later look at how fast
        lines follow the news has to go by.
        """
        stamp = _stamp(seen_at)
        fresh: list[NewsItem] = []
        with self._db:
            for item in items:
                known = self._db.execute(
                    "SELECT headline FROM news WHERE id = ?", (item.id,)
                ).fetchone()
                if known is None or known[0] != item.headline:
                    fresh.append(item)
                    self._db.execute(
                        "INSERT OR IGNORE INTO news_wordings (id, headline, seen_at)"
                        " VALUES (?, ?, ?)",
                        (item.id, item.headline, stamp),
                    )
                self._db.execute(
                    """
                    INSERT INTO news
                        (id, kind, published, headline, description, link, teams, athletes,
                         first_seen)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        kind = excluded.kind,
                        published = excluded.published,
                        headline = excluded.headline,
                        description = excluded.description,
                        link = excluded.link,
                        teams = excluded.teams,
                        athletes = excluded.athletes
                    """,
                    (
                        item.id,
                        item.kind,
                        _stamp(item.published),
                        item.headline,
                        item.description,
                        item.link,
                        json.dumps(list(item.teams)),
                        json.dumps([list(tagged) for tagged in item.athletes], ensure_ascii=False),
                        stamp,
                    ),
                )
        return fresh

    def news(self, published_since: datetime | None = None) -> list[tuple[NewsItem, datetime]]:
        """Articles on record, each with when it was first seen; latest published first."""
        query = (
            "SELECT id, kind, published, headline, description, link, teams, athletes, first_seen"
            " FROM news"
        )
        args: list[Any] = []
        if published_since is not None:
            query += " WHERE published >= ?"
            args.append(_stamp(published_since))
        rows = self._db.execute(query + " ORDER BY published DESC, id DESC", args)
        return [
            (
                NewsItem(
                    id=row[0],
                    kind=row[1],
                    published=datetime.fromisoformat(row[2]),
                    headline=row[3],
                    description=row[4],
                    link=row[5],
                    teams=tuple(json.loads(row[6])),
                    athletes=tuple((athlete_id, name) for athlete_id, name in json.loads(row[7])),
                ),
                datetime.fromisoformat(row[8]),
            )
            for row in rows
        ]

    def news_wordings(self, article_id: str) -> list[tuple[str, datetime]]:
        """The headlines an article has carried, each with when it was first seen; oldest first."""
        rows = self._db.execute(
            "SELECT headline, seen_at FROM news_wordings WHERE id = ? ORDER BY seen_at, rowid",
            (article_id,),
        )
        return [(row[0], datetime.fromisoformat(row[1])) for row in rows]

    def outcome(self, token_id: str) -> tuple[Market, Outcome] | None:
        """The outcome a token stands for and the market it belongs to; None if not on record."""
        row = self._db.execute(
            "SELECT m.raw FROM outcomes o JOIN markets m ON m.slug = o.market_slug"
            " WHERE o.token_id = ?",
            (token_id,),
        ).fetchone()
        if row is None:
            return None
        try:
            market = parse_market(json.loads(row[0]))
        except UnsupportedMarket:
            return None
        for outcome in market.outcomes:
            if outcome.token_id == token_id:
                return market, outcome
        return None

    def market_raw(self, slug: str) -> dict[str, Any] | None:
        """The market object as last seen, without its bulky fields."""
        row = self._db.execute("SELECT raw FROM markets WHERE slug = ?", (slug,)).fetchone()
        return json.loads(row[0]) if row else None

    def market_seen(self, slug: str) -> tuple[datetime, datetime] | None:
        """When the market was first and last seen."""
        row = self._db.execute(
            "SELECT first_seen, last_seen FROM markets WHERE slug = ?", (slug,)
        ).fetchone()
        if row is None:
            return None
        return datetime.fromisoformat(row[0]), datetime.fromisoformat(row[1])

    def all_markets(self) -> list[tuple[Market, dict[str, Any]]]:
        """Every archived market this version can read, with its raw terms, soonest game first."""
        out = []
        for (raw,) in self._db.execute("SELECT raw FROM markets ORDER BY start, slug"):
            terms = json.loads(raw)
            try:
                out.append((parse_market(terms), terms))
            except UnsupportedMarket:
                continue
        return out

    def first_book_time(self, token_ids: Iterable[str]) -> datetime | None:
        """When a book of any of these tokens was first archived."""
        tokens = list(token_ids)
        if not tokens:
            return None
        marks = ",".join("?" * len(tokens))
        row = self._db.execute(
            f"SELECT MIN(taken_at) FROM books WHERE token_id IN ({marks})", tokens
        ).fetchone()
        return datetime.fromisoformat(row[0]) if row and row[0] else None

    def books_of(self, taken_at: datetime, token_ids: Iterable[str]) -> dict[str, OrderBook]:
        """The books of these tokens archived at one moment."""
        tokens = list(token_ids)
        if not tokens:
            return {}
        marks = ",".join("?" * len(tokens))
        rows = self._db.execute(
            f"SELECT token_id, bids, asks FROM books WHERE taken_at = ? AND token_id IN ({marks})",
            [_stamp(taken_at), *tokens],
        )
        return {token: OrderBook(bids=_levels(b), asks=_levels(a)) for token, b, a in rows}
