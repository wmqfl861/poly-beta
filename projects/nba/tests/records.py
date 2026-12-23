"""A made-up scan database with the own model's and the player model's records, for the checks.

Games over ``days`` US game days from 2026-12-08, recorded 20 hours before tip-off as the
scans record them: Polymarket's ladder and the own model's fair value (``anchors``) at the
record, the rules' records and paper bets (``totals_b_calls``, ``player_calls``), the
closing prices of most games and the final scores of all but the last day. Every number is
invented; it is for the registered checks' tests only.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
from ladder import ladder

from nbapoly import Store, parse_market
from nbapoly.espn import BookLine, EspnGame
from nbapoly.ownmodel import SPREAD_RULE, TOTAL_RULE, W_MARGIN, W_TOTAL
from nbapoly.playertotals import RULE as PLAYERS_TOTAL_RULE
from nbapoly.store import Anchor

FIRST = date(2026, 12, 8)
TEAMS = ("atl", "bos", "bkn", "cha", "chi", "cle", "dal", "den", "det", "gsw", "hou", "ind",
         "lac", "lal", "mem", "mia", "mil", "min", "nop", "nyk", "okc", "orl", "phi", "phx",
         "por", "sac", "sas", "tor", "uta", "was")  # fmt: skip
#: How far before tip-off each game is recorded.
LEAD = timedelta(hours=20)
OVERTIME = 1.2


def _call(slug: str, taken_at: datetime, start: datetime, polymarket: float, model: float,
          fair: float, bet: SimpleNamespace | None) -> SimpleNamespace:  # fmt: skip
    return SimpleNamespace(
        game=SimpleNamespace(slug=slug),
        taken_at=taken_at,
        start=start,
        polymarket=polymarket,
        model=model,
        move=model - polymarket,
        b2b=0.0,
        note=bet.quote.label if bet is not None else "没有扣掉手续费后优势达到 1% 的线",
        bet=bet,
        fair=fair,
    )


def _bet(token: str, label: str, ask: float, stake: float, prob: float) -> SimpleNamespace:
    cost = ask + 0.05 * ask * (1.0 - ask)
    return SimpleNamespace(
        quote=SimpleNamespace(token_id=token, label=label, book=SimpleNamespace(best_ask=ask)),
        final_prob=prob,
        taker_limit=round(ask + 0.01, 2),
        shares=stake / cost,
        stake=stake,
        avg_price=ask,
    )


def fill(store: Store, *, days: int = 8, per_day: int = 3, seed: int = 7,
         unplayed: int = 0, first: date = FIRST) -> list[str]:  # fmt: skip
    """Record ``per_day`` games a day; the first ``unplayed`` player records have no ``play``.

    Returns the games' slugs, oldest first.
    """
    rng = np.random.default_rng(seed)
    slugs = []
    for d in range(days):
        day = first + timedelta(days=d)
        for g in range(per_day):
            number = d * per_day + g
            away, home = TEAMS[(2 * number) % 30], TEAMS[(2 * number + 1) % 30]
            start = datetime(day.year, day.month, day.day, tzinfo=timezone.utc) + timedelta(
                days=1, minutes=30 * g
            )
            taken_at = start - LEAD
            margin, total = float(rng.normal(3.0, 5.0)), float(rng.normal(225.0, 8.0))
            margin_gap, total_gap = float(rng.normal(0.0, 3.0)), float(rng.normal(0.0, 6.0))
            spreads = tuple(-(round(margin) + k + 0.5) for k in (-2, -1, 0, 1))
            totals = tuple(round(total) + k + 0.5 for k in (-3, -1, 1, 3))
            regulation = total - OVERTIME
            markets, books = ladder(away, home, day.isoformat(), start,
                                    mu_home=(regulation + margin) / 2,
                                    mu_away=(regulation - margin) / 2,
                                    home_spreads=spreads, totals=totals)  # fmt: skip
            slug = markets[0]["slug"].split("-spread-")[0]
            slugs.append(slug)
            for raw in markets:
                store.record_market(parse_market(raw), raw, taken_at)
            for token, book in books.items():
                store.record_book(token, book, taken_at)
            own_margin, own_total = margin + margin_gap, total + total_gap
            fair_margin = margin + W_MARGIN * margin_gap
            fair_total = total + W_TOTAL * total_gap
            store.record_anchor(
                Anchor(
                    slug,
                    taken_at,
                    BookLine("自建模型", -fair_margin, fair_total, p_home_cover=0.5, p_over=0.5),
                    (fair_total - OVERTIME + fair_margin) / 2,
                    (fair_total - OVERTIME - fair_margin) / 2,
                    margin - fair_margin,
                    total - fair_total,
                )
            )
            # The rules' records: a spread and a total on every other game.
            spread_token = f"{markets[1]['slug']}:0"
            total_token = f"{markets[4 + (1 if total_gap > 0 else 2)]['slug']}:0"
            spread_bet = total_bet = None
            if number % 2 == 0:
                ask = round(float(books[spread_token].best_ask), 2)
                spread_bet = _bet(spread_token, f"spread {number}", ask, 4.0 + number % 5, 0.55)
            if number % 3 != 1:
                ask = round(float(books[total_token].best_ask), 2)
                total_bet = _bet(total_token, f"total {number}", ask, 3.0 + number % 4, 0.54)
            store.record_totals_b_call(
                _call(slug, taken_at, start, margin, own_margin, fair_margin, spread_bet),
                SPREAD_RULE,
            )
            store.record_totals_b_call(
                _call(slug, taken_at, start, total, own_total, fair_total, total_bet), TOTAL_RULE
            )
            store._db.execute(
                "INSERT INTO player_calls (game, taken_at, start, home, away, model, sd, home_win,"
                " polymarket, draftkings, b2b, through, players, play)"
                " VALUES (?, ?, ?, ?, ?, ?, 14.4, 0.6, ?, NULL, 0, ?, '{}', ?)",
                (slug, taken_at.isoformat(), start.isoformat(), home, away, own_margin, margin,
                 (day - timedelta(days=1)).isoformat(),
                 None if number < unplayed else "status-1"),
            )  # fmt: skip
            store._db.commit()
            if abs(margin_gap) >= 3.0:
                ask = round(float(books[spread_token].best_ask), 2)
                bet = _bet(spread_token, f"players {number}", ask, 5.0, 0.56)
                store.record_totals_b_call(
                    _call(slug, taken_at, start, margin, own_margin, own_margin, bet),
                    "players-3pt",
                )
            # The player model's total 4 points or more away buys the over or the under.
            bet = None
            if abs(total_gap) >= 4.0:
                over = total_gap > 0
                line = 1 if over else 2
                token = f"{markets[4 + line]['slug']}:{0 if over else 1}"
                ask = round(float(books[token].best_ask), 2)
                bet = _bet(token, f"全场{'大' if over else '小'} {totals[line]:g}", ask, 6.0, 0.57)
            store.record_totals_b_call(
                _call(slug, taken_at, start, total, own_total, own_total, bet), PLAYERS_TOTAL_RULE
            )
            # Polymarket at the close moved part of the way to the model, on most games.
            if number % 4 != 3:
                close_markets, close_books = ladder(
                    away, home, day.isoformat(), start,
                    mu_home=(regulation + 0.3 * total_gap + margin + 0.4 * margin_gap) / 2,
                    mu_away=(regulation + 0.3 * total_gap - margin - 0.4 * margin_gap) / 2,
                    home_spreads=spreads, totals=totals,
                )  # fmt: skip
                at = start - timedelta(minutes=5)
                store.record_closes(
                    {
                        f"{raw['slug']}:0": (float(close_books[f"{raw['slug']}:0"].mid), at)
                        for raw in close_markets
                    },
                    start,
                    start,
                )
            if d < days - 1:
                result = round(margin + 0.3 * margin_gap + float(rng.normal(0.0, 12.0)))
                points = round(total + 0.3 * total_gap + float(rng.normal(0.0, 18.0)))
                home_points = (points + result) // 2
                away_points = points - home_points
                store.record_game(
                    EspnGame(
                        espn_id=str(401910000 + number),
                        start=start,
                        season=2027,
                        season_type=2,
                        home=home,
                        away=away,
                        neutral=False,
                        status="STATUS_FINAL",
                        completed=True,
                        home_score=home_points,
                        away_score=away_points,
                        home_regulation=home_points,
                        away_regulation=away_points,
                        periods=4,
                    ),
                    start + timedelta(hours=3),
                )
    return slugs
