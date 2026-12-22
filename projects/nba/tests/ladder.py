"""A made-up Polymarket ladder for one game, priced from chosen expected scores.

Real ladders have dozens of lines per game; tests need a few, with prices that
are consistent with one another the way a market maker's are.
"""

from __future__ import annotations

from datetime import datetime

from samples import FEE_FIELDS

from nbapoly import Level, OrderBook, ScoreModel, simulate
from nbapoly.teams import BY_CODE

#: Simulation size for pricing test ladders: enough for prices good to a tenth of a cent.
N = 200_000


def _pt(line: float) -> str:
    whole, half = divmod(round(abs(line) * 10), 10)
    return f"{whole}pt{half}"


def _two_sided(fair: float, half_spread: float, size: float) -> tuple[OrderBook, OrderBook]:
    """Books of a market's two outcomes around ``fair``; the second mirrors the first."""
    bid = round(min(max(fair - half_spread, 0.001), 0.998), 3)
    ask = round(min(max(fair + half_spread, bid + 0.001), 0.999), 3)
    first = OrderBook(bids=[Level(bid, size)], asks=[Level(ask, size)])
    second = OrderBook(bids=[Level(round(1 - ask, 3), size)], asks=[Level(round(1 - bid, 3), size)])
    return first, second


def ladder(
    away: str,
    home: str,
    date: str,
    start: datetime,
    *,
    mu_home: float,
    mu_away: float,
    home_spreads: tuple[float, ...] = (),
    totals: tuple[float, ...] = (),
    team_totals: tuple[tuple[str, float], ...] = (),
    half_spread: float = 0.005,
    size: float = 5_000.0,
) -> tuple[list[dict], dict[str, OrderBook]]:
    """Gamma market objects and CLOB books for one game.

    ``home_spreads`` are handicaps on the home side (-9.5: home gives 9.5);
    the market is then listed the way Polymarket lists it, favourite first.
    Every price is the simulated fair value for the given expected scores,
    quoted ``half_spread`` either side on a tenth-of-a-cent grid.
    """
    game = f"nba-{away}-{home}-{date}"
    sample = simulate(ScoreModel(mu_home=mu_home, mu_away=mu_away), n=N, seed=0)
    common = {
        **FEE_FIELDS,
        "orderPriceMinTickSize": 0.001,
        "gameStartTime": start.strftime("%Y-%m-%d %H:%M:%S+00"),
    }
    markets: list[dict] = []
    books: dict[str, OrderBook] = {}

    def add(slug: str, fair: float, fields: dict) -> None:
        tokens = [f"{slug}:0", f"{slug}:1"]
        markets.append({"slug": slug, "clobTokenIds": tokens, **fields, **common})
        books[tokens[0]], books[tokens[1]] = _two_sided(fair, half_spread, size)

    for handicap in home_spreads:
        # Polymarket lists the side giving the points first.
        side, giver, taker = ("home", home, away) if handicap < 0 else ("away", away, home)
        add(
            f"{game}-spread-{side}-{_pt(handicap)}",
            sample.cover(side, -abs(handicap)).win,  # type: ignore[arg-type]
            {
                "question": f"Spread: {BY_CODE[giver].nickname} ({-abs(handicap):g})",
                "sportsMarketType": "spreads",
                "line": -abs(handicap),
                "outcomes": [BY_CODE[giver].nickname, BY_CODE[taker].nickname],
            },
        )
    for line in totals:
        add(
            f"{game}-total-{_pt(line)}",
            sample.total_over(line).win,
            {
                "question": f"{BY_CODE[away].nickname} vs. {BY_CODE[home].nickname}: O/U {line:g}",
                "sportsMarketType": "totals",
                "line": line,
                "outcomes": ["Over", "Under"],
            },
        )
    for team, line in team_totals:
        add(
            f"{game}-team-total-{team}-{_pt(line)}",
            sample.team_total_over("home" if team == home else "away", line).win,
            {
                "question": f"{BY_CODE[team].nickname} Team Total: O/U {line:g}",
                "sportsMarketType": "team_totals",
                "line": line,
                "outcomes": ["Over", "Under"],
            },
        )
    return markets, books
