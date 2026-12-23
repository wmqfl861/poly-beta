"""The same question asked of matches that are over: did the thin markets come round to the
fitted price? From Polymarket's own price history, without waiting for new matches.

The history holds middle prices and no order books, so spreads are assumed here, and a
result from here only says whether the fitted price knows anything. Whether it can be
bought at a profit is for the live record. Prices are kept on disk, so a study that was
cut short goes on where it stopped.
"""

from __future__ import annotations

import json
from bisect import bisect_right
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from polybeta.core import Client, Unavailable, market_payouts

from . import rules
from .contracts import LEAGUES, Match, read
from .model import fit
from .scan import fetch
from .settle import CLOSE_GAP, CLOSE_WINDOW

HORIZONS = (24, 12, 6)
"""Hours before kickoff at which the match is priced."""
LATER = 3.0
"""Hours after such a moment at which the thin price is read again (see ``evidence.movement``)."""
STALE = 6.0
"""Hours: a price older than this at such a moment is no price."""
ANCHOR_HALF_SPREAD = 0.01
SKIPPED = ("score", "other_score")
"""Three dozen exact scores a match cost more requests than they tell."""


@dataclass
class Study:
    matches: int = 0
    rows: list[dict] = field(default_factory=list)
    skipped: Counter = field(default_factory=Counter)
    problems: list[str] = field(default_factory=list)


class History:
    """Prices of one token over the two days before kickoff, asked for once."""

    def __init__(self, client: Client, folder: Path) -> None:
        self.client, self.folder = client, folder
        folder.mkdir(parents=True, exist_ok=True)

    def of(self, match: Match, tokens: Iterable[str]) -> dict[str, list[tuple[int, float]]]:
        path = self.folder / f"{match.key}.json"
        kept: dict[str, list] = json.loads(path.read_text()) if path.exists() else {}
        start = (match.kickoff - timedelta(hours=max(HORIZONS) + STALE)).timestamp()
        wanted = list(tokens)
        missing = [t for t in wanted if t not in kept]
        try:
            for token in missing:
                kept[token] = self.client.prices(token, start, match.kickoff.timestamp())
        finally:
            if missing:
                path.write_text(json.dumps(kept))
        return {t: [(int(m), float(p)) for m, p in kept[t]] for t in wanted}


def _at(points: list[tuple[int, float]], when: float) -> float | None:
    place = bisect_right(points, (when, float("inf"))) - 1
    if place < 0 or when - points[place][0] > STALE * 3600:
        return None
    return points[place][1]


def study(
    client: Client,
    folder: Path,
    now: datetime,
    *,
    days: int = 60,
    leagues: Iterable[str] = LEAGUES,
    limit: int = 200,
) -> Study:
    out = Study()
    events, _ = fetch(client, leagues, out.problems, closed="true")
    paid: dict[str, float] = {}
    for event in events:
        for market in event.get("markets") or []:
            paid.update(market_payouts(market))
    matches, out.skipped = read(events)
    over = [m for m in matches if now - timedelta(days=days) <= m.kickoff <= now - timedelta(hours=3)]
    history = History(client, folder)
    for match in sorted(over, key=lambda m: m.kickoff, reverse=True)[:limit]:
        items = [i for i in match.listings if i.contract.kind not in SKIPPED]
        try:
            points = history.of(match, [i.yes for i in items])
        except Unavailable as error:
            out.problems.append(f"{match.key}：{error}")
            if len(out.problems) >= 5:
                break
            continue
        out.matches += 1
        for hours in HORIZONS:
            out.rows += _rows(match, items, points, paid, hours, out.skipped)
    return out


def _rows(match: Match, items: list, points: dict, paid: dict, hours: float, skipped: Counter) -> list[dict]:
    when = (match.kickoff - timedelta(hours=hours)).timestamp()
    price = {i.yes: _at(points[i.yes], when) for i in items}
    low, high = rules.ANCHOR_RANGE
    main = [i for i in items if i.contract.anchors and price[i.yes] is not None]
    main = [i for i in main if low <= price[i.yes] <= high]
    results = sum(i.contract.kind != "over" for i in main)
    if results < 3 or len(main) - results < rules.MIN_TOTALS:
        skipped[f"{hours} 小时前主盘价格不全"] += 1
        return []
    fitted = fit([i.contract for i in main], [price[i.yes] for i in main], [2 * ANCHOR_HALF_SPREAD] * len(main))
    if abs(fitted.misses).max() > rules.WORST_MISS:
        skipped[f"{hours} 小时前主盘互相对不上"] += 1
        return []
    others = [i for i in items if not i.contract.anchors and price[i.yes] is not None]
    others = [i for i in others if rules.PRICES[0] <= price[i.yes] <= rules.PRICES[1]]
    if not others:
        return []
    fair, error = fitted.price([i.contract for i in others])
    window = (match.kickoff - CLOSE_WINDOW).timestamp()
    end = (match.kickoff - CLOSE_GAP).timestamp()
    out = []
    for item, value, wobble in zip(others, fair.tolist(), error.tolist(), strict=True):
        late = sorted(p for t, p in points[item.yes] if window <= t <= end)
        out.append(
            {
                "match": match.key,
                "yes": item.yes,
                "family": item.contract.family,
                "hours": hours,
                "mid": price[item.yes],
                "later": _at(points[item.yes], when + LATER * 3600),
                "fair": value,
                "error": wobble,
                "close": late[len(late) // 2] if late else _at(points[item.yes], end),
                "paid": paid.get(item.yes),
                "when": match.kickoff.timestamp(),
            }
        )
    return out
