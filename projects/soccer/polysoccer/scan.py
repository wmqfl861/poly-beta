"""One look at the coming matches: read, fit, price, record, bet on paper."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

from polybeta.core import Client, Unavailable

from . import VERSION, rules
from .contracts import LEAGUES, Listing, Match, read
from .store import Store, moment, stamp

#: A contract's quote is kept once in each of these stretches (hours before kickoff), the
#: first time it is seen there; in the last one the newest replaces the one before, so that
#: it ends up being the closing price.
SLOTS = (36.0, 24.0, 12.0, 6.0, 3.0, 1.0)
LAST = len(SLOTS) - 1


@lru_cache
def code_mark() -> str:
    """Which code this is, by its content: a run from a changed copy shows."""
    here = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(here.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()[:10]


def slot(hours: float) -> int:
    return sum(hours <= edge for edge in SLOTS) - 1


@dataclass
class Seen:
    matches: int = 0
    priced: int = 0
    quotes: int = 0
    takes: int = 0
    bids: int = 0
    withdrawn: int = 0
    skipped: Counter = field(default_factory=Counter)
    problems: list[str] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)


def fetch(client: Client, leagues: Iterable[str], problems: list[str], **filters: object) -> list[dict]:
    """The leagues' events. A league that cannot be read is a problem of its own."""
    known = {str(s.get("sport") or "").lower(): s for s in client.sports()}
    found: list[dict] = []
    for code in leagues:
        series = [s for s in str((known.get(code) or {}).get("series") or "").split(",") if s.strip()]
        if not series:
            problems.append(f"{LEAGUES[code]}：Polymarket 的联赛列表里没有 {code}")
            continue
        for number in series:
            try:
                found += client.events(series_id=int(number), **filters)
            except Unavailable as error:
                problems.append(f"{LEAGUES[code]}：{error}")
    return found


def scan(store: Store, client: Client, now: datetime, leagues: Iterable[str] = LEAGUES) -> Seen:
    seen = Seen()
    matches, left_out = read(fetch(client, leagues, seen.problems, closed="false"))
    seen.skipped.update(left_out)
    first, last = (now + timedelta(hours=h) for h in rules.HOURS)
    coming = [m for m in matches if not m.live and first <= m.kickoff <= last]
    seen.matches = len(coming)
    tokens = [t for m in coming for item in m.listings if item.open for t in (item.yes, item.no)]
    books = client.books(tokens) if tokens else {}
    number = store.add("scans", at=stamp(now), version=VERSION, code=code_mark(), matches=len(coming))
    for match in matches:
        _follow_kickoff(store, match)
    for match in coming:
        fitted = rules.anchor(match, books)
        if isinstance(fitted, str):
            seen.skipped[fitted] += 1
            store.add("anchors", scan=number, match=match.key, note=fitted)
            _withdraw(store, match.key, now, seen)  # nothing to hold them against
            continue
        seen.priced += 1
        scores = fitted.scores
        store.add(
            "anchors", scan=number, match=match.key, home=scores.home, away=scores.away, rho=scores.rho,
            miss=float(abs(fitted.misses).max()), markets=len(fitted.misses),
        )  # fmt: skip
        hours = (match.kickoff - now).total_seconds() / 3600
        for quote in rules.quotes(match, books, fitted):
            seen.quotes += _record_quote(store, match, quote, number, now, hours)
            _bet(store, match, quote, number, now, hours, seen)
    # Bids on matches that are no longer listed, or too close now, are withdrawn too.
    keys = {m.key for m in coming}
    for row in store.rows("SELECT DISTINCT match FROM bets WHERE style='make' AND until IS NULL"):
        if row["match"] not in keys:
            _withdraw(store, row["match"], now, seen)
    store.change(
        "UPDATE scans SET priced=?, note=? WHERE id=?",
        (seen.priced, "；".join(seen.problems) or None, number),
    )
    store.save()
    return seen


def _follow_kickoff(store: Store, match: Match) -> None:
    """A match on record that is put off gets its new kickoff, and closes again there."""
    old = store.rows("SELECT kickoff FROM matches WHERE key=?", (match.key,))
    if not old or old[0]["kickoff"] == stamp(match.kickoff):
        return
    store.change("UPDATE matches SET kickoff=? WHERE key=?", (stamp(match.kickoff), match.key))
    if abs((match.kickoff - moment(old[0]["kickoff"])).total_seconds()) > 3600:
        store.change(
            "UPDATE contracts SET close=NULL, close_from=NULL WHERE match=? AND paid IS NULL", (match.key,)
        )


def record_contract(store: Store, match: Match, item: Listing) -> None:
    contract = item.contract
    store.change(
        "INSERT OR IGNORE INTO matches(key, league, home, away, kickoff) VALUES(?,?,?,?,?)",
        (match.key, match.league, match.home, match.away, stamp(match.kickoff)),
    )
    store.change(
        "INSERT OR IGNORE INTO contracts(yes, no, match, condition, kind, side, line, period, score, family,"
        " title, rate, exponent) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            item.yes, item.no, match.key, item.condition, contract.kind, contract.side, contract.line,
            contract.period, json.dumps(contract.score) if contract.score else None, contract.family,
            item.title, item.fee.rate, item.fee.exponent,
        ),
    )  # fmt: skip


def _record_quote(
    store: Store, match: Match, quote: rules.Quote, number: int, now: datetime, hours: float
) -> int:
    place, token = slot(hours), quote.listing.yes
    record_contract(store, match, quote.listing)
    there = store.rows(
        "SELECT 1 FROM quotes WHERE yes=? AND version=? AND slot=?", (token, VERSION, place)
    )
    if there and place != LAST:
        return 0
    store.add(
        "quotes", replace=True, yes=token, version=VERSION, slot=place, scan=number, at=stamp(now),
        hours=hours, bid=quote.yes.bid, ask=quote.yes.ask, fair=quote.fair, error=quote.error,
    )  # fmt: skip
    return 1


def _withdraw(store: Store, match: str, now: datetime, seen: Seen, yes: str | None = None) -> None:
    more, values = (" AND yes=?", (yes,)) if yes else ("", ())
    seen.withdrawn += store.change(
        f"UPDATE bets SET until=? WHERE match=? AND style='make' AND until IS NULL{more}",
        (stamp(now), match, *values),
    )


def _bet(
    store: Store, match: Match, quote: rules.Quote, number: int, now: datetime, hours: float, seen: Seen
) -> None:
    """At most one purchase per contract and version. A bid stands until the next look
    asks for another price or for none."""
    token = quote.listing.yes
    past = store.rows("SELECT * FROM bets WHERE yes=? AND version=?", (token, VERSION))
    if any(row["style"] == "take" for row in past):
        return
    standing = next((row for row in past if row["until"] is None), None)
    bet = rules.decide(quote, hours)
    if (
        bet is not None
        and standing is not None
        and (bet.style, bet.side) == ("make", standing["side"])
        and abs(bet.price - standing["price"]) < 1e-9
    ):
        return
    if standing is not None:
        _withdraw(store, match.key, now, seen, token)
    if bet is None:
        return
    # A bid may have been filled already, which only the trades will tell: from here on the
    # contract stays with the side it began on, and ``settle`` stops at one stake in all.
    if past and past[0]["side"] != bet.side:
        return
    listing = quote.listing
    store.add(
        "bets", version=VERSION, scan=number, match=match.key, yes=token,
        token=listing.yes if bet.side == "yes" else listing.no, side=bet.side, style=bet.style,
        at=stamp(now), hours=hours, price=bet.price, shares=bet.shares, cost=bet.cost,
        fair=quote.fair if bet.side == "yes" else 1 - quote.fair, error=quote.error, value=bet.value,
        queue=bet.queue, filled=bet.shares if bet.style == "take" else None,
    )  # fmt: skip
    if bet.style == "take":
        seen.takes += 1
    else:
        seen.bids += 1
    seen.lines.append(
        f"{'吃单' if bet.style == 'take' else '挂单'} {LEAGUES[match.league]} {match.home} – {match.away}｜"
        f"{listing.title}｜{'是' if bet.side == 'yes' else '否'} {bet.price:.3f}，"
        f"算出来值 {bet.value:.3f}，{bet.shares:.0f} 份"
    )
