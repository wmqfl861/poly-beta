"""One look at the coming matches: read, fit, price, record, bet on paper."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from collections.abc import Callable, Iterable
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
SECOND_LOOK = timedelta(hours=2.75)
"""The next look at a price, at least this much later, is kept beside the first: what was off
in one reading must not count as the price coming round (``polybeta.core.evidence``). Hours
and not minutes, because an order nobody means any more can stand for a while; a little
less than three, so that the next of three-hourly scans is not a minute too early."""
TOO_LATE = timedelta(hours=12)
"""A second look after this long would leave out most of what the market did in between."""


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


def fetch(
    client: Client, leagues: Iterable[str], problems: list[str], **filters: object
) -> tuple[list[dict], set[str]]:
    """The leagues' events, and which leagues were read in full. One that cannot be read is
    a problem of its own."""
    known = {str(s.get("sport") or "").lower(): s for s in client.sports()}
    found: list[dict] = []
    complete: set[str] = set()
    for code in leagues:
        series = [s for s in str((known.get(code) or {}).get("series") or "").split(",") if s.strip()]
        if not series:
            problems.append(f"{LEAGUES[code]}：Polymarket 的联赛列表里没有 {code}")
            continue
        complete.add(code)
        for number in series:
            try:
                found += client.events(series_id=int(number), **filters)
            except Unavailable as error:
                problems.append(f"{LEAGUES[code]}：{error}")
                complete.discard(code)
    return found, complete


def scan(
    store: Store,
    client: Client,
    now: datetime,
    leagues: Iterable[str] = LEAGUES,
    clock: Callable[[], datetime] | None = None,
) -> Seen:
    """``clock`` tells when the books were in, minutes after ``now`` when much is listed: a
    bid stands from then on, not from when the listing began."""
    seen = Seen()
    events, complete = fetch(client, leagues, seen.problems, closed="false")
    matches, left_out = read(events)
    seen.skipped.update(left_out)
    first, last = (now + timedelta(hours=h) for h in rules.HOURS)
    coming = [m for m in matches if not m.live and first <= m.kickoff <= last]
    seen.matches = len(coming)
    tokens = [t for m in coming for item in m.listings if item.open for t in (item.yes, item.no)]
    books = client.books(tokens) if tokens else {}
    now = clock() if clock else now
    coming = [m for m in coming if m.kickoff > now]
    number = store.add("scans", at=stamp(now), version=VERSION, code=code_mark(), matches=len(coming))
    for match in matches:
        _follow_kickoff(store, match, now, seen)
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
        for item in match.listings:
            if item.contract.anchors:  # the closes of the others are held against theirs
                record_contract(store, match, item)
        priced = set()
        for quote in rules.quotes(match, books, fitted):
            priced.add(quote.listing.yes)
            seen.quotes += _record_quote(store, match, quote, number, now, hours)
            _take(store, match, quote, number, now, hours, seen)
            _bid(store, match, quote, number, now, hours, seen)
        for row in _standing(store, match.key):
            if row["yes"] not in priced:  # no book for it this time
                _withdraw(store, match.key, now, seen, row["yes"])
    # Bids on matches that are no longer listed, or too close now, are withdrawn too. Only a
    # league that was read in full can say that a match is not listed.
    keys = {m.key for m in coming}
    for row in store.rows(
        "SELECT DISTINCT b.match, m.league FROM bets b JOIN matches m ON m.key=b.match"
        " WHERE b.until IS NULL"
    ):
        if row["match"] not in keys and row["league"] in complete:
            _withdraw(store, row["match"], now, seen)
    store.change(
        "UPDATE scans SET priced=?, note=? WHERE id=?",
        (seen.priced, "；".join(seen.problems) or None, number),
    )
    store.save()
    return seen


def _follow_kickoff(store: Store, match: Match, now: datetime, seen: Seen) -> None:
    """A match on record whose kickoff moves gets the new one, and its bids are withdrawn:
    their end time went with the old one. If it is put off (or up) by more than an hour it
    closes again there, and its earlier quotes are kept out of the way (a slot below zero)."""
    old = store.rows("SELECT kickoff FROM matches WHERE key=?", (match.key,))
    if not old or old[0]["kickoff"] == stamp(match.kickoff):
        return
    store.change("UPDATE matches SET kickoff=? WHERE key=?", (stamp(match.kickoff), match.key))
    _withdraw(store, match.key, now, seen)
    if abs((match.kickoff - moment(old[0]["kickoff"])).total_seconds()) > 3600:
        store.change(
            "UPDATE contracts SET close=NULL, close_from=NULL, close_at=NULL WHERE match=? AND paid IS NULL",
            (match.key,),
        )
        store.change(
            "UPDATE quotes SET slot=-rowid WHERE slot>=0 AND yes IN (SELECT yes FROM contracts WHERE match=?)",
            (match.key,),
        )


def record_contract(store: Store, match: Match, item: Listing) -> None:
    contract = item.contract
    store.change(
        "INSERT OR IGNORE INTO matches(key, league, home, away, kickoff) VALUES(?,?,?,?,?)",
        (match.key, match.league, match.home, match.away, stamp(match.kickoff)),
    )
    store.change(
        "INSERT OR IGNORE INTO contracts(yes, no, match, condition, kind, side, line, period, score, listed,"
        " family, title, rate, exponent) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            item.yes, item.no, match.key, item.condition, contract.kind, contract.side, contract.line,
            contract.period, json.dumps(contract.score) if contract.score else None, contract.listed,
            contract.family, item.title, item.fee.rate, item.fee.exponent,
        ),
    )  # fmt: skip


def _record_quote(
    store: Store, match: Match, quote: rules.Quote, number: int, now: datetime, hours: float
) -> int:
    place, token = slot(hours), quote.listing.yes
    record_contract(store, match, quote.listing)
    if quote.yes.spread is not None and quote.yes.spread <= rules.MAX_SPREAD + 1e-9:
        store.change(
            "UPDATE quotes SET later=?, later_at=? WHERE yes=? AND version=? AND slot>=0 AND later IS NULL"
            " AND at BETWEEN ? AND ?",
            (quote.yes.mid, stamp(now), token, VERSION, stamp(now - TOO_LATE), stamp(now - SECOND_LOOK)),
        )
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


def _standing(store: Store, match: str) -> list[sqlite3.Row]:
    return store.rows("SELECT * FROM bets WHERE match=? AND until IS NULL", (match,))


def _withdraw(store: Store, match: str, now: datetime, seen: Seen, yes: str | None = None) -> None:
    more, values = (" AND yes=?", (yes,)) if yes else ("", ())
    seen.withdrawn += store.change(
        f"UPDATE bets SET until=? WHERE match=? AND until IS NULL{more}",
        (stamp(now), match, *values),
    )


def _take(
    store: Store, match: Match, quote: rules.Quote, number: int, now: datetime, hours: float, seen: Seen
) -> None:
    """Offers are taken once per contract and version, whatever is or was bid."""
    token = quote.listing.yes
    if store.rows("SELECT 1 FROM bets WHERE yes=? AND version=? AND style='take'", (token, VERSION)):
        return
    bet = rules.take(quote, hours)
    if bet is not None:
        _put_down(store, match, bet, number, now, hours, seen)


def _bid(
    store: Store, match: Match, quote: rules.Quote, number: int, now: datetime, hours: float, seen: Seen
) -> None:
    """At most one stake per contract and version is bought by bids. A bid stands until the
    next look asks for another price or for none."""
    token = quote.listing.yes
    past = store.rows(
        "SELECT * FROM bets WHERE yes=? AND version=? AND style='make' ORDER BY id", (token, VERSION)
    )
    standing = next((row for row in past if row["until"] is None), None)
    bet = rules.make(quote, hours)
    if (
        bet is not None
        and standing is not None
        and bet.side == standing["side"]
        and abs(bet.price - standing["price"]) < 1e-9
    ):
        return
    if standing is not None:
        _withdraw(store, match.key, now, seen, token)
    # A bid may have been filled already, which only the trades will tell: from here on the
    # bids stay with the side they began on, and ``settle`` stops at one stake in all.
    if bet is not None and not (past and past[0]["side"] != bet.side):
        _put_down(store, match, bet, number, now, hours, seen)


def _put_down(
    store: Store, match: Match, bet: rules.Bet, number: int, now: datetime, hours: float, seen: Seen
) -> None:
    quote, listing, taken = bet.quote, bet.quote.listing, bet.style == "take"
    store.add(
        "bets", version=VERSION, scan=number, match=match.key, yes=listing.yes,
        token=listing.yes if bet.side == "yes" else listing.no, side=bet.side, style=bet.style,
        at=stamp(now), hours=hours, price=bet.price, fee=bet.fee, shares=bet.shares,
        fair=quote.fair if bet.side == "yes" else 1 - quote.fair, error=quote.error, value=bet.value,
        queue=bet.queue,
        # What is taken is bought there and then: nothing is left standing.
        until=stamp(now) if taken else None, filled=bet.shares if taken else None,
    )  # fmt: skip
    if taken:
        seen.takes += 1
    else:
        seen.bids += 1
    paid = f"连手续费 {bet.price + bet.fee:.3f}，" if taken else ""
    seen.lines.append(
        f"{'吃单' if taken else '挂单'} {LEAGUES[match.league]} {match.home} – {match.away}｜"
        f"{listing.title}｜{'是' if bet.side == 'yes' else '否'} {bet.price:.3f}，{paid}"
        f"算出来值 {bet.value:.3f}，{bet.shares:.0f} 份"
    )
