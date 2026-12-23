"""After kickoff: closing prices, whether resting bids were reached, and what was paid.

What a share pays is Polymarket's own resolution, never a score from somewhere else, so a
match that is called off pays 50-50 and one that is put off stays open until it is played.
"""

from __future__ import annotations

import sqlite3
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from polybeta.core import Client, Unavailable

from .rules import MAX_SPREAD, STAKE, runs_out
from .scan import LAST
from .store import Store, moment, stamp

CLOSE_FROM_SCAN = 0.75
"""Hours: the middle of a book seen this late, if it is not too wide, is the closing price."""
CLOSE_WINDOW = timedelta(minutes=30)
CLOSE_GAP = timedelta(minutes=1)
"""Prices of the last minute may already know that the match has begun."""
MOVED = 1.0
"""Hours: a quote taken when kickoff stood elsewhere says nothing about this close."""
MIN_SHARES = 5.0
GIVE_UP = 5
"""Answers a source may fail to give before it is left alone until the next run."""


@dataclass
class Settled:
    closes: int = 0
    fills: int = 0
    unfilled: int = 0
    paid: int = 0
    bets: int = 0
    waiting: int = 0
    problems: list[str] = field(default_factory=list)


def of_this_kickoff(at: str, hours: float, kickoff: datetime) -> bool:
    """Whether a record was made while kickoff stood where it was in the end."""
    return abs((moment(at) + timedelta(hours=hours) - kickoff).total_seconds()) <= MOVED * 3600


def closing_price(client: Client, yes: str, kickoff: datetime) -> float | None:
    """The middle of the last half hour's prices, the last price before that if it has none."""
    start, end = kickoff - timedelta(hours=6), kickoff - CLOSE_GAP
    points = client.prices(yes, start.timestamp(), end.timestamp())
    late = [p for t, p in points if t >= (kickoff - CLOSE_WINDOW).timestamp()]
    if late:
        return statistics.median(late)
    return points[-1][1] if points else None


def _closes(store: Store, client: Client, now: datetime, done: Settled, max_requests: int) -> None:
    rows = store.rows(
        "SELECT c.yes, m.kickoff, EXISTS(SELECT 1 FROM bets b WHERE b.yes=c.yes) AS bet"
        " FROM contracts c JOIN matches m ON m.key=c.match"
        " WHERE c.close IS NULL AND c.close_from IS NULL AND m.kickoff < ? ORDER BY bet DESC, m.kickoff",
        (stamp(now),),
    )
    asked = failed = 0
    # Every close is saved as it comes in: a scan must not have to wait for all of them.
    for row in rows:
        kickoff = moment(row["kickoff"])
        last = store.rows(
            "SELECT * FROM quotes WHERE yes=? AND slot=? ORDER BY at DESC LIMIT 1", (row["yes"], LAST)
        )
        if last:
            q = last[0]
            left = (kickoff - moment(q["at"])).total_seconds() / 3600  # to the kickoff it had in the end
            sound = q["bid"] is not None and q["ask"] is not None and 0 < q["ask"] - q["bid"] <= MAX_SPREAD + 1e-9
            if sound and 0 < left <= CLOSE_FROM_SCAN:
                _close(store, row["yes"], (q["bid"] + q["ask"]) / 2, "scan", now)
                done.closes += 1
                continue
        # The history of a price that was only just made may still be on its way.
        if failed >= GIVE_UP or asked >= max_requests or now < kickoff + timedelta(minutes=20):
            continue
        asked += 1
        try:
            price = closing_price(client, row["yes"], kickoff)
        except Unavailable as error:
            failed += 1
            if failed == 1:
                done.problems.append(f"收盘价：{error}")
            continue
        if price is not None:
            _close(store, row["yes"], price, "history", now)
            done.closes += 1
        elif now > kickoff + timedelta(days=2):
            _close(store, row["yes"], None, "none", now)  # it never traded: do not ask again


def _close(store: Store, yes: str, price: float | None, source: str, now: datetime) -> None:
    store.change(
        "UPDATE contracts SET close=?, close_from=?, close_at=? WHERE yes=?", (price, source, stamp(now), yes)
    )
    store.save()


def reached(bid: sqlite3.Row, no: str, trades: list[dict], end: datetime) -> float:
    """Shares of a resting bid that other people's trades would have filled: sales of this
    side at the bid or below, and purchases of the other side at one less the bid or above,
    after everything that was in the queue before it. It stands until it is withdrawn, runs
    out or the match begins, whichever comes first."""
    start = moment(bid["at"])
    stop = min(end, runs_out(start, bid["hours"]))
    if bid["until"] is not None:
        stop = min(stop, moment(bid["until"]))
    start, stop = start.timestamp(), stop.timestamp()
    token, other = bid["token"], (no if bid["side"] == "yes" else bid["yes"])
    volume = 0.0
    for trade in trades:
        if not start < trade["time"] <= stop:
            continue
        sold = trade["token"] == token and trade["side"] == "SELL" and trade["price"] <= bid["price"] + 1e-9
        bought = (
            trade["token"] == other and trade["side"] == "BUY" and trade["price"] >= 1 - bid["price"] - 1e-9
        )
        volume += trade["size"] if sold or bought else 0.0
    return min(bid["shares"], max(0.0, volume - bid["queue"]))


def _fills(store: Store, client: Client, now: datetime, done: Settled) -> None:
    rows = store.rows(
        "SELECT DISTINCT b.yes, b.version, c.condition, c.no, m.kickoff FROM bets b"
        " JOIN contracts c ON c.yes=b.yes JOIN matches m ON m.key=b.match"
        " WHERE b.state='open' AND m.kickoff < ?"
        " AND EXISTS(SELECT 1 FROM bets x WHERE x.yes=b.yes AND x.version=b.version AND x.filled IS NULL)",
        (stamp(now - timedelta(minutes=30)),),
    )
    failed = 0
    for row in rows:
        kickoff = moment(row["kickoff"])
        bets = store.rows(
            "SELECT * FROM bets WHERE yes=? AND version=? ORDER BY at, id", (row["yes"], row["version"])
        )
        try:
            trades = client.trades(row["condition"], moment(bets[0]["at"]).timestamp())
        except Unavailable as error:
            failed += 1
            if failed == 1:
                done.problems.append(f"成交记录：{error}")
            if failed >= GIVE_UP:
                break
            continue
        left = STAKE
        for bet in bets:
            if bet["style"] == "make" and bet["until"] is None:  # no scan came by to withdraw it
                ended = min(kickoff, runs_out(moment(bet["at"]), bet["hours"]))
                store.change("UPDATE bets SET until=? WHERE id=?", (stamp(ended), bet["id"]))
            wanted = reached(bet, row["no"], trades, kickoff) if bet["style"] == "make" else bet["shares"]
            filled = min(wanted, left / bet["cost"])
            if filled < MIN_SHARES - 1e-9:
                store.change(
                    "UPDATE bets SET filled=0, state='unfilled', settled_at=? WHERE id=?",
                    (stamp(now), bet["id"]),
                )
                done.unfilled += 1
                continue
            left -= filled * bet["cost"]
            store.change("UPDATE bets SET filled=? WHERE id=?", (filled, bet["id"]))
            done.fills += bet["style"] == "make"
        store.save()


def _payouts(store: Store, client: Client, now: datetime, done: Settled) -> None:
    rows = store.rows(
        "SELECT c.yes FROM contracts c JOIN matches m ON m.key=c.match"
        " WHERE c.paid IS NULL AND m.kickoff < ? ORDER BY m.kickoff DESC",
        (stamp(now - timedelta(hours=2)),),
    )
    tokens = [row["yes"] for row in rows]
    done.waiting = len(tokens)
    for start in range(0, len(tokens), 200):
        try:
            paid = client.payouts(tokens[start : start + 200])
        except Unavailable as error:
            done.problems.append(f"结算结果：{error}")
            break
        for yes, amount in paid.items():
            store.change("UPDATE contracts SET paid=?, paid_at=? WHERE yes=?", (amount, stamp(now), yes))
        store.save()
        done.paid += len(paid)
        done.waiting -= len(paid)


def _bets(store: Store, now: datetime, done: Settled) -> None:
    for bet in store.rows(
        "SELECT b.*, c.close AS yes_close, c.paid AS yes_paid, m.kickoff FROM bets b"
        " JOIN contracts c ON c.yes=b.yes JOIN matches m ON m.key=b.match"
        " WHERE b.state='open' AND b.filled IS NOT NULL AND c.paid IS NOT NULL"
        # A close that came in after the payout still belongs to the bet.
        " OR b.state='settled' AND b.close IS NULL AND c.close IS NOT NULL"
    ):
        turn = (lambda p: p) if bet["side"] == "yes" else (lambda p: 1.0 - p)
        close = None
        if bet["yes_close"] is not None and of_this_kickoff(bet["at"], bet["hours"], moment(bet["kickoff"])):
            close = turn(bet["yes_close"])
        if bet["state"] == "settled":
            store.change("UPDATE bets SET close=? WHERE id=?", (close, bet["id"]))
            continue
        store.change(
            "UPDATE bets SET close=?, paid=?, state='settled', settled_at=? WHERE id=?",
            (close, turn(bet["yes_paid"]), stamp(now), bet["id"]),
        )
        done.bets += 1


def settle(store: Store, client: Client, now: datetime, *, max_requests: int = 1500) -> Settled:
    done = Settled()
    for step in (
        lambda: _closes(store, client, now, done, max_requests),
        lambda: _fills(store, client, now, done),
        lambda: _payouts(store, client, now, done),
        lambda: _bets(store, now, done),
    ):
        step()
        store.save()
    return done
