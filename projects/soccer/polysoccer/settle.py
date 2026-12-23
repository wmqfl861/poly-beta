"""After kickoff: closing prices, whether resting bids were reached, and what was paid.

What a share pays is Polymarket's own resolution, never a score from somewhere else, so a
match that is called off pays 50-50 and one that is put off stays open until it is played.
"""

from __future__ import annotations

import math
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from polybeta.core import Client, Refused, Unavailable

from . import history
from .contracts import MAIN
from .rules import MAX_SPREAD, STAKE, runs_out
from .scan import LAST
from .store import Store, contract_of, moment, stamp

CLOSE_FROM_SCAN = 0.75
"""Hours: the middle of a book seen this late, if it is not too wide, is the closing price."""
MOVED = 1.0
"""Hours: a quote taken when kickoff stood elsewhere says nothing about this close."""
MIN_SHARES = 5.0
UNANSWERED = timedelta(days=7)
"""A question still refused this long after the match is not asked again, if the source had an answer to
another one in the same run: when it refuses them all, the fault is in how they are asked.
A bid whose trades cannot be had is written off: whether it was bought will never be known,
so it counts neither way."""
NO_PRICE = timedelta(days=2)
"""An empty history this long after the match stays empty."""
BATCH = 200


class Patience:
    """When a source is left alone until the next run: after five outages in a row, or after
    25 refusals in a row, each of which may be the fault of that one question."""

    def __init__(self) -> None:
        self.used = 0
        self.any_answer = False

    def answered(self) -> None:
        self.used = 0
        self.any_answer = True

    def failed(self, error: Unavailable) -> None:
        self.used += 1 if isinstance(error, Refused) else 5

    @property
    def over(self) -> bool:
        return self.used >= 25


@dataclass
class Settled:
    closes: int = 0
    unsound: int = 0
    """Closes left out because the main markets do not bear them out."""
    fills: int = 0
    unfilled: int = 0
    void: int = 0
    paid: int = 0
    bets: int = 0
    waiting: int = 0
    problems: list[str] = field(default_factory=list)


def of_this_kickoff(at: str, hours: float, kickoff: datetime) -> bool:
    """Whether a record was made while kickoff stood where it was in the end."""
    return abs((moment(at) + timedelta(hours=hours) - kickoff).total_seconds()) <= MOVED * 3600


def closing_price(client: Client, token: str, kickoff: datetime, now: datetime) -> float | None:
    start = kickoff - timedelta(hours=6)
    points = client.prices(token, start.timestamp(), kickoff.timestamp(), bucket=history.bucket(start, now))
    return history.closing(points, kickoff)


def _closes(store: Store, client: Client, now: datetime, done: Settled, max_requests: int) -> None:
    """Every close is saved as it comes in: a scan must not have to wait for all of them."""
    rows = store.rows(
        "SELECT c.*, m.kickoff, EXISTS(SELECT 1 FROM bets b WHERE b.yes=c.yes) AS bet"
        " FROM contracts c JOIN matches m ON m.key=c.match"
        " WHERE c.close IS NULL AND c.close_from IS NULL AND m.kickoff < ?"
        " AND EXISTS(SELECT 1 FROM quotes q WHERE q.yes=c.yes) ORDER BY bet DESC, m.kickoff DESC",
        (stamp(now),),
    )
    matches: dict[str, list[sqlite3.Row]] = {}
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
                done.closes += _close(store, row, (q["bid"] + q["ask"]) / 2, "scan", now)
                continue
        # The history of a price that was only just made may still be on its way.
        if now >= kickoff + timedelta(minutes=20):
            matches.setdefault(row["match"], []).append(row)
    asked, patience = 0, Patience()
    hopeless: list[sqlite3.Row] = []
    for key, mine in matches.items():
        if patience.over or asked >= max_requests:
            break
        main = store.rows(f"SELECT * FROM contracts WHERE match=? AND family IN {MAIN}", (key,))
        asked += len(main) + len(mine)
        _close_match(store, client, mine, main, now, done, patience, hopeless)
    for row in hopeless if patience.any_answer else ():
        _close(store, row, None, "none", now)


def _close_match(
    store: Store, client: Client, rows: list[sqlite3.Row], main: list[sqlite3.Row], now: datetime,
    done: Settled, patience: Patience, hopeless: list[sqlite3.Row],
) -> None:  # fmt: skip
    """The history does not tell the middle of a book from half an offer nobody bids against
    (``polysoccer.history``), so a close from there counts when the main markets, as they
    stood then, bear it out."""
    kickoff = moment(rows[0]["kickoff"])
    never, given_up = now > kickoff + NO_PRICE, now > kickoff + UNANSWERED

    def ask(some: list[sqlite3.Row]) -> tuple[dict[str, float | None], list[sqlite3.Row], bool]:
        """What was answered, what never will be, and whether anything is still to come."""
        found, refused, waiting = {}, [], False
        for row in some:
            try:
                found[row["yes"]] = closing_price(client, row["yes"], kickoff, now)
                patience.answered()
                waiting |= found[row["yes"]] is None and not never
            except Unavailable as error:
                patience.failed(error)
                _say(done, "收盘价", error)
                if isinstance(error, Refused) and given_up:
                    refused.append(row)
                else:
                    waiting = True
                if patience.over:
                    break
        return found, refused, waiting

    bearing, _, waiting = ask(main)
    if waiting or patience.over:
        return  # without them nothing can be told apart: the next run asks again
    found, refused, _ = ask(rows)
    hopeless += refused
    fitted = history.fitted([(contract_of(row), bearing.get(row["yes"])) for row in main])
    fair = [math.nan] * len(rows) if isinstance(fitted, str) else fitted.price([contract_of(r) for r in rows])[0]
    for row, value in zip(rows, fair, strict=True):
        if row["yes"] not in found:
            continue
        price = found[row["yes"]]
        if price is None:
            if never:
                _close(store, row, None, "none", now)  # there never was one: do not ask again
        elif history.borne_out(price, value):
            done.closes += _close(store, row, price, "history", now)
        else:
            done.unsound += _close(store, row, None, "unsure", now)


def _say(done: Settled, what: str, error: Unavailable) -> None:
    """Once per source: the first trouble stands for the rest."""
    if not any(said.startswith(what) for said in done.problems):
        done.problems.append(f"{what}：{error}")


def _close(store: Store, row: sqlite3.Row, price: float | None, source: str, now: datetime) -> int:
    """Put down unless a scan has moved the kickoff in the meantime."""
    changed = store.change(
        "UPDATE contracts SET close=?, close_from=?, close_at=? WHERE yes=?"
        " AND (SELECT kickoff FROM matches WHERE key=contracts.match)=?",
        (price, source, stamp(now), row["yes"], row["kickoff"]),
    )
    store.save()
    return changed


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
        " AND EXISTS(SELECT 1 FROM bets x WHERE x.yes=b.yes AND x.version=b.version AND x.filled IS NULL)"
        " ORDER BY m.kickoff DESC",
        (stamp(now - timedelta(minutes=30)),),
    )
    patience = Patience()
    hopeless = []
    for row in rows:
        if patience.over:
            break
        kickoff = moment(row["kickoff"])
        bets = store.rows(
            "SELECT * FROM bets WHERE yes=? AND version=? AND style='make' ORDER BY at, id",
            (row["yes"], row["version"]),
        )
        try:
            trades = client.trades(row["condition"], moment(bets[0]["at"]).timestamp())
            patience.answered()
        except Unavailable as error:
            patience.failed(error)
            _say(done, "成交记录", error)
            if isinstance(error, Refused) and now > kickoff + UNANSWERED:
                hopeless.append(row)
            continue
        left = STAKE
        for bet in bets:
            if bet["until"] is None:  # no scan came by to withdraw it
                ended = min(kickoff, runs_out(moment(bet["at"]), bet["hours"]))
                store.change("UPDATE bets SET until=? WHERE id=?", (stamp(ended), bet["id"]))
            wanted = reached(bet, row["no"], trades, kickoff)
            filled = min(wanted, left / bet["price"])
            if filled < MIN_SHARES - 1e-9:
                store.change(
                    "UPDATE bets SET filled=0, state='unfilled', settled_at=? WHERE id=?",
                    (stamp(now), bet["id"]),
                )
                done.unfilled += 1
                continue
            left -= filled * bet["price"]
            store.change("UPDATE bets SET filled=? WHERE id=?", (filled, bet["id"]))
            done.fills += 1
        store.save()
    for row in hopeless if patience.any_answer else ():
        done.void += store.change(
            "UPDATE bets SET filled=0, state='void', settled_at=? WHERE yes=? AND version=?"
            " AND state='open' AND style='make'",
            (stamp(now), row["yes"], row["version"]),
        )
    store.save()


def _payouts(store: Store, client: Client, now: datetime, done: Settled) -> None:
    rows = store.rows(
        "SELECT c.yes FROM contracts c JOIN matches m ON m.key=c.match"
        " WHERE c.paid IS NULL AND m.kickoff < ? AND EXISTS(SELECT 1 FROM quotes q WHERE q.yes=c.yes)"
        " ORDER BY m.kickoff DESC",
        (stamp(now - timedelta(hours=2)),),
    )
    tokens = [row["yes"] for row in rows]
    done.waiting = len(tokens)
    patience = Patience()
    for start in range(0, len(tokens), BATCH):
        if patience.over:
            break
        try:
            paid = client.payouts(tokens[start : start + BATCH])
            patience.answered()
        except Unavailable as error:
            patience.failed(error)
            _say(done, "结算结果", error)
            continue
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
