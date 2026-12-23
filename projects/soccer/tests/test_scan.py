from __future__ import annotations

import sqlite3
from datetime import timedelta

import market as M
import pytest
from polysoccer import VERSION, scan as S
from polysoccer.scan import scan
from polysoccer.store import moment, stamp

from polybeta.core import Unavailable

FIRST = M.LISTINGS["first-to-score-home"]


def bets(store):
    return [dict(r) for r in store.rows("SELECT * FROM bets ORDER BY id")]


def test_records_the_match_its_prices_and_a_bet(store):
    market = M.Market(half=0.005)
    market.half = {"first-to-score-home": 0.03}
    market.shift = {"first-to-score-home": -0.03}
    seen = scan(store, market, M.before(20), ["es2"])
    assert (seen.matches, seen.priced, seen.bids) == (1, 1, 1) and not seen.problems
    (match,) = store.rows("SELECT * FROM matches")
    assert (match["key"], match["league"], match["kickoff"]) == (M.KEY, "es2", stamp(M.KICKOFF))
    (bet,) = bets(store)
    assert (bet["version"], bet["side"], bet["yes"]) == (VERSION, "yes", FIRST.yes)
    assert bet["filled"] is None and bet["until"] is None and bet["state"] == "open"
    assert bet["fair"] == pytest.approx(market.true[FIRST.yes], abs=0.01)
    assert "to score first" in seen.lines[0]
    # Only the thin markets are quoted; the main ones are what they are compared with.
    kinds = {r["family"] for r in store.rows("SELECT DISTINCT c.family FROM quotes JOIN contracts c USING(yes)")}
    assert kinds == {"team_over", "spread", "half", "score", "first"}
    (anchor,) = store.rows("SELECT * FROM anchors")
    assert anchor["home"] == pytest.approx(M.TRUE.home, abs=0.03) and anchor["miss"] < 0.01


def test_quotes_are_kept_once_per_stretch_and_the_last_one_replaced(store):
    market = M.Market()
    for hours in (30, 28, 20, 0.9, 0.4):
        scan(store, market, M.before(hours), ["es2"])
    rows = store.rows("SELECT slot, hours FROM quotes WHERE yes=? ORDER BY slot", (FIRST.yes,))
    assert [(r["slot"], round(r["hours"], 2)) for r in rows] == [(0, 30), (1, 20), (5, 0.4)]
    assert [S.slot(h) for h in (36, 24.1, 24, 12, 6, 3, 1, 0.3)] == [0, 0, 1, 2, 3, 4, 5, 5]


def test_only_matches_in_reach(store):
    assert scan(store, M.Market(), M.before(40), ["es2"]).matches == 0
    assert scan(store, M.Market(), M.before(0.1), ["es2"]).matches == 0
    assert scan(store, M.Market(M.events(live=True)), M.before(5), ["es2"]).matches == 0


def test_a_bid_stands_moves_and_is_withdrawn(store):
    market = M.Market(half=0.005)
    market.half = {"first-to-score-home": 0.03}
    market.shift = {"first-to-score-home": -0.01}
    scan(store, market, M.before(20), ["es2"])
    scan(store, market, M.before(19), ["es2"])
    (first,) = bets(store)
    assert first["until"] is None and first["filled"] is None
    market.shift = {"first-to-score-home": -0.03}  # the market slips by two cents, the bid follows
    seen = scan(store, market, M.before(18), ["es2"])
    old, new = bets(store)
    assert seen.withdrawn == 1 and old["until"] == stamp(M.before(18)) and new["until"] is None
    assert new["price"] == pytest.approx(old["price"] - 0.02)
    scan(store, market, M.before(1), ["es2"])  # line-ups
    assert bets(store)[1]["until"] == stamp(M.before(1)) and len(bets(store)) == 2


def test_never_bets_the_other_side_of_an_earlier_bid(store):
    market = M.Market(half=0.005)
    market.half = {"first-to-score-home": 0.03}
    market.shift = {"first-to-score-home": -0.03}
    scan(store, market, M.before(20), ["es2"])
    market.shift = {"first-to-score-home": 0.03}
    scan(store, market, M.before(18), ["es2"])
    (only,) = bets(store)
    assert only["side"] == "yes" and only["until"] is not None


def test_bids_are_withdrawn_when_the_match_cannot_be_priced(store):
    market = M.Market(half=0.005)
    market.half = {"first-to-score-home": 0.03}
    market.shift = {"first-to-score-home": -0.03}
    scan(store, market, M.before(20), ["es2"])
    market.half["draw"] = 0.1
    seen = scan(store, market, M.before(19), ["es2"])
    assert seen.priced == 0 and seen.withdrawn == 1 and seen.skipped["胜平负报价不全"] == 1


def test_a_league_that_cannot_be_read_is_said(store):
    market = M.Market()
    market.broken = {"events 12"}
    seen = scan(store, market, M.before(20), ["epl", "es2", "bun"])
    assert seen.priced == 1 and len(seen.problems) == 2
    assert "英超" in seen.problems[0] and "德甲" in seen.problems[1]
    assert store.rows("SELECT note FROM scans")[0]["note"].count("；") == 1


def test_a_scan_that_fails_half_way_leaves_nothing(tmp_path, monkeypatch, capsys):
    from polysoccer import __main__ as cli, rules
    from polysoccer.store import Store

    def broken(*_):
        raise sqlite3.OperationalError("disk I/O error")

    path = tmp_path / "s.sqlite"
    monkeypatch.setattr(rules, "decide", broken)
    assert cli.main(["--db", str(path), "--leagues", "es2", "scan"], M.Market(), M.before(20)) == 2
    assert "什么都没记" in capsys.readouterr().err
    kept = Store(path)
    assert not any(kept.rows(f"SELECT 1 FROM {t}") for t in ("scans", "matches", "contracts", "anchors", "quotes"))
    kept.close()


def test_without_books_nothing_is_recorded(store):
    market = M.Market()
    market.broken = {"books"}
    with pytest.raises(Unavailable):
        scan(store, market, M.before(20), ["es2"])
    assert not store.rows("SELECT 1 FROM scans")


def with_bid(store):
    market = M.Market(half=0.005)
    market.half = {"first-to-score-home": 0.03}
    market.shift = {"first-to-score-home": -0.03}
    scan(store, market, M.before(20), ["es2"])
    (bid,) = bets(store)
    assert bid["until"] is None
    return market


def test_a_bid_goes_when_its_match_is_no_longer_listed(store):
    market = with_bid(store)
    market.listed = []
    assert scan(store, market, M.before(19), ["es2"]).withdrawn == 1
    assert bets(store)[0]["until"] == stamp(M.before(19))


def test_a_bid_goes_when_its_own_book_is_missing(store):
    market = with_bid(store)
    market.half["first-to-score-home"] = 0.6  # leaves it without a book
    seen = scan(store, market, M.before(19), ["es2"])
    assert seen.priced == 1 and seen.withdrawn == 1 and bets(store)[0]["until"] == stamp(M.before(19))


def test_bids_in_leagues_that_were_not_read_stand(store):
    market = with_bid(store)
    assert scan(store, market, M.before(19), ["epl"]).withdrawn == 0  # another league only
    market.broken = {"events 11"}
    assert scan(store, market, M.before(18), ["es2", "epl"]).withdrawn == 0  # its own could not be read
    assert bets(store)[0]["until"] is None


def test_bids_and_quotes_are_dated_by_when_the_books_were_in(store):
    market = M.Market(half=0.005)
    market.half = {"first-to-score-home": 0.03}
    market.shift = {"first-to-score-home": -0.03}
    scan(store, market, M.before(20), ["es2"], lambda: M.before(19.9))
    assert bets(store)[0]["at"] == stamp(M.before(19.9)) and bets(store)[0]["hours"] == pytest.approx(19.9)
    assert store.rows("SELECT DISTINCT at FROM quotes")[0]["at"] == stamp(M.before(19.9))


def test_a_second_look_half_a_day_later_is_none(store):
    market = M.Market()
    scan(store, market, M.before(34), ["es2"])
    scan(store, market, M.before(20), ["es2"])
    scan(store, market, M.before(16), ["es2"])
    rows = store.rows("SELECT slot, later FROM quotes WHERE yes=? ORDER BY slot", (FIRST.yes,))
    assert [r["later"] is None for r in rows] == [True, False]


def test_a_match_that_began_while_the_books_were_read_is_left_alone(store):
    scan(store, M.Market(), M.before(0.3), ["es2"], lambda: M.before(-0.05))
    assert not store.rows("SELECT 1 FROM quotes") and not bets(store)


@pytest.mark.parametrize("moved, parked", [(-0.5, 0), (0.5, 0), (3, 1)])
def test_bids_are_placed_afresh_when_the_kickoff_moves(store, moved, parked):
    """Their end time was reckoned from the old kickoff."""
    market = with_bid(store)
    store.change("UPDATE contracts SET close=0.4, close_from='scan', close_at='x', paid=1 WHERE yes=?", (FIRST.yes,))
    kickoff = M.KICKOFF + timedelta(hours=moved)
    market.listed = M.events()
    for event in market.listed:
        for item in event["markets"]:
            item["gameStartTime"] = kickoff.strftime("%Y-%m-%d %H:%M:%S+00")
    scan(store, market, M.before(19), ["es2"])
    old, new = bets(store)
    assert old["until"] == stamp(M.before(19)) and new["until"] is None
    assert new["hours"] == pytest.approx(19 + moved)
    rows = store.rows("SELECT slot, later FROM quotes WHERE yes=? ORDER BY slot", (FIRST.yes,))
    assert sum(r["slot"] < 0 for r in rows) == parked
    # A contract that has been paid keeps its close, whatever is said of the kickoff later.
    assert store.rows("SELECT close FROM contracts WHERE yes=?", (FIRST.yes,))[0]["close"] == 0.4
    if parked:
        scan(store, market, M.before(14), ["es2"])
        rows = store.rows("SELECT slot, later FROM quotes WHERE yes=? ORDER BY slot", (FIRST.yes,))
        assert rows[0]["later"] is None and rows[1]["later"] is not None


def test_the_next_look_is_kept_beside_the_first(store):
    market = M.Market()
    price = market.mid(FIRST.yes)
    first = "SELECT later, later_at FROM quotes WHERE slot=1 AND yes=?"
    scan(store, market, M.before(20), ["es2"])
    market.shift = {"first-to-score-home": 0.01}
    scan(store, market, M.before(18), ["es2"])  # two hours on: a stale order may still stand
    assert store.rows(first, (FIRST.yes,))[0]["later"] is None
    market.half = {"first-to-score-home": 0.08}
    scan(store, market, M.before(16.9), ["es2"])  # too wide to say anything
    assert store.rows(first, (FIRST.yes,))[0]["later"] is None
    market.half = {}
    scan(store, market, M.before(16), ["es2"])
    market.shift = {"first-to-score-home": 0.05}
    scan(store, market, M.before(15), ["es2"])
    (row,) = store.rows(first, (FIRST.yes,))
    assert row["later"] == pytest.approx(price + 0.01, abs=1e-3) and row["later_at"] == stamp(M.before(16))


def test_a_new_kickoff_is_followed(store):
    with_bid(store)
    store.change("UPDATE contracts SET close=0.4, close_from='scan', close_at='x'")
    listed = M.events(startTime="2027-01-20T17:30:00Z")
    for event in listed:
        for item in event["markets"]:
            item["gameStartTime"] = "2027-01-20 17:30:00+00"
    scan(store, M.Market(listed), M.before(-30), ["es2"])
    assert moment(store.rows("SELECT kickoff FROM matches")[0]["kickoff"]).day == 20
    assert not store.rows("SELECT 1 FROM contracts WHERE close IS NOT NULL")
    assert bets(store)[0]["until"] == stamp(M.before(-30))
    # Quoted afresh for the new date, with the old quotes kept but out of the way.
    scan(store, M.Market(listed), M.before(-38 * 24 + 20), ["es2"])
    rows = store.rows("SELECT slot, hours FROM quotes WHERE yes=? ORDER BY slot", (FIRST.yes,))
    assert len(rows) == 2 and rows[0]["slot"] < 0 and rows[1]["slot"] == 1
