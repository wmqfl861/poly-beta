"""The void script is not part of the package; it is loaded from its file."""

import importlib.util
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from nbapoly import ledger
from nbapoly.store import Store

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "void_calls.py"
_spec = importlib.util.spec_from_file_location("void_calls", SCRIPT)
void_calls = importlib.util.module_from_spec(_spec)
sys.modules["void_calls"] = void_calls
_spec.loader.exec_module(void_calls)

NOW = datetime(2026, 12, 18, 14, 36, 54, tzinfo=timezone.utc)


def stamp(moment: datetime) -> str:
    return moment.isoformat(timespec="seconds")


def call(rule: str, game: str, start: datetime, *, bet: bool) -> tuple:
    taken = stamp(start - timedelta(hours=24))
    if not bet:
        return (rule, game, taken, stamp(start), -3.5, -0.4, 0.0, 0.0, "没有优势") + (None,) * 8
    return (rule, game, taken, stamp(start), -3.5, -0.4, 0.0, 0.0, "Hornets +2.5", "tok-" + game,
            "Hornets +2.5", 0.544, 0.45, 0.46, 21.6, 10.0, 0.45)  # fmt: skip


def archive(path: Path) -> Path:
    """A scan database with records of games started before NOW and of games still to come."""
    Store(path).close()
    played, coming = NOW - timedelta(hours=10), NOW + timedelta(hours=10)
    calls = [
        call("own-spread", "played", played, bet=True),
        call("own-total", "played", played, bet=False),
        call("players-3pt", "played", played, bet=True),
        call("own-spread", "coming", coming, bet=False),
        call("own-total", "coming", coming, bet=True),
        call("players-3pt", "coming", coming, bet=True),
        call("players-3pt", "later", coming + timedelta(hours=1), bet=False),
        call("players-total-4pt", "played", played, bet=True),
        call("players-total-4pt", "coming", coming, bet=True),
        # a stopped rule's record of a game still to come stays as it is
        call("paper-1pt", "coming", coming, bet=False),
    ]
    players = [
        (game, stamp(start - timedelta(hours=24)), stamp(start), "cha", "okc", -0.4, 12.0, 0.49,
         -3.5, None, 0.0, "2026-12-17", "{}", "v2")
        for game, start in (("played", played), ("coming", coming), ("later", coming))
    ]  # fmt: skip
    with sqlite3.connect(path) as db:
        db.executemany(f"INSERT INTO totals_b_calls VALUES ({','.join('?' * 17)})", calls)
        db.executemany(
            "INSERT INTO player_calls (game, taken_at, start, home, away, model, sd, home_win,"
            " polymarket, draftkings, b2b, through, players, play)"
            f" VALUES ({','.join('?' * 14)})",
            players,
        )
    db.close()
    return path


def rows(path: Path, query: str) -> list[tuple]:
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as db:
        found = db.execute(query).fetchall()
    db.close()
    return found


def test_the_script_knows_every_rule_that_still_records():
    recording = {rule: name for rule, (name, state, _) in ledger.RULES.items() if state == "在记"}
    assert void_calls.NAMES == recording


def test_the_games_not_started_move_whole_to_tables_of_their_own(tmp_path):
    path = archive(tmp_path / "nbapoly.sqlite")
    before = rows(
        path, "SELECT * FROM totals_b_calls WHERE game != 'played' AND rule != 'paper-1pt'"
    )

    calls, players = void_calls.void(path, "Ak asked", NOW)

    assert sorted((c["rule"], c["game"]) for c in calls) == [
        ("own-spread", "coming"),
        ("own-total", "coming"),
        ("players-3pt", "coming"),
        ("players-3pt", "later"),
        ("players-total-4pt", "coming"),
    ]
    assert sorted(p["game"] for p in players) == ["coming", "later"]
    # What stays: the games that have started, and the stopped rule's record.
    assert sorted(rows(path, "SELECT rule, game FROM totals_b_calls")) == [
        ("own-spread", "played"),
        ("own-total", "played"),
        ("paper-1pt", "coming"),
        ("players-3pt", "played"),
        ("players-total-4pt", "played"),
    ]
    assert rows(path, "SELECT game FROM player_calls") == [("played",)]
    # Every column comes along, then when and why.
    moved = rows(path, "SELECT * FROM voided_totals_b_calls")
    assert sorted(row[:-2] for row in moved) == sorted(before)
    assert {row[-2:] for row in moved} == {("2026-12-18T14:36:54+00:00", "Ak asked")}
    assert [row[-2:] for row in rows(path, "SELECT * FROM voided_player_calls")] == [
        ("2026-12-18T14:36:54+00:00", "Ak asked")
    ] * 2


def test_the_next_scan_sees_the_voided_games_as_never_recorded(tmp_path):
    path = archive(tmp_path / "nbapoly.sqlite")
    void_calls.void(path, "Ak asked", NOW)
    with Store(path) as store:
        assert set(store.totals_b_calls("players-3pt")) == {"played"}
        assert set(store.totals_b_calls("own-total")) == {"played"}
        assert set(store.totals_b_calls("players-total-4pt")) == {"played"}
        assert set(store.player_calls()) == {"played"}


def test_a_dry_run_changes_nothing_and_a_second_void_adds_to_the_first(tmp_path, capsys):
    path = archive(tmp_path / "nbapoly.sqlite")
    before = rows(path, "SELECT * FROM totals_b_calls")
    assert void_calls.main(["--db", str(path), "--reason", "look", "--dry-run"]) == 0
    assert "would void" in capsys.readouterr().out
    assert rows(path, "SELECT * FROM totals_b_calls") == before
    assert not rows(path, "SELECT name FROM sqlite_master WHERE name LIKE 'voided%'")

    void_calls.void(path, "first", NOW)
    later = NOW + timedelta(minutes=5)
    with sqlite3.connect(path) as db:  # the scan records the game again, and that is voided too
        db.execute(
            f"INSERT INTO totals_b_calls VALUES ({','.join('?' * 17)})",
            call("own-total", "coming", later + timedelta(hours=10), bet=True),
        )
    db.close()
    calls, players = void_calls.void(path, "second", later)
    assert [(c["rule"], c["game"]) for c in calls] == [("own-total", "coming")]
    assert players == []
    assert rows(path, "SELECT reason, COUNT(*) FROM voided_totals_b_calls GROUP BY reason") == [
        ("first", 5),
        ("second", 1),
    ]


def test_every_rule_still_recording_is_voided_under_the_ledgers_name():
    recording = {rule: name for rule, (name, state, _) in ledger.RULES.items() if state == "在记"}
    assert void_calls.NAMES == recording and set(void_calls.RULES) == set(recording)


def test_nothing_to_void_makes_no_tables(tmp_path):
    path = tmp_path / "nbapoly.sqlite"
    Store(path).close()
    assert void_calls.void(path, "nothing", NOW) == ([], [])
    assert not rows(path, "SELECT name FROM sqlite_master WHERE name LIKE 'voided%'")
