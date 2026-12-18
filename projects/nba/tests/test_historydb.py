import pytest
from samples import espn_event

from nbapoly.espn import parse_event
from nbapoly.history import summary_path, write_gzip_json
from nbapoly.historydb import (
    PLAY_FIELDS,
    PLAYER_STATS,
    HistoryDB,
    clock_seconds,
    compact_plays,
    load,
    loaded_ids,
    parse_lines,
    parse_officials,
    parse_players,
    parse_team_box,
)

KEYS = ["minutes", "points", "fieldGoalsMade-fieldGoalsAttempted",
        "threePointFieldGoalsMade-threePointFieldGoalsAttempted",
        "freeThrowsMade-freeThrowsAttempted", "rebounds", "assists", "turnovers", "steals",
        "blocks", "offensiveRebounds", "defensiveRebounds", "fouls", "plusMinus"]  # fmt: skip

TEAM_STATS = {
    "fieldGoalsMade-fieldGoalsAttempted": "40-85",
    "threePointFieldGoalsMade-threePointFieldGoalsAttempted": "12-33",
    "freeThrowsMade-freeThrowsAttempted": "17-22",
    "offensiveRebounds": "10",
    "defensiveRebounds": "33",
    "assists": "25",
    "steals": "7",
    "blocks": "5",
    "totalTurnovers": "13",
    "teamTurnovers": "1",
    "fouls": "19",
}


def athlete(athlete_id, name, stats, *, starter=False, dnp=False, reason=None, position="G"):
    row = {
        "athlete": {"id": athlete_id, "displayName": name, "position": {"abbreviation": position}},
        "starter": starter,
        "didNotPlay": dnp,
        "stats": stats,
    }
    if reason:
        row["reason"] = reason
    return row


def summary():
    lakers = athlete("1", "Star Guard",
                     ["36", "30", "11-20", "3-8", "5-6", "7", "9", "4", "2", "1", "1", "6", "3", "+12"],
                     starter=True)  # fmt: skip
    bench = athlete("2", "Bench Big", [], dnp=True, reason="COACH'S DECISION", position="C")
    thunder = athlete("3", "Wing", ["30", "12", "5-11", "2-5", "0-0", "5", "2", "1", "1", "0",
                                    "1", "4", "2", "-12"], position="F")  # fmt: skip
    return {
        "boxscore": {
            "teams": [
                {
                    "team": {"id": "13"},
                    "statistics": [{"name": k, "displayValue": v} for k, v in TEAM_STATS.items()],
                },
                {
                    "team": {"id": "25"},
                    "statistics": [{"name": k, "displayValue": v} for k, v in TEAM_STATS.items()],
                },
            ],
            "players": [
                {"team": {"id": "13"}, "statistics": [{"keys": KEYS, "athletes": [lakers, bench]}]},
                {"team": {"id": "25"}, "statistics": [{"keys": KEYS, "athletes": [thunder]}]},
            ],
        },  # fmt: skip
        "pickcenter": [
            {"provider": {"name": "numberfire"}, "spread": -4.5, "overUnder": 207.5},
            {"provider": {"name": "consensus"}, "spread": -4.0},
            {
                "provider": {"name": "DraftKings"},
                "spread": -8.5,
                "overUnder": 227.5,
                "pointSpread": {
                    "home": {"close": {"line": "-8.5"}, "open": {"line": "-7.5"}},
                    "away": {"close": {"line": "+8.5"}, "open": {"line": "+7.5"}},
                },
                "total": {
                    "over": {"close": {"line": "o227.5"}, "open": {"line": "o224.5"}},
                    "under": {"close": {"line": "u227.5"}, "open": {"line": "u224.5"}},
                },
            },
        ],
        "gameInfo": {
            "officials": [
                {"displayName": "Second Ref", "order": 2},
                {"displayName": "Crew Chief", "order": 1},
            ],
            "venue": {"id": "2183"},
            "attendance": 14824,
        },
        "plays": [
            {
                "sequenceNumber": "1",
                "period": {"number": 1},
                "clock": {"displayValue": "12:00"},
                "type": {"id": "11"},
                "team": {"id": "13"},
                "text": "Jump Ball",
                "participants": [{"athlete": {"id": "1"}}, {"athlete": {"id": "3"}}],
                "coordinate": {"x": 25, "y": -8},
                "homeScore": 0,
                "awayScore": 0,
            },
            {
                "sequenceNumber": "2",
                "period": {"number": 1},
                "clock": {"displayValue": "11:45"},
                "type": {"id": "92"},
                "team": {"id": "13"},
                "text": "Star Guard makes 20-foot jumper",
                "scoringPlay": True,
                "shootingPlay": True,
                "scoreValue": 2,
                "pointsAttempted": 2,
                "participants": [{"athlete": {"id": "1"}}],
                "coordinate": {"x": 45, "y": 1},
                "homeScore": 0,
                "awayScore": 2,
            },
            {
                "sequenceNumber": "3",
                "period": {"number": 4},
                "clock": {"displayValue": "44.5"},
                "type": {"id": "584"},
                "team": {"id": "25"},
                "text": "Wing enters the game for Other",
                "participants": [{"athlete": {"id": "3"}}, {"athlete": {"id": "9"}}],
                "homeScore": 100,
                "awayScore": 98,
            },
        ],  # fmt: skip
    }


def test_full_player_lines_including_who_did_not_play():
    players = parse_players(summary())
    star, bench, wing = players
    stats = dict(zip(PLAYER_STATS, star.stats))
    assert (star.team, star.athlete_id, star.position, star.starter, star.played) == (
        "lal",
        "1",
        "G",
        True,
        True,
    )
    assert stats == {"minutes": 36, "pts": 30, "fgm": 11, "fga": 20, "fg3m": 3, "fg3a": 8, "ftm": 5,
                     "fta": 6, "oreb": 1, "dreb": 6, "ast": 9, "stl": 2, "blk": 1, "tov": 4, "pf": 3,
                     "plus_minus": 12}  # fmt: skip
    assert (bench.played, bench.reason, set(bench.stats)) == (False, "COACH'S DECISION", {0.0})
    assert wing.team == "okc" and dict(zip(PLAYER_STATS, wing.stats))["plus_minus"] == -12


def test_team_totals():
    teams = parse_team_box(summary())
    assert set(teams) == {"lal", "okc"}
    assert teams["lal"] == {"fgm": 40, "fga": 85, "fg3m": 12, "fg3a": 33, "ftm": 17, "fta": 22, "oreb": 10,
                            "dreb": 33, "ast": 25, "stl": 7, "blk": 5, "tov": 13, "team_tov": 1, "pf": 19}  # fmt: skip


def test_every_providers_line_with_draftkings_opening_and_closing_numbers():
    lines = {line.provider: line for line in parse_lines(summary())}
    assert (lines["numberfire"].home_spread, lines["numberfire"].total) == (-4.5, 207.5)
    assert (lines["consensus"].home_spread, lines["consensus"].total) == (-4.0, None)
    dk = lines["DraftKings"]
    assert (dk.home_spread, dk.total, dk.home_spread_open, dk.total_open) == (
        -8.5,
        227.5,
        -7.5,
        224.5,
    )


def test_officials_in_their_listed_order():
    assert parse_officials(summary()) == ["Crew Chief", "Second Ref"]


@pytest.mark.parametrize(
    ("text", "seconds"), [("12:00", 720.0), ("0:05", 5.0), ("44.5", 44.5), ("", None)]
)
def test_clock_text_becomes_seconds_left(text, seconds):
    assert clock_seconds(text) == seconds


def test_plays_are_kept_short_with_coordinates_for_shots_only():
    jump, shot, sub = (dict(zip(PLAY_FIELDS, play)) for play in compact_plays(summary()))
    assert (jump["seq"], jump["period"], jump["clock"], jump["team"], jump["type"]) == (
        1,
        1,
        720.0,
        13,
        11,
    )
    assert jump["athletes"] == [1, 3] and jump["x"] is None
    assert (shot["scoring"], shot["shooting"], shot["value"], shot["x"], shot["y"]) == (
        1,
        1,
        2,
        45,
        1,
    )
    assert (sub["period"], sub["clock"], sub["athletes"], sub["home_score"]) == (
        4,
        44.5,
        [3, 9],
        100,
    )


def test_load_reads_saved_summaries_once_and_again_when_they_change(tmp_path):
    raw = tmp_path / "raw"
    event = espn_event("401", "2026-11-03T00:00Z", 13, 25, away_periods=[25, 25, 25, 25],
                       home_periods=[30, 20, 30, 21], status="STATUS_FINAL")  # fmt: skip
    write_gzip_json(raw / "2027" / "games.json.gz", {"season": 2027, "events": [event]})
    path = summary_path(raw, 2027, "401")
    write_gzip_json(path, summary())
    db = tmp_path / "history.sqlite"

    first = load(raw, db, [2027])
    assert (first.loaded, first.unchanged, first.missing, first.with_problems) == (1, 0, 0, 0)
    with HistoryDB(db) as history:
        assert history.counts() == {"games": 1, "lines": 3, "officials": 2, "team_box": 2,
                                    "player_box": 3, "plays": 1}  # fmt: skip
        row = history.db.execute(
            "SELECT home, away, home_score, away_score, periods, venue_id, attendance FROM games"
        ).fetchone()
        assert row == ("okc", "lal", 101, 100, 4, "2183", 14824)
        assert len(history.plays("401")) == 3

    assert load(raw, db, [2027]).unchanged == 1

    changed = summary()
    del changed["plays"]
    write_gzip_json(path, changed)
    import os

    os.utime(path, (1, 1))
    again = load(raw, db, [2027])
    assert (again.loaded, again.with_problems) == (1, 1)
    with HistoryDB(db) as history:
        assert history.counts()["plays"] == 0
        assert (
            history.db.execute("SELECT problems FROM loaded").fetchone()[0] == '["no play-by-play"]'
        )


def test_a_listed_game_without_a_saved_summary_is_counted_as_missing(tmp_path):
    raw = tmp_path / "raw"
    event = espn_event("402", "2026-11-04T00:00Z", 13, 25, away_periods=[25, 25, 25, 25],
                       home_periods=[30, 20, 30, 21], status="STATUS_FINAL")  # fmt: skip
    write_gzip_json(raw / "2027" / "games.json.gz", {"season": 2027, "events": [event]})
    result = load(raw, tmp_path / "h.sqlite", [2027])
    assert (result.loaded, result.missing) == (0, 1)
    assert parse_event(event).completed


def test_the_games_read_in_are_listed_and_asking_leaves_no_database_behind(tmp_path):
    raw = tmp_path / "raw"
    event = espn_event("401", "2026-11-03T00:00Z", 13, 25, away_periods=[25, 25, 25, 25],
                       home_periods=[30, 20, 30, 21], status="STATUS_FINAL")  # fmt: skip
    write_gzip_json(raw / "2027" / "games.json.gz", {"season": 2027, "events": [event]})
    write_gzip_json(summary_path(raw, 2027, "401"), summary())
    db = tmp_path / "history.sqlite"
    load(raw, db, [2027])
    summary_path(raw, 2027, "401").unlink()  # a new environment: no raw summaries
    assert loaded_ids(db) == {"401"}
    assert loaded_ids(tmp_path / "none.sqlite") == set()
    assert not (tmp_path / "none.sqlite").exists()
    import sqlite3

    sqlite3.connect(tmp_path / "other.sqlite").close()  # a database that has loaded nothing
    assert loaded_ids(tmp_path / "other.sqlite") == set()
