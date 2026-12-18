from dataclasses import replace
from datetime import date, datetime, timedelta

import numpy as np

from leagues import league
from nbapoly.injuryreport import EASTERN, Entry, Known
from nbapoly.minutes import (
    FEATURES,
    Candidate,
    Knowledge,
    Outlook,
    expected_minutes,
    fit_play_model,
    scenarios,
    training_rows,
)


FIRST = ("Al", "Bo", "Cy", "Di", "Ed", "Fy")


def name_of(athlete: str) -> str:
    """The made-up league's players are "aaa0" to "aaa5": "Al Aaa" to "Fy Aaa"."""
    return f"{FIRST[int(athlete[-1])]} {athlete[:-1].title()}"


def listed_as(athlete: str) -> str:
    first, last = name_of(athlete).split()
    return f"{last}, {first}"


def names_of(data):
    names = {}
    for game in data.games:
        for team, athlete, _ in data.players[game.espn_id]:
            names.setdefault((game.season, team), {})[athlete] = name_of(athlete)
    return names


def report(made: datetime, game, entries) -> Known:
    day = game.start.astimezone(EASTERN).date()
    return Known(
        made,
        made,
        tuple(
            Entry(day, "07:30 (ET)", game.away, game.home, team, player, status, reason)
            for team, player, status, reason in entries
        ),
    )


def candidate(**changes) -> Candidate:
    base = Candidate(
        athlete="x",
        team="aaa",
        state="unlisted",
        reason=None,
        played_last=True,
        missed=0,
        usual=36.0,
        b2b=False,
        hours=24.0,
    )
    return replace(base, **changes)


def test_features_of_a_candidate():
    f = dict(zip(FEATURES, candidate().features()))
    assert f["intercept"] == 1 and f["usual"] == 1 and f["unlisted_usual"] == 1
    assert sum(f[s] for s in ("out", "doubtful", "questionable", "probable", "available")) == 0
    f = dict(
        zip(
            FEATURES,
            candidate(
                state="questionable",
                reason="rest",
                played_last=False,
                missed=3,
                b2b=True,
                usual=18.0,
                hours=12.0,
            ).features(),  # fmt: skip
        )
    )
    assert f["questionable"] == 1 and f["rest"] == 1 and f["b2b"] == 1
    assert f["missed_last"] == 1 and f["missed_streak"] == np.log1p(3)
    assert f["questionable_hours"] == 0.5 and f["b2b_usual"] == 0.5
    assert f["missed_last_no_word"] == 0 and f["unlisted_usual"] == 0
    f = dict(zip(FEATURES, candidate(state="unsubmitted", played_last=False, missed=1).features()))
    assert f["unsubmitted"] == 1 and f["missed_last_no_word"] == 1


def test_candidates_read_the_report_known_at_the_moment():
    data = league(30)
    game = data.games[40]
    moment = game.start - timedelta(hours=20)
    early = report(
        moment - timedelta(hours=3), game, [(game.home, None, None, "NOT YET SUBMITTED")]
    )
    late = report(
        moment - timedelta(minutes=20),
        game,
        [
            (game.home, listed_as(f"{game.home}0"), "Out", "Injury/Illness - Knee; Sprain"),
            (game.home, listed_as(f"{game.home}1"), "Questionable", "Rest"),
            (game.away, "Nobody, Known", "Out", "G League - Two-Way"),
        ],
    )
    unseen = report(moment - timedelta(minutes=5), game, [])  # made too recently to be known
    k = Knowledge(data, names_of(data), [early, late, unseen])

    home = {c.athlete: c for c in k.candidates(game, game.home, moment)}
    assert home[f"{game.home}0"].state == "out" and home[f"{game.home}0"].reason == "injury"
    assert home[f"{game.home}1"].state == "questionable" and home[f"{game.home}1"].reason == "rest"
    assert home[f"{game.home}2"].state == "unlisted"
    assert all(c.state == "unlisted" for c in k.candidates(game, game.away, moment))

    before = {c.state for c in k.candidates(game, game.home, moment - timedelta(hours=1))}
    assert before == {"unsubmitted"}
    other = data.games[42]
    assert {c.state for c in k.candidates(other, other.home, moment)} == {"absent"}


def test_candidates_count_missed_games_and_use_known_results_only():
    data = league(30)
    game = data.games[40]
    team = game.home
    # The team's player 0 sat out the team's last two games.
    past = [g for g in data.games if team in (g.home, g.away) and g.start < game.start][-2:]
    for g in past:
        data.players[g.espn_id] = [row for row in data.players[g.espn_id] if row[1] != f"{team}0"]
    k = Knowledge(data, names_of(data), [])
    moment = game.start - timedelta(hours=20)
    got = {c.athlete: c for c in k.candidates(game, team, moment)}
    assert got[f"{team}0"].missed == 2 and not got[f"{team}0"].played_last
    assert got[f"{team}1"].missed == 0 and got[f"{team}1"].played_last
    assert got[f"{team}1"].usual == 40.0
    # A game that started less than 3 hours before the moment is not known yet.
    last = past[-1]
    just_after = last.start + timedelta(hours=2)
    known = k.known_games(team, just_after, game.start)
    assert last not in known
    assert last in k.known_games(team, last.start + timedelta(hours=3), game.start)


def test_back_to_back_is_read_from_the_schedule():
    data = league(30)
    k = Knowledge(data, names_of(data), [])
    # In the made-up league every team plays every night.
    game = data.games[40]
    assert all(c.b2b for c in k.candidates(game, game.home, game.start - timedelta(hours=5)))


def test_fit_play_model_recovers_a_logistic_rule():
    rng = np.random.default_rng(3)
    x = np.column_stack([np.ones(20000), rng.integers(0, 2, 20000), rng.standard_normal(20000)])
    true = np.array([0.5, -2.0, 1.0])
    y = (rng.random(20000) < 1 / (1 + np.exp(-x @ true))).astype(float)
    fitted = fit_play_model(x, y, penalty=0.0)
    assert np.allclose(fitted.weights, true, atol=0.1)


def test_training_rows_label_who_played():
    data = league(30)
    game = data.games[40]
    data.players[game.espn_id] = [r for r in data.players[game.espn_id] if r[1] != f"{game.home}3"]
    k = Knowledge(data, names_of(data), [])
    x, y, keys = training_rows(k, [game], lambda g: [g.start - timedelta(hours=6)])
    assert x.shape == (12, len(FEATURES))
    labels = {athlete: label for (_, athlete, _), label in zip(keys, y)}
    assert labels[f"{game.home}3"] == 0.0 and labels[f"{game.home}2"] == 1.0


def test_scenarios_play_and_bench_doubtful_regulars():
    home = [Outlook("h1", 0.5, 34.0), Outlook("h2", 0.9, 30.0), Outlook("h3", 0.4, 10.0)]
    away = [Outlook("a1", 0.2, 25.0), Outlook("a2", 1.0, 30.0)]
    ways = scenarios(home, away)
    assert len(ways) == 4
    assert abs(sum(p for p, _, _ in ways) - 1.0) < 1e-12
    for probability, h, a in ways:
        assert h["h2"] == 0.9 * 30.0 and h["h3"] == 0.4 * 10.0 and a["a2"] == 30.0
        assert h.get("h1") in (None, 34.0) and a.get("a1") in (None, 25.0)
        expected = (0.5 if "h1" in h else 0.5) * (0.2 if "a1" in a else 0.8)
        assert abs(probability - expected) < 1e-12
    assert expected_minutes(home) == {"h1": 17.0, "h2": 27.0, "h3": 4.0}


def test_no_scenarios_when_nobody_is_in_doubt():
    ways = scenarios([Outlook("h", 0.95, 30.0)], [Outlook("a", 0.05, 30.0)])
    assert ways == [(1.0, {"h": 0.95 * 30.0}, {"a": 0.05 * 30.0})]


def test_report_lookup_waits_for_publication():
    data = league(5)
    game = data.games[3]
    made = datetime(2016, 10, 27, 17, 0, tzinfo=EASTERN)
    k = Knowledge(data, {}, [report(made, game, [])])
    assert k.report_at(made + timedelta(minutes=14)) is None
    assert k.report_at(made + timedelta(minutes=15)) is not None
    assert date(2016, 10, 27) == made.date()


# --- rosters read at a scan -------------------------------------------------------------


def roster_of(*athletes: str) -> dict[str, str]:
    """A roster naming these players, filled up to ten with players who never played."""
    roster = {a: name_of(a) if a[-1].isdigit() else a for a in athletes}
    for n in range(10 - len(roster)):
        roster[f"unknown{n}"] = f"Nobody {n}"
    return roster


def test_a_roster_read_at_the_scan_moves_a_traded_player_to_his_new_team():
    data = league(30)
    game = data.games[40]
    team, other = game.home, game.away
    moment = game.start - timedelta(hours=20)
    k = Knowledge(data, names_of(data), [])
    before = {c.athlete for c in k.candidates(game, team, moment)}
    assert f"{team}5" in before and f"{other}0" not in before

    # Player 5 of the home side went to the away side; the away side's player 0 came over.
    k.use_rosters(
        {
            team: roster_of(*(f"{team}{n}" for n in range(5)), f"{other}0"),
            other: roster_of(*(f"{other}{n}" for n in range(1, 6)), f"{team}5"),
        },
        moment,
    )
    home = {c.athlete: c for c in k.candidates(game, team, moment)}
    away = {c.athlete: c for c in k.candidates(game, other, moment)}
    assert set(home) == {f"{team}{n}" for n in range(5)} | {f"{other}0"}
    assert set(away) == {f"{other}{n}" for n in range(1, 6)} | {f"{team}5"}
    # He played his old team's last game: not someone who has been sitting out. (No
    # report is on record, so the game is "absent" from it, as for everyone.)
    joined = home[f"{other}0"]
    assert (joined.state, joined.played_last, joined.missed, joined.usual) == (
        "absent",
        True,
        0,
        40.0,
    )
    (came,), (went,) = k.moves[team]
    assert came == (f"{other}0", name_of(f"{other}0"), 40.0)
    assert went == (f"{team}5", name_of(f"{team}5"), 40.0)
    # Players on the roster who never played anywhere are not candidates.
    assert not any(a.startswith("unknown") for a in home)

    # Moments before the rosters were read go by the box scores, as before.
    earlier = {c.athlete for c in k.candidates(game, team, moment - timedelta(hours=1))}
    assert earlier == before


def test_a_player_who_joined_counts_the_games_he_missed_on_his_old_team():
    data = league(30)
    game = data.games[40]
    team, other = game.home, game.away
    # The away side's player 0 sat out its last two games, then was traded to the home side.
    past = [g for g in data.games if other in (g.home, g.away) and g.start < game.start][-2:]
    for g in past:
        data.players[g.espn_id] = [row for row in data.players[g.espn_id] if row[1] != f"{other}0"]
    moment = game.start - timedelta(hours=4)  # both games' box scores are known by then
    rosters = {team: roster_of(*(f"{team}{n}" for n in range(6)), f"{other}0")}

    def joined_with(reports):
        k = Knowledge(data, names_of(data), reports)
        k.use_rosters(rosters, moment)
        return {c.athlete: c for c in k.candidates(game, team, moment)}[f"{other}0"]

    # With no report on record for those games, both count.
    joined = joined_with([])
    assert (joined.played_last, joined.missed) == (False, 2)
    # The reports listed him out for both: he was hurt before he was traded.
    out = [
        report(g.start - timedelta(hours=1), g, [(other, listed_as(f"{other}0"), "Out", "Injury")])
        for g in past
    ]
    assert (joined_with(out).played_last, joined_with(out).missed) == (False, 2)
    # The reports listed his old team without him: he had been traded by then.
    gone = [
        report(g.start - timedelta(hours=1), g, [(other, listed_as(f"{other}3"), "Out", "Injury")])
        for g in past
    ]
    assert (joined_with(gone).played_last, joined_with(gone).missed) == (True, 0)
    # Gone by the second only.
    assert joined_with([out[0], gone[1]]).missed == 1


def test_the_report_lists_a_player_who_joined_under_his_new_team():
    data = league(30)
    game = data.games[40]
    team, other = game.home, game.away
    moment = game.start - timedelta(hours=20)
    listing = report(
        moment - timedelta(minutes=20),
        game,
        [(team, listed_as(f"{other}0"), "Out", "Trade Pending"), (other, None, None, None)],
    )
    k = Knowledge(data, names_of(data), [listing])
    # Without the roster his name matches nobody on the home side.
    assert f"{other}0" not in {c.athlete for c in k.candidates(game, team, moment)}
    k.use_rosters({team: roster_of(*(f"{team}{n}" for n in range(6)), f"{other}0")}, moment)
    joined = {c.athlete: c for c in k.candidates(game, team, moment)}[f"{other}0"]
    assert joined.state == "out"


def test_a_short_or_missing_roster_leaves_the_team_to_its_box_scores():
    data = league(30)
    game = data.games[40]
    team, other = game.home, game.away
    moment = game.start - timedelta(hours=20)
    k = Knowledge(data, names_of(data), [])
    before = {t: {c.athlete for c in k.candidates(game, t, moment)} for t in (team, other)}
    short = {f"{team}{n}": name_of(f"{team}{n}") for n in range(5)}  # fewer than ten names
    k.use_rosters({team: short}, moment)
    assert k.rosters == {} and k.roster_at(team, moment) is None
    assert {t: {c.athlete for c in k.candidates(game, t, moment)} for t in (team, other)} == before
    assert k.moves == {}


def test_a_roster_does_not_bring_in_a_player_who_has_not_played_for_long():
    data = league(30)
    game = data.games[40]
    team, other = game.home, game.away
    # The away side's player 0 last played on the first night, long before its last 15
    # games, and has since signed with the home side.
    for g in data.games:
        if other in (g.home, g.away) and g.start > data.games[1].start:
            data.players[g.espn_id] = [
                row for row in data.players[g.espn_id] if row[1] != f"{other}0"
            ]
    moment = game.start - timedelta(hours=20)
    rosters = {team: roster_of(*(f"{team}{n}" for n in range(6)), f"{other}0")}
    k = Knowledge(data, names_of(data), [])
    k.use_rosters(rosters, moment)
    assert f"{other}0" not in {c.athlete for c in k.candidates(game, team, moment)}
    assert k.moves[team] == ((), ())

    # Listed by the report, he is a candidate like anyone back from a long absence.
    listing = report(
        moment - timedelta(minutes=20),
        game,
        [(team, listed_as(f"{other}0"), "Out", "Injury/Illness - Knee"), (other, None, None, None)],
    )
    k = Knowledge(data, names_of(data), [listing])
    k.use_rosters(rosters, moment)
    joined = {c.athlete: c for c in k.candidates(game, team, moment)}[f"{other}0"]
    assert (joined.state, joined.played_last, joined.missed) == ("out", False, 15)
    assert k.moves[team] == ((), ())
