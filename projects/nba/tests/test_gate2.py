import json
import math
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np

from leagues import closing_of, league
from nbapoly import gate2
from nbapoly.gamemodel import ModelSettings, run
from nbapoly.gate2 import (
    Case,
    Ladder,
    Predicted,
    Rung,
    b2b_difference,
    bet_after_lists,
    bet_time_forecasts,
    first_bet,
    known_through,
    lists_in,
    read_line,
    score,
    walk_forward,
)
from nbapoly.injuryreport import EASTERN, Entry, Known
from nbapoly.minutes import FEATURES, Knowledge, PlayModel

FAST = ModelSettings(min_fit_games=20)


def utc(*args) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


def price(line: float, centre: float) -> float:
    """The home side's price at ``line`` when Polymarket centres the margin on ``centre``."""
    return 1.0 - NormalDist(centre, gate2.MARGIN_SD).cdf(line)


# --- reading Polymarket's line ----------------------------------------------------------


def test_read_line_finds_the_centre_from_rungs_near_it():
    rungs = [(line, price(line, 4.3)) for line in (-1.5, 2.5, 3.5, 4.5, 5.5, 9.5)]
    assert abs(read_line(rungs) - 4.3) < 1e-9


def test_read_line_ignores_rungs_far_from_the_middle_and_needs_one():
    assert read_line([(-10.5, price(-10.5, 4.0)), (20.5, price(20.5, 4.0))]) is None
    assert read_line([]) is None


def test_read_line_refuses_a_ladder_whose_rungs_disagree():
    assert read_line([(0.5, 0.5), (8.5, 0.5)]) is None  # centres 0.5 and 8.5


def ladder_with(prices_from: datetime, centre: float, tip: datetime) -> Ladder:
    """Rungs whose prices exist only from ``prices_from``, every 10 minutes up to tip-off."""
    rungs = tuple(Rung(line, f"t{line}") for line in (2.5, 3.5, 4.5))
    history = {}
    for rung in rungs:
        points = []
        at = prices_from
        while at <= tip:
            points.append([at.timestamp(), price(rung.line, centre)])
            at += timedelta(minutes=10)
        history[rung.token] = points
    return Ladder("nba-aaa-bbb", "bbb", "aaa", tip, rungs, history, None)


def test_first_bet_is_the_first_scan_with_a_readable_ladder():
    tip = utc(2025, 12, 2, 0, 30)
    ladder = ladder_with(utc(2025, 12, 1, 20, 0), 3.0, tip)
    moment, line = first_bet(ladder)
    assert moment == utc(2025, 12, 1, 21, 47)  # the 19:47 scan saw no price yet
    assert abs(line - 3.0) < 1e-9


def test_first_bet_looks_no_earlier_than_36_hours_and_no_later_than_1_hour():
    tip = utc(2025, 12, 2, 0, 30)
    early = ladder_with(utc(2025, 11, 29, 0, 0), 3.0, tip)
    # 36 hours before is 12:30 UTC on 30 November; the next scan is 13:20 Eastern.
    assert first_bet(early)[0] == utc(2025, 11, 30, 18, 20)
    late = ladder_with(tip - timedelta(minutes=50), 3.0, tip)
    assert first_bet(late) is None


def test_a_stale_price_is_no_price():
    tip = utc(2025, 12, 2, 0, 30)
    ladder = ladder_with(utc(2025, 12, 1, 17, 0), 3.0, tip)
    stale = {token: points[:1] for token, points in ladder.history.items()}
    assert first_bet(replace(ladder, history=stale)) is None


# --- the second try: bet once both teams' injury lists are in ----------------------------


def report_for(made: datetime, game, entries) -> Known:
    day = game.start.astimezone(EASTERN).date()
    return Known(
        made,
        made,
        tuple(
            Entry(day, "07:30 (ET)", game.away, game.home, team, player, status, reason)
            for team, player, status, reason in entries
        ),
    )


def waiting(team: str) -> tuple:
    return (team, None, None, "NOT YET SUBMITTED")


def listed(team: str) -> tuple:
    return (team, "Doe, John", "Out", "Injury/Illness - Left Ankle; Sprain")


def test_lists_are_in_when_the_report_has_the_game_and_neither_team_is_waiting():
    data = league(3, first=utc(2025, 12, 2, 0, 30), season=2026)
    game, other = data.games[0], data.games[1]
    made = utc(2025, 12, 1, 22, 30)
    after = made + timedelta(minutes=20)

    def knows(about, *entries) -> Knowledge:
        return Knowledge(data, {}, [report_for(made, about, entries)])

    assert not lists_in(Knowledge(data, {}, []), game, after)  # no report at all
    assert not lists_in(knows(other, listed(other.home), listed(other.away)), game, after)
    assert not lists_in(knows(game, listed(game.home), waiting(game.away)), game, after)
    assert not lists_in(knows(game, waiting(game.home), waiting(game.away)), game, after)
    assert lists_in(knows(game, listed(game.home), listed(game.away)), game, after)
    # The game is on the report and the away side has no line: it sent an empty list.
    assert lists_in(knows(game, listed(game.home)), game, after)
    # A report counts only 15 minutes after it is made.
    both = knows(game, listed(game.home), listed(game.away))
    assert not lists_in(both, game, made + timedelta(minutes=10))


def test_the_second_try_bets_at_the_first_readable_scan_after_both_lists_are_in():
    data = league(3, first=utc(2025, 12, 2, 0, 30), season=2026)
    game = data.games[0]
    ladder = ladder_with(utc(2025, 11, 30, 12, 0), 3.0, game.start)
    early = report_for(utc(2025, 12, 1, 17, 30), game, [listed(game.home), waiting(game.away)])
    both = report_for(utc(2025, 12, 1, 20, 30), game, [listed(game.home), listed(game.away)])

    outcome, (moment, line) = bet_after_lists(ladder, game, Knowledge(data, {}, [early, both]))
    assert outcome == "ok"
    assert moment == utc(2025, 12, 1, 21, 47)  # known from 20:45 UTC; the next scan
    assert abs(line - 3.0) < 1e-9
    assert first_bet(ladder)[0] < moment  # the first try bet before the lists were in

    assert bet_after_lists(ladder, game, Knowledge(data, {}, [early])) == ("no_lists", None)
    cut = utc(2025, 12, 1, 20, 0).timestamp()
    gone = replace(
        ladder, history={t: [p for p in pts if p[0] < cut] for t, pts in ladder.history.items()}
    )
    k = Knowledge(data, {}, [early, both])
    assert bet_after_lists(gone, game, k) == ("unreadable", None)


def test_run_gate2_knows_only_the_two_registered_bet_times():
    try:
        gate2.run_gate2(None, {}, None, [], bet_at="close")
    except ValueError:
        pass
    else:
        raise AssertionError("an unregistered bet time was accepted")


def test_load_ladders_reads_the_saved_files(tmp_path: Path):
    listed = {
        "markets": {
            "nba-bbb-aaa-2025-12-01-spread-home-3pt5": {
                "game": "nba-bbb-aaa-2025-12-01",
                "away": "bbb",
                "home": "aaa",
                "start": "2025-12-02T00:30:00+00:00",
                "line": 3.5,
                "over": "tok35",
                "created": "2025-11-30T20:00:00+00:00",
            },
            "nba-bbb-aaa-2025-12-01-spread-home-2pt5": {
                "game": "nba-bbb-aaa-2025-12-01",
                "away": "bbb",
                "home": "aaa",
                "start": "2025-12-02T00:30:00+00:00",
                "line": 2.5,
                "over": "tok25",
                "created": None,
            },
        }
    }
    (tmp_path / "listed.json").write_text(json.dumps(listed))
    entry = {"game": "nba-bbb-aaa-2025-12-01", "history": {"tok25": [[1, 0.5]], "tok35": []}}
    (tmp_path / "history.jsonl").write_text(json.dumps(entry) + "\n")
    (ladder,) = gate2.load_ladders(tmp_path / "listed.json", tmp_path / "history.jsonl")
    assert [r.line for r in ladder.rungs] == [2.5, 3.5]
    assert ladder.home == "aaa" and ladder.away == "bbb"
    assert ladder.created == utc(2025, 11, 30, 20, 0)
    assert ladder.history["tok25"] == [[1, 0.5]]


# --- the model at the moment ---------------------------------------------------------------


def test_known_through_waits_three_hours_after_a_days_last_game():
    data = league(10)
    through = known_through(data)
    day0 = data.games[0].day
    last0 = max(g.start for g in data.games if g.day == day0)
    assert through(last0 + timedelta(hours=3) - timedelta(seconds=1)) is None
    assert through(last0 + timedelta(hours=3)) == day0


def test_b2b_difference():
    data = league(10)
    b2b = b2b_difference(data)
    assert b2b(data.games[0]) == 0.0  # the first night: nobody played the night before
    assert b2b(data.games[4]) == 0.0  # everyone plays every night: both sides on a back-to-back
    # Take away the home side's game of the night before, against someone else.
    for game in data.games[4:]:
        before = [g for g in data.games if (game.day - g.day).days == 1]
        own = [
            g for g in before if game.home in (g.home, g.away) and game.away not in (g.home, g.away)
        ]
        if own:
            break
    data.games = [g for g in data.games if g is not own[0]]
    assert b2b_difference(data)(game) == 1.0  # the away side is tired, the home side rested


def always(chance: float) -> PlayModel:
    weights = np.zeros(len(FEATURES))
    weights[0] = math.log(chance / (1 - chance))
    return PlayModel(weights)


def test_bet_time_forecasts_use_only_what_was_known_at_the_moment():
    data = league(60)
    closing = closing_of(data)
    k = Knowledge(data, {}, [])
    target = data.games[90]
    moment = target.start - timedelta(hours=26)
    (before,) = bet_time_forecasts(data, closing, k, always(0.99), [(target, moment)], FAST)

    # Change everything about the day before the moment's last finished day... the model
    # must not notice what happens on the day of the moment itself or later.
    through = known_through(data)(moment)
    changed = [g for g in data.games if g.day > through and g.espn_id != target.espn_id]
    for game in changed:
        data.players[game.espn_id] = [
            (team, athlete, stats * 3.0) for team, athlete, stats in data.players[game.espn_id]
        ]
        closing[game.espn_id] = replace(closing[game.espn_id], home_spread=-30.0)
    k = Knowledge(data, {}, [])
    (after,) = bet_time_forecasts(data, closing, k, always(0.99), [(target, moment)], FAST)
    assert after.margin == before.margin
    assert after.scenarios == 1


def test_bet_time_forecast_with_everyone_playing_matches_the_full_line_up():
    data = league(60)
    closing = closing_of(data)
    k = Knowledge(data, {}, [])
    target = data.games[90]
    moment = target.start - timedelta(hours=26)
    (forecast,) = bet_time_forecasts(data, closing, k, always(0.999999), [(target, moment)], FAST)
    # Every player of both sides played every game for 40 minutes: the same shares as the
    # minutes actually played. The full run knows one more day, so allow a small gap.
    full = {p.game.espn_id: p for p in run(data, closing, FAST)}[target.espn_id]
    assert abs(forecast.margin - full.margin) < 0.5
    assert abs(forecast.margin - forecast.margin_expected_minutes) < 1e-6


# --- the movement model and the score -------------------------------------------------------


def cases(n: int, slope: float = 0.5, seed: int = 1) -> list[Case]:
    rng = np.random.default_rng(seed)
    data = league(n // 2 + 1)
    out = []
    for k, game in enumerate(data.games[:n]):
        game = replace(game, start=utc(2025, 11, 25) + timedelta(hours=8 * k), season=2026)
        gap = rng.normal(0, 3)
        polymarket = rng.normal(0, 6)
        out.append(
            Case(
                game=game,
                moment=game.start - timedelta(hours=20),
                polymarket=polymarket,
                model=polymarket + gap,
                close=polymarket + slope * gap + rng.normal(0, 0.5),
                b2b=0.0,
            )
        )
    return out


def test_walk_forward_waits_for_enough_games_and_learns_the_slope():
    got = walk_forward(cases(400))
    assert got, "predictions after the warm-up"
    first = min(p.case.moment for p in got)
    assert first >= utc(2026, 1, 1) - timedelta(hours=20)
    for p in got:
        assert abs(p.move - 0.5 * (p.case.model - p.case.polymarket)) < 0.3


def test_walk_forward_fits_only_on_games_already_played():
    all_cases = cases(400)
    got = {p.case.game.espn_id: p.move for p in walk_forward(all_cases)}
    # Wreck every game from March on: what is predicted in March must not change.
    march = utc(2026, 3, 1)
    wrecked = [replace(c, close=c.close + 50.0) if c.game.start >= march else c for c in all_cases]
    again = {p.case.game.espn_id: p.move for p in walk_forward(wrecked)}
    in_march = [c for c in all_cases if (c.moment.year, c.moment.month) == (2026, 3)]
    assert in_march and all(c.game.espn_id in got for c in in_march)
    for c in in_march:
        assert again[c.game.espn_id] == got[c.game.espn_id]
    april = [c for c in all_cases if (c.moment.year, c.moment.month) == (2026, 4)]
    assert any(again[c.game.espn_id] != got[c.game.espn_id] for c in april)


def test_score_counts_bets_and_their_closing_line_value():
    base = cases(4)
    predicted = [
        Predicted(replace(base[0], close=base[0].polymarket + 2.0), 1.5),  # bet, right: +2
        Predicted(replace(base[1], close=base[1].polymarket + 1.0), -1.2),  # bet, wrong: -1
        Predicted(replace(base[2], close=base[2].polymarket - 3.0), 0.5),  # no bet
        Predicted(replace(base[3], close=base[3].polymarket + 0.5), 0.2),  # no bet
    ]
    (s,) = score(predicted)
    assert s.games == 4 and s.bets == 2
    assert s.clv == 0.5
    assert s.bet_share == 0.5
    assert not s.passes  # the correlation is far below the bar


def test_a_season_passes_only_when_every_bar_is_met():
    s = gate2.SeasonScore(2026, 100, 0.36, 12, 1.5, 0.3)
    assert s.passes
    assert not replace(s, correlation=0.34).passes
    assert not replace(s, bets=9).passes
    assert not replace(s, clv=1.39).passes
