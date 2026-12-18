from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from statistics import NormalDist

import numpy as np

from leagues import AVERAGE, POSSESSIONS, closing_of, expected_points, league
from nbapoly import gate2, gatetotals
from nbapoly.espn import PlayerBox
from nbapoly.gamemodel import GameRow
from nbapoly.gate2 import Case, Ladder, Predicted, Rung
from nbapoly.injuryreport import EASTERN, Entry, Known
from nbapoly.minutes import Knowledge
from nbapoly.totals import (
    Features,
    LineupTerm,
    PaceEfficiency,
    TotalsSettings,
    back_to_back,
    run_totals,
)

FAST = TotalsSettings(min_calibration_games=20, calibration_games=400)


def utc(*args) -> datetime:
    return datetime(*args, tzinfo=timezone.utc)


def boxes_of(data) -> dict[str, list[PlayerBox]]:
    """Every made-up player's line in the first version's shape: all played 40 minutes."""
    out = {}
    for game in data.games:
        out[game.espn_id] = [
            PlayerBox(
                team=team,
                athlete_id=athlete,
                name=athlete,
                starter=True,
                played=True,
                reason=None,
                minutes=float(stats[0]),
                points=int(round(stats[1])),
            )
            for team, athlete, stats in data.players[game.espn_id]
        ]
    return out


def game(home="aaa", away="bbb", season=2017, day=1, **changes) -> GameRow:
    base = GameRow(
        espn_id=f"g{day}{home}{away}",
        season=season,
        season_type=2,
        start=utc(2016, 11, day, 0, 30),
        home=home,
        away=away,
        neutral=False,
        home_score=110,
        away_score=100,
        home_regulation=110,
        away_regulation=100,
        periods=4,
    )
    return replace(base, **changes)


# --- the team numbers -------------------------------------------------------------------


def test_base_total_is_pace_times_efficiency_plus_overtime():
    r = PaceEfficiency(TotalsSettings(start_pace=100.0, start_efficiency=110.0, start_overtime=1.0))
    assert abs(r.base_total(game()) - (100.0 * 220.0 / 100.0 + 1.0)) < 1e-9


def test_a_fast_high_scoring_game_moves_both_teams_and_the_league_up():
    s = TotalsSettings(start_pace=100.0, start_efficiency=110.0)
    r = PaceEfficiency(s)
    before = r.base_total(game(home="ccc", away="ddd"))
    r.learn(game(home_score=130, away_score=125, home_regulation=130, away_regulation=125), 110.0)
    assert r.pace["aaa"] == r.pace["bbb"] == s.pace_rate * 10.0
    assert r.offence["aaa"] > 0 and r.defence["bbb"] > 0  # aaa scored well against bbb
    assert r.league_pace > 100.0 and r.league_efficiency > 110.0
    assert r.base_total(game()) > r.base_total(game(home="ccc", away="ddd")) > before


def test_a_new_season_keeps_only_part_of_a_team_number():
    s = TotalsSettings(season_carry=0.5)
    r = PaceEfficiency(s)
    r.learn(game(home_score=130, away_score=125, home_regulation=130, away_regulation=125), 110.0)
    pace = r.pace["aaa"]
    league = r.base_total(game(home="ccc", away="ddd", season=2018))
    seen = r.base_total(game(season=2018))
    assert (
        abs(
            (seen - league)
            - 0.5 * (r.base_total(game()) - r.base_total(game(home="ccc", away="ddd")))
        )
        < 0.2
    )
    r.learn(game(season=2018, day=2), None)  # no possessions: only the carry happens
    assert r.pace["aaa"] == 0.5 * pace


def test_overtime_points_follow_games_that_went_to_overtime():
    r = PaceEfficiency(TotalsSettings(start_overtime=1.0, overtime_rate=0.5))
    r.learn(
        game(home_score=120, away_score=118, home_regulation=110, away_regulation=110, periods=5),
        105.0,
    )
    assert abs(r.overtime - (1.0 + 0.5 * (18.0 - 1.0))) < 1e-9


# --- the line-up ----------------------------------------------------------------------------


def test_lineup_term_is_zero_for_the_usual_line_up_and_negative_without_a_scorer():
    data = league(20)
    boxes = boxes_of(data)
    term = LineupTerm()
    days: dict = {}
    for g in data.games:
        days.setdefault(g.day, []).append(g)
    for day in sorted(days)[:-1]:
        term.learn_day(days[day], boxes)
    g = days[sorted(days)[-1]][0]
    everyone = {t: [f"{t}{k}" for k in range(6)] for t in (g.home, g.away)}
    usual = term.term(g, lambda team: everyone[team])
    assert abs(usual) < 0.5
    without = term.term(g, lambda team: everyone[team][1:] if team == g.home else everyone[team])
    assert without < usual  # minutes go to players of the same made-up rate: little changes
    assert without > usual - 5.0


def test_back_to_back_counts_sides_that_played_the_day_before():
    data = league(4)
    b2b = back_to_back(data)
    # Every made-up team plays every night.
    assert b2b(data.games[0]) == 0.0
    assert b2b(data.games[-1]) == 2.0


# --- the walk-forward run -------------------------------------------------------------------


def test_run_totals_calibrates_to_the_closing_total():
    data = league(120)
    closing = closing_of(data)
    run = run_totals(data, closing, boxes_of(data), FAST)
    late = [f for f in run.forecasts if f.total is not None][-40:]
    assert len(late) == 40
    for f in late:
        assert abs(f.total - closing[f.game.espn_id].total) < 1.0


def test_run_totals_uses_nothing_from_the_game_day_or_later():
    data = league(60)
    closing = closing_of(data)
    target = data.games[90]
    before = {f.game.espn_id: f for f in run_totals(data, closing, boxes_of(data), FAST).forecasts}
    later = [g for g in data.games if g.day >= target.day]
    for g in later:
        data.possessions[g.espn_id] = 150.0
        closing[g.espn_id] = replace(closing[g.espn_id], total=400.0)
    after = {f.game.espn_id: f for f in run_totals(data, closing, boxes_of(data), FAST).forecasts}
    assert after[target.espn_id].features == before[target.espn_id].features
    assert after[target.espn_id].total == before[target.espn_id].total


def test_an_early_forecast_stands_where_the_model_stood_at_its_moment():
    data = league(60)
    closing = closing_of(data)
    boxes = boxes_of(data)
    target = data.games[90]
    moment = target.start - timedelta(hours=26)
    through = gate2.known_through(data)
    run = run_totals(data, closing, boxes, FAST, targets=[(target, moment)], known_through=through)
    (early,) = run.early
    assert early.game == target and early.moment == moment
    # The state two days before the game is not the state on its day.
    own = next(f for f in run.forecasts if f.game.espn_id == target.espn_id)
    assert early.features.b2b == own.features.b2b
    # Players listed out at the moment lower the line-up term.
    out = run_totals(
        data,
        closing,
        boxes,
        FAST,
        targets=[(target, moment)],
        known_through=through,
        absent=lambda g, team, m: {f"{team}0", f"{team}1", f"{team}2"} if team == g.home else set(),
    ).early[0]
    assert out.features.base == early.features.base
    assert out.features.lineup != early.features.lineup


# --- the gates -------------------------------------------------------------------------------


def over_price(line: float, centre: float) -> float:
    return 1.0 - NormalDist(centre, gatetotals.TOTAL_SD).cdf(line)


def totals_ladder(tip: datetime, centre: float, prices_from: datetime) -> Ladder:
    rungs = tuple(Rung(line, f"t{line}") for line in (226.5, 228.5, 230.5, 232.5))
    history = {}
    for rung in rungs:
        points, at = [], prices_from
        while at <= tip:
            points.append([at.timestamp(), over_price(rung.line, centre)])
            at += timedelta(minutes=10)
        history[rung.token] = points
    return Ladder("nba-bbb-aaa", "bbb", "aaa", tip, rungs, history, None)


def test_a_totals_ladder_is_read_with_the_totals_spread():
    tip = utc(2025, 12, 2, 0, 30)
    moment, line = gatetotals.first_total(totals_ladder(tip, 229.3, utc(2025, 12, 1, 20, 0)))
    assert moment == utc(2025, 12, 1, 21, 47)
    assert abs(line - 229.3) < 1e-9


def test_only_a_real_ladder_is_read():
    real = [(line, over_price(line, 229.3)) for line in (226.5, 228.5, 230.5, 232.5)]
    assert abs(gatetotals.read_total(real) - 229.3) < 1e-9
    # A newly listed ladder: the same price on every line, read as a total that
    # rises one for one with the line.
    assert gatetotals.read_total([(line, 0.50) for line in (226.5, 228.5, 230.5, 232.5)]) is None
    assert gatetotals.read_total([(line, 0.33) for line in (226.5, 228.5, 230.5, 232.5)]) is None
    assert gatetotals.read_total(real[:2]) is None  # too few lines
    close = [(line, over_price(line, 229.3)) for line in (228.5, 229.5, 230.5)]
    assert gatetotals.read_total(close) is None  # 2 points apart, not 3
    far = real[:2] + [(240.5, 0.10), (250.5, 0.02)]
    assert gatetotals.read_total(far) is None  # lines outside 0.30-0.70 do not count
    # Placeholders on the low lines and an offer on the next: the readings' fitted
    # slope is small, but the prices do not fall with the line, nor do the readings agree.
    mixed = [(211.5, 0.50), (213.5, 0.50), (215.5, 0.50), (217.5, 0.31)]
    assert gatetotals.read_total(mixed) is None
    tied = [(226.5, 0.62), (228.5, 0.55), (230.5, 0.55), (232.5, 0.40)]
    assert gatetotals.read_total(tied) is None  # two lines at one price
    lines = (222.5, 224.5, 226.5, 228.5, 230.5, 232.5)
    apart = [(line, over_price(line, 229.3)) for line in lines] + [(234.5, 0.30)]
    assert abs(gatetotals.read_total(apart[:-1]) - 229.3) < 1e-9
    assert gatetotals.read_total(apart) is None  # one line read 4 points away


def test_the_first_reading_waits_until_the_ladder_is_real():
    tip = utc(2025, 12, 2, 0, 30)
    ladder = totals_ladder(tip, 229.3, utc(2025, 12, 1, 12, 0))
    real_from = utc(2025, 12, 1, 21, 0)
    for rung in ladder.rungs:  # placeholder quotes until 21:00
        for point in ladder.history[rung.token]:
            if point[0] < real_from.timestamp():
                point[1] = 0.50
    moment, line = gatetotals.first_total(ladder)
    assert moment == utc(2025, 12, 1, 21, 47)
    assert abs(line - 229.3) < 1e-9


def test_absent_players_are_those_out_or_doubtful_on_the_report_known_then():
    data = league(3, first=utc(2025, 12, 2, 0, 30), season=2026)
    g = data.games[0]
    day = g.start.astimezone(EASTERN).date()
    made = utc(2025, 12, 1, 20, 30)
    entries = (
        Entry(
            day, "07:30 (ET)", g.away, g.home, g.home, "Doe, John", "Out", "Injury/Illness - Knee"
        ),
        Entry(
            day,
            "07:30 (ET)",
            g.away,
            g.home,
            g.home,
            "Roe, Rick",
            "Questionable",
            "Injury/Illness - Back",
        ),
        Entry(day, "07:30 (ET)", g.away, g.home, g.away, None, None, "NOT YET SUBMITTED"),
    )
    names = {(2026, g.home): {"p1": "John Doe", "p2": "Rick Roe"}}
    k = Knowledge(data, names, [Known(made, made, entries)])
    absent = gatetotals.absent_from(k)
    assert absent(g, g.home, made + timedelta(minutes=20)) == {"p1"}
    assert absent(g, g.away, made + timedelta(minutes=20)) == set()
    assert absent(g, g.home, made) == set()  # not known yet


def predicted(move: float, guess: float, day: int = 1) -> Predicted:
    g = game(day=day)
    return Predicted(
        Case(g, g.start - timedelta(hours=20), 220.0, 220.0 + guess, 220.0 + move, 0.0), guess
    )


def test_gate2_score_bets_from_the_threshold_and_counts_closing_line_value():
    rows = [
        predicted(3.0, 2.5, 1),
        predicted(-1.0, -2.0, 2),
        predicted(0.5, 0.4, 3),
        predicted(-2.0, -1.0, 4),
    ]
    s = gatetotals.gate2_score(rows)
    assert s.games == 4 and s.bets == 2
    assert abs(s.clv - (3.0 + 1.0) / 2) < 1e-9
    assert abs(s.bet_share - 0.5) < 1e-9


def test_gate2_needs_every_bar():
    ok = gatetotals.Gate2Score(games=400, correlation=0.36, bets=41, clv=2.1, clv_error=0.3)
    assert ok.passes
    assert not replace(ok, correlation=0.34).passes
    assert not replace(ok, bets=39).passes
    assert not replace(ok, clv=1.9).passes


def test_gate1_needs_the_closing_total_and_results_no_worse_than_the_first_version():
    ok = gatetotals.Gate1Score(
        games=400, rms_close=3.4, rms_result=18.0, v1_rms_result=18.1, v1_rms_close=3.6
    )
    assert ok.passes
    assert not replace(ok, rms_close=3.6).passes
    assert not replace(ok, rms_result=18.2).passes


def test_gate1_score_counts_only_the_window():
    data = league(120)
    closing = closing_of(data)
    run = run_totals(data, closing, boxes_of(data), FAST)
    v1 = {g.espn_id: (0.0, closing[g.espn_id].total + 2.0) for g in data.games}
    first, last = data.games[200].day, data.games[219].day
    s = gatetotals.gate1_score(run, closing, v1, first, last)
    assert s.games == len([g for g in data.games if first <= g.day <= last])
    assert s.rms_close < 1.0 and abs(s.v1_rms_close - 2.0) < 1e-9


def test_markdown_states_the_verdict():
    g1 = gatetotals.Gate1Score(400, 3.3, 18.0, 18.1, 3.6)
    g2 = gatetotals.Gate2Score(400, 0.30, 50, 2.5, 0.3)
    result = gatetotals.TotalsGates(
        date(2026, 12, 7), date(2027, 2, 6), g1, g2,
        {"unmatched": 0, "outside": 0, "no_close": 0, "unreadable": 0}, [], [], [], [],
    )  # fmt: skip
    text = gatetotals.markdown(result)
    assert "关卡 1 通过、关卡 2 没过" in text
    assert "开发期" in gatetotals.markdown(result, development=True)
    few = replace(result, gate1=replace(g1, games=120))
    assert "推迟判定" in gatetotals.markdown(few)


def test_features_row_order():
    assert list(Features(230.0, -1.0, 1.0, 2.0).row()) == [1.0, 230.0, -1.0, 1.0, 2.0]
    assert AVERAGE > 0 and POSSESSIONS > 0 and expected_points("aaa", "bbb")[0] > 0
    assert np.isfinite(gatetotals.THRESHOLD)
