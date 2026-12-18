import io
from datetime import date, datetime, timedelta, timezone

from leagues import add_provider, league, merge

from nbapoly import gate1
from nbapoly.cli import main
from nbapoly.gamemodel import Closing, GameRow, HistoryData, ModelSettings, Prediction


def season(year: int, days: int = 40, *, first_id: int) -> HistoryData:
    return league(days, season=year, first=datetime(year - 1, 10, 26, 0, 30, tzinfo=timezone.utc),
                  first_id=first_id, noise=10.0, seed=year)  # fmt: skip


def history() -> HistoryData:
    data = merge(*(season(year, first_id=year * 1000) for year in (2017, 2018, 2019, 2020, 2021)))
    add_provider(data, "teamrankings", spread_offset=0.5, total_offset=1.0, season=2017)
    add_provider(data, "teamrankings", spread_offset=0.5, total_offset=1.0, season=2018)
    add_provider(data, "teamrankings", spread_offset=2.0, total_offset=1.0, season=2019)
    add_provider(data, "teamrankings", spread_offset=0.0, total_offset=0.0, season=2021, every=2)
    return data


def test_the_audit_scores_only_later_seasons_whose_two_sources_agree():
    audit = {a.season: a for a in gate1.audit_lines(history())}
    assert sorted(audit) == [2017, 2018, 2019, 2020, 2021]
    assert [p.provider for p in audit[2018].providers] == ["numberfire", "teamrankings"]
    (gap,) = audit[2018].pairs
    assert abs(gap.spread_gap - 0.5) < 1e-9 and abs(gap.total_gap - 1.0) < 1e-9
    assert audit[2018].scored and audit[2018].conflicts == 0
    assert not audit[2017].scored and "不在评分范围" in audit[2017].reason  # the tuning season
    assert not audit[2019].scored and audit[2019].pairs[0].spread_gap == 2.0
    assert not audit[2020].scored and audit[2020].reason.startswith("只有 1 个来源")
    # a source on half the games does not count, so 2021 has one
    assert [p.provider for p in audit[2021].providers] == ["numberfire"] and not audit[2021].scored


def _set(data: HistoryData, game: GameRow, provider: str, spread: float, total: float) -> None:
    data.lines[game.espn_id][provider] = (spread, total, None, None)


def test_a_line_with_a_total_of_zero_is_a_hole_and_contradicting_lines_are_dropped():
    data = history()
    games = [g for g in data.games if g.season == 2018]
    hole, clash = games[3], games[4]
    _set(data, hole, "numberfire", 0.0, 0.0)
    spread, total = data.lines[clash.espn_id]["teamrankings"][:2]
    _set(data, clash, "numberfire", spread + 3.5, total)  # 3.5 apart: not both closing lines
    audit = {a.season: a for a in gate1.audit_lines(data)}
    assert audit[2018].providers[0].games == len(games) - 1  # the hole is not a line
    assert audit[2018].conflicts == 1 and audit[2018].scored
    closing = gate1.closing_lines(data, list(audit.values()))
    assert closing[hole.espn_id] == Closing(*data.lines[hole.espn_id]["teamrankings"][:2])
    assert clash.espn_id not in closing


def test_three_sources_must_agree_pair_by_pair_and_too_many_conflicts_fail_a_season():
    data = history()
    add_provider(data, "consensus", spread_offset=0.25, total_offset=0.5, season=2018)
    audit = {a.season: a for a in gate1.audit_lines(data)}
    assert [(g.first, g.second) for g in audit[2018].pairs] == [
        ("consensus", "numberfire"), ("consensus", "teamrankings"), ("numberfire", "teamrankings")
    ]  # fmt: skip
    assert audit[2018].scored and audit[2018].reason.startswith("3 个来源一致")

    games = [g for g in data.games if g.season == 2018]
    for game in games[: len(games) // 10]:  # a tenth of the season contradicts itself
        spread, total = data.lines[game.espn_id]["numberfire"][:2]
        _set(data, game, "consensus", spread, total + 7.0)
    audit = {a.season: a for a in gate1.audit_lines(data)}
    assert audit[2018].conflicts == len(games) // 10
    assert not audit[2018].scored and "超过 5%" in audit[2018].reason


def test_closing_lines_average_the_audited_sources_and_take_draftkings_from_2025_26():
    data = history()
    audit = gate1.audit_lines(data)
    later = league(5, season=2026, first=datetime(2025, 11, 1, 0, 30, tzinfo=timezone.utc),
                   first_id=9000, provider="DraftKings")  # fmt: skip
    add_provider(later, "numberfire", spread_offset=3.0, total_offset=3.0)
    data = merge(data, later)
    closing = gate1.closing_lines(data, audit)

    game = next(g for g in data.games if g.season == 2018)
    numberfire = data.lines[game.espn_id]["numberfire"]
    assert closing[game.espn_id] == Closing(numberfire[0] + 0.25, numberfire[1] + 0.5)
    game = next(g for g in data.games if g.season == 2026)
    assert closing[game.espn_id] == Closing(*data.lines[game.espn_id]["DraftKings"][:2])


def test_scored_games_skip_each_seasons_first_sixty_and_anything_after_the_last_day():
    data = history()
    late = league(80, season=2027, first=datetime(2026, 11, 1, 0, 30, tzinfo=timezone.utc),
                  first_id=8000, provider="DraftKings")  # fmt: skip
    data = merge(data, late)
    audit = gate1.audit_lines(data)
    closing = gate1.closing_lines(data, audit)
    scored = gate1.scored_games(data, audit, closing)
    seasons = {g.season for g in scored}
    assert seasons == {2018, 2027}
    in_2018 = [g for g in data.games if g.season == 2018]
    assert [g.espn_id for g in scored if g.season == 2018] == [g.espn_id for g in in_2018[60:]]
    assert max(g.day for g in scored) == gate1.LAST_DAY
    assert any(g.day > gate1.LAST_DAY for g in data.games)


def _game(espn_id: str, home: int, away: int) -> GameRow:
    start = datetime(2018, 1, 1, tzinfo=timezone.utc) + timedelta(hours=int(espn_id))
    return GameRow(espn_id, 2018, 2, start, "aaa", "bbb", False, home, away, home, away, 4)


def test_scores_and_verdicts():
    games = [_game("1", 110, 100), _game("2", 100, 104)]
    closing = {"1": Closing(-6.0, 212.0), "2": Closing(2.0, 206.0)}
    predictions = {
        "1": Prediction(games[0], 109.0, 101.0, 0.0, 0.0),  # margin 8, total 210
        "2": Prediction(games[1], 103.0, 103.0, 0.0, 0.0),  # margin 0, total 206
    }
    v1 = {"1": (0.0, 200.0), "2": (0.0, 200.0)}
    result = gate1.score(games, predictions, closing, v1)
    assert result.games == 2
    assert abs(result.margin_to_line - 2.0) < 1e-9  # misses of 2 and 2
    assert abs(result.total_to_line - (2.0**2 / 2) ** 0.5) < 1e-9  # misses of 2 and 0
    assert abs(result.margin_to_result - ((2.0**2 + 4.0**2) / 2) ** 0.5) < 1e-9
    assert abs(result.v1_margin_to_result - ((10.0**2 + 4.0**2) / 2) ** 0.5) < 1e-9
    assert gate1.passes(result) == (True, True)
    worse = gate1.score(games, predictions, closing, {"1": (10.0, 210.0), "2": (-4.0, 204.0)})
    assert gate1.passes(worse) == (False, False)


def test_tuning_looks_at_2016_17_only_and_ranks_every_candidate():
    data = merge(season(2016, first_id=16000), season(2017, 80, first_id=17000),
                 season(2018, first_id=18000))  # fmt: skip
    closing = gate1.closing_lines(data, gate1.audit_lines(data))
    seen = []
    trials = gate1.tune(
        data,
        closing,
        ModelSettings(min_fit_games=40),
        {"player_half_life": (20.0, 80.0), "ridge": (10.0, 1000.0)},
        progress=lambda trial, done, count: seen.append((done, count)),
    )
    assert seen == [(1, 4), (2, 4), (3, 4), (4, 4)]
    assert len(trials) == 4
    assert [t.objective for t in trials] == sorted(t.objective for t in trials)
    assert {(t.settings.player_half_life, t.settings.ridge) for t in trials} == {
        (20.0, 10.0), (20.0, 1000.0), (80.0, 10.0), (80.0, 1000.0)
    }  # fmt: skip


def test_the_audit_command_reads_the_history_database(tmp_path):
    from samples import espn_event
    from test_historydb import summary

    from nbapoly.history import summary_path, write_gzip_json
    from nbapoly.historydb import load

    raw = tmp_path / "raw"
    event = espn_event("401", "2026-11-03T00:00Z", 13, 25, away_periods=[25, 25, 25, 25],
                       home_periods=[30, 20, 30, 21], status="STATUS_FINAL")  # fmt: skip
    write_gzip_json(raw / "2027" / "games.json.gz", {"season": 2027, "events": [event]})
    write_gzip_json(summary_path(raw, 2027, "401"), summary())
    db = tmp_path / "history.sqlite"
    load(raw, db, [2027])

    data = HistoryData.load(db)
    assert [g.espn_id for g in data.games] == ["401"]
    assert {athlete for _, athlete, _ in data.players["401"]} == {"1", "3"}
    assert abs(data.possessions["401"] - (85 - 10 + 13 + 0.44 * 22)) < 1e-9
    assert data.lines["401"]["DraftKings"] == (-8.5, 227.5, -7.5, 224.5)
    assert data.games[0].day == date(2026, 11, 2)

    out = io.StringIO()
    assert main(["gate1", "audit", "--db", str(db)], out=out) == 0
    assert "## 盘口核对" in out.getvalue() and "1 场比赛" in out.getvalue()


def test_the_seasons_the_first_rule_would_have_scored_are_kept_for_comparison():
    data = history()
    assert gate1.original_rule_seasons(data) == {2018}
    _set(data, [g for g in data.games if g.season == 2018][5], "numberfire", 0.0, 0.0)
    assert gate1.original_rule_seasons(data) == set()  # one hole sinks a season there


def test_evaluation_scores_the_audited_seasons_against_the_line_and_the_first_version():
    data = merge(season(2017, 80, first_id=17000), season(2018, 80, first_id=18000))
    add_provider(data, "teamrankings", spread_offset=0.5, total_offset=0.5)
    audit = gate1.audit_lines(data)
    closing = gate1.closing_lines(data, audit)
    v1 = gate1.v1_forecasts(data, {})
    result = gate1.evaluate(data, closing, audit, ModelSettings(min_fit_games=40), v1)
    assert list(result.seasons) == [2018]
    assert result.overall.games == 160 - 60
    assert result.original_seasons == (2018,) and result.original == result.overall
    report = gate1.evaluation_markdown(result) + gate1.verdict_markdown(result)
    assert "2017-18" in report and "对照：按原规则（2017-18）" in report


def test_games_without_a_box_score_are_not_scored():
    data = history()
    game = [g for g in data.games if g.season == 2018][70]
    data.players[game.espn_id] = [
        (team, athlete, stats * 0.0) for team, athlete, stats in data.players[game.espn_id]
    ]
    audit = gate1.audit_lines(data)
    scored = gate1.scored_games(data, audit, gate1.closing_lines(data, audit))
    assert game.espn_id not in {g.espn_id for g in scored}
    assert len([g for g in scored if g.season == 2018]) == 40 * 2 - 60 - 1
