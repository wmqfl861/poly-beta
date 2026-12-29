"""The own total corrected for its recent misses: the arithmetic, and its rule beside the old one."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from test_cli import NOW, rockets_win_by, run_with, scan_inputs
from test_ownmodel import stub_player_model

import nbapoly.cli as cli
from nbapoly import Store
from nbapoly import recentform as form
from nbapoly.ownmodel import TOTAL_RULE, Own
from nbapoly.recentform import Miss, corrected, misses, shift

DAY = date(2026, 12, 6)
OTHERS = [f"t{i:02d}" for i in range(28)]


def filler(count: int = 300, points: float = 0.0, season: int = 2027) -> list[Miss]:
    """Games of other teams, ten a day on the thirty days before, all missed by the same."""
    return [
        Miss(
            DAY - timedelta(days=30 - i // 10), season,
            OTHERS[2 * (i % 14)], OTHERS[2 * (i % 14) + 1], points,
        )
        for i in range(count)
    ]  # fmt: skip


def test_a_teams_recent_miss_counts_the_latest_most_and_starts_from_none():
    own = [Miss(DAY - timedelta(days=d), 2027, "hou", "t00", p) for d, p in ((20, 6.0), (18, 12.0))]
    f = 0.5 ** (1 / form.HALF_LIFE)
    recent = (6 * f + 12) / (f + 1 + form.TEAM_PRIOR)
    want = form.TEAM_SHARE * recent  # the league's last two weeks missed by nothing
    assert shift(filler() + own, "hou", "xyz", DAY, 2027) == pytest.approx(want)
    assert shift(filler() + own, "xyz", "hou", DAY, 2027) == pytest.approx(want)


def test_the_leagues_two_weeks_count_for_everyone():
    found = filler(points=5.0)
    lately = [m for m in found if (DAY - m.day).days <= 14]
    league = 5.0 * len(lately) / (len(lately) + form.LEAGUE_PRIOR)
    assert shift(found, "abc", "xyz", DAY, 2027) == pytest.approx(form.LEAGUE_SHARE * league)


def test_only_this_season_and_earlier_days():
    base = shift(filler(), "hou", "phx", DAY, 2027)
    last_year = Miss(DAY - timedelta(days=40), 2026, "hou", "t00", 30.0)
    today = Miss(DAY, 2027, "hou", "t00", 30.0)
    assert shift([*filler(), last_year, today], "hou", "phx", DAY, 2027) == pytest.approx(base)


def test_no_correction_before_enough_games_or_outside_the_regular_season():
    assert shift(filler(form.MIN_GAMES - 1), "hou", "phx", DAY, 2027) is None
    assert shift(filler(form.MIN_GAMES), "hou", "phx", DAY, 2027) is not None
    tip = datetime(2026, 12, 7, 1, tzinfo=timezone.utc)
    game = SimpleNamespace(home="hou", away="phx", start=tip, season=2027, season_type=2)
    own = Own(3.0, 230.0, 1.1)
    better = corrected(own, filler(points=5.0), game)
    assert (better.margin, better.overtime) == (3.0, 1.1) and better.total > 231
    assert "200" in corrected(own, [], game)
    game.season_type = 3
    assert corrected(own, filler(), game) == "只用于常规赛"


# ------------------------------------------------------------------- the misses
class Context:
    """A history of equal games, and ratings that remember when they were fitted."""

    def __init__(self, games: int = 8) -> None:
        start = datetime(2026, 11, 30, 0, 30, tzinfo=timezone.utc)
        listed = [
            SimpleNamespace(
                espn_id=str(i), start=start + timedelta(days=i), season=2027, season_type=2,
                home="hou", away="phx", neutral=False, home_score=120, away_score=110,
            )
            for i in range(games)
        ]  # fmt: skip
        rows = [(g, p) for g in range(games) for p in range(10)]
        self.history = SimpleNamespace(
            games=listed,
            players=[f"p{i}" for i in range(10)],
            box_game=np.array([g for g, _ in rows]),
            box_player=np.array([p for _, p in rows]),
            box_team=["hou" if p < 5 else "phx" for _, p in rows],
            box_minutes=np.full(len(rows), 48.0),
        )
        self.fitted: list[datetime] = []

    def scoring(self, moment: datetime):
        self.fitted.append(moment)
        return SimpleNamespace(
            level=110.0, home_edge=1.0, away_edge=-0.5, overtime=1.5,
            offence_of=lambda p: 1.0, defence_of=lambda p: 0.0,
        )  # fmt: skip


def test_a_miss_is_the_result_less_what_the_minutes_played_should_have_scored():
    context, kept = Context(), {}
    now = context.history.games[-1].start + timedelta(hours=2)  # the last game is still on
    found = misses(context, now, kept)
    assert len(found) == len(kept) == 7
    expected = 2 * 110 + 1.0 - 0.5 + 10 + 1.5
    assert kept["0"] == pytest.approx(expected)
    assert found[0] == Miss(date(2026, 11, 29), 2027, "hou", "phx", pytest.approx(230 - expected))
    # Measured from ratings fitted before the game, at most three days and some hours before.
    for game, fitted in zip(context.history.games, context.fitted):
        assert timedelta(0) < game.start - fitted < timedelta(days=form.FIT_DAYS + 1)
        assert fitted.toordinal() % form.FIT_DAYS == 0 and fitted.hour == 12


def test_what_was_worked_out_is_not_worked_out_again():
    context = Context()
    now = context.history.games[-1].start + timedelta(hours=4)
    kept = {str(i): 200.0 for i in range(7)}
    found = misses(context, now, kept)
    assert len(context.fitted) == 1 and [m.points for m in found[:7]] == [30.0] * 7


def test_games_without_a_box_score_or_long_ago_are_left_out():
    context = Context()
    context.history.box_team = ["hou"] * len(context.history.box_team)
    assert misses(context, NOW + timedelta(days=30), {}) == []
    assert misses(Context(), NOW + timedelta(days=90), {}) == []


# --------------------------------------------------------------------- the scan
def stub(monkeypatch, found) -> None:
    """The model of ``test_ownmodel``, with the game's season on its views."""
    stub_player_model(monkeypatch)
    inner = cli._player_model

    def run(*args, **options):
        out = inner(*args, **options)
        for game, view in out.views.values():
            view.game = SimpleNamespace(
                start=view.game.start, home=game.home, away=game.away, season=2027, season_type=2
            )
        return out

    monkeypatch.setattr(cli, "_player_model", run)

    def known(context, moment, kept):
        kept["401"] = 221.5
        return found

    monkeypatch.setattr(form, "misses", known)


def test_the_new_rule_records_beside_the_old_one(tmp_path, monkeypatch):
    db = tmp_path / "nbapoly.sqlite"
    # The league scored 9 points a game fewer than the model expected, lately.
    stub(monkeypatch, filler(points=-9.0))
    source, espn = scan_inputs()
    argv = ["scan", "--db", str(db), "--own", "--tz", "Asia/Shanghai"]
    status, text = run_with(argv, source, espn)
    assert status == 0
    section = text.split(form.HEADING, 1)[1].split("\n## ", 1)[0]
    assert "| 太阳 @ 火箭 |" in section
    with Store(db) as store:
        (old,) = store.totals_b_calls(TOTAL_RULE).values()
        (new,) = store.totals_b_calls(form.RULE).values()
        assert store.own_expected(form.VERSION) == {"401": 221.5} and not store.own_expected("x")
    assert old["model"] == pytest.approx(235.6)  # the registered rule is as it was
    moved = shift(filler(points=-9.0), "hou", "phx", DAY, 2027)
    assert moved < -1.5 and new["model"] == pytest.approx(235.6 + moved)
    assert new["polymarket"] == pytest.approx(old["polymarket"], abs=0.1)
    assert f"| {new['polymarket'] + 0.3 * (new['model'] - new['polymarket']):.1f} |" in section
    bought = f"| {new['label']} | {new['best_ask']:.2f} | {new['fair']:.3f} | {new['stake']:.2f} |"
    assert new["token_id"] and bought in section

    _, later = run_with(argv, source, espn, now=NOW + timedelta(hours=3))
    assert "之前已记录 1 场" in later.split(form.HEADING, 1)[1]
    rockets_win_by(db, 9)
    status, reviewed = run_with(["review", "--db", str(db)])
    assert status == 0 and form.REVIEW_HEADING in reviewed
    status, checked = run_with(["own", "test", "--db", str(db)])
    assert status == 0 and "两条规则在同一次扫描里都记了的 1 场" in checked
    status, ledger = run_with(["ledger", "--db", str(db)])
    assert status == 0 and "加近期状态" in ledger


def test_trouble_with_the_correction_leaves_the_registered_rule_alone(tmp_path, monkeypatch):
    db = tmp_path / "nbapoly.sqlite"
    stub(monkeypatch, [])
    argv = ["scan", "--db", str(db), "--own"]
    status, text = run_with(argv, *scan_inputs())
    assert status == 0 and "这次没记：最近 60 天打完的比赛不到 200 场" in text

    def broken(*_):
        raise ValueError("boom")

    monkeypatch.setattr(form, "misses", broken)
    status, text = run_with(["scan", "--db", str(tmp_path / "b.sqlite"), "--own"], *scan_inputs())
    assert status == 0 and "这次没记：ValueError: boom" in text
    with Store(tmp_path / "b.sqlite") as store:
        assert len(store.totals_b_calls(TOTAL_RULE)) == 1 and not store.totals_b_calls(form.RULE)
    # Recorded by the next scan, at another line: that game compares nothing.
    monkeypatch.setattr(form, "misses", lambda *_: filler(points=-9.0))
    argv = ["scan", "--db", str(tmp_path / "b.sqlite"), "--own"]
    run_with(argv, *scan_inputs(), now=NOW + timedelta(hours=1))
    with Store(tmp_path / "b.sqlite") as store:
        assert len(store.totals_b_calls(form.RULE)) == 1
    _, checked = run_with(["own", "test", "--db", str(tmp_path / "b.sqlite")])
    assert "两条规则在同一次扫描里都记了的 0 场" in checked
