"""The new algorithm for spreads: cleaned scores, team form, and its rule beside the old one."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from test_cli import NOW, rockets_win_by, run_with, scan_inputs
from test_ownmodel import stub_player_model
from test_playermodel import FIRST, history
from test_recentform import filler

from nbapoly import Store, ownmodel, recentform, take_snapshot
from nbapoly import spreadform as form
from nbapoly.historydb import PLAY_FIELDS, HistoryDB, pack_plays
from nbapoly.ownmodel import SPREAD_RULE
from nbapoly.playermodel import BOX_STATS, Ratings

MADE, TRIED = BOX_STATS.index("fg3m"), BOX_STATS.index("fg3a")


# ---------------------------------------------------------------- cleaned scores
def play(period: int, clock: float, who: str, scoring: bool, worth=3, text="three point jumper"):
    row = dict.fromkeys(PLAY_FIELDS)
    row |= {"period": period, "clock": clock, "scoring": scoring, "shooting": True}
    row |= {"attempted": worth, "athletes": [who], "text": text}
    return [row[name] for name in PLAY_FIELDS]


def plays_file(path, by_game=None):
    with HistoryDB(path) as store, store.db as db:
        for game, plays in (by_game or {}).items():
            db.execute("INSERT INTO plays VALUES (?, ?, ?)", (game, len(plays), pack_plays(plays)))
    return path


def shooting_history(games: int = 3):
    """Every player of ``history`` takes ten threes a game: a1 makes five, the others three."""
    data = history(games)
    data.box_stats[:, TRIED] = 10.0
    data.box_stats[:, MADE] = 3.0
    data.box_stats[data.box_player == data.player_index["a1"], MADE] = 5.0
    return data


def test_a_shooter_is_expected_to_do_as_before_the_game():
    data = shooting_history()
    league = data.box_stats[:, MADE].sum() / data.box_stats[:, TRIED].sum()  # no season before
    rates = form._shooters_rates(data)
    a1 = data.box_player == data.player_index["a1"]
    prior = form.SHOOTER_PRIOR
    want = [(prior * league + 5 * g) / (prior + 10 * g) for g in range(3)]
    assert rates[a1] == pytest.approx(want)
    # The league's rate of the season before, once there is one.
    data.games[1:] = [replace(game, season=2026) for game in data.games[1:]]
    first = data.box_stats[data.box_game == 0]
    league = first[:, MADE].sum() / first[:, TRIED].sum()
    want = [(prior * league + 5 * g) / (prior + 10 * g) for g in range(3)]
    assert form._shooters_rates(data)[a1] == pytest.approx(want)


def test_luck_on_threes_is_put_on_the_stint_it_fell_in(tmp_path):
    data = shooting_history()  # stints of 12 minutes; a at home in games 0 and 2
    rates = form._shooters_rates(data)
    rate = {
        (int(g), data.players[int(p)]): r for g, p, r in zip(data.box_game, data.box_player, rates)
    }
    plays = plays_file(
        tmp_path / "history.sqlite",
        {
            "g0": [
                play(2, 300, "a1", True),  # the home side's, in the second stint
                play(2, 200, "b0", False),  # the away side's miss helps the home side
                play(1, 0, "a2", True),  # at the horn: the stint that ends there
                play(4, 100, "a1", True, worth=1, text="free throw 1 of 1"),
                play(4, 90, "a1", True, worth=2, text="driving layup"),
                play(3, 90, "a1", False, worth=None, text="misses 26-foot three point jumper"),
                play(3, 80, "nobody", True),
            ],
            "g1": [play(1, 600, "a1", True)],  # now on the away side
        },
    )
    luck = form.three_point_luck(data, plays, FIRST)
    game0 = {
        0: 3 * (1 - rate[0, "a2"]),
        1: 3 * (1 - rate[0, "a1"]) + 3 * rate[0, "b0"],
        2: -3 * rate[0, "a1"],
        3: 0.0,
    }
    assert luck[:4] == pytest.approx(list(game0.values()))
    assert luck[4:8] == pytest.approx([-3 * (1 - rate[1, "a1"]), 0, 0, 0])
    assert not luck[8:].any()  # no play-by-play
    # Not read for games before the moment, nor where the stints do not cover the game.
    late = form.three_point_luck(data, plays, FIRST + timedelta(days=1))
    assert not late[:4].any() and late[4] == luck[4]
    data.stint_seconds[1] = 300.0
    assert not form.three_point_luck(data, plays, FIRST)[:4].any()


def test_a_score_is_cleaned_of_luck_and_of_what_the_lead_does(tmp_path):
    data = shooting_history(1)
    data.stint_margin = np.array([12.0, -4.0, 40.0, 1.0])
    plays = plays_file(tmp_path / "history.sqlite", {"g0": [play(2, 300, "a1", True)]})
    luck = form.LUCK * form.three_point_luck(data, plays, FIRST)
    cleaned = form.clean(data, plays, FIRST)
    assert luck[1] > 0 and cleaned.margins == pytest.approx(data.stint_margin - luck)
    # The lead at the start of each stint in tens, 30 at most; and the time left, 24 at most.
    assert cleaned.controls[:, 0] == pytest.approx([0.0, 1.2, 0.8, 3.0])
    assert cleaned.controls[:, 1] == pytest.approx([0.0, 1.2, 0.8, 1.5])
    pull = 0.25 * (form.PULL[0] * (1.2 + 0.8 + 3.0) + form.PULL[1] * (1.2 + 0.8 + 1.5))
    assert cleaned.noise == pytest.approx([pull + luck.sum()])  # 25 possessions a stint


# --------------------------------------------------------------------- the margin
def ratings(**rating: float) -> Ratings:
    return Ratings(NOW, rating, {}, {}, home_edge=2.0, pace=100.0, unknown=-2.0)


def side(minutes: dict[str, float]) -> SimpleNamespace:
    return SimpleNamespace(
        players=[SimpleNamespace(athlete=a, minutes=m) for a, m in minutes.items()]
    )


def view(home: str = "hou", neutral: bool = False, b2b: float = 0.0) -> SimpleNamespace:
    return SimpleNamespace(
        game=SimpleNamespace(home=home, away="phx", neutral=neutral), b2b=b2b,
        home=side({f"h{i}": 48.0 for i in range(5)}), away=side({f"p{i}": 48.0 for i in range(5)}),
    )  # fmt: skip


def test_form_is_the_seasons_misses_a_game_started_from_none():
    day = NOW - timedelta(days=9)
    misses = (
        form.Miss(day, 2027, "hou", "phx", 6.0),
        form.Miss(day, 2027, "bos", "hou", -4.0),
        form.Miss(day, 2027, "bos", "nyk", 50.0),
    )
    found = form.Margins(ratings(), misses)
    assert found.form("hou") == pytest.approx((6.0 + 4.0) / (2 + form.FORM_PRIOR))
    assert found.form("phx") == pytest.approx(-6.0 / (1 + form.FORM_PRIOR))
    assert found.form("lal") == 0.0


def test_the_margin_adds_strength_rest_highland_and_form():
    rated = ratings(**{f"h{i}": 1.0 for i in range(5)}, **{f"p{i}": 0.0 for i in range(5)})
    found = form.Margins(rated, ())
    level = form.SCALE * (5.0 + 2.0)
    assert found.margin(view()) == pytest.approx(level)
    assert found.margin(view(b2b=-1.0)) == pytest.approx(level - form.REST)
    assert found.margin(view(home="den")) == pytest.approx(level + form.HIGHLAND)
    assert found.margin(view(home="den", neutral=True)) == pytest.approx(form.SCALE * 5.0)
    better = replace(found, misses=(form.Miss(NOW, 2027, "hou", "nyk", 41.0),))
    assert better.margin(view()) == pytest.approx(level + form.FORM)
    assert better.margin(view(home="nyk")) == pytest.approx(level - form.FORM)


# --------------------------------------------------- what finished games were expected to be
def finished_history(games: int):
    """``history`` with final scores (the star's team by 8 at home, by 2 away), its first ten
    games a season earlier."""
    data = history(games)
    data.games = [
        replace(
            game, season=2024 if g < 10 else 2025, home_score=110,
            away_score=102 if g % 2 == 0 else 112,
        )
        for g, game in enumerate(data.games)
    ]  # fmt: skip
    return data


def count_fits(monkeypatch) -> list[datetime]:
    fits: list[datetime] = []
    inner = form.fit_ratings

    def fit(data, at, settings, **options):
        assert settings == form.SETTINGS and set(options) == {"margins", "controls"}
        fits.append(at)
        return inner(data, at, settings, **options)

    monkeypatch.setattr(form, "fit_ratings", fit)
    return fits


def test_finished_games_are_measured_from_ratings_fitted_before_them(tmp_path, monkeypatch):
    data, fits = finished_history(50), count_fits(monkeypatch)
    plays = plays_file(tmp_path / "history.sqlite")
    context, kept = SimpleNamespace(history=data), {}
    now = data.games[-1].start + timedelta(hours=2)  # the last game is still on
    found = form.fitted(context, plays, now, 2025, kept)
    assert len(found.misses) == len(kept) == 39
    noise = form.clean(data, plays, FIRST).noise
    for index, miss in enumerate(found.misses, start=10):
        game = data.games[index]
        assert (miss.start, miss.season, miss.home, miss.away) == (
            game.start, 2025, game.home, game.away
        )  # fmt: skip
        assert miss.points == pytest.approx(game.margin - noise[index] - kept[game.espn_id])
    *before, last = fits
    assert last == now == found.ratings.as_of
    for game in data.games[10:49]:
        at = max(fit for fit in before if fit < game.start)
        assert game.start - at < timedelta(days=form.FIT_DAYS + 1)

    # What was worked out before is taken as it is: one fit, for the games to come.
    fits.clear()
    again = form.fitted(context, plays, now, 2025, dict.fromkeys(kept, 1.0))
    assert fits == [now]
    assert again.misses[0].points == pytest.approx(data.games[10].margin - noise[10] - 1.0)
    # The next season has no finished game yet.
    assert form.fitted(context, plays, now, 2026, {}).misses == ()


def test_a_game_without_a_box_score_measures_nothing(tmp_path):
    data = finished_history(14)
    data.box_team = ["aaa" if g == 11 else team for g, team in zip(data.box_game, data.box_team)]
    kept: dict[str, float] = {}
    plays = plays_file(tmp_path / "history.sqlite")
    now = FIRST + timedelta(days=30)
    found = form.fitted(SimpleNamespace(history=data), plays, now, 2025, kept)
    assert set(kept) == {"g10", "g12", "g13"} and len(found.misses) == 3


# ----------------------------------------------------------------------- the scan
def stub(monkeypatch, margin) -> list[dict[str, float]]:
    """The model of ``test_ownmodel``; ``margin`` is what the new algorithm gives the Rockets."""
    import nbapoly.cli as cli

    stub_player_model(monkeypatch)
    inner = cli._player_model

    def run(*args, **options):
        out = inner(*args, **options)
        for game, seen in out.views.values():
            seen.game = SimpleNamespace(
                start=seen.game.start, home=game.home, away=game.away, season=2027, season_type=2
            )
        return out

    monkeypatch.setattr(cli, "_player_model", run)
    given: list[dict[str, float]] = []

    def fitted(context, plays, moment, season, kept):
        assert season == 2027 and moment.tzinfo is not None
        given.append(dict(kept))
        kept["401"] = 4.5
        return SimpleNamespace(margin=lambda seen: margin)

    monkeypatch.setattr(form, "fitted", fitted)
    return given


def test_the_new_rule_records_beside_the_old_one(tmp_path, monkeypatch):
    db = tmp_path / "nbapoly.sqlite"
    given = stub(monkeypatch, -4.0)  # the old model has the Rockets by 9.6, as Polymarket does
    source, espn = scan_inputs()
    argv = ["scan", "--db", str(db), "--own", "--tz", "Asia/Shanghai"]
    status, text = run_with(argv, source, espn)
    assert status == 0
    section = text.split(form.HEADING, 1)[1].split("\n## ", 1)[0]
    assert "| 太阳 @ 火箭 | +9.5 | +9.6 | -4.0 | +7.5 | Suns +" in section
    assert section.count("| 不买 |") == 1  # the old rule, which sees no gap
    assert "自建模型 1 笔；让分新算法 1 笔。" in text  # the old rules' total, and the new spread
    with Store(db) as store:
        (old,) = store.totals_b_calls(SPREAD_RULE).values()
        (new,) = store.totals_b_calls(form.RULE).values()
        assert store.own_expected(form.VERSION) == {"401": 4.5}
    assert old["model"] == pytest.approx(9.6) and old["token_id"] is None
    assert new["model"] == -4.0 and new["label"].startswith("Suns +")
    assert new["polymarket"] == pytest.approx(old["polymarket"], abs=1e-9)

    _, later = run_with(argv, source, espn, now=NOW + timedelta(hours=3))
    assert "之前已记录 1 场" in later.split(form.HEADING, 1)[1].split("\n## ", 1)[0]
    assert given == [{}]  # a game that is on record is not worked out again
    rockets_win_by(db, 1)
    status, reviewed = run_with(["review", "--db", str(db)])
    assert status == 0 and form.REVIEW_HEADING in reviewed
    status, ledger = run_with(["ledger", "--db", str(db)])
    assert status == 0 and "自建模型·让分（新算法）" in ledger


def test_the_comparison_waits_for_the_first_registered_check(tmp_path, monkeypatch):
    db = tmp_path / "nbapoly.sqlite"
    stub(monkeypatch, -4.0)
    monkeypatch.setattr(recentform, "misses", lambda *_: filler(points=-9.0))
    argv = ["own", "test", "--db", str(db)]
    run_with(["scan", "--db", str(db), "--own"], *scan_inputs())
    rockets_win_by(db, 9)
    _, early = run_with(argv, now=datetime(2027, 2, 8, 7, 59, tzinfo=timezone.utc))
    section = early.split(form.CHECK_HEADING, 1)[1].split("\n## ", 1)[0]
    assert section.strip().startswith("2027-02-08 之前不算") and "|" not in section
    _, then = run_with(argv, now=datetime(2027, 2, 8, 8, 0, tzinfo=timezone.utc))
    section = then.split(form.CHECK_HEADING, 1)[1].split("\n## ", 1)[0]
    assert "两条规则在同一次扫描里都记了的 1 场" in section
    # The totals' comparison stays the last section, as its registration says.
    last = then.rindex("\n## ") + 1
    assert then[last:].startswith(recentform.COMPARISON_HEADING)


def test_trouble_with_the_new_margin_leaves_the_registered_rule_alone(tmp_path, monkeypatch):
    db = tmp_path / "nbapoly.sqlite"
    stub(monkeypatch, -4.0)

    def broken(*_):
        raise ValueError("boom")

    with monkeypatch.context() as patched:
        patched.setattr(form, "fitted", broken)
        status, text = run_with(["scan", "--db", str(db), "--own"], *scan_inputs())
    assert status == 0 and "这次没记：ValueError: boom" in text.split(form.HEADING, 1)[1]
    with Store(db) as store:
        assert len(store.totals_b_calls(SPREAD_RULE)) == 1 and not store.totals_b_calls(form.RULE)
        assert form.check_markdown(store, NOW) is None
    # Recorded by the next scan: the two did not see the same line, and compare nothing.
    later = NOW + timedelta(hours=1)
    run_with(["scan", "--db", str(db), "--own"], *scan_inputs(), now=later)
    with Store(db) as store:
        assert len(store.totals_b_calls(form.RULE)) == 1
    opened = datetime(2027, 2, 9, tzinfo=timezone.utc)
    _, checked = run_with(["own", "test", "--db", str(db)], now=opened)
    assert "都记了的 0 场" in checked.split(form.CHECK_HEADING, 1)[1]


def test_at_the_same_fair_value_it_buys_what_the_old_rule_buys():
    """A gap of 16 at 15% is one of 24 at 10%: the same fair margin, prices and pick."""
    snap = take_snapshot(scan_inputs()[0], now=NOW)
    games = [market.game for market in snap.markets if market.kind == "spread"]
    slug = games[0].slug
    own = ownmodel.scan_own(snap, {slug: ownmodel.Own(-14.5, 221.5, 1.0)}, 1000.0)
    (scanned,) = own.games
    polymarket = scanned.own.polymarket_margin
    margin = polymarket + (-14.5 - polymarket) * ownmodel.W_MARGIN / form.SHARE
    ((call,), waiting) = form.make_calls(own, snap, {slug: margin}, (), bankroll=1000.0)
    assert waiting == 0 and call.plain == -14.5
    assert call.call.fair == pytest.approx(scanned.own.fair_margin)
    assert call.call.polymarket == pytest.approx(polymarket)
    assert call.plain_bet is not None and call.call.bet.quote == call.plain_bet.quote
    assert call.call.bet.final_prob == pytest.approx(call.plain_bet.final_prob, abs=1e-9)
    # On record already, or not worked out: no call; the second waits for a later scan.
    assert form.make_calls(own, snap, {slug: margin}, {slug}, bankroll=1000.0) == ([], 0)
    assert form.make_calls(own, snap, {}, (), bankroll=1000.0) == ([], 1)
