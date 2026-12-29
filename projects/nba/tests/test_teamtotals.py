"""The three models' paper rules on each side's points: what they price, record, show and settle."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from fakes import FakeSource
from ladder import ladder
from test_cli import NOW, rockets_win_by, run_with, scan_inputs
from test_combined import row
from test_ownmodel import OVERTIME, PM_MARGIN, pm_total
from test_recentform import filler
from test_scan import ANCHOR, GAME, SPREADS, T0, TIP, TOTALS, snapshot_of
from test_spreadform import stub as stub_new_margin

from nbapoly import (
    Level,
    OrderBook,
    Store,
    combined,
    ledger,
    ownmodel,
    playertotals,
    simulate,
    teamtotals,
)
from nbapoly import recentform as form
from nbapoly import spreadform
from nbapoly.ownmodel import SPREAD_RULE, TOTAL_RULE, W_MARGIN, W_TOTAL, Own, scan_own
from nbapoly.teamtotals import FORM, MODELS, OWN, PLAYERS, RULES, by_new, make_calls, points

BEIJING = ZoneInfo("Asia/Shanghai")
SIMULATIONS = 100_000
#: Around Polymarket's 116 points or so for the Rockets and 106 for the Suns.
TEAM_TOTALS = tuple(
    (team, line)
    for team, middle in (("hou", 115.5), ("phx", 105.5))
    for line in (middle - 14, middle - 4, middle - 2, middle, middle + 2, middle + 4)
)


def game_scan(margin_gap=0.0, total_gap=0.0, *, team_totals=TEAM_TOTALS, **options):
    """Suns at Rockets with our model so many points of margin and of total above Polymarket."""
    markets, books = ladder(
        "phx", "hou", "2026-12-06", TIP, mu_home=ANCHOR.mu_home, mu_away=ANCHOR.mu_away,
        home_spreads=SPREADS, totals=TOTALS, team_totals=team_totals, **options,
    )  # fmt: skip
    own = Own(PM_MARGIN + margin_gap, pm_total() + total_gap, OVERTIME, b2b=1.0)
    snap = snapshot_of(markets, books)
    return snap, scan_own(snap, {GAME: own}, 1000.0, simulations=SIMULATIONS)


def calls_of(model, snap, result, *, shift=0.0, turn=0.0, called=None, now=T0):
    """A model's calls by side. ``shift`` is how many more points of total the new algorithms
    give than our own model, ``turn`` how many more of home margin."""
    (game,) = result.games
    reading = game.own
    if model is FORM:
        reading = by_new(reading, reading.own.total + shift, reading.own.margin + turn)
    found = make_calls(
        model, result.games, {GAME: reading}, replace(snap, taken_at=now), called or {},
        bankroll=1000.0, simulations=SIMULATIONS,
    )  # fmt: skip
    return {call.side: call for call in found}


def test_a_sides_points_are_half_the_total_and_half_the_margin():
    assert points(230.0, 6.0, "home") == 118.0 and points(230.0, 6.0, "away") == 112.0
    snap, result = game_scan(4.0, 6.0)
    calls = calls_of(OWN, snap, result)
    home, away = calls["home"], calls["away"]
    # Six more points and four more of margin: five for the Rockets and one for the Suns.
    assert home.move == pytest.approx(5.0, abs=0.2) and away.move == pytest.approx(1.0, abs=0.2)
    assert home.fair - home.polymarket == pytest.approx((W_TOTAL * 6 + W_MARGIN * 4) / 2, abs=0.05)
    assert away.fair - away.polymarket == pytest.approx((W_TOTAL * 6 - W_MARGIN * 4) / 2, abs=0.05)
    # The two sides add up to the total and the margin the rules on those record.
    (spread, total), _ = ownmodel.make_calls(result, T0, {}, bankroll=1000.0)
    for name in ("polymarket", "model", "fair"):
        ours, theirs = getattr(home, name), getattr(away, name)
        assert ours + theirs == pytest.approx(getattr(total, name))
        assert ours - theirs == pytest.approx(getattr(spread, name))
    assert (home.team, away.team, home.b2b) == ("hou", "phx", 1.0)
    assert (home.rule, away.rule) == ("own-team-total-home", "own-team-total-away")


def test_the_own_models_line_is_the_best_of_the_scans_own_prices():
    snap, result = game_scan(0.0, 12.0)
    call = calls_of(OWN, snap, result)["home"]
    # The scan has priced every team total already: the rule picks from the same prices.
    mine = {
        outcome.token_id
        for market in snap.markets
        if market.kind == "team_total" and market.outcomes[0].team == "home"
        for outcome in market.outcomes
    }
    bets = [
        rec
        for rec in result.games[0].recommendations
        if rec.quote.token_id in mine and rec.action == "bet" and 0.30 <= rec.market_prob <= 0.70
    ]
    assert len(bets) > 1 and call.bet == max(bets, key=lambda rec: rec.edge)
    assert call.bet.quote.label.startswith("Rockets 大 ") and call.note == call.bet.quote.label
    assert call.bet.edge >= ownmodel.MIN_EDGE and 0 < call.bet.stake <= 10.0 + 1e-9
    # Nothing to gain: the line that came nearest, and what was in the way.
    quiet = calls_of(OWN, *game_scan())["away"]
    assert quiet.bet is None and quiet.note.startswith("Suns ") and "高于最高买入价" in quiet.note


def test_the_new_algorithms_move_the_total_and_the_margin_as_in_their_own_rules():
    snap, result = game_scan(0.0, 4.0)
    plain, new = calls_of(OWN, snap, result), calls_of(FORM, snap, result, shift=5.0)
    for side in ("home", "away"):
        assert new[side].polymarket == pytest.approx(plain[side].polymarket)
        assert new[side].model - plain[side].model == pytest.approx(2.5)
        assert new[side].fair - plain[side].fair == pytest.approx(W_TOTAL * 2.5, abs=0.01)
    # Nine points of total above Polymarket, against four: only now is an over worth its cost.
    assert plain["home"].bet is None and new["home"].bet.quote.label.startswith("Rockets 大 ")
    assert new["home"].rule == "own-team-total-form-home"
    # Six more of margin: three for the one side, three off the other, 15% of them kept.
    turned = calls_of(FORM, snap, result, turn=6.0)
    for side, sign in (("home", 1), ("away", -1)):
        assert turned[side].model - plain[side].model == pytest.approx(3.0 * sign)
        assert turned[side].fair - plain[side].fair == pytest.approx(
            spreadform.SHARE * 3.0 * sign, abs=0.02
        )
    # Together what own-total-form and own-spread-form make of the game, halved.
    reading = by_new(result.games[0].own, 230.0, 4.0)
    moved = spreadform.with_margin(result.games[0].own, 4.0)
    assert reading.fair_margin == pytest.approx(moved.fair_margin)
    assert reading.polymarket_total == pytest.approx(result.games[0].own.polymarket_total)
    assert reading.own.total == 230.0 and reading.own.margin == 4.0


def test_the_player_model_bets_its_own_points_from_three_points_on():
    snap, result = game_scan(0.0, 8.0)  # four more points for each side
    calls = calls_of(PLAYERS, snap, result)
    assert calls["home"].move == pytest.approx(4.0, abs=0.15)
    bet = calls["home"].bet
    assert bet.quote.label.startswith("Rockets 大 ")
    # Priced around its own points, with the spread of the results around them.
    sample = simulate(playertotals.score_model(result.games[0].own.own), n=SIMULATIONS, seed=0)
    line = float(bet.quote.label.rsplit(" ", 1)[1])
    assert bet.final_prob == pytest.approx(float(np.mean(sample.home > line)), abs=1e-9)
    # The own model, moved toward Polymarket, sees less in the same line.
    assert bet.final_prob > calls_of(OWN, snap, result)["home"].bet.final_prob
    assert calls["home"].fair == calls["home"].model

    small = calls_of(PLAYERS, *game_scan(0.0, 5.0))["home"]
    assert small.bet is None
    assert small.note == f"模型和 Polymarket 差 {small.move:+.1f} 分，不到 3 分"
    # More margin at the same total: the favourite's over and the other side's under.
    calls = calls_of(PLAYERS, *game_scan(8.0, 0.0))
    assert calls["home"].bet.quote.label.startswith("Rockets 大 ")
    assert calls["away"].bet.quote.label.startswith("Suns 小 ")
    # Fourteen points away the model has missed some news.
    far = calls_of(PLAYERS, *game_scan(0.0, 28.0))["home"]
    assert far.bet is None and "相差过大" in far.note


def test_a_side_waits_for_a_line_that_can_be_bought_and_is_recorded_once():
    snap, result = game_scan(0.0, 12.0)
    assert set(calls_of(OWN, snap, result)) == {"home", "away"}
    # Recorded before, too near the tip-off, too long before it.
    assert set(calls_of(OWN, snap, result, called={"own-team-total-home": {GAME}})) == {"away"}
    assert calls_of(OWN, snap, result, now=TIP - timedelta(minutes=50)) == {}
    assert calls_of(OWN, snap, result, now=TIP - timedelta(hours=37)) == {}
    # No team totals yet; one side's only; none near the middle.
    assert calls_of(OWN, *game_scan(0.0, 12.0, team_totals=())) == {}
    assert set(calls_of(OWN, *game_scan(0.0, 12.0, team_totals=(("phx", 105.5),)))) == {"away"}
    assert calls_of(OWN, *game_scan(0.0, 12.0, team_totals=(("phx", 85.5),))) == {}
    # Quoted ten cents wide, or not taking orders.
    wide = {
        token: OrderBook(bids=[Level(0.43, 100)], asks=[Level(0.53, 100)])
        for token in snap.books
        if "team-total" in token
    }
    thin = replace(snap, books={**snap.books, **wide})
    assert calls_of(OWN, thin, result) == {} == calls_of(PLAYERS, thin, result)
    shut = [
        replace(m, accepting_orders=False) if m.kind == "team_total" else m for m in snap.markets
    ]
    assert calls_of(OWN, replace(snap, markets=shut), result) == {}
    # Polymarket's main lines unread.
    snap, result = game_scan(0.0, 12.0, half_spread=0.05)
    assert not result.games[0].own.readable
    found = make_calls(OWN, result.games, {GAME: result.games[0].own}, snap, {}, bankroll=1000.0)
    assert found == []


def test_every_rule_is_in_the_ledger():
    assert len(RULES) == 6
    for rule, model in RULES.items():
        assert ledger.RULES[rule] == (model.ledger, "在记", "team_total")


# --------------------------------------------------------------------- the scan


def with_team_totals():
    """``scan_inputs`` with team totals on the board, priced as its other lines are."""
    source, espn = scan_inputs()
    markets, books = ladder(
        "phx", "hou", "2026-12-06", TIP, mu_home=ANCHOR.mu_home, mu_away=ANCHOR.mu_away,
        team_totals=TEAM_TOTALS,
    )  # fmt: skip
    return FakeSource([*source.markets, *markets], {**source.available, **books}), espn


def stub(monkeypatch, found, margin=9.6):
    """Our model: 14 more points than Polymarket, and the Rockets by 9.6 like it. The new
    algorithms correct its total by the misses ``found`` and have the Rockets by ``margin``."""
    stub_new_margin(monkeypatch, margin)
    monkeypatch.setattr(form, "misses", lambda *_: found)


def test_a_scan_records_the_three_models_and_shows_them(tmp_path, monkeypatch):
    db = tmp_path / "nbapoly.sqlite"
    # The league has scored 9 points a game fewer than the model expected, lately.
    stub(monkeypatch, filler(points=-9.0), margin=5.6)
    monkeypatch.setattr("nbapoly.cli._players_section", lambda *a, **k: ("## 球员模型\n\n—", 0))
    source, espn = with_team_totals()
    argv = ["scan", "--db", str(db), "--own", "--players", "--tz", "Asia/Shanghai"]
    status, text = run_with(argv, source, espn)
    assert status == 0
    with Store(db) as store:
        kept = {rule: store.totals_b_calls(rule).get(GAME) for rule in RULES}
        (total,) = store.totals_b_calls(TOTAL_RULE).values()
        (spread,) = store.totals_b_calls(SPREAD_RULE).values()
        (corrected,) = store.totals_b_calls(form.RULE).values()
        (turned,) = store.totals_b_calls(spreadform.RULE).values()
    assert all(kept.values())
    home, away = kept["own-team-total-home"], kept["own-team-total-away"]
    assert home["model"] + away["model"] == pytest.approx(total["model"])
    assert home["model"] - away["model"] == pytest.approx(spread["model"])
    assert home["polymarket"] + away["polymarket"] == pytest.approx(total["polymarket"])
    # The new algorithm's sides are the total and the margin its own two rules record.
    one, other = (kept[FORM.rule_of(side)]["model"] for side in ("home", "away"))
    assert one + other == pytest.approx(corrected["model"])
    assert one - other == pytest.approx(turned["model"]) == pytest.approx(5.6)
    bets = [call for call in kept.values() if call["token_id"]]
    assert f"单队大小分 {len(bets)} 笔。全部只记录" in text.split("\n")[2] and len(bets) >= 4

    section = text.split(teamtotals.HEADING, 1)[1].split("\n## ", 1)[0]
    (line,) = [r for r in section.splitlines() if r.startswith("| 太阳 @ 火箭 | 12-07 04:30 |")]
    cells = [cell.strip() for cell in line.strip("|").split("|")]
    assert cells[2] == f"{away['polymarket']:.1f}–{home['polymarket']:.1f}"
    assert cells[5] == f"{away['model']:.1f}–{home['model']:.1f}" and cells[6] == "这次记了"
    assert f"三个模型合计 {len(bets)} 笔模拟下注：" in section
    for rule, call in kept.items():
        if call["token_id"]:
            team = "火箭" if rule.endswith("home") else "太阳"
            assert f"| 太阳 @ 火箭 | {team} | {RULES[rule].name} |" in section
            assert f"| {call['label']} | {call['best_ask']:.2f} |" in section
    # In 综合推荐, after the spreads and totals.
    picks = text.split(combined.HEADING, 1)[1].split("\n## ", 1)[0]
    assert picks.index("| 太阳 @ 火箭 |") < picks.index(combined.SIDES_HEADING)
    part = picks.split(combined.SIDES_HEADING, 1)[1]
    assert f"| 火箭 | {home['label']} |" in part and "自建模型、新算法、球员模型都买" in part
    assert f"和 {total['label']}（自建模型）是同一个判断，只选一笔" in part

    # The next scan records nothing new, and shows the sides' points all the same.
    _, later = run_with(argv, source, espn, now=NOW + timedelta(hours=3))
    assert "单队大小分 0 笔" in later and combined.HEADING not in later
    part = later.split(teamtotals.HEADING, 1)[1].split("\n## ", 1)[0]
    assert "| 已记过 |" in part and "这次没有新记录的球队。" in part

    rockets_win_by(db, 9)  # 120 to 111
    status, reviewed = run_with(["review", "--db", str(db)])
    assert status == 0
    settled = reviewed.split(teamtotals.REVIEW_HEADING, 1)[1].split("\n## ", 1)[0]
    for model in MODELS:
        assert f"{model.name}：记录了 2 队次，其中" in settled
    mark = float(home["label"].rsplit(" ", 1)[1])
    (settled_row,) = [r for r in settled.split("**新算法**")[0].splitlines() if home["label"] in r]
    assert settled_row.split("|")[9].strip() == ("赢" if 120 > mark else "输")

    status, kept_all = run_with(["ledger", "--db", str(db)])
    assert status == 0
    for model in MODELS:  # both sides of the game in one line of the summary
        assert kept_all.count(f"| {model.ledger} | 在记 | 2 |") == 1
    assert "单队大小分是每队一次" in kept_all

    # The report waits for the tests of the total and the margin, and comes before the last
    # section, which is the registered comparison of own-total-form.
    status, early = run_with(["own", "test", "--db", str(db)])
    assert status == 0
    waits = early.split(teamtotals.REPORT_HEADING, 1)[1]
    assert (
        waits.strip().startswith("2027-02-08 之前不算") and "离赛果" not in waits.split("\n## ")[0]
    )
    assert early.rstrip().split("\n## ")[-1].startswith("总分新算法和原来的比")
    now = datetime(2027, 4, 14, 20, tzinfo=timezone.utc)
    _, report = run_with(["own", "test", "--db", str(db)], now=now)
    part = report.split(teamtotals.REPORT_HEADING, 1)[1].split("\n## ", 1)[0]
    assert "比赛日 2026-12-06 到 2027-04-12" in part
    (line,) = [r for r in part.splitlines() if r.startswith("| 自建模型 |")]
    cells = [cell.strip() for cell in line.strip("|").split("|")]
    assert cells[1:4] == ["2", "2", "2"]
    off = np.sqrt(((120 - home["model"]) ** 2 + (111 - away["model"]) ** 2) / 2)
    assert cells[9] == f"{off:.2f} 分"


def test_team_totals_listed_later_get_a_part_of_their_own(tmp_path, monkeypatch):
    """As every day: the main lines a day ahead, the team totals on the day of the game."""
    db = tmp_path / "nbapoly.sqlite"
    stub(monkeypatch, filler())
    argv = ["scan", "--db", str(db), "--own", "--tz", "Asia/Shanghai"]
    status, first = run_with(argv, *scan_inputs())
    assert status == 0
    section = first.split(teamtotals.HEADING, 1)[1].split("\n## ", 1)[0]
    assert "| 还没挂出 |" in section and "比赛当天才挂出单队大小分" in section
    with Store(db) as store:
        before = {rule: store.totals_b_calls(rule) for rule in store.totals_b_rules()}
        assert not set(before) & set(RULES)
    argv += ["--players"]
    monkeypatch.setattr("nbapoly.cli._players_section", lambda *a, **k: ("## 球员模型\n\n—", 0))
    status, later = run_with(argv, *with_team_totals(), now=NOW + timedelta(hours=2))
    assert status == 0
    with Store(db) as store:
        assert {rule: store.totals_b_calls(rule) for rule in before} == before
        assert set(store.totals_b_rules()) == set(before) | set(RULES)
    picks = later.split(combined.HEADING, 1)[1].split("\n## ", 1)[0]
    assert "这次没有新记录让分和总分，只新记录了单队大小分。" in picks
    assert combined.SIDES_HEADING in picks and "这次新记录的球队里有 2 条推荐" in picks
    # The total bought two hours before is still the same opinion.
    assert "是同一个判断，只选一笔" in picks


def test_without_the_player_model_or_a_correction_the_others_still_record(tmp_path, monkeypatch):
    db = tmp_path / "nbapoly.sqlite"
    stub(monkeypatch, [])  # too few games for the correction
    status, text = run_with(["scan", "--db", str(db), "--own"], *with_team_totals())
    assert status == 0
    section = text.split(teamtotals.HEADING, 1)[1].split("\n## ", 1)[0]
    assert "新算法这次没记：最近 60 天打完的比赛不到 200 场。" in section
    with Store(db) as store:
        assert set(store.totals_b_rules()) & set(RULES) == {
            OWN.rule_of("home"),
            OWN.rule_of("away"),
        }

    def broken(*_args, **_options):
        raise ValueError("boom")

    # No new margin: the new algorithm waits, the other two do not.
    stub(monkeypatch, filler())
    with monkeypatch.context() as patched:
        patched.setattr(spreadform, "fitted", broken)
        patched.setattr("nbapoly.cli._players_section", lambda *a, **k: ("## 球员模型\n\n—", 0))
        argv = ["scan", "--db", str(tmp_path / "c.sqlite"), "--own", "--players"]
        status, text = run_with(argv, *with_team_totals())
    assert status == 0
    section = text.split(teamtotals.HEADING, 1)[1].split("\n## ", 1)[0]
    assert "新算法这次没记：ValueError: boom。" in section and "球员模型这次没记" not in section
    with Store(tmp_path / "c.sqlite") as store:
        kept = set(store.totals_b_rules()) & set(RULES)
    assert kept == {model.rule_of(side) for model in (OWN, PLAYERS) for side in ("home", "away")}

    monkeypatch.setattr("nbapoly.teamtotals.make_calls", broken)
    status, text = run_with(
        ["scan", "--db", str(tmp_path / "b.sqlite"), "--own"], *with_team_totals()
    )
    assert status == 0 and "自建模型、新算法这次没记：ValueError: boom。" in text
    # The rules on spreads and game totals recorded all the same.
    assert "自建模型 2 笔；让分新算法 0 笔；单队大小分 0 笔。" in text


def test_a_scan_the_player_model_fails_says_so_once(tmp_path, monkeypatch):
    import nbapoly.cli as cli

    monkeypatch.setattr(cli, "_player_model", lambda *a, **k: cli._PlayerRun({}, "缺数据文件 x"))
    monkeypatch.setattr(cli, "_players_section", lambda *a, **k: ("## 球员模型\n\n—", 0))
    argv = ["scan", "--db", str(tmp_path / "a.sqlite"), "--own", "--players"]
    status, text = run_with(argv, *with_team_totals())
    assert status == 0
    section = text.split(teamtotals.HEADING, 1)[1].split("\n## ", 1)[0]
    assert "自建模型、新算法、球员模型这次没记：缺数据文件 x。" in section
    assert "| — | — | — | — |" in section


# ----------------------------------------------------------------- 综合推荐


def side_calls(**labels):
    """Records of one game by rule, each with the label it bought or None."""
    return {
        rule: {GAME: row(GAME, label, pm=116.0, model=119.5)}
        for rule, label in ((name.replace("_", "-"), label) for name, label in labels.items())
    }


def test_a_side_is_one_recommendation_marked_with_the_models_that_bought_it():
    calls = side_calls(
        own_team_total_home="Rockets 大 115.5",
        own_team_total_form_home="Rockets 大 117.5",
        players_team_total_3pt_home="Rockets 大 115.5",
    )
    (pick,) = combined.merge_sides(calls, [GAME])
    assert (pick.side, pick.by, pick.label, pick.stake) == ("home", OWN, "Rockets 大 115.5", 2.4)
    text = combined.sides_markdown([pick], BEIJING)
    assert "| 太阳 @ 火箭 | 12-19 09:00 | 火箭 | Rockets 大 115.5 | 0.45 | 50.0% | 2.40 |" in text
    assert (
        "自建模型、新算法、球员模型都买，新算法买的是 Rockets 大 117.5；"
        "球员模型算这队 119.5 分，Polymarket 算 116.0 分" in text
    )
    assert "同一个判断，只选一笔" not in text.split("| 太阳 @ 火箭 |")[1]

    calls = side_calls(
        own_team_total_away="Suns 小 105.5",
        own_team_total_form_away="Suns 大 105.5",
        players_team_total_3pt_away=None,
    )
    (pick,) = combined.merge_sides(calls, [GAME])
    text = combined.sides_markdown([pick], BEIJING)
    assert "只有自建模型买，新算法相反，买了 Suns 大 105.5，球员模型没下（" in text

    calls = side_calls(
        own_team_total_home="Rockets 大 115.5", players_team_total_3pt_home="Rockets 大 115.5"
    )
    text = combined.sides_markdown(combined.merge_sides(calls, [GAME]), BEIJING)
    assert "自建模型、球员模型都买，新算法没记；" in text
    assert "这次新记录的球队里没有推荐。" in combined.sides_markdown([], BEIJING)


def test_a_side_only_the_others_bought_is_theirs():
    """Ak asked for the recommendations of all three."""
    calls = side_calls(
        own_team_total_home=None,
        own_team_total_form_home="Rockets 大 115.5",
        players_team_total_3pt_home="Rockets 大 113.5",
        players_team_total_3pt_away="Suns 小 105.5",
    )
    away, home = combined.merge_sides(calls, [GAME])
    assert (away.by, away.label, home.by, home.label) == (
        PLAYERS, "Suns 小 105.5", FORM, "Rockets 大 115.5",
    )  # fmt: skip
    text = combined.sides_markdown([away, home], BEIJING)
    assert "这次新记录的球队里有 2 条推荐" in text
    assert "只有球员模型买，自建模型没记，新算法没记；球员模型算这队" in text
    assert "新算法、球员模型都买，自建模型没下（" in text
    assert "球员模型买的是 Rockets 大 113.5；新算法算这队 119.5 分" in text
    # Recorded at another scan: not shown again.
    assert combined.merge_sides(calls, [GAME], "2026-12-18T16:38:13+00:00") == []
    # A model recorded later adds nothing to a pick that was given, unless it goes first.
    late = "2026-12-20T18:20:00+00:00"
    calls = side_calls(own_team_total_home="Rockets 大 115.5")
    calls[FORM.rule_of("home")] = {GAME: {**row(GAME, "Rockets 大 115.5"), "taken_at": late}}
    assert combined.merge_sides(calls, [GAME], late) == []


def test_bets_on_one_games_points_in_one_direction_are_one_opinion():
    def twins(home, away, **totals):
        calls = side_calls(own_team_total_home=home, players_team_total_3pt_away=away)
        rules = {"own": TOTAL_RULE, "new": form.RULE, "players": playertotals.RULE}
        for name, label in totals.items():
            calls[rules[name]] = {GAME: row(GAME, label)}
        return [pick.twin for pick in combined.merge_sides(calls, [GAME])]

    over, under = "全场大 221.5", "全场小 221.5"
    # The game's total first, by whichever model; the other side without one.
    assert twins("Rockets 大 115.5", None, own=over) == [f"{over}（自建模型）"]
    assert twins("Rockets 大 115.5", None, own=under) == [None]
    assert twins("Rockets 大 115.5", None, own=under, new=over) == [f"{over}（总分新算法）"]
    assert twins("Rockets 大 115.5", "Suns 大 105.5", players=over) == [f"{over}（球员模型）"] * 2
    assert twins("Rockets 大 115.5", "Suns 大 105.5") == ["Rockets 大 115.5", "Suns 大 105.5"]
    # One over and one under are the margin's, not one opinion on the points.
    assert twins("Rockets 大 115.5", "Suns 小 105.5") == [None, None]
    calls = side_calls(own_team_total_home="Rockets 大 115.5", own_team_total_away="Suns 大 105.5")
    text = combined.sides_markdown(combined.merge_sides(calls, [GAME]), BEIJING)
    assert "；和 Rockets 大 115.5 是同一个判断，只选一笔" in text


def test_the_section_shows_a_window_without_games():
    text = teamtotals.markdown([], {}, [], {}, set(), BEIJING)
    assert "开赛前 36 小时内没有比赛。" in text and text.endswith(teamtotals.RULE_TEXT)
