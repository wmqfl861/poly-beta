"""The player model's own rule on game totals (大小球): what it records, shows and is tested on."""

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from ladder import ladder
from records import fill
from test_cli import NOW, rockets_win_by, run_with, scan_inputs
from test_liveplayers import GAME_ROW, view_with
from test_livespreads import scanned
from test_ownmodel import OVERTIME, PM_MARGIN, pm_total, polymarket
from test_scan import GAME, LINE, SIMULATIONS, T0, TIP, snapshot_of

from nbapoly import Store, liveplayers, ownmodel, playertotals, simulate
from nbapoly.livespreads import best_line
from nbapoly.ownmodel import TOTAL_RULE, Own, scan_own
from nbapoly.playertotals import RULE, TotalCall, make_calls, markdown, polymarket_total
from nbapoly.recordtest import SPLIT_HEADING, Change

BEIJING = ZoneInfo("Asia/Shanghai")


def priced(gap: float, **options):
    """A scan of Suns at Rockets with the player model's total ``gap`` points above Polymarket's."""
    markets, books = polymarket(**options)
    own = Own(margin=PM_MARGIN, total=pm_total() + gap, overtime=OVERTIME, b2b=1.0)
    snap = snapshot_of(markets, books)
    return snap, scan_own(snap, {GAME: own}, 1000.0, simulations=SIMULATIONS)


def calls_at(gap: float, now=T0, called=(), *, owns=None, **options):
    snap, result = priced(gap, **options)
    if owns is None:
        owns = {g.game.slug: g.own.own for g in result.games}
    return result, *make_calls(
        result.games, snap.markets, snap.books, owns, now, called, simulations=SIMULATIONS
    )


def test_four_points_from_polymarket_buys_the_models_side_at_the_ask():
    _, (call,), waiting = calls_at(5.0)
    assert waiting == 0
    assert call.polymarket == pytest.approx(pm_total(), abs=0.2)
    assert call.move == pytest.approx(5.0, abs=0.2) and call.side == "over"
    assert call.b2b == 1.0
    bet = call.bet
    assert bet is not None and bet.quote.label.startswith("全场大 ")
    assert call.note == bet.quote.label
    assert bet.avg_price == pytest.approx(bet.quote.book.best_ask)
    assert 0.30 <= bet.quote.book.mid <= 0.70
    assert bet.edge >= playertotals.MIN_EDGE
    assert 0 < bet.stake <= 10.0 + 1e-9  # at most 1% of the bankroll
    _, (call,), _ = calls_at(-5.0)
    assert call.side == "under" and call.bet.quote.label.startswith("全场小 ")


def test_the_line_is_the_best_by_the_models_own_total_not_moved_toward_polymarket():
    snap, result = priced(6.0)
    (game,) = result.games
    model = playertotals.score_model(game.own.own)
    # Around the model's total as it is, 19.0 points of spread with overtime.
    sample = simulate(model, n=SIMULATIONS, seed=0)
    totals = sample.home + sample.away
    assert np.mean(totals) == pytest.approx(game.own.own.total, abs=0.2)
    assert np.std(totals) == pytest.approx(19.0, abs=0.15)
    (call,), _ = make_calls(
        result.games, snap.markets, snap.books, {GAME: game.own.own}, T0, simulations=SIMULATIONS
    )
    # Every over priced 0.30 to 0.70: its chance by the model less what a share costs.
    edges = {}
    for market in snap.markets:
        over = market.outcomes[0]
        book = snap.books[over.token_id]
        if market.kind == "total" and 0.30 <= book.mid <= 0.70:
            fair = float(np.mean(totals > over.line))
            edges[over.label] = fair - book.best_ask - 0.05 * book.best_ask * (1 - book.best_ask)
    assert len(edges) > 2 and max(edges, key=edges.get) == call.bet.quote.label
    line = float(call.bet.quote.label.removeprefix("全场大 "))
    assert call.bet.final_prob == pytest.approx(float(np.mean(totals > line)), abs=1e-9)


def test_it_records_at_own_totals_moment_with_the_same_reading():
    snap, result = priced(-7.0)
    (ours,), _ = make_calls(
        result.games, snap.markets, snap.books, {GAME: result.games[0].own.own}, T0,
        simulations=SIMULATIONS,
    )  # fmt: skip
    (_spread, own), _ = ownmodel.make_calls(result, T0, {}, bankroll=1000.0)
    assert own.kind == "total"
    assert (ours.polymarket, ours.model, ours.taken_at) == (own.polymarket, own.model, own.taken_at)


def test_a_line_the_model_has_far_from_its_price_is_left_alone():
    # Fourteen points apart is 27 points of probability near even odds: some news is missing.
    _, (call,), _ = calls_at(14.0)
    assert call.side == "over" and call.bet is None
    assert call.note.startswith("全场大 ") and "相差过大" in call.note
    # The recorded gap still counts in the registered test: the record is kept.
    assert call.move == pytest.approx(14.0, abs=0.2)


def test_a_smaller_gap_is_recorded_without_a_bet():
    _, (call,), _ = calls_at(3.0)
    assert call.bet is None and call.side is None
    assert call.note == f"模型和 Polymarket 差 {call.move:+.1f} 分，不到 4 分"


@pytest.mark.parametrize(
    "move, side", [(4.0, "over"), (3.99, None), (0.0, None), (-3.99, None), (-4.0, "under")]
)
def test_the_side_is_the_models_from_four_points_on(move, side):
    call = TotalCall(None, TIP, T0, polymarket=0.0, model=move, bet=None, note="")
    assert call.side == side


def test_a_game_is_recorded_once_and_only_in_the_window():
    assert calls_at(6.0, called=[GAME])[1:] == ([], 0)
    assert calls_at(6.0, now=TIP - timedelta(minutes=50))[1:] == ([], 0)
    assert calls_at(6.0, now=TIP - timedelta(hours=37))[1:] == ([], 0)
    # Without a total from the model, or Polymarket's main lines, the game waits.
    assert calls_at(6.0, owns={})[1:] == ([], 1)
    assert calls_at(6.0, half_spread=0.05)[1:] == ([], 1)


def test_anchored_on_a_sportsbook_polymarkets_total_is_its_line_moved_by_the_gap():
    snap, result = scanned(0.0)
    (game,) = result.games
    assert game.own is None
    assert polymarket_total(game) == pytest.approx(LINE.total + game.total_gap)
    own = Own(margin=9.6, total=LINE.total + 8.0, overtime=OVERTIME)
    (call,), waiting = make_calls(
        result.games, snap.markets, snap.books, {GAME: own}, T0, simulations=SIMULATIONS
    )
    assert waiting == 0 and call.side == "over"
    assert call.bet.quote.label.startswith("全场大 ")
    assert polymarket_total(replace(game, total_gap=None)) is None
    assert polymarket_total(replace(game, line=None)) is None


def test_no_line_worth_buying_says_why():
    # Quoted 30 cents wide, a line shows a middle but costs far more than it is worth.
    snap, result = priced(5.0)
    wide = polymarket(half_spread=0.15)[1]
    own = result.games[0].own.own
    (call,), _ = make_calls(
        result.games, snap.markets, wide, {GAME: own}, T0, simulations=SIMULATIONS
    )
    assert call.side == "over" and call.bet is None and call.note.startswith("全场大 ")
    spreads_only = [m for m in snap.markets if m.kind != "total"]
    (call,), _ = make_calls(
        result.games, spreads_only, snap.books, {GAME: own}, T0, simulations=SIMULATIONS
    )
    assert call.bet is None and call.note == "这一边没有价格在 0.30 到 0.70 之间的线"


def test_the_shared_line_picker_keeps_to_the_side_asked_for():
    snap, result = priced(0.0)
    (game,) = result.games
    totals = [m for m in snap.markets if m.kind == "total"]
    sized = ownmodel.settings(1000.0)
    # Six more points by the game's model: overs are worth buying, no under is.
    more = replace(
        game,
        model=replace(game.model, mu_home=game.model.mu_home + 3, mu_away=game.model.mu_away + 3),
    )
    over, _ = best_line(totals, snap.books, more, "over", sized, SIMULATIONS)
    under, why = best_line(totals, snap.books, more, "under", sized, SIMULATIONS)
    assert over.quote.label.startswith("全场大 ") and under is None and why.startswith("全场小 ")
    # Among spreads a side is a team, as before.
    spreads = [m for m in snap.markets if m.kind == "spread"]
    home = replace(
        game,
        model=replace(game.model, mu_home=game.model.mu_home + 2, mu_away=game.model.mu_away - 2),
    )
    bet, _ = best_line(spreads, snap.books, home, "home", sized, SIMULATIONS)
    assert bet.quote.label.startswith("Rockets ")


def test_the_part_of_the_section_shows_every_game_and_the_new_bets():
    result, calls, _ = calls_at(5.0)
    owns = {GAME: result.games[0].own.own}
    text = markdown(result.games, owns, calls, {}, BEIJING)
    assert text.startswith("### 大小球（全场总分）")
    (call,) = calls
    (row,) = [line for line in text.splitlines() if line.startswith("| 太阳 @ 火箭 | 12-07 04:30")]
    assert [c.strip() for c in row.strip("|").split("|")][2:] == [
        f"{call.model:.1f}", f"{call.polymarket:.1f}", f"{call.move:+.1f}", "大",
    ]  # fmt: skip
    assert "这次新记录 1 场，其中 1 场记了模拟下注：" in text
    bet = call.bet
    assert (
        f"| 太阳 @ 火箭 | {call.move:+.1f} | {bet.quote.label} | {bet.quote.book.best_ask:.2f} "
        f"| {bet.final_prob:.3f} | {bet.stake:.2f} | {bet.quote.label} |"
    ) in text
    assert (
        "差 4 分以上，高就买大、低就买小" in text
        and "docs/preregistration/players-total.md" in text
    )
    # Below the threshold it says so; a game the model or Polymarket has no total for shows a dash.
    small, none, _ = calls_at(-3.0)
    quiet = markdown(
        small.games, {GAME: small.games[0].own.own}, [], {GAME: {}}, BEIJING, waiting=1
    )
    assert "| 差不到 4 分 |" in quiet and "这次没有新记录的比赛。" in quiet
    assert "还有 1 场在窗口里没记录" in quiet and "之前已记录 1 场" in quiet
    assert "| — | — | — |" not in quiet
    unread, _, waiting = calls_at(6.0, half_spread=0.05)
    blank = markdown(unread.games, {}, [], {}, BEIJING, waiting=waiting)
    assert "| 太阳 @ 火箭 | 12-07 04:30 | — | — | — | — |" in blank
    failed = markdown(small.games, {}, [], {}, BEIJING, problem="ValueError: x")
    assert failed.rstrip().endswith("这次没算成：ValueError: x") and "| 比赛 |" not in failed


def stub_views(monkeypatch, *, margin: float | None = None, total: float = 229.6) -> None:
    """The player model's run at a scan: every game as :func:`view_with` has it, at ``total``."""
    import nbapoly.cli as cli

    def run(args, result, snap, book_games, **options):
        views = {}
        for g in result.games:
            if g.start is None or g.start <= snap.taken_at:
                continue
            view = view_with(1.0, game=replace(GAME_ROW, start=g.start))
            if margin is not None:
                view = replace(view, margin=margin)
            views[g.game.slug] = (g.game, view)
        return cli._PlayerRun(views, None, SimpleNamespace(), None)

    monkeypatch.setattr(cli, "_player_model", run)
    monkeypatch.setattr(
        "nbapoly.liveplayers.points", lambda context, view: (total / 2, total / 2 - 1.2, total)
    )


def test_a_scan_records_it_beside_the_other_rules_and_the_review_settles_it(tmp_path, monkeypatch):
    db = tmp_path / "nbapoly.sqlite"
    stub_views(monkeypatch, margin=9.6)  # the margin Polymarket has; about 8 more points
    source, espn = scan_inputs()
    argv = ["scan", "--db", str(db), "--own", "--players", "--tz", "Asia/Shanghai"]
    status, text = run_with(argv, source, espn)
    assert status == 0
    # No spread is 3 points away: the one bet of the player model is on the total.
    assert (
        "自建模型 1 笔；让分新算法 0 笔；球员模型 1 笔；单队大小分 0 笔。全部只记录，不是下注建议。"
        in text
    )
    section = text.split(liveplayers.HEADING, 1)[1].split("\n## ", 1)[0]
    spreads, totals = section.split(playertotals.HEADING)
    assert liveplayers.SPREADS_HEADING in spreads
    assert "这次新记录 1 场，其中 0 场记了模拟下注" in spreads
    assert "这次新记录 1 场，其中 1 场记了模拟下注" in totals and "| 大 |" in totals
    with Store(db) as store:
        (ours,) = store.totals_b_calls(RULE).values()
        (own,) = store.totals_b_calls(TOTAL_RULE).values()
        assert store.totals_b_calls(liveplayers.RULE)[GAME]["token_id"] is None
    assert ours["label"].startswith("全场大 ") and 0 < ours["stake"] <= 10.0
    assert ours["model"] == pytest.approx(229.6)
    for same in ("taken_at", "start", "polymarket", "model", "move", "b2b"):
        assert ours[same] == own[same], same
    assert ours["fair"] > own["fair"]  # not moved toward Polymarket
    # The recommendation is our own model's, marked as one the player model bought too.
    combined = text.split("## 综合推荐", 1)[1].split("\n## ", 1)[0]
    assert f"两个模型一致：球员模型也买了 {ours['label']}；球员模型算总分 229.6" in combined

    # The next scan records nothing new.
    _, later = run_with(argv, source, espn, now=NOW + timedelta(hours=3))
    assert "球员模型 0 笔" in later
    part = later.split(playertotals.HEADING, 1)[1].split("\n## ", 1)[0]
    assert "这次没有新记录的比赛。" in part and "之前已记录 1 场" in part

    rockets_win_by(db, 9)  # 120 to 111: 231 points
    status, review_text = run_with(["review", "--db", str(db)])
    assert status == 0
    settled = review_text.split(playertotals.REVIEW_HEADING, 1)[1].split("\n## ", 1)[0]
    line = float(ours["label"].removeprefix("全场大 "))
    (bet_row,) = [r for r in settled.splitlines() if r.startswith("| 12-06 08:00")]
    cells = [c.strip() for c in bet_row.strip("|").split("|")]
    assert (cells[2], cells[8]) == (ours["label"], "赢" if 231 > line else "输")
    assert "记录了 1 场比赛，其中 1 场模型和 Polymarket 差 4 分以上" in settled
    assert liveplayers.REVIEW_HEADING in review_text  # the spreads' has a section of its own

    status, checked = run_with(["players", "totals", "--db", str(db)])
    assert status == 0
    assert checked.startswith("# 球员模型的大小球：事先登记的检验")
    assert "比赛日 2026-12-06 到 2027-02-06" in checked and "扫描记录的比赛 1 场" in checked
    assert "买大 1 笔、买小 0 笔）：1 笔，已结算 1 笔" in checked


def test_without_own_the_total_is_worked_out_from_the_view(tmp_path, monkeypatch):
    db = tmp_path / "nbapoly.sqlite"
    stub_views(monkeypatch, margin=9.6, total=214.0)
    source, espn = scan_inputs()
    status, text = run_with(["scan", "--db", str(db), "--players"], source, espn)
    assert status == 0 and "球员模型 1 笔" in text
    with Store(db) as store:
        (ours,) = store.totals_b_calls(RULE).values()
    assert ours["model"] == 214.0 and ours["label"].startswith("全场小 ")
    assert ours["polymarket"] == pytest.approx(221.5, abs=0.5)


def test_a_total_that_fails_leaves_the_spreads_as_they_were(tmp_path, monkeypatch):
    def broken(context, view):
        raise ValueError("no ratings")

    db = tmp_path / "nbapoly.sqlite"
    stub_views(monkeypatch)
    monkeypatch.setattr("nbapoly.liveplayers.points", broken)
    source, espn = scan_inputs()
    status, text = run_with(["scan", "--db", str(db), "--players"], source, espn)
    assert status == 0
    part = text.split(playertotals.HEADING, 1)[1].split("\n## ", 1)[0]
    assert "还有 1 场在窗口里没记录" in part
    with Store(db) as store:
        assert store.totals_b_calls(RULE) == {} and len(store.totals_b_calls("players-3pt")) == 1

    # Trouble in the rule itself is said in its part; the scan and the spreads go on.
    def fails(*args, **options):
        raise RuntimeError("x")

    monkeypatch.setattr("nbapoly.playertotals.make_calls", fails)
    status, text = run_with(["scan", "--db", str(db), "--players"], source, espn)
    assert status == 0 and "这次没算成：RuntimeError: x" in text.split(playertotals.HEADING, 1)[1]


def test_a_scan_without_the_player_models_views_says_so_once(tmp_path, monkeypatch):
    import nbapoly.cli as cli

    monkeypatch.setattr(cli, "_player_model", lambda *a, **k: cli._PlayerRun({}, "缺数据文件 x"))
    source, espn = scan_inputs()
    argv = ["scan", "--db", str(tmp_path / "scan.sqlite"), "--players"]
    status, text = run_with(argv, source, espn)
    assert status == 0 and "这次没算成：缺数据文件 x" in text
    assert playertotals.HEADING not in text and "球员模型 0 笔" in text


def test_the_test_window_follows_the_first_record():
    assert playertotals.last_day(date(2026, 12, 23)) == date(2027, 2, 6)
    assert playertotals.last_day(date(2026, 12, 31)) == date(2027, 2, 6)
    assert playertotals.last_day(date(2027, 1, 3)) == date(2027, 2, 9)


def rows_at(store):
    return ownmodel.check_rows(store, "total", rule=RULE)


def test_the_registered_test_judges_the_move_to_the_close(tmp_path, monkeypatch):
    db = str(tmp_path / "scan.sqlite")
    with Store(db) as store:
        fill(store)  # made up: 24 games, 18 with closing prices, the last 3 not played
        rows = rows_at(store)
        own = ownmodel.check_rows(store, "total")
    # The records, their closes and results are those of own-total, recorded with them.
    assert rows == own and len(rows) == 24
    moved = ownmodel.movement_slope(rows)
    status, text = run_with(["players", "totals", "--db", db])
    assert status == 0
    assert "比赛日 2026-12-08 到 2027-02-06（美国日期），扫描记录的比赛 24 场" in text
    (main,) = [line for line in text.splitlines() if line.startswith("| 主检验：")]
    assert main.endswith(
        f"| {moved.games} | {moved.days} | {moved.slope:+.3f} ± {moved.error:.3f} "
        f"| {moved.t:+.2f} | 场次不够 |"
    )
    assert "有收盘总分的比赛不到 200 场：按登记，等常规赛结束（2027-04-12）再判。" in text
    # The slope on results is reported, not judged here.
    results = ownmodel.results_slope(rows)
    registered = text.split(SPLIT_HEADING)[0]
    (line,) = [r for r in registered.splitlines() if r.startswith("| 赛果 − 记录时的")]
    assert f"{results.slope:+.3f} ± {results.error:.3f}" in line and "达标" not in line
    assert "| 赛果 − 收盘，对 模型 − 收盘 |" in text and "离赛果多远（均方根，21 场）" in text
    assert "模拟盘（只记录，按卖价；买大 " in text and "每投 1 美元盈亏的 t = " in text
    # At the end of the season it is judged whatever the number of games.
    status, late = run_with(["players", "totals", "--db", db, "--to", "2027-04-12"])
    (main,) = [line for line in late.splitlines() if line.startswith("| 主检验：")]
    assert main.endswith(" 达标 |" if moved.t >= playertotals.MIN_T else " 不达标 |")
    assert "再判" not in late
    # With enough games it is judged at the first look.
    monkeypatch.setattr(playertotals, "MIN_GAMES", 10)
    _, judged = run_with(["players", "totals", "--db", db])
    assert "场次不够" not in judged and "再判" not in judged


def test_the_records_are_split_at_a_change_made_after_the_first(tmp_path):
    changed = datetime(2026, 12, 10, 19, 49, 18, tzinfo=timezone.utc)
    changes = [
        Change("旧的改动", "2026-12-01", "PR 0", datetime(2026, 12, 1, tzinfo=timezone.utc)),
        Change("新的改动", "2026-12-10", "PR 1", changed),
    ]
    with Store(tmp_path / "scan.sqlite") as store:
        fill(store)
        rows = rows_at(store)
        text = playertotals.check_markdown(
            store, date(2026, 12, 8), date(2027, 2, 6), changes=changes
        )
    whole, split = text.split("\n\n" + SPLIT_HEADING + "\n")
    assert "主检验：" in whole
    # A change before the first record splits nothing.
    assert "新的改动" in split and "旧的改动" not in split
    before, after = split.split("\n### ")[1:]
    for stretch, part in (
        (before, [row for row in rows if row.taken_at < changed]),
        (after, [row for row in rows if row.taken_at >= changed]),
    ):
        moved = ownmodel.movement_slope(part)
        assert (
            f"| {moved.games} | {moved.days} | {moved.slope:+.3f} ± {moved.error:.3f} |" in stretch
        )
        assert "达标" not in stretch
    assert before.startswith("2026-12-10 19:49 UTC 之前记下的")


def test_there_is_nothing_to_test_before_the_first_record(tmp_path):
    db = tmp_path / "scan.sqlite"
    status, text = run_with(["players", "totals", "--db", str(db)])
    assert status == 1 and "还不存在" in text
    with Store(db) as store:
        assert playertotals.results_markdown(store, BEIJING) is None
    status, text = run_with(["players", "totals", "--db", str(db)])
    assert status == 0 and "还没有球员模型大小球的记录" in text


def test_team_totals_are_never_bought():
    # The ladder lists two team totals too; the rule reads and buys the game's.
    markets, _books = ladder(
        "phx", "hou", "2026-12-06", TIP, mu_home=115.0, mu_away=105.0, totals=(221.5,),
        team_totals=(("hou", 115.5),),
    )  # fmt: skip
    assert {m["sportsMarketType"] for m in markets} == {"totals", "team_totals"}
    _, (call,), _ = calls_at(8.0)
    assert call.bet.quote.kind == "total"
