"""Our own model: the price of every outcome without a sportsbook, and its paper rule."""

from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from ladder import ladder
from test_cli import NOW, rockets_win_by, run_with, scan_inputs
from test_scan import ANCHOR, GAME, SPREADS, T0, TIP, TOTALS, snapshot_of

from nbapoly import Level, OrderBook, Store, apply_game_cap, simulate
from nbapoly.ownmodel import (
    LAST_DAY,
    MARGIN_KURTOSIS,
    MIN_T,
    RHO,
    SPREAD_RULE,
    TEAM_SD,
    TOTAL_RULE,
    UNREAD,
    W_MARGIN,
    W_TOTAL,
    CheckRow,
    Own,
    OwnGame,
    check_rows,
    fair_model,
    first_day,
    first_look,
    from_view,
    make_calls,
    markdown,
    misses,
    results_slope,
    scan_own,
    settings,
)
from nbapoly.review import review
from nbapoly.scan import Scan

SIMULATIONS = 100_000

#: Polymarket's ladder in these tests: the Rockets by about 9.6, about 221.6 points.
PM_MARGIN = ANCHOR.mu_home - ANCHOR.mu_away
OVERTIME = 1.2


def polymarket(**options):
    return ladder(
        "phx",
        "hou",
        "2026-12-06",
        TIP,
        mu_home=ANCHOR.mu_home,
        mu_away=ANCHOR.mu_away,
        home_spreads=SPREADS,
        totals=TOTALS,
        team_totals=(("hou", 115.5), ("phx", 105.5)),
        **options,
    )


def pm_total() -> float:
    """Polymarket's expected total, overtime included, as the simulation has it."""
    sample = simulate(ANCHOR, n=SIMULATIONS, seed=0)
    return float(np.mean(sample.home + sample.away))


def test_the_model_spreads_results_as_they_spread_around_the_fair_value():
    own = Own(margin=5.0, total=225.0, overtime=OVERTIME)
    model = own.model
    assert model.mu_home - model.mu_away == pytest.approx(5.0)
    assert model.mu_home + model.mu_away == pytest.approx(225.0 - OVERTIME)
    assert (model.sd_home, model.rho, model.margin_kurtosis) == (TEAM_SD, RHO, MARGIN_KURTOSIS)
    sample = simulate(model, n=200_000, seed=1)
    # Results strayed from the fair value by 13.9 points of margin and 18.7 of total.
    assert np.std(sample.home - sample.away) == pytest.approx(13.95, abs=0.1)
    assert np.std(sample.home + sample.away) == pytest.approx(18.72, abs=0.15)


def test_our_model_reads_the_player_models_margin_and_points():
    view = SimpleNamespace(margin=3.0, b2b=1.0)
    own = from_view(view, (112.0, 108.0, 221.1))
    assert own == Own(margin=3.0, total=221.1, overtime=pytest.approx(1.1), b2b=1.0)


def test_the_fair_value_is_polymarket_moved_a_share_of_the_way_to_our_model():
    own = Own(margin=2.0, total=230.0, overtime=OVERTIME)
    # Polymarket has the home side 4 points worse and 5 more points in the game.
    priced = OwnGame(own, margin_gap=-4.0, total_gap=5.0)
    assert priced.polymarket_margin == -2.0 and priced.polymarket_total == 235.0
    assert priced.fair_margin == pytest.approx(-2.0 + W_MARGIN * 4.0)
    assert priced.fair_total == pytest.approx(235.0 - W_TOTAL * 5.0)
    fair = fair_model(priced)
    assert fair.mu_home - fair.mu_away == pytest.approx(priced.fair_margin)
    assert fair.mu_home + fair.mu_away == pytest.approx(priced.fair_total - OVERTIME)
    # Without Polymarket's lines the fair value is our model's.
    alone = OwnGame(own)
    assert not alone.readable and (alone.fair_margin, alone.fair_total) == (2.0, 230.0)
    assert alone.polymarket_margin is None and fair_model(alone) == own.model


def test_every_outcome_is_priced_from_the_fair_value_and_no_sportsbook_is_read():
    markets, books = polymarket()
    own = Own(margin=PM_MARGIN + 4.0, total=pm_total() - 6.0, overtime=OVERTIME)
    result = scan_own(snapshot_of(markets, books), {GAME: own}, 1000.0, simulations=SIMULATIONS)
    (game,) = result.games
    assert game.line is None and game.note is None
    priced = game.own
    # Polymarket's lines read off its books: 4 points of margin below ours, 6 of total above.
    assert priced.margin_gap == pytest.approx(-4.0, abs=0.2)
    assert priced.total_gap == pytest.approx(6.0, abs=0.3)
    # The fair value moved 10% and 30% of the way to ours; the scan's gaps are Polymarket's
    # lines less the fair value, as with a sportsbook anchor.
    assert game.model.mu_home - game.model.mu_away == pytest.approx(PM_MARGIN + 0.4, abs=0.2)
    assert game.margin_gap == pytest.approx(W_MARGIN * priced.margin_gap)
    assert game.total_gap == pytest.approx(W_TOTAL * priced.total_gap)
    # Every line of the game, team totals included, is priced; the ladder is fair, so
    # nothing clears the 1% edge after the fee but the unders the fair value leans to.
    assert len(game.recommendations) == 2 * len(markets)
    bets = [rec for rec in game.recommendations if rec.action == "bet"]
    assert {rec.quote.label for rec in bets} == {
        *(f"全场小 {line}" for line in TOTALS),
        "Suns 小 105.5",
    }
    # Their stakes are not cut to the game cap: $47.78 in all, over the $20 a game. The
    # cap is on the rule's two bets (make_calls).
    assert sum(rec.stake for rec in bets) > 2 * 20.0


def test_without_polymarkets_main_lines_no_outcome_is_bought():
    markets, books = polymarket(half_spread=0.05)  # 10-cent books: no line can be read
    own = Own(margin=PM_MARGIN + 6.0, total=pm_total() - 15.0, overtime=OVERTIME)
    result = scan_own(snapshot_of(markets, books), {GAME: own}, 1000.0, simulations=SIMULATIONS)
    (game,) = result.games
    assert game.note == UNREAD and not game.own.readable
    assert game.model == own.model
    assert all(rec.action == "pass" for rec in game.recommendations)
    calls, waiting = make_calls(result, T0, {}, bankroll=1000.0)
    assert (calls, waiting) == ([], 1)


def test_a_game_the_model_could_not_work_out_says_why():
    markets, books = polymarket()
    result = scan_own(snapshot_of(markets, books), {GAME: "球员模型没算出这场"}, 1000.0)
    (game,) = result.games
    assert (game.model, game.note, game.recommendations) == (None, "球员模型没算出这场", [])


def test_each_game_is_recorded_once_with_the_best_spread_and_total():
    markets, books = polymarket()
    # Our model agrees on the margin and has 12 more points: the fair total is 3.6 above.
    own = Own(margin=PM_MARGIN, total=pm_total() + 12.0, overtime=OVERTIME, b2b=-1.0)
    result = scan_own(snapshot_of(markets, books), {GAME: own}, 1000.0, simulations=SIMULATIONS)
    calls, waiting = make_calls(result, T0, {}, bankroll=1000.0)
    assert waiting == 0
    spread, total = calls
    assert (spread.kind, spread.bet) == ("spread", None)
    assert spread.note == "没有扣掉手续费后优势达到 1% 的让分线"
    assert spread.polymarket == pytest.approx(PM_MARGIN, abs=0.2)
    assert spread.model == pytest.approx(PM_MARGIN) and spread.b2b == -1.0
    assert total.kind == "total" and total.bet is not None
    assert total.bet.quote.label.startswith("全场大") and total.note == total.bet.quote.label
    assert total.move == pytest.approx(12.0, abs=0.3)
    assert total.fair == pytest.approx(total.polymarket + W_TOTAL * total.move)
    assert 0.30 <= total.bet.market_prob <= 0.70
    # The best of the overs priced 0.30 to 0.70 by its edge.
    overs = [
        rec
        for rec in result.games[0].recommendations
        if rec.action == "bet" and rec.quote.kind == "total" and 0.30 <= rec.market_prob <= 0.70
    ]
    assert total.bet.edge == max(rec.edge for rec in overs)
    # Recorded games are not recorded again; a game outside the window is not recorded.
    both = {SPREAD_RULE: [GAME], TOTAL_RULE: [GAME]}
    assert make_calls(result, T0, both, bankroll=1000.0) == ([], 0)
    (only,), _ = make_calls(result, T0, {SPREAD_RULE: [GAME]}, bankroll=1000.0)
    assert only.kind == "total"
    assert make_calls(result, TIP - timedelta(minutes=30), {}, bankroll=1000.0) == ([], 0)
    assert make_calls(result, TIP - timedelta(hours=40), {}, bankroll=1000.0) == ([], 0)

    text = markdown(calls, {})
    assert "这次新记录 1 场，记了 1 笔模拟下注：" in text
    row = next(line for line in text.splitlines() if line.startswith("| 太阳 @ 火箭 | 总分"))
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    assert cells[2:4] == [f"{total.polymarket:.1f}", f"{total.model:.1f}"]
    assert cells[5] == total.bet.quote.label


def test_a_cheap_line_beside_a_fair_ladder_is_bought_whatever_the_model_says():
    markets, books = polymarket()
    cheap = f"{GAME}-spread-home-9pt5:0"  # Rockets -9.5, worth about 0.5
    books = {**books, cheap: OrderBook(bids=[Level(0.40, 900)], asks=[Level(0.41, 900)])}
    own = Own(margin=PM_MARGIN, total=pm_total(), overtime=OVERTIME)
    result = scan_own(snapshot_of(markets, books), {GAME: own}, 1000.0, simulations=SIMULATIONS)
    (spread, _total), _ = make_calls(result, T0, {}, bankroll=1000.0)
    assert spread.bet is not None and spread.bet.quote.label == "Rockets -9.5"


#: Two spreads and two totals near the middle, offered well below what they are worth.
CHEAP = {"spread-home-10pt5": 0.38, "spread-home-9pt5": 0.41, "total-219pt5": 0.45,
         "total-221pt5": 0.41}  # fmt: skip


def cheap_lines() -> Scan:
    """A fair ladder with :data:`CHEAP` lines in it, priced by a model that agrees with it."""
    markets, books = polymarket()
    for line, ask in CHEAP.items():
        books[f"{GAME}-{line}:0"] = OrderBook(bids=[Level(ask - 0.01, 900)], asks=[Level(ask, 900)])
    own = Own(margin=PM_MARGIN, total=pm_total(), overtime=OVERTIME)
    return scan_own(snapshot_of(markets, books), {GAME: own}, 1000.0, simulations=SIMULATIONS)


def test_the_game_cap_is_on_the_rules_two_bets_not_on_every_line_that_clears_the_edge():
    result = cheap_lines()
    (game,) = result.games
    # Four lines clear the edge, each at the 1% a bet ($10): $40 in all, twice the 2% a
    # game. The scan no longer cuts them to the cap ...
    bets = {rec.quote.label: rec for rec in game.recommendations if rec.action == "bet"}
    assert set(bets) == {"Rockets -10.5", "Rockets -9.5", "全场大 219.5", "全场大 221.5"}
    assert all(rec.stake == pytest.approx(10.0) for rec in bets.values())
    # ... as it did until 2026-12-14: every one cut by half before the rule picked.
    cut = apply_game_cap(game.recommendations, settings(1000.0))
    assert [rec.stake for rec in cut if rec.action == "bet"] == pytest.approx([5.0] * 4)
    # The rule's two bets, a spread and a total, $20 together: within the cap, whole.
    (spread, total), waiting = make_calls(result, T0, {}, bankroll=1000.0)
    assert waiting == 0
    assert spread.bet == bets["Rockets -10.5"] and total.bet == bets["全场大 219.5"]
    assert (spread.note, total.note) == ("Rockets -10.5", "全场大 219.5")
    table = markdown([spread, total], {})
    assert "| 0.38 |" in table and "| 10.00 |" in table and "| 5.00 |" not in table


def test_the_game_cap_would_cut_the_rules_two_bets_alike(monkeypatch):
    import nbapoly.ownmodel as ownmodel

    result = cheap_lines()
    whole = {rec.quote.label: rec for rec in result.games[0].recommendations}
    # Were the cap 1% a game, the rule's two bets would each be cut by the same share;
    # the other lines that clear the edge are not counted.
    monkeypatch.setattr(ownmodel, "MAX_GAME", ownmodel.MAX_BET)
    (spread, total), _ = make_calls(result, T0, {}, bankroll=1000.0)
    assert (spread.bet.stake, total.bet.stake) == pytest.approx((5.0, 5.0))
    assert spread.bet.shares == pytest.approx(whole["Rockets -10.5"].shares / 2)
    assert total.bet.shares == pytest.approx(whole["全场大 219.5"].shares / 2)
    # A bet cut below the smallest order (here a cap of $3, on a bankroll of 300) is no
    # bet, and says why.
    small = make_calls(result, T0, {}, bankroll=300.0)[0]
    assert [call.bet for call in small] == [None, None]
    assert {call.note for call in small} == {"同场比赛合计仓位超限，按比例缩减后不足最小下单量"}


def stub_player_model(monkeypatch) -> None:
    """Our model: the Rockets by 9.6, as Polymarket has them; 235.6 points, 14 more."""
    import nbapoly.cli as cli

    def run(args, result, snap, book_games, **options):
        views = {
            g.game.slug: (
                g.game,
                SimpleNamespace(
                    margin=9.6, b2b=0.0, sd=14.4, home_win=0.75, game=SimpleNamespace(start=g.start)
                ),
            )
            for g in result.games
            if g.start is not None and g.start > snap.taken_at
        }
        return cli._PlayerRun(views, None, SimpleNamespace(), None)

    monkeypatch.setattr(cli, "_player_model", run)
    monkeypatch.setattr("nbapoly.liveplayers.points", lambda context, view: (122.0, 112.4, 235.6))


def test_scan_own_prices_without_draftkings_and_the_review_settles_the_rule(tmp_path, monkeypatch):
    db = tmp_path / "nbapoly.sqlite"
    stub_player_model(monkeypatch)
    source, espn = scan_inputs()
    argv = ["scan", "--db", str(db), "--own", "--tz", "Asia/Shanghai"]
    status, text = run_with(argv, source, espn)
    assert status == 0
    assert (
        "模拟盘这次记了：第一版已停；自建模型 1 笔；让分新算法 0 笔；单队大小分 0 笔。"
        "全部只记录，不是下注建议。" in text
    )
    assert "这份报告里的价格都按自建模型算，不用 DraftKings" in text
    basis = text.split("## 各场比赛的基准", 1)[1].split("\n## ", 1)[0]
    assert "DraftKings：" not in basis and "博彩公司盘口" not in basis
    (row,) = [line for line in basis.splitlines() if line.startswith("| 12-07 04:30")]
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    assert cells[3] == "主队净胜分 +9.6，总分 235.6"
    section = text.split("## 自建模型模拟盘", 1)[1].split("\n## ", 1)[0]
    assert "| 太阳 @ 火箭 | 让分 |" in section and "| 太阳 @ 火箭 | 总分 |" in section
    with Store(db) as store:
        assert store.bets() == []  # the first version records nothing
        (spread,) = store.totals_b_calls(SPREAD_RULE).values()
        (total,) = store.totals_b_calls(TOTAL_RULE).values()
        (anchor,) = store.anchors(GAME)
    assert spread["token_id"] is None
    assert total["label"].startswith("全场大") and total["model"] == pytest.approx(235.6)
    assert anchor.line.provider == "自建模型"
    assert anchor.margin_gap == pytest.approx(0.0, abs=0.1)

    # The next scan records nothing new and compares with the last own scan.
    _, later = run_with(argv, source, espn, now=NOW + timedelta(hours=3))
    assert "自建模型 0 笔" in later and "之前已记录 1 场" in later
    changes = later.split("## 上次扫描以来的变化", 1)[1].split("\n## ", 1)[0]
    assert "库里还没有这些比赛更早的扫描" not in changes

    rockets_win_by(db, 9)  # 120 to 111: 231 points
    status, review_text = run_with(["review", "--db", str(db)])
    assert status == 0
    settled = review_text.split("## 自建模型模拟盘的成绩", 1)[1]
    assert "让分：记录了 1 场，还没有模拟下注。" in settled
    # The review shows times in UTC unless told otherwise.
    (bet_row,) = [line for line in settled.splitlines() if line.startswith("| 12-06 08:00")]
    line = float(total["label"].removeprefix("全场大 "))
    assert bet_row.strip("|").split("|")[8].strip() == ("赢" if 231 > line else "输")

    # The registered check reads each record's close and result.
    with Store(db) as store:
        assert first_day(store) == date(2026, 12, 6)
        (spread_row,) = check_rows(store, "spread", simulations=20_000)
        (total_row,) = check_rows(store, "total", simulations=20_000)
    # Nothing moved between the two scans: the close is the line at the record, the
    # total's with our model's overtime, as the record has it.
    assert spread_row.close == pytest.approx(spread_row.polymarket, abs=0.1)
    assert total_row.close == pytest.approx(total_row.polymarket, abs=0.1)
    assert (spread_row.result, total_row.result) == (9.0, 231.0)
    assert total_row.gap == pytest.approx(total["model"] - total["polymarket"])
    status, checked = run_with(["own", "test", "--db", str(db)])
    assert status == 0
    assert "比赛日 2026-12-06 到 2027-02-06" in checked
    assert "| 总分 | 1 | 1 | — | — | — | 数据不够 |" in checked
    assert "总分：1 笔，已结算 1 笔" in checked


REPLAYED = "## 工具认为便宜的，后来涨了吗"
FOLLOWED = "## 两个基准不一致时，Polymarket 后来跟了没有"


def opening(text: str, heading: str) -> str:
    """The first paragraph of a section of a report."""
    return text.split(heading, 1)[1].lstrip("\n").split("\n", 1)[0]


def test_the_review_prices_again_only_the_scans_anchored_on_draftkings(tmp_path, monkeypatch):
    db = tmp_path / "nbapoly.sqlite"
    source, espn = scan_inputs()
    for hours in (0, 1):  # DraftKings' line, as before 2026-12-08
        run_with(["scan", "--db", str(db)], source, espn, now=NOW + timedelta(hours=hours))
    stub_player_model(monkeypatch)
    for hours in (2, 3):  # our own model, as since
        argv = ["scan", "--db", str(db), "--own"]
        assert run_with(argv, source, espn, now=NOW + timedelta(hours=hours))[0] == 0
    with Store(db) as store:
        assert len(store.scan_times()) == 4
        assert store.scan_times(excluding="自建模型") == [NOW, NOW + timedelta(hours=1)]
        found = review(store, simulations=20_000)
    assert (found.scans, found.excluded) == (2, 2)
    assert {entry.taken_at for entry in found.entries} == {NOW, NOW + timedelta(hours=1)}
    # The second DraftKings scan stands in for Polymarket's close; our model's anchors after
    # it are no sportsbook line, so neither they nor what they said are followed.
    assert {(f.taken_at, f.source) for f in found.followings} == {(NOW, "scan")}

    status, text = run_with(["review", "--db", str(db)])
    assert status == 0
    assert "复盘了 2 次扫描" in text
    note = (
        "只含 2026-12-08 停用 DraftKings 之前的 2 次扫描；之后的 2 次按自建模型定价，"
        "成绩见“自建模型模拟盘的成绩”。"
    )
    assert opening(text, REPLAYED) == note and opening(text, FOLLOWED) == note
    assert "## 自建模型模拟盘的成绩" in text


def test_a_review_of_our_models_scans_alone_says_there_is_no_scan_to_price_again(
    tmp_path, monkeypatch
):
    db = tmp_path / "nbapoly.sqlite"
    stub_player_model(monkeypatch)
    source, espn = scan_inputs()
    for hours in (0, 3):
        run_with(["scan", "--db", str(db), "--own"], source, espn, now=NOW + timedelta(hours=hours))
    with Store(db) as store:
        found = review(store, simulations=20_000)
    assert (found.scans, found.excluded, found.entries, found.followings) == (0, 2, [], [])

    status, text = run_with(["review", "--db", str(db)])
    assert status == 0
    assert "库里还没有扫描存档" not in text and "复盘了" not in text
    note = (
        "没有可复盘的扫描：这段时间的 2 次扫描都在 2026-12-08 停用 DraftKings 之后，"
        "按自建模型定价，成绩见“自建模型模拟盘的成绩”。"
    )
    assert opening(text, REPLAYED) == note and opening(text, FOLLOWED) == note
    assert "这段时间里第一版没有记过模拟下注。" in text
    assert "## 自建模型模拟盘的成绩" in text


def test_the_check_judges_each_kind_by_the_slope_of_results_on_the_gap():
    rng = np.random.default_rng(3)
    rows = []
    for i in range(420):
        start = datetime(2026, 12, 9, 1, tzinfo=timezone.utc) + timedelta(days=i // 7)
        gap = float(rng.normal(0.0, 5.0))
        result = 220.0 + 0.5 * gap + float(rng.normal(0.0, 3.0))
        rows.append(
            CheckRow(f"g{i}", start, start - timedelta(hours=5), 220.0, 220.0 + gap, None, result)
        )
    slope = results_slope(rows)
    assert slope.games == 420 and slope.days == 60
    assert slope.slope == pytest.approx(0.5, abs=0.05) and slope.t > MIN_T
    # The fair value takes 30% of the gap: closer to these results than Polymarket.
    games, fair, polymarket, model = misses(rows, "total")
    assert games == 420 and fair < polymarket
    # The first look ends on 2027-02-06, later by as many days as the records began
    # after 2026-12-15.
    assert first_look(date(2026, 12, 8)) == LAST_DAY == date(2027, 2, 6)
    assert first_look(date(2026, 12, 20)) == date(2027, 2, 11)


def test_own_will_not_run_beside_the_rules_that_use_draftkings():
    status, text = run_with(["scan", "--own", "--spreads-paper"])
    assert status == 2
    assert "--spreads-paper 要用 DraftKings，不能和 --own 一起用" in text


def test_own_test_reports_the_check_again_for_each_stretch_of_recording_time(tmp_path):
    from records import fill

    from nbapoly.ownmodel import check_markdown
    from nbapoly.recordtest import SPLIT_HEADING

    db = tmp_path / "nbapoly.sqlite"
    with Store(db) as store:
        fill(store)  # made up: 9 games recorded before the neutral-site fix, 15 after
    status, text = run_with(["own", "test", "--db", str(db)])
    assert status == 0
    registered, split = text.split("\n\n" + SPLIT_HEADING + "\n")
    # The registered check comes first, as it is on its own.
    with Store(db) as store:
        assert registered == check_markdown(store, date(2026, 12, 8), LAST_DAY)
        rows = check_rows(store, "total")
    assert "| 让分 | 24 | 21 | 7 |" in registered
    assert "起用时间待补" not in split and "不参与结论" in split
    before, between, *later = split.split("\n### ")[1:]
    assert before.startswith("2026-12-10 19:49 UTC 之前记下的")
    assert "| 让分 | 9 | 9 | 3 |" in before and "| 总分 | 9 | 9 | 3 |" in before
    assert between.startswith("2026-12-10 19:49 UTC 起、2026-12-16 05:50 UTC 之前记下的")
    assert "| 让分 | 15 | 12 | 4 |" in between
    # The made-up records all come before the first scan on PR 13's and PR 14's code.
    rostered, since = later
    assert rostered.startswith("2026-12-16 05:50 UTC 起、2026-12-25 01:49 UTC 之前记下的")
    assert since.startswith("2026-12-25 01:49 UTC 起记下的")
    assert all("这段时间没有记录的比赛。" in part for part in later)
    # The same numbers as the check's, on the stretch's records; no verdicts.
    fixed = datetime(2026, 12, 10, 19, 49, 18, tzinfo=timezone.utc)
    merged = datetime(2026, 12, 16, 5, 50, 4, tzinfo=timezone.utc)
    slope = results_slope([row for row in rows if fixed <= row.taken_at < merged])
    assert (
        f"| 总分 | 15 | 12 | 4 | {slope.slope:+.3f} ± {slope.error:.3f} | {slope.t:+.2f} |"
        in between
    )
    assert "达标" not in split and "场次不够" not in split
    assert split.count("模拟盘（只记录，按卖价）：让分：") == 2
