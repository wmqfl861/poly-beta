from datetime import timedelta
from zoneinfo import ZoneInfo

import pytest
from boxes import settled
from test_scan import GAME, SIMULATIONS, T0, TIP, snapshot_of, sportsbook_game, suns_rockets
from test_scan_report import SCORER_DOUBTFUL

from nbapoly import Level, OrderBook, Store, livespreads, scan, withplayers
from nbapoly.scoredist import ScoreModel

TZ = ZoneInfo("Asia/Shanghai")


def test_a_line_moves_its_share_of_the_way_to_the_model_and_keeps_its_total():
    model = ScoreModel(mu_home=115.0, mu_away=105.0)
    moved = withplayers.pulled(model, 20.0)
    assert moved.mu_home - moved.mu_away == pytest.approx(10.0 + withplayers.PULL * 10.0)
    assert moved.mu_home + moved.mu_away == pytest.approx(220.0)
    assert (moved.sd_home, moved.rho) == (model.sd_home, model.rho)
    assert withplayers.pulled(model, 10.0) == model
    back = withplayers.pulled(model, 0.0, pull=0.5)
    assert (back.mu_home, back.mu_away) == pytest.approx((112.5, 107.5))


@pytest.fixture(scope="module")
def priced():
    markets, books = suns_rockets(team_totals=(("hou", 115.5), ("phx", 105.5)))
    snap = snapshot_of(markets, books)
    return snap, scan(snap, [sportsbook_game()], simulations=SIMULATIONS)


def variant(snap, result, margins):
    return withplayers.first_version(
        result, snap.markets, snap.books, margins, scan_settings(), simulations=SIMULATIONS
    )


def scan_settings():
    from nbapoly.recommend import Settings

    return Settings()


def by_label(game):
    return {rec.quote.label: rec for rec in game.recommendations}


def test_the_first_version_with_the_model_moves_spreads_and_team_totals_not_game_totals(priced):
    snap, result = priced
    (original,) = result.games
    (moved,) = variant(snap, result, {GAME: 25.0}).games  # the model: Rockets by 25
    before, after = by_label(original), by_label(moved)
    assert set(before) == set(after)
    shift = withplayers.PULL * (25.0 - (original.model.mu_home - original.model.mu_away))
    assert moved.model.mu_home - moved.model.mu_away == pytest.approx(
        original.model.mu_home - original.model.mu_away + shift
    )
    assert moved.market_model is not None
    kinds = {"spread": 0, "total": 0, "team_total": 0}
    for label, rec in before.items():
        kinds[rec.quote.kind] += 1
        if label.startswith(("Rockets -", "Rockets 大", "Suns 小")):
            assert after[label].model_prob > rec.model_prob  # the home side scores more
        elif label.startswith(("Suns +", "Suns 大", "Rockets 小")):
            assert after[label].model_prob < rec.model_prob
        else:  # the game total stays, but for fewer close games going to overtime
            assert label.startswith("全场")
            assert after[label].model_prob == pytest.approx(rec.model_prob, abs=0.005)
    assert kinds == {"spread": 16, "total": 14, "team_total": 4}


def test_with_the_model_on_the_lines_nothing_moves(priced):
    snap, result = priced
    (original,) = result.games
    margin = original.model.mu_home - original.model.mu_away
    (moved,) = variant(snap, result, {GAME: margin}).games
    # Polymarket's anchor still moves its share toward the model, a hair here.
    assert moved.model == original.model
    for label, rec in by_label(original).items():
        assert by_label(moved)[label].model_prob == pytest.approx(rec.model_prob, abs=0.01)


def test_a_game_the_model_has_no_view_of_is_not_priced(priced):
    snap, result = priced
    assert variant(snap, result, {}).games == []
    assert variant(snap, result, {"nba-bos-nyk-2026-12-06": 3.0}).games == []


def test_a_cheap_line_on_the_models_side_is_bought_and_held_as_the_first_version_holds():
    markets, books = suns_rockets()
    cheap = f"{GAME}-spread-home-19pt5:0"
    books = {**books, cheap: OrderBook(bids=[Level(0.12, 900)], asks=[Level(0.13, 900)])}
    snap = snapshot_of(markets, books)
    result = scan(snap, [sportsbook_game()], simulations=SIMULATIONS)
    (bet,) = variant(snap, result, {GAME: 15.0}).bets
    (first,) = result.bets
    assert bet.quote.label == first.quote.label == "Rockets -19.5"
    assert bet.model_prob > first.model_prob  # the model has the Rockets winning by more
    assert variant(snap, result, {GAME: -5.0}).bets == [] or (
        variant(snap, result, {GAME: -5.0}).bets[0].model_prob < first.model_prob
    )
    held = scan(
        snap,
        [sportsbook_game()],
        simulations=SIMULATIONS,
        rotations=settled("hou", "phx"),
        injuries=SCORER_DOUBTFUL,
    )
    (game,) = variant(snap, held, {GAME: 15.0}).games
    assert game.held and game.held_reason == held.games[0].held_reason
    assert [rec for rec in game.recommendations if rec.action == "bet"] == []


def test_its_bets_are_kept_under_its_own_rule_apart_from_the_first_versions():
    markets, books = suns_rockets()
    cheap = f"{GAME}-spread-home-19pt5:0"
    books = {**books, cheap: OrderBook(bids=[Level(0.12, 900)], asks=[Level(0.13, 900)])}
    snap = snapshot_of(markets, books)
    result = scan(snap, [sportsbook_game()], simulations=SIMULATIONS)
    moved = variant(snap, result, {GAME: 15.0})
    with Store(":memory:") as store:
        withplayers.record(store, moved)
        store.record_bets(result.bets, result.taken_at)
        (logged,) = store.rule_bets(withplayers.FIRST_RULE)
        assert store.rule_bets("other") == []
        assert len(store.bets()) == 1
        assert (logged.token_id, logged.taken_at, logged.held) == (cheap, T0, None)
        assert logged.final_prob == pytest.approx(moved.bets[0].final_prob)
        assert store.rule_bets(withplayers.FIRST_RULE, game=GAME) == [logged]
        text = withplayers.first_results_markdown(store, TZ)
    assert text.startswith(withplayers.FIRST_REVIEW_HEADING)
    assert "Rockets -19.5" in text and "共 1 注" in text


def test_the_section_shows_its_bets_and_how_far_each_game_moved():
    markets, books = suns_rockets()
    cheap = f"{GAME}-spread-home-19pt5:0"
    books = {**books, cheap: OrderBook(bids=[Level(0.12, 900)], asks=[Level(0.13, 900)])}
    snap = snapshot_of(markets, books)
    result = scan(snap, [sportsbook_game()], simulations=SIMULATIONS)
    moved = variant(snap, result, {GAME: 15.0})
    text = withplayers.first_markdown(moved, result, {GAME: 15.0}, TZ)
    assert text.startswith(withplayers.FIRST_HEADING)
    assert "**这是模拟盘，不是下注建议。**" in text
    assert "Rockets -19.5" in text and "也买了" in text
    assert "火箭 -15.0" in text  # the player model's margin, as a handicap
    assert withplayers.FIRST_RULE_TEXT in text
    quiet = withplayers.first_markdown(scan_moved(result), result, {}, TZ)
    assert "这次没有新的模拟下注" in quiet and "有 1 场球员模型这次算不出" in quiet
    failed = withplayers.first_markdown(scan_moved(result), result, {}, TZ, problem="OSError: x")
    assert "球员模型这次没算成，这一版没有定价：OSError: x" in failed
    assert "第一版这次记了、这一版没记的" not in failed


def scan_moved(result):
    from nbapoly.scan import Scan

    return Scan(taken_at=result.taken_at, games=[])


# --- following DraftKings with the player model ---------------------------------------------


def spreads_scan(margin_shift):
    markets, books = suns_rockets(margin_shift=margin_shift)
    snap = snapshot_of(markets, books)
    return snap, scan(snap, [sportsbook_game()], simulations=SIMULATIONS)


def spreads_calls(snap, result, players, now=T0, called=()):
    return livespreads.make_calls(
        result.games,
        snap.markets,
        snap.books,
        now,
        called,
        simulations=SIMULATIONS,
        players=players,
        pull=withplayers.PULL,
    )


def test_following_draftkings_with_the_model_follows_the_moved_line():
    snap, result = spreads_scan(-1.5)  # Polymarket 1.5 points short of DraftKings' Rockets -9.5
    (plain,), _ = livespreads.make_calls(
        result.games, snap.markets, snap.books, T0, (), simulations=SIMULATIONS
    )
    (call,), unclaimed = spreads_calls(snap, result, {GAME: 19.5})
    assert unclaimed.total == 0
    assert call.model == pytest.approx(9.5 + withplayers.PULL * 10.0)
    assert call.polymarket == pytest.approx(plain.polymarket)
    assert call.move == pytest.approx(plain.move + withplayers.PULL * 10.0)
    assert call.side == "home" and call.bet is not None
    assert (
        call.bet.model_prob > plain.bet.model_prob or call.bet.quote.label != plain.bet.quote.label
    )


def test_the_model_can_cancel_a_gap_or_open_one():
    snap, result = spreads_scan(-1.5)
    # The model has the Rockets by 0.5: DraftKings' 9.5 moves to 8.33, 0.33 from Polymarket's 8.0.
    calls, unclaimed = spreads_calls(snap, result, {GAME: 0.5})
    assert calls == [] and unclaimed == livespreads.Unclaimed(close=1)
    snap, result = spreads_scan(-0.6)  # too close for the original rule ...
    plain, _ = livespreads.make_calls(
        result.games, snap.markets, snap.books, T0, (), simulations=SIMULATIONS
    )
    assert plain == []
    (call,), _ = spreads_calls(snap, result, {GAME: 15.0})  # ... but not once the model pulls
    assert call.side == "home" and call.move >= livespreads.THRESHOLD


def test_a_game_without_the_models_margin_is_not_called():
    snap, result = spreads_scan(-1.5)
    calls, unclaimed = spreads_calls(snap, result, {})
    assert calls == [] and unclaimed == livespreads.Unclaimed(unmodelled=1)
    assert spreads_calls(snap, result, {GAME: 19.5}, called=[GAME]) == ([], livespreads.Unclaimed())
    late = TIP - timedelta(minutes=30)
    assert spreads_calls(snap, result, {GAME: 19.5}, now=late)[0] == []


def test_its_section_and_review_name_the_moved_line():
    snap, result = spreads_scan(-1.5)
    calls, unclaimed = spreads_calls(snap, result, {GAME: 19.5})
    text = withplayers.spreads_markdown(calls, unclaimed, {}, snap.books, T0, TZ)
    assert text.startswith(withplayers.SPREADS_HEADING)
    assert "Polymarket 主盘 → DK+球员模型" in text and withplayers.SPREADS_RULE_TEXT in text
    missing = withplayers.spreads_markdown([], livespreads.Unclaimed(unmodelled=2), {}, {}, T0, TZ)
    assert "2 场球员模型这次算不出" in missing
    with Store(":memory:") as store:
        assert withplayers.spreads_results_markdown(store, TZ) is None
        store.record_totals_b_call(calls[0], withplayers.SPREADS_RULE)
        assert store.totals_b_calls(livespreads.RULE) == {}
        review = withplayers.spreads_results_markdown(store, TZ)
    assert review is not None and review.startswith(withplayers.SPREADS_REVIEW_HEADING)
    assert "其中 1 场记了模拟下注" in review


def test_player_margins_are_kept_scan_by_scan():
    with Store(":memory:") as store:
        store.record_player_margins(T0, [(GAME, TIP, 7.5, 14.6, 0.70)])
        store.record_player_margins(T0 + timedelta(hours=2), [(GAME, TIP, 6.0, 14.4, 0.66)])
        rows = store.player_margins(GAME)
        assert store.player_margins("nba-bos-nyk-2026-12-06") == []
    assert [row["margin"] for row in rows] == [7.5, 6.0]
    assert rows[0]["start"] == TIP.isoformat() and rows[1]["home_win"] == 0.66


def test_with_the_models_total_the_game_total_moves_its_share_too():
    model = ScoreModel(mu_home=115.0, mu_away=105.0)
    moved = withplayers.pulled(model, 10.0, 240.0)
    assert moved.mu_home + moved.mu_away == pytest.approx(220.0 + withplayers.PULL_TOTAL * 20.0)
    assert moved.mu_home - moved.mu_away == pytest.approx(10.0)


def test_the_first_version_with_the_models_total_moves_game_and_team_totals(priced):
    snap, result = priced
    (original,) = result.games
    total = original.model.mu_home + original.model.mu_away
    margin = original.model.mu_home - original.model.mu_away
    (moved,) = withplayers.first_version(
        result,
        snap.markets,
        snap.books,
        {GAME: margin},
        scan_settings(),
        totals={GAME: total + 30.0},
        simulations=SIMULATIONS,
    ).games
    assert moved.model.mu_home + moved.model.mu_away == pytest.approx(
        total + withplayers.PULL_TOTAL * 30.0
    )
    before, after = by_label(original), by_label(moved)
    for label, rec in before.items():
        if "大" in label:
            assert after[label].model_prob > rec.model_prob
        elif "小" in label:
            assert after[label].model_prob < rec.model_prob
    text = withplayers.first_markdown(
        withplayers.first_version(
            result, snap.markets, snap.books, {GAME: margin}, scan_settings(),
            totals={GAME: total + 30.0}, simulations=SIMULATIONS,
        ),
        result,
        {GAME: margin},
        TZ,
        totals={GAME: total + 30.0},
    )  # fmt: skip
    assert f"| {total:.1f} → {total + 3.0:.1f} | {total + 30.0:.1f} |" in text


def test_the_totals_versions_section_and_review_say_what_they_are():
    from test_livetotals import NOW, fixed_model, totals_ladder

    from nbapoly import livetotals
    from nbapoly.livetotals import Skipped

    text = withplayers.totals_markdown(
        [], [Skipped(scan_moved_game(), TIP, "球员模型这次算不出这场的总分")], {}, {}, T0, TZ
    )
    assert text.startswith(withplayers.TOTALS_HEADING)
    assert withplayers.TOTALS_INTRO in text and withplayers.TOTALS_RULE_TEXT in text
    assert "球员模型这次算不出这场的总分" in text
    markets, books = totals_ladder(217.0)
    calls, _ = livetotals.make_calls(livetotals.due(markets, NOW), books, fixed_model(223.0), NOW)
    with Store(":memory:") as store:
        assert withplayers.totals_results_markdown(store, TZ) is None
        store.record_totals_b_call(calls[0], withplayers.TOTALS_RULE)
        assert store.totals_b_calls(livetotals.RULE) == {}
        review = withplayers.totals_results_markdown(store, TZ)
    assert review is not None and review.startswith(withplayers.TOTALS_REVIEW_HEADING)
    assert "都还没结束" in review


def scan_moved_game():
    from nbapoly.polymarket import Game

    return Game(slug=GAME, away="phx", home="hou", date="2026-12-06")


# --- the registered comparison ------------------------------------------------------------

DAY0 = T0.replace(hour=0, minute=30) + timedelta(days=2)  # a tip-off in the window's first days


def settled_bet(day: int, beat: float | None, won: bool | None, *, game: str = "g", stake=10.0):
    """A settled paper bet bought at 0.50 a share, ``day`` days after DAY0."""
    from types import SimpleNamespace

    shares = stake / 0.5
    profit = None if won is None else (shares - stake if won else -stake)
    bet = SimpleNamespace(stake=stake, shares=shares, game=f"{game}{day}")
    return SimpleNamespace(
        bet=bet, start=DAY0 + timedelta(days=day), beat_close=beat, profit=profit
    )


def test_a_side_weighs_its_bets_by_stake_and_counts_its_days():
    bets = [settled_bet(0, 0.02, True), settled_bet(1, -0.01, False), settled_bet(2, None, None)]
    found = withplayers.side(bets)
    assert (found.bets, found.settled, found.staked, found.profit) == (3, 2, 20.0, 0.0)
    assert found.per_dollar == 0.0 and found.profit_error > 0
    assert found.priced == 2 and found.edge == pytest.approx(0.005)
    assert list(found.by_day.values()) == pytest.approx([20 * 0.02, 20 * -0.01])


def test_a_version_is_better_only_with_a_higher_edge_enough_bets_and_t_over_the_bar():
    original = [settled_bet(d, 0.0 + 0.002 * (d % 3 - 1), d % 2 == 0) for d in range(20)]
    version = [settled_bet(d, 0.03 + 0.004 * (d % 5 - 2), d % 2 == 0) for d in range(20)]
    found = withplayers.pair("总分新模型", original, version)
    assert found.days == 20 and found.enough
    assert found.difference == pytest.approx(20 * 0.03, abs=0.02) and found.t > 2.33
    assert found.better
    assert not withplayers.pair("x", original[:10], version[:10]).enough  # 20 settled bets
    assert not withplayers.pair("x", original[:10], version[:10]).better
    assert not withplayers.pair("x", version, original).better  # the version's edge is lower
    flat = [settled_bet(d, 0.03 * (1 if d % 2 else -1), True) for d in range(20)]
    assert not withplayers.pair("x", original, flat).better  # no clear daily difference


def test_only_bets_the_version_could_have_judged_count_and_only_on_the_windows_games():
    from types import SimpleNamespace

    at = T0
    kept = SimpleNamespace(game="nba-phx-hou-2026-12-06", taken_at=at)
    dropped = SimpleNamespace(game="nba-phx-hou-2026-12-06", taken_at=at + timedelta(hours=2))
    other = SimpleNamespace(game="nba-lal-bos-2026-12-06", taken_at=at)
    modelled = {("nba-phx-hou-2026-12-06", at), ("nba-lal-bos-2026-12-07", at)}
    assert withplayers.counted([kept, dropped, other], modelled) == [kept]
    early, late = settled_bet(0, 0.0, True), settled_bet(80, 0.0, True)
    first, last = (DAY0 - timedelta(hours=8)).date(), (DAY0 + timedelta(days=60)).date()
    assert withplayers.in_window([early, late], first, last) == [early]


def test_one_sided_bets_and_the_totals_movement_models_are_shown_on_the_side():
    from nbapoly.espn import BookLine, EspnGame

    a = [settled_bet(0, 0.02, True, game="a"), settled_bet(1, 0.01, True, game="b")]
    b = [settled_bet(1, 0.04, True, game="b")]
    found = withplayers.pair("x", a, b)
    assert found.only_original == (1, pytest.approx(0.02)) and found.only_version[0] == 0

    def call(slug, start, move, polymarket):
        return {"start": start.isoformat(), "move": move, "polymarket": polymarket}

    games, original, version = [], {}, {}
    for i, close in enumerate((221.0, 214.0, 230.0, 209.5)):
        start = DAY0 + timedelta(days=i)
        slug = f"nba-phx-hou-{start:%Y-%m-%d}"
        games.append(
            EspnGame(f"40{i}", start, 2027, 2, "hou", "phx", False, "STATUS_FINAL", True,
                     line=BookLine("DraftKings", -3.5, close))
        )  # fmt: skip
        original[slug] = call(slug, start, [1.0, -0.5, 0.2, 0.1][i], 220.0)
        version[slug] = call(slug, start, [0.8, -1.2, 2.0, -1.5][i], 220.0)
    first, last = (DAY0 - timedelta(days=1)).date(), (DAY0 + timedelta(days=9)).date()
    n, before, after = withplayers.moves(original, version, games, first, last)
    assert n == 4 and after > 0.9 and before < after
    assert withplayers.moves(original, {}, games, first, last)[0] == 0


def test_the_comparison_judges_pairs_only_once_the_player_models_test_has_passed():
    from nbapoly.recordtest import Slope

    good = [settled_bet(d, 0.03 + 0.004 * (d % 5 - 2), d % 2 == 0) for d in range(20)]
    plain = [settled_bet(d, 0.0 + 0.002 * (d % 3 - 1), d % 2 == 0) for d in range(20)]
    pairs = [
        withplayers.pair("第一版", plain[:5], good[:5]),
        withplayers.pair("总分新模型", plain, good),
        withplayers.pair("让分跟 DraftKings", good, plain),
    ]
    first, last = DAY0.date(), (DAY0 + timedelta(days=60)).date()
    text = withplayers.comparison_markdown(
        Slope(400, 60, 0.15, 0.04), 400, pairs, (30, 0.15, 0.2), first, last
    )
    assert "**通过**" in text
    rows = {line.split("|")[1].strip(): line for line in text.splitlines() if "| 不" in line
            or "| 样本" in line or "| 并行版本更好" in line or "| 没有更好" in line}  # fmt: skip
    assert "样本不够" in rows["第一版"]
    assert "并行版本更好：问 Ak" in rows["总分新模型"]
    assert "没有更好" in rows["让分跟 DraftKings"]
    assert "原规则 0.150，+球员模型 0.200" in text
    failed = withplayers.comparison_markdown(
        Slope(400, 60, 0.05, 0.04), 400, pairs, (0, float("nan"), float("nan")), first, last
    )
    assert "**没过**" in failed and failed.count("不判（主检验没过）") == 3
    assert "并行版本更好" not in failed
    later = withplayers.comparison_markdown(None, 12, pairs, (0, 0.0, 0.0), first, last)
    assert "延后" in later and later.count("不判（延后）") == 3


def test_the_pairs_name_the_rules_the_scans_keep():
    from nbapoly import livetotals

    rules = {original for _, original, _ in withplayers.PAIRS}
    assert rules == {"bets", livetotals.RULE, livespreads.RULE}
    assert [version for *_, version in withplayers.PAIRS] == [
        withplayers.FIRST_RULE,
        withplayers.TOTALS_RULE,
        withplayers.SPREADS_RULE,
    ]
