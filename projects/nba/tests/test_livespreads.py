from dataclasses import replace
from datetime import timedelta
from zoneinfo import ZoneInfo

import pytest
from boxes import settled
from test_scan_report import SCORER_DOUBTFUL
from test_scan import GAME, SIMULATIONS, T0, TIP, snapshot_of, sportsbook_game, suns_rockets

from nbapoly import Level, OrderBook, Store, livespreads, scan
from nbapoly.report import PAPER_HEADING, PAPER_NOTE, add_paper_section


def scanned(margin_shift: float, **options):
    """Suns at Rockets, with Polymarket's ladder ``margin_shift`` points better for the Rockets."""
    markets, books = suns_rockets(margin_shift=margin_shift)
    snap = snapshot_of(markets, books)
    return snap, scan(snap, [sportsbook_game()], simulations=SIMULATIONS, **options)


def calls_at(snap, result, now=T0, called=()):
    return livespreads.make_calls(
        result.games, snap.markets, snap.books, now, called, simulations=SIMULATIONS
    )


def test_a_point_or_more_away_buys_the_draftkings_side_at_the_ask():
    snap, result = scanned(-1.5)  # Polymarket has the Rockets 1.5 points worse than DraftKings
    (call,), unclaimed = calls_at(snap, result)
    assert unclaimed.total == 0
    assert call.side == "home" and call.model == 9.5
    assert call.polymarket == pytest.approx(8.0, abs=0.2) and call.move == pytest.approx(
        1.5, abs=0.2
    )
    bet = call.bet
    assert bet is not None and bet.quote.label.startswith("Rockets -")
    assert call.note == bet.quote.label
    assert bet.avg_price == bet.quote.book.best_ask  # the ask, not the middle
    assert bet.edge >= livespreads.MIN_EDGE
    assert 0 < bet.stake <= 10.0 + 1e-9  # at most 1% of the 1,000 bankroll
    assert 0.30 <= bet.quote.book.mid <= 0.70


def test_less_than_a_point_apart_is_left_for_a_later_scan():
    snap, result = scanned(0.6)
    calls, unclaimed = calls_at(snap, result)
    assert calls == [] and unclaimed == livespreads.Unclaimed(close=1)


def test_a_game_is_called_once_and_only_from_36_hours_to_1_hour_before():
    snap, result = scanned(1.5)
    assert calls_at(snap, result, called=[GAME]) == ([], livespreads.Unclaimed())
    assert calls_at(snap, result, now=TIP - timedelta(minutes=50))[0] == []
    assert calls_at(snap, result, now=TIP - timedelta(hours=37))[0] == []
    (call,), _ = calls_at(snap, result, now=TIP - timedelta(hours=35))
    assert call.side == "away" and call.bet is not None
    assert call.bet.quote.label.startswith("Suns +")


def test_a_game_waiting_on_a_player_is_not_called():
    snap, result = scanned(1.5, rotations=settled("hou", "phx"), injuries=SCORER_DOUBTFUL)
    calls, unclaimed = calls_at(snap, result)
    assert calls == [] and unclaimed == livespreads.Unclaimed(waiting=1)


def test_a_call_with_no_line_worth_buying_is_kept_without_a_bet():
    markets, books = suns_rockets(margin_shift=1.5)
    plain = snapshot_of(markets, books)
    wide = dict(books)
    for market in plain.markets:
        for outcome in market.outcomes:
            if market.kind == "spread" and outcome.team == "away":
                mid = books[outcome.token_id].mid
                wide[outcome.token_id] = OrderBook(
                    bids=[Level(round(mid - 0.04, 3), 500)], asks=[Level(round(mid + 0.04, 3), 500)]
                )
    snap = snapshot_of(markets, wide)
    result = scan(snap, [sportsbook_game()], simulations=SIMULATIONS)
    (call,), _ = calls_at(snap, result)
    assert call.bet is None and call.side == "away"
    assert call.note.startswith("Suns +")


def test_calls_are_kept_under_their_own_rule_with_or_without_a_bet():
    snap, result = scanned(1.5)
    (call,), _ = calls_at(snap, result)
    assert call.bet is not None
    other = replace(call.game, slug="nba-phx-hou-2026-12-08")
    with Store(":memory:") as store:
        store.record_totals_b_call(call, livespreads.RULE)
        store.record_totals_b_call(replace(call, game=other, bet=None, note="x"), livespreads.RULE)
        rows = store.totals_b_calls(livespreads.RULE)
        assert store.totals_b_calls("paper-1pt") == {}
    assert rows[GAME]["token_id"] == call.bet.quote.token_id and rows[GAME]["b2b"] == 0.0
    assert rows[GAME]["move"] == pytest.approx(call.move)
    assert rows[other.slug]["token_id"] is None and rows[other.slug]["note"] == "x"
    (logged,) = livespreads.logged_bets(rows)
    assert (logged.game, logged.kind, logged.held) == (GAME, "spread", None)
    assert logged.cost_per_share == pytest.approx(call.bet.stake / call.bet.shares)


def test_the_section_says_it_is_paper_and_unproven():
    snap, result = scanned(1.5)
    calls, unclaimed = calls_at(snap, result)
    text = livespreads.markdown(calls, unclaimed, {}, snap.books, T0, ZoneInfo("Asia/Shanghai"))
    assert text.startswith(livespreads.HEADING)
    assert "**这是模拟盘，不是下注建议，也没有被证明有用。**" in text
    assert "docs/results/spreads-ask.md" in text and "规则：每场比赛只记一次" in text
    failed = livespreads.markdown(
        [], livespreads.Unclaimed(), {}, {}, T0, ZoneInfo("UTC"), problem="ValueError: x"
    )
    assert "这次没算成：ValueError: x" in failed and "这次没有新的模拟下注" not in failed


def test_paper_sections_follow_one_another_and_the_summary_counts_each():
    text = (
        "# 扫描\n\n检查了 1 场比赛的 9 个可买结果。模拟盘这次记了：第一版 0 笔。"
        + PAPER_NOTE
        + f"\n\n{PAPER_HEADING}\n\n没有。\n\n## 等消息的比赛\n\n…\n"
    )
    text = add_paper_section(
        text, "## 总分新模型模拟盘（只记录，不建议下注）\n\n一", "总分新模型", 2
    )
    text = add_paper_section(text, livespreads.HEADING + "\n\n二", "让分跟 DraftKings", 1)
    assert text.split("\n")[2] == (
        "检查了 1 场比赛的 9 个可买结果。模拟盘这次记了：第一版 0 笔；总分新模型 2 笔；"
        "让分跟 DraftKings 1 笔。" + PAPER_NOTE
    )
    assert (
        text.index(PAPER_HEADING)
        < text.index("## 总分新模型")
        < text.index("## 让分模拟盘")
        < text.index("## 等消息的比赛")
    )
