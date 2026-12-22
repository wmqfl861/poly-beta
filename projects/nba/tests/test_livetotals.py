from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from statistics import NormalDist

import numpy as np
import pytest
from samples import FEE_FIELDS

from nbapoly import Level, OrderBook, Store, parse_market
from nbapoly import gate2, gatetotals, livetotals
from nbapoly.gamemodel import GameRow, HistoryData
from nbapoly.injuryreport import Entry, InjuryArchive, Report, known_slot, previous_slot
from nbapoly.livetotals import LIVE, Forecasts

NOW = datetime(2026, 12, 6, 20, 30, tzinfo=timezone.utc)
TIP = datetime(2026, 12, 7, 0, 0, tzinfo=timezone.utc)
SLUG = "nba-lac-min-2026-12-06"
LINES = (214.5, 216.5, 217.5, 218.5, 219.5, 220.5, 222.5, 224.5)


def _pt(line: float) -> str:
    whole, half = divmod(round(abs(line) * 10), 10)
    return f"{whole}pt{half}"


def totals_ladder(centre: float, *, half_spread: float = 0.005, start: datetime = TIP, slug=SLUG):
    """Game-total markets priced as a normal total around ``centre`` (17.5 points wide)."""
    markets, books = [], {}
    for line in LINES:
        over = 1.0 - NormalDist(centre, gatetotals.TOTAL_SD).cdf(line)
        market_slug = f"{slug}-total-{_pt(line)}"
        tokens = [f"{market_slug}:over", f"{market_slug}:under"]
        raw = {
            **FEE_FIELDS,
            "slug": market_slug,
            "clobTokenIds": tokens,
            "question": f"Clippers vs. Timberwolves: O/U {line:g}",
            "sportsMarketType": "totals",
            "line": line,
            "outcomes": ["Over", "Under"],
            "gameStartTime": start.strftime("%Y-%m-%d %H:%M:%S+00"),
        }
        markets.append(parse_market(raw))
        bid, ask = round(over - half_spread, 3), round(over + half_spread, 3)
        books[tokens[0]] = OrderBook(bids=[Level(bid, 5_000)], asks=[Level(ask, 5_000)])
        books[tokens[1]] = OrderBook(
            bids=[Level(round(1 - ask, 3), 5_000)], asks=[Level(round(1 - bid, 3), 5_000)]
        )
    return markets, books


def fixed_model(total: float, *, weights=(0.0, 0.5, 0.0), b2b: float = 0.0, slug=SLUG):
    def model(games):
        return Forecasts({LIVE + slug: (total, b2b)}, np.array(weights), 500, date(2026, 12, 5))

    return model


def test_fair_chance_is_even_at_the_centre_and_symmetric():
    assert livetotals.fair_over(220.5, 220.5) == pytest.approx(0.5)
    assert livetotals.fair_over(218.5, 220.5) == pytest.approx(
        1 - livetotals.fair_over(222.5, 220.5)
    )


def test_polymarket_total_is_read_from_the_tight_central_lines():
    markets, books = totals_ladder(219.3)
    assert livetotals.polymarket_total(markets, books) == pytest.approx(219.3, abs=0.1)


def test_wide_books_are_not_read():
    markets, books = totals_ladder(219.3, half_spread=0.05)
    assert livetotals.polymarket_total(markets, books) is None


def test_a_game_is_due_from_36_to_1_hours_before_tip_off_and_only_once():
    markets, _ = totals_ladder(219.3)
    assert [g.slug for g, _, _ in livetotals.due(markets, NOW)] == [SLUG]
    assert livetotals.due(markets, NOW, called=[SLUG]) == []
    assert livetotals.due(markets, TIP - timedelta(minutes=30)) == []
    assert livetotals.due(markets, TIP - timedelta(hours=37)) == []
    assert livetotals.due(markets, TIP - timedelta(hours=35)) != []


def test_a_large_predicted_move_is_a_bet_on_that_side():
    markets, books = totals_ladder(217.0)
    due = livetotals.due(markets, NOW)
    calls, skipped = livetotals.make_calls(due, books, fixed_model(223.0), NOW)
    assert skipped == []
    (call,) = calls
    assert call.move == pytest.approx(0.5 * (223.0 - call.polymarket))
    assert call.side == "over" and call.bet is not None
    assert call.bet.quote.label.startswith("全场大")
    assert call.bet.taker_limit >= call.bet.quote.book.best_ask
    assert 0 < call.bet.stake <= 1000 * livetotals.MAX_BET + 1e-6  # the trial's small stakes
    line = float(call.bet.quote.label.split()[-1])
    assert call.bet.final_prob == pytest.approx(livetotals.fair_over(line, call.close))


def test_under_when_the_model_is_below_polymarket():
    markets, books = totals_ladder(225.0)
    calls, _ = livetotals.make_calls(livetotals.due(markets, NOW), books, fixed_model(218.0), NOW)
    assert calls[0].side == "under" and calls[0].bet.quote.label.startswith("全场小")


def test_a_small_predicted_move_is_no_bet_and_says_why():
    markets, books = totals_ladder(219.0)
    calls, _ = livetotals.make_calls(livetotals.due(markets, NOW), books, fixed_model(220.5), NOW)
    (call,) = calls
    assert call.move == pytest.approx(0.75, abs=0.05)
    assert call.side is None and call.bet is None
    assert "不到 1.0 分" in call.note


def test_a_one_point_move_is_a_bet():
    markets, books = totals_ladder(219.0)
    calls, _ = livetotals.make_calls(livetotals.due(markets, NOW), books, fixed_model(221.2), NOW)
    (call,) = calls
    assert call.move >= livetotals.THRESHOLD and call.side == "over"


def test_a_ladder_of_placeholder_quotes_is_not_read():
    markets, books = totals_ladder(219.0)
    for market in markets:  # every line quoted the same, as a newly listed ladder is
        over, under = (o.token_id for o in market.outcomes)
        books[over] = OrderBook(bids=[Level(0.49, 100)], asks=[Level(0.51, 100)])
        books[under] = OrderBook(bids=[Level(0.49, 100)], asks=[Level(0.51, 100)])
    assert livetotals.polymarket_total(markets, books) is None
    calls, skipped = livetotals.make_calls(
        livetotals.due(markets, NOW), books, fixed_model(230.0), NOW
    )
    assert calls == [] and "读不出" in skipped[0].reason


def test_a_game_whose_total_cannot_be_read_is_skipped_for_a_later_scan():
    markets, books = totals_ladder(219.0, half_spread=0.05)
    calls, skipped = livetotals.make_calls(
        livetotals.due(markets, NOW), books, fixed_model(230.0), NOW
    )
    assert calls == [] and "读不出" in skipped[0].reason


def test_no_movement_model_yet_means_no_call():
    markets, books = totals_ladder(219.0)

    def model(games):
        return Forecasts({LIVE + SLUG: (230.0, 0.0)}, None, 10, None)

    calls, skipped = livetotals.make_calls(livetotals.due(markets, NOW), books, model, NOW)
    assert calls == [] and skipped


def _row(espn_id, start, home, away):
    return GameRow(espn_id, 2027, 2, start, home, away, False, 110, 105, 110, 105, 4)


def test_back_to_back_of_a_game_not_yet_played_comes_from_the_schedule():
    played = _row("1", datetime(2026, 12, 5, 1, 0, tzinfo=timezone.utc), "min", "bos")
    data = HistoryData(games=[played], players={}, possessions={}, lines={})
    live = livetotals.live_game(parse_market_game(), TIP)
    count = livetotals.schedule_b2b(
        data, [("lac", datetime(2026, 12, 6, 3, 0, tzinfo=timezone.utc))]
    )
    assert count(live) == 1.0  # the Clippers played on the 5th (US), the day before
    assert count(played) == 0.0


def parse_market_game():
    markets, _ = totals_ladder(219.0)
    return markets[0].game


def test_report_section_goes_right_after_the_first_versions_bets():
    text = (
        "# 扫描\n\n检查了 7 场比赛的 10 个可买结果。模拟盘这次记了：第一版 0 笔。全部只记录，不是下注建议。"
        "\n\n## 第一版模拟盘（只记录，不建议下注）\n\n没有。\n\n## 等消息的比赛\n\n…\n"
    )
    out = livetotals.add_to_report(text, "## 总分新模型的下注建议（早盘）\n\n一条", 1)
    assert (
        "模拟盘这次记了：第一版 0 笔；总分新模型 1 笔。全部只记录，不是下注建议。"
        in out.split("\n")[2]
    )
    assert out.index("## 第一版模拟盘") < out.index("## 总分新模型") < out.index("## 等消息的比赛")


def test_a_call_is_kept_once_in_the_scan_database(tmp_path):
    markets, books = totals_ladder(217.0)
    calls, _ = livetotals.make_calls(livetotals.due(markets, NOW), books, fixed_model(223.0), NOW)
    with Store(tmp_path / "scan.sqlite") as store:
        store.record_totals_b_call(calls[0], livetotals.RULE)
        later = replace(calls[0], taken_at=NOW + timedelta(hours=2), bet=None)
        store.record_totals_b_call(later, livetotals.RULE)
        rows = store.totals_b_calls(livetotals.RULE)
        assert store.totals_b_calls("another rule") == {}
    row = rows[SLUG]
    assert row["taken_at"].startswith("2026-12-06T20:30")
    assert (
        row["label"] == calls[0].bet.quote.label and row["taker_limit"] == calls[0].bet.taker_limit
    )


def test_report_shows_an_earlier_paper_bet_with_the_ask_now():
    markets, books = totals_ladder(217.0)
    token = next(o.token_id for o in markets[3].outcomes if o.direction == "over")
    ask = books[token].best_ask
    row = {
        "game": SLUG,
        "taken_at": "2026-12-06T18:20:00+00:00",
        "start": TIP.isoformat(),
        "token_id": token,
        "label": "全场大 218.5",
        "avg_price": 0.41,
        "stake": 9.0,
    }
    text = livetotals.markdown([], [], {SLUG: row}, books, NOW, timezone.utc)
    assert "之前记下、还没开赛的模拟下注" in text
    assert f"| 全场大 218.5 | 12-06 18:20 | 0.41 | 9 | {ask:.2f} |" in text


def test_the_section_says_it_is_paper_trading_not_advice():
    markets, books = totals_ladder(217.0)
    calls, _ = livetotals.make_calls(livetotals.due(markets, NOW), books, fixed_model(223.0), NOW)
    text = livetotals.markdown(calls, [], {}, books, NOW, timezone.utc)
    assert text.startswith("## 总分新模型模拟盘（只记录，不建议下注）")
    assert "**这是模拟盘，不是下注建议。**" in text
    assert f"| {calls[0].bet.quote.label} | {calls[0].bet.avg_price:.2f} |" in text


def test_newest_report_is_fetched_stepping_back_without_marking_late_slots(tmp_path):
    first = known_slot(NOW)
    asked = []

    def get(session, url):
        asked.append(url)
        return None if len(asked) == 1 else b"%PDF-1.4"

    def reader(path):
        return Report(
            NOW, (Entry(date(2026, 12, 6), "07:00 (ET)", "lac", "min", "lac", None, None, ""),)
        )

    with InjuryArchive(tmp_path / "injuries.sqlite") as archive:
        slot = livetotals.fetch_latest_report(
            archive, NOW, session=object(), get=get, reader=reader, scratch=tmp_path / "r.pdf"
        )
        assert slot == previous_slot(first)
        assert not archive.has(first)  # late, not missing: asked again next time
        assert archive.report(slot) is not None


def test_past_bets_buy_the_best_line_and_settle_on_the_result():
    start = datetime(2026, 3, 1, 1, 0, tzinfo=timezone.utc)
    moment = start - timedelta(hours=24)
    game = _row("9", start, "min", "lac")  # 110 + 105 = 215 points
    centre = 210.0
    rungs, history = [], {}
    for line in (206.5, 208.5, 210.5, 212.5, 214.5):
        token = f"t{line}"
        rungs.append(gate2.Rung(line, token))
        over = 1.0 - NormalDist(centre, gatetotals.TOTAL_SD).cdf(line)
        history[token] = [[moment.timestamp() - 60, over]]
    ladder = gate2.Ladder("s", "lac", "min", start, tuple(rungs), history, None)
    data = HistoryData(games=[game], players={}, possessions={}, lines={})
    case = gate2.Case(game, moment, centre, 216.0, 213.0, 0.0)
    bets = livetotals.past_bets([gate2.Predicted(case, 3.0)], [ladder], data)
    (bet,) = bets
    assert bet.side == "over" and bet.won  # 215 points went over every line offered
    mid = 1.0 - NormalDist(centre, gatetotals.TOTAL_SD).cdf(bet.line)
    assert bet.price == pytest.approx(mid + livetotals.ASK_OVER_MID)  # the ask, not the middle
    assert 0 < bet.stake <= 1000 * livetotals.MAX_BET + 1e-9
    assert bet.profit == pytest.approx(bet.stake * (1 / bet.cost - 1))
    assert livetotals.past_bets([gate2.Predicted(case, 0.9)], [ladder], data) == []
    assert "合计" in livetotals.past_bets_markdown(bets)


def test_review_settles_the_advised_bets_on_the_final_score(tmp_path):
    from nbapoly.espn import BookLine, EspnGame

    markets, books = totals_ladder(217.0)
    calls, _ = livetotals.make_calls(livetotals.due(markets, NOW), books, fixed_model(223.0), NOW)
    line = float(calls[0].bet.quote.label.split()[-1])
    final = EspnGame(
        "401", TIP, 2027, 2, "min", "lac", False, "STATUS_FINAL", True,
        home_score=120, away_score=110, line=BookLine("DraftKings", -3.5, 219.5),
    )  # fmt: skip
    with Store(tmp_path / "scan.sqlite") as store:
        store.record_totals_b_call(calls[0], livetotals.RULE)
        rows = store.totals_b_calls(livetotals.RULE)
    (result,) = livetotals.call_results(rows, [final])
    assert result.final == 230 and result.won is (230 > line)
    assert result.profit == pytest.approx(result.shares - result.stake)
    assert result.clv == pytest.approx(219.5 - calls[0].polymarket)
    text = livetotals.results_markdown([result], 1, timezone.utc)
    assert "已结束 1 笔，赢 1 笔" in text and "| 赢 |" in text
    (pending,) = livetotals.call_results(rows, [])
    assert pending.won is None and "都还没结束" in livetotals.results_markdown(
        [pending], 1, timezone.utc
    )


def test_calls_kept_before_rules_were_named_are_withdrawn_and_do_not_block_new_ones(tmp_path):
    import sqlite3

    path = tmp_path / "scan.sqlite"
    db = sqlite3.connect(path)
    db.execute(
        "CREATE TABLE totals_b_calls (game TEXT PRIMARY KEY, taken_at TEXT NOT NULL,"
        " start TEXT NOT NULL, polymarket REAL NOT NULL, model REAL NOT NULL, move REAL NOT NULL,"
        " b2b REAL NOT NULL, note TEXT NOT NULL, token_id TEXT, label TEXT, fair REAL,"
        " best_ask REAL, taker_limit REAL, shares REAL, stake REAL, avg_price REAL)"
    )
    db.execute(
        "INSERT INTO totals_b_calls VALUES (?, ?, ?, 220.0, 224.0, 2.1, 0.0, 'x', 'tok',"
        " '全场大 220.5', 0.53, 0.52, 0.53, 30.0, 16.0, 0.53)",
        (SLUG, "2026-12-06T20:31:00+00:00", TIP.isoformat()),
    )
    db.commit()
    db.close()
    markets, books = totals_ladder(217.0)
    with Store(path) as store:
        (old,) = store.totals_b_calls("withdrawn").values()
        assert old["label"] == "全场大 220.5" and old["stake"] == 16.0
        assert store.totals_b_calls(livetotals.RULE) == {}
        called = store.totals_b_calls(livetotals.RULE)
        due = livetotals.due(markets, NOW, called)
        calls, _ = livetotals.make_calls(due, books, fixed_model(223.0), NOW)
        store.record_totals_b_call(calls[0], livetotals.RULE)
    with Store(path) as store:  # opening it again changes nothing
        assert list(store.totals_b_calls(livetotals.RULE)) == [SLUG]
        assert list(store.totals_b_calls("withdrawn")) == [SLUG]


# --- the version with the player model ------------------------------------------------------


def test_with_the_player_models_total_the_movement_model_takes_four_inputs():
    markets, books = totals_ladder(217.0)
    due = livetotals.due(markets, NOW)

    def model(games):
        return Forecasts(
            {LIVE + SLUG: (219.0, 0.0)},
            np.array([0.0, 0.25, 0.0, 0.25]),
            500,
            date(2026, 12, 5),
            {LIVE + SLUG: 227.0},
        )

    (call,), skipped = livetotals.make_calls(due, books, model, NOW)
    assert skipped == []
    assert call.move == pytest.approx(
        0.25 * (219.0 - call.polymarket) + 0.25 * (227.0 - call.polymarket)
    )
    assert call.player == 227.0 and call.side == "over"

    def without(games):
        return replace(model(games), players={})

    calls, (skip,) = livetotals.make_calls(due, books, without, NOW)
    assert calls == [] and skip.reason == "球员模型这次算不出这场的总分"
    with pytest.raises(ValueError):
        livetotals.predicted_move(np.zeros(4), 220.0, 219.0, 0.0)
    assert livetotals.predicted_move(np.array([1.0, 0.5, 2.0]), 221.0, 219.0, 1.0) == 4.0


def test_the_movement_model_learns_the_player_models_input_from_past_games(monkeypatch):
    from types import SimpleNamespace

    from nbapoly.gamemodel import Closing
    from nbapoly.totals import EarlyForecast, Features

    rng = np.random.default_rng(1)
    past = []
    for i in range(400):
        start = datetime(2026, 11, 1, tzinfo=timezone.utc) + timedelta(hours=4 * i)
        game = replace(livetotals.live_game(replace_game(f"g{i}"), start), espn_id=f"e{i}")
        past.append((game, start - timedelta(hours=24)))
    polymarket = {g.espn_id: 220.0 for g, _ in past}
    model_b = {g.espn_id: 220.0 + rng.normal(0, 3) for g, _ in past}
    player = {g.espn_id: 220.0 + rng.normal(0, 5) for g, _ in past}
    # The close moves a fifth of the way to the player model, nothing to model B.
    closing = {
        e: Closing(home_spread=-3.0, total=220.0 + 0.2 * (player[e] - 220.0) + rng.normal(0, 0.5))
        for e in polymarket
    }
    live = livetotals.live_game(replace_game("live"), TIP)

    def run_totals(data, closing_, boxes, **kwargs):
        early = [
            EarlyForecast(g, m, Features(0.0, 0.0, 0.0, 0.0), model_b[g.espn_id]) for g, m in past
        ]
        early += [EarlyForecast(g, m, Features(0.0, 0.0, 0.0, 0.0), 221.0)
                  for g, m in kwargs["targets"] if g.espn_id.startswith(LIVE)]  # fmt: skip
        return SimpleNamespace(early=early)

    monkeypatch.setattr(livetotals, "run_totals", run_totals)
    monkeypatch.setattr(livetotals, "past_cases", lambda d, c, l: (past, polymarket))
    monkeypatch.setattr(gate2, "known_through", lambda data: lambda now: date(2026, 12, 5))
    data = SimpleNamespace(games=[])
    asked = []

    def player_total(game, moment):
        asked.append(game.espn_id)
        return 226.0 if game.espn_id.startswith(LIVE) else player[game.espn_id]

    plain = livetotals.forecast(data, closing, {}, None, [], [(replace_game("live"), TIP)], NOW)
    assert len(plain.weights) == 3 and plain.players == {}
    with_player = livetotals.forecast(
        data, closing, {}, None, [], [(replace_game("live"), TIP)], NOW, players=player_total
    )
    # Fitted, as the original is, on the games that started before this month.
    before = {g.espn_id for g, _ in past if g.start < datetime(2026, 12, 1, tzinfo=timezone.utc)}
    assert len(with_player.weights) == 4 and with_player.cases == len(before) == 180
    assert with_player.weights[3] == pytest.approx(0.2, abs=0.03)
    assert abs(with_player.weights[1]) < 0.05
    assert with_player.players == {live.espn_id: 226.0}
    assert set(asked) == before | {live.espn_id}


def replace_game(slug: str):
    from nbapoly.polymarket import Game

    return Game(slug=f"nba-lac-min-{slug}", away="lac", home="min", date="2026-12-06")
