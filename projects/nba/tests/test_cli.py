import copy
import io
import re
from dataclasses import replace
import json
from datetime import datetime, timedelta, timezone

import pytest
from boxes import SCORER_QUALITY, SCORER_SCORING, night
from fakes import FakeEspn, FakePrices, FakeSource
from games import played
from ladder import ladder
from test_backtest import lineup_season
from samples import (
    CELTICS_PISTONS_FINAL,
    CELTICS_PISTONS_SUMMARY,
    INJURIES,
    MURRAY_TRADE,
    SUNS_ROCKETS_ODDS,
    SUNS_ROCKETS_UPCOMING,
    espn_article,
    espn_event,
)

from nbapoly import BlockedHost, HttpError, Level, OrderBook, Store, implied_by_lines, simulate
from nbapoly import liveplayers
from nbapoly.cli import main
from nbapoly.espn import BookLine, EspnGame, PlayerBox
from nbapoly.players import MARGIN_PER_QUALITY, TOTAL_PER_SCORING
from nbapoly.replay import replay, rotations_before
from nbapoly.review import review


def book(bid: float = 0.49, ask: float = 0.50) -> OrderBook:
    return OrderBook(bids=[Level(bid, 1_000)], asks=[Level(ask, 1_000)])


def upcoming(raw: dict, hours: float = 6.0) -> dict:
    """The sample market, moved to tip off a few hours from the real clock."""
    start = datetime.now(timezone.utc) + timedelta(hours=hours)
    return dict(raw, gameStartTime=start.strftime("%Y-%m-%d %H:%M:%S+00"))


def run(argv: list[str], source) -> tuple[int, str]:
    out = io.StringIO()
    status = main(argv, source=source, out=out)
    return status, out.getvalue()


def test_lines_prints_the_table_and_a_summary(spread_away, total):
    source = FakeSource(
        [upcoming(spread_away), upcoming(total, 4.0)],
        {
            "1001": book(),
            "1002": book(0.50, 0.51),
            "3001": book(0.51, 0.52),
            "3002": book(0.48, 0.49),
        },
    )
    status, text = run(["lines", "--tz", "Asia/Shanghai"], source)
    assert status == 0
    assert "| 开赛时间 | 比赛 | 盘口 |" in text
    assert "Lakers -2.5 | 0.49 | 0.50 | 1000 | Thunder +2.5 | 0.50 | 0.51 | 1000 |" in text
    assert "全场大 220.5 | 0.51 | 0.52" in text
    assert "2 场比赛，2 个盘口；时间为 Asia/Shanghai" in text
    assert "跳过" not in text


def test_lines_respects_the_hours_window_and_reports_skips(spread_away, total):
    moneyline = dict(spread_away, slug="nba-lal-okc-2026-12-06", sportsMarketType="moneyline")
    source = FakeSource(
        [upcoming(spread_away, 30.0), upcoming(total, 4.0), moneyline],
        {"3001": book(0.51, 0.52), "3002": book(0.48, 0.49)},
    )
    status, text = run(["lines", "--hours", "12"], source)
    assert status == 0
    assert "全场大 220.5" in text and "Lakers" not in text
    assert "1 场比赛，1 个盘口" in text
    assert "跳过 1 项" in text


def test_snapshot_archives_into_the_database(tmp_path, spread_away):
    db = tmp_path / "data" / "nbapoly.sqlite"
    source = FakeSource([upcoming(spread_away)], {"1001": book(), "1002": book(0.50, 0.51)})
    status, text = run(["snapshot", "--db", str(db)], source)
    assert status == 0
    assert "本次 1 场比赛、1 个盘口、2 份订单簿" in text
    with Store(db) as store:
        assert store.counts() == {"markets": 1, "outcomes": 2, "books": 2}


def test_blocked_host_is_explained_not_dumped_as_a_traceback(spread_away):
    blocked = BlockedHost("clob.polymarket.com is blocked by the network policy", status=403)
    source = FakeSource([upcoming(spread_away)], books_error=blocked)
    status, text = run(["lines"], source)
    assert status == 3
    assert "网络策略拦截了请求" in text and "clob.polymarket.com" in text


def test_other_request_failures_give_a_nonzero_status():
    class Down:
        def open_nba_markets(self):
            raise HttpError("gamma-api.polymarket.com failed after 3 attempts: HTTP 502")

    status, text = run(["lines"], Down())
    assert status == 1
    assert "请求失败" in text and "HTTP 502" in text


@pytest.mark.parametrize(
    "argv, message",
    [
        (["lines", "--tz", "Mars/Olympus"], "不认识的时区"),
        (["lines", "--hours", "0"], "--hours 必须大于 0"),
    ],
)
def test_bad_options_are_rejected_before_any_request(argv, message):
    source = FakeSource([])
    status, text = run(argv, source)
    assert status == 2
    assert message in text


# --- scan ---------------------------------------------------------------------------


NOW = datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc)


def scan_inputs(
    *,
    injuries_error=None,
    scoreboard_error=None,
    odds=SUNS_ROCKETS_ODDS,
    news=None,
    news_errors=None,
    home_spreads=(-11.5, -10.5, -9.5, -8.5, -7.5),
    total_shift=0.0,
    margin_shift=0.0,
):
    """Suns at Rockets later the same day: Polymarket's ladder and ESPN's view of the game.

    Polymarket prices the game as the sportsbook's line implies, with
    ``total_shift`` more points in it and the Rockets ``margin_shift`` points better.
    """
    start = NOW + timedelta(hours=12, minutes=30)
    anchor = implied_by_lines(-9.5, 221.5)
    markets, books = ladder(
        "phx", "hou", "2026-12-06", start,
        mu_home=anchor.mu_home + (total_shift + margin_shift) / 2,
        mu_away=anchor.mu_away + (total_shift - margin_shift) / 2,
        home_spreads=home_spreads, totals=(219.5, 221.5, 223.5),
    )  # fmt: skip
    event = espn_event(
        "401909460", start.strftime("%Y-%m-%dT%H:%MZ"), away_id=21, home_id=10, odds=odds
    )
    espn = FakeEspn(
        {"20261206": [event, CELTICS_PISTONS_FINAL]},
        injuries=INJURIES,
        news=news,
        injuries_error=injuries_error,
        scoreboard_error=scoreboard_error,
        news_errors=news_errors,
    )
    return FakeSource(markets, books), espn


def run_with(argv, source=None, sportsbook=None, *, prices=None, now=NOW):
    out = io.StringIO()
    pauses: list[float] = []
    status = main(
        argv,
        source=source,
        sportsbook=sportsbook,
        prices=prices if prices is not None else FakePrices(),
        out=out,
        sleep=pauses.append,
        now=now,
    )
    return status, out.getvalue()


def test_scan_prints_the_report_with_anchor_and_injuries():
    source, espn = scan_inputs()
    status, text = run_with(["scan", "--tz", "Asia/Shanghai"], source, espn)
    assert status == 0
    assert text.startswith("# NBA 盘口扫描（2026-12-06 16:00 CST）")
    assert "| 12-07 04:30 | 太阳 @ 火箭 |" in text
    assert (
        "检查了 1 场比赛的 16 个可买结果。模拟盘这次记了：第一版 0 笔。全部只记录，不是下注建议。"
        in text
    )
    assert "| 太阳 @ 火箭 | PHX @ HOU | DraftKings：火箭 -9.5，总分 221.5 |" in text
    # Without a database there is no playing time to filter by: everyone is listed.
    assert "| 太阳 @ 火箭 | 火箭 | Fred VanVleet | 赛季报销 | 膝，手术 |" in text
    # ESPN shows him as "Out"; its line of news has him questionable for this game.
    assert "| 太阳 @ 火箭 | 太阳 | Dejounte Murray | 出战成疑 | 非伤病原因 |" in text
    assert espn.asked == ["20261206", "injuries"]
    assert "跳过" not in text


def test_scan_with_totals_b_says_what_data_it_lacks_and_still_reports(tmp_path):
    source, espn = scan_inputs()
    argv = ["scan", "--totals-b", "--history", str(tmp_path / "none.sqlite")]
    argv += ["--injuries", str(tmp_path / "injuries.sqlite")]
    argv += ["--totals-ladders", str(tmp_path / "ladders")]
    status, text = run_with(argv, source, espn)
    assert status == 0
    assert "模拟盘这次记了：第一版 0 笔；总分新模型 0 笔。全部只记录，不是下注建议。" in text
    assert "## 总分新模型模拟盘（只记录，不建议下注）" in text and "缺数据文件" in text
    assert (
        text.index("## 第一版模拟盘")
        < text.index("## 总分新模型")
        < text.index("## 各场比赛的基准")
    )


def test_scan_with_a_database_archives_what_it_saw(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    source, espn = scan_inputs()
    status, text = run_with(["scan", "--db", str(db)], source, espn)
    assert status == 0
    with Store(db) as store:
        assert store.counts() == {"markets": 8, "outcomes": 16, "books": 16}
        (anchor,) = store.anchors("nba-phx-hou-2026-12-06")
        assert (anchor.line.provider, anchor.line.home_spread, anchor.line.total) == (
            "DraftKings", -9.5, 221.5,
        )  # fmt: skip
        # The book's own prices lean a little to the favourite and the under.
        assert anchor.line.p_home_cover == pytest.approx(0.5034, abs=0.001)
        assert anchor.line.p_over == pytest.approx(0.4935, abs=0.001)
        assert anchor.mu_home - anchor.mu_away == pytest.approx(9.6, abs=0.3)
        assert anchor.margin_gap == pytest.approx(-0.1, abs=0.2)
        assert [g.espn_id for g in store.games()] == ["401909452", "401909460"]
        assert store.games(completed=False)[0].line.home_spread == -9.5
        _, injuries = store.latest_injury_report()
        assert {i.name for i in injuries} == {"Tari Eason", "Fred VanVleet", "Dejounte Murray"}


def test_scan_lists_only_players_with_real_minutes_once_box_scores_are_on_record(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    with Store(db) as store:
        earlier = replace(played(0, "phx", "hou", 101, 110), espn_id="401900001")
        store.record_game(earlier, earlier.start)
        store.record_box(
            "401900001",
            [],
            [
                PlayerBox(
                    "hou", "4433137", "Tari Eason", False, True, None, minutes=24.0, points=10
                ),
                PlayerBox(
                    "phx", "3907497", "Dejounte Murray", True, True, None, minutes=9.0, points=2
                ),
            ],
        )
    source, espn = scan_inputs()
    status, text = run_with(["scan", "--db", str(db)], source, espn)
    assert status == 0
    injury_table = text.split("## 伤病名单")[1]
    assert "| Tari Eason | 出战成疑 | 生病 | 24 分钟 / 10.0 分 |" in injury_table
    assert "Dejounte Murray" not in injury_table and "Fred VanVleet" not in injury_table
    assert "只列本赛季场均上场 15 分钟以上的球员" in injury_table


EASON, VANVLEET = "4433137", "2991230"


def rockets_with_eason_scoring(db) -> None:
    """Twenty earlier Suns at Rockets games in which Tari Eason is the Rockets' scorer.

    Enough of them for his scoring rate to count for more than the league's.
    """
    with Store(db) as store:
        for number in range(20):
            game = played(number, "phx", "hou", 114, 114)
            store.record_game(game, game.start)
            rockets = [replace(night("hou")[0], athlete_id=EASON, name="Tari Eason")]
            rockets += night("hou")[1:]
            store.record_box(game.espn_id, [], rockets + night("phx"))


def test_scan_values_the_listed_players_and_waits_for_the_one_who_matters(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    rockets_with_eason_scoring(db)
    source, espn = scan_inputs()
    status, text = run_with(["scan", "--db", str(db)], source, espn)
    assert status == 0
    assert "## 等消息的比赛" in text
    waiting = re.search(
        r"\| 太阳 @ 火箭 \| Tari Eason \| 火箭 \| 出战成疑 \| (让分 (\d\.\d) 分，总分 (-\d\.\d) 分) \|",
        text,
    )
    # A point a minute against the others' 0.4 would cost the full amount; twenty games
    # in, his rate is still pulled part of the way to the league's.
    full_margin = MARGIN_PER_QUALITY * SCORER_QUALITY
    full_total = TOTAL_PER_SCORING * SCORER_SCORING
    assert 0.7 * full_margin < float(waiting[2]) < full_margin
    assert full_total < float(waiting[3]) < 0.65 * full_total
    assert f"| Tari Eason | 出战成疑 | 生病 | 30 分钟 / 30.0 分 | {waiting[1]} |" in text
    assert "“他不打的影响”是他缺阵时球队让分少多少分" in text
    # Fred VanVleet and Dejounte Murray have not played this season: listed nowhere.
    assert "VanVleet" not in text and "Murray" not in text


MURRAY = "3907497"


def test_scan_values_a_player_due_back_by_the_part_he_took_last_season(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    rockets_with_eason_scoring(db)
    with Store(db) as store:
        # Last season Dejounte Murray was the Suns' scorer; he has not played in this one.
        for number in range(20):
            game = played(number, "phx", "hou", 114, 114, season=2026)
            game = replace(game, espn_id=str(5000 + number))
            store.record_game(game, game.start)
            suns = [replace(night("phx")[0], athlete_id=MURRAY, name="Dejounte Murray")]
            store.record_box(game.espn_id, [], suns + night("phx")[1:] + night("hou"))
    source, espn = scan_inputs()
    status, text = run_with(["scan", "--db", str(db)], source, espn)
    assert status == 0
    waiting = text.split("## 等消息的比赛")[1].split("\n## ")[0]
    assert re.search(
        r"\| 太阳 @ 火箭 \| Dejounte Murray \| 太阳 \| 出战成疑 \| 让分 [2-9]\.\d 分，总分 -\d\.\d 分 † \|",
        waiting,
    )
    assert "| Tari Eason | 火箭 | 出战成疑 |" in waiting
    assert waiting.count("带†的球员本赛季还没有为现在的球队出过场") == 1
    injury_table = text.split("## 伤病名单")[1]
    assert re.search(
        r"\| Dejounte Murray \| 出战成疑 \| 非伤病原因 \| 还没出场 \| 让分 [^|]* † \|", injury_table
    )
    assert "带†" not in injury_table  # explained once already
    # Fred VanVleet played no more last season than this one: still listed nowhere.
    assert "VanVleet" not in text


def test_first_scan_has_nothing_to_compare_with_and_the_next_one_does(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    rockets_with_eason_scoring(db)
    source, espn = scan_inputs()
    _, first = run_with(["scan", "--db", str(db)], source, espn)
    assert "库里还没有这些比赛更早的扫描，下次扫描起会列出变化。" in first

    later = NOW + timedelta(hours=3)
    _, second = run_with(["scan", "--db", str(db)], source, espn, now=later)
    assert "和上一次扫描（12-06 08:00）相比，盘口和伤病名单都没有变化。" in second
    with Store(db) as store:
        assert len(store.anchors("nba-phx-hou-2026-12-06")) == 2


def test_scan_reports_a_line_move_and_a_player_ruled_out_since_the_last_scan(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    rockets_with_eason_scoring(db)
    source, espn = scan_inputs()
    run_with(["scan", "--db", str(db)], source, espn)

    # Three hours on, Eason is out, and the sportsbook has the Rockets two points shorter.
    odds = copy.deepcopy(SUNS_ROCKETS_ODDS)
    odds[0]["details"], odds[0]["spread"] = "HOU -7.5", -7.5
    odds[0]["pointSpread"]["home"]["close"]["line"] = "-7.5"
    odds[0]["pointSpread"]["away"]["close"]["line"] = "+7.5"
    source, espn = scan_inputs(odds=odds)
    listed = copy.deepcopy(INJURIES)
    eason = listed["injuries"][0]["injuries"][0]
    eason["status"], eason["date"] = "Out", "2026-12-06T10:40Z"
    eason["details"]["fantasyStatus"] = {"description": "OUT", "abbreviation": "OUT"}
    eason["shortComment"] = "Eason (illness) has been ruled out for Sunday's game against the Suns."
    espn.injury_list = listed
    status, text = run_with(["scan", "--db", str(db)], source, espn, now=NOW + timedelta(hours=3))
    assert status == 0
    assert "| 太阳 @ 火箭 | 12-06 08:00 | 火箭 -9.5，总分 221.5 → 火箭 -7.5，总分 221.5 |" in text
    # The sportsbook's view moved two points toward the Suns; Polymarket's ladder has not
    # moved, and now sits two points from the sportsbook.
    assert re.search(
        r"\| 让分朝太阳移动 [12]\.\d 分 \| 没变 \| Tari Eason（火箭）：出战成疑 → 缺阵，"
        r"他不打的影响：让分 \d\.\d 分，总分 -\d\.\d 分 \|",
        text,
    )
    assert "⚠ 更看好火箭" in text
    # His status is settled, so the game is no longer waiting on him.
    assert "## 等消息的比赛" not in text


def test_scan_still_reports_when_the_injury_list_cannot_be_fetched():
    source, espn = scan_inputs(injuries_error=HttpError("site.api.espn.com: HTTP 503"))
    status, text = run_with(["scan"], source, espn)
    assert status == 0
    assert "DraftKings：火箭 -9.5，总分 221.5" in text
    assert "## 伤病名单" not in text
    assert "伤病名单这次没取到：site.api.espn.com: HTTP 503" in text


def test_scan_without_a_sportsbook_line_prices_nothing():
    source, espn = scan_inputs(odds=None)
    status, text = run_with(["scan"], source, espn)
    assert status == 0
    assert "检查了 0 场比赛的 0 个可买结果" in text
    assert "没有找到博彩公司的盘口线" in text


def test_scan_reports_a_blocked_sportsbook_host():
    blocked = BlockedHost("site.api.espn.com is blocked by the network policy", status=403)
    source, espn = scan_inputs(scoreboard_error=blocked)
    status, text = run_with(["scan"], source, espn)
    assert status == 3
    assert "网络策略拦截了请求" in text and "site.api.espn.com" in text
    source, espn = scan_inputs(injuries_error=blocked)
    assert run_with(["scan"], source, espn)[0] == 3


# --- the bet log --------------------------------------------------------------------

CHEAP = "nba-phx-hou-2026-12-06-spread-home-19pt5:0"


def scan_inputs_with_a_cheap_line():
    """The usual game with a far spread added, offered at 0.13 when the ladder says 0.23."""
    source, espn = scan_inputs(home_spreads=(-19.5, -11.5, -10.5, -9.5, -8.5, -7.5))
    source.available[CHEAP] = OrderBook(bids=[Level(0.12, 900)], asks=[Level(0.13, 900)])
    return source, espn


def test_scan_logs_the_bet_it_advises(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    source, espn = scan_inputs_with_a_cheap_line()
    status, text = run_with(["scan", "--db", str(db)], source, espn)
    assert status == 0
    assert "第一版 1 笔" in text
    with Store(db) as store:
        (logged,) = store.bets()
    assert (logged.token_id, logged.taken_at, logged.game) == (CHEAP, NOW, "nba-phx-hou-2026-12-06")
    assert (logged.kind, logged.label, logged.held) == ("spread", "Rockets -19.5", None)
    assert logged.avg_price == pytest.approx(0.13)
    assert logged.final_prob - logged.cost_per_share >= 0.03
    assert logged.stake == pytest.approx(logged.shares * logged.cost_per_share)

    # The same again three hours on: a second entry.
    run_with(["scan", "--db", str(db)], source, espn, now=NOW + timedelta(hours=3))
    with Store(db) as store:
        assert [entry.taken_at for entry in store.bets()] == [NOW, NOW + timedelta(hours=3)]


def test_scan_logs_the_bet_it_holds_back_with_the_reason(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    rockets_with_eason_scoring(db)  # and Eason is questionable: the game waits for him
    source, espn = scan_inputs_with_a_cheap_line()
    status, text = run_with(["scan", "--db", str(db)], source, espn)
    assert status == 0
    assert "第一版 0 笔" in text and "## 等消息的比赛" in text
    with Store(db) as store:
        (logged,) = store.bets()
    assert (logged.token_id, logged.label) == (CHEAP, "Rockets -19.5")
    assert logged.held.startswith("关键球员状态未定，等消息：Tari Eason")
    assert logged.stake > 0.0


def test_scan_without_the_first_version_logs_none_of_its_bets_and_says_it_is_off(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    source, espn = scan_inputs_with_a_cheap_line()  # the first version would buy Rockets -19.5
    status, text = run_with(["scan", "--db", str(db), "--no-first"], source, espn)
    assert status == 0
    assert "模拟盘这次记了：第一版已停。全部只记录，不是下注建议。" in text
    paper = text.split("## 第一版模拟盘", 1)[1].split("\n## ", 1)[0]
    assert "第一版已停用，不再记模拟盘" in paper and "Rockets -19.5" not in paper
    with Store(db) as store:
        assert store.bets() == []
        assert len(store.anchors("nba-phx-hou-2026-12-06")) == 1  # what the scan saw is kept


def test_scan_without_bets_logs_none(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    source, espn = scan_inputs()
    run_with(["scan", "--db", str(db)], source, espn)
    with Store(db) as store:
        assert store.bets() == []


# --- replaying an archived scan -----------------------------------------------------


def test_an_archived_scan_can_be_made_again_and_advises_what_it_advised(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    source, espn = scan_inputs_with_a_cheap_line()
    run_with(["scan", "--db", str(db)], source, espn)
    # Three hours on the cheap offer is gone. Each scan is replayed off its own books.
    source.available[CHEAP] = OrderBook(bids=[Level(0.22, 900)], asks=[Level(0.23, 900)])
    later = NOW + timedelta(hours=3)
    run_with(["scan", "--db", str(db)], source, espn, now=later)
    with Store(db) as store:
        assert store.scan_times() == [NOW, later]
        (logged,) = store.bets()
        first, second = replay(store, NOW), replay(store, later)

    assert (first.taken_at, second.taken_at) == (NOW, later)
    assert len(first.recommendations) == len(second.recommendations) == 18
    (bet,) = first.bets
    assert (bet.quote.token_id, bet.quote.label) == (CHEAP, "Rockets -19.5")
    assert (
        bet.model_prob, bet.market_prob, bet.final_prob, bet.taker_limit,
        bet.shares, bet.stake, bet.avg_price, bet.cost_per_share,
    ) == (
        logged.model_prob, logged.market_prob, logged.final_prob, logged.taker_limit,
        logged.shares, logged.stake, logged.avg_price, logged.cost_per_share,
    )  # fmt: skip
    assert second.bets == []
    (game,) = second.games
    assert (game.line.provider, game.line.home_spread, game.line.total) == (
        "DraftKings",
        -9.5,
        221.5,
    )
    assert game.market_model is not None and not game.disputed


def test_a_replay_holds_the_game_the_scan_held_when_given_the_rotations(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    rockets_with_eason_scoring(db)
    source, espn = scan_inputs_with_a_cheap_line()
    run_with(["scan", "--db", str(db)], source, espn)
    with Store(db) as store:
        # Before any game had been played there was nothing to know the players by.
        assert rotations_before(store, datetime(2026, 10, 20, tzinfo=timezone.utc)) is None
        rotations = rotations_before(store, NOW)
        held = replay(store, NOW, rotations=rotations)
        unheld = replay(store, NOW)
    assert held.bets == []
    (game,) = held.games
    assert [absence.injury.name for absence in game.pending] == ["Tari Eason"]
    assert [bet.quote.label for bet in game.held] == ["Rockets -19.5"]
    # Without the rotations nothing says he matters, and the bet stands.
    assert [bet.quote.label for bet in unheld.bets] == ["Rockets -19.5"]


def test_a_game_the_scan_could_not_anchor_comes_back_unpriced(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    source, espn = scan_inputs(odds=None)
    run_with(["scan", "--db", str(db)], source, espn)
    with Store(db) as store:
        assert store.scan_times() == []  # nothing was priced
        again = replay(store, NOW)
    (game,) = again.games
    assert game.note == "没有找到博彩公司的盘口线" and game.recommendations == []


def test_a_replay_of_a_moment_with_no_scan_is_empty(tmp_path):
    with Store(tmp_path / "nbapoly.sqlite") as store:
        assert replay(store, NOW).games == []


# --- review -------------------------------------------------------------------------


def two_scans_with_a_bet(db) -> None:
    """The cheap line is bet at 08:00 (0.13 for an outcome worth 0.23); by 11:00 it is 0.22/0.23."""
    source, espn = scan_inputs_with_a_cheap_line()
    run_with(["scan", "--db", str(db)], source, espn)
    source.available[CHEAP] = OrderBook(bids=[Level(0.22, 900)], asks=[Level(0.23, 900)])
    run_with(["scan", "--db", str(db)], source, espn, now=NOW + timedelta(hours=3))


def rockets_win_by(db, margin: int) -> None:
    """Record the final score of the scanned game: Rockets 120, Suns 120 - margin."""
    final = EspnGame(
        espn_id="401909460",
        start=NOW + timedelta(hours=12, minutes=30),
        season=2027,
        season_type=2,
        home="hou",
        away="phx",
        neutral=False,
        status="STATUS_FINAL",
        completed=True,
        home_score=120,
        away_score=120 - margin,
        home_regulation=120,
        away_regulation=120 - margin,
        periods=4,
    )
    with Store(db) as store:
        store.record_game(final, NOW + timedelta(hours=18))


def test_review_sets_each_scan_against_the_close_and_the_result(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    two_scans_with_a_bet(db)
    with Store(db) as store:
        early = review(store, simulations=50_000)
    assert early.scans == 2 and len(early.entries) == 36
    first = [entry for entry in early.entries if entry.taken_at == NOW]
    # The first scan's entries close at the second scan's prices; the second's have no later look.
    assert all(entry.close_at == NOW + timedelta(hours=3) for entry in first)
    assert all(entry.close is None for entry in early.entries if entry.taken_at != NOW)
    assert all(entry.won is None for entry in early.entries)  # the game has not been played
    cheap = next(entry for entry in first if entry.token_id == CHEAP)
    assert (cheap.label, cheap.mid, cheap.close) == ("Rockets -19.5", 0.125, 0.225)
    assert cheap.gap == pytest.approx(0.226 - 0.1357, abs=0.01)
    assert cheap.move == pytest.approx(0.10)
    # It is alone in the top band, and it beat the close by nine points.
    top = early.bands[-1]
    assert (top.low, top.high, top.entries, top.closed, top.settled) == (0.06, None, 1, 1, 0)
    assert top.beat_close == pytest.approx(0.225 - cheap.cost)
    assert sum(band.entries for band in early.bands) == 36
    assert early.drift is None  # one game is no sample

    (bet,) = early.bets
    assert (bet.bet.label, bet.close, bet.close_at) == (
        "Rockets -19.5",
        0.225,
        NOW + timedelta(hours=3),
    )
    assert bet.beat_close == pytest.approx(0.225 - bet.bet.cost_per_share)
    assert (bet.won, bet.profit, bet.repeats, early.held) == (None, None, 0, [])

    rockets_win_by(db, 20)
    with Store(db) as store:
        (won,) = review(store, simulations=50_000).bets
        late = review(store, simulations=50_000, since=NOW + timedelta(hours=1))
    assert won.won is True and won.profit == pytest.approx(won.bet.shares - won.bet.stake)
    # Only the second scan is looked at; the bet was advised before it.
    assert (late.scans, len(late.entries), late.bets) == (1, 18, [])
    by_label = {entry.label: entry.won for entry in late.entries}
    assert by_label["Rockets -19.5"] is True and by_label["Suns +19.5"] is False
    assert by_label["全场大 221.5"] is False  # 220 points


def test_review_command_reports_the_paper_bet_and_the_bands(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    two_scans_with_a_bet(db)
    rockets_win_by(db, 9)  # the Rockets did not cover 19.5
    status, text = run_with(["review", "--db", str(db), "--tz", "Asia/Shanghai"])
    assert status == 0
    assert "复盘了 2 次扫描（12-06 16:00 到 12-06 19:00）、1 场比赛，共 36 条记录" in text
    paper = text.split("## 第一版模拟盘", 1)[1].split("\n## ", 1)[0]
    (row,) = [line for line in paper.splitlines() if line.startswith("| 12-06 16:00")]
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    assert cells[1:4] == ["太阳 @ 火箭", "Rockets -19.5", "0.130"]
    # 0.13 a share and a fee of 0.0057: the closing 0.225 is 8.9 points above the cost.
    # The close is marked: it is the second scan's price, nine and a half hours before tip-off.
    assert cells[4] == "0.1357" and cells[6:9] == ["0.225*", "+8.9 点", "输"]
    assert float(cells[9]) < 0
    assert "共 1 注" in paper and "已赛完 1 注，赢 0 注" in paper
    assert "买入成本平均比收盘价低 8.9 点" in paper
    assert "带 * 的收盘价是开赛前最后一次扫描时的价格" in paper
    bands = text.split("## 工具认为便宜的，后来涨了吗", 1)[1]
    assert "| +6 点以上 | 1 | 1 | +10.0 点 | +8.9 点 | 1 | -13.6 点 |" in bands
    assert "这些记录还没有真正的收盘价" in bands and "离开赛的时间中位数是 9.5 小时" in bands
    assert "目前只有 1 场比赛" in bands
    assert "斜率" not in bands  # too few games for one


TIP = NOW + timedelta(hours=12, minutes=30)


def closing_at_last_books(db, **changed: float) -> FakePrices:
    """Polymarket's record of the minutes before tip-off: every market where its last book left it.

    ``changed`` gives other closing prices by the slug of a market, with
    underscores for hyphens.
    """
    moved = {slug.replace("_", "-"): price for slug, price in changed.items()}
    history = {}
    with Store(db) as store:
        for market in store.markets_at(NOW):
            token = market.outcomes[0].token_id
            price = moved.get(market.slug, store.latest_book(token)[1].mid)
            history[token] = [
                (TIP - timedelta(minutes=30), 0.5),
                (TIP - timedelta(minutes=5), price),
                (TIP - timedelta(minutes=2), price),
                (TIP - timedelta(seconds=20), 0.9),  # the book being emptied
            ]
    return FakePrices(history)


def fetch_closes(db, prices, *, hours_after_tip: float = 3.0, espn=None):
    """Run ``ingest`` some hours after tip-off, with no box scores to fetch."""
    return run_with(
        ["ingest", "--db", str(db), "--no-boxes"],
        sportsbook=espn if espn is not None else FakeEspn(),
        prices=prices,
        now=TIP + timedelta(hours=hours_after_tip),
    )


def test_ingest_fetches_the_closes_once_the_game_is_under_way_and_review_uses_them(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    two_scans_with_a_bet(db)
    prices = closing_at_last_books(db, nba_phx_hou_2026_12_06_spread_home_19pt5=0.245)

    # An hour before tip-off there is no close to fetch.
    status, text = fetch_closes(db, prices, hours_after_tip=-1.0)
    assert status == 0 and prices.asked == [] and "收盘价" not in text

    status, text = fetch_closes(db, prices)
    assert status == 0
    assert "取了 9 个已开赛盘口的收盘价（开赛前最后几分钟的买卖中间价），其中 9 个有价。" in text
    assert len(prices.asked) == 1
    assert prices.asked[0][1:] == (TIP - timedelta(minutes=10), TIP - timedelta(minutes=1))
    # Run again, it has nothing to ask.
    status, text = fetch_closes(db, prices, hours_after_tip=4.0)
    assert status == 0 and len(prices.asked) == 1 and "收盘价" not in text

    with Store(db) as store:
        found = review(store, simulations=50_000)
    # Every entry now has a close, the second scan's too, from the minutes before tip-off.
    assert len(found.entries) == 36
    assert {(entry.close_source, entry.close_at) for entry in found.entries} == {
        ("history", TIP - timedelta(minutes=2))
    }
    (bet,) = found.bets
    assert (bet.close, bet.close_source, bet.close_at) == (
        0.245,
        "history",
        TIP - timedelta(minutes=2),
    )
    other = next(e for e in found.entries if e.label == "Suns +19.5" and e.taken_at == NOW)
    assert other.close == pytest.approx(0.755)

    status, text = run_with(["review", "--db", str(db)])
    paper = text.split("## 第一版模拟盘", 1)[1].split("\n## ", 1)[0]
    assert "| 0.245 | +10.9 点 |" in paper and "*" not in paper
    bands = text.split("## 工具认为便宜的，后来涨了吗", 1)[1]
    assert "收盘价是 Polymarket 的记录里开赛前 10 分钟到前 1 分钟之间买卖中间价的中位数" in bands
    assert "代替" not in bands


def test_ingest_asks_for_closes_several_at_a_time_with_a_client_each(tmp_path, monkeypatch):
    from nbapoly import cli
    from nbapoly.ingest import CLOSE_WORKERS

    calls = []
    monkeypatch.setattr(cli, "ingest_closes", lambda *a, **k: calls.append((a, k)) or (0, 0))
    made = []
    monkeypatch.setattr(cli, "PolymarketClient", lambda: made.append(object()) or made[-1])
    argv = ["ingest", "--db", str(tmp_path / "nbapoly.sqlite"), "--no-boxes"]
    out = io.StringIO()
    assert main(argv, sportsbook=FakeEspn(), out=out, sleep=lambda s: None, now=NOW) == 0
    (((prices, _), options),) = calls
    assert options["workers"] == CLOSE_WORKERS == 4
    assert prices is made[0] and options["new_client"] is cli.PolymarketClient
    # A stand-in for the data API is shared by the workers.
    stand_in = FakePrices()
    assert run_with(argv, sportsbook=FakeEspn(), prices=stand_in)[0] == 0
    assert calls[1][0][0] is stand_in and calls[1][1]["new_client"] is None


def test_review_says_how_many_closes_are_still_only_the_last_scans(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    two_scans_with_a_bet(db)
    prices = closing_at_last_books(db)
    kept = "nba-phx-hou-2026-12-06-total-221pt5:0"
    prices.history = {kept: prices.history[kept]}  # Polymarket has a record of one market only
    fetch_closes(db, prices)
    status, text = run_with(["review", "--db", str(db)])
    bands = text.split("## 工具认为便宜的，后来涨了吗", 1)[1]
    # 4 entries of that market have the real close; the first scan's other 16 have the second's.
    assert (
        "其中 16 条记录还没有取到，先用开赛前最后一次扫描的中间价代替，离开赛的时间中位数是 9.5 小时。"
        in bands
    )
    assert "| 0.225* |" in text


def test_ingest_keeps_the_results_when_the_closes_cannot_be_fetched(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    two_scans_with_a_bet(db)
    espn = FakeEspn({"202612": [CELTICS_PISTONS_FINAL]})
    down = FakePrices(error=HttpError("clob.polymarket.com failed after 3 attempts: HTTP 502"))
    status, text = fetch_closes(db, down, espn=espn)
    assert status == 0
    assert "读到 1 场比赛" in text
    assert "收盘价这次没取全：clob.polymarket.com failed after 3 attempts: HTTP 502。" in text
    with Store(db) as store:
        assert len(store.markets_awaiting_close(TIP)) == 9

    blocked = FakePrices(error=BlockedHost("clob.polymarket.com is blocked by the network policy"))
    status, text = fetch_closes(db, blocked, espn=espn)
    assert status == 3
    assert "读到 1 场比赛" in text and "网络策略拦截了请求" in text


def test_review_leaves_out_what_had_no_price_and_closes_it_cannot_vouch_for(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    wide = "nba-phx-hou-2026-12-06-spread-home-7pt5"
    thin = "nba-phx-hou-2026-12-06-spread-home-8pt5"
    source, espn = scan_inputs()
    # One market is quoted 12 cents apart from the start: its middle is not a price.
    source.available[f"{wide}:0"] = OrderBook(bids=[Level(0.50, 900)], asks=[Level(0.62, 900)])
    source.available[f"{wide}:1"] = OrderBook(bids=[Level(0.38, 900)], asks=[Level(0.50, 900)])
    run_with(["scan", "--db", str(db)], source, espn)
    # By the second scan another has lost its bids.
    source.available[f"{thin}:0"] = OrderBook(bids=[], asks=[Level(0.55, 900)])
    source.available[f"{thin}:1"] = OrderBook(bids=[Level(0.45, 900)], asks=[])
    run_with(["scan", "--db", str(db)], source, espn, now=NOW + timedelta(hours=3))
    prices = closing_at_last_books(db, **{thin.replace("-", "_"): 0.275})
    fetch_closes(db, prices)

    with Store(db) as store:
        found = review(store, simulations=50_000)
        assert store.closing_price(f"{thin}:0", TIP) == (0.275, TIP - timedelta(minutes=2))
    labels = {entry.label for entry in found.entries}
    assert "Rockets -7.5" not in labels and "Suns +7.5" not in labels
    # 7 of the 8 markets at the first scan, 6 at the second: the wide one never counts, the
    # emptied one once.
    assert len(found.entries) == 14 + 12
    emptied = [entry for entry in found.entries if entry.label in ("Rockets -8.5", "Suns +8.5")]
    assert [entry.taken_at for entry in emptied] == [NOW, NOW]
    # Polymarket recorded a middle for the emptied book all the same; it is not taken for a close.
    assert all(entry.close is None for entry in emptied)
    assert all(entry.close_source == "history" for entry in found.entries if entry not in emptied)


def test_review_follows_polymarket_s_main_line_from_each_scan_to_the_close(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    # The sportsbook has 221.5 all day. Polymarket starts two points above it and is half a
    # point above three hours later.
    source, espn = scan_inputs(total_shift=2.0)
    run_with(["scan", "--db", str(db)], source, espn)
    source, _ = scan_inputs(total_shift=0.5)
    run_with(["scan", "--db", str(db)], source, espn, now=NOW + timedelta(hours=3))

    with Store(db) as store:
        early = review(store, simulations=50_000)
        first, second = store.anchors("nba-phx-hou-2026-12-06")
    # The sportsbook's prices lean to the under, which puts Polymarket a little further above
    # it than the ladders were built.
    assert first.total_gap == pytest.approx(2.0, abs=0.4)
    assert second.total_gap == pytest.approx(0.5, abs=0.4)
    # No closing prices yet: the second scan stands in for the close, so only the first is read.
    assert {(f.taken_at, f.source) for f in early.followings} == {(NOW, "scan")}
    total, margin = (next(f for f in early.followings if f.kind == k) for k in ("total", "margin"))
    assert total.gap == pytest.approx(-first.total_gap)  # the sportsbook below Polymarket
    assert total.move == pytest.approx(-1.5, abs=0.2)
    assert total.followed == pytest.approx(1.5, abs=0.2)
    assert margin.gap == pytest.approx(0.0, abs=0.2) and margin.move == pytest.approx(0.0, abs=0.2)
    assert early.lead("total") is None  # one game

    # By the close Polymarket has come all the way: its totals are priced as the sportsbook's.
    level = simulate(implied_by_lines(-9.5, 221.5), n=200_000, seed=0)
    prices = closing_at_last_books(
        db,
        nba_phx_hou_2026_12_06_total_219pt5=round(level.total_over(219.5).win, 3),
        nba_phx_hou_2026_12_06_total_221pt5=round(level.total_over(221.5).win, 3),
        nba_phx_hou_2026_12_06_total_223pt5=round(level.total_over(223.5).win, 3),
    )
    fetch_closes(db, prices)
    with Store(db) as store:
        late = review(store, simulations=50_000)
    totals = sorted((f for f in late.followings if f.kind == "total"), key=lambda f: f.taken_at)
    assert [f.source for f in totals] == ["history", "history"]
    assert [f.gap for f in totals] == [
        pytest.approx(-first.total_gap),
        pytest.approx(-second.total_gap),
    ]
    assert [f.move for f in totals] == [pytest.approx(-2.0, abs=0.2), pytest.approx(-0.5, abs=0.2)]
    margins = [f for f in late.followings if f.kind == "margin"]
    assert len(margins) == 2 and all(abs(f.move) < 0.2 for f in margins)

    status, text = run_with(["review", "--db", str(db)])
    section = text.split("## 两个基准不一致时，Polymarket 后来跟了没有", 1)[1]
    assert "| 让分 | 2 | 1 |" in section and "| 全场大小分 | 2 | 1 |" in section
    assert "场次太少" in section  # no share is worked out from one game
    # One reading had a gap of a point or more, and Polymarket closed all two points of it.
    assert re.search(r"\| 1 个（1 场），平均 \+[12]\.\d\d 分 \|", section)
    assert "| 没有 |" in section  # the spreads never differed
    assert "终点是按收盘价读出的 Polymarket 主盘。" in section and "代替" not in section


def test_review_says_when_the_last_scan_stands_in_for_polymarket_s_closing_line(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    source, espn = scan_inputs(total_shift=2.0)
    run_with(["scan", "--db", str(db)], source, espn)
    run_with(["scan", "--db", str(db)], source, espn, now=NOW + timedelta(hours=3))
    status, text = run_with(["review", "--db", str(db)])
    section = text.split("## 两个基准不一致时，Polymarket 后来跟了没有", 1)[1]
    assert "| 全场大小分 | 1 | 1 |" in section
    assert "1 个（1 场），平均 +0.00 分" in section or "平均 -0.00 分" in section
    assert "其中 1 个读数的比赛还没有收盘价，先用开赛前最后一次扫描时的主盘代替。" in section


def test_review_lists_a_held_bet_apart_with_why_it_was_held(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    rockets_with_eason_scoring(db)
    two_scans_with_a_bet(db)
    status, text = run_with(["review", "--db", str(db)])
    assert status == 0
    assert "这段时间里第一版没有记过模拟下注。" in text
    held = text.split("### 被搁置的模拟下注", 1)[1].split("\n## ", 1)[0]
    assert "| Rockets -19.5 |" in held and "关键球员状态未定，等消息：Tari Eason" in held


def test_review_of_an_archive_with_one_scan_says_what_is_missing(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    source, espn = scan_inputs()
    run_with(["scan", "--db", str(db)], source, espn)
    status, text = run_with(["review", "--db", str(db)])
    assert status == 0
    assert "复盘了 1 次扫描" in text and "这段时间里第一版没有记过模拟下注。" in text
    assert "还没有可以比的收盘价" in text


def test_review_without_scans_or_database_says_so(tmp_path):
    missing = tmp_path / "nowhere.sqlite"
    status, text = run_with(["review", "--db", str(missing)])
    assert status == 1 and "还不存在" in text
    assert not missing.exists()
    empty = tmp_path / "empty.sqlite"
    Store(empty).close()
    status, text = run_with(["review", "--db", str(empty)])
    assert status == 0 and "库里还没有扫描存档" in text
    status, text = run_with(["review", "--db", str(empty), "--since", "yesterday"])
    assert status == 2 and "--since" in text


# --- news in a scan -----------------------------------------------------------------

EASON_DOUBT = espn_article(
    50699001,
    "Rockets' Tari Eason questionable vs. Suns with illness",
    "2026-12-06T05:10:00Z",
    teams=(10, 21),
    athletes=((4433137, "Tari Eason"),),
)
#: The night's recap is filed under both teams too, and is not reporting.
RECAP = espn_article(
    50699002,
    "Rockets beat Suns despite Eason exiting with illness",
    "2026-12-06T04:00:00Z",
    kind="Recap",
    teams=(10, 21),
)
NEWS = {None: [EASON_DOUBT, RECAP], "phx": [MURRAY_TRADE, RECAP], "hou": [EASON_DOUBT]}


def test_scan_lists_the_news_about_its_games_and_archives_the_reporting(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    source, espn = scan_inputs(news=NEWS)
    status, text = run_with(["scan", "--db", str(db)], source, espn)
    assert status == 0
    # The league's feed first, then each team playing.
    assert espn.news_asked == [None, "hou", "phx"]
    section = text.split("## 相关新闻", 1)[1].split("\n## ", 1)[0]
    listed = [line for line in section.splitlines() if line.startswith("| 太阳 @ 火箭")]
    assert len(listed) == 2
    assert (
        "| **3 小时前** | 伤病/复出 | Rockets' Tari Eason questionable vs. Suns with illness |"
        in listed[0]
    )
    # Published 58.7 hours before the scan, which rounds to two days.
    assert "| 2 天前 | 交易/签约 | [Sources: Suns trading Jalen Green to Pelicans" in listed[1]
    assert "Dejounte Murray" in listed[1]  # the injury list knows him; Jalen Green it does not
    assert "新闻源这次没取到" not in text
    with Store(db) as store:
        assert [(item.id, seen) for item, seen in store.news()] == [
            ("50699001", NOW),
            ("50670615", NOW),
        ]


def test_scan_marks_the_news_no_earlier_scan_of_the_game_saw(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    source, espn = scan_inputs(news=NEWS)
    _, first = run_with(["scan", "--db", str(db)], source, espn)
    # The game's first scan: everything is new, so nothing is marked.
    assert "（新）" not in first

    # Three hours on the Rockets' feed carries one more article. It gives a time before the
    # first scan, which did not have it: what was seen is what counts.
    ruled_out = espn_article(
        50699003,
        "Rockets rule Tari Eason out vs. Suns",
        "2026-12-06T07:55:00Z",
        teams=(10,),
        athletes=((4433137, "Tari Eason"),),
    )
    source, espn = scan_inputs(news={**NEWS, "hou": [ruled_out, EASON_DOUBT]})
    later = NOW + timedelta(hours=3)
    _, second = run_with(["scan", "--db", str(db)], source, espn, now=later)
    section = second.split("## 相关新闻", 1)[1].split("\n## ", 1)[0]
    listed = [line for line in section.splitlines() if line.startswith("| 太阳 @ 火箭")]
    assert [("（新）" in line, line.split(" | ")[3]) for line in listed] == [
        (True, "Rockets rule Tari Eason out vs. Suns"),
        (False, "Rockets' Tari Eason questionable vs. Suns with illness"),
        (False, listed[2].split(" | ")[3]),
    ]
    assert "Suns trading Jalen Green" in listed[2]
    assert "标（新）的是上一次扫描之后才出现的，或者标题改过的。" in section
    with Store(db) as store:
        seen = {item.id: at for item, at in store.news()}
    assert seen == {"50699003": later, "50699001": NOW, "50670615": NOW}

    # The same again: nothing new.
    _, third = run_with(["scan", "--db", str(db)], source, espn, now=later + timedelta(hours=1))
    section = third.split("## 相关新闻", 1)[1].split("\n## ", 1)[0]
    assert "（新）" not in section and "这些标题上一次扫描时都已经有了。" in section

    # ESPN rewrites a headline in place as the story moves on; the article keeps its id.
    reworded = copy.deepcopy(EASON_DOUBT)
    reworded["headline"] = "Rockets' Tari Eason doubtful vs. Suns with illness"
    source, espn = scan_inputs(news={**NEWS, None: [reworded], "hou": [ruled_out, reworded]})
    _, fourth = run_with(["scan", "--db", str(db)], source, espn, now=later + timedelta(hours=2))
    section = fourth.split("## 相关新闻", 1)[1].split("\n## ", 1)[0]
    listed = [line for line in section.splitlines() if line.startswith("| 太阳 @ 火箭")]
    marked = [line.split(" | ")[3] for line in listed if "（新）" in line]
    assert marked == ["Rockets' Tari Eason doubtful vs. Suns with illness"]
    with Store(db) as store:
        assert [words for words, _ in store.news_wordings("50699001")] == [
            "Rockets' Tari Eason questionable vs. Suns with illness",
            "Rockets' Tari Eason doubtful vs. Suns with illness",
        ]


def test_scan_without_a_database_still_lists_the_news():
    source, espn = scan_inputs(news=NEWS)
    status, text = run_with(["scan"], source, espn)
    assert status == 0
    assert "## 相关新闻" in text and "Rockets' Tari Eason questionable" in text


def test_scan_goes_on_without_the_news_when_the_feed_is_down():
    down = HttpError("site.api.espn.com failed after 3 attempts: HTTP 503")
    source, espn = scan_inputs(news=NEWS, news_errors={None: down})
    status, text = run_with(["scan"], source, espn)
    assert status == 0
    assert "DraftKings：火箭 -9.5，总分 221.5" in text and "## 伤病名单" in text
    assert "## 相关新闻" not in text
    assert (
        "有 1 个新闻源这次没取到：全联盟（site.api.espn.com failed after 3 attempts: HTTP 503）"
        in text
    )
    # The teams' feeds are not tried once the league's has failed.
    assert espn.news_asked == [None]


def test_scan_says_which_teams_news_it_could_not_read_and_keeps_the_rest():
    source, espn = scan_inputs(news=NEWS, news_errors={"phx": HttpError("HTTP 500")})
    status, text = run_with(["scan"], source, espn)
    assert status == 0
    assert espn.news_asked == [None, "hou", "phx"]
    assert "Rockets' Tari Eason questionable" in text
    assert "Suns trading Jalen Green" not in text
    assert "有 1 个新闻源这次没取到：PHX（HTTP 500）" in text


def test_scan_reports_a_blocked_news_host_like_any_other():
    blocked = BlockedHost("site.api.espn.com is blocked by the network policy", status=403)
    source, espn = scan_inputs(news_errors={"hou": blocked})
    status, text = run_with(["scan"], source, espn)
    assert status == 3
    assert "网络策略拦截了请求" in text


# --- ingest and backtest ------------------------------------------------------------


def test_ingest_updates_recent_months_and_fetches_missing_box_scores(tmp_path):
    db = tmp_path / "data" / "nbapoly.sqlite"
    espn = FakeEspn(
        {"202612": [CELTICS_PISTONS_FINAL, SUNS_ROCKETS_UPCOMING]},
        summaries={"401909452": CELTICS_PISTONS_SUMMARY},
    )
    status, text = run_with(["ingest", "--db", str(db)], sportsbook=espn)
    assert status == 0
    # Last month as well: its late games finish after the month has turned.
    assert espn.asked == ["202611", "202612", "401909452"]
    assert "读到 2 场比赛，补了 1 场的技术统计" in text
    with Store(db) as store:
        assert [g.espn_id for g in store.games()] == ["401909452", "401909460"]
        assert store.team_boxes("401909452")["det"].fga == 87


def test_ingest_in_january_reaches_back_into_december(tmp_path):
    espn = FakeEspn()
    out = io.StringIO()
    status = main(
        ["ingest", "--db", str(tmp_path / "nbapoly.sqlite"), "--no-boxes"],
        sportsbook=espn, out=out, sleep=lambda seconds: None,
        now=datetime(2027, 1, 3, 9, 0, tzinfo=timezone.utc),
    )  # fmt: skip
    assert status == 0
    assert espn.asked == ["202612", "202701"]


def test_ingest_of_a_whole_season_asks_for_every_month(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    espn = FakeEspn(
        {"202612": [CELTICS_PISTONS_FINAL, SUNS_ROCKETS_UPCOMING]},
        summaries={"401909452": CELTICS_PISTONS_SUMMARY},
    )
    status, text = run_with(["ingest", "--db", str(db), "--season", "2027"], sportsbook=espn)
    assert status == 0
    assert espn.asked == [
        "202610", "202611", "202612", "202701", "202702", "202703", "202704", "202705", "202706",
        "401909452",
    ]  # fmt: skip
    assert "读到 2 场比赛，补了 1 场的技术统计；相关赛季库内共有 1 场已完赛的比赛。" in text
    with Store(db) as store:
        assert store.games_without_box(2027) == []
        assert store.games(completed=True)[0].line.home_spread == 5.5

    # Run again: nothing is missing any more, so no summary is asked for.
    espn.asked.clear()
    status, text = run_with(["ingest", "--db", str(db), "--season", "2027"], sportsbook=espn)
    assert "401909452" not in espn.asked and "补了 0 场的技术统计" in text


def test_ingest_can_skip_box_scores_and_lists_what_it_could_not_read(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    guest = espn_event("401900999", "2026-12-06T01:00Z", away_id=13, home_id=99)
    espn = FakeEspn({"202612": [CELTICS_PISTONS_FINAL, guest]})
    status, text = run_with(
        ["ingest", "--db", str(db), "--season", "2027", "--no-boxes"], sportsbook=espn
    )
    assert status == 0
    assert "401909452" not in espn.asked
    assert "读到 1 场比赛，补了 0 场的技术统计" in text
    assert "有 1 项没能读入：" in text and "- 401900999" in text


def test_backtest_reads_the_database_and_prints_the_report(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    with Store(db) as store:
        for number in range(6):
            game = played(
                number, "lal", "okc", 100 + number, 108, line=BookLine("DraftKings", -4.5, 215.5)
            )
            store.record_game(game, game.start)
    status, text = run_with(["backtest", "--db", str(db), "--warmup", "2"])
    assert status == 0
    assert text.startswith("# 球队基线模型回测")
    assert "| 2026-27 | 6 |" in text
    assert "和博彩公司盘口比（2026-27 赛季，去掉开头 2 场）" in text
    assert "| 收盘线 | 4 |" in text


def test_backtest_adds_the_line_up_check_when_box_scores_are_on_record(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    games, boxes, _, _ = lineup_season()
    with Store(db) as store:
        for game in games:
            store.record_game(game, game.start)
            store.record_line(game.espn_id, game.line)
            store.record_box(game.espn_id, [], boxes[game.espn_id])
    status, text = run_with(["backtest", "--db", str(db), "--warmup", "0"])
    assert status == 0
    assert "## 把当晚的阵容算进去（18 场）" in text
    assert "| 球队模型加阵容 | 18 |" in text
    assert "阵容调整里，开盘之后才进入盘口的比例" in text


def test_backtest_without_data_says_what_to_do_and_creates_nothing(tmp_path):
    db = tmp_path / "missing" / "nbapoly.sqlite"
    status, text = run_with(["backtest", "--db", str(db)])
    assert status == 1
    assert "还没有比赛结果，先运行 ingest" in text
    assert not db.exists() and not db.parent.exists()


@pytest.mark.parametrize(
    "argv, message",
    [
        (["scan", "--bankroll", "0"], "--bankroll 必须大于 0"),
        (["scan", "--tz", "Mars/Olympus"], "不认识的时区"),
        (["scan", "--hours", "-1"], "--hours 必须大于 0"),
        (["backtest", "--warmup", "-1"], "--warmup 不能小于 0"),
        (["backtest", "--season", "27"], "--season 是赛季结束的年份"),
        (["ingest", "--season", "20267"], "--season 是赛季结束的年份"),
    ],
)
def test_bad_options_of_the_newer_commands_are_rejected_too(argv, message):
    espn = FakeEspn()
    status, text = run_with(argv, FakeSource([]), espn)
    assert status == 2
    assert message in text
    assert espn.asked == []


def test_spreads_paper_follows_draftkings_once_and_the_review_settles_it(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    # Polymarket has the Rockets 1.5 points better than DraftKings' 9.5.
    source, espn = scan_inputs(margin_shift=1.5)
    status, text = run_with(
        ["scan", "--db", str(db), "--spreads-paper", "--tz", "Asia/Shanghai"], source, espn
    )
    assert status == 0
    assert "模拟盘这次记了：第一版 0 笔；让分跟 DraftKings 1 笔。全部只记录，不是下注建议。" in text
    section = text.split("## 让分模拟盘：跟 DraftKings（只记录，不建议下注）", 1)[1]
    section = section.split("\n## ", 1)[0]
    assert "**这是模拟盘，不是下注建议，也没有被证明有用。**" in section
    (row,) = [line for line in section.splitlines() if line.startswith("| 太阳 @ 火箭")]
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    assert cells[1] == "12-07 04:30" and cells[2].startswith("Suns +")
    assert float(cells[4]) <= 10  # at most 1% of the 1,000 bankroll
    polymarket, draftkings = cells[5].split(" → ")
    assert polymarket.startswith("火箭 -") and draftkings == "火箭 -9.5"
    assert float(polymarket.split()[1]) == pytest.approx(-11.0, abs=0.2)
    assert text.index("## 第一版模拟盘") < text.index("## 让分模拟盘") < text.index("## 卖价")
    with Store(db) as store:
        (call,) = store.totals_b_calls("spreads-dk-1pt").values()
    assert call["label"] == cells[2] and call["taken_at"] == NOW.isoformat()
    assert (call["polymarket"], call["model"]) == (pytest.approx(11.0, abs=0.2), 9.5)

    # The next scan does not call the game again; it shows the bet with the ask now.
    _, later = run_with(
        ["scan", "--db", str(db), "--spreads-paper"], source, espn, now=NOW + timedelta(hours=3)
    )
    assert "让分跟 DraftKings 0 笔" in later
    assert "之前记下、还没开赛的模拟下注" in later.split("## 让分模拟盘", 1)[1]

    rockets_win_by(db, 9)  # the Suns cover any handicap above 9
    status, review_text = run_with(["review", "--db", str(db)])
    assert status == 0
    section = review_text.split("## 让分模拟盘（跟 DraftKings）的成绩（只记录，不建议下注）", 1)[1]
    (row,) = [line for line in section.splitlines() if line.startswith("| 12-06 08:00")]
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    assert cells[2] == call["label"] and cells[8] == "赢"
    assert "有 1 场比赛扫描时两边差 1 分以上，其中 1 场记了模拟下注。共 1 注" in section


def test_spreads_paper_leaves_a_game_where_the_two_agree(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    source, espn = scan_inputs(margin_shift=0.4)
    status, text = run_with(["scan", "--db", str(db), "--spreads-paper"], source, espn)
    assert status == 0 and "让分跟 DraftKings 0 笔" in text
    assert "还没判断的比赛：1 场两边差不到 1 分。" in text
    with Store(db) as store:
        assert store.totals_b_calls("spreads-dk-1pt") == {}


def player_model_at(margin: float, total: float | None = None, overtime: float = 0.0):
    """Stand-in for the player model: every game the scan priced at ``margin`` (and ``total``).

    ``total`` is regulation's; the game's total with overtime adds ``overtime``.
    """
    from types import SimpleNamespace

    import nbapoly.cli as cli

    def run(args, result, snap, book_games, **_):
        views = {
            g.game.slug: (
                g.game,
                SimpleNamespace(
                    margin=margin,
                    sd=14.4,
                    home_win=0.5,
                    game=SimpleNamespace(start=g.start, espn_id="live:" + g.game.slug),
                ),
            )
            for g in result.games
            if g.start is not None and g.start > snap.taken_at
        }
        return cli._PlayerRun(views, None, SimpleNamespace(), None)

    def points(context, view):
        if total is None:
            raise ValueError("no total")
        return total / 2 + margin / 2, total / 2 - margin / 2, total + overtime

    return run, points


def test_with_players_runs_the_versions_beside_the_originals_and_the_review_settles_them(
    tmp_path, monkeypatch
):
    import nbapoly.cli as cli

    db = tmp_path / "nbapoly.sqlite"
    # Polymarket has the Rockets 1.5 points better than DraftKings' 9.5; the player model
    # has the game level, which moves DraftKings' line to 9.5 - 0.13 * 9.5 = 8.27. Its
    # regulation total of 225.5 moves the anchors' 220.5 by 0.5; the point of overtime
    # on top counts only where the model is set against Polymarket's lines.
    run, points = player_model_at(0.0, total=225.5, overtime=1.0)
    monkeypatch.setattr(cli, "_player_model", run)
    monkeypatch.setattr("nbapoly.liveplayers.points", points)
    source, espn = scan_inputs(margin_shift=1.5)
    argv = ["scan", "--db", str(db), "--spreads-paper", "--with-players", "--tz", "Asia/Shanghai"]
    argv += ["--history", str(tmp_path / "none.sqlite")]  # totals model B has no data here
    status, text = run_with(argv, source, espn)
    assert status == 0
    assert (
        "模拟盘这次记了：第一版 0 笔；让分跟 DraftKings 1 笔；第一版+球员模型 0 笔；"
        "总分新模型+球员模型 0 笔；让分跟 DK+球员模型 1 笔。全部只记录，不是下注建议。" in text
    )
    assert (
        text.index("## 让分模拟盘：跟 DraftKings（")
        < text.index("## 第一版+球员模型 模拟盘")
        < text.index("## 总分新模型+球员模型 模拟盘")
        < text.index("## 让分模拟盘：跟 DraftKings+球员模型")
        < text.index("## 卖价")
    )
    first = text.split("## 第一版+球员模型 模拟盘", 1)[1].split("\n## ", 1)[0]
    assert (
        "| 12-07 04:30 | 太阳 @ 火箭 | 火箭 -9.6 → 火箭 -8.4 | 平手 | 220.5 → 221.0 | 225.5 |"
        in first
    )
    totals = text.split("## 总分新模型+球员模型 模拟盘", 1)[1].split("\n## ", 1)[0]
    assert "这次没算成：缺数据文件" in totals
    section = text.split("## 让分模拟盘：跟 DraftKings+球员模型", 1)[1].split("\n## ", 1)[0]
    (row,) = [line for line in section.splitlines() if line.startswith("| 太阳 @ 火箭")]
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    assert cells[2].startswith("Suns +") and cells[5].endswith("→ 火箭 -8.3")
    with Store(db) as store:
        (call,) = store.totals_b_calls("spreads-dk-players").values()
        (original,) = store.totals_b_calls("spreads-dk-1pt").values()
        (margin,) = store.player_margins()
        kept = store.player_totals(liveplayers.PLAY_VERSION)
        assert store.player_totals() == {}  # kept under the chance of playing they came from
    assert list(kept.values()) == [pytest.approx((112.75, 112.75, 226.5))]
    assert call["model"] == pytest.approx(9.5 * 0.87) and original["model"] == 9.5
    assert call["polymarket"] == pytest.approx(original["polymarket"])
    assert (margin["margin"], margin["taken_at"]) == (0.0, NOW.isoformat())
    assert margin["plain_margin"] == 0.0  # no news read: the same without it

    from test_livetotals import NOW as TOTALS_NOW
    from test_livetotals import fixed_model, totals_ladder

    from nbapoly import livetotals, withplayers

    markets, books = totals_ladder(217.0)  # a call of the totals version, made elsewhere
    due = livetotals.due(markets, TOTALS_NOW)
    calls, _ = livetotals.make_calls(due, books, fixed_model(223.0), TOTALS_NOW)
    with Store(db) as store:
        store.record_totals_b_call(calls[0], withplayers.TOTALS_RULE)
    rockets_win_by(db, 9)
    status, review_text = run_with(["review", "--db", str(db)])
    assert status == 0
    totals_at = review_text.index("## 总分新模型+球员模型 模拟盘的成绩")
    assert totals_at < review_text.index("## 让分模拟盘（跟 DraftKings+球员模型）的成绩")
    assert "## 第一版+球员模型 模拟盘的成绩" not in review_text  # no bets yet, no section

    # The registered comparison: both spreads rules bet on the game the model worked out;
    # the totals call made elsewhere has no record of the model at its scan, so it is out.
    window = ["--from", "2026-12-01", "--to", "2026-12-31"]
    status, compared = run_with(["players", "versions", "--db", str(db), *window])
    assert status == 0
    assert "| 让分跟 DraftKings | 原规则 | 1 | 1 |" in compared
    assert "| 让分跟 DraftKings | +球员模型 | 1 | 1 |" in compared
    assert "| 总分新模型 | +球员模型 | 0 | 0 |" in compared


def test_with_players_and_a_model_close_to_draftkings_calls_only_the_original(
    tmp_path, monkeypatch
):
    import nbapoly.cli as cli

    db = tmp_path / "nbapoly.sqlite"
    # The model has the Rockets by 15: DraftKings' 9.5 moves to 10.2, under a point from 11.
    run, points = player_model_at(15.0)
    monkeypatch.setattr(cli, "_player_model", run)
    monkeypatch.setattr("nbapoly.liveplayers.points", points)
    source, espn = scan_inputs(margin_shift=1.5)
    argv = ["scan", "--db", str(db), "--spreads-paper", "--with-players"]
    status, text = run_with(argv + ["--history", str(tmp_path / "none.sqlite")], source, espn)
    assert status == 0
    assert (
        "让分跟 DraftKings 1 笔；第一版+球员模型 0 笔；总分新模型+球员模型 0 笔；"
        "让分跟 DK+球员模型 0 笔" in text
    )
    section = text.split("## 让分模拟盘：跟 DraftKings+球员模型", 1)[1].split("\n## ", 1)[0]
    assert "还没判断的比赛：1 场两边差不到 1 分。" in section
    with Store(db) as store:
        assert store.totals_b_calls("spreads-dk-players") == {}
        assert len(store.totals_b_calls("spreads-dk-1pt")) == 1


def test_with_players_says_when_the_player_model_could_not_be_worked_out(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    source, espn = scan_inputs(margin_shift=1.5)
    argv = ["scan", "--db", str(db), "--with-players", "--history", str(tmp_path / "none.sqlite")]
    status, text = run_with(argv, source, espn)
    assert status == 0
    assert "第一版+球员模型 0 笔；总分新模型+球员模型 0 笔；让分跟 DK+球员模型 0 笔" in text
    assert "球员模型这次没算成，这一版没有定价：缺数据文件" in text
    totals = text.split("## 总分新模型+球员模型 模拟盘", 1)[1].split("\n## ", 1)[0]
    assert "这次没算成：缺数据文件" in totals
    section = text.split("## 让分模拟盘：跟 DraftKings+球员模型", 1)[1].split("\n## ", 1)[0]
    assert "这次没算成：缺数据文件" in section
    with Store(db) as store:
        assert store.player_margins() == [] and store.rule_bets("first-players") == []


def test_the_scan_records_what_the_injury_news_did_to_the_player_model(tmp_path, monkeypatch):
    import nbapoly.cli as cli
    from test_liveplayers import AWAY, HOME, USUAL, Chances, Context

    from nbapoly import livetotals, newsplay

    db = tmp_path / "nbapoly.sqlite"
    context = Context({"hou": HOME, "phx": AWAY}, USUAL)
    told = newsplay.Read("ok", verdict="likely", basis=("a1",), reason="周六报道预计周日复出")

    chances = Chances({"star": 0.06})
    chances.version = liveplayers.PLAY_VERSION

    def run(args, result, snap, book_games, **_):
        views, plain, decisions = {}, {}, {}
        for g in result.games:
            row = livetotals.live_game(g.game, g.start)
            said = newsplay.Piece("a1", snap.taken_at - timedelta(hours=20), "STAR expected back")
            evidence = newsplay.Evidence(
                "star", "STAR", "hou", row, "questionable", "injury", None, 9, 36.0, (said,)
            )
            decisions[g.game.slug] = {"star": newsplay.decide(evidence, told)}
            plain[g.game.slug] = liveplayers.view(context, row, snap.taken_at, {}, play=chances)
            view = liveplayers.view(
                context,
                row,
                snap.taken_at,
                {},
                play=chances,
                news=newsplay.overrides(decisions[g.game.slug]),
            )
            views[g.game.slug] = (g.game, view)
        readings = newsplay.Readings(decisions, read=1)
        return cli._PlayerRun(views, None, context, {}, plain, readings)

    monkeypatch.setattr(cli, "_player_model", run)
    source, espn = scan_inputs(margin_shift=1.5)
    status, text = run_with(
        ["scan", "--db", str(db), "--players", "--tz", "Asia/Shanghai"], source, espn
    )
    assert status == 0
    section = text.split(liveplayers.HEADING, 1)[1]
    assert "STAR（出战成疑；新闻：预计会打，上场概率 93%（只看报告 6%）" in section
    assert (
        "| 太阳 @ 火箭 | 火箭 STAR | 出战成疑 | 预计会打 | 93% / 6% | — | 周六报道预计周日复出 |"
        in section
    )
    with Store(db) as store:
        (margin,) = store.player_margins()
        (news,) = store.player_news()
        (call,) = store.player_calls().values()
    assert margin["margin"] > margin["plain_margin"]
    assert (news["athlete"], news["state"], news["verdict"], news["why"]) == (
        "star",
        "questionable",
        "likely",
        "news",
    )
    assert news["chance"] == newsplay.CHANCES["likely"] and news["report_chance"] == 0.06
    star = next(p for p in json.loads(call["players"])["home"]["players"] if p["id"] == "star")
    assert (star["news"], star["report_chance"]) == ("likely", 0.06)
    assert call["play"] == liveplayers.PLAY_VERSION


def test_a_game_espn_lists_at_a_neutral_site_is_priced_without_a_home_edge():
    from types import SimpleNamespace

    import nbapoly.cli as cli
    from nbapoly.polymarket import Game

    tip = datetime(2026, 12, 12, 1, 0, tzinfo=timezone.utc)

    def scanned_game(away, home):
        slug = f"nba-{away}-{home}-2026-12-11"
        return SimpleNamespace(
            game=Game(slug=slug, away=away, home=home, date="2026-12-11"), start=tip
        )

    def on_espn(espn_id, away, home, neutral):
        return EspnGame(
            espn_id=espn_id, start=tip, season=2027, season_type=2, home=home, away=away,
            neutral=neutral, status="STATUS_SCHEDULED", completed=False,
        )  # fmt: skip

    games = [scanned_game("sas", "bos"), scanned_game("lac", "min"), scanned_game("gsw", "nop")]
    espn = [on_espn("1", "sas", "bos", True), on_espn("2", "lac", "min", False)]
    rows = cli._live_rows(games, espn)
    assert rows["nba-sas-bos-2026-12-11"].neutral is True  # the NBA Cup final
    assert rows["nba-lac-min-2026-12-11"].neutral is False
    assert rows["nba-gsw-nop-2026-12-11"].neutral is False  # not on ESPN's scoreboard: as before


def test_the_player_model_reads_each_side_roster_and_does_without_one_it_cannot_read():
    import nbapoly.cli as cli

    class Book:
        def __init__(self) -> None:
            self.asked: list[str] = []

        def roster(self, team: str) -> dict[str, str]:
            self.asked.append(team)
            if team == "sac":
                raise HttpError("site.api.espn.com answered HTTP 500")
            return {"1": "A"}

    book = Book()
    assert cli._rosters(book, ["bkn", "sac"]) == ({"bkn": {"1": "A"}}, ["sac"])
    assert book.asked == ["bkn", "sac"]
    # A source without rosters (or none at all) leaves every team to its box scores.
    assert cli._rosters(object(), ["bkn"]) == ({}, [])
    assert cli._rosters(None, ["bkn"]) == ({}, [])

    class Blocked:
        def roster(self, team: str) -> dict[str, str]:
            raise BlockedHost("site.api.espn.com is blocked by the network policy")

    with pytest.raises(BlockedHost):
        cli._rosters(Blocked(), ["bkn"])


def test_rosters_are_no_longer_asked_for_after_two_failures_in_a_row():
    import nbapoly.cli as cli

    class Down:
        def __init__(self, failing) -> None:
            self.failing = failing
            self.asked: list[str] = []

        def roster(self, team: str) -> dict[str, str]:
            self.asked.append(team)
            if team in self.failing:
                raise HttpError("site.api.espn.com answered HTTP 503")
            return {"1": "A"}

    teams = ["bkn", "bos", "chi", "den", "det"]
    down = Down({"bos", "chi", "den", "det"})
    assert cli._rosters(down, teams) == ({"bkn": {"1": "A"}}, ["bos", "chi", "den", "det"])
    assert down.asked == ["bkn", "bos", "chi"]  # the last two are not asked
    # A roster read between two failures starts the count again.
    now_and_then = Down({"bos", "den"})
    assert cli._rosters(now_and_then, teams)[1] == ["bos", "den"]
    assert now_and_then.asked == teams


def test_a_roster_too_short_to_be_used_is_reported_as_not_read():
    from types import SimpleNamespace

    import nbapoly.cli as cli
    from nbapoly.minutes import ROSTER_MINIMUM

    full = {str(n): f"P{n}" for n in range(ROSTER_MINIMUM)}
    read = {"bos": full, "bkn": {"1": "A", "2": "B"}}
    # What Knowledge.use_rosters keeps: the rosters naming enough players.
    knowledge = SimpleNamespace(rosters={"bos": full}, moves={"bos": ((), ())})
    summary = cli._roster_summary(read, ["sac"], knowledge)
    assert summary.read == ("bos",) and summary.unread == ("sac", "bkn")
    assert summary.short == {"bkn": 2} and summary.moves == {"bos": ((), ())}


def test_the_scan_keeps_the_rosters_it_read(tmp_path, monkeypatch):
    import nbapoly.cli as cli
    from test_ownmodel import stub_player_model

    stub_player_model(monkeypatch)
    stubbed = cli._player_model
    read = {"hou": {str(n): f"Rocket {n}" for n in range(15)}, "phx": {"1": "Sun"}}

    def with_rosters(*args, **options):
        return replace(stubbed(*args, **options), read_rosters=read)

    monkeypatch.setattr(cli, "_player_model", with_rosters)
    db = tmp_path / "scan.sqlite"
    status, _ = run_with(["scan", "--db", str(db), "--own"], *scan_inputs())
    assert status == 0
    with Store(db) as store:
        assert store.rosters_at(NOW) == read
        assert store.rosters_at(NOW + timedelta(hours=1)) == {}


def test_history_fetch_leaves_out_the_games_the_history_database_has_read(tmp_path, monkeypatch):
    import sqlite3

    import nbapoly.cli as cli
    from nbapoly.history import FetchResult

    history = tmp_path / "history.sqlite"
    with sqlite3.connect(history) as db:
        db.execute("CREATE TABLE loaded (espn_id TEXT, season INTEGER, mtime REAL, problems TEXT)")
        db.execute("INSERT INTO loaded VALUES ('401910098', 2027, 1.0, '[]')")
    db.close()
    asked = []

    def fetch(http, raw, seasons, **options):
        asked.append((list(seasons), set(options["skip"])))
        return FetchResult(seasons={2027: 371}, saved=4, already=366, failed=["2027/401910103: x"])

    monkeypatch.setattr(cli, "fetch", fetch)
    argv = ["history", "fetch", "--first-season", "2027", "--raw", str(tmp_path / "raw")]
    status, text = run_with([*argv, "--skip-loaded", str(history)])
    # A failed summary still fails the step; the routine loads what was saved anyway.
    assert status == 1 and asked == [([2027], {"401910098"})]
    assert "本次下载 4 场，之前已有 366 场，失败 1 场。" in text
    assert "失败：2027/401910103: x" in text
    run_with(argv)  # as before: without the option nothing is left out
    assert asked[1] == ([2027], set())


UTC = timezone.utc
SCANNED_AT = datetime(2026, 12, 14, 5, 49, tzinfo=UTC)  # the night's third scan


def nba_game(espn_id, start, away, home, status="STATUS_SCHEDULED", season_type=2):
    return EspnGame(
        espn_id=espn_id, start=start, season=2027, season_type=season_type, home=home, away=away,
        neutral=False, status=status, completed=status == "STATUS_FINAL",
    )  # fmt: skip


def tip(day, hour):
    return datetime(2026, 12, day, hour, 0, tzinfo=UTC)


#: US day 2026-12-13: two afternoon games already in the history database, the evening's not yet.
LAST_NIGHT = [
    nba_game("401910098", tip(13, 20), "bos", "bkn", "STATUS_FINAL"),
    nba_game("401910100", tip(13, 22), "det", "ind", "STATUS_FINAL"),
    nba_game("401910101", tip(13, 23), "hou", "chi", "STATUS_FINAL"),
    nba_game("401910103", tip(14, 2), "nop", "sac", "STATUS_FINAL"),
    nba_game("401910900", tip(14, 4), "por", "gsw", "STATUS_IN_PROGRESS"),  # under 3 hours
]
#: US day 2026-12-14: the games scanned, as ESPN's scoreboard of that day lists them.
TONIGHT = [
    nba_game("401910104", tip(15, 0), "bkn", "det"),
    nba_game("401910105", tip(15, 1), "mia", "chi"),
    nba_game("401910106", tip(15, 3), "nop", "lal"),
]


def snapshot_of(games, taken_at=SCANNED_AT):
    from types import SimpleNamespace

    from nbapoly.polymarket import Game

    def market(g):
        slug = f"nba-{g.away}-{g.home}-2026-12-14"
        game = Game(slug=slug, away=g.away, home=g.home, date="2026-12-14")
        return SimpleNamespace(game=game, start=g.start)

    return SimpleNamespace(taken_at=taken_at, markets=[market(g) for g in games])


def history_with(games):
    """The history database as the player model reads it (``HistoryData``): its games."""
    from types import SimpleNamespace

    from nbapoly.gamemodel import GameRow

    rows = [GameRow(g.espn_id, 2027, 2, g.start, g.home, g.away, False, 100, 90, 100, 90, 4)
            for g in games]  # fmt: skip
    return SimpleNamespace(games=rows)


def b2b(days, game):
    """The player model's back-to-back reading of a game: away +1, home −1 on a second night."""
    from test_liveplayers import AWAY, HOME, USUAL, Chances, Context

    from nbapoly.gamemodel import GameRow

    row = GameRow("live:x", 2027, 2, game.start, game.home, game.away, False, 0, 0, 0, 0, 4)
    context = Context({game.home: HOME, game.away: AWAY}, USUAL)
    return liveplayers.view(context, row, SCANNED_AT, days, play=Chances({})).b2b


def test_the_back_to_backs_count_last_nights_games_the_history_database_lacks(tmp_path):
    import nbapoly.cli as cli

    data = history_with(LAST_NIGHT[:1])  # the history database: Boston at Brooklyn only
    snap = snapshot_of(TONIGHT)
    with Store(tmp_path / "scan.sqlite") as store:
        for game in LAST_NIGHT + TONIGHT + [nba_game("1", tip(1, 0), "bkn", "det")]:
            store.record_game(game, SCANNED_AT - timedelta(minutes=5))
        around, problem = cli._schedule_around(store, None, snap)
    assert problem is None and "1" not in {g.espn_id for g in around}  # far from the scan
    days, playing = cli._days_played(data, TONIGHT, around, snap.markets)
    bkn_det, mia_chi, nop_lal = TONIGHT
    # Brooklyn played at home the night before, and Detroit at Indiana: both tired.
    assert b2b(days, bkn_det) == 0.0
    assert b2b(days, mia_chi) == -1.0  # Chicago hosted Houston, Miami rested
    assert b2b(days, nop_lal) == 1.0  # New Orleans was at Sacramento
    # What the scan had before: the history database, the markets and their day's scoreboard.
    before, _ = cli._days_played(data, TONIGHT, [], snap.markets)
    assert [b2b(before, game) for game in TONIGHT] == [1.0, 0.0, 0.0]
    # The games over (three hours after tip-off) that the ratings could not learn from;
    # a preseason game on a scoreboard is not one the history keeps.
    preseason = nba_game("9", tip(13, 23), "lal", "mia", season_type=1)
    unloaded = cli._unloaded(data, [*playing, preseason], SCANNED_AT)
    assert [g.espn_id for g in unloaded] == ["401910100", "401910101", "401910103"]


def test_a_game_called_off_is_no_back_to_back_and_not_a_missing_game(tmp_path):
    import nbapoly.cli as cli

    postponed = replace(LAST_NIGHT[2], status="STATUS_POSTPONED")
    snap = snapshot_of(TONIGHT)
    data = history_with([])
    days, playing = cli._days_played(data, TONIGHT, [postponed], snap.markets)
    assert b2b(days, TONIGHT[1]) == 0.0
    assert cli._unloaded(data, playing, SCANNED_AT) == ()
    canceled = replace(TONIGHT[1], status="STATUS_CANCELED")
    days, _ = cli._days_played(data, [canceled], [], [])
    assert days == {}


def test_without_a_scan_database_the_day_before_is_read_from_espn_and_its_trouble_said():
    import nbapoly.cli as cli

    class Scoreboards:
        def __init__(self, error=None):
            self.asked: list[str] = []
            self.error = error

        def scoreboard(self, dates):
            self.asked.append(dates)
            if self.error is not None:
                raise self.error
            preseason = nba_game("9", tip(13, 23), "lal", "mia", season_type=1)
            return [*LAST_NIGHT, preseason], []

    snap = snapshot_of(TONIGHT)
    espn = Scoreboards()
    around, problem = cli._schedule_around(None, espn, snap)
    assert espn.asked == ["20261213"] and problem is None
    assert [g.espn_id for g in around] == [g.espn_id for g in LAST_NIGHT]
    # A scan database with no game near the scan goes to ESPN the same way.
    with Store(":memory:") as store:
        assert cli._schedule_around(store, espn, snap)[0] == around
    down = Scoreboards(HttpError("site.api.espn.com answered HTTP 503"))
    assert cli._schedule_around(None, down, snap) == (
        [],
        "HttpError: site.api.espn.com answered HTTP 503",
    )
    assert cli._schedule_around(None, None, snap) == ([], None)
    with pytest.raises(BlockedHost):
        cli._schedule_around(None, Scoreboards(BlockedHost("blocked", status=403)), snap)


def test_a_scan_goes_on_without_a_book_it_cannot_read_and_says_so():
    source, espn = scan_inputs()
    whole = run_with(["scan"], *scan_inputs())[1]
    token = sorted(source.available)[0]
    del source.available[token]
    source.unreadable = {token: "ValueError: level price must be between 0 and 1, got 1.5"}
    status, text = run_with(["scan"], source, espn)
    assert status == 0 and text.splitlines()[:2] == whole.splitlines()[:2]
    (note,) = [line for line in text.splitlines() if "本订单簿这次读不了" in line]
    assert note.startswith(
        "有 1 本订单簿这次读不了（这些结果当作没有报价）：nba-phx-hou-2026-12-06-"
    )
    assert note.endswith(": ValueError: level price must be between 0 and 1, got 1.5")
    assert "本订单簿这次读不了" not in whole


def test_a_scoreboard_espn_cannot_give_is_read_from_the_scan_database(tmp_path):
    db = tmp_path / "scan.sqlite"
    status, before = run_with(["scan", "--db", str(db)], *scan_inputs())
    assert status == 0
    with Store(db) as store:
        kept = store.games()
    down = HttpError("site.api.espn.com answered HTTP 503")
    source, espn = scan_inputs(scoreboard_error=down)
    status, text = run_with(["scan", "--db", str(db)], source, espn, now=NOW + timedelta(minutes=5))
    assert status == 0
    # The game is priced as from ESPN's own scoreboard, and its record is left as it was.
    assert text.splitlines()[2] == before.splitlines()[2]
    assert "| 太阳 @ 火箭 | PHX @ HOU | DraftKings：火箭 -9.5，总分 221.5 |" in text
    assert text.rstrip().endswith(
        "ESPN 的赛程这次没取到，这些日子按扫描数据库里存的比赛算："
        "2026-12-06（site.api.espn.com answered HTTP 503）"
    )
    with Store(db) as store:
        assert store.games() == kept
    # Without a scan database there is nothing to fall back on.
    status, text = run_with(["scan"], *scan_inputs(scoreboard_error=down))
    assert status == 1 and "请求失败：site.api.espn.com answered HTTP 503" in text
