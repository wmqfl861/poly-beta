import re
from dataclasses import replace
from datetime import timedelta
from zoneinfo import ZoneInfo

import pytest
from boxes import (
    EXACT,
    SCORER_QUALITY,
    SCORER_SCORING,
    SHORT_HANDED_QUALITY,
    SHORT_HANDED_SCORING,
    night,
    says_swing,
    settled,
)
from games import played
from ladder import ladder
from test_backtest import FLAT, lineup_season
from test_changes import NOW as LISTED_NOW
from test_changes import THEN as LISTED_THEN
from test_changes import anchor
from test_scan import (
    ANCHOR,
    GAME,
    SIMULATIONS,
    T0,
    TIP,
    snapshot_of,
    sportsbook_game,
    suns_rockets,
)

from nbapoly import Level, OrderBook, scan, scan_markdown
from nbapoly.backtest import run_backtest
from nbapoly.changes import compare
from nbapoly.espn import BookLine, Injury, NewsItem
from nbapoly.news import Headline
from nbapoly.players import MARGIN_PER_QUALITY, TOTAL_PER_SCORING, Rotations
from nbapoly.ratings import RatingSettings
from nbapoly.report import backtest_markdown
from nbapoly.store import PlayerUsage

SHANGHAI = ZoneInfo("Asia/Shanghai")


def rows(report: str, heading: str) -> list[list[str]]:
    """Cells of the table under a heading, header and rule left out."""
    section = report.split(f"## {heading}", 1)[1].split("\n## ", 1)[0]
    lines = [line for line in section.splitlines() if line.startswith("|")]
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]


@pytest.fixture(scope="module")
def quiet():
    """A game whose ladder agrees with the sportsbook: nothing to bet."""
    markets, books = suns_rockets()
    return scan(snapshot_of(markets, books), [sportsbook_game()], simulations=SIMULATIONS)


@pytest.fixture(scope="module")
def with_bet():
    markets, books = suns_rockets()
    cheap = f"{GAME}-spread-home-19pt5:0"
    books = {**books, cheap: OrderBook(bids=[Level(0.12, 900)], asks=[Level(0.13, 900)])}
    return scan(snapshot_of(markets, books), [sportsbook_game()], simulations=SIMULATIONS)


def test_report_opens_with_when_and_how_much_was_checked(quiet):
    report = scan_markdown(quiet, tz=SHANGHAI)
    assert report.startswith("# NBA 盘口扫描（2026-12-06 16:00 CST）")
    assert (
        "检查了 1 场比赛的 30 个可买结果。模拟盘这次记了：第一版 0 笔。全部只记录，不是下注建议。"
        in report
    )
    assert "这次没有新的模拟下注。" in report
    assert "⚠" not in report and "伤病名单" not in report


def test_game_table_puts_the_sportsbook_line_in_words(quiet):
    (row,) = rows(scan_markdown(quiet, tz=SHANGHAI), "各场比赛的基准")
    when, name, codes, line, gap, expected, checked = row
    assert (when, name, codes) == ("12-07 04:30", "太阳 @ 火箭", "PHX @ HOU")
    assert line == "DraftKings：火箭 -9.5，总分 221.5"
    assert gap in ("让分一致，总分一致", "更看好太阳 0.1 分，总分一致", "更看好火箭 0.1 分，总分一致",
                   "让分一致，总分高 0.1 分", "让分一致，总分低 0.1 分")  # fmt: skip
    assert expected == f"太阳 {ANCHOR.mu_away:.1f}，火箭 {ANCHOR.mu_home:.1f}"
    assert checked == "30"


def test_away_favourite_is_named_with_its_handicap():
    tip = TIP + timedelta(hours=3)
    markets, books = ladder(
        "lal", "okc", "2026-12-06", tip,
        mu_home=111.0, mu_away=112.5, home_spreads=(-1.5, 1.5, 2.5), totals=(222.5, 224.5),
    )  # fmt: skip
    game = replace(
        sportsbook_game(BookLine("DraftKings", 1.5, 223.5), start=tip), home="okc", away="lal"
    )
    result = scan(snapshot_of(markets, books), [game], simulations=SIMULATIONS)
    (row,) = rows(scan_markdown(result), "各场比赛的基准")
    assert row[0] == "12-06 23:30"  # UTC unless a time zone is asked for
    assert row[3] == "DraftKings：湖人 -1.5，总分 223.5"


def test_nearest_table_shows_price_cost_and_why_it_is_not_a_bet(quiet):
    report = scan_markdown(quiet, tz=SHANGHAI, closest=3)
    nearest = rows(report, "卖价相对公平值最便宜的 3 个结果")
    assert len(nearest) == 3
    name, label, fair, quoted, size, cost, gap, verdict = nearest[0]
    best = quiet.closest(1)[0]
    assert (name, label) == ("太阳 @ 火箭", best.quote.label)
    assert fair == f"{best.model_prob * 100:.1f}%"
    assert quoted == f"{best.quote.book.best_bid:.3f} / {best.quote.book.best_ask:.3f}"
    assert size == "5000"
    assert cost == f"{best.entry_cost():.4f}"
    assert gap == f"{best.raw_edge * 100:+.1f} 点" and gap.startswith("-")
    assert verdict.startswith("不买：卖一价")
    assert "差距是公平概率减去买最小一单（5 份）含手续费的每份成本" in report


def test_bet_is_listed_with_its_size_and_a_warning_to_check_the_news(with_bet):
    report = scan_markdown(with_bet, tz=SHANGHAI)
    assert "第一版 1 笔" in report
    (bet,) = with_bet.bets
    (row,) = rows(report, "第一版模拟盘（只记录，不建议下注）")
    name, label, fair, market, final, cost, edge, shares, stake, limit = row
    assert (name, label) == ("太阳 @ 火箭", "Rockets -19.5")
    assert market == "12.5%"
    assert float(fair.rstrip("%")) > float(final.rstrip("%")) > 12.5  # shrunk toward the market
    assert cost == f"{bet.cost_per_share:.4f}"
    assert edge == f"{bet.edge * 100:+.1f} 点"
    assert (shares, stake) == (f"{bet.shares:.0f}", f"${bet.stake:.2f}")
    assert limit == f"{bet.taker_limit:.3f}"
    assert "先查这场比赛有没有刚出的伤病或阵容消息" in report
    # The bet also heads the list of cheapest offers.
    assert rows(report, "卖价相对公平值最便宜的 5 个结果")[0][-1] == "模拟买入"


def test_disagreeing_anchors_are_flagged_and_explained():
    markets, books = suns_rockets(margin_shift=-4.0, total_shift=3.0)
    result = scan(snapshot_of(markets, books), [sportsbook_game()], simulations=SIMULATIONS)
    report = scan_markdown(result, tz=SHANGHAI)
    (row,) = rows(report, "各场比赛的基准")
    # Read off a handful of lines quoted in tenths of a cent: good to a tenth of a point.
    found = re.fullmatch(r"⚠ 更看好太阳 (\d\.\d) 分，总分高 (\d\.\d) 分", row[4])
    assert found is not None, row[4]
    assert float(found.group(1)) == pytest.approx(4.0, abs=0.15)
    assert float(found.group(2)) == pytest.approx(3.0, abs=0.15)
    assert "标 ⚠ 的比赛两个基准差得比平时多" in report


def test_game_that_was_not_priced_shows_why(quiet):
    markets, books = suns_rockets()
    result = scan(snapshot_of(markets, books), [], simulations=SIMULATIONS)
    report = scan_markdown(result, tz=SHANGHAI)
    assert "检查了 0 场比赛的 0 个可买结果" in report
    (row,) = rows(report, "各场比赛的基准")
    assert row[1:4] == ["太阳 @ 火箭", "PHX @ HOU", "没有找到博彩公司的盘口线"]
    assert "卖价相对公平值最便宜" not in report


def test_thin_game_says_its_main_lines_could_not_be_read():
    markets, books = suns_rockets(half_spread=0.03)
    result = scan(snapshot_of(markets, books), [sportsbook_game()], simulations=SIMULATIONS)
    (row,) = rows(scan_markdown(result), "各场比赛的基准")
    assert row[4] == "主盘报价不足"


INJURED = [
    Injury("hou", "1", "Tari Eason", "Day-To-Day", updated=T0 - timedelta(hours=9),
           body_part="Illness", return_date="2026-12-06", game_time=True,
           comment="Eason (illness) is questionable for Sunday's game against the Suns."),
    Injury("hou", "2", "Fred VanVleet", "Out", updated=T0 - timedelta(days=75),
           body_part="Knee", detail="Surgery", return_date="2027-07-01", out_for_season=True),
    Injury("hou", "3", "Deep Reserve", "Out", updated=T0 - timedelta(days=3), body_part="Ankle",
           detail="Sprain"),
    Injury("phx", "4", "Dejounte Murray", "Suspension", updated=T0 - timedelta(minutes=20),
           body_part="Tailbone", detail="Not Specified"),
    Injury("bos", "5", "Jayson Tatum", "Out", updated=T0 - timedelta(days=2)),
]  # fmt: skip
USAGE = {
    "1": PlayerUsage("1", "Tari Eason", "hou", 20, 24.4, 10.1),
    "2": PlayerUsage("2", "Fred VanVleet", "hou", 18, 33.6, 15.2),
    "3": PlayerUsage("3", "Deep Reserve", "hou", 9, 6.0, 1.9),
    "4": PlayerUsage("4", "Dejounte Murray", "phx", 21, 31.2, 13.4),
}


def test_injuries_of_the_teams_playing_are_listed_away_side_first(quiet):
    report = scan_markdown(quiet, tz=SHANGHAI, injuries=INJURED, usage=USAGE)
    listed = rows(report, "伤病名单")
    assert [row[:4] for row in listed] == [
        ["太阳 @ 火箭", "太阳", "Dejounte Murray", "停赛"],
        ["太阳 @ 火箭", "火箭", "Fred VanVleet", "赛季报销"],  # most minutes first
        ["太阳 @ 火箭", "火箭", "Tari Eason", "出战成疑"],
    ]
    murray, vanvleet, eason = listed
    # Words the report has no translation for are left as ESPN wrote them.
    assert murray[4:] == ["Tailbone", "31 分钟 / 13.4 分", "", "", "**不到 1 小时前**"]
    assert vanvleet[4:] == ["膝，手术", "34 分钟 / 15.2 分", "", "07-01", "75 天前"]
    assert eason[4:] == ["生病", "24 分钟 / 10.1 分", "", "12-06", "**9 小时前**"]
    # Neither the reserve who barely plays nor the Celtic, who is not in this game.
    assert "Deep Reserve" not in report and "Tatum" not in report
    assert "只列本赛季场均上场 15 分钟以上的球员。一天内更新的记录加粗。" in report
    assert "状态针对的是这一场比赛" in report
    # The scan was given nothing to value the players with.
    assert "伤病只供参考，不直接改动概率。" in report and "等消息的比赛" not in report


def test_without_playing_time_on_record_every_injured_player_is_listed(quiet):
    report = scan_markdown(quiet, tz=SHANGHAI, injuries=INJURED)
    listed = rows(report, "伤病名单")
    assert [row[2] for row in listed] == [
        "Dejounte Murray", "Deep Reserve", "Fred VanVleet", "Tari Eason",
    ]  # fmt: skip
    assert all(row[5] == "" for row in listed)
    assert "只列本赛季" not in report


def test_no_injuries_worth_listing_is_said_in_words(quiet):
    report = scan_markdown(quiet, injuries=[INJURED[-1]], usage=USAGE)
    assert "这些球队目前没有需要留意的伤病。" in report
    assert scan_markdown(quiet, injuries=[]).endswith("这些球队目前没有需要留意的伤病。")


# --- injuries with a value, and games waiting on them --------------------------------

SCORER_DOUBTFUL = [
    Injury("hou", "hou1", "Rockets Scorer", "Day-To-Day", updated=T0 - timedelta(hours=9)),
    Injury("hou", "hou2", "Rockets Starter", "Out", updated=T0 - timedelta(days=4)),
    Injury("phx", "9", "New Sun", "Out", updated=T0 - timedelta(days=1, hours=1)),
]


@pytest.fixture(scope="module")
def waiting():
    """The one cheap outcome of ``with_bet``, in a game whose scorer may or may not play."""
    markets, books = suns_rockets()
    cheap = f"{GAME}-spread-home-19pt5:0"
    books = {**books, cheap: OrderBook(bids=[Level(0.12, 900)], asks=[Level(0.13, 900)])}
    return scan(
        snapshot_of(markets, books),
        [sportsbook_game()],
        simulations=SIMULATIONS,
        rotations=settled("hou", "phx"),
        injuries=SCORER_DOUBTFUL,
    )


def test_a_game_waiting_on_a_player_says_whom_and_what_he_is_worth(waiting):
    report = scan_markdown(waiting, injuries=SCORER_DOUBTFUL)
    assert "第一版 0 笔" in report and "这次没有新的模拟下注。" in report
    (row,) = rows(report, "等消息的比赛")
    # Day-to-day, with no word yet on this game.
    assert row[:4] == ["太阳 @ 火箭", "Rockets Scorer", "火箭", "待定"]
    # Without him and with the starter already out, six men share his minutes.
    assert says_swing(row[4], SHORT_HANDED_QUALITY, SHORT_HANDED_SCORING)
    assert row[4].startswith("让分 ") and row[4].endswith(" 分")
    assert row[5:] == ["**9 小时前**", ""]  # no line of news to quote
    assert (
        "足以让让分移动 1.5 分以上或总分移动 2.5 分以上。名单确定之前，这些比赛第一版不记模拟下注。"
        in report
    )
    # The outcome that would have been a bet says why it is not.
    held = rows(report, "卖价相对公平值最便宜的 5 个结果")[0]
    assert held[1] == "Rockets -19.5"
    assert held[7] == f"不买：关键球员状态未定，等消息：Rockets Scorer（{row[4]}）"
    # The section sits between the bets and the nearest outcomes.
    assert (
        report.index("## 第一版模拟盘") < report.index("## 等消息的比赛") < report.index("## 卖价")
    )


def test_injury_table_says_what_each_absence_costs(waiting):
    report = scan_markdown(waiting, injuries=SCORER_DOUBTFUL)
    new_sun, scorer, starter = rows(report, "伤病名单")
    assert new_sun[2:4] == ["New Sun", "缺阵"] and new_sun[6] == ""  # no minutes on record
    assert scorer[2] == "Rockets Scorer"
    assert says_swing(scorer[6], SHORT_HANDED_QUALITY, SHORT_HANDED_SCORING)
    assert starter[2] == "Rockets Starter" and starter[6].startswith("让分 0.0 分，总分 +")
    assert "“他不打的影响”是他缺阵时球队让分少多少分、全场总分变多少分" in report
    assert "伤病只供参考" not in report
    assert "†" not in report  # every value here is from minutes played for the team


# --- players yet to play for their team this season ----------------------------------

YET_TO_PLAY = [
    # The Celtics' scorer, traded to the Rockets and not seen in their colours yet.
    Injury("hou", "bos1", "New Rocket", "Day-To-Day", updated=T0 - timedelta(hours=3)),
    # Out since last season and now due back; and another who is staying out.
    Injury("phx", "phx1", "Sun Due Back", "Out", updated=T0 - timedelta(hours=5), game_time=True),
    Injury("phx", "phx2", "Absent Sun", "Out", updated=T0 - timedelta(days=40)),
]
PLAYED_ELSEWHERE = {"bos1": PlayerUsage("bos1", "New Rocket", "bos", 10, 30.0, 30.0)}
CARRIED_NOTE = "带†的球员本赛季还没有为现在的球队出过场"


def six_suns() -> Rotations:
    """This season: the Suns without two men who played all of the last one."""
    rotations = Rotations(EXACT, earlier=settled("phx"))
    for _ in range(10):
        for team, missing in (("hou", ()), ("bos", ()), ("phx", ("phx1", "phx2"))):
            rotations.update(team, night(team, missing=missing))
    return rotations


def scan_listing(injuries: list[Injury]):
    markets, books = suns_rockets()
    return scan(
        snapshot_of(markets, books),
        [sportsbook_game()],
        simulations=SIMULATIONS,
        rotations=six_suns(),
        injuries=injuries,
    )


def test_a_value_resting_on_an_earlier_role_is_marked_and_explained_once():
    result = scan_listing(YET_TO_PLAY)
    report = scan_markdown(result, injuries=YET_TO_PLAY, usage=PLAYED_ELSEWHERE)
    back, new = rows(report, "等消息的比赛")
    assert (back[1], back[3], new[1], new[3]) == ("Sun Due Back", "待定", "New Rocket", "待定")
    assert back[4].endswith(" 分 †") and new[4].endswith(" 分 †")
    # Nine Rockets with him, each giving up 30/9 minutes; seven Suns, each giving up 30/7.
    assert says_swing(new[4], 8.75, -14.0)
    cut = 30 / 7
    assert says_swing(back[4], (30 * (30 - cut) - 6 * 16 * cut) / 48, -(30 - cut - 6 * 0.4 * cut))
    # Said once, where the mark first shows.
    assert report.count(CARRIED_NOTE) == 1
    assert report.index("## 等消息的比赛") < report.index(CARRIED_NOTE) < report.index("## 卖价")
    # The table lists whoever may play, by the part he last took; whoever is simply out
    # without a minute this season is no news.
    listed = rows(report, "伤病名单")
    assert [(row[2], row[5]) for row in listed] == [
        ("Sun Due Back", "还没出场"),
        ("New Rocket", "30 分钟 / 30.0 分"),
    ]
    assert all(row[6].endswith(" 分 †") for row in listed)
    assert "Absent Sun" not in report
    # Without season averages everyone listed is shown, and nothing is said of minutes.
    everyone = rows(scan_markdown(result, injuries=YET_TO_PLAY), "伤病名单")
    assert [(row[2], row[3], row[5]) for row in everyone] == [
        ("Absent Sun", "缺阵", ""),
        ("Sun Due Back", "待定", ""),
        ("New Rocket", "待定", ""),
    ]


def test_the_mark_is_explained_under_the_injury_table_when_it_first_shows_there():
    # A light scorer new to the Rockets moves too little to wait for.
    quiet_arrival = [Injury("hou", "bos2", "Quiet Arrival", "Day-To-Day")]
    report = scan_markdown(scan_listing(quiet_arrival), injuries=quiet_arrival)
    assert "等消息的比赛" not in report
    (row,) = rows(report, "伤病名单")
    assert row[6].startswith("让分 0.0 分，总分 +") and row[6].endswith(" †")
    assert report.count(CARRIED_NOTE) == 1 and report.splitlines()[-1].startswith(CARRIED_NOTE)


def test_a_status_change_of_a_newcomer_carries_the_mark_too(quiet):
    now = [Injury("hou", "bos1", "New Rocket", "Out")]
    then = [Injury("hou", "bos1", "New Rocket", "Day-To-Day")]
    changes = compare(quiet, {GAME: anchor()}, then, now, settled("hou", "phx", "bos"))
    report = scan_markdown(quiet, changes=changes)
    (row,) = rows(report, "上次扫描以来的变化")
    assert row[5].startswith("New Rocket（火箭）：待定 → 缺阵，他不打的影响：让分 ")
    assert row[5].endswith(" 分 †") and says_swing(row[5], 8.75, -14.0)
    assert report.count(CARRIED_NOTE) == 1


# --- what changed since the last scan ------------------------------------------------


def test_no_word_on_changes_unless_they_were_worked_out(quiet):
    assert "上次扫描以来的变化" not in scan_markdown(quiet)


def test_first_scan_of_a_game_says_there_is_nothing_to_compare_with(quiet):
    report = scan_markdown(quiet, changes=[])
    section = report.split("## 上次扫描以来的变化", 1)[1]
    assert section.strip() == "库里还没有这些比赛更早的扫描，下次扫描起会列出变化。"


def test_an_uneventful_stretch_is_one_sentence(quiet):
    report = scan_markdown(quiet, tz=SHANGHAI, changes=compare(quiet, {GAME: anchor()}))
    assert "和上一次扫描（12-06 10:00）相比，盘口和伤病名单都没有变化。" in report
    assert rows(report, "上次扫描以来的变化") == []


def test_moves_and_status_changes_are_laid_side_by_side(quiet):
    earlier = anchor(
        margin=-2.0, total=3.0, line=BookLine("DraftKings", -7.5, 224.5), margin_gap=1.0
    )
    changes = compare(quiet, {GAME: earlier}, LISTED_THEN, LISTED_NOW, settled("hou", "phx"))
    report = scan_markdown(quiet, tz=SHANGHAI, changes=changes)
    (row,) = rows(report, "上次扫描以来的变化")
    assert row[:4] == [
        "太阳 @ 火箭",
        "12-06 10:00",
        "火箭 -7.5，总分 224.5 → 火箭 -9.5，总分 221.5",
        "让分朝火箭移动 2.0 分，总分降 3.0 分",
    ]
    # Polymarket had been a point ahead of the sportsbook, so it has moved a point less.
    moved = re.fullmatch(r"让分朝火箭移动 (\d\.\d) 分，总分降 (\d\.\d) 分", row[4])
    assert float(moved[1]) == pytest.approx(1.0, abs=0.15)
    assert float(moved[2]) == pytest.approx(3.0, abs=0.15)
    statuses = row[5].split("；")
    assert statuses[0].startswith("Suns Scorer（太阳）：缺阵 → 赛季报销，他不打的影响：让分 ")
    assert says_swing(statuses[0], SCORER_QUALITY, SCORER_SCORING)
    assert statuses[1].startswith("New Worry（太阳）：不在名单上 → 待定，他不打的影响：让分 0.0 分")
    assert statuses[2].startswith("Scorer（火箭）：待定 → 缺阵，他不打的影响：让分 ")
    assert statuses[3].startswith("Starter（火箭）：缺阵 → 不在名单上，他不打的影响：让分 0.0 分")
    assert "一边动了而另一边没动，或者名单变了而两边都没动，就是值得马上核实的地方。" in report
    assert "盘口线变了而预期没变" not in report


def test_what_did_not_move_is_said_so(quiet):
    stayed = compare(quiet, {GAME: anchor(total_gap=-1.5)})
    (row,) = rows(scan_markdown(quiet, changes=stayed), "上次扫描以来的变化")
    assert row[2:4] == ["没变", "没变"] and row[5] == "没变"
    assert re.fullmatch(r"总分升 1\.[4-6] 分", row[4])
    unreadable = compare(quiet, {GAME: anchor(margin=-2.0, margin_gap=None)})
    (row,) = rows(scan_markdown(quiet, changes=unreadable), "上次扫描以来的变化")
    assert row[3:5] == ["让分朝火箭移动 2.0 分", "主盘报价不足"]
    # A stranger with no known worth is named without one.
    listed = compare(quiet, {GAME: anchor()}, [], [Injury("hou", "77", "Stranger", "Out")])
    (row,) = rows(scan_markdown(quiet, changes=listed), "上次扫描以来的变化")
    assert row[2:] == ["没变", "没变", "没变", "Stranger（火箭）：不在名单上 → 缺阵"]


def test_a_line_moved_with_its_prices_is_shown_as_no_change_of_view(quiet):
    # The total was quoted a point lower six hours ago, at prices that made up for it.
    repriced = compare(quiet, {GAME: anchor(line=BookLine("DraftKings", -9.5, 220.5))})
    report = scan_markdown(quiet, changes=repriced)
    (row,) = rows(report, "上次扫描以来的变化")
    assert row[2] == "火箭 -9.5，总分 220.5 → 火箭 -9.5，总分 221.5"
    assert row[3:] == ["没变", "没变", "没变"]
    assert "盘口线变了而预期没变，是博彩公司挪线的同时把赔率调向了另一边" in report


# --- backtest report -----------------------------------------------------------------


def test_backtest_report_compares_the_model_with_both_lines():
    flat = RatingSettings(k=1e-9, league_k=0.0, home_edge=2.0, league_start=110.0)
    season = [
        played(0, "lal", "okc", 105, 115, line=BookLine("DraftKings", -6.0, 222.0, -4.0, 224.0)),
        played(1, "bos", "lal", 110, 100, line=BookLine("DraftKings", 3.0, 215.0, 1.0, 218.0)),
        played(2, "okc", "bos", 108, 112, line=BookLine("DraftKings", -2.0, 221.5, -1.0, 221.0)),
        played(3, "lal", "bos", 105, 108, line=BookLine("DraftKings", -3.5, 215.0, -3.0, 213.0)),
    ]
    older = [played(i, "lal", "okc", 100, 104, season=2026) for i in range(3)]
    report = backtest_markdown(run_backtest(older + season, flat, warmup=1))

    assert report.startswith("# 球队基线模型回测")
    by_season = rows(report, "模型自身的准确度")
    assert [row[:2] for row in by_season] == [["2025-26", "3"], ["2026-27", "4"]]
    compared = rows(report, "和博彩公司盘口比（2026-27 赛季，去掉开头 1 场）")
    assert [row[:2] for row in compared] == [["球队模型", "3"], ["开盘线", "3"], ["收盘线", "3"]]
    # Closing line, last three games: margins missed by -7, +2 and -0.5.
    assert compared[2][2] == f"{((49 + 4 + 0.25) / 3) ** 0.5:.2f}"
    slopes = rows(report, "模型和盘口不一致时谁更准")
    assert [row[0] for row in slopes] == [
        "模型与收盘线的分歧，被赛果证实的比例",
        "模型与开盘线的分歧，被赛果证实的比例",
        "开盘到收盘，盘口朝模型移动的比例",
        "按模型方向买开盘线的战绩",
    ]
    assert " ± " in slopes[0][1] and slopes[0][1][0] in "+-"
    assert slopes[3][1:] == ["1 胜 1 负 1 走盘（50.0%）", "0 胜 2 负 1 走盘（0.0%）"]


def test_backtest_report_without_lines_says_so():
    games = [played(i, "lal", "okc", 100, 104) for i in range(3)]
    report = backtest_markdown(run_backtest(games))
    assert rows(report, "模型自身的准确度")[0][:2] == ["2026-27", "3"]
    assert report.endswith("库里没有带博彩公司盘口的比赛，无法和盘口比较。")


def test_backtest_report_with_closing_lines_only_leaves_out_the_opening_rows():
    games = [
        played(i, "lal", "okc", 100, 104 + i, line=BookLine("DraftKings", -3.5 + i, 210.5))
        for i in range(4)
    ]
    report = backtest_markdown(run_backtest(games, warmup=0))
    assert "开盘线" not in report
    assert len(rows(report, "模型和盘口不一致时谁更准")) == 1


def test_backtest_report_adds_the_line_up_check_when_there_are_box_scores():
    games, boxes, _, _ = lineup_season()
    with_boxes = run_backtest(games, FLAT, warmup=0, boxes=boxes, player_settings=EXACT)
    report = backtest_markdown(with_boxes)
    accuracy, check = report.split("## 把当晚的阵容算进去（18 场）", 1)[1].split("\n\n|  |", 1)
    assert [row.split("|")[1].strip() for row in accuracy.strip().splitlines()[-3:]] == [
        "球队模型", "球队模型加阵容", "收盘线",
    ]  # fmt: skip
    lines = ("|  |" + check).splitlines()
    cells = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:8]]
    assert cells[0] == [
        "阵容指标每变 1 分，收盘线相对球队模型移动多少分"
        f"（代码里用 {MARGIN_PER_QUALITY:.2f} 和 {TOTAL_PER_SCORING:.2f}）",
        "+0.50 ± 0.00",
        "+0.20 ± 0.00",
    ]
    assert cells[1][0] == "收盘线与模型的差距，算进阵容之前 → 之后" and " → " in cells[1][1]
    assert cells[2][0] == "阵容调整被赛果证实的比例" and cells[2][2] == ""
    assert cells[5][0] == "阵容调整里，开盘之后才进入盘口的比例"
    # Three quarters of the 0.5 the line moves, in units of what the code moves it.
    assert cells[5][1].startswith(f"{0.75 * 0.5 / MARGIN_PER_QUALITY:+.2f} ±")
    assert "把当晚的阵容算进去" not in backtest_markdown(run_backtest(games, FLAT, warmup=0))


def test_line_up_check_without_opening_lines_has_no_rows_about_the_opener():
    games, boxes, _, _ = lineup_season()
    closing_only = [
        replace(g, line=BookLine("DraftKings", g.line.home_spread, g.line.total)) for g in games
    ]
    report = backtest_markdown(
        run_backtest(closing_only, FLAT, warmup=0, boxes=boxes, player_settings=EXACT)
    )
    assert "把当晚的阵容算进去" in report and "阵容调整被赛果证实的比例" in report
    assert "开盘之后才进入盘口的比例" not in report


# --- news ---------------------------------------------------------------------

MURRAY_NEWS = ("3907497", "Dejounte Murray")
GREEN_NEWS = ("4437244", "Jalen Green")


def headline(scanned, text, *, hours_ago, topic="availability", players=(), link=None) -> Headline:
    item = NewsItem(
        id=text,
        kind="HeadlineNews",
        headline=text,
        published=T0 - timedelta(hours=hours_ago),
        link=link,
    )
    return Headline(scanned.games[0].game, item, topic, players)


def test_report_has_no_news_section_unless_news_was_looked_for(quiet):
    assert "相关新闻" not in scan_markdown(quiet)


def test_no_news_about_the_games_is_said_in_a_sentence(quiet):
    report = scan_markdown(quiet, news=[])
    section = report.split("## 相关新闻", 1)[1]
    assert section.strip() == (
        "过去 72 小时，ESPN 的要闻里没有和这些比赛有关的伤病、停赛、交易签约或换帅消息。"
    )


def test_news_is_listed_with_its_age_topic_link_and_players(quiet):
    trade = headline(
        quiet,
        "Sources: Suns trading Jalen Green to Pelicans for Dejounte Murray",
        hours_ago=61.0,
        topic="move",
        players=(MURRAY_NEWS, GREEN_NEWS),
        link="https://www.espn.com/nba/story/_/id/50670615/suns-trading-jalen-green",
    )
    doubt = headline(
        quiet, "Rockets' Tari Eason questionable vs. Suns | illness", hours_ago=0.5,
        players=(("4433137", "Tari Eason"),),
    )  # fmt: skip
    fired = headline(quiet, "Rockets fire coach after 2-19 start", hours_ago=30.0, topic="coach")
    usage = {MURRAY_NEWS[0]: PlayerUsage(*MURRAY_NEWS, "nop", 20, 31.2, 13.44)}
    report = scan_markdown(quiet, news=[doubt, fired, trade], usage=usage)
    assert rows(report, "相关新闻") == [
        # A bar in a headline would split the row.
        ["太阳 @ 火箭", "**不到 1 小时前**", "伤病/复出",
         "Rockets' Tari Eason questionable vs. Suns / illness", "Tari Eason"],
        ["太阳 @ 火箭", "1 天前", "换帅", "Rockets fire coach after 2-19 start", ""],
        ["太阳 @ 火箭", "3 天前", "交易/签约",
         "[Sources: Suns trading Jalen Green to Pelicans for Dejounte Murray]"
         "(https://www.espn.com/nba/story/_/id/50670615/suns-trading-jalen-green)",
         "Dejounte Murray（31 分钟 / 13.4 分）、Jalen Green"],
    ]  # fmt: skip
    assert "新闻不改动概率" in report
    assert "球员后面是本赛季场均上场时间和得分。" in report
    # No earlier scan to compare with: nothing is marked new, and the mark is not explained.
    assert "（新）" not in report


def test_news_no_earlier_scan_saw_is_marked_new(quiet):
    changes = compare(quiet, {GAME: anchor()})  # the game has been scanned before
    known = headline(quiet, "Rockets' Tari Eason questionable vs. Suns", hours_ago=2.0)
    late = headline(quiet, "Rockets' Tari Eason ruled out vs. Suns", hours_ago=9.0)
    # What counts is what the earlier scans saw, not the time an article gives for itself:
    # a feed can carry an article late.
    report = scan_markdown(quiet, changes=changes, news=[known, late], unseen_news={late.item.id})
    listed = rows(report, "相关新闻")
    assert [row[1] for row in listed] == ["**2 小时前**", "**9 小时前**（新）"]
    assert "标（新）的是上一次扫描之后才出现的，或者标题改过的。" in report
    assert "球员后面是本赛季场均" not in report  # no averages were given
    # The news comes after what moved and before the injury list.
    report = scan_markdown(quiet, changes=changes, news=[late], injuries=[])
    order = [report.index(f"## {name}") for name in ("上次扫描以来的变化", "相关新闻", "伤病名单")]
    assert order == sorted(order)


def test_news_seen_before_is_said_to_be_nothing_new(quiet):
    changes = compare(quiet, {GAME: anchor()})
    known = headline(quiet, "Rockets' Tari Eason questionable vs. Suns", hours_ago=2.0)
    section = scan_markdown(quiet, changes=changes, news=[known], unseen_news=set())
    section = section.split("## 相关新闻", 1)[1]
    assert "（新）" not in section
    assert "这些标题上一次扫描时都已经有了。" in section


def test_nothing_is_marked_new_at_a_games_first_scan(quiet):
    # No earlier scan of the game: every headline is new, and saying so says nothing.
    first = headline(quiet, "Rockets' Tari Eason ruled out vs. Suns", hours_ago=2.0)
    section = scan_markdown(quiet, changes=[], news=[first], unseen_news={first.item.id})
    section = section.split("## 相关新闻", 1)[1]
    assert "（新）" not in section and "上一次扫描" not in section


def test_nothing_is_marked_new_without_a_record_of_what_was_seen(quiet):
    changes = compare(quiet, {GAME: anchor()})
    item = headline(quiet, "Rockets' Tari Eason ruled out vs. Suns", hours_ago=2.0)
    section = scan_markdown(quiet, changes=changes, news=[item]).split("## 相关新闻", 1)[1]
    assert "（新）" not in section and "上一次扫描" not in section


def test_bet_warning_points_at_the_news_when_the_report_has_it(with_bet):
    assert "阵容消息（见下面的“相关新闻”）。" in scan_markdown(with_bet, news=[])
    assert "阵容消息。" in scan_markdown(with_bet)
