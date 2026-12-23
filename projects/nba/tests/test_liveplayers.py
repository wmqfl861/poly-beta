from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest
from test_livespreads import scanned
from test_scan import GAME, SIMULATIONS, T0, TIP

from nbapoly import Store, liveplayers
from nbapoly.gamemodel import GameRow
from nbapoly.minutes import Candidate
from nbapoly.playermodel import Calibration, Ratings
from nbapoly.report import PAPER_NOTE

NOW = datetime(2026, 12, 6, 8, 0, tzinfo=timezone.utc)
START = NOW + timedelta(hours=12)
GAME_ROW = GameRow("live:x", 2027, 2, START, "hou", "phx", False, 0, 0, 0, 0, 4)

RATINGS = Ratings(
    as_of=NOW,
    rating={"star": 8.0, **{f"h{i}": 0.0 for i in range(9)}, **{f"a{i}": 0.0 for i in range(10)}},
    box_part={},
    possessions={},
    home_edge=2.0,
    pace=100.0,
    unknown=-2.0,
)


class Chances:
    """A chance-of-playing model that knows each player's chance by name."""

    def __init__(self, chances):
        self.chances = chances

    def chance(self, candidate):
        return self.chances.get(candidate.athlete, 1.0)


class Knowledge:
    def __init__(self, sides):
        self.sides = sides

    def candidates(self, game, team, moment, *, b2b=None):
        return [
            Candidate(a, team, state, None, True, 0, 24.0, bool(b2b), 12.0)
            for a, state in self.sides[team]
        ]

    def listing(self, game, team, moment):
        return "listed", {}


class Context:
    def __init__(self, sides, usual):
        self.knowledge = Knowledge(sides)
        self.usual_minutes = usual
        self.names = {a: a.upper() for a in usual}
        self.positions = {}

    def ratings(self, moment):
        return RATINGS

    def usual(self, athlete, moment):
        return self.usual_minutes[athlete]

    def through(self, moment):
        return date(2026, 12, 5)


HOME = [("star", "questionable")] + [(f"h{i}", "unlisted") for i in range(9)]
AWAY = [(f"a{i}", "unlisted") for i in range(10)]
USUAL = {
    "star": 36.0,
    **{f"h{i}": 204.0 / 9 for i in range(9)},
    **{f"a{i}": 24.0 for i in range(10)},
}


def view_with(star_chance, game=GAME_ROW, **options):
    context = Context({"hou": HOME, "phx": AWAY}, USUAL)
    return liveplayers.view(
        context, game, NOW, {}, play=Chances({"star": star_chance}),
        calibration=Calibration(scale=1.0, rest=0.0), **options,
    )  # fmt: skip


def test_a_game_is_the_difference_of_the_sides_at_the_league_pace():
    plays = view_with(1.0)
    # The star plays 36 of 240 minutes: 8 x 36/48 = 6 points per 100, plus the home edge.
    assert plays.home.strength == pytest.approx(6.0)
    assert plays.margin == pytest.approx(8.0)
    assert plays.home_win == pytest.approx(liveplayers._phi(8.0 / liveplayers.MARGIN_SD))
    sits = view_with(0.0)
    assert sits.margin == pytest.approx(2.0)
    for v in (plays, sits):
        assert sum(p.minutes for p in v.home.players) == pytest.approx(240.0)
        assert sum(p.minutes for p in v.away.players) == pytest.approx(240.0)


def test_at_a_neutral_site_the_home_team_gets_no_home_edge():
    there = view_with(1.0, game=replace(GAME_ROW, neutral=True))
    assert there.margin == pytest.approx(view_with(1.0).margin - RATINGS.home_edge)


def test_an_undecided_regular_is_played_and_benched_in_turn():
    v = view_with(0.5)
    assert v.home.cases == 2
    assert v.margin == pytest.approx(5.0)  # halfway between 8 and 2
    assert v.home.variance == pytest.approx(9.0)  # 3 points either way
    assert v.sd > liveplayers.MARGIN_SD
    star = next(p for p in v.home.players if p.athlete == "star")
    assert star.chance == 0.5 and star.minutes == pytest.approx(18.0)
    # What sitting costs: his 36 minutes at 8 points per 100.
    assert star.worth == pytest.approx(6.0)
    assert 0 < star.worth_win < 1
    assert liveplayers.notable(v.home) == [star]


def view_at(margin):
    return liveplayers.View(
        game=GAME_ROW, moment=T0, home=None, away=None, b2b=0.0, margin=margin, sd=14.4,
        home_win=0.5, ratings_through=None, home_edge=2.0, pace=100.0,
    )  # fmt: skip


def calls_at(margin, now=T0, called=()):
    snap, result = scanned(0.0)
    views = {} if margin is None else {GAME: view_at(margin)}
    calls, waiting = liveplayers.make_calls(
        result.games, snap.markets, snap.books, views, now, called, simulations=SIMULATIONS
    )
    return snap, calls, waiting


def test_three_points_from_polymarket_buys_the_model_side_at_the_ask():
    _, (call,), waiting = calls_at(9.5 + 4.0)
    assert waiting == 0
    assert call.polymarket == pytest.approx(9.5, abs=0.2)
    assert call.side == "home" and call.move == pytest.approx(4.0, abs=0.2)
    bet = call.bet
    assert bet is not None and bet.quote.label.startswith("Rockets -")
    assert bet.avg_price == pytest.approx(bet.quote.book.best_ask)
    assert bet.edge >= liveplayers.MIN_EDGE
    assert 0 < bet.stake <= 10.0 + 1e-9
    _, (call,), _ = calls_at(9.5 - 4.0)
    assert call.side == "away" and call.bet.quote.label.startswith("Suns +")


def test_a_smaller_gap_is_recorded_without_a_bet():
    _, (call,), _ = calls_at(9.5 + 1.0)
    assert call.bet is None and call.side is None
    assert "不到 3 分" in call.note


def test_a_game_is_recorded_once_and_only_in_the_window():
    assert calls_at(12.0, called=[GAME])[1] == []
    assert calls_at(12.0, now=TIP - timedelta(minutes=50))[1] == []
    assert calls_at(12.0, now=TIP - timedelta(hours=37))[1] == []
    # No view of the game: it waits for a later scan.
    _, calls, waiting = calls_at(None)
    assert calls == [] and waiting == 1


def test_records_keep_the_view_and_the_bet_under_the_rule(tmp_path):
    view = view_with(0.5)
    _, (call,), _ = calls_at(9.5 + 4.0)
    call = replace(call, view=replace(view, margin=call.model))
    with Store(tmp_path / "scan.sqlite") as store:
        store.record_totals_b_call(call, liveplayers.RULE)
        store.record_player_call(call)
        store.record_player_call(replace(call, model=0.0))  # the first record stands
        row = store.player_calls()[GAME]
        paper = store.totals_b_calls(liveplayers.RULE)[GAME]
    assert row["model"] == pytest.approx(call.model)
    assert row["polymarket"] == pytest.approx(call.polymarket)
    assert row["through"] == "2026-12-05"
    assert '"name": "STAR"' in row["players"]
    assert paper["token_id"] == call.bet.quote.token_id and paper["stake"] > 0


def test_the_section_shows_each_game_and_says_it_is_paper():
    view = view_with(0.5)
    snap, calls, _ = calls_at(9.5 + 4.0)
    calls = [replace(c, view=view) for c in calls]
    game = snap.markets[0].game
    text = liveplayers.markdown(
        {GAME: (game, view)}, calls, {}, {GAME: 9.5}, {GAME: 9.5}, T0, ZoneInfo("Asia/Shanghai")
    )
    assert text.startswith(liveplayers.HEADING)
    assert "只记录，不是下注建议" in text
    assert "STAR（出战成疑，上场概率 50%；缺阵 −6.0 分" in text
    assert "| 太阳 @ 火箭 |" in text and "+5.0" in text
    assert "| Polymarket | DraftKings | 模型 − Polymarket |" in text
    assert "这次新记录 1 场，其中 1 场记了模拟下注" in text
    # Its records and rule are on spreads and say so; the totals have a part of their own.
    assert text.index("| 太阳 @ 火箭 |") < text.index("### 让分") < text.index("这次新记录 1 场")
    assert "让分" in liveplayers.REVIEW_HEADING
    # Priced from our own model, the scan reads no sportsbook: the column goes.
    own = liveplayers.markdown(
        {GAME: (game, view)}, calls, {}, {GAME: 9.5}, {}, T0, ZoneInfo("Asia/Shanghai")
    )
    lines = own.splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("| 比赛 | 开赛 |"))
    assert "DraftKings" not in lines[at] and "| Polymarket | 模型 − Polymarket |" in lines[at]
    assert lines[at + 1] == "|---|---|---|---|---|---|---|"
    assert lines[at + 2].startswith("| 太阳 @ 火箭 |") and lines[at + 2].count("|") == 8
    report = (
        f"# 扫描\n\n检查了 1 场比赛的 10 个可买结果。模拟盘这次记了：第一版 0 笔。{PAPER_NOTE}\n"
    )
    merged = liveplayers.add_to_report(report, text, 1)
    assert f"第一版 0 笔；球员模型 1 笔。{PAPER_NOTE}" in merged


def test_a_failed_model_is_said_in_the_section():
    text = liveplayers.markdown({}, [], {}, {}, {}, T0, timezone.utc, problem="缺数据文件 x")
    assert "这次没算成：缺数据文件 x" in text


def test_expected_points_weigh_offence_and_defence_by_the_minutes_the_view_expects():
    from nbapoly.playermodel import ScoringRatings

    scoring = ScoringRatings(
        as_of=NOW,
        offence={"star": 6.0},
        defence={"a0": 4.0},
        level=110.0,
        home_edge=1.0,
        away_edge=-1.0,
        unknown_offence=0.0,
        unknown_defence=0.0,
        overtime=1.2,
    )
    asked = []

    class WithScoring(Context):
        def scoring(self, moment):
            asked.append(moment)
            return scoring

    context = WithScoring({"hou": HOME, "phx": AWAY}, USUAL)
    plays = liveplayers.view(context, GAME_ROW, NOW, {}, play=Chances({"star": 1.0}))
    home, away, total = liveplayers.points(context, plays)
    star = next(p for p in plays.home.players if p.athlete == "star")
    a0 = next(p for p in plays.away.players if p.athlete == "a0")
    assert home == pytest.approx(
        110.0 + 1.0 + 5 * star.minutes / 240 * 6.0 - 5 * a0.minutes / 240 * 4.0
    )
    assert away == pytest.approx(110.0 - 1.0)
    assert total == pytest.approx(home + away + 1.2) and asked == [NOW]
    sits = liveplayers.view(context, GAME_ROW, NOW, {}, play=Chances({"star": 0.0}))
    assert liveplayers.points(context, sits)[0] < home


def test_the_scoring_ratings_are_fitted_once_a_day_at_noon_utc(monkeypatch):
    fitted = []
    monkeypatch.setattr(
        liveplayers, "fit_scoring_ratings", lambda history, moment: fitted.append(moment) or moment
    )
    context = liveplayers.Context.__new__(liveplayers.Context)
    context.history = None
    context._scoring = {}
    noon = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)
    assert context.scoring(noon + timedelta(hours=9)) == noon
    assert context.scoring(noon + timedelta(hours=11, minutes=59)) == noon
    assert context.scoring(noon - timedelta(minutes=1)) == noon - timedelta(days=1)
    assert fitted == [noon, noon - timedelta(days=1)]


def test_the_report_says_who_the_rosters_moved_and_whose_were_not_read():
    rosters = liveplayers.Rosters(
        read=("bkn", "bos"),
        unread=("sac",),
        moves={
            "bkn": (
                (("1", "Trey Murphy III", 33.2), ("2", "Jordan Poole", 21.1)),
                (("3", "Michael Porter Jr.", 36.4), ("4", "Terance Mann", 8.1)),
            ),
            "bos": ((), ()),
        },
    )
    lines = liveplayers.rosters_markdown(rosters, ["bkn", "bos", "sac"])
    assert lines == [
        "阵容按 ESPN 现在的名单算：篮网来了 Trey Murphy III、Jordan Poole，走了 Michael Porter Jr.。"
        "交易、签约当天就算在新球队，不等他在新球队打一场（走了的只列平时上场 10 分钟以上的）。",
        "这几队的名单这次没读到，谁在队里按最近 15 场的技术统计算：国王。",
        "",
    ]
    # Nothing moved and every roster read: nothing to say.
    assert liveplayers.rosters_markdown(liveplayers.Rosters(read=("bos",)), ["bos"]) == []
    # A roster that named too few players to be used is one not read, and says how many.
    short = liveplayers.Rosters(read=("bos",), unread=("sac", "bkn"), short={"bkn": 7})
    assert liveplayers.rosters_markdown(short, ["bkn", "bos", "sac"]) == [
        "这几队的名单这次没读到，谁在队里按最近 15 场的技术统计算：篮网（名单只有 7 人）、国王。",
        "",
    ]


def test_the_section_says_which_finished_games_the_ratings_could_not_learn_from():
    view = view_with(1.0)
    snap, calls, _ = calls_at(9.5 + 4.0)
    game = snap.markets[0].game

    def section(**options):
        return liveplayers.markdown(
            {GAME: (game, view)}, calls, {}, {GAME: 9.5}, {}, T0, ZoneInfo("Asia/Shanghai"),
            **options,
        )  # fmt: skip

    plain = section()
    assert "评分用到 2026-12-05 为止的比赛（美国日期）。\n" in plain
    assert "资料库里还缺" not in plain and "前一天的赛程" not in plain
    text = section(unloaded=[("det", "ind"), ("hou", "chi")])
    assert text.startswith(liveplayers.HEADING) and liveplayers.HEADING == (
        "## 球员模型（只记录，不建议下注）"
    )
    assert (
        "评分用到 2026-12-05 为止的比赛（美国日期）。资料库里还缺 2 场已经打完的比赛"
        "（活塞 @ 步行者、火箭 @ 公牛），这次的评分没用上它们。\n" in text
    )
    many = section(unloaded=[("det", "ind")] * 7, schedule_problem="HttpError: HTTP 503")
    assert "还缺 7 场已经打完的比赛（" + "、".join(["活塞 @ 步行者"] * 6) + "等）" in many
    assert (
        "前一天的赛程这次没读到（HttpError: HTTP 503），背靠背按资料库和这次扫描的赛程算，"
        "前一晚的比赛可能漏掉。" in many
    )
    # The rest of the section reads as before.
    assert plain.replace("评分用到 2026-12-05 为止的比赛（美国日期）。", "") == text.replace(
        "评分用到 2026-12-05 为止的比赛（美国日期）。资料库里还缺 2 场已经打完的比赛"
        "（活塞 @ 步行者、火箭 @ 公牛），这次的评分没用上它们。",
        "",
    )
    failed = liveplayers.markdown({}, [], {}, {}, {}, T0, timezone.utc, problem="缺数据文件 x",
                                  unloaded=[("det", "ind")])  # fmt: skip
    assert "这次没算成：缺数据文件 x" in failed and "资料库里还缺" not in failed


def test_the_section_says_which_official_injury_report_the_model_went_by():
    view = view_with(1.0)
    snap, calls, _ = calls_at(9.5 + 4.0)
    game = snap.markets[0].game

    def first_line(used):
        text = liveplayers.markdown(
            {GAME: (game, view)}, calls, {}, {GAME: 9.5}, {}, T0, ZoneInfo("Asia/Shanghai"),
            report_used=used,
        )  # fmt: skip
        return next(line for line in text.splitlines() if line.startswith("评分用到"))

    fresh = liveplayers.ReportUsed(T0 - timedelta(minutes=40))  # 02:20 in New York
    assert first_line(fresh) == (
        "评分用到 2026-12-05 为止的比赛（美国日期）。官方伤病报告用的是美东 12-06 02:20 那一份。"
    )
    old = liveplayers.ReportUsed(T0 - timedelta(hours=3, minutes=15))
    assert first_line(old).endswith("那一份（官网这次没读到更新的）。")
    assert first_line(liveplayers.ReportUsed(None)).endswith("这次没有可用的官方伤病报告。")
    assert first_line(None) == "评分用到 2026-12-05 为止的比赛（美国日期）。"
