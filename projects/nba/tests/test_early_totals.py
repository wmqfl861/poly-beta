"""The early-totals study is a script, loaded from its file like the market check."""

import importlib.util
import json
import sys
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from fakes import FakeHttp
from games import played
from ladder import ladder
from test_scan import ANCHOR, GAME, LINE, TIP, TOTALS

from nbapoly import simulate
from nbapoly.backtest import OVERTIME_POINTS
from nbapoly.espn import BookLine
from nbapoly.http import HttpError
from nbapoly.polymarket_client import PRICES_URL
from nbapoly.ratings import walk_forward

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "early_totals.py"
_spec = importlib.util.spec_from_file_location("early_totals", SCRIPT)
study = importlib.util.module_from_spec(_spec)
sys.modules["early_totals"] = study
_spec.loader.exec_module(study)

#: The Rockets won 118-104: 222 points, over the sportsbook's 221.5.
FINAL = (118, 104)
SAMPLE = simulate(ANCHOR, n=100_000, seed=0)


def fair(line: float) -> float:
    return SAMPLE.total_over(line).win


def closed_totals(*, shift: float = 2.0, away="phx", home="hou", day="2026-12-06", start=TIP):
    """A finished game's total markets as Gamma lists them, and each over's price.

    Polymarket has the total ``shift`` points above the sportsbook's 221.5.
    """
    markets, books = ladder(
        away,
        home,
        day,
        start,
        mu_home=ANCHOR.mu_home + shift / 2,
        mu_away=ANCHOR.mu_away + shift / 2,
        totals=TOTALS,
    )
    prices = {}
    for raw in markets:
        over, under = raw["clobTokenIds"]
        raw["createdAt"] = (start - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        raw["volumeNum"] = 2500.0
        raw["outcomePrices"] = json.dumps(["1", "0"] if sum(FINAL) > raw["line"] else ["0", "1"])
        raw["clobTokenIds"] = json.dumps([over, under])
        prices[over] = books[over].mid
    return markets, prices


def suns_at_rockets(**changed):
    game = played(46, "phx", "hou", FINAL[1], FINAL[0], line=LINE)
    return replace(game, **{"espn_id": "401909460", "start": TIP, **changed})


def flat(prices, start=TIP, *, hours=36):
    """Each price held from ``hours`` before tip-off, ten minutes apart, to ten minutes before."""
    tip = int(start.timestamp())
    return {
        token: [[tip - 600 * step, price] for step in range(hours * 6, 0, -1)]
        for token, price in prices.items()
    }


# --- prices and ladders --------------------------------------------------------------


def test_price_at_is_the_last_price_before_the_moment_if_it_is_fresh():
    history = [[1000, 0.40], [1600, 0.42], [2200, 0.45]]
    assert study.price_at(history, 2200) == 0.45
    assert study.price_at(history, 2199) == 0.42
    assert study.price_at(history, 999) is None  # nothing yet
    assert study.price_at(history, 2200 + 1800) == 0.45
    assert study.price_at(history, 2200 + 1801) is None  # gone stale
    assert study.price_at([], 2200) is None


def test_a_ladder_is_read_as_a_total_and_a_line_to_bet():
    markets, prices = closed_totals(shift=2.0)
    pairs = [(raw["line"], prices[json.loads(raw["clobTokenIds"])[0]]) for raw in markets]
    quote = study.read_ladder(pairs, fair, ANCHOR.total_sd, LINE.total)
    assert quote.gap == pytest.approx(2.0, abs=0.2)
    # 211.5 is twelve points under Polymarket's total: priced too far from a half to count.
    assert quote.lines == len(TOTALS) - 1
    assert quote.line == 223.5  # the line nearest 221.5 + 2
    assert quote.over == pytest.approx(0.50, abs=0.015)


def test_one_junk_price_neither_moves_the_reading_nor_gets_bet():
    markets, prices = closed_totals(shift=2.0)
    pairs = [(raw["line"], prices[json.loads(raw["clobTokenIds"])[0]]) for raw in markets]
    # An empty book shows as 0.50 whatever the line is.
    junk = [(line, 0.50 if line == 211.5 else price) for line, price in pairs]
    quote = study.read_ladder(junk, fair, ANCHOR.total_sd, LINE.total)
    assert quote.gap == pytest.approx(2.0, abs=0.4)
    assert quote.lines == len(TOTALS)
    assert quote.line == 223.5


def test_a_ladder_with_nothing_near_the_middle_or_at_odds_with_itself_is_not_read():
    assert study.read_ladder([], fair, ANCHOR.total_sd, LINE.total) is None
    far = [(205.5, 0.82), (239.5, 0.15)]
    assert study.read_ladder(far, fair, ANCHOR.total_sd, LINE.total) is None
    # Two lines ten points apart both priced at a half: one of them is not a price.
    clash = [(216.5, 0.50), (226.5, 0.50)]
    assert study.read_ladder(clash, fair, ANCHOR.total_sd, LINE.total) is None
    alone = study.read_ladder([(226.5, 0.50)], fair, ANCHOR.total_sd, LINE.total)
    assert alone.gap == pytest.approx(5.0, abs=0.2) and alone.line == 226.5


def test_only_lines_near_the_closing_total_listed_before_tip_off_are_fetched():
    def record(line, created_hours=24.0):
        return {
            "line": line,
            "start": TIP.isoformat(),
            "created": (TIP - timedelta(hours=created_hours)).isoformat(),
        }

    lines = [record(line) for line in (207.5, 209.5, 219.5, 221.5, 224.5, 233.5, 234.5)]
    lines.append(record(222.5, created_hours=-0.5))  # listed during the game
    lines.append({**record(220.5), "created": None})
    chosen = [r["line"] for r in study.near(lines, 221.5)]
    assert chosen == [221.5, 220.5, 219.5, 224.5, 209.5, 233.5]


# --- the model as of a moment --------------------------------------------------------


def season_start():
    """Six games, one a day."""
    return [
        played(0, "bos", "nyk", 101, 112),
        played(1, "lal", "den", 120, 131),
        played(2, "nyk", "lal", 99, 104),
        played(3, "den", "bos", 125, 118),
        played(4, "bos", "lal", 108, 117),
        played(5, "nyk", "den", 110, 122),
    ]


def test_the_model_knows_only_games_that_tipped_off_by_the_cut_off():
    games = season_start()
    target = games[5]
    early = study.model_totals(games, [(games[3].start - timedelta(seconds=1), target)])
    late = study.model_totals(games, [(games[3].start, target)])
    # Denver's 125 points in game 3, and the 118 it gave up, raise what a Denver game promises.
    assert late[target.espn_id] > early[target.espn_id]
    # A cut-off before tip-off keeps the game's own result out.
    before = study.model_totals(games, [(target.start - timedelta(seconds=1), target)])
    without = study.model_totals(games[:5], [(target.start + timedelta(days=1), target)])
    assert before[target.espn_id] == without[target.espn_id]


def test_with_a_cut_off_at_tip_off_the_model_is_the_backtest_s():
    games = season_start()
    wanted = [(game.start - timedelta(microseconds=1), game) for game in games]
    totals = study.model_totals(games, wanted)
    for forecast in walk_forward(games):
        assert totals[forecast.game.espn_id] == pytest.approx(forecast.total + OVERTIME_POINTS)


def test_each_season_s_first_games_are_left_out():
    games = season_start() + [played(9, "bos", "den", 100, 100, season=2026)]
    unplayed = replace(games[4], completed=False, home_regulation=None, away_regulation=None)
    games[4] = unplayed
    kept = study.settled_in(games, warmup=2)
    # Game 4 was not played, so it neither counts toward the two nor is kept.
    assert kept == {games[2].espn_id, games[3].espn_id, games[5].espn_id}


# --- bets ----------------------------------------------------------------------------


def row(model: float, *, gap=1.0, line=222.5, over=0.48, lead=12, final=FINAL, season=2027):
    game = suns_at_rockets(home_score=final[0], away_score=final[1], season=season)
    quote = study.Quote(gap=gap, line=line, over=over, lines=5)
    return study.Row(slug=GAME, game=game, quotes={lead: quote}, model={lead: model}, listed=24.0)


def test_a_bet_buys_the_model_s_side_at_the_middle_plus_spread_and_fee():
    # Polymarket has 222.5 (the sportsbook's 221.5 plus 1); the model says 226.
    (over,) = study.model_bets([row(226.0)], 12, 2.0)
    assert over.lean == pytest.approx(3.5)
    assert over.cost == pytest.approx(0.49 + 0.05 * 0.49 * 0.51)  # 0.48 plus a cent, plus the fee
    (under,) = study.model_bets([row(219.0)], 12, 2.0)
    assert under.lean == pytest.approx(-3.5)
    assert under.cost == pytest.approx(0.53 + 0.05 * 0.53 * 0.47)  # 1 - 0.48, plus a cent


def test_a_bet_is_settled_on_the_line_it_was_made_at():
    # 222 points: under the line of 222.5 that was bet, though over the sportsbook's 221.5.
    over = study.place(row(226.0), 12, +1.0)
    assert not over.won and over.profit == pytest.approx(-over.cost)
    under = study.place(row(219.0), 12, -1.0)
    assert under.won and under.profit == pytest.approx(1 - under.cost)
    assert study.place(row(226.0, final=(119, 104)), 12, +1.0).won  # 223 points
    assert study.place(row(226.0), 12, 0.0) is None  # no side
    assert study.place(row(226.0), 6, +1.0) is None  # no price at that moment


def test_the_model_bets_only_when_it_stands_far_enough_from_polymarket():
    rows = [row(226.0), row(223.9), row(220.4), row(222.5)]
    assert [bet.lean > 0 for bet in study.model_bets(rows, 12, 2.0)] == [True, False]
    assert len(study.model_bets(rows, 12, 0.0)) == 3  # level with Polymarket: no side
    assert study.model_bets(rows, 6, 0.0) == []


def test_a_tally_counts_wins_and_averages_cost_and_profit():
    bets = [
        study.Bet(season=2027, lean=2.0, cost=0.52, won=True),
        study.Bet(season=2027, lean=-3.0, cost=0.50, won=False),
        study.Bet(season=2026, lean=2.5, cost=0.54, won=True),
    ]
    result = study.tally(bets)
    assert (result.bets, result.wins) == (3, 2)
    assert result.rate == pytest.approx(2 / 3)
    assert result.cost == pytest.approx(0.52)
    assert result.profit == pytest.approx((0.48 - 0.50 + 0.46) / 3)
    assert result.error > 0
    assert study.tally([]) is None


def test_the_slope_through_the_origin_comes_with_its_error():
    slope, error = study.through_origin([1.0, 2.0, -1.0, 3.0], [0.5, 1.0, -0.5, 1.5])
    assert slope == pytest.approx(0.5) and error == pytest.approx(0.0)
    assert study.through_origin([1.0, 2.0], [1.0, 2.0]) is None
    assert study.through_origin([0.0, 0.0, 0.0], [1.0, 2.0, 3.0]) is None


# --- fetching ------------------------------------------------------------------------

NOW = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)


class Polymarket:
    """Gamma's listing by day and the CLOB's price histories, in memory."""

    def __init__(self, markets, prices, *, fail_history=False):
        self.markets = markets
        self.history = flat(prices)
        self.fail_history = fail_history

    def __call__(self, url, sent):
        if url.endswith("/markets"):
            low, high = sent["end_date_min"], sent["end_date_max"]
            found = [
                raw
                for raw in sorted(self.markets, key=lambda raw: raw["slug"])
                if low <= raw["gameStartTime"].replace(" ", "T").replace("+00", "Z") <= high
            ]
            return found[sent["offset"] : sent["offset"] + sent["limit"]]
        if self.fail_history:
            return HttpError("data-api.polymarket.com answered HTTP 500")
        assert url == PRICES_URL
        return {
            "data": [
                {"timestamp": stamp, "price": price, "resolution_seconds": 600}
                for stamp, price in self.history.get(sent["token_id"], [])
                if sent["start"] <= stamp < sent["end"]
            ],
            "pagination": {"has_more": False, "next_cursor": None},
        }


def fetch(cache, source, games, **options):
    http = FakeHttp(source)
    said = []
    options = {"since": date(2026, 12, 5), "until": date(2026, 12, 8), "now": NOW, **options}
    study.fetch(cache, games, http=http, sleep=lambda _: None, out=said.append, **options)
    return http, said


def test_fetch_lists_each_day_and_asks_for_the_prices_of_the_lines_near_the_close(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(study, "PAGE", 3)
    markets, prices = closed_totals()
    http, said = fetch(tmp_path, Polymarket(markets, prices), [suns_at_rockets()])

    listings = [sent for url, sent in http.calls if url.endswith("/markets")]
    # Four days; the day of the game takes three pages of three for its seven markets.
    assert [(sent["end_date_min"], sent["offset"]) for sent in listings] == [
        ("2026-12-05T00:00:00Z", 0),
        ("2026-12-06T00:00:00Z", 0),
        ("2026-12-06T00:00:00Z", 3),
        ("2026-12-06T00:00:00Z", 6),
        ("2026-12-07T00:00:00Z", 0),
        ("2026-12-08T00:00:00Z", 0),
    ]
    assert listings[1]["end_date_max"] == "2026-12-07T00:00:00Z"
    assert {sent["closed"] for sent in listings} == {"true"}

    asked = [sent for url, sent in http.calls if url == PRICES_URL]
    tip = int(TIP.timestamp())
    assert {(sent["start"], sent["end"], sent["bucket_seconds"]) for sent in asked} == {
        (tip - 36 * 3600, tip + 1, 600)
    }
    # Nearest the closing 221.5 first; all seven lines are within 12.5 points of it.
    assert asked[0]["token_id"] == f"{GAME}-total-221pt5:0"
    assert len(asked) == len(TOTALS)

    listed = json.loads((tmp_path / "listed.json").read_text())
    # 8 December had not been over for a day at the time: it is listed again next time.
    assert listed["days"] == ["2026-12-05", "2026-12-06", "2026-12-07"]
    record = listed["markets"][f"{GAME}-total-221pt5"]
    assert record == {
        "game": GAME,
        "away": "phx",
        "home": "hou",
        "start": TIP.isoformat(),
        "line": 221.5,
        "over": f"{GAME}-total-221pt5:0",
        "created": (TIP - timedelta(hours=24)).isoformat(),
        "volume": 2500.0,
        "won": True,  # 222 points
    }
    assert listed["markets"][f"{GAME}-total-223pt5"]["won"] is False
    (entry,) = [json.loads(line) for line in (tmp_path / "history.jsonl").read_text().splitlines()]
    assert entry["game"] == GAME and len(entry["history"]) == len(TOTALS)
    assert len(entry["history"][f"{GAME}-total-221pt5:0"]) == 36 * 6
    assert "1 fetched" in said[-1]


def test_fetch_picks_up_where_it_stopped(tmp_path):
    markets, prices = closed_totals()
    source = Polymarket(markets, prices, fail_history=True)
    _, said = fetch(tmp_path, source, [suns_at_rockets()])
    assert "0 fetched" in said[-1] and "1 failed" in said[-1]
    assert (tmp_path / "history.jsonl").read_text() == ""

    source.fail_history = False
    http, said = fetch(tmp_path, source, [suns_at_rockets()])
    # Only the day that was not settled is listed again; the prices are asked for once more.
    assert [sent["end_date_min"] for url, sent in http.calls if url.endswith("/markets")] == [
        "2026-12-08T00:00:00Z"
    ]
    assert "1 fetched" in said[-1]

    http, said = fetch(tmp_path, source, [suns_at_rockets()])
    assert not [url for url, _ in http.calls if url == PRICES_URL]
    assert "1 games on hand, 0 fetched" in said[-1]


def test_fetch_waits_for_a_closing_total_before_asking_for_prices(tmp_path):
    markets, prices = closed_totals()
    source = Polymarket(markets, prices)
    no_total = suns_at_rockets(line=BookLine("DraftKings", -9.5, None))
    for games in ([], [no_total], [suns_at_rockets(start=TIP + timedelta(hours=4))]):
        http, said = fetch(tmp_path, source, games)
        assert not [url for url, _ in http.calls if url == PRICES_URL]
        assert "1 without a closing total" in said[-1]
    _, said = fetch(tmp_path, source, [suns_at_rockets()])
    assert "1 fetched" in said[-1]


def test_fetch_asks_for_each_line_once_nearest_the_close_first(tmp_path):
    markets, prices = closed_totals()
    http, _ = fetch(tmp_path, Polymarket(markets, prices), [suns_at_rockets()])
    asked = [sent["token_id"] for url, sent in http.calls if url == PRICES_URL]
    assert len(asked) == len(set(asked)) == len(TOTALS)
    (entry,) = [json.loads(line) for line in (tmp_path / "history.jsonl").read_text().splitlines()]
    assert list(entry["history"]) == asked


# --- rows and the report -------------------------------------------------------------


@pytest.fixture(scope="module")
def studied(tmp_path_factory):
    """Suns at Rockets after a week of other games, Polymarket two points above the close."""
    cache = tmp_path_factory.mktemp("early")
    markets, prices = closed_totals(shift=2.0)
    earlier = [
        replace(game, start=TIP - timedelta(days=8 - index))
        for index, game in enumerate(season_start())
    ]
    games = [*earlier, suns_at_rockets()]
    fetch(cache, Polymarket(markets, prices), games)
    listed = json.loads((cache / "listed.json").read_text())["markets"]
    histories = [json.loads(line) for line in (cache / "history.jsonl").read_text().splitlines()]
    return listed, histories, games


def test_a_game_becomes_a_row_with_polymarket_s_total_at_every_lead(studied):
    listed, histories, games = studied
    (found,) = study.build_rows(listed, histories, games, warmup=0)
    assert found.slug == GAME and found.close == 221.5 and found.final == 222
    assert set(found.quotes) == {*study.LEADS, study.LAST}
    for quote in found.quotes.values():
        assert quote.gap == pytest.approx(2.0, abs=0.2) and quote.line == 223.5
    assert set(found.model) == set(study.LEADS)
    assert found.listed == pytest.approx(24.0)
    assert (found.settled, found.agreed) == (len(TOTALS), len(TOTALS))


def test_a_lead_before_the_prices_begin_has_no_reading(studied):
    listed, histories, games = studied
    tip = TIP.timestamp()
    late = [
        {
            **entry,
            # Prices only from seven hours before tip-off.
            "history": {
                token: [point for point in points if point[0] >= tip - 7 * 3600]
                for token, points in entry["history"].items()
            },
        }
        for entry in histories
    ]
    (found,) = study.build_rows(listed, late, games, warmup=0)
    assert set(found.quotes) == {6, 3, 1, study.LAST}


def test_games_in_the_warm_up_or_without_a_line_or_a_score_are_left_out(studied):
    listed, histories, games = studied
    assert study.build_rows(listed, histories, games, warmup=7) == []
    for broken in (
        suns_at_rockets(line=None),
        suns_at_rockets(line=BookLine("DraftKings", None, 221.5)),
        suns_at_rockets(start=TIP + timedelta(hours=5)),
    ):
        assert study.build_rows(listed, histories, [*games[:-1], broken], warmup=0) == []


def test_the_report_states_the_test_and_its_result(studied):
    listed, histories, games = studied
    rows = study.build_rows(listed, histories, games, warmup=0)
    text = study.report(rows, games)
    assert "1 场已结束比赛（2026-27 赛季 1 场）" in text
    assert "## 主要检验" in text and "（主要检验）" in text
    # The model knows nothing of either team and expects a league-average 227 or so:
    # over Polymarket's 223.5, and the game had 222 points.
    (bet,) = study.model_bets(rows, study.PRIMARY_LEAD, study.PRIMARY_THRESHOLD)
    assert bet.lean > 2 and not bet.won
    primary = text.split("## 主要检验")[1].split("##")[0]
    assert "| 2026-27 | 1 | 0 胜 1 负 |" in primary and "| 合计 | 1 | 0 胜 1 负 |" in primary
    assert "7 条线，有 7 条和数据库里的比分算出来的一致" in text
    assert study.report([], games).startswith("没有可以检验的比赛")


def test_the_verdict_needs_two_standard_errors_either_way():
    def measured(profit, error):
        return study.Tally(bets=400, wins=210, cost=0.52, profit=profit, error=error)

    assert "结论：没有通过**。" in study.verdict(measured(-0.002, 0.018))
    assert "结论：没有通过**。" in study.verdict(measured(0.030, 0.018))  # 1.7 standard errors
    assert "结论：通过**。" in study.verdict(measured(0.040, 0.018))
    assert "而且是亏的" in study.verdict(measured(-0.040, 0.018))
    assert "-0.2 ± 1.8 美分" in study.verdict(measured(-0.002, 0.018))
    assert "检验做不了" in study.verdict(None)


def test_the_command_line_says_what_is_missing(tmp_path):
    said = []
    assert study.main(["report", "--db", str(tmp_path / "none.sqlite")], said.append) == 1
    assert "不存在" in said[-1]
