"""The checking script is not part of the package; it is loaded from its file."""

import importlib.util
import json
import sys
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pytest
from games import played
from ladder import ladder
from test_scan import ANCHOR, GAME, LINE, SPREADS, TIP, TOTALS

from nbapoly import Store, parse_market
from nbapoly.espn import BookLine

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "market_check.py"
_spec = importlib.util.spec_from_file_location("market_check", SCRIPT)
check = importlib.util.module_from_spec(_spec)
sys.modules["market_check"] = check
_spec.loader.exec_module(check)

TEAM_TOTALS = (("hou", 109.5), ("hou", 115.5), ("hou", 121.5), ("phx", 105.5))
#: The Rockets won 118-104: by 14, with 222 points in all.
FINAL = (118, 104)
#: The one market with no trade on record.
QUIET = f"{GAME}-total-231pt5"


def closed_game(*, margin_shift: float = 0.0, total_shift: float = 0.0):
    """A finished Suns at Rockets game as Polymarket and the database have it.

    Returns the raw markets, the price history of each one's first outcome
    and the game with its closing line and final score. Prices are those of a
    ladder whose centre sits the given distance from the sportsbook's.
    """
    markets, books = ladder(
        "phx",
        "hou",
        "2026-12-06",
        TIP,
        mu_home=ANCHOR.mu_home + (total_shift + margin_shift) / 2,
        mu_away=ANCHOR.mu_away + (total_shift - margin_shift) / 2,
        home_spreads=SPREADS,
        totals=TOTALS,
        team_totals=TEAM_TOTALS,
    )
    tip = TIP.timestamp()
    history = {}
    for raw in markets:
        market = parse_market(raw)
        first, second = market.outcomes
        won = check.came_true(first, *FINAL)
        hours = 11 if market.kind == "team_total" else 24
        raw["createdAt"] = (TIP - timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
        raw["volumeNum"] = 0.0 if raw["slug"] == QUIET else 2500.0
        raw["outcomePrices"] = json.dumps(["1", "0"] if won else ["0", "1"])
        raw["clobTokenIds"] = json.dumps([first.token_id, second.token_id])
        mid = books[first.token_id].mid
        # Half a day of prices ten minutes apart, the last one seven minutes before tip-off.
        history[first.token_id] = [[tip - 420 - 600 * step, mid] for step in reversed(range(72))]
    game = replace(
        played(46, "phx", "hou", FINAL[1], FINAL[0], line=LINE), espn_id="401909460", start=TIP
    )
    return markets, history, game


@pytest.fixture(scope="module")
def shifted():
    """Polymarket a point more for the Rockets and two points higher on the total."""
    markets, history, game = closed_game(margin_shift=1.0, total_shift=2.0)
    rows, left_out = check.build_rows(markets, history, [game], simulations=100_000)
    return rows, left_out


# --- reading one market --------------------------------------------------------------


def test_price_at_is_the_last_price_before_the_moment_if_it_is_fresh():
    history = [[1000, 0.40], [1600, 0.42], [2200, 0.45]]
    assert check.price_at(history, 2200) == 0.45
    assert check.price_at(history, 2199) == 0.42
    assert check.price_at(history, 999) is None  # nothing yet
    assert check.price_at(history, 2200 + 1800) == 0.45
    assert check.price_at(history, 2200 + 1801) is None  # gone stale
    assert check.price_at([], 2200) is None


def test_came_true_reads_each_kind_of_outcome_against_the_final_score():
    markets, _, _ = closed_game()
    by_label = {o.label: o for raw in markets for o in parse_market(raw).outcomes}
    assert check.came_true(by_label["Rockets -13.5"], 118, 104) is True  # won by 14
    assert check.came_true(by_label["Suns +13.5"], 118, 104) is False
    assert check.came_true(by_label["Rockets -19.5"], 118, 104) is False
    assert check.came_true(by_label["Suns +19.5"], 118, 104) is True
    assert check.came_true(by_label["全场大 221.5"], 118, 104) is True  # 222 points
    assert check.came_true(by_label["全场小 221.5"], 118, 104) is False
    assert check.came_true(by_label["Rockets 大 115.5"], 118, 104) is True
    assert check.came_true(by_label["Suns 小 105.5"], 118, 104) is True
    whole = replace(by_label["Rockets -13.5"], line=-14.0)
    assert check.came_true(whole, 118, 104) is None  # landed on the line


def test_resolution_is_read_for_the_token_asked_about():
    raw = {"clobTokenIds": '["a", "b"]', "outcomePrices": '["0", "1"]'}
    assert check.resolution(raw, "a") is False and check.resolution(raw, "b") is True
    assert check.resolution(raw, "c") is None
    assert check.resolution({**raw, "outcomePrices": '["0.5", "0.5"]'}, "a") is None  # voided
    assert check.resolution({"clobTokenIds": ["a", "b"], "outcomePrices": ["1", "0"]}, "a") is True
    assert check.resolution({"clobTokenIds": "not json", "outcomePrices": None}, "a") is None


# --- rows ----------------------------------------------------------------------------


def test_every_market_of_a_game_with_a_closing_line_becomes_a_row(shifted):
    rows, left_out = shifted
    assert left_out == []
    assert len(rows) == len(SPREADS) + len(TOTALS) + len(TEAM_TOTALS)
    assert {row.game for row in rows} == {GAME}
    main = next(
        row for row in rows if row.kind == "spread" and row.fair == pytest.approx(0.5, abs=0.01)
    )
    # The sportsbook's own line is even money; Polymarket has the Rockets a point better.
    assert main.prices[5] == pytest.approx(0.53, abs=0.012)
    assert main.prices[360] == main.prices[5] and main.listed == pytest.approx(24 * 60)
    assert (main.sign, main.sd) == (1.0, pytest.approx(13.7, abs=0.05))
    assert main.volume == 2500.0 and main.group == (GAME, None)
    # Fourteen points is more than nine and a half: both the market and the score say so.
    assert main.resolved is True and main.scored is True
    team = [row for row in rows if row.kind == "team_total"]
    assert {row.group for row in team} == {(GAME, "home"), (GAME, "away")}
    assert all(row.listed == pytest.approx(11 * 60) for row in team)
    # Prices older than half an hour at the moment asked about are no prices.
    assert all(row.prices[5] is not None for row in rows)


def test_a_game_without_a_closing_line_or_a_market_that_cannot_be_read_is_left_out():
    markets, history, game = closed_game()
    rows, left_out = check.build_rows(markets, history, [replace(game, line=None)])
    assert rows == [] and left_out == [
        f"{GAME}: no closing line on record ({len(markets)} markets)"
    ]
    rows, left_out = check.build_rows(markets, history, [], simulations=20_000)
    assert rows == [] and len(left_out) == 1
    other_way = replace(game, home="phx", away="hou")
    assert check.build_rows(markets, history, [other_way])[0] == []
    odd = {
        **markets[0],
        "slug": "nba-phx-hou-2026-12-06-moneyline",
        "sportsMarketType": "moneyline",
    }
    rows, left_out = check.build_rows([odd, *markets], history, [game], simulations=20_000)
    assert len(rows) == len(markets) and len(left_out) == 1
    assert left_out[0].startswith("nba-phx-hou-2026-12-06-moneyline: ")


def test_a_market_without_price_history_has_no_prices():
    markets, history, game = closed_game()
    rows, _ = check.build_rows(markets, {}, [game], simulations=20_000)
    assert all(price is None for row in rows for price in row.prices.values())
    assert check.central_gaps(rows, "spread", 5) == []
    assert check.ladder_slope(rows, "spread") is None


# --- what the rows say ---------------------------------------------------------------


def test_central_gap_is_how_far_polymarkets_centre_sits_from_the_sportsbooks(shifted):
    rows, _ = shifted
    (margin,) = check.central_gaps(rows, "spread", 5)
    (total,) = check.central_gaps(rows, "total", 5)
    assert margin == pytest.approx(1.0, abs=0.2)
    assert total == pytest.approx(2.0, abs=0.3)
    # One reading for each team: half the total's two points, give or take half the margin's one.
    suns, rockets = sorted(check.central_gaps(rows, "team_total", 60))
    assert suns == pytest.approx(0.5, abs=0.2) and rockets == pytest.approx(1.5, abs=0.2)


def test_ladder_slope_is_one_when_polymarket_prices_the_same_distribution(shifted):
    rows, _ = shifted
    slope, error, used = check.ladder_slope(rows, "spread")
    assert slope == pytest.approx(1.0, abs=0.03) and error < 0.02
    assert used == len(SPREADS)
    # The total nobody traded is not counted.
    assert check.ladder_slope(rows, "total")[2] == len(TOTALS) - 1
    # A ladder squeezed toward even money is one priced off a wider distribution.
    flat = [
        replace(row, prices={5: 0.5 + (row.prices[5] - 0.5) * 0.8}) if row.kind == "spread" else row
        for row in rows
    ]
    assert check.ladder_slope(flat, "spread")[0] < 0.9


def test_report_puts_it_all_in_tables(shifted):
    rows, _ = shifted
    wrong = [replace(rows[0], resolved=not rows[0].scored), *rows[1:]]
    report = check.report(wrong, ["nba-xxx-yyy-2026-12-05: no closing line on record (3 markets)"])
    assert "2026-12-06 到 2026-12-06 的 1 场已结束比赛，共 19 个盘口。" in report
    assert "没有纳入的有 1 项：\n- nba-xxx-yyy-2026-12-05: no closing line" in report
    # One spread market resolved against the score.
    assert f"| 让分 | {len(SPREADS)} | {len(SPREADS)} | {len(SPREADS) - 1} |" in report
    assert f"| 全场大小分 | {len(TOTALS)} | {len(TOTALS)} | {len(TOTALS)} |" in report
    assert "| 让分 | 8 | 24.0 小时 | 24.0 / 24.0 / 24.0 小时 | 0% | $2,500 | $2,500 |" in report
    assert "| 全场大小分 | 7 | 24.0 小时 | 24.0 / 24.0 / 24.0 小时 | 14% |" in report
    assert "| 单队大小分 | 4 | 11.0 小时 |" in report
    for heading in (
        "盘口能不能正确读取",
        "挂出时间和成交量",
        "主盘位置和博彩公司差多少分",
        "远离主盘的价格",
    ):
        assert f"## {heading}" in report
    # A single game is too few to speak of a typical gap.
    assert "| 让分 | 5 分钟 |" not in report


def test_calibrate_compares_results_with_the_simulation():
    lined = BookLine("DraftKings", -9.5, 221.5)
    games = [
        played(number, "phx", "hou", 104 + number % 7, 118 - number % 5, line=lined)
        for number in range(30)
    ]
    games.append(played(40, "phx", "hou", 100, 110))  # no line: not counted
    text = check.calibrate(games, simulations=20_000)
    assert "30 场带收盘线的已完赛比赛（赛季：2027）" in text
    for heading in ("最终分差相对让分", "最终总分相对大小分", "单队得分相对盘口隐含的预期"):
        assert f"## {heading}" in text
    # Every one of these games finished within a dozen points of its spread.
    assert "| 12 分 | 0.0% ± 0.0% |" in text
    tried = check.calibrate(games, simulations=20_000, margin_kurtosis=0.0, rho=0.3)
    assert "试用的参数：margin_kurtosis = 0，rho = 0.3。" in tried
    assert check.calibrate([]) == "数据库里没有带收盘线的已完赛比赛。"


# --- fetching and the command line ---------------------------------------------------


BEFORE = int(TIP.timestamp()) - 7200


class FakeHttp:
    """Gamma pages of closed markets, newest first, and a price history for any token."""

    def __init__(self, markets: list[dict]) -> None:
        self.markets = markets
        self.asked: list[tuple[str, str]] = []

    def get(self, url: str, params: dict):
        if url.endswith("/prices-history"):
            self.asked.append(("history", params["token_id"]))
            assert params["start"] < TIP.timestamp() < params["end"]
            assert params["end"] - params["start"] <= 15 * 86400  # the longest it answers for
            point = {"resolution_seconds": 600}
            return {
                "data": [
                    {"timestamp": BEFORE, "price": 0.4, **point},
                    {"timestamp": BEFORE + 600, "price": 0.42, **point},
                    # What the service adds at the end: the price of now, once the game is over.
                    {"timestamp": BEFORE + 700, "price": 1.0, "resolution_seconds": 0},
                ]
            }
        self.asked.append((params["sports_market_types"], str(params["offset"])))
        kind = params["sports_market_types"]
        mine = [raw for raw in self.markets if raw["sportsMarketType"] == kind]
        return mine[params["offset"] : params["offset"] + params["limit"]]


def test_fetch_keeps_recent_markets_and_picks_up_where_it_stopped(tmp_path, capsys):
    markets, _, _ = closed_game()
    old, _ = ladder("lal", "bos", "2026-11-20", TIP, mu_home=112, mu_away=110, totals=(221.5,))
    http = FakeHttp([*markets, *old])
    check.fetch(7, tmp_path / "cache", http=http, pause=0, today=date(2026, 12, 7))
    kept = json.loads((tmp_path / "cache" / "markets.json").read_text())
    assert set(kept) == {raw["slug"] for raw in markets}  # the November game is too old
    history = json.loads((tmp_path / "cache" / "history.json").read_text())
    assert len(history) == len(markets) and set(map(tuple, next(iter(history.values())))) == {
        (BEFORE, 0.4),
        (BEFORE + 600, 0.42),
    }
    assert "totals: 7 markets since 2026-11-30, 0 unreadable" in capsys.readouterr().out
    # A second run finds every history on hand and asks only for the listings again.
    http.asked.clear()
    check.fetch(7, tmp_path / "cache", http=http, pause=0, today=date(2026, 12, 7))
    assert not [asked for asked in http.asked if asked[0] == "history"]
    assert "19 on hand, 0 to fetch" in capsys.readouterr().out


def test_report_command_reads_the_cache_and_the_database(tmp_path):
    markets, history, game = closed_game()
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "markets.json").write_text(json.dumps({raw["slug"]: raw for raw in markets}))
    (cache / "history.json").write_text(json.dumps(history))
    db = tmp_path / "nbapoly.sqlite"
    said: list[str] = []
    assert check.main(["report", "--db", str(db), "--cache", str(cache)], said.append) == 1
    assert said == [f"{db} 不存在，先运行 python -m nbapoly ingest。"] and not db.exists()
    with Store(db) as store:
        store.record_game(game, game.start)
    said.clear()
    assert (
        check.main(["report", "--db", str(db), "--cache", str(tmp_path / "none")], said.append) == 1
    )
    assert "先运行 fetch" in said[0]
    said.clear()
    assert check.main(["report", "--db", str(db), "--cache", str(cache)], said.append) == 0
    assert said[0].startswith("# Polymarket 盘口核对") and "共 19 个盘口" in said[0]
    said.clear()
    assert check.main(["calibrate", "--db", str(db), "--kurtosis", "0"], said.append) == 0
    assert "1 场带收盘线的已完赛比赛" in said[0] and "margin_kurtosis = 0" in said[0]
