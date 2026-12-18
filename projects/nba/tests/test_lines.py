from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from fakes import FakeSource

from nbapoly import Level, OrderBook, lines_markdown, main_lines, take_snapshot

NOW = datetime(2026, 12, 6, 18, 0, tzinfo=timezone.utc)


def book(bid: float, ask: float, size: float = 1_000) -> OrderBook:
    return OrderBook(bids=[Level(bid, size)], asks=[Level(ask, size)])


def cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def alternate_total(total: dict, line: float, tokens: tuple[str, str]) -> dict:
    whole, half = str(line).split(".")
    return dict(
        total,
        slug=f"nba-phx-hou-2026-12-06-total-{whole}pt{half}",
        question=f"Suns vs. Rockets: O/U {line}",
        line=line,
        clobTokenIds=f'["{tokens[0]}", "{tokens[1]}"]',
    )


def test_row_shows_both_sides_of_a_market(spread_away):
    source = FakeSource(
        [spread_away], {"1001": book(0.49, 0.50, 3600), "1002": book(0.50, 0.51, 4200)}
    )
    table = lines_markdown(take_snapshot(source, now=NOW)).splitlines()

    assert cells(table[0]) == [
        "开赛时间",
        "比赛",
        "盘口",
        "买一",
        "卖一",
        "卖一份数",
        "对面盘口",
        "买一",
        "卖一",
        "卖一份数",
    ]
    assert set(cells(table[1])) == {"---"}
    assert cells(table[2]) == [
        "12-07 00:00",
        "nba-lal-okc-2026-12-06",
        "Lakers -2.5",
        "0.49",
        "0.50",
        "3600",
        "Thunder +2.5",
        "0.50",
        "0.51",
        "4200",
    ]


def test_start_time_is_shown_in_the_requested_time_zone(spread_away):
    source = FakeSource([spread_away], {"1001": book(0.49, 0.50), "1002": book(0.50, 0.51)})
    snap = take_snapshot(source, now=NOW)
    shanghai = cells(lines_markdown(snap, tz=ZoneInfo("Asia/Shanghai")).splitlines()[2])
    new_york = cells(lines_markdown(snap, tz=ZoneInfo("America/New_York")).splitlines()[2])
    assert shanghai[0] == "12-07 08:00"
    assert new_york[0] == "12-06 19:00"


def test_missing_book_leaves_the_prices_blank(total):
    source = FakeSource([total], {"3001": book(0.51, 0.52)})
    row = cells(lines_markdown(take_snapshot(source, now=NOW)).splitlines()[2])
    assert row[2:6] == ["全场大 220.5", "0.51", "0.52", "1000"]
    assert row[6:] == ["全场小 220.5", "", "", ""]


def test_main_line_is_the_one_trading_closest_to_even(total):
    low = alternate_total(total, 216.5, ("3101", "3102"))
    high = alternate_total(total, 224.5, ("3201", "3202"))
    source = FakeSource(
        [low, total, high],
        {
            "3101": book(0.64, 0.65),
            "3102": book(0.35, 0.36),
            "3001": book(0.51, 0.52),
            "3002": book(0.48, 0.49),
            "3201": book(0.37, 0.38),
            "3202": book(0.62, 0.63),
        },
    )
    snap = take_snapshot(source, now=NOW)

    assert len(snap.markets) == 3
    assert [m.slug for m in main_lines(snap)] == ["nba-phx-hou-2026-12-06-total-220pt5"]
    assert len(lines_markdown(snap).splitlines()) == 3
    assert len(lines_markdown(snap, every_line=True).splitlines()) == 5


def test_tightly_quoted_line_beats_a_wide_one_nearer_to_even(total):
    # 218.5 sits at 0.505 but is quoted 7 cents wide; 219.5 is a cent wide at 0.535.
    wide = alternate_total(total, 218.5, ("3101", "3102"))
    tight = alternate_total(total, 219.5, ("3201", "3202"))
    source = FakeSource(
        [wide, tight],
        {
            "3101": book(0.47, 0.54),
            "3102": book(0.46, 0.53),
            "3201": book(0.53, 0.54),
            "3202": book(0.46, 0.47),
        },
    )
    snap = take_snapshot(source, now=NOW)
    assert [m.slug for m in main_lines(snap)] == ["nba-phx-hou-2026-12-06-total-219pt5"]


def test_prices_near_the_edge_show_the_finer_tick(spread_away):
    spread_away.update(
        slug="nba-lal-okc-2026-12-06-spread-away-12pt5",
        question="Spread: Lakers (-12.5)",
        line=-12.5,
        orderPriceMinTickSize=0.001,
    )
    source = FakeSource([spread_away], {"1001": book(0.023, 0.086), "1002": book(0.914, 0.977)})
    row = cells(lines_markdown(take_snapshot(source, now=NOW)).splitlines()[2])
    assert row[2:5] == ["Lakers -12.5", "0.023", "0.086"]
    assert row[6:9] == ["Thunder +12.5", "0.914", "0.977"]


def test_each_game_type_and_team_has_its_own_main_line(
    spread_away, total, team_total_away, team_total_home
):
    for raw in (team_total_away, team_total_home):
        raw["gameStartTime"] = "2026-12-07 03:00:00+00"
    books = {
        token: book(0.49, 0.50)
        for token in ("1001", "1002", "3001", "3002", "4001", "4002", "5001", "5002")
    }
    source = FakeSource([spread_away, total, team_total_away, team_total_home], books)
    snap = take_snapshot(source, now=NOW)
    assert len(main_lines(snap)) == 4


def test_line_without_a_two_sided_book_is_main_only_as_a_last_resort(total):
    other = alternate_total(total, 224.5, ("3201", "3202"))
    one_sided = OrderBook(bids=(), asks=[Level(0.52, 100)])
    source = FakeSource(
        [total, other],
        {"3001": one_sided, "3002": one_sided, "3201": book(0.30, 0.31), "3202": book(0.69, 0.70)},
    )
    snap = take_snapshot(source, now=NOW)
    assert [m.slug for m in main_lines(snap)] == ["nba-phx-hou-2026-12-06-total-224pt5"]

    alone = take_snapshot(FakeSource([total], {"3001": one_sided, "3002": one_sided}), now=NOW)
    assert [m.slug for m in main_lines(alone)] == ["nba-phx-hou-2026-12-06-total-220pt5"]
    assert timedelta(0) < alone.markets[0].start - NOW
