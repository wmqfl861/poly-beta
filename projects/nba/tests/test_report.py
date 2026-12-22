from nbapoly import Level, OrderBook, Quote, evaluate, to_markdown

COLUMNS = 14


def rec(label: str, model_prob: float, *, game: str = "nba-lal-okc-2026-12-06", ask: float = 0.50):
    book = OrderBook(bids=[Level(ask - 0.01, 10_000)], asks=[Level(ask, 10_000)])
    return evaluate(Quote(game=game, kind="spread", label=label, book=book), model_prob)


def cells(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def test_table_has_a_header_a_rule_and_one_row_per_recommendation():
    lines = to_markdown([rec("Lakers -2.5", 0.62), rec("Thunder +2.5", 0.38)]).splitlines()
    assert len(lines) == 4
    assert cells(lines[0])[:3] == ["比赛", "盘口", "结论"]
    assert all(len(cells(line)) == COLUMNS for line in lines)
    assert set(cells(lines[1])) == {"---"}


def test_bet_row_shows_price_size_and_edge():
    row = cells(to_markdown([rec("Lakers -2.5", 0.62)]).splitlines()[2])
    assert row == [
        "nba-lal-okc-2026-12-06",
        "Lakers -2.5",
        "下注",
        "62.0%",
        "49.5%",
        "55.8%",
        "0.500",
        "0.5125",
        "+4.6 点",
        "39",
        "$20.00",
        "0.51",
        "0.52",
        "",
    ]


def test_pass_row_shows_the_reason_and_no_stake():
    row = cells(to_markdown([rec("Thunder +2.5", 0.56)]).splitlines()[2])
    assert row[2] == "不下注"
    assert row[3:6] == ["56.0%", "49.5%", "52.8%"]
    assert row[6:11] == ["", "", "", "", ""]
    assert row[11:13] == ["0.48", "0.49"]
    assert row[13] == "卖一价 0.50 高于最高买入价 0.48"


def test_bets_come_first_with_the_largest_edge_on_top():
    recs = [
        rec("不下注的盘口", 0.50),
        rec("小优势", 0.60, game="nba-phx-hou-2026-12-06"),
        rec("大优势", 0.66),
    ]
    rows = [cells(line) for line in to_markdown(recs).splitlines()[2:]]
    assert [row[1] for row in rows] == ["大优势", "小优势", "不下注的盘口"]
    assert [row[2] for row in rows] == ["下注", "下注", "不下注"]


def test_empty_input_gives_just_the_header():
    assert len(to_markdown([]).splitlines()) == 2
