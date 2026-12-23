"""The ledger: every paper bet on record, settled, in one table, and every record as CSV."""

import csv
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from fakes import FakeEspn, FakePrices
from records import fill
from test_cli import rockets_win_by, run_with, scan_inputs

from nbapoly import HttpError, Store
from nbapoly.ledger import CSV_COLUMNS, Line, lines, unscored
from nbapoly.liveplayers import RULE as PLAYERS_RULE
from nbapoly.ownmodel import SPREAD_RULE, TOTAL_RULE
from nbapoly.playertotals import RULE as PLAYERS_TOTAL_RULE
from nbapoly.recentform import RULE as FORM_RULE
from nbapoly.review import SettledBet
from nbapoly.store import LoggedBet


def test_the_ledger_settles_every_rules_bets_and_keeps_every_record(tmp_path, monkeypatch):
    import nbapoly.cli as cli

    db = tmp_path / "nbapoly.sqlite"

    def run(args, result, snap, book_games, **options):
        """Our model: the Rockets by 9.6, as Polymarket has them; 235.6 points."""
        views = {
            g.game.slug: (
                g.game,
                SimpleNamespace(
                    margin=9.6, b2b=0.0, sd=14.4, home_win=0.75, game=SimpleNamespace(start=g.start)
                ),
            )
            for g in result.games
            if g.start is not None and g.start > snap.taken_at
        }
        return cli._PlayerRun(views, None, SimpleNamespace(), None)

    monkeypatch.setattr(cli, "_player_model", run)
    monkeypatch.setattr("nbapoly.liveplayers.points", lambda context, view: (122.0, 112.4, 235.6))
    source, espn = scan_inputs()
    status, _ = run_with(["scan", "--db", str(db), "--own"], source, espn)
    assert status == 0
    with Store(db) as store:
        (total,) = store.totals_b_calls(TOTAL_RULE).values()
        assert store.totals_b_rules() == [SPREAD_RULE, TOTAL_RULE]
    line = float(total["label"].removeprefix("全场大 "))

    # Before the game: the bet is on the books, not yet settled.
    status, before = run_with(["ledger", "--db", str(db), "--tz", "Asia/Shanghai"])
    assert status == 0
    assert before.startswith("# 模拟盘账本（只记录，不是下注建议）")
    assert "| 自建模型·让分 | 在记 | 1 | 0 | $0.00 | 0 |" in before
    (row,) = [r for r in before.splitlines() if r.startswith("| 12-06 ") and "全场大" in r]
    assert row.strip("|").split("|")[12].strip() == "未赛"

    rockets_win_by(db, 9)  # 120 to 111: 231 points, the final with overtime
    sheet = tmp_path / "ledger.csv"
    status, after = run_with(["ledger", "--db", str(db), "--csv", str(sheet)])
    assert status == 0
    won = 231 > line
    (row,) = [r for r in after.splitlines() if "| 自建模型·总分 |" in r and "全场大" in r]
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    stake = float(total["stake"])
    profit = float(total["shares"]) - stake if won else -stake
    assert cells[11:] == ["111–120", "赢" if won else "输", f"{profit:+.2f}"]
    summary = next(r for r in after.splitlines() if r.startswith("| 自建模型·总分 | 在记 |"))
    assert (
        f"| 1 | 1 | ${stake:.2f} | 1 | {'1 / 0' if won else '0 / 1'} / 0 | {profit:+.2f} |"
        in summary
    )
    assert "| 合计 |" in after

    # The CSV keeps every record, the one without a bet too, and opens in Excel.
    raw = sheet.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
    assert tuple(rows[0]) == CSV_COLUMNS
    by_rule = {row["规则代码"]: row for row in rows}
    assert set(by_rule) == {SPREAD_RULE, TOTAL_RULE}
    assert by_rule[SPREAD_RULE]["买入"] == "" and by_rule[SPREAD_RULE]["说明"]
    assert by_rule[SPREAD_RULE]["主队得分"] == "120" and by_rule[SPREAD_RULE]["客队得分"] == "111"
    assert by_rule[TOTAL_RULE]["结果"] == ("赢" if won else "输")
    assert float(by_rule[TOTAL_RULE]["盈亏"]) == round(profit, 2)


def test_the_player_models_spreads_and_totals_are_two_rules_in_the_ledger(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    with Store(db) as store:
        fill(store)  # made up: 24 games, the last day's 3 not played
        spreads = store.totals_b_calls(PLAYERS_RULE)
        totals = store.totals_b_calls(PLAYERS_TOTAL_RULE)
        found = [line for line in lines(store) if line.rule == PLAYERS_TOTAL_RULE]
    bets = [row for row in totals.values() if row["token_id"]]
    assert len(found) == len(totals) == 24 and 0 < len(bets) < 24
    # A total settles on the points of both sides: an over wins above its line.
    for line in found:
        if line.bet is None or line.score is None:
            continue
        side, number = line.bet.label.rsplit(" ", 1)
        over = sum(line.score) > float(number)
        assert line.result == ("赢" if over == (side == "全场大") else "输")
    status, text = run_with(["ledger", "--db", str(db)])
    assert status == 0
    assert f"| 球员模型·总分 | 在记 | 24 | {len(bets)} |" in text
    assert f"| 球员模型·让分 | 在记 | {len(spreads)} |" in text


def test_a_push_gives_the_stake_back_and_an_unplayed_game_is_unsettled():
    at = datetime(2026, 12, 6, 8, tzinfo=timezone.utc)
    bet = LoggedBet(
        token_id="t",
        taken_at=at,
        game="nba-phx-hou-2026-12-06",
        kind="spread",
        label="Rockets -9",
        model_prob=0.55,
        market_prob=None,
        final_prob=0.55,
        shares=20.0,
        stake=10.0,
        avg_price=0.49,
        cost_per_share=0.5,
        taker_limit=None,
    )
    push = Line("players-3pt", bet.game, at, None, settled=SettledBet(bet, None), score=(120, 111))
    assert (push.result, push.profit) == ("走", 0.0)
    unplayed = Line("players-3pt", bet.game, at, None, settled=SettledBet(bet, None))
    assert (unplayed.result, unplayed.profit) == ("未赛", None)
    won = Line(
        "players-3pt", bet.game, at, None, settled=SettledBet(bet, None, won=True), score=(1, 0)
    )
    assert (won.result, won.profit) == ("赢", 10.0)
    assert Line("own-spread", bet.game, at, None).result == ""


def test_a_postponed_game_is_settled_by_the_day_it_was_played(tmp_path):
    """Polymarket keeps a postponed game's markets open and settles them on the new day."""
    with Store(tmp_path / "db.sqlite") as store:
        slug = fill(store)[0]
        before = [line for line in lines(store) if line.game == slug and line.settled]
        assert before and all(line.score for line in before)
        away, home = slug.split("-")[1:3]
        moved = timedelta(days=1)
        row = store._db.execute(
            "SELECT espn_id, start FROM games WHERE away = ? AND home = ?", (away, home)
        ).fetchone()
        new = datetime.fromisoformat(row[1]) + moved
        stamp = new.isoformat(timespec="seconds")
        store._db.execute("UPDATE games SET start = ? WHERE espn_id = ?", (stamp, row[0]))
        for name, raw in store._db.execute(
            "SELECT slug, raw FROM markets WHERE game = ?", (slug,)
        ).fetchall():
            market = {**json.loads(raw), "gameStartTime": f"{new:%Y-%m-%d %H:%M:%S}+00"}
            store._db.execute(
                "UPDATE markets SET start = ?, raw = ? WHERE slug = ?",
                (stamp, json.dumps(market), name),
            )
        after = [line for line in lines(store) if line.game == slug and line.settled]
    assert [(line.score, line.result, line.profit) for line in after] == [
        (line.score, line.result, line.profit) for line in before
    ]


def called_off(tmp_path, paid: float):
    """The made-up archive two days on: its last day's games were never played, and
    Polymarket has resolved one of them. Returns the database, that game and its tokens."""
    db = tmp_path / "nbapoly.sqlite"
    with Store(db) as store:
        slugs = fill(store)
        slug = next(
            line.game for line in reversed(lines(store)) if line.settled and line.game in slugs[-3:]
        )
        mine = [line for line in lines(store) if line.game == slug and line.settled]
        assert {line.result for line in mine} == {"未赛"}
        start = max(line.start for line in lines(store))
        tokens = sorted({line.bet.token_id for line in mine})
    return db, slug, start, FakePrices(paid={token: paid for token in tokens})


def ingest(db, prices, now):
    return run_with(
        ["ingest", "--db", str(db), "--no-boxes"], sportsbook=FakeEspn(), prices=prices, now=now
    )


def test_a_game_that_is_called_off_pays_half(tmp_path):
    """Polymarket resolves it 50-50; no final score will ever come to settle it by."""
    db, slug, start, prices = called_off(tmp_path, 0.5)
    ingest(db, prices, start + timedelta(hours=5))
    assert prices.payouts_asked == []  # a score may still come
    status, _ = ingest(db, prices, start + timedelta(hours=30))
    assert status == 0
    with Store(db) as store:
        found = lines(store)
    mine = [line for line in found if line.game == slug and line.settled]
    for line in mine:
        assert (line.result, line.score) == ("五五开", None)
        assert abs(line.profit - (line.bet.shares * 0.5 - line.bet.stake)) < 1e-9
    waiting = {line.bet.token_id for line in found if line.settled and line.result == "未赛"}
    asked = {token for call in prices.payouts_asked for token in call}
    assert waiting and asked == waiting | set(prices.paid)
    prices.payouts_asked.clear()
    ingest(db, prices, start + timedelta(hours=33))
    # What is settled is not asked again.
    assert {token for call in prices.payouts_asked for token in call} == waiting
    status, text = run_with(["ledger", "--db", str(db)])
    assert status == 0 and "五五开" in text and "每份拿回 0.5 美元" in text


def test_polymarkets_payout_settles_a_game_whose_score_never_came(tmp_path):
    db, slug, start, prices = called_off(tmp_path, 1.0)
    ingest(db, prices, start + timedelta(hours=30))
    with Store(db) as store:
        mine = [line for line in lines(store) if line.game == slug and line.settled]
    assert {line.result for line in mine} == {"赢"}
    assert all(line.profit == line.bet.shares - line.bet.stake for line in mine)


def test_the_run_goes_on_when_payouts_cannot_be_read(tmp_path):
    db, _, start, prices = called_off(tmp_path, 0.5)
    prices.error = HttpError("gamma-api.polymarket.com answered HTTP 500")
    status, text = ingest(db, prices, start + timedelta(hours=30))
    assert status == 0 and "结算这次没取全：gamma-api.polymarket.com answered HTTP 500" in text
    assert len(prices.payouts_asked) == 1  # the service is down: the others can wait


def test_a_token_that_is_refused_does_not_cost_the_others(tmp_path):
    db, slug, start, prices = called_off(tmp_path, 0.5)
    ingest(db, FakePrices(), start + timedelta(hours=30))
    with Store(db) as store:
        open_bets = unscored(store, start + timedelta(hours=6))
    bad = next(token for token in open_bets if token not in prices.paid)
    prices.refused = {bad: HttpError("gamma answered HTTP 422", status=422)}
    status, text = ingest(db, prices, start + timedelta(hours=30))
    assert status == 0 and "结算这次没取全：gamma answered HTTP 422" in text
    assert prices.payouts_asked == [[token] for token in open_bets]
    with Store(db) as store:
        assert store.payouts() == prices.paid


def test_the_registered_checks_do_not_see_payouts(tmp_path):
    """They were registered on closing prices and final scores: a game without one stays out."""
    db, _, start, prices = called_off(tmp_path, 0.5)
    checks = (["players", "test"], ["players", "totals"], ["players", "versions"], ["own", "test"])
    with Store(db) as store:  # the rule with the recent form, beside the one it is measured by
        columns = [row[1] for row in store._db.execute("PRAGMA table_info(totals_b_calls)")]
        same = ", ".join("?" if name == "rule" else name for name in columns)
        store._db.execute(
            f"INSERT INTO totals_b_calls ({', '.join(columns)}) "
            f"SELECT {same} FROM totals_b_calls WHERE rule = ?",
            (FORM_RULE, TOTAL_RULE),
        )
        store._db.commit()
    before = [run_with([*check, "--db", str(db)]) for check in checks]
    assert "加近期状态" in before[-1][1]
    with Store(db) as store:
        store.record_payouts(prices.paid, start + timedelta(hours=30))
        assert any(line.result == "五五开" for line in lines(store))
    assert [run_with([*check, "--db", str(db)]) for check in checks] == before
    assert all(status == 0 for status, _ in before)


def test_an_empty_database_says_there_is_nothing_yet(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    with Store(db) as store:
        assert lines(store) == []
    status, text = run_with(["ledger", "--db", str(db)])
    assert status == 0
    assert "扫描数据库里还没有任何规则的记录。" in text and "还没有模拟下注。" in text
