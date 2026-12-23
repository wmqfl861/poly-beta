"""``poly results`` on ledgers made by the projects' own code, so that a change of theirs shows."""

from __future__ import annotations

import csv
import io
import json

import pytest

from polybeta import results
from polybeta.registry import find

pytestmark = pytest.mark.usefixtures("projects_importable")


def read(project, path):
    bets, views, unusable = results.read(project, path)
    return bets, views, unusable


def test_soccer(tmp_path):
    from polysoccer.store import Store

    path = tmp_path / "s.sqlite"
    store = Store(path)
    common = dict(
        version="v1", scan=1, match="m1", yes="y1", token="y1", at="2026-12-20T10:00:00+00:00", hours=20,
        price=0.40, shares=50, fair=0.5, error=0.01, value=0.45, queue=0,
    )  # fmt: skip
    store.add("bets", **common, side="yes", filled=40, close=0.44, paid=1.0, state="settled")
    store.add("bets", **common, side="yes", filled=50, close=None, paid=0.0, state="settled")
    store.add("bets", **common, side="yes", filled=0, state="unfilled")
    store.add("bets", **common, side="yes", style="take", fee=0.012, filled=50, close=0.44, paid=1.0, state="settled")
    store.add(
        "contracts", yes="y1", no="n1", match="m1", condition="c", kind="btts", side="", period="full",
        listed=0, family="btts", title="t", rate=0.05, exponent=1, close=0.44, close_at="2026-12-22T09:00:00+00:00",
    )  # fmt: skip
    store.change("UPDATE bets SET settled_at='2026-12-21T09:00:00+00:00'")
    store.save()
    store.close()
    (*bets, taken), views, unusable = read("soccer", path)
    assert [(b.rule, b.stake, b.close) for b in bets] == [("v1 挂单", 16, 0.44), ("v1 挂单", 20, None)]
    assert (taken.rule, taken.cost, taken.stake) == ("v1 吃单", pytest.approx(0.412), pytest.approx(20.6))
    assert taken.profit == pytest.approx(50 - 20.6)
    assert bets[0].profit == pytest.approx(40 - 16) and bets[1].profit == pytest.approx(-20)
    assert bets[0].when == "2026-12-22T09:00:00+00:00" and (views, unusable) == ([], 0)


def test_a_soccer_ledger_of_before_offers_were_taken(tmp_path):
    """Read without the program having opened it since, which is what adds the columns."""
    from polysoccer.store import Store

    path = tmp_path / "s.sqlite"
    store = Store(path)
    store.change("INSERT INTO contracts VALUES('y','n','m','c','half','',NULL,'full',NULL,0,'half','t',0.05,1,0.44,'scan','x',1,'x')")
    store.add(
        "bets", version="anchor-2", scan=1, match="m", yes="y", token="y", side="yes", at="x", hours=20, price=0.40,
        shares=50, fair=0.5, error=0.01, value=0.45, queue=0, filled=50, close=0.44, paid=1.0, state="settled",
        settled_at="2026-12-21T09:00:00+00:00",
    )  # fmt: skip
    for name in ("style", "fee"):
        store.change(f"ALTER TABLE bets DROP COLUMN {name}")
    store.save()
    store.close()
    (bet,), _, unusable = read("soccer", path)
    assert (bet.rule, bet.cost, bet.stake, bet.profit, unusable) == ("anchor-2 挂单", 0.40, 20, 30, 0)


def test_england(tmp_path):
    from engpoly.storage import DB

    path = tmp_path / "e.db"
    db = DB(path)
    order = {
        "mode": "paper", "status": "paper_filled", "match_key": "m1", "token_id": "t1", "price": 0.40, "size": 100.0,
        "stake_usd": 41.2, "fee_per_share": 0.012, "closing_price": 0.43, "filled_size": 50.0, "pnl": 29.4,
        "settled_utc": "2026-12-21",
    }  # fmt: skip
    kind = {"engine_version": "1.2", "fill_rule": "trade"}
    db.insert_rows(
        "orders",
        [
            {"order_ref": "a", **order, **kind},
            {"order_ref": "b", **order, **kind, "pnl": None},
            {"order_ref": "c", **order, "engine_version": "1.1", "fill_rule": "touch"},
        ],
    )
    getattr(db, "close", lambda: None)()
    bets, views, _ = read("england", path)
    assert [b.rule for b in bets] == ["引擎 1.2 trade", "引擎 1.1 touch"] and not views
    bet = bets[0]
    assert bet.cost == pytest.approx(0.412) and bet.stake == pytest.approx(20.6) and bet.close == 0.43
    assert bet.when == "2026-12-21"


def test_spain(tmp_path):
    from lpoly.storage import Store

    path = tmp_path / "l.sqlite"
    store = Store(path)
    bet = {
        "mode": "paper", "match_key": "m1", "token_id": "t", "price": 0.40, "eff_price": 0.412, "shares": 20.0,
        "stake": 8.24, "maker": 0, "status": "won", "pnl": 11.76, "close_price": 0.45, "strategy": "s1223",
    }  # fmt: skip
    store.insert("bets", bet)
    store.insert("bets", {**bet, "status": "void", "pnl": 0})
    store.insert("bets", {**bet, "settle_mismatch": 1})
    store.insert("bets", {**bet, "tag": "disagree"})
    quote = {
        "match_key": "m1", "token_id": "t", "is_first": 1, "q": 0.5, "close_mid": 0.42, "strategy": "s1223",
        "settled_at": "2026-12-21T09:00:00+00:00", "kickoff": "2026-12-20T20:00:00+00:00",
    }  # fmt: skip
    for hour, bid, ask in ((9, 0.2, 0.6), (10, 0.39, 0.41), (12, 0.40, 0.42), (14, 0.41, 0.43)):
        store.insert("quotes", {**quote, "created": f"2026-12-20T{hour:02d}:00:00+00:00", "bid": bid, "ask": ask})
    store.insert("quotes", {**quote, "token_id": "u", "created": "2026-12-20T10:00:00+00:00", "bid": 0.4, "ask": 0.42})
    # A second look half a day later, or in the last hour, leaves out what came before it.
    for token, first, second in (("v", "19T10", "20T10"), ("w", "20T10", "20T19")):
        for at in (first, second):
            created = f"2026-12-{at}:30:00+00:00"
            store.insert("quotes", {**quote, "token_id": token, "created": created, "bid": 0.4, "ask": 0.42})
    store.insert("quotes", {**quote, "token_id": "other side", "is_first": 0, "created": "2026-12-20T10:00:00+00:00"})
    bets, views, _ = read("spain", path)
    assert [(b.rule, b.cost, b.profit) for b in bets] == [
        ("s1223 吃单", pytest.approx(0.412), 11.76), ("s1223 吃单 大分歧", pytest.approx(0.412), 11.76),
    ]  # fmt: skip
    # The wide book is no price, and what was only seen once says nothing.
    (view,) = views
    assert (view.fair, view.mid, view.later, view.close) == pytest.approx((0.5, 0.40, 0.42, 0.42))


def test_france(tmp_path):
    from ligue_poly.store import Store

    path = tmp_path / "f.sqlite"
    conn = Store(path).conn
    names = "policy, match_key, token_id, eff_price, stake, close_mid, pnl_flat, pnl, settled_at, sample, shadow, close_src"
    marks = ", ".join("?" * 12)
    for policy, token, sample, shadow in (("last", "A", "2026-12-23", 0), ("first", "A", "2026-12-23", 0), ("last", "B", None, 1)):
        conn.execute(
            f"INSERT INTO ledger({names}) VALUES({marks})",
            (policy, "m1", token, 0.412, 5, 0.43, 1.43, 7.1, "2026-12-24", sample, shadow,
             "last_scan" if shadow else "pm_1m"),
        )
    conn.commit()
    bets, _, _ = read("france", path)
    assert [b.rule for b in bets] == ["2026-12-23 推荐", "旧账本 影子"]
    assert bets[0].stake == 1 and bets[0].profit == 1.43  # flat stakes, one entry policy
    assert [b.close for b in bets] == [0.43, None]  # the last scan's middle is not yet the close


def test_germany(tmp_path):
    from blpoly.paper import COLS

    path = tmp_path / "g.csv"
    row = dict.fromkeys(COLS, "")
    row.update(
        league="BL1", home="A", away="B", kickoff_utc="2026-12-20 14:30:00+00:00", token_id="t", cost="0.412",
        in_band="True", status="settled", pnl="1.43", ruleset="3.0", close_bid="0.42", close_ask="0.44", close_hrs="1.0",
    )  # fmt: skip
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, COLS)
        writer.writeheader()
        writer.writerow(row)
        writer.writerow({**row, "in_band": "False", "close_hrs": "9"})
        writer.writerow({**row, "status": "open", "pnl": ""})
    bets, _, unusable = read("germany", path)
    assert [(b.rule, b.close) for b in bets] == [("ruleset 3", pytest.approx(0.43)), ("ruleset 3 区间外", None)]
    assert unusable == 0


def test_italy(tmp_path):
    from calcio_edge.live.paper import COLS

    path = tmp_path / "i.csv"
    row = dict.fromkeys(COLS, "")
    row.update(
        规则="v2", 动作="挂单", 主队="A", 客队="B", 开球="2026-12-20 14:00", 单价="0.40", 份数="50", 成交比例="0.5",
        状态="已结算", 盈亏="15", 开赛价="0.43",
    )  # fmt: skip
    with path.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, COLS)
        writer.writeheader()
        writer.writerow(row)
        writer.writerow({**row, "成交比例": "0", "状态": "未成交", "盈亏": "0"})
    ((bet,), _, _) = read("italy", path)
    assert (bet.rule, bet.stake, bet.profit, bet.close) == ("v2 挂单", pytest.approx(10), 15, 0.43)


def test_nba_asks_its_own_ledger(tmp_path):
    from nbapoly import Store
    from nbapoly.ledger import CSV_COLUMNS

    path = tmp_path / "n.sqlite"
    Store(path).close()
    before = path.read_bytes()
    assert read("nba", path) == ([], [], 0) and path.read_bytes() == before
    assert {"规则", "比赛代码", "每份成本", "金额", "盈亏", "收盘价"} <= set(CSV_COLUMNS)


def _germany_file(path, matches: int, close: float):
    from blpoly.paper import COLS

    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, COLS)
        writer.writeheader()
        for i in range(matches):
            jitter = 0.01 * (i % 3 - 1)
            writer.writerow(
                {
                    **dict.fromkeys(COLS, ""), "league": "BL1", "home": f"H{i}", "away": "B",
                    "kickoff_utc": "2026-12-20 14:30:00", "cost": 0.40, "status": "settled",
                    "pnl": 1.5 if i % 5 < 2 else -1, "ruleset": 3, "close_bid": close + jitter - 0.01,
                    "close_ask": close + jitter + 0.01, "close_hrs": 1,
                }
            )  # fmt: skip


@pytest.mark.parametrize(
    "matches, close, said", [(99, 0.5, "样本不够"), (120, 0.45, "有优势"), (120, 0.36, "证明没用"), (120, 0.40, "看不出优势")]
)
def test_the_verdict_is_the_closing_price_over_the_cost(tmp_path, matches, close, said):
    path = tmp_path / "g.csv"
    _germany_file(path, matches, close)
    out = io.StringIO()
    assert results.results([find("germany")], out=out, paths={"germany": path}) == 0
    assert said in out.getvalue()


def test_how_far_prices_came_round():
    views = [
        results.View("r", f"m{n}", 0.5 + 0.02 * (-1) ** n, 0.5, 0.5, 0.5 + share * 0.02 * (-1) ** n + 0.001 * (n % 3), str(n))
        for share in (0.5,)
        for n in range(1000, 1120)
    ]
    assert results.came_round(views).value == pytest.approx(0.5, abs=0.01)
    assert "有优势（第 100 场时）" in results.view_lines("x", views)[0]
    useless = [results.View(**{**v.__dict__, "close": 0.5 + 0.001 * (n % 3)}) for n, v in enumerate(views)]
    assert "证明没用（第 100 场时）" in results.view_lines("x", useless)[0]


def test_what_is_settled_later_does_not_change_a_verdict():
    bets = [results.Bet("r", f"m{n}", 0.4, 1.0, 0.1, 0.45 + 0.001 * (n % 3), f"2026-12-{10 + n // 50}") for n in range(100)]
    late = [results.Bet("r", f"a{n}", 0.4, 1.0, 0.1, 0.05, "2026-12-30") for n in range(60)]
    assert "有优势（第 100 场时）" in results.bet_lines("x", bets)[0]
    assert "有优势（第 100 场时）" in results.bet_lines("x", [*late, *bets])[0]


def test_a_missing_ledger_is_said_and_a_broken_one_is_an_error(tmp_path):
    out = io.StringIO()
    assert results.results([find("spain")], out=out, paths={"spain": tmp_path / "none"}) == 0
    assert "还没有账本" in out.getvalue()
    broken = tmp_path / "b.sqlite"
    broken.write_text(json.dumps({"not": "a database"}) * 100)
    out = io.StringIO()
    assert results.results([find("spain")], out=out, paths={"spain": broken}) == 1
    assert "账本读不了" in out.getvalue()


def test_a_ledger_of_another_make_does_not_take_the_others_down(tmp_path):
    import sqlite3

    path = tmp_path / "e.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE orders(mode, pnl, filled_size, price, match_key)")
        db.execute("INSERT INTO orders VALUES('paper', 1, 5, 0.4, 'm')")
    db.close()
    good = tmp_path / "g.csv"
    _germany_file(good, 3, 0.5)
    out = io.StringIO()
    paths = {"england": path, "germany": good}
    assert results.results([find("england"), find("germany")], out=out, paths=paths) == 1
    assert "账本读不了" in out.getvalue() and "ruleset 3" in out.getvalue()
    torn = tmp_path / "i.csv"
    torn.write_text('规则,状态\n"' + "x" * 200_000, encoding="utf-8")
    out = io.StringIO()
    paths = {"italy": torn, "germany": good}
    assert results.results([find("italy"), find("germany")], out=out, paths=paths) == 1
    assert "账本读不了" in out.getvalue() and "ruleset 3" in out.getvalue()


def test_reading_changes_nothing(tmp_path):
    from polysoccer.store import Store

    path = tmp_path / "s.sqlite"
    Store(path).close()
    before = path.read_bytes()
    read("soccer", path)
    assert path.read_bytes() == before
