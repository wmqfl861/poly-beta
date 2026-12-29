"""The own model's spreads with the news in them: the arithmetic, and the rule beside the old one."""

from __future__ import annotations

import sqlite3
from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from records import fill
from test_cli import NOW, rockets_win_by, run_with, scan_inputs
from test_morale import answer
from test_ownmodel import stub_player_model

import nbapoly.newsmargin as newsmargin
from nbapoly import Store, morale, recentform
from nbapoly.espn import NewsItem
from nbapoly.morale import Scored, parse_answer
from nbapoly.newsmargin import RULE, WEIGHT, pairs, with_news
from nbapoly.ownmodel import SPREAD_RULE, W_MARGIN, Own, OwnGame, fair_model
from nbapoly.recordtest import clustered_slope

SCORER = morale.scorer_name()
#: The article came out two hours before the scan; an effect halves every three days.
AGED = 0.5 ** (2 / 72)


def read(db, *effects, scored: bool = True, at: datetime = NOW - timedelta(minutes=5)) -> None:
    """The news as the scheduled run leaves it before a scan: one article, read and scored."""
    item = NewsItem(
        "50700001", "HeadlineNews", "News", NOW - timedelta(hours=2), None, None, ("hou",)
    )
    with Store(db) as store:
        store.record_morale_news([item], at)
        store.record_morale_collection(at, 1, 1, [])
        if scored:
            reading = parse_answer(answer(*effects))
            store.record_morale_score(item.id, SCORER, at, Scored("ok", reading, "{}", 1, 1))


def section_of(text: str, heading: str = newsmargin.HEADING) -> str:
    return text.split(heading, 1)[1].split("\n## ", 1)[0]


# ---------------------------------------------------------------- the arithmetic
def test_the_whole_of_the_news_goes_into_the_fair_margin_and_none_into_the_total():
    priced = OwnGame(Own(3.0, 228.0, 1.2), margin_gap=2.0, total_gap=-6.0)
    assert priced.fair_margin == pytest.approx(5.0 + W_MARGIN * (3.0 - 5.0))
    moved = with_news(priced, -1.5)
    assert moved.fair_margin == pytest.approx(priced.fair_margin - 1.5)
    assert moved.own.margin == pytest.approx(1.5)
    assert moved.polymarket_margin == pytest.approx(priced.polymarket_margin)
    assert (moved.fair_total, moved.polymarket_total) == (
        priced.fair_total,
        priced.polymarket_total,
    )
    before, after = fair_model(priced), fair_model(moved)
    assert after.mu_home == pytest.approx(before.mu_home - 0.75)
    assert after.mu_away == pytest.approx(before.mu_away + 0.75)
    assert fair_model(with_news(priced, 0.0)) == before


# --------------------------------------------------------------------- the scan
def test_the_rule_records_beside_the_old_ones_and_changes_none_of_them(tmp_path, monkeypatch):
    stub_player_model(monkeypatch)
    plain, db = tmp_path / "plain.sqlite", tmp_path / "nbapoly.sqlite"
    for path in (plain, db):
        read(path, ("hou", "coach_change", -1.5), ("phx", "chemistry_positive", 0.2))
    argv = ["scan", "--own", "--tz", "Asia/Shanghai", "--db"]
    _, without = run_with([*argv, str(plain)], *scan_inputs())
    status, text = run_with([*argv, str(db), "--morale"], *scan_inputs())
    assert status == 0 and newsmargin.HEADING not in without
    assert "；自建模型 1 笔；让分新算法 0 笔；自建模型加新闻 1 笔；单队大小分 0 笔。" in text

    news = -1.7 * AGED
    with Store(plain) as store, Store(db) as other:
        rules = store.totals_b_rules()
        assert SPREAD_RULE in rules
        for rule in rules:
            assert store.totals_b_calls(rule) == other.totals_b_calls(rule)
        assert other.totals_b_rules() == sorted([*rules, RULE])
        (old,) = other.totals_b_calls(SPREAD_RULE).values()
        (new,) = other.totals_b_calls(RULE).values()
        (index,) = other.morale_calls(SCORER).values()
    # Without the news the Rockets are where Polymarket has them: nothing to buy. 1.7 points
    # worse, the Suns are cheap.
    assert old["token_id"] is None and new["label"].startswith("Suns +")
    assert index["home_index"] - index["away_index"] == pytest.approx(news)
    assert new["model"] == pytest.approx(old["model"] + WEIGHT * news)
    assert new["polymarket"] == pytest.approx(old["polymarket"], abs=1e-9)
    assert new["taken_at"] == old["taken_at"]
    assert new["note"] == f"{new['label']}；新闻 {news:+.2f} 分"
    assert new["fair"] - new["stake"] / new["shares"] >= 0.01
    section = section_of(text)
    (row,) = [line for line in section.splitlines() if line.startswith("| 太阳 @ 火箭 |")]
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    assert cells[2] == f"{news:+.2f}" and cells[5] == new["label"] and cells[9] == "不买"
    before, after = (float(part.rstrip("%")) for part in cells[4].split(" → "))
    assert 3.0 < before - after < 6.0  # points of the Rockets' chance of winning
    # The news section still lists the news, and says where it is used.
    assert "自建模型加新闻影响" in section_of(text, morale.HEADING)

    _, later = run_with([*argv, str(db), "--morale"], *scan_inputs(), now=NOW + timedelta(hours=2))
    assert "之前已记录 1 场" in section_of(later) and "自建模型加新闻 0 笔" in later
    rockets_win_by(db, 9)
    status, reviewed = run_with(["review", "--db", str(db)])
    assert status == 0 and new["label"] in section_of(reviewed, newsmargin.REVIEW_HEADING)
    status, ledger = run_with(["ledger", "--db", str(db)])
    assert status == 0 and "| 自建模型·让分（加新闻） | 在记 | 1 | 1 |" in ledger


def test_without_news_it_is_the_old_rule(tmp_path, monkeypatch):
    db = tmp_path / "nbapoly.sqlite"
    stub_player_model(monkeypatch)
    read(db)  # an article that gives nobody anything
    # Polymarket's far line is cheap beside its own ladder: both rules buy it.
    source, espn = scan_inputs(margin_shift=1.0)
    status, text = run_with(["scan", "--db", str(db), "--own", "--morale"], source, espn)
    assert status == 0
    with Store(db) as store:
        (old,) = store.totals_b_calls(SPREAD_RULE).values()
        (new,) = store.totals_b_calls(RULE).values()
    old["rule"], old["note"] = RULE, f"{old['note']}；没有算分的新闻"
    assert new == old
    assert "其中 0 场有新闻" in section_of(text)


def test_it_waits_for_news_that_is_not_scored_yet(tmp_path, monkeypatch):
    db = tmp_path / "nbapoly.sqlite"
    stub_player_model(monkeypatch)
    argv = ["scan", "--db", str(db), "--own", "--morale"]
    status, text = run_with(argv, *scan_inputs())  # no news was ever read
    assert status == 0 and "这次没记：新闻还没读全或没打完分" in section_of(text)
    read(db, scored=False)
    _, text = run_with(argv, *scan_inputs())
    assert "这次没记：新闻还没读全或没打完分" in section_of(text)
    with Store(db) as store:
        assert len(store.totals_b_calls(SPREAD_RULE)) == 1 and not store.totals_b_calls(RULE)
    later = NOW + timedelta(hours=1)
    read(db, ("hou", "coach_change", -1.5))
    run_with(argv, *scan_inputs(), now=later)
    with Store(db) as store:
        (new,) = store.totals_b_calls(RULE).values()
        assert new["taken_at"] == later.isoformat(timespec="seconds")
        assert pairs(store) == []  # recorded at different scans: nothing to compare


def test_trouble_with_it_leaves_the_rest_of_the_scan_alone(tmp_path, monkeypatch):
    db = tmp_path / "nbapoly.sqlite"
    stub_player_model(monkeypatch)
    read(db, ("hou", "coach_change", -1.5))

    def broken(*_, **__):
        raise ValueError("boom")

    monkeypatch.setattr(newsmargin, "make_calls", broken)
    status, text = run_with(["scan", "--db", str(db), "--own", "--morale"], *scan_inputs())
    assert status == 0 and "这次没记：ValueError: boom" in section_of(text)
    with Store(db) as store:
        assert len(store.totals_b_calls(SPREAD_RULE)) == 1 and not store.totals_b_calls(RULE)
        assert len(store.morale_calls(SCORER)) == 1
    status, text = run_with(["scan", "--own", "--morale"], *scan_inputs())
    assert status == 0 and "要带 --db" in section_of(text)


# -------------------------------------------------------------------- the check
FEBRUARY = datetime(2027, 2, 8, 23, 20, tzinfo=timezone.utc)
APRIL = datetime(2027, 4, 14, 22, 20, tzinfo=timezone.utc)


def recorded(db, share: float) -> None:
    """Made-up games with news in two of three: ``share`` of our model's gap to Polymarket.
    To the close Polymarket moves 0.4 of that gap (``records.fill``)."""
    with Store(db) as store:
        fill(store)
        for number, (game, row) in enumerate(sorted(store.totals_b_calls(SPREAD_RULE).items())):
            news = share * (row["model"] - row["polymarket"]) if number % 3 else 0.0
            call = SimpleNamespace(
                game=SimpleNamespace(slug=game),
                taken_at=datetime.fromisoformat(row["taken_at"]),
                start=datetime.fromisoformat(row["start"]),
                polymarket=row["polymarket"],
                model=row["model"] + news,
                move=row["move"] + news,
                b2b=0.0,
                note="",
                bet=None,
            )
            store.record_totals_b_call(call, RULE)


def test_the_check_is_the_slope_of_polymarkets_move_on_the_news(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    recorded(db, 0.4)
    with Store(db) as store:
        found = pairs(store)
        text = newsmargin.check_markdown(store, FEBRUARY)
    assert len(found) == 24 and sum(1 for p in found if p.news) == 16
    used = [p for p in found if p.row.close is not None]
    by_hand = clustered_slope(
        [p.news for p in used],
        [p.row.close - p.row.polymarket for p in used],
        [p.row.day for p in used],
    )
    assert (
        f"| {by_hand.games} | {by_hand.days} | {by_hand.slope:+.3f} ± {by_hand.error:.3f} |" in text
    )
    assert "24 场，其中 16 场有新闻" in text and "2027-04-14 才判" in text


def test_it_is_judged_once_after_the_season_on_enough_games(tmp_path, monkeypatch):
    db = tmp_path / "nbapoly.sqlite"
    recorded(db, 0.4)
    with Store(db) as store:
        assert "有新闻的不到 100 场，不判" in newsmargin.check_markdown(store, APRIL)
        monkeypatch.setattr(newsmargin, "MIN_NEWS_GAMES", 10)
        text = newsmargin.check_markdown(store, APRIL)
        (line,) = [row for row in text.splitlines() if row.startswith("| 收盘 −")]
        t = float(line.strip("|").split("|")[4])
        assert line.endswith(f"| {'达标' if t >= 2.33 else '不达标'} |")
        # Games after the regular season are not looked at.
        monkeypatch.setattr(newsmargin, "SEASON_END", date(2026, 12, 9))
        assert len(pairs(store)) == 6


def test_nothing_is_worked_out_before_the_news_test_is_judged(tmp_path, monkeypatch):
    db = tmp_path / "nbapoly.sqlite"
    recorded(db, 0.4)

    def peeked(*_, **__):
        raise AssertionError("the news was set against the lines too early")

    monkeypatch.setattr(newsmargin, "pairs", peeked)
    status, text = run_with(["own", "test", "--db", str(db)], now=FEBRUARY - timedelta(days=1))
    assert status == 0 and "2027-02-08 之前不算" in text
    with pytest.raises(AssertionError, match="too early"):
        run_with(["own", "test", "--db", str(db)], now=FEBRUARY)


def test_the_comparison_of_the_totals_stays_the_last_section(tmp_path, monkeypatch):
    # own-total-form.md registers its verdict as the last section of `own test`.
    db = tmp_path / "nbapoly.sqlite"
    recorded(db, 0.4)
    monkeypatch.setattr(recentform, "comparison_markdown", lambda store: "## last")
    _, text = run_with(["own", "test", "--db", str(db)], now=FEBRUARY - timedelta(days=1))
    assert "2027-02-08 之前不算" in text and text.rstrip().endswith("## last")


def test_a_database_without_the_rule_says_nothing_of_it(tmp_path):
    db = tmp_path / "nbapoly.sqlite"
    with Store(db) as store:
        fill(store, days=2)
        assert newsmargin.check_markdown(store, APRIL) is None
        assert newsmargin.results_markdown(store, timezone.utc) is None
    with sqlite3.connect(db) as raw:
        assert raw.execute("SELECT COUNT(*) FROM totals_b_calls").fetchone()[0] > 0
