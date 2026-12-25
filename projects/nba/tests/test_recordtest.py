from datetime import date, datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest
from test_cli import run_with, scan_inputs

from nbapoly import Store, recordtest


def test_the_slope_and_its_error_count_a_day_as_one():
    rng = np.random.default_rng(0)
    days = [date(2027, 1, 1) + timedelta(days=i // 6) for i in range(600)]
    x = rng.normal(0, 3, 600)
    shared = {d: rng.normal(0, 1) for d in set(days)}
    y = 0.2 * x + np.array([shared[d] for d in days]) + rng.normal(0, 1, 600)
    found = recordtest.clustered_slope(x, y, days)
    assert found.games == 600 and found.days == 100
    assert found.slope == pytest.approx(0.2, abs=0.05)
    assert 0.01 < found.error < 0.05
    assert found.t > recordtest.MIN_T
    assert recordtest.clustered_slope([1.0, 2.0], [1.0, 2.0], days[:2]) is None


def call(start, model, polymarket):
    return {"start": start.isoformat(), "taken_at": (start - timedelta(hours=20)).isoformat(),
            "model": model, "polymarket": polymarket}  # fmt: skip


def test_rows_keep_the_window_and_what_followed():
    inside = datetime(2027, 1, 5, 0, 30, tzinfo=timezone.utc)  # US day 2027-01-04
    outside = datetime(2027, 2, 8, 0, 30, tzinfo=timezone.utc)
    calls = {"a": call(inside, 5.0, 2.0), "b": call(outside, 0.0, 1.0)}
    rows = recordtest.rows_from(
        calls, lambda c: c["model"] - c["polymarket"], {"a": (3.0, "history", 10.0)}
    )
    (row,) = rows
    assert row.day == date(2027, 1, 4)
    assert (row.signal, row.polymarket, row.close, row.result) == (3.0, 2.0, 3.0, 10.0)


def test_paper_bets_are_worth_their_profit_per_dollar():
    start = datetime(2027, 1, 5, 0, 30, tzinfo=timezone.utc)
    settled = [
        SimpleNamespace(start=start, profit=10.0, bet=SimpleNamespace(stake=10.0)),
        SimpleNamespace(start=start + timedelta(days=1), profit=-10.0, bet=SimpleNamespace(stake=10.0)),
        SimpleNamespace(start=start + timedelta(days=2), profit=None, bet=SimpleNamespace(stake=10.0)),
    ]  # fmt: skip
    found = recordtest.paper_result(settled)
    assert (found.bets, found.settled, found.staked, found.profit) == (3, 2, 20.0, 0.0)
    assert found.per_dollar == 0.0 and found.error > 0


def test_the_players_test_runs_on_an_empty_archive(tmp_path):
    db = str(tmp_path / "scan.sqlite")
    Store(db).close()
    status, text = run_with(["players", "test", "--db", db], *scan_inputs())
    assert status == 0
    assert "主检验" in text and "数据不够" in text
    assert "有收盘的比赛不到 200 场" in text


def test_the_players_test_reckons_the_games_recorded_after_the_change_on_their_own(tmp_path):
    db = str(tmp_path / "scan.sqlite")
    Store(db).close()

    def record(store, game, start, play):
        store._db.execute(
            "INSERT INTO player_calls (game, taken_at, start, home, away, model, sd, home_win,"
            " polymarket, draftkings, b2b, through, players, play)"
            " VALUES (?, ?, ?, 'atl', 'bos', -6.5, 14.4, 0.32, -3.8, NULL, 0, '2026-12-06', '{}', ?)",
            (game, (start - timedelta(hours=30)).isoformat(), start.isoformat(), play),
        )
        store._db.commit()

    first = datetime(2026, 12, 9, 0, 0, tzinfo=timezone.utc)  # US day 2026-12-08
    with Store(db) as store:
        record(store, "before", first, None)
        record(store, "after", first + timedelta(days=1), "status-1")
    status, text = run_with(["players", "test", "--db", db], *scan_inputs())
    assert status == 0
    registered, later = text.split("## 附带：上场概率改了以后记下的比赛（不参与结论）")
    assert "扫描记录的比赛 2 场" in registered and "有收盘的比赛不到 200 场" in registered
    assert "扫描记录的比赛 1 场" in later and "有收盘的比赛不到" not in later

    with Store(db) as store:
        store._db.execute("DELETE FROM player_calls WHERE game = 'before'")
        store._db.commit()
    status, text = run_with(["players", "test", "--db", db], *scan_inputs())
    assert status == 0 and "附带：上场概率改了以后" not in text


def test_the_versions_comparison_runs_on_an_empty_archive(tmp_path):
    db = str(tmp_path / "scan.sqlite")
    Store(db).close()
    status, text = run_with(["players", "versions", "--db", db], *scan_inputs())
    assert status == 0
    assert text.startswith("# 球员模型并进之前的规则：事先登记的成对比较")
    assert "比赛日 2026-12-08 到 2027-02-06" in text
    assert text.count("不判（延后）") == 3


CHANGED = datetime(2026, 12, 10, 19, 49, 18, tzinfo=timezone.utc)
#: The first scan on PR 13's and PR 14's code, both merged after the 03:49:49 scan.
MERGED = datetime(2026, 12, 16, 5, 50, 4, tzinfo=timezone.utc)
#: The first scan on the code of poly-beta's PR 9, merged at 01:18:08.
DATED = datetime(2026, 12, 25, 1, 49, 34, tzinfo=timezone.utc)


def test_the_records_are_split_at_the_first_scan_that_used_each_change():
    (fix, rosters, history, dates) = recordtest.CHANGES
    assert fix.effective == CHANGED and fix.via == "提交 1cdbeb6"
    assert (rosters.via, history.via) == ("PR 13", "PR 14")
    assert rosters.effective == history.effective == MERGED  # both from the same scan
    assert "预计复出日期" in dates.name and dates.via == "poly-beta 的 PR 9"
    assert dates.effective == DATED
    before, between, rostered, since = recordtest.stretches()
    assert [(s.since, s.until) for s in (before, between, rostered, since)] == [
        (None, CHANGED),
        (CHANGED, MERGED),
        (MERGED, DATED),
        (DATED, None),
    ]
    # The 18:21 scan recorded the neutral-site game the old way; the 19:49 one used the fix.
    assert before.holds(datetime(2026, 12, 10, 18, 21, 27, tzinfo=timezone.utc))
    assert between.holds(CHANGED) and not before.holds(CHANGED)
    # The 03:49:49 scan recorded on the code before both merges; the 05:50:04 one used both.
    assert between.holds(datetime(2026, 12, 16, 3, 49, 49, tzinfo=timezone.utc))
    assert rostered.holds(MERGED) and not between.holds(MERGED)
    # The 23:49:43 scan was the last before the merge of 12-25; the 01:49:34 one used it.
    assert rostered.holds(datetime(2026, 12, 24, 23, 49, 43, tzinfo=timezone.utc))
    assert since.holds(DATED) and not rostered.holds(DATED)
    assert (before.title, between.title, rostered.title, since.title) == (
        "2026-12-10 19:49 UTC 之前记下的",
        "2026-12-10 19:49 UTC 起、2026-12-16 05:50 UTC 之前记下的",
        "2026-12-16 05:50 UTC 起、2026-12-25 01:49 UTC 之前记下的",
        "2026-12-25 01:49 UTC 起记下的",
    )
    text = "\n".join(recordtest.split_intro())
    assert "起用时间待补" not in text and "不参与结论" in text
    assert text.count("2026-12-16 05:50 UTC 那次扫描起用") == 2
    assert text.count("2026-12-25 01:49 UTC 那次扫描起用") == 1
    # A change whose first scan is not known splits nothing.
    pending = [recordtest.CHANGES[0]] + [
        recordtest.Change(c.name, c.written, c.via, None) for c in recordtest.CHANGES[1:]
    ]
    assert [(s.since, s.until) for s in recordtest.stretches(pending)] == [
        (None, CHANGED),
        (CHANGED, None),
    ]
    assert "\n".join(recordtest.split_intro(pending)).count("起用时间待补") == 3


def synthetic_archive(tmp_path) -> str:
    """Made-up records of 24 games, 9 recorded before the neutral-site fix and 15 after."""
    from records import fill

    db = str(tmp_path / "scan.sqlite")
    with Store(db) as store:
        fill(store, unplayed=2)
    return db


def test_the_players_test_reports_its_numbers_again_for_each_stretch(tmp_path):
    db = synthetic_archive(tmp_path)
    status, text = run_with(["players", "test", "--db", db], *scan_inputs())
    assert status == 0
    registered, split = text.split("\n\n" + recordtest.SPLIT_HEADING + "\n")
    # Before it, the registered test and the games after the chance of playing changed,
    # as they were.
    assert registered.startswith("# 球员模型：事先登记的检验")
    assert "## 附带：上场概率改了以后记下的比赛（不参与结论）" in registered
    assert "扫描记录的比赛 24 场" in registered
    before, between, *later = split.split("\n### ")[1:]
    assert before.startswith("2026-12-10 19:49 UTC 之前记下的")
    assert "扫描记录的比赛 9 场" in before and "这 9 场里有 2 场是上场概率改动之前记下的" in before
    assert between.startswith("2026-12-10 19:49 UTC 起、2026-12-16 05:50 UTC 之前记下的")
    assert "扫描记录的比赛 15 场" in between and "上场概率改动之前" not in between
    # The made-up records all come before the first scan on PR 13's and PR 14's code.
    rostered, since = later
    assert rostered.startswith("2026-12-16 05:50 UTC 起、2026-12-25 01:49 UTC 之前记下的")
    assert since.startswith("2026-12-25 01:49 UTC 起记下的")
    assert all("这段时间没有记录的比赛。" in part for part in later)
    # The same numbers as the registered test's, on the stretch's records; no verdicts.
    with Store(db) as store:
        calls = store.player_calls()
        found = recordtest.outcomes(store, list(calls))
    rows = recordtest.rows_from(calls, lambda c: float(c["model"]) - float(c["polymarket"]), found)
    moved = recordtest.movement([row for row in rows if CHANGED <= row.taken_at < MERGED])
    (line,) = [line for line in between.splitlines() if line.startswith("| 主检验的量")]
    assert line.endswith(
        f"| {moved.games} | {moved.days} | {moved.slope:+.3f} ± {moved.error:.3f} | {moved.t:+.2f} |"
    )
    assert "达标" not in split and "要 ≥" not in split
    assert split.count("模拟盘（模型和 Polymarket 差 3 分以上就跟模型，按卖价）") == 2


def test_the_players_test_of_an_empty_archive_has_no_record_in_any_stretch(tmp_path):
    db = str(tmp_path / "scan.sqlite")
    Store(db).close()
    status, text = run_with(["players", "test", "--db", db], *scan_inputs())
    assert status == 0
    split = text.split(recordtest.SPLIT_HEADING)[1]
    assert split.count("这段时间没有记录的比赛。") == 4
