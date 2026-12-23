from __future__ import annotations

import market as M
import pytest
from polysoccer import __main__ as cli
from polysoccer import study as T
from polysoccer.contracts import LEAGUES


def run(capsys, *argv, market, hours):
    code = cli.main(list(argv), market, M.before(hours))
    shown = capsys.readouterr()
    return code, shown.out, shown.err


def test_scan_settle_report(tmp_path, capsys):
    market = M.Market()
    market.shift = {"btts": -0.12}
    db = ["--db", str(tmp_path / "new" / "soccer.sqlite"), "--leagues", "es2"]
    code, out, _ = run(capsys, *db, "scan", market=market, hours=20)
    assert code == 0 and "1 场在 36 小时内开球，1 场定了价" in out and "吃单 西乙 RCD Mallorca – Burgos CF" in out
    market.paid = {i.yes: 1.0 for i in M.LISTINGS.values()}
    code, out, _ = run(capsys, *db, "settle", market=market, hours=-3)
    assert code == 0 and "结清注单 1 笔" in out
    code, out, _ = run(capsys, *db, "report", market=market, hours=-3)
    assert code == 0 and "| 吃单 | 1 | 0 | 0 | 1 | 1 |" in out


def test_trouble_shows_in_the_exit_code(tmp_path, capsys):
    market = M.Market()
    db = ["--db", str(tmp_path / "s.sqlite")]
    market.broken = {"books"}
    code, _, err = run(capsys, *db, "--leagues", "es2", "scan", market=market, hours=20)
    assert code == 2 and "什么都没记" in err
    market.broken = {"events 12"}
    code, _, err = run(capsys, *db, "--leagues", "es2,epl", "scan", market=market, hours=20)
    assert code == 1 and "英超" in err


def test_the_command_dates_a_scan_by_when_the_books_were_in(tmp_path, monkeypatch):
    from polysoccer.store import Store, stamp

    class Clock:
        times = [M.before(20), M.before(19.9)]

        @classmethod
        def now(cls, _zone):
            return cls.times.pop(0)

    monkeypatch.setattr(cli, "datetime", Clock)
    path = tmp_path / "s.sqlite"
    assert cli.main(["--db", str(path), "--leagues", "es2", "scan"], M.Market()) == 0
    kept = Store(path)
    assert [r["at"] for r in kept.rows("SELECT at FROM scans")] == [stamp(M.before(19.9))]
    kept.close()


def test_reading_a_record_that_is_not_there(tmp_path, capsys):
    path = tmp_path / "typo.sqlite"
    code, _, err = run(capsys, "--db", str(path), "report", market=M.Market(), hours=1)
    assert code == 2 and "typo.sqlite" in err and not path.exists()


def test_leagues_are_checked(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--leagues", "nba", "scan"], M.Market(), M.before(1))
    assert "epl" in capsys.readouterr().err
    assert len(LEAGUES) == 10


def test_study_measures_finished_matches(tmp_path, capsys, monkeypatch):
    """Both teams to score starts six cents off and comes half way back by kickoff."""
    market = M.Market(M.events(ended=True))
    points = [int(M.before(h).timestamp()) for h in (24.5, 12.5, 6.5, 0.3)]
    for name, item in M.LISTINGS.items():
        true = market.true[item.yes]
        off = -0.06 if name.startswith(("btts", "team-total")) else 0.0
        market.history[item.yes] = list(zip(points, (true + off, true + off, true + off, true + off / 2), strict=True))
    result = T.study(market, tmp_path, M.before(-24), leagues=["es2"])
    assert result.matches == 1 and {r["hours"] for r in result.rows} == set(T.HORIZONS)
    rows = [r for r in result.rows if r["family"] == "btts"]
    assert all(r["fair"] - r["mid"] == pytest.approx(0.06, abs=0.01) for r in rows)
    assert all(r["close"] - r["mid"] == pytest.approx(0.03) for r in rows)
    assert all(r["later"] == pytest.approx(r["mid"]) for r in rows)
    assert not any(r["family"] == "score" for r in result.rows)
    asked = len([a for a in market.asked if a[0] == "prices"])
    T.study(market, tmp_path, M.before(-24), leagues=["es2"])
    assert len([a for a in market.asked if a[0] == "prices"]) == asked  # kept on disk
    monkeypatch.setattr(cli, "DATA", tmp_path)
    assert cli.main(["--leagues", "es2", "study"], market, M.before(-24)) == 0
    assert "开球前 24 小时" in capsys.readouterr().out


def test_study_skips_old_prices_and_matches_out_of_range(tmp_path):
    market = M.Market(M.events(ended=True))
    long_ago = int(M.before(29).timestamp())
    market.history = {i.yes: [(long_ago, market.true[i.yes])] for i in M.LISTINGS.values()}
    result = T.study(market, tmp_path, M.before(-24), leagues=["es2"])
    assert {r["hours"] for r in result.rows} == {24} and result.skipped["6 小时前主盘价格不全"] == 1
    assert T.study(market, tmp_path, M.before(-24 * 90), leagues=["es2"]).matches == 0
