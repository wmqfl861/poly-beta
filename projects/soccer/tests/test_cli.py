from __future__ import annotations

import market as M
import pytest
from polysoccer import __main__ as cli
from polysoccer.contracts import LEAGUES


def run(capsys, *argv, market, hours):
    code = cli.main(list(argv), market, M.before(hours))
    shown = capsys.readouterr()
    return code, shown.out, shown.err


def test_scan_settle_report(tmp_path, capsys):
    market = M.Market(half=0.005)
    market.half = {"first-to-score-home": 0.03}
    market.shift = {"first-to-score-home": -0.03}
    db = ["--db", str(tmp_path / "new" / "soccer.sqlite"), "--leagues", "es2"]
    code, out, _ = run(capsys, *db, "scan", market=market, hours=20)
    assert code == 0 and "1 场在 36 小时内开球，1 场定了价" in out and "吃单 0 笔，挂单 1 笔" in out and "西乙 RCD Mallorca – Burgos CF" in out
    sold = {"time": int(M.before(15).timestamp()), "token": M.LISTINGS["first-to-score-home"].yes, "side": "SELL"}
    market.done[M.LISTINGS["first-to-score-home"].condition] = [{**sold, "price": 0.4, "size": 999}]
    market.paid = {i.yes: 1.0 for i in M.LISTINGS.values()}
    code, out, _ = run(capsys, *db, "settle", market=market, hours=-3)
    assert code == 0 and "结清注单 1 笔" in out
    code, out, _ = run(capsys, *db, "report", market=market, hours=-3)
    assert code == 0 and "| 挂单 | 1 | 0 | 0 | 1 | 1 |" in out and "| 吃单 | 0 |" in out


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
