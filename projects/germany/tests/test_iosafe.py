"""F10：文件锁（两次扫描重叠不丢记录）、原子写（写到一半出错原文件不变）、滚动备份。"""
import threading
import time

import pandas as pd
import pytest

from blpoly import iosafe, paper, sim
from blpoly.model.markets import MarketSpec

NOW = pd.Timestamp("2026-12-18T12:00:00Z")
KO = NOW + pd.Timedelta(hours=24)


def _cand(token, team):
    return pd.DataFrame([{"league": "BL1", "home": team, "away": "B", "home_label": team, "away_label": "B", "kickoff_utc": KO,
                          "market": f"{team} 进球 小 1.5", "pm_type": "soccer_team_totals", "outcome": "Under", "token_id": token,
                          "spec": MarketSpec("team_over", 1.5, "home", True), "q_model": 0.5, "q_ref": 0.45, "gap_big": False,
                          "best_bid": 0.38, "best_ask": 0.40, "cost": 0.412, "ev": 0.21}])


def test_overlapping_paper_record_keeps_all_rows(tmp_path, monkeypatch):
    """审核复现 F10-①：两次扫描各自 load → 加一行 → 保存。加锁之前后写的覆盖先写的（只剩 2 行），现在应是 3 行。"""
    path = tmp_path / "experimental.csv"
    assert paper.record(_cand("t0", "Z"), NOW, path) == 1
    orig_load = paper.load

    def slow_load(p):  # 读完旧文件后停一下，让两个线程一定会重叠
        d = orig_load(p)
        time.sleep(0.3)
        return d

    monkeypatch.setattr(paper, "load", slow_load)
    errs = []

    def run(tok, team):
        try:
            paper.record(_cand(tok, team), NOW, path)
        except Exception as e:  # noqa: BLE001
            errs.append(e)

    ths = [threading.Thread(target=run, args=a) for a in (("tA", "A"), ("tB", "C"))]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert not errs
    assert sorted(orig_load(path)["token_id"]) == ["t0", "tA", "tB"]


def test_overlapping_sim_trade_keeps_all_rows(tmp_path, monkeypatch):
    cfg = sim.SimConfig()
    path = tmp_path / "sim.csv"
    c = lambda tok, team: _cand(tok, team).assign(hrs=6.0, kickoff_utc=str(NOW + pd.Timedelta(hours=6)),  # noqa: E731
                                                   _asks=[[(0.40, 1000.0)]], fee_rate=0.05, fee_exp=1.0)
    assert len(sim.trade(c("s0", "Z"), NOW, path, cfg)) == 1
    orig_load = sim.load

    def slow_load(p):
        d = orig_load(p)
        time.sleep(0.3)
        return d

    monkeypatch.setattr(sim, "load", slow_load)
    ths = [threading.Thread(target=sim.trade, args=(c(t, n), NOW, path, cfg)) for t, n in (("sA", "A"), ("sB", "C"))]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert sorted(orig_load(path)["token_id"]) == ["s0", "sA", "sB"]


def test_atomic_to_csv_failure_keeps_original(tmp_path, monkeypatch):
    path = tmp_path / "experimental.csv"
    paper.record(_cand("t0", "Z"), NOW, path)
    before = path.read_bytes()
    orig = pd.DataFrame.to_csv

    def broken(self, target, *a, **k):  # 写出一半就出错（磁盘满 / 被杀）
        with open(target, "w", encoding="utf-8") as f:
            f.write("recorded_at,hrs,lea")
        raise OSError("模拟：写到一半失败")

    monkeypatch.setattr(pd.DataFrame, "to_csv", broken)
    with pytest.raises(OSError):
        iosafe.atomic_to_csv(paper.load(path), path, index=False)
    monkeypatch.setattr(pd.DataFrame, "to_csv", orig)
    assert path.read_bytes() == before
    assert sorted(p.name for p in tmp_path.iterdir() if not p.is_dir()) == ["experimental.csv", "experimental.csv.lock"]


def test_atomic_write_text_replaces_and_leaves_no_temp(tmp_path):
    p = tmp_path / "r" / "x_report.md"
    iosafe.atomic_write_text(p, "一")
    iosafe.atomic_write_text(p, "二")
    assert p.read_text(encoding="utf-8") == "二"
    assert [f.name for f in p.parent.iterdir()] == ["x_report.md"]


def test_rolling_backup_gap_and_keep(tmp_path):
    p = tmp_path / "experimental.csv"
    assert iosafe.rolling_backup(p) is None          # 文件不存在：不备份
    p.write_text("a\n1\n", encoding="utf-8")
    t0 = pd.Timestamp("2026-12-14 10:00", tz="Asia/Shanghai")
    b1 = iosafe.rolling_backup(p, now=t0)
    assert b1 is not None and b1.name == "experimental.csv.20261214_1000" and b1.read_text() == "a\n1\n"
    assert iosafe.rolling_backup(p, now=t0 + pd.Timedelta(hours=5)) is None      # 距上一份不到 6 小时
    (tmp_path / "backup" / "experimental.csv.migrate_20261214_0900").write_text("x")  # 别的备份：不清理
    for h in (6, 12, 18, 24):
        assert iosafe.rolling_backup(p, keep=3, now=t0 + pd.Timedelta(hours=h)) is not None
    names = sorted(f.name for f in (tmp_path / "backup").iterdir())
    assert names == ["experimental.csv.20261214_2200", "experimental.csv.20261215_0400", "experimental.csv.20261215_1000",
                     "experimental.csv.migrate_20261214_0900"]


def test_save_makes_backup_before_overwrite(tmp_path):
    path = tmp_path / "experimental.csv"
    paper.record(_cand("t0", "Z"), NOW, path)          # 第一次写：没有旧文件，不备份
    assert not (tmp_path / "backup").exists()
    first = path.read_text(encoding="utf-8")
    paper.record(_cand("t1", "Y"), NOW, path)
    backups = list((tmp_path / "backup").iterdir())
    assert len(backups) == 1 and backups[0].read_text(encoding="utf-8") == first


def test_file_lock_timeout_and_reentrant(tmp_path):
    p = tmp_path / "f.csv"
    with iosafe.file_lock(p):
        with iosafe.file_lock(p):                       # 同一线程嵌套：不会自己卡死
            pass
    held, release = threading.Event(), threading.Event()

    def holder():
        with iosafe.file_lock(p):
            held.set()
            release.wait(5)

    t = threading.Thread(target=holder)
    t.start()
    held.wait(5)
    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        with iosafe.file_lock(p, timeout=0.3, poll=0.05):
            pass
    assert time.monotonic() - t0 < 2
    release.set()
    t.join()
    with iosafe.file_lock(p, timeout=1):               # 释放之后能拿到
        pass


def test_stale_temp_from_dead_process_is_cleaned(tmp_path):
    import subprocess
    import sys

    child = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
    dead = int(child.stdout.strip())
    p = tmp_path / "x.csv"
    stale = tmp_path / f".x.csv.tmp.{dead}.1"
    stale.write_text("half")
    other = tmp_path / ".y.csv.tmp.1.1"                   # 别的文件的临时文件：不动
    other.write_text("half")
    iosafe.atomic_write_text(p, "ok")
    assert p.read_text() == "ok" and not stale.exists() and other.exists()
