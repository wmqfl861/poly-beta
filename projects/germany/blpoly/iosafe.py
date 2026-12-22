"""文件读写的安全工具（审核方案 F10）：文件锁、原子写、滚动备份。

- file_lock：对 `<文件>.lock` 加排他锁（fcntl.flock），保护「load → 改 → 保存」整段；两次扫描重叠时后来的等前一个写完。
  只在读写的这几十毫秒里持有，不是「整次运行只许一个」的全局锁。同一线程里嵌套拿同一把锁不会自己卡死。
- atomic_write_text / atomic_to_csv：先写同目录的临时文件（名字带进程号和线程号），flush + fsync，再 os.replace。
  进程在写的过程中被杀，原文件保持原样；写失败时不留临时文件。
- rolling_backup：保存前把旧文件复制到同目录的 backup/<文件名>.<YYYYmmdd_HHMM>（北京时间），
  距上一份不到 min_gap_hours 小时就不复制；只留最近 keep 份（只清理这个命名格式的文件，别的备份不动）。
"""
from __future__ import annotations

import contextlib
import errno
import fcntl
import glob
import os
import re
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

BJ = "Asia/Shanghai"
STAMP = "%Y%m%d_%H%M"
_held = threading.local()


@contextlib.contextmanager
def file_lock(path, timeout: float = 60.0, poll: float = 0.2):
    """对 path + '.lock' 加排他锁（fcntl.flock）；拿不到就每 poll 秒重试，超时抛 TimeoutError。"""
    lock_path = Path(str(path) + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    key = str(lock_path.resolve())
    held = getattr(_held, "paths", None)
    if held is None:
        held = _held.paths = set()
    if key in held:  # 本线程已经拿着这把锁（嵌套调用）
        yield
        return
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as e:
                if e.errno not in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                    raise
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{timeout:.0f} 秒内拿不到文件锁：{lock_path}") from None
                time.sleep(poll)
        held.add(key)
        try:
            yield
        finally:
            held.discard(key)
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _tmp_path(p: Path) -> Path:
    # 以点开头、以 .tmp.* 结尾：`*_all_quotes.csv` 之类的通配符不会读到写了一半的临时文件
    _clean_stale(p)
    return p.with_name(f".{p.name}.tmp.{os.getpid()}.{threading.get_ident()}")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:  # 没有权限发信号：进程存在
        return True
    return True


def _clean_stale(p: Path) -> None:
    """进程被杀（SIGKILL / SIGTERM）时来不及删的临时文件：写同一个目标时顺手删掉（只删进程已经不在的）。"""
    pat = re.compile(rf"^\.{re.escape(p.name)}\.tmp\.(\d+)\.\d+$")
    with contextlib.suppress(OSError):
        for f in p.parent.glob(f".{glob.escape(p.name)}.tmp.*"):
            m = pat.match(f.name)
            if m and int(m.group(1)) != os.getpid() and not _alive(int(m.group(1))):
                with contextlib.suppress(OSError):
                    f.unlink()


def _fsync_dir(d: Path) -> None:
    with contextlib.suppress(OSError):
        fd = os.open(d, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _finish(tmp: Path, p: Path) -> None:
    fd = os.open(tmp, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, p)
    _fsync_dir(p.parent)


def atomic_write_text(path, text: str, encoding: str = "utf-8") -> None:
    """写到同目录的临时文件（名字带进程号），flush + fsync，再 os.replace。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(p)
    try:
        with open(tmp, "w", encoding=encoding) as f:
            f.write(text)
            f.flush()
        _finish(tmp, p)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def atomic_to_csv(df: pd.DataFrame, path, **kw) -> None:
    """DataFrame.to_csv 的原子版本（参数同 to_csv）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(p)
    try:
        df.to_csv(tmp, **kw)
        _finish(tmp, p)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def _backups(p: Path) -> list[tuple[str, Path]]:
    bdir = p.parent / "backup"
    if not bdir.exists():
        return []
    pat = re.compile(rf"^{re.escape(p.name)}\.(\d{{8}}_\d{{4}})$")
    return sorted((m.group(1), f) for f in bdir.iterdir() if (m := pat.match(f.name)))


def rolling_backup(path, keep: int = 40, min_gap_hours: float = 6.0, now: pd.Timestamp | None = None) -> Path | None:
    """path 存在、且 backup/ 目录里最新一份比 min_gap_hours 旧时，复制成 backup/<文件名>.<YYYYmmdd_HHMM>；只留最近 keep 份。
    返回新备份的路径（没有备份时返回 None）。"""
    p = Path(path)
    if not p.exists():
        return None
    now = pd.Timestamp.now(tz=BJ) if now is None else (now.tz_convert(BJ) if now.tzinfo else now.tz_localize(BJ))
    olds = _backups(p)
    if olds:
        last = pd.Timestamp(datetime.strptime(olds[-1][0], STAMP)).tz_localize(BJ)
        if pd.Timedelta(0) <= now - last < pd.Timedelta(hours=min_gap_hours):
            return None
    bdir = p.parent / "backup"
    bdir.mkdir(parents=True, exist_ok=True)
    dst = bdir / f"{p.name}.{now.strftime(STAMP)}"
    if dst.exists():
        return None
    tmp = _tmp_path(dst)
    try:
        shutil.copyfile(p, tmp)
        _finish(tmp, dst)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    allb = _backups(p)
    for _, f in allb[: max(0, len(allb) - keep)]:
        with contextlib.suppress(OSError):
            f.unlink()
    return dst
