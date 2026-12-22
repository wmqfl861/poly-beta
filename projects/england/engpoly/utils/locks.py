"""进程锁：同一时间只允许一个交易任务（scan --bet / cancel / settle / live-check）或一个新闻任务。

POSIX（macOS、Linux）用 fcntl.flock：锁由内核管理，持锁进程退出（包括崩溃）时自动释放，
活着的进程不会被接管，也不存在“刚建文件还没写进程号”的竞争。锁文件本身不删除。

Windows 没有 flock，退回到文件锁：文件里写“进程号 随机令牌”，只有令牌相同的持有者才能释放；
内容为空或读不出时按文件年龄判断；超过过期时间才接管（长任务要定期调用 touch() 续期）。
"""
from __future__ import annotations

import logging
import os
import time
import uuid
from pathlib import Path

try:
    import fcntl  # POSIX
except ImportError:  # pragma: no cover - Windows
    fcntl = None  # type: ignore[assignment]

log = logging.getLogger(__name__)


class FileLock:
    def __init__(self, path: str | Path, stale_seconds: float = 600.0, wait_seconds: float = 0.0,
                 poll_seconds: float = 0.5):
        self.path = Path(path)
        self.stale_seconds = stale_seconds
        self.wait_seconds = wait_seconds
        self.poll_seconds = poll_seconds
        self.held = False
        self._fd: int | None = None
        self._token = f"{os.getpid()} {uuid.uuid4().hex}"

    # ------------------------------------------------------------ 公共接口
    def acquire(self) -> bool:
        if self.held:
            return True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.time() + max(self.wait_seconds, 0.0)
        while True:
            ok = self._try_flock() if fcntl is not None else self._try_file()
            if ok:
                self.held = True
                return True
            if time.time() >= deadline:
                return False
            time.sleep(self.poll_seconds)

    def release(self) -> None:
        if not self.held:
            return
        if fcntl is not None and self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None
        else:
            try:
                if self.path.read_text(encoding="utf-8").strip() == self._token:
                    self.path.unlink()
                else:
                    log.warning("锁已被其他进程接管，不删除：%s", self.path)
            except FileNotFoundError:
                pass
        self.held = False

    def describe_holder(self) -> str:
        """持锁进程号和持有时长，写进日志方便排查卡死的任务。"""
        try:
            text = self.path.read_text(encoding="utf-8").split()
            age = (time.time() - self.path.stat().st_mtime) / 60
        except OSError:
            return str(self.path)
        pid = text[0] if text else "?"
        return f"{self.path}，持锁进程 {pid}，已持有约 {age:.0f} 分钟"

    def touch(self) -> None:
        """长任务续期（只对 Windows 的文件锁有意义）。"""
        if self.held and fcntl is None:
            try:
                os.utime(self.path, None)
            except FileNotFoundError:
                pass

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()

    def __del__(self):  # 对象被回收时释放（flock 在关闭文件时本来也会释放）
        try:
            self.release()
        except Exception:
            pass

    # ------------------------------------------------------------ 实现
    def _try_flock(self) -> bool:
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return False
        os.ftruncate(fd, 0)
        os.write(fd, self._token.encode("utf-8"))
        self._fd = fd
        return True

    def _try_file(self) -> bool:
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                age = time.time() - self.path.stat().st_mtime
            except FileNotFoundError:
                return False
            if age <= self.stale_seconds:
                return False
            log.warning("接管过期的锁：%s", self.path)
            try:
                self.path.unlink()
            except FileNotFoundError:
                pass
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                return False
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(self._token)
        return True
