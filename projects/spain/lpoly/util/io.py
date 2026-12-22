"""文件原子写入（P3-4）：先写同目录的临时文件再 os.replace，写到一半被打断时旧文件不受影响。"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Callable


def atomic_write(path: str | os.PathLike, write: Callable[[str], None]) -> Path:
    """write(tmp_path) 把内容写进临时文件；成功后整体替换 path。失败时删掉临时文件、保留旧文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    try:
        write(tmp)
        # mkstemp 建的文件是 0600：改成和原文件一样（没有原文件时按 umask，通常 0644），别让别的程序读不了
        try:
            mode = path.stat().st_mode & 0o777
        except FileNotFoundError:
            um = os.umask(0)
            os.umask(um)
            mode = 0o666 & ~um
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def atomic_write_bytes(path: str | os.PathLike, data: bytes) -> Path:
    def w(tmp: str) -> None:
        with open(tmp, "wb") as f:
            f.write(data)
    return atomic_write(path, w)


def atomic_write_text(path: str | os.PathLike, text: str, encoding: str = "utf-8") -> Path:
    return atomic_write_bytes(path, text.encode(encoding))


def atomic_to_pickle(df, path: str | os.PathLike) -> Path:
    """pandas 对象原子写 pickle。"""
    return atomic_write(path, lambda tmp: df.to_pickle(tmp))
