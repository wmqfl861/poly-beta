"""日志（审计 P3-2）：除 stderr 外，同时写 data/logs/ligue_poly_YYYYMMDD.log（UTC 日期，INFO 级，每行带 run_id）。

-v 只控制 stderr（INFO；不加时只显示 WARNING 以上），文件总是 INFO。run_id：扫描开始时设为本次扫描的编号
（与 last_scan.json、报告、数据库的 run_id 相同），扫描之外是"命令:进程号"。
"""
from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

_RUN = {"id": "-"}
FILE_FMT = "%(asctime)sZ %(levelname)s [%(run_id)s] %(name)s: %(message)s"  # 文件里的时间是 UTC（与文件名的日期一致）
STDERR_FMT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def set_run_id(run_id: str) -> str:
    """设当前 run_id（日志每行带上）；返回之前的值，便于恢复。"""
    old, _RUN["id"] = _RUN["id"], str(run_id)
    return old


class RunIdFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        record.run_id = _RUN["id"]
        return True


def log_path(data_dir: str | Path, now: datetime | None = None) -> Path:
    day = (now or datetime.now(timezone.utc)).strftime("%Y%m%d")
    return Path(data_dir) / "logs" / f"ligue_poly_{day}.log"


def setup_logging(verbose: bool = False, data_dir: str | Path | None = None, tag: str = "cli") -> Path | None:
    """根 logger 设为 INFO；stderr 按 -v（INFO / WARNING）；data_dir 给了就再加一个按日文件（追加写、UTF-8）。
    返回日志文件路径（没有文件时 None）。重复调用不会重复加 handler。"""
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    set_run_id(f"{tag}:{os.getpid()}")
    if not any(getattr(h, "_ligue_poly", None) == "stderr" for h in root.handlers):
        sh = logging.StreamHandler()
        sh._ligue_poly = "stderr"  # type: ignore[attr-defined]
        sh.setFormatter(logging.Formatter(STDERR_FMT))
        root.addHandler(sh)
    for h in root.handlers:
        if getattr(h, "_ligue_poly", None) == "stderr":
            h.setLevel(logging.INFO if verbose else logging.WARNING)
    if data_dir is None:
        return None
    path = log_path(data_dir)
    if any(getattr(h, "_ligue_poly", None) == str(path) for h in root.handlers):
        return path
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(path, encoding="utf-8", delay=True)
    except OSError as e:
        logging.getLogger(__name__).warning("日志文件不可写（只写 stderr）：%s", e)
        return None
    fh._ligue_poly = str(path)  # type: ignore[attr-defined]
    fh.setLevel(logging.INFO)
    ff = logging.Formatter(FILE_FMT)
    ff.converter = time.gmtime  # 服务器时区是 Asia/Shanghai：文件统一写 UTC
    fh.setFormatter(ff)
    fh.addFilter(RunIdFilter())
    root.addHandler(fh)
    # 第三方库的 INFO（urllib3 连接池等）不进文件
    for name in ("urllib3", "requests", "matplotlib"):
        logging.getLogger(name).setLevel(logging.WARNING)
    return path
