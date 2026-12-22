"""日志脱敏（审核方案 F4 第二道保险）：任何写进日志、报告、终端的文本里都不能出现 key。

第一道保险在各个数据源自己：请求失败时异常文本里不带 URL（见 blpoly/data/odds_api.py）。
这里再兜一层：
- redact(text)：把当前环境变量里各个 key 的值换成 ***，再把形如 apiKey=…、token=… 的查询串参数值换成 ***。
- install_redaction()：入口脚本在 logging.basicConfig 之后调用。给根 logger 的每个 handler 加过滤器、
  给之后创建的每条日志记录做脱敏（之后才加的 handler 也覆盖到），未捕获异常（主线程和子线程）输出前也脱敏。
  重复调用不会重复安装。
"""
from __future__ import annotations

import logging
import os
import re
import sys
import threading
import traceback

SECRET_ENV = ("ODDS_API_KEY", "ZHIPU_API_KEY", "API_FOOTBALL_KEY", "FOOTBALL_DATA_ORG_KEY", "GROQ_API_KEY", "GEMINI_API_KEY",
              "OPENROUTER_API_KEY", "SILICONFLOW_API_KEY", "POLY_PRIVATE_KEY", "POLY_FUNDER")
_KV = re.compile(r"(?i)\b(api_?key|apikey|token|secret|key)=([^&\s\"']+)")
_BEARER = re.compile(r"(?i)\b(bearer)\s+[A-Za-z0-9._~+/=-]{8,}")


def redact(text) -> str:
    text = str(text)
    for name in SECRET_ENV:
        v = os.getenv(name)
        if v and len(v) >= 6:
            text = text.replace(v, "***")
    text = _KV.sub(r"\1=***", text)
    return _BEARER.sub(r"\1 ***", text)


class RedactFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if not getattr(record, "_redacted", False):
            _redact_record(record)
        return True


def _redact_record(record: logging.LogRecord) -> None:
    try:
        msg = record.getMessage()
    except Exception:  # noqa: BLE001 — 格式化失败时保留原样交给 logging 自己报错
        return
    record.msg, record.args = redact(msg), ()
    if record.exc_info:
        record.exc_text = redact(logging.Formatter().formatException(record.exc_info))
        record.exc_info = None
    elif record.exc_text:
        record.exc_text = redact(record.exc_text)
    if record.stack_info:
        record.stack_info = redact(record.stack_info)
    record._redacted = True


_installed = {"factory": False}


def install_redaction() -> None:
    root = logging.getLogger()
    for h in root.handlers:
        if not any(isinstance(f, RedactFilter) for f in h.filters):
            h.addFilter(RedactFilter())
    if not _installed["factory"]:
        old_factory = logging.getLogRecordFactory()

        def factory(*a, **k):
            rec = old_factory(*a, **k)
            _redact_record(rec)
            return rec

        logging.setLogRecordFactory(factory)
        _installed["factory"] = True

        def hook(t, v, tb):
            sys.stderr.write(redact("".join(traceback.format_exception(t, v, tb))))

        sys.excepthook = hook

        def thook(args):
            if args.exc_type is SystemExit:
                return
            name = args.thread.name if args.thread is not None else "?"
            sys.stderr.write(f"线程 {name} 未捕获异常：\n"
                             + redact("".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))))

        threading.excepthook = thook
