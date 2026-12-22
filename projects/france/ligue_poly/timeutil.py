"""统一的"现在"（审计 P3-5 / WP-21）：程序内部一律用 UTC，不依赖机器的本地时区。

以前 Engine.fit、football_data.current_season、身价数据集的刷新判断等用的是本地时间（服务器 TZ=Asia/Shanghai、
用户电脑在中国）：本地日期比 UTC 早 8 小时跨日，拟合截止日、"当前赛季"、月度身价的最后一个月都会随机器时区变；
squad_value.download 还把本地墙钟当成 UTC 秒数，刷新判断偏 8 小时。现在都从这里取 UTC，报告里显示给人看的时间
再按 timezone_display 转换（display_now）。测试里替换 utc_now 就能模拟任意时刻（含跨日）。
"""
from __future__ import annotations

import time
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_today() -> date:
    return utc_now().date()


def epoch() -> float:
    """当前 UNIX 秒（与文件 mtime 同一基准）。"""
    return time.time()


def display_now(tz: str | None = "Asia/Shanghai") -> datetime:
    """报告上给人看的"生成于"时间：UTC 换算到 timezone_display（默认北京时间）。"""
    try:
        return utc_now().astimezone(ZoneInfo(tz or "UTC"))
    except Exception:  # noqa: BLE001 — 时区名写错时退回 UTC
        return utc_now()
