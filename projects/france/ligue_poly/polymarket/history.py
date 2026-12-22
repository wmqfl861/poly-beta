"""Polymarket 分钟级价格历史（公开只读接口 data-api.polymarket.com/v2/prices-history，免 key）。

用途只有一个：给前向账本（research/ledger.py）归档每个份额开球前的价格，算收盘中间价（CLV）与挂单成交代理。
- 返回 {"data": [{"timestamp", "price", "resolution_seconds"}], "pagination": {...}}；新市场是 1 分钟一个点，
  老市场（2026-04 实测）只剩几个日点，所以要在赛后 1–2 天内归档；旧的 clob.polymarket.com/prices-history 已下线（410）。
- 限速：默认每秒最多 3 个请求；任何失败都只抛给调用方（账本会退回"开球前最后一次扫描的中间价"，不影响结算）。
- 只读：不登录、不下单、不碰私钥。
"""
from __future__ import annotations

import logging
import time

import requests

log = logging.getLogger(__name__)

BASE_URL = "https://data-api.polymarket.com"
USER_AGENT = "Mozilla/5.0 (compatible; ligue-poly/1.0; personal research)"
MAX_POINTS = 10000  # 接口单页上限：1 分钟分辨率约 6.9 天


class PriceHistory:
    def __init__(self, base_url: str = BASE_URL, session=None, timeout: int = 20, max_rps: float = 3.0):
        self.base = base_url.rstrip("/")
        self.s = session or requests.Session()
        if hasattr(self.s, "headers"):
            self.s.headers.setdefault("User-Agent", USER_AGENT)
        self.timeout = timeout
        self.min_interval = 1.0 / max(float(max_rps), 0.1)
        self._last = 0.0
        self.calls = 0

    def _wait(self) -> None:
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()

    def prices(self, token_id: str, start_ts: int, end_ts: int) -> list[tuple[int, float]]:
        """[start_ts, end_ts]（UNIX 秒）内的 (时间, 价格)，按时间排序。窗口最长约 6.9 天（超出时截掉前面）。"""
        start_ts = max(int(start_ts), int(end_ts) - 60 * (MAX_POINTS - 10))
        self._wait()
        self.calls += 1
        r = self.s.get(f"{self.base}/v2/prices-history",
                       params={"token_id": str(token_id), "start": int(start_ts), "end": int(end_ts)},
                       timeout=self.timeout)
        r.raise_for_status()
        j = r.json()
        rows = j.get("data") if isinstance(j, dict) else j
        if isinstance(j, dict) and (j.get("pagination") or {}).get("has_more"):
            log.warning("价格历史 %s… 超过一页（只取第一页）", str(token_id)[:12])
        out = []
        for x in rows or []:
            try:
                out.append((int(x.get("timestamp", x.get("t"))), float(x.get("price", x.get("p")))))
            except (TypeError, ValueError, AttributeError):
                continue
        return sorted(out)


def change_points(points: list[tuple[int, float]], keep_after: int | None = None) -> list[tuple[int, float]]:
    """只保留价格变化的点（阶梯函数无损压缩：分钟价大多数时候不动），外加第一个点与最后一个点；
    keep_after：该时间之后的点全部保留（例如开球前最后几分钟）。"""
    out = []
    last = None
    for i, (t, p) in enumerate(points):
        if i == 0 or i == len(points) - 1 or p != last or (keep_after is not None and t >= keep_after):
            out.append((t, p))
        last = p
    return out
