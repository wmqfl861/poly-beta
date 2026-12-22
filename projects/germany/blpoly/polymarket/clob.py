"""Polymarket CLOB 公共行情：订单簿、批量订单簿、历史价格（无需认证）。"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
import requests

CLOB_BASE = "https://clob.polymarket.com"


@dataclass
class Book:
    token_id: str
    bids: list[tuple[float, float]] = field(default_factory=list)  # 价格从高到低
    asks: list[tuple[float, float]] = field(default_factory=list)  # 价格从低到高
    tick_size: float = 0.01
    min_order_size: float = 5.0
    neg_risk: bool = False

    @property
    def best_bid(self) -> float | None:
        return self.bids[0][0] if self.bids else None

    @property
    def best_ask(self) -> float | None:
        return self.asks[0][0] if self.asks else None

    @property
    def mid(self) -> float | None:
        if self.best_bid is None or self.best_ask is None:
            return None
        return 0.5 * (self.best_bid + self.best_ask)

    def ask_depth_usd(self, max_price: float | None = None) -> float:
        return sum(p * s for p, s in self.asks if max_price is None or p <= max_price + 1e-12)


def parse_book(d: dict, token_id: str | None = None) -> Book:
    bids = sorted(((float(x["price"]), float(x["size"])) for x in d.get("bids", [])), key=lambda t: -t[0])
    asks = sorted(((float(x["price"]), float(x["size"])) for x in d.get("asks", [])), key=lambda t: t[0])
    return Book(
        token_id=str(token_id or d.get("asset_id", "")),
        bids=bids,
        asks=asks,
        tick_size=float(d.get("tick_size") or 0.01),
        min_order_size=float(d.get("min_order_size") or 5.0),
        neg_risk=bool(d.get("neg_risk", False)),
    )


class BookMap(dict):
    """books() 的返回值：token → Book 的字典（和以前一样用），另带 failed_chunks（整批没取到的分片数）、
    failed_tokens（没取到订单簿的 token）。取不到的结果之后会退回 Gamma 摘要报价（没有挂单量），见 pipeline._quote。"""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.failed_chunks = 0
        self.failed_tokens: list[str] = []


class ClobPublic:
    def __init__(self, base: str = CLOB_BASE, session: requests.Session | None = None, timeout: float = 15.0,
                 retries: int = 1, backoff: float = 1.5):
        self.base = base.rstrip("/")
        self.s = session or requests.Session()
        self.timeout = timeout
        self.retries, self.backoff = retries, backoff

    def book(self, token_id: str) -> Book:
        from ..httputil import get_json

        d = get_json(self.s, f"{self.base}/book", params={"token_id": token_id}, timeout=self.timeout,
                     retries=self.retries, backoff=self.backoff)
        return parse_book(d, token_id)

    def books(self, token_ids: list[str], chunk: int = 50) -> BookMap:
        """批量取订单簿（F14）：每个分片独立处理——批量接口出错（429 / 5xx / 断线）先重试一次；返回了错误状态码就逐个取，
        逐个取连续失败 3 次就放弃这个分片剩下的；断线 / 超时重试后仍失败就跳过这个分片。返回已取到的部分，
        不再因为一个分片出错整次调用失败（以前那样会让这个联赛所有订单簿都没了）。"""
        from ..httputil import HTTPError, request_json

        out = BookMap()
        down = 0                              # 连续几个分片断线 / 超时
        for i in range(0, len(token_ids), chunk):
            part = list(token_ids[i: i + chunk])
            if down >= 2:                     # 连续两个分片都断线 / 超时：服务多半挂了，剩下的不再等
                out.failed_chunks += 1
                out.failed_tokens += part
                continue
            try:
                data = request_json(self.s, "POST", f"{self.base}/books", json_body=[{"token_id": t} for t in part],
                                    timeout=self.timeout, retries=self.retries, backoff=self.backoff)
                down = 0
            except HTTPError as e:
                if e.status is None:          # 断线 / 超时：重试后仍失败，这个分片跳过（逐个取多半也取不到，只会更慢）
                    down += 1
                    out.failed_chunks += 1
                    out.failed_tokens += part
                    continue
                down = 0
                data = None                   # 返回了错误状态码：批量接口不可用，逐个取
            if isinstance(data, list):
                for d in data:
                    b = parse_book(d)
                    out[b.token_id] = b
                out.failed_tokens += [t for t in part if t not in out]
                continue
            fails = 0
            for j, t in enumerate(part):
                if fails >= 3:
                    out.failed_tokens += part[j:]
                    break
                try:
                    out[t] = self.book(t)
                    fails = 0
                except Exception:  # noqa: BLE001 — 单个取不到就跳过
                    fails += 1
                    out.failed_tokens.append(t)
            if not any(t in out for t in part):
                out.failed_chunks += 1
        return out

    def price_history(self, token_id: str, start_ts: int | None = None, end_ts: int | None = None,
                      interval: str | None = None, fidelity: int = 60) -> pd.DataFrame:
        """历史成交价时间序列（用于回放 Polymarket 收盘价、计算 CLV）。"""
        params: dict = {"market": token_id, "fidelity": fidelity}
        if start_ts:
            params["startTs"] = start_ts
        if end_ts:
            params["endTs"] = end_ts
        if interval:
            params["interval"] = interval
        r = self.s.get(f"{self.base}/prices-history", params=params, timeout=self.timeout)
        r.raise_for_status()
        hist = r.json().get("history", [])
        df = pd.DataFrame(hist)
        if not df.empty:
            df["time"] = pd.to_datetime(df["t"], unit="s", utc=True)
            df = df.rename(columns={"p": "price"})[["time", "price"]]
        return df
