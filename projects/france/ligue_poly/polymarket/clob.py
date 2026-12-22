"""Polymarket CLOB 公共行情：订单簿（无需 key）。

REST：GET /book?token_id=…；POST /books（一次最多 500 个）。
返回的 bids 按价格升序、asks 按价格降序，最优价在最后一档——这里统一重排为"最优在前"。
"""
from __future__ import annotations

import logging

import requests

log = logging.getLogger(__name__)


def _levels(raw) -> list[tuple[float, float]]:
    out = []
    for lv in raw or []:
        try:
            p, s = float(lv["price"]), float(lv["size"])
        except (KeyError, TypeError, ValueError):
            continue
        if s > 0 and 0 < p < 1:
            out.append((p, s))
    return out


def normalize_book(raw: dict) -> dict:
    bids = sorted(_levels(raw.get("bids")), key=lambda x: -x[0])
    asks = sorted(_levels(raw.get("asks")), key=lambda x: x[0])
    return {
        "asset_id": str(raw.get("asset_id", "")),
        "bids": bids,
        "asks": asks,
        "best_bid": bids[0][0] if bids else None,
        "best_ask": asks[0][0] if asks else None,
        "tick_size": float(raw["tick_size"]) if raw.get("tick_size") else None,
        "min_order_size": float(raw["min_order_size"]) if raw.get("min_order_size") else None,
        "hash": raw.get("hash"),
    }


class ClobPublic:
    def __init__(self, base_url: str = "https://clob.polymarket.com", timeout: int = 20, session=None):
        self.base = base_url.rstrip("/")
        self.timeout = timeout
        self.s = session or requests.Session()

    def book(self, token_id: str) -> dict:
        r = self.s.get(f"{self.base}/book", params={"token_id": token_id}, timeout=self.timeout)
        r.raise_for_status()
        return normalize_book(r.json())

    def books(self, token_ids: list[str]) -> dict[str, dict]:
        out: dict[str, dict] = {}
        ids = [t for t in dict.fromkeys(token_ids) if t]
        for k in range(0, len(ids), 500):
            chunk = ids[k:k + 500]
            try:
                r = self.s.post(f"{self.base}/books", json=[{"token_id": t} for t in chunk], timeout=self.timeout)
                r.raise_for_status()
                for raw in r.json() or []:
                    b = normalize_book(raw)
                    out[b["asset_id"]] = b
            except requests.RequestException as e:
                log.warning("batch /books failed (%s); falling back to single requests", e)
                for t in chunk:
                    try:
                        out[t] = self.book(t)
                    except requests.RequestException as e2:
                        log.warning("book %s failed: %s", t, e2)
        return out
