"""Polymarket CLOB（订单簿、最优价，只读无需 key）与 Data API（历史价格、成交记录，用于 CLV 和挂单成交判断）。"""
from __future__ import annotations

import logging

from ..util.http import Http, HttpError

log = logging.getLogger(__name__)


def parse_book(b: dict) -> dict:
    def levels(xs):
        out = []
        for x in xs or []:
            try:
                out.append((float(x["price"]), float(x["size"])))
            except (KeyError, TypeError, ValueError):
                continue
        return out
    asks = sorted(levels(b.get("asks")), key=lambda t: t[0])
    bids = sorted(levels(b.get("bids")), key=lambda t: -t[0])
    return {"asks": asks, "bids": bids,
            "tick": float(b.get("tick_size") or 0.01), "min_size": float(b.get("min_order_size") or 5),
            "neg_risk": b.get("neg_risk"), "last": b.get("last_trade_price")}


class Clob:
    def __init__(self, http: Http, base: str = "https://clob.polymarket.com",
                 data_base: str = "https://data-api.polymarket.com"):
        self.http = http
        self.base = base.rstrip("/")
        self.data_base = data_base.rstrip("/")
        self._trades_cache: dict[tuple, list] = {}

    def books(self, token_ids: list[str]) -> dict[str, dict]:
        out: dict[str, dict] = {}
        ids = list(dict.fromkeys(t for t in token_ids if t))
        for i in range(0, len(ids), 100):
            chunk = ids[i:i + 100]
            try:
                data = self.http.post_json(f"{self.base}/books", [{"token_id": t} for t in chunk])
                for b in data or []:
                    tid = str(b.get("asset_id") or b.get("token_id") or "")
                    if tid:
                        out[tid] = parse_book(b)
            except HttpError as e:
                log.info("批量订单簿失败，逐个获取：%s", e)
                for t in chunk:
                    try:
                        out[t] = parse_book(self.http.get_json(f"{self.base}/book", params={"token_id": t}))
                    except HttpError:
                        continue
        return out

    def _v2_history(self, token_id: str, start_ts: int, end_ts: int, bucket_seconds: int = 300,
                    ttl: float | None = 600) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
        """data-api v2 prices-history：返回 (5 分钟一档的中间价, 窗口末尾附带的“当前价”点)。
        has_more 为真时继续翻页。接口失败抛 HttpError。"""
        url = f"{self.data_base}/v2/prices-history"
        params = {"token_id": token_id, "start": start_ts, "end": end_ts, "bucket_seconds": bucket_seconds}
        pts: list[tuple[int, float]] = []
        tail: list[tuple[int, float]] = []
        legacy = False
        for _ in range(20):
            data = self.http.get_json(url, params=params, ttl=ttl)
            rows = data.get("data") if isinstance(data, dict) else data
            if isinstance(data, dict) and rows is None:
                rows = data.get("history") or data.get("prices") or []
            for p in rows or []:
                if not isinstance(p, dict):
                    continue
                t = p.get("t") if p.get("t") is not None else p.get("timestamp", p.get("time"))
                v = p.get("p") if p.get("p") is not None else p.get("price", p.get("close"))
                try:
                    t, v = int(float(t)), float(v)
                except (TypeError, ValueError):
                    continue
                if "resolution_seconds" not in p:
                    legacy = True
                    pts.append((t, v))
                elif p.get("resolution_seconds") in (0, "0"):
                    tail.append((t, v))     # 接口在窗口末尾附带的当前价（比赛结算后就是 0 或 1），不是开球前的价格
                else:
                    pts.append((t, v))
            pg = data.get("pagination") if isinstance(data, dict) else None
            if not pg or not pg.get("has_more"):
                break
            if pg.get("next_cursor"):
                params = {**params, "cursor": pg["next_cursor"]}
            else:
                params = {**params, "offset": int(pg.get("offset") or 0) + int(pg.get("limit") or max(len(rows or []), 1))}
        if legacy:     # 旧格式没有 resolution_seconds：退回“结束前 60 秒以内的点不要”
            pts = [(t, v) for t, v in pts if t < end_ts - 60]
        pts = sorted({t: v for t, v in pts if start_ts <= t < end_ts}.items())
        return pts, sorted(tail)

    def price_history(self, token_id: str, start_ts: int, end_ts: int, bucket_seconds: int = 300,
                      ttl: float | None = 600) -> list[tuple[int, float]]:
        """开球前的历史价格（买卖中间价，5 分钟一档），只要 [start, end) 内的点。取不到返回 []。
        旧的 CLOB /prices-history 已下线（HTTP 410），不再尝试。"""
        try:
            pts, _ = self._v2_history(token_id, start_ts, end_ts, bucket_seconds, ttl)
        except HttpError:
            return []
        return pts

    def resolution_price(self, token_id: str, start_ts: int, end_ts: int) -> float | None:
        """Polymarket 的结算价（价格历史末尾附带的当前价已经是 0 或 1 时）；还没结算或取不到返回 None（P1-6）。"""
        try:
            _, tail = self._v2_history(token_id, start_ts, end_ts, 300, ttl=600)
        except HttpError:
            return None
        if not tail:
            return None
        v = tail[-1][1]
        return 1.0 if v >= 0.9995 else 0.0 if v <= 0.0005 else None

    def trades(self, condition_id: str, start_ts: int, end_ts: int, max_pages: int = 60) -> list[tuple] | None:
        """data-api v2 成交记录（P0-4）：[(时间戳, 代币, 主动方方向 BUY/SELL, 价格, 股数)]，只留 [start, end) 内的。
        取不到（接口失败、翻页超限）返回 None。参数只能用 condition / limit / cursor（不接受 offset、market、token_id）。
        side 是主动方：2026-12-14 用盘口 7690034 的一笔成交核对过（BUY Yes 0.56，当时中间价 0.555，成交在卖价上）。
        原始响应里有交易者的钱包和昵称，不写磁盘缓存，只在本次运行的内存里留结果。"""
        if not condition_id:
            return None
        key = (condition_id, int(start_ts), int(end_ts))
        if key in self._trades_cache:
            return self._trades_cache[key]
        url = f"{self.data_base}/v2/trades"
        params: dict = {"condition": condition_id, "limit": 500}
        out: list[tuple] = []
        complete = False
        for _ in range(max_pages):
            try:
                data = self.http.get_json(url, params=params, ttl=None)
            except HttpError as e:
                log.info("成交记录取不到（%s）：%s", condition_id[:12], e)
                return None
            rows = data.get("data") if isinstance(data, dict) else data
            if not isinstance(rows, list):
                return None
            stamps = []
            for x in rows:
                try:
                    ts, tok = int(float(x["timestamp"])), str(x["token_id"])
                    side, price, size = str(x["side"]).upper(), float(x["price"]), float(x["size"])
                except (KeyError, TypeError, ValueError):
                    continue
                stamps.append(ts)
                if start_ts <= ts < end_ts:
                    out.append((ts, tok, side, price, size))
            pg = data.get("pagination") if isinstance(data, dict) else None
            if not pg or not pg.get("has_more") or not pg.get("next_cursor"):
                complete = True
                break
            # 返回按时间从新到旧：这一页已经早于窗口，后面的页都更早
            if stamps and stamps == sorted(stamps, reverse=True) and stamps[-1] < start_ts:
                complete = True
                break
            params = {**params, "cursor": pg["next_cursor"]}
        if not complete:
            log.warning("成交记录超过 %d 页还没翻完（%s），这次不判断", max_pages, condition_id[:12])
            return None
        out.sort()
        self._trades_cache[key] = out
        return out
