"""Polymarket 公开成交记录（Data API v2 /trades，只读、不需要 key）。纸面挂单按成交记录判定成交（v1.2，A4）。

实测（2026-12-14）：
- `GET https://data-api.polymarket.com/v2/trades?condition=<conditionId>&limit=500` 返回
  `{"data": [...], "pagination": {"limit", "offset", "has_more", "next_cursor"}}`，按时间从新到旧；
  翻页用 `cursor=<next_cursor>`（v2 只能按 cursor 翻页，传 offset 会报 400）。每条有 token_id、condition_id、side、price、size、timestamp（秒）。
- 用 token_id 作过滤参数不生效，要用 condition（一次拿到同一市场的两个代币）；v1 的 /trades 返回 410。
- 每笔交易（transaction_hash）只出现一条记录。side 的含义没有核实，判定不用它。
记录里还有交易者的钱包地址、昵称等，这里只保留时间、代币、价格、股数四列。
"""
from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from engpoly.utils.http import get_json

log = logging.getLogger(__name__)

DATA_API = "https://data-api.polymarket.com"
COLUMNS = ["time", "token_id", "price", "size"]


def _empty() -> pd.DataFrame:
    return pd.DataFrame({"time": pd.Series(dtype="datetime64[ns, UTC]"), "token_id": pd.Series(dtype=str),
                         "price": pd.Series(dtype=float), "size": pd.Series(dtype=float)})


def _to_time(v: pd.Series) -> pd.Series:
    """时间戳：秒或毫秒的数字（含数字字符串，逐条判断单位），或 ISO 字符串，都转成 UTC。"""
    num = pd.to_numeric(v, errors="coerce")
    if num.notna().all() and len(num):
        secs = num.where(num <= 1e11, num / 1000.0)
        return pd.to_datetime(secs, unit="s", utc=True)
    return pd.to_datetime(v, utc=True, errors="coerce")


def normalize_trades(items: list[dict[str, Any]]) -> pd.DataFrame:
    if not items:
        return _empty()
    df = pd.DataFrame(items)
    tcol = next((c for c in ("timestamp", "time", "match_time", "ts") if c in df.columns), None)
    kcol = next((c for c in ("token_id", "asset", "asset_id") if c in df.columns), None)
    if tcol is None or kcol is None or "price" not in df.columns or "size" not in df.columns:
        raise ValueError(f"成交记录缺少字段：{list(df.columns)[:10]}")
    out = pd.DataFrame({"time": _to_time(df[tcol]), "token_id": df[kcol].astype(str),
                        "price": pd.to_numeric(df["price"], errors="coerce"),
                        "size": pd.to_numeric(df["size"], errors="coerce")}).dropna()
    return out.sort_values("time").reset_index(drop=True)


def fetch_trades(condition_id: str, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None, *,
                 limit: int = 500, max_pages: int = 40) -> pd.DataFrame:
    """一个市场（两个代币）在 [start, end] 内的公开成交，按时间从早到晚，列 time / token_id / price / size。

    接口按时间从新到旧返回：翻到比 start 更早的记录就停。翻满 max_pages 页仍没到 start（记录可能不全）时报错，
    调用方按“取不到”处理（纸面成交待定），不要把不全的记录当成“没有成交”。
    """
    if not condition_id:
        raise ValueError("缺少 condition_id")
    start = None if start is None else pd.Timestamp(start)
    end = None if end is None else pd.Timestamp(end)
    items: list[dict] = []
    cursor = None
    for _ in range(max_pages):
        params: dict[str, Any] = {"condition": condition_id, "limit": limit}
        if cursor:
            params["cursor"] = cursor
        body = get_json(f"{DATA_API}/v2/trades", params=params)
        if isinstance(body, dict):
            page, pag = list(body.get("data") or []), dict(body.get("pagination") or {})
        elif isinstance(body, list):
            page, pag = body, {}
        else:
            raise ValueError("成交记录格式无法识别")
        seen = {(x.get("transaction_hash"), str(x.get("token_id"))) for x in items if x.get("transaction_hash")}
        items += [x for x in page if not x.get("transaction_hash")
                  or (x.get("transaction_hash"), str(x.get("token_id"))) not in seen]
        if not pag.get("has_more") or not page:
            break
        if start is not None:
            oldest = normalize_trades(page)["time"].min()
            if pd.notna(oldest) and oldest < start:
                break
        cursor = pag.get("next_cursor")
        if not cursor:        # v2 只能按 cursor 翻页（offset 参数会报 400）
            raise RuntimeError(f"成交记录还有下一页但没有 next_cursor（{condition_id[:12]}…）")
    else:
        raise RuntimeError(f"成交记录翻了 {max_pages} 页仍没到窗口起点，记录可能不全（{condition_id[:12]}…）")
    df = normalize_trades(items)
    if start is not None:
        df = df[df["time"] >= start]
    if end is not None:
        df = df[df["time"] <= end]
    return df.reset_index(drop=True)
