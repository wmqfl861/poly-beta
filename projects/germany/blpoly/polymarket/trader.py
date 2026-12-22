"""下单（默认 dry-run）。真实下单需要：
  pip install py-clob-client-v2   （或旧版 py-clob-client）
  环境变量 POLY_PRIVATE_KEY、POLY_FUNDER（Polymarket 资料页里的钱包地址）、POLY_SIGNATURE_TYPE
Polymarket 的交易 SDK 与签名类型会更新，请以 docs.polymarket.com 最新的 Quickstart 为准。
下单前一定先过官方地区检查；受限地区直接停止。
"""
from __future__ import annotations

import json
import logging
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path

import requests

log = logging.getLogger(__name__)
GEOBLOCK_URL = "https://polymarket.com/api/geoblock"
CLOB_HOST = "https://clob.polymarket.com"


def check_geoblock(session: requests.Session | None = None) -> dict:
    s = session or requests.Session()
    r = s.get(GEOBLOCK_URL, timeout=10)
    r.raise_for_status()
    return r.json()


def round_to_tick(price: float, tick: float) -> float:
    return round(math.floor(price / tick + 1e-9) * tick, 6)


@dataclass
class OrderRequest:
    token_id: str
    price: float          # 限价（买入）
    size: float           # 份数
    tick_size: float = 0.01
    neg_risk: bool = False
    note: str = ""


class Trader:
    def __init__(self, dry_run: bool = True, confirm: bool = True, log_path: str | Path = "reports/orders.jsonl"):
        self.dry_run = dry_run
        self.confirm = confirm
        self.log_path = Path(log_path)
        self._client = None

    def _build_client(self):
        key = os.getenv("POLY_PRIVATE_KEY")
        funder = os.getenv("POLY_FUNDER")
        sig = int(os.getenv("POLY_SIGNATURE_TYPE", "0"))
        if not key:
            raise RuntimeError("缺少 POLY_PRIVATE_KEY")
        try:  # 新版 SDK
            from py_clob_client_v2 import ClobClient  # type: ignore
        except ImportError:
            try:
                from py_clob_client.client import ClobClient  # type: ignore
            except ImportError as e:
                raise RuntimeError("请先安装 py-clob-client-v2（或 py-clob-client）") from e
        tmp = ClobClient(CLOB_HOST, key=key, chain_id=137, signature_type=sig, funder=funder)
        derive = getattr(tmp, "create_or_derive_api_key", None) or getattr(tmp, "create_or_derive_api_creds")
        creds = derive()
        client = ClobClient(CLOB_HOST, key=key, chain_id=137, creds=creds, signature_type=sig, funder=funder)
        return client

    def _post(self, o: OrderRequest):
        try:
            from py_clob_client_v2 import OrderArgs, OrderType, PartialCreateOrderOptions  # type: ignore
            from py_clob_client_v2.order_builder.constants import BUY  # type: ignore
            return self._client.create_and_post_order(
                OrderArgs(token_id=o.token_id, price=o.price, size=o.size, side=BUY),
                options=PartialCreateOrderOptions(tick_size=str(o.tick_size), neg_risk=o.neg_risk),
                order_type=OrderType.GTC,
            )
        except ImportError:
            from py_clob_client.clob_types import OrderArgs, OrderType  # type: ignore
            from py_clob_client.order_builder.constants import BUY  # type: ignore
            signed = self._client.create_order(OrderArgs(token_id=o.token_id, price=o.price, size=o.size, side=BUY))
            return self._client.post_order(signed, OrderType.GTC)

    def place(self, o: OrderRequest) -> dict:
        o.price = round_to_tick(o.price, o.tick_size)
        record = {"ts": time.time(), "token_id": o.token_id, "price": o.price, "size": o.size, "note": o.note}
        if self.dry_run:
            record["status"] = "dry_run"
            self._log(record)
            return record
        geo = check_geoblock()
        # 只有地区检查明确返回 blocked=false 才继续（F19）：没有这个字段、返回了错误、写成字符串，一律当作被限制
        blocked = geo.get("blocked") if isinstance(geo, dict) else None
        if blocked is not False:
            where = geo.get("country") if isinstance(geo, dict) else None
            raise RuntimeError(f"地区检查没有明确放行（blocked={blocked!r}，地区 {where}），不允许下单，已停止。")
        if self.confirm:
            ans = input(f"确认以 {o.price:.3f} 买入 {o.size:.2f} 份？[{o.note}] (yes/no): ").strip().lower()
            if ans != "yes":
                record["status"] = "skipped_by_user"
                self._log(record)
                return record
        if self._client is None:
            self._client = self._build_client()
        resp = self._post(o)
        record["status"] = "submitted"
        record["response"] = resp if isinstance(resp, (dict, list, str)) else str(resp)
        self._log(record)
        return record

    def _log(self, rec: dict) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
