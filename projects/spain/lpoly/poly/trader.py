"""下单：模拟盘（默认）与实盘（需显式开启 + 地区检查 + --confirm）。

实盘部分按 Polymarket 文档的统一 Python SDK（pip install polymarket-client：SecureClient、
place_limit_order、place_market_order）编写，并兼容旧版 py-clob-client。本工具无法替你测试实盘，
请先用极小金额在官网核对一次下单结果，再交给程序。
"""
from __future__ import annotations

import asyncio
import importlib
import json
import logging
import os
from datetime import datetime, timezone

from ..config import secret
from ..storage import Store, now_iso
from ..util.http import Http, HttpError

log = logging.getLogger(__name__)


def geoblock(http: Http, url: str) -> dict:
    """GET https://polymarket.com/api/geoblock → {blocked, ip, country, region}。"""
    try:
        return http.get_json(url)
    except HttpError as e:
        return {"blocked": None, "error": str(e)}


def _eid(x) -> str | None:
    """ESPN 事件号：None / 空串 / NaN 都记成 None。"""
    if x is None or x == "" or (isinstance(x, float) and x != x):
        return None
    return str(x)


def _bet_row(bet: dict, mode: str, status: str, order_id: str | None = None) -> dict:
    from .mapping import bt_universe, payoff_key
    try:
        pk, bt = payoff_key(bet["outcome"]), bt_universe(bet["outcome"])
    except (TypeError, ValueError, KeyError):
        pk, bt = None, None
    return {
        "created": now_iso(), "mode": mode, "match_key": bet["match_key"], "div": bet["div"],
        "kickoff": bet["kickoff"], "home": bet["home"], "away": bet["away"], "market": bet["market_type"],
        "token_id": bet["token_id"], "outcome": json.dumps(bet["outcome"]), "label": bet["label"],
        "model_q": bet["q"], "price": bet["price"], "eff_price": bet["eff_price"], "shares": bet["shares"],
        "stake": bet["stake"], "fee": bet["fee"], "maker": int(bet["maker"]), "status": status,
        "order_id": order_id, "notes": bet.get("notes"), "tag": bet.get("tag") or None,
        "q_pin": bet.get("q_pin"), "model_base": bet.get("model_base") or None, "flags": bet.get("flags") or None,
        "mid": bet.get("mid"), "strategy": bet.get("strategy") or None,
        # 2026-12-14 起多存的信息（P0-1 / P0-4 / P1-4 / P1-6）
        "condition_id": bet.get("condition_id"), "opp_token_id": bet.get("opp_token_id"),
        "best_bid": bet.get("best_bid"), "best_ask": bet.get("best_ask"),
        "queue_ahead": bet.get("queue_ahead") if bet["maker"] else None,
        "fill_rule": ("trades_v2" if bet.get("condition_id") else "mid_touch_v1") if bet["maker"] else "taker",
        "min_size": bet.get("min_size"), "shares_ordered": bet["shares"], "payoff_key": pk, "bt_universe": bt,
        "event_id": _eid(bet.get("event_id")),
    }


class PaperBroker:
    mode = "paper"

    def __init__(self, store: Store):
        self.store = store

    def place(self, bet: dict, confirm: bool = False) -> dict:
        # 吃单按订单簿可成交价视为成交；挂单记为 pending，结算时用历史价格判断是否成交
        status = "pending" if bet["maker"] else "open"
        bid = self.store.insert("bets", _bet_row(bet, "paper", status))
        return {"id": bid, "status": status}


class LiveBroker:
    mode = "live"

    def __init__(self, cfg: dict, store: Store, http: Http):
        self.cfg = cfg
        self.store = store
        self.http = http
        self._client = None
        self._flavor = None

    def preflight(self) -> None:
        live = self.cfg["polymarket"]["live"]
        if not live.get("enabled"):
            raise RuntimeError("实盘未开启：config.yaml 里 polymarket.live.enabled 设为 true 才能下单")
        geo = geoblock(self.http, self.cfg["polymarket"]["geoblock_url"])
        if geo.get("blocked") is not False:
            raise RuntimeError(f"地区检查未通过或无法确认（{geo}），不下单")
        if not secret("POLYMARKET_PRIVATE_KEY"):
            raise RuntimeError("未设置环境变量 POLYMARKET_PRIVATE_KEY")
        today = datetime.now(timezone.utc).date().isoformat()
        lost = self.store.query("SELECT COALESCE(SUM(-pnl),0) AS l FROM bets WHERE mode='live' AND pnl<0 "
                                "AND settled_at>=?", (today,))[0]["l"]
        if lost >= live.get("daily_loss_limit_usdc", 100):
            raise RuntimeError(f"今日实盘亏损 {lost:.2f} 已达上限，停止下单")

    def _get_client(self):
        if self._client is not None:
            return self._client
        pk = secret("POLYMARKET_PRIVATE_KEY")
        for modname in ("polymarket_client", "polymarket"):
            try:
                mod = importlib.import_module(modname)
                Secure = getattr(mod, "SecureClient")
                c = Secure.create(private_key=pk)
                self._client, self._flavor = (asyncio.run(c) if asyncio.iscoroutine(c) else c), "unified"
                return self._client
            except (ImportError, AttributeError):
                continue
        try:
            from py_clob_client.client import ClobClient
        except ImportError as e:
            raise RuntimeError("未安装 Polymarket SDK：pip install polymarket-client（或旧版 py-clob-client）") from e
        kwargs = {}
        if os.environ.get("POLYMARKET_SIGNATURE_TYPE"):
            kwargs["signature_type"] = int(os.environ["POLYMARKET_SIGNATURE_TYPE"])
        if os.environ.get("POLYMARKET_FUNDER"):
            kwargs["funder"] = os.environ["POLYMARKET_FUNDER"]
        c = ClobClient(self.cfg["polymarket"]["clob_url"], key=pk, chain_id=137, **kwargs)
        c.set_api_creds(c.create_or_derive_api_creds())
        self._client, self._flavor = c, "legacy"
        return c

    @staticmethod
    def _run(x):
        return asyncio.run(x) if asyncio.iscoroutine(x) else x

    def place(self, bet: dict, confirm: bool = False) -> dict:
        if not confirm:
            raise RuntimeError("实盘下单需要 --confirm")
        self.preflight()
        cap = self.cfg["polymarket"]["live"].get("max_order_usdc", 50.0)
        if bet["stake"] > cap:
            raise RuntimeError(f"单笔 {bet['stake']:.2f} 超过实盘上限 {cap}")
        c = self._get_client()
        price = f"{bet['price']:.4f}".rstrip("0").rstrip(".")
        if self._flavor == "unified":
            if bet["maker"]:
                resp = self._run(c.place_limit_order(asset_id=bet["token_id"], side="BUY", price=price,
                                                     size=f"{bet['shares']:.2f}", post_only=True))
            else:
                resp = self._run(c.place_market_order(asset_id=bet["token_id"], side="BUY",
                                                      amount=f"{bet['stake']:.2f}", max_price=price,
                                                      order_type="FAK"))
            ok = bool(getattr(resp, "ok", False))
            oid = getattr(resp, "order_id", None)
            status_txt = getattr(resp, "status", None)
        else:
            from py_clob_client.clob_types import OrderArgs, OrderType
            from py_clob_client.order_builder.constants import BUY
            signed = c.create_order(OrderArgs(price=float(price), size=round(bet["shares"], 2), side=BUY,
                                              token_id=bet["token_id"]))
            resp = c.post_order(signed, OrderType.GTC if bet["maker"] else OrderType.FOK)
            ok = bool(resp.get("success", False)) if isinstance(resp, dict) else False
            oid = resp.get("orderID") if isinstance(resp, dict) else None
            status_txt = resp.get("status") if isinstance(resp, dict) else None
        status = ("pending" if bet["maker"] else "open") if ok else "rejected"
        bid = self.store.insert("bets", _bet_row({**bet, "notes": str(status_txt)}, "live", status, oid))
        log.info("实盘下单 %s：%s %s @ %s → %s", bid, bet["label"], bet["stake"], price, status)
        return {"id": bid, "status": status, "order_id": oid}
