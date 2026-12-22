"""可选：真实下单（默认关闭）。

- 使用官方 Python SDK `polymarket-client`（`pip install polymarket-client`）；旧的 py-clob-client 已停止工作。
- 私钥只从环境变量读取（默认 POLYMARKET_PRIVATE_KEY），不写进配置文件。
- 每次下单前调用 https://polymarket.com/api/geoblock 自检；被限制则拒绝下单。
- 钱包类型、充值、授权等账户设置请按官方文档完成：https://docs.polymarket.com/trading/wallets-auth
"""
from __future__ import annotations

import logging
import os

import requests

log = logging.getLogger(__name__)

GEOBLOCK_URL = "https://polymarket.com/api/geoblock"


def geoblock_status(timeout: int = 15) -> dict:
    r = requests.get(GEOBLOCK_URL, timeout=timeout)
    r.raise_for_status()
    return r.json()


def place_limit_order(asset_id: str, side: str, price: float, size: float, post_only: bool = True,
                      expiration: int | None = None, private_key_env: str = "POLYMARKET_PRIVATE_KEY",
                      dry_run: bool = True) -> dict:
    """下限价单。dry_run=True 时只返回将要发送的参数。"""
    order = {"asset_id": str(asset_id), "side": side.upper(), "price": f"{price:.4f}".rstrip("0").rstrip("."),
             "size": f"{size:.2f}", "post_only": post_only}
    if expiration:
        order["expiration"] = int(expiration)
    if dry_run:
        return {"dry_run": True, "order": order}

    geo = geoblock_status()
    if geo.get("blocked"):
        raise PermissionError(f"Polymarket 地区限制：{geo}")
    pk = os.environ.get(private_key_env)
    if not pk:
        raise RuntimeError(f"环境变量 {private_key_env} 未设置")
    try:
        from polymarket import SecureClient  # 官方 SDK：pip install polymarket-client
    except ImportError as e:
        raise RuntimeError("未安装官方 SDK：pip install polymarket-client") from e
    with SecureClient.create(private_key=pk) as client:
        resp = client.place_limit_order(**order)
    log.info("order response: %s", resp)
    return {"dry_run": False, "order": order, "response": str(resp)}
