"""订单账本：按 (模式, 比赛, 代币) 汇总已成交与挂单，计算敞口。T1、风控、下单、绩效共用。

计入规则（偏保守）：
- 挂单中（含 live 下单结果未知的单）：按全部股数计入；
- 已成交：按成交股数；
- 已撤单或已过期：成交量确认之前按全部股数计，确认后按实际成交；
- 交易所拒绝、太晚未下的单：不计。
每股成本 = 价格 + 每股手续费（吃单）。
"""
from __future__ import annotations

import math
from typing import Any

import pandas as pd

from engpoly.storage import DB

RESTING = {"paper_open", "live_open", "live_submitting", "live_error"}
FILLED = {"paper_filled", "live_filled"}
CLOSED = {"paper_cancelled", "paper_expired", "live_cancelled", "live_expired"}
DEAD = {"planned", "skipped_too_late", "live_failed", "dry"}


def _num(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def counted_shares(row: Any) -> float:
    status = str(row["status"])
    size = _num(row["size"]) or 0.0
    filled = _num(row.get("filled_size") if hasattr(row, "get") else row["filled_size"])
    confirmed = pd.notna(row.get("fill_checked_utc")) if hasattr(row, "get") else False
    if status in DEAD:
        return 0.0
    if status in RESTING:
        return size
    if status in FILLED:
        return filled if filled is not None else size
    if status in CLOSED:
        return filled if (confirmed and filled is not None) else size
    return size


def unit_cost(row: Any) -> float:
    return float(row["price"]) + (_num(row.get("fee_per_share")) or 0.0)


def load_orders(db: DB, mode: str, *, match_key: str | None = None, unsettled: bool = False) -> pd.DataFrame:
    sql = "SELECT * FROM orders WHERE mode=?"
    params: list[Any] = [mode]
    if match_key is not None:
        sql += " AND match_key=?"
        params.append(match_key)
    if unsettled:
        sql += " AND settled_utc IS NULL"
    df = db.query(sql, params)
    if df.empty:
        return df.assign(counted=pd.Series(dtype=float), exposure=pd.Series(dtype=float))
    df["counted"] = [counted_shares(r) for _, r in df.iterrows()]
    df["exposure"] = [c * unit_cost(r) for c, (_, r) in zip(df["counted"], df.iterrows())]
    return df


def resting(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["status"].isin(RESTING)] if not df.empty else df


def open_exposure(df: pd.DataFrame) -> float:
    """未结算订单的总敞口。"""
    if df.empty:
        return 0.0
    return float(df.loc[df["settled_utc"].isna(), "exposure"].sum())


def match_exposure(df: pd.DataFrame, match_key: str) -> float:
    if df.empty:
        return 0.0
    sub = df[(df["match_key"] == match_key) & df["settled_utc"].isna()]
    return float(sub["exposure"].sum())


def token_exposure(df: pd.DataFrame, match_key: str, token_id: str) -> float:
    if df.empty:
        return 0.0
    sub = df[(df["match_key"] == match_key) & (df["token_id"] == str(token_id)) & df["settled_utc"].isna()]
    return float(sub["exposure"].sum())


def day_exposure(df: pd.DataFrame, day: str) -> float:
    """某天（UTC 日期，YYYY-MM-DD）新下订单占用的金额，已结算的按实际成交计。"""
    if df.empty:
        return 0.0
    sub = df[df["created_utc"].astype(str).str.startswith(day)]
    return float(sub["exposure"].sum())


def token_positions(df: pd.DataFrame, match_key: str) -> dict[str, list[tuple[float, float]]]:
    """该场比赛每个代币已占用的 (股数, 每股成本)；联合凯利把它们当作固定持仓。"""
    out: dict[str, list[tuple[float, float]]] = {}
    if df.empty:
        return out
    sub = df[(df["match_key"] == match_key) & df["settled_utc"].isna()]
    for _, r in sub.iterrows():
        if r["counted"] > 0:
            out.setdefault(str(r["token_id"]), []).append((float(r["counted"]), unit_cost(r)))
    return out
