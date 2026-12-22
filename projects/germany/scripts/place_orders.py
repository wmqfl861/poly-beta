"""读取某次比赛日报告的建议 CSV，逐笔确认后下限价单。默认 dry-run（只记录、不下单）。

    python scripts/place_orders.py reports/20261212_2130_recommendations.csv            # dry-run
    python scripts/place_orders.py reports/20261212_2130_recommendations.csv --live     # 真实下单，逐笔确认

真实下单要同时满足（F19，12-14 起）：命令行带 --live，并且配置（--config，默认 config.yaml）里 polymarket.dry_run 明确写成 false；
否则仍是 dry-run，并打印原因。真实下单前逐笔检查：建议文件是 30 分钟以内生成的、比赛还没开球、
重新取的订单簿卖一不高于限价；任何一条不满足就跳过这一笔。每笔之前还会先过 Polymarket 官方地区检查，
只有明确返回「没被限制」才继续。这条路径没有在真实账户上验证过。
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from blpoly.config import load_config  # noqa: E402
from blpoly.logutil import install_redaction  # noqa: E402
from blpoly.polymarket.trader import OrderRequest, Trader  # noqa: E402

MAX_AGE_MIN = 30.0   # 建议文件超过这么多分钟就不再真实下单


def _num(v, default):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return default if v != v else v


def _bool(v) -> bool:
    return str(v).strip().lower() == "true"


def live_check(r, file_age_min: float, best_ask_of, now: pd.Timestamp) -> str | None:
    """真实下单前的逐笔检查；不通过时返回原因。best_ask_of(token_id) 返回现在的卖一（取不到返回 None）。"""
    if file_age_min > MAX_AGE_MIN:
        return f"建议文件是 {file_age_min:.0f} 分钟前生成的（超过 {MAX_AGE_MIN:.0f} 分钟）"
    ko = pd.to_datetime(getattr(r, "kickoff_utc", None), utc=True, errors="coerce")
    if pd.isna(ko):
        return "建议文件里没有开球时间"
    if ko <= now:
        return "比赛已经开球"
    ask = best_ask_of(str(r.token_id))
    if ask is None:
        return "重新取订单簿时没有卖单"
    if float(ask) > float(r.limit_price) + 1e-9:
        return f"现在的卖一 {float(ask):.3f} 高于限价 {float(r.limit_price):.3f}"
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--live", action="store_true", help="真实下单（还要配置里 polymarket.dry_run 明确为 false，否则仍是 dry-run）")
    ap.add_argument("--max-usd", type=float, default=None, help="本次总金额上限")
    ap.add_argument("--config", default="config.yaml", help="读 polymarket.dry_run（默认 config.yaml）")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")  # 和以前一样只显示警告
    install_redaction()
    cfg = load_config(args.config)
    cfg_dry = getattr(getattr(cfg, "polymarket", None), "dry_run", True)
    live = bool(args.live) and cfg_dry is False
    if args.live and not live:
        print(f"配置里 polymarket.dry_run = {cfg_dry!r}，不是 false：这次仍按 dry-run 运行，不会真实下单。"
              "要真实下单，先在配置里把 polymarket.dry_run 设成 false。")
    recs = pd.read_csv(args.csv, dtype={"token_id": str})
    if args.max_usd:
        tot = recs["stake_usd"].sum()
        if tot > args.max_usd:
            recs["shares"] *= args.max_usd / tot
            recs["stake_usd"] *= args.max_usd / tot
    tr = Trader(dry_run=not live, confirm=True)
    age = (time.time() - os.path.getmtime(args.csv)) / 60
    clob = None
    if live:
        from blpoly.polymarket.clob import ClobPublic

        clob = ClobPublic()

    def best_ask_of(token_id: str):
        try:
            return clob.book(token_id).best_ask
        except Exception as e:  # noqa: BLE001
            print(f"  取订单簿失败：{type(e).__name__}")
            return None

    for r in recs.itertuples():
        note = f"{r.home} vs {r.away} | {r.market} | 模型 {r.q_model:.1%} | EV {r.ev:+.1%} | {r.stake_usd:.2f} USD"
        if live:
            why = live_check(r, age, best_ask_of, pd.Timestamp.now(tz="UTC"))
            if why:
                print("跳过（" + why + "）", note)
                continue
        req = OrderRequest(str(r.token_id), float(r.limit_price), round(float(r.shares), 2),
                           tick_size=_num(getattr(r, "tick", None), 0.01), neg_risk=_bool(getattr(r, "neg_risk", False)), note=note)
        res = tr.place(req)
        print(res.get("status"), note)


if __name__ == "__main__":
    main()
