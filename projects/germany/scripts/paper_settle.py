"""结算试验性清单的纸面记录并打印汇总（比赛日扫描也会自动结算）。

    python scripts/paper_settle.py [--config config.yaml]
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from blpoly import paper  # noqa: E402
from blpoly.config import load_config  # noqa: E402
from blpoly.data import openligadb as oldb  # noqa: E402
from blpoly.logutil import install_redaction  # noqa: E402


def _pm_payouts(path: Path, now: pd.Timestamp):
    """F2：向 Polymarket 查要结算 / 要核对的 token 的结算结果（只访问 gamma-api.polymarket.com）；失败时返回 None。"""
    from blpoly.polymarket.gamma import GammaClient
    from blpoly.settle import tokens_to_check

    toks = tokens_to_check(paper.load(path), now)
    if not toks:
        return None
    try:
        return GammaClient().resolved_payouts(toks)
    except Exception as e:  # noqa: BLE001
        logging.getLogger("paper_settle").warning("查 Polymarket 结算结果失败（%s），只按 OpenLigaDB 结算", type(e).__name__)
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--no-polymarket", action="store_true", help="不查 Polymarket 的结算结果（只按 OpenLigaDB 结算）")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")  # 和以前一样只显示警告
    install_redaction()
    cfg = load_config(args.config)
    path = Path(cfg.data_dir) / "paper/experimental.csv"
    mpath = Path(cfg.data_dir) / "paper/news_moves_v2.csv"   # F22：汇总时旧的 news_moves.csv 也读
    if not path.exists():
        print("还没有纸面记录：", path)
    else:
        now = pd.Timestamp.now(tz="UTC")
        res = pd.concat([oldb.to_frame(oldb.get_matchdata(lg, cfg.season), lg) for lg in cfg.leagues], ignore_index=True)
        pm = None if args.no_polymarket else _pm_payouts(path, now)
        pm_fb = bool(getattr(getattr(cfg, "settle", None), "pm_fallback", False))
        n = paper.settle(path, res, now, pm, pm_fb)
        print(f"本次结算 {n} 注")
        for r in getattr(n, "mismatches", []):
            print(f"警告：{r['home_label']} vs {r['away_label']} {r['market']} 按 OpenLigaDB 比分记为 {float(r['win']):g}，"
                  f"Polymarket 的兑付是 {float(r['pm_payout']):g}，请人工核对")
        print("\n".join(paper.summary_lines(path)))
        d = paper.load(path)
        s = d[d["status"] == "settled"]
        if not s.empty:
            cols = ["kickoff_utc", "home_label", "away_label", "market", "q_model", "q_ref", "gap_big", "in_band", "cost", "hg", "ag", "pnl",
                    "close_bid", "close_ask", "close_hrs", "clv",   # F1：同时列出收盘报价，CLV 为空的能看出原因
                    "settle_src", "pm_payout"]                      # F2：结算来源、Polymarket 自己的兑付
            print()
            print(s[cols].to_string(index=False))
    # 伤停、新闻修正之后，Polymarket 价格有没有往我们这边走（开球前 24 / 6 / 1 小时各次扫描都会记）
    print("\n".join(paper.news_moves_summary(mpath)))


if __name__ == "__main__":
    main()
