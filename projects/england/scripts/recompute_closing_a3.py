"""一次性：按 A3 的新口径重算已结算订单的收盘价（closing_price）和来源（closing_source）。

新口径（engpoly.runner.closing_price_with_source）：影子 close 记录（价差 ≤ 4 分）→ 开球前 30 分钟内最后一条
价差合格的 pre_close → 有影子记录但都不合格则为空 → 完全没有影子记录才用价格历史（开球前 5 分钟或更早的最后一个点）。

默认只读（sqlite 只读模式打开，不建表、不改任何行），打印重算前后的收盘价和 CLV。
加 --apply 才写库：只改 orders 表的 closing_price、closing_source 两列，不碰 shadow_records、lineups。
写库前请先备份：cp data/engpoly.db data/backup/engpoly_<UTC时间>.db，并确认没有时段在运行（pgrep -af engpoly）。

用法：
    python3 scripts/recompute_closing_a3.py                 # 只看，不写
    python3 scripts/recompute_closing_a3.py --apply         # 写库
    python3 scripts/recompute_closing_a3.py --db /tmp/x.db  # 换一个库
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class ReadOnlyDB:
    """只读连接，接口和 engpoly.storage.DB.query 一样。"""

    def __init__(self, path: Path):
        self.path = Path(path)

    def query(self, sql: str, params=()) -> pd.DataFrame:
        con = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
        try:
            return pd.read_sql_query(sql, con, params=tuple(params))
        finally:
            con.close()


def recompute(db_path: Path, all_settled: bool = False) -> pd.DataFrame:
    from engpoly.runner import closing_price_with_source

    ro = ReadOnlyDB(db_path)
    cols = {r for r in ro.query("PRAGMA table_info(orders)")["name"]}
    src_col = "closing_source" if "closing_source" in cols else "NULL AS closing_source"
    where = "settled_utc IS NOT NULL" + ("" if all_settled else " AND filled_size > 0")
    df = ro.query(f"SELECT order_ref, label, match_key, token_id, kickoff_utc, price, fee_per_share, filled_size, "
                  f"closing_price, {src_col} FROM orders WHERE {where} ORDER BY kickoff_utc, order_ref")
    rows = []
    for _, o in df.iterrows():
        ko = pd.Timestamp(o["kickoff_utc"])
        ko = ko.tz_localize("UTC") if ko.tzinfo is None else ko.tz_convert("UTC")
        new, src = closing_price_with_source(ro, str(o["token_id"]), ko)
        fee = float(o["fee_per_share"]) if pd.notna(o["fee_per_share"]) else 0.0
        old = float(o["closing_price"]) if pd.notna(o["closing_price"]) else None
        rows.append({"order_ref": o["order_ref"], "label": o["label"], "match_key": o["match_key"],
                     "price": float(o["price"]), "filled": float(o["filled_size"] or 0.0),
                     "closing_old": old, "clv_old": None if old is None else round(old - float(o["price"]) - fee, 4),
                     "closing_new": None if new is None else round(new, 4), "source_new": src,
                     "clv_new": None if new is None else round(new - float(o["price"]) - fee, 4)})
    return pd.DataFrame(rows)


def apply(db_path: Path, res: pd.DataFrame) -> int:
    con = sqlite3.connect(str(db_path), timeout=30)
    try:
        have = {r[1] for r in con.execute("PRAGMA table_info(orders)").fetchall()}
        if "closing_source" not in have:
            con.execute("ALTER TABLE orders ADD COLUMN closing_source TEXT")
        n = 0
        for _, r in res.iterrows():
            val = None if pd.isna(r["closing_new"]) else float(r["closing_new"])
            con.execute("UPDATE orders SET closing_price=?, closing_source=? WHERE order_ref=?",
                        (val, r["source_new"], r["order_ref"]))
            n += 1
        con.commit()
        return n
    finally:
        con.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", default=str(ROOT / "data" / "engpoly.db"))
    ap.add_argument("--apply", action="store_true", help="把新收盘价写回 orders 表（先备份！）")
    ap.add_argument("--all-settled", action="store_true", help="也重算没有成交的已结算订单（默认只算有成交的）")
    a = ap.parse_args()
    db_path = Path(a.db)
    res = recompute(db_path, a.all_settled)
    pd.set_option("display.width", 220)
    if res.empty:
        print("没有需要重算的订单")
        return 0
    print(res.drop(columns=["order_ref", "match_key"]).to_string(index=False))
    for c in ("clv_old", "clv_new"):
        s = pd.to_numeric(res[c], errors="coerce")
        print(f"{c}: 有值 {int(s.notna().sum())} 注，均值 {s.mean():+.4f}" if s.notna().any() else f"{c}: 无")
    if a.apply:
        print(f"已写回 {apply(db_path, res)} 行（只改 closing_price、closing_source）")
    else:
        print("（只读，没有写库；加 --apply 写回）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
