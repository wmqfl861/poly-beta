"""一次性迁移（第二批）：给 data/paper 下的纸面记录和模拟账户补上第二批新列里能补的历史信息。可以重复运行。

    python3 scripts/migrate_paper_batch2.py --dry-run                                  # 先只检查、不写
    python3 scripts/migrate_paper_batch2.py                                            # 再对真实文件执行
    python3 scripts/migrate_paper_batch2.py --paper-dir /tmp/副本/paper --dry-run       # 在副本上试
    python3 scripts/migrate_paper_batch2.py --pm-query                                 # 审核那份 CSV 里没有的注，现查 Polymarket

第二批的新列（代码已经会在新记录里写；load() 对旧行补空值，所以不迁移也能跑，迁移是把能补的历史信息补上）：
  experimental.csv：settle_src、pm_payout（F2）、quote_src、ask_size、depth_usd（F14）、q_base、ev_base（O1）
  sim_trades.csv：settle_src、pm_payout（F2）、quote_src（F14）、q_base（O1）
怎么补（只补空着的格子，已有值的一格不动）：
  - settle_src：已结算的行 = oldb（第二批之前只按 OpenLigaDB 比分结算）
  - pm_payout：先按（文件、盘口、开球时间）抄审核核对过的 audit/tmp/settlement_vs_polymarket.csv（22 注，全部和我们的结果一致）；
    加 --pm-query 时，剩下的已结算行再现查一次 Polymarket（只访问 gamma-api.polymarket.com）
  - quote_src：inputs 列里有 book=… 就照抄；没有（12-14 及以前的行）= book（当时的日志显示每次订单簿数等于代币数）
  - ask_size、depth_usd：补不回来，留空
  - q_base：按 (token_id, scan_time) 从 news_moves.csv 取（那次扫描记下的「修正前」概率）；ev_base = q_base / 含费成本 − 1
做法：
1. 没有要补的格子就直接退出（所以可以重复运行；补不回来的格子不算「要补」）。
2. 把两个 CSV 复制到 <paper-dir>/backup/<文件名>.migrate2_<北京时间>（--dry-run 不备份）。
3. 自检，任何一条不满足就不写文件：行数不变；迁移前就有的列逐格相等（按写出的文本比）；已结算的盈亏合计不变；
   12-14 及以前（ruleset 1）的锚点：纸面区间内 9 注合计 +5.84 个单位、模拟账户 4 注盈亏 −103 元（文件里有 ruleset 1 的行时才查）。
   另外打印：补了多少格；pm_payout 和我们的 win 不一致的注数（应为 0；不一致不拦写入，但要人工核对）。
4. 原子写（先写临时文件再替换），全程持有文件锁。
"""
from __future__ import annotations

import argparse
import io
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from blpoly import paper, sim  # noqa: E402
from blpoly.iosafe import atomic_write_text, file_lock  # noqa: E402
from blpoly.settle import pm_mismatch  # noqa: E402

BJ = "Asia/Shanghai"
PM_CSV = Path("/home/claude/work/audit/tmp/settlement_vs_polymarket.csv")
NEW_PAPER = ["settle_src", "pm_payout", "quote_src", "ask_size", "depth_usd", "q_base", "ev_base"]
NEW_SIM = ["settle_src", "pm_payout", "quote_src", "q_base"]
ANCHOR_PAPER = (9, "+5.84")     # ruleset 1、区间内、已结算：注数、合计（个单位）
ANCHOR_SIM = (4, "-103")        # ruleset 1、已结算：注数、盈亏（元）


def _text(df: pd.DataFrame, cols: list[str]) -> str:
    buf = io.StringIO()
    df[cols].to_csv(buf, index=False, float_format="%.4f")
    return buf.getvalue()


def _cells(text: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)


def _empty(v) -> bool:
    try:
        return v is None or bool(pd.isna(v)) or str(v).strip() == ""
    except (TypeError, ValueError):
        return False


def _ts(x):
    try:
        t = pd.Timestamp(x)
    except (TypeError, ValueError):
        return pd.NaT
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _pm_from_csv(path: Path, name: str) -> dict:
    """审核核对过的 Polymarket 结算结果：(盘口, 开球时间到分钟) → 兑付。"""
    if not path.exists():
        return {}
    c = pd.read_csv(path, dtype=str, keep_default_na=False)
    c = c[c["file"] == name]
    out = {}
    for r in c.itertuples(index=False):
        k = (r.market, _ts(r.kickoff_utc).strftime("%Y-%m-%d %H:%M"))
        out[k] = float(r.pm_payout)
    return out


def _q_base_lookup(paper_dir: Path) -> dict:
    """(token_id, scan_time) → q_base，来自 news_moves.csv（旧文件）和 news_moves_v2.csv（第二批起）。"""
    out = {}
    for f in (paper_dir / "news_moves.csv", paper_dir / "news_moves_v2.csv"):
        if not f.exists():
            continue
        m = pd.read_csv(f, dtype={"token_id": str}, usecols=["scan_time", "token_id", "q_base"])
        for r in m.itertuples(index=False):
            out[(str(r.token_id), _ts(r.scan_time))] = float(r.q_base)
    return out


def _quote_src(inputs) -> str:
    s = "" if _empty(inputs) else str(inputs)
    for part in s.split(";"):
        if part.startswith("book="):
            return part[5:] or "book"
    return "book"


def fill(d: pd.DataFrame, name: str, new_cols: list[str], pm_csv: dict, qb: dict, pm_live: dict, counts: dict) -> pd.DataFrame:
    d = d.copy()
    for c in ("settle_src", "quote_src"):
        d[c] = d[c].astype(object)
    settled = d["status"] == "settled"
    for i, r in d.iterrows():
        if settled[i] and _empty(r["settle_src"]):
            d.at[i, "settle_src"] = "oldb"
            counts["settle_src"] += 1
        if settled[i] and _empty(r["pm_payout"]):
            k = (r["market"], _ts(r["kickoff_utc"]).strftime("%Y-%m-%d %H:%M"))
            v = pm_csv.get(k, pm_live.get(str(r["token_id"])))
            if v is not None:
                d.at[i, "pm_payout"] = v
                counts["pm_payout"] += 1
        if _empty(r["quote_src"]):
            d.at[i, "quote_src"] = _quote_src(r.get("inputs"))
            counts["quote_src"] += 1
        if _empty(r["q_base"]):
            v = qb.get((str(r["token_id"]), _ts(r["scan_time"])))
            if v is not None:
                d.at[i, "q_base"] = v
                counts["q_base"] += 1
        if "ev_base" in new_cols and _empty(d.at[i, "ev_base"]) and not _empty(d.at[i, "q_base"]):
            d.at[i, "ev_base"] = float(d.at[i, "q_base"]) / float(r["cost"]) - 1.0
            counts["ev_base"] += 1
    return d


def check_unchanged(name: str, src_text: str, out_text: str, old_cols: list[str], new_cols: list[str], problems: list[str]) -> int:
    """迁移前就有的列逐格相等（按写出的文本比）。第二批的新列如果在文件里已经有了（第二批代码写过这个文件之后才迁移），
    只许填空着的格子，已有值的格子也不许变。"""
    a, b = _cells(src_text), _cells(out_text)
    if len(a) != len(b):
        problems.append(f"{name}：行数 {len(a)} → {len(b)}")
        return -1
    changed = [(i, c, a.at[i, c], b.at[i, c]) for c in old_cols for i in a.index
               if a.at[i, c] != b.at[i, c] and not (c in new_cols and a.at[i, c] == "")]
    if changed:
        problems.append(f"{name}：迁移前就有的格子有 {len(changed)} 格变了，例如 {changed[:3]}")
    return len(changed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-dir", default=str(ROOT / "data/paper"))
    ap.add_argument("--pm-csv", default=str(PM_CSV), help="审核核对过的 Polymarket 结算结果（没有这个文件就跳过）")
    ap.add_argument("--pm-query", action="store_true", help="CSV 里没有的已结算注，现查 Polymarket（只访问 gamma-api.polymarket.com）")
    ap.add_argument("--dry-run", action="store_true", help="只做迁移和自检，不备份、不写文件")
    a = ap.parse_args()
    pdir = Path(a.paper_dir)
    pp, sp = pdir / "experimental.csv", pdir / "sim_trades.csv"
    files = [(pp, paper, NEW_PAPER), (sp, sim, NEW_SIM)]
    files = [x for x in files if x[0].exists()]
    if not files:
        print(f"{pdir} 下没有纸面记录或模拟账户，什么都不做。")
        return
    with file_lock(pp), file_lock(sp):
        src = {f: f.read_text(encoding="utf-8") for f, _, _ in files}
        qb = _q_base_lookup(pdir)
        pm_live: dict = {}
        if a.pm_query:
            from blpoly.polymarket.gamma import GammaClient

            toks = []
            for f, mod, _ in files:
                d0 = mod.load(f)
                toks += list(d0.loc[(d0["status"] == "settled") & d0["pm_payout"].isna(), "token_id"].astype(str))
            if toks:
                pm_live = GammaClient().resolved_payouts(toks)
                print(f"现查 Polymarket：{len(set(toks))} 个结果代币，{len(pm_live)} 个有结算结果")
        problems: list[str] = []
        outs, all_counts = {}, {}
        for f, mod, new_cols in files:
            d0 = pd.read_csv(io.StringIO(src[f]), dtype={"token_id": str})
            old_cols = list(d0.columns)
            d = mod.load(f)
            counts = {c: 0 for c in new_cols}
            d2 = fill(d, f.name, new_cols, _pm_from_csv(Path(a.pm_csv), f.name), qb, pm_live, counts)
            out_text = _text(d2, mod.COLS)
            n_changed = check_unchanged(f.name, src[f], out_text, old_cols, new_cols, problems)
            outs[f] = (out_text, d2, old_cols, n_changed)
            all_counts[f.name] = counts
        if not any(sum(c.values()) for c in all_counts.values()):
            print("没有要补的格子：已经迁移过，什么都不做。")
            return
        stamp = pd.Timestamp.now(tz=BJ).strftime("%Y%m%d_%H%M")
        # 自检
        for f, (out_text, d2, old_cols, n_changed) in outs.items():
            d_src = pd.read_csv(io.StringIO(src[f]), dtype={"token_id": str})
            d_out = pd.read_csv(io.StringIO(out_text), dtype={"token_id": str})
            print(f"{f.name}：{len(d_src)} 行 → {len(d_out)} 行；迁移前就有的 {len(old_cols)} 列变了 {n_changed} 格（应为 0）；"
                  f"补上：" + "，".join(f"{k} {v} 格" for k, v in all_counts[f.name].items()))
            st_src, st_out = d_src[d_src["status"] == "settled"], d_out[d_out["status"] == "settled"]
            pcol = "pnl" if f.name == "experimental.csv" else "pnl_cny"
            if f"{st_src[pcol].sum():.4f}" != f"{st_out[pcol].sum():.4f}":
                problems.append(f"{f.name}：已结算盈亏合计变了")
            rs1 = st_out[pd.to_numeric(st_out["ruleset"], errors="coerce") == 1]
            if f.name == "experimental.csv":
                inb = rs1[rs1["in_band"].astype(str).str.lower() == "true"]
                got = (len(inb), f"{inb['pnl'].sum():+.2f}")
                all_inb = st_out[st_out["in_band"].astype(str).str.lower() == "true"]
                print(f"  区间内已结算 {len(all_inb)} 注，合计 {all_inb['pnl'].sum():+.2f} 个单位；其中 ruleset 1：{got[0]} 注 {got[1]}"
                      f"（锚点 {ANCHOR_PAPER[0]} 注 {ANCHOR_PAPER[1]}）")
                if len(rs1) and got != ANCHOR_PAPER:
                    problems.append(f"ruleset 1 区间内的锚点变了：{got}")
            else:
                got = (len(rs1), f"{rs1['pnl_cny'].sum():+.0f}")
                print(f"  已结算 {len(st_out)} 注，盈亏 {st_out['pnl_cny'].sum():+.0f} 元（本金 {5000 + st_out['pnl_cny'].sum():.0f} 元）；"
                      f"其中 ruleset 1：{got[0]} 注 {got[1]} 元（锚点 {ANCHOR_SIM[0]} 注 {ANCHOR_SIM[1]} 元）")
                if len(rs1) and got != ANCHOR_SIM:
                    problems.append(f"模拟账户 ruleset 1 的锚点变了：{got}")
            mm = [(r["market"], r["win"], r["pm_payout"]) for _, r in st_out.iterrows()
                  if str(r["settle_src"]) == "oldb" and pm_mismatch(r["win"], r["push"], r["pm_payout"])]
            n_pm = int(st_out["pm_payout"].notna().sum())
            print(f"  pm_payout：已结算 {len(st_out)} 注里有 {n_pm} 注；和我们的 win 不一致 {len(mm)} 注（应为 0）"
                  + (f"：{mm[:3]}，请人工核对（不拦写入）" if mm else ""))
        if problems:
            print("\n自检没通过，不写文件：")
            for x in problems:
                print("  - " + x)
            sys.exit(1)
        if a.dry_run:
            print("\n自检全部通过（--dry-run：没有备份、没有写文件）。")
            return
        bdir = pdir / "backup"
        bdir.mkdir(parents=True, exist_ok=True)
        for f in outs:
            shutil.copy2(f, bdir / f"{f.name}.migrate2_{stamp}")
        print(f"已备份到 {bdir}/<文件名>.migrate2_{stamp}")
        for f, (out_text, _, _, _) in outs.items():
            atomic_write_text(f, out_text)
        print(f"\n自检全部通过，已写入 {'、'.join(str(f) for f in outs)}。")


if __name__ == "__main__":
    main()
