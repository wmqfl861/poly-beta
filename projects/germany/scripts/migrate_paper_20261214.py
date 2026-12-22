"""一次性迁移（审核方案 4.4，第一批）：给 data/paper 下的纸面记录和模拟账户补上新列，旧行能补的历史信息补上。可以重复运行。

    python3 scripts/migrate_paper_20261214.py                 # 对真实文件执行
    python3 scripts/migrate_paper_20261214.py --paper-dir /tmp/副本/paper --dry-run    # 只检查、不写

做的事：
1. ruleset 列已有非空值（已经迁移过）就直接退出。
2. 把两个 CSV 复制到 <paper-dir>/backup/<文件名>.migrate_<北京时间>（滚动备份不会清理这种文件名）。
3. 填新列：
   experimental.csv：scan_time = recorded_at；entry_bid = 记录那次扫描的报价表里同一 token 的 best_bid
   （报价表按 recorded_at 的北京时间定位：12-11 01:30 → 20261211_0130、12-11 20:00 → 20261211_2000）；
   close_bid / close_ask / close_hrs = last_*（双边、价差 ≤ 0.10 时才抄，否则空）；model_kind = glm；ruleset = 1；ref_book、inputs 留空。
   sim_trades.csv：scan_time = placed_at；model_kind = glm；ruleset = 1；ref_book、inputs 留空
   （报价表 20261213_1916 只用来核对卖一和模型概率）。
4. clv 按 F1 的新规则：没有有效收盘报价的改成空（预期只有第 3、17 行，都在区间外）；其余保留原值，一格不动。
5. 自检，任何一条不满足就不写文件：行数仍是 18 和 4；迁移前就有的列，除上面那两格外逐格相等（按写出的文本比）；
   区间内 9 注合计 +5.84 个单位、平均 CLV −8.2%；模拟账户已结算盈亏 −103 元；报价表里的卖一和模型概率与记录一致。
6. 原子写（先写临时文件再替换），全程持有文件锁。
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

BJ = "Asia/Shanghai"
EXPECT_ROWS = {"experimental.csv": 18, "sim_trades.csv": 4}
EXPECT_BLANK_CLV = [3, 17]
EXPECT_QUOTE_FILES = {"experimental.csv": {"20261211_0130": 6, "20261211_2000": 12}, "sim_trades.csv": {"20261213_1916": 4}}


def _text(df: pd.DataFrame, cols: list[str]) -> str:
    buf = io.StringIO()
    df[cols].to_csv(buf, index=False, float_format="%.4f")
    return buf.getvalue()


def _cells(text: str) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)


def _tag(ts) -> str:
    t = pd.Timestamp(ts)
    t = t.tz_localize("UTC") if t.tzinfo is None else t
    return t.tz_convert(BJ).strftime("%Y%m%d_%H%M")


def _quotes_for(d: pd.DataFrame, time_col: str, reports: Path, name: str, problems: list[str]) -> pd.DataFrame:
    """每行按记录时间找到那次扫描的报价表，取同一 token 的 best_bid / best_ask / q_model。"""
    tags = d[time_col].map(_tag)
    want = EXPECT_QUOTE_FILES[name]
    got = tags.value_counts().to_dict()
    if got != want:
        problems.append(f"{name}：按记录时间找到的报价表 {got}，和方案核对过的 {want} 不一致")
    rows = []
    for i, r in d.iterrows():
        f = reports / f"{tags[i]}_all_quotes.csv"
        if not f.exists():
            problems.append(f"{name} 第 {i} 行：找不到报价表 {f.name}")
            rows.append({"best_bid": np.nan, "best_ask": np.nan, "q_model": np.nan})
            continue
        q = pd.read_csv(f, dtype={"token_id": str})
        m = q[q["token_id"] == str(r["token_id"])]
        if len(m) != 1:
            problems.append(f"{name} 第 {i} 行：报价表 {f.name} 里 token 出现 {len(m)} 次")
            rows.append({"best_bid": np.nan, "best_ask": np.nan, "q_model": np.nan})
            continue
        rows.append(m.iloc[0][["best_bid", "best_ask", "q_model"]].to_dict())
    return pd.DataFrame(rows, index=d.index)


def migrate_paper(src_text: str, reports: Path, problems: list[str]) -> tuple[pd.DataFrame, dict]:
    d = pd.read_csv(io.StringIO(src_text), dtype={"token_id": str})
    old_cols = list(d.columns)
    for c in paper.COLS:
        if c not in d.columns:
            d[c] = np.nan
    d = d[paper.COLS].copy()
    d["scan_time"] = d["recorded_at"]
    qt = _quotes_for(d, "recorded_at", reports, "experimental.csv", problems)
    bad = ~(np.isclose(qt["best_ask"].astype(float), d["best_ask"].astype(float), atol=5e-5)
            & np.isclose(qt["q_model"].astype(float), d["q_model"].astype(float), atol=5e-5))
    if bad.any():
        problems.append(f"experimental.csv：报价表里的卖一 / 模型概率和记录对不上的行 {list(d.index[bad])}")
    d["entry_bid"] = qt["best_bid"].astype(float)
    valid = [paper._valid_quote(b, a) for b, a in zip(d["last_bid"], d["last_ask"])]
    for c_new, c_old in (("close_bid", "last_bid"), ("close_ask", "last_ask"), ("close_hrs", "last_hrs")):
        d[c_new] = [v if ok else np.nan for v, ok in zip(d[c_old], valid)]
    d["model_kind"] = "glm"
    d["ruleset"] = 1
    # clv：没有有效收盘报价的改成空；有的保留原值（重算只用来核对，不写回，免得第 4 位小数变动）
    blank = []
    for i, r in d[d["status"] == "settled"].iterrows():
        q = paper.close_quote(r)
        if q is None:
            if not pd.isna(r["clv"]):
                blank.append(i)
            d.loc[i, "clv"] = np.nan
        elif not pd.isna(r["clv"]) and abs((q[0] + q[1]) / 2 / float(r["cost"]) - 1 - float(r["clv"])) > 6e-4:
            problems.append(f"experimental.csv 第 {i} 行：按收盘报价重算的 CLV 和原值差得太多")
    return d, {"old_cols": old_cols, "blank_clv": blank}


def migrate_sim(src_text: str, reports: Path, problems: list[str]) -> tuple[pd.DataFrame, dict]:
    d = pd.read_csv(io.StringIO(src_text), dtype={"token_id": str})
    old_cols = list(d.columns)
    for c in sim.COLS:
        if c not in d.columns:
            d[c] = np.nan
    d = d[sim.COLS].copy()
    d["scan_time"] = d["placed_at"]
    qt = _quotes_for(d, "placed_at", reports, "sim_trades.csv", problems)
    bad = ~(np.isclose(qt["best_ask"].astype(float), d["best_ask"].astype(float), atol=5e-5)
            & np.isclose(qt["q_model"].astype(float), d["q_model"].astype(float), atol=5e-5))
    if bad.any():
        problems.append(f"sim_trades.csv：报价表里的卖一 / 模型概率和记录对不上的行 {list(d.index[bad])}")
    d["model_kind"] = "glm"
    d["ruleset"] = 1
    return d, {"old_cols": old_cols}


def check_unchanged(name: str, src_text: str, out_text: str, old_cols: list[str], allowed: set, problems: list[str]) -> int:
    a, b = _cells(src_text), _cells(out_text)
    if len(a) != len(b):
        problems.append(f"{name}：行数 {len(a)} → {len(b)}")
        return -1
    changed = [(i, c, a.at[i, c], b.at[i, c]) for c in old_cols for i in a.index if a.at[i, c] != b.at[i, c]]
    unexpected = [x for x in changed if (x[0], x[1]) not in allowed]
    if unexpected:
        problems.append(f"{name}：迁移前就有的列有 {len(unexpected)} 格变了，例如 {unexpected[:3]}")
    return len(changed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper-dir", default=str(ROOT / "data/paper"))
    ap.add_argument("--reports", default=str(ROOT / "reports"))
    ap.add_argument("--dry-run", action="store_true", help="只做迁移和自检，不备份、不写文件")
    a = ap.parse_args()
    pdir, reports = Path(a.paper_dir), Path(a.reports)
    pp, sp = pdir / "experimental.csv", pdir / "sim_trades.csv"
    with file_lock(pp), file_lock(sp):
        src_p, src_s = pp.read_text(encoding="utf-8"), sp.read_text(encoding="utf-8")
        head_p = pd.read_csv(io.StringIO(src_p), dtype=str, keep_default_na=False)
        if "ruleset" in head_p.columns and (head_p["ruleset"] != "").any():
            print("ruleset 列已有值：已经迁移过，什么都不做。")
            return
        stamp = pd.Timestamp.now(tz=BJ).strftime("%Y%m%d_%H%M")
        if not a.dry_run:
            bdir = pdir / "backup"
            bdir.mkdir(parents=True, exist_ok=True)
            for f in (pp, sp):
                shutil.copy2(f, bdir / f"{f.name}.migrate_{stamp}")
            print(f"已备份到 {bdir}/<文件名>.migrate_{stamp}")
        problems: list[str] = []
        dp, info_p = migrate_paper(src_p, reports, problems)
        ds, info_s = migrate_sim(src_s, reports, problems)
        out_p, out_s = _text(dp, paper.COLS), _text(ds, sim.COLS)
        # 自检
        n_p, n_s = len(dp), len(ds)
        print(f"行数：纸面记录 {n_p}（应为 {EXPECT_ROWS['experimental.csv']}），模拟账户 {n_s}（应为 {EXPECT_ROWS['sim_trades.csv']}）")
        if (n_p, n_s) != (EXPECT_ROWS["experimental.csv"], EXPECT_ROWS["sim_trades.csv"]):
            problems.append("行数不对")
        if sorted(info_p["blank_clv"]) != EXPECT_BLANK_CLV:
            problems.append(f"clv 变成空的行是 {info_p['blank_clv']}，方案预期 {EXPECT_BLANK_CLV}")
        allowed = {(i, "clv") for i in EXPECT_BLANK_CLV}
        ch_p = check_unchanged("experimental.csv", src_p, out_p, info_p["old_cols"], allowed, problems)
        ch_s = check_unchanged("sim_trades.csv", src_s, out_s, info_s["old_cols"], set(), problems)
        print(f"迁移前就有的列：纸面记录 {len(info_p['old_cols'])} 列中变了 {ch_p} 格（只允许第 3、17 行的 clv），"
              f"模拟账户 {len(info_s['old_cols'])} 列中变了 {ch_s} 格")
        re_p = _cells(out_p)
        dp2 = pd.read_csv(io.StringIO(out_p), dtype={"token_id": str})
        inb = dp2["in_band"].astype(str).str.lower() == "true"
        s_in = dp2[inb & (dp2["status"] == "settled")]
        tot, clv = float(s_in["pnl"].sum()), float(s_in["clv"].mean())
        gross = paper.clv_table(s_in)["clv_gross"].mean()
        print(f"区间内：{len(s_in)} 注，合计 {tot:+.2f} 个单位，平均 CLV {clv:+.1%}（毛 CLV {gross:+.1%}）")
        if (len(s_in), f"{tot:+.2f}", f"{clv * 100:+.1f}") != (9, "+5.84", "-8.2"):
            problems.append("区间内 9 注的合计或平均 CLV 变了")
        s_out = dp2[~inb & (dp2["status"] == "settled")]
        print(f"区间外：{len(s_out)} 注，合计 {float(s_out['pnl'].sum()):+.2f} 个单位，"
              f"平均 CLV {float(s_out['clv'].mean()):+.1%}（有效收盘价 {int(s_out['clv'].notna().sum())} 注）")
        ds2 = pd.read_csv(io.StringIO(out_s), dtype={"token_id": str})
        pnl_s = float(ds2.loc[ds2["status"] == "settled", "pnl_cny"].sum())
        print(f"模拟账户：已结算 {int((ds2['status'] == 'settled').sum())} 注，盈亏 {pnl_s:+.0f} 元，本金 {5000 + pnl_s:.0f} 元")
        if f"{pnl_s:+.0f}" != "-103":
            problems.append("模拟账户已结算盈亏不是 −103 元")
        print(f"新列：entry_bid 补上 {int(dp2['entry_bid'].notna().sum())} / {n_p} 行，close_* 补上 "
              f"{int(dp2['close_bid'].notna().sum())} 行，ruleset {sorted(set(re_p['ruleset']))}，model_kind {sorted(set(re_p['model_kind']))}")
        if problems:
            print("\n自检没通过，不写文件：")
            for x in problems:
                print("  - " + x)
            sys.exit(1)
        if a.dry_run:
            print("\n自检全部通过（--dry-run：没有写文件）。")
            return
        atomic_write_text(pp, out_p)
        atomic_write_text(sp, out_s)
        print(f"\n自检全部通过，已写入 {pp} 和 {sp}。")


if __name__ == "__main__":
    main()
