"""v1 回归：改动后的代码在默认设置（ScanConfig 新参数取默认值、RULE_GEN = "v1"）下，
扫描结果和记进账本的行跟 2026-12-14 改动前的代码逐行相同（数字只容许舍入误差）（基准文件由 tests/data/make_v1_golden.py 用旧代码生成）。"""
from io import StringIO
from pathlib import Path

import pandas as pd

import _scan_scenario as sc
from calcio_edge.backtest.real import FitParams
from calcio_edge.data.history import add_proxy_xg
from calcio_edge.live import paper
from calcio_edge.live.scanner import LeagueRules, ScanConfig, scan

DATA = Path(__file__).resolve().parent / "data"
# 指数、对数和矩阵运算在不同型号的 CPU 上末尾几位不一样：GitHub 的机器换了一台就差到 2e-13，
# 换 OpenBLAS 内核差到 1.4e-8（金额）。真改了算法，差的会比这大得多。
ROUNDING = 1e-7


def _run(history):
    df, _ = add_proxy_xg(history)
    now = history.date.max() + pd.Timedelta(days=1)
    rules = {"serie_a": LeagueRules(edge_min=0.04, max_per_market=0.03, max_per_match=0.06, allow_taker=True),
             "serie_b": LeagueRules(edge_min=0.04, max_per_market=0.015, max_per_match=0.03, allow_taker=True)}
    fit = FitParams(60.0, 0.7, 1.2, 45.0, 0.8, True, {"serie_a": 0.3, "serie_b": 0.2})
    outs, runs = [], []
    for variant in ("selective", "anytime", "loose"):
        for news in (False, True):
            cfg = ScanConfig(rules=rules, **sc.cfg_kwargs(variant))
            sig = scan(df, sc.events(now), sc.book_fn, None, cfg, fit, now=now, adjust=sc.adjust() if news else None)
            name = f"{variant}{'+news' if news else ''}"
            runs.append((name, sig))
            outs.append(sig.assign(场景=name))
    return pd.concat(outs, ignore_index=True), runs


def test_scan_output_identical_to_v1(history):
    allsig, _ = _run(history)
    golden = (DATA / "v1_scan_golden.csv").read_text("utf-8")
    cols = pd.read_csv(StringIO(golden), nrows=0).columns.tolist()
    # 新加的列（买一数量、报价来源、备注）只在最后；旧列文字逐字相同，数字相对误差 ROUNDING 以内
    assert list(allsig.columns[: len(cols) - 1]) == cols[:-1]
    new = pd.read_csv(StringIO(allsig[cols].to_csv(index=False)), dtype=str, keep_default_na=False)
    old = pd.read_csv(StringIO(golden), dtype=str, keep_default_na=False)
    assert len(new) == len(old)
    for c in cols:
        differ = new[c] != old[c]
        x, y = (pd.to_numeric(d.loc[differ, c], errors="coerce") for d in (new, old))
        assert ((x - y).abs() <= ROUNDING * y.abs().clip(lower=1.0)).all(), c


def test_ledger_rows_identical_to_v1(history, tmp_path):
    _, runs = _run(history)
    led = tmp_path / "led.csv"
    for name, sig in runs:
        paper.record(sig, led, "规则·" + name)
        assert paper.record(sig, led, "规则·" + name)[0] == 0  # 第二次全部是重复
    golden = pd.read_csv(DATA / "v1_ledger_golden.csv", dtype=str)
    new = pd.read_csv(led, dtype=str)
    assert list(new.columns[: len(golden.columns)]) == list(golden.columns)  # 新列（结算口径、uid、买一数量、撤单时间）在最后
    assert len(new) == len(golden)
    # 文字列逐字相同；数字列相对误差 ROUNDING 以内：旧代码读账本用 pandas 默认的快速浮点解析（会差 1 个 ulp），
    # 每次写回都把旧行的数字改动最后一位，基准文件里带着这个误差；新代码按 round_trip 读，数字逐位保留
    for c in golden.columns:
        if c in paper.TEXT_COLS:
            assert new[c].fillna("").tolist() == golden[c].fillna("").tolist(), c
        else:
            a, b = pd.to_numeric(new[c]), pd.to_numeric(golden[c])
            close = (a - b).abs() <= ROUNDING * b.abs().clip(lower=1.0)
            assert (close | (a.isna() & b.isna())).all(), c
    assert new["uid"].notna().all() and new["uid"].is_unique
