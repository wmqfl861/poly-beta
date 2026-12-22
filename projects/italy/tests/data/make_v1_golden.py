"""生成 v1 回归测试的基准结果：用“改动前”的代码（第一个参数给出它的目录）跑 tests/_scan_scenario.py 里的固定场景。

    python3 tests/data/make_v1_golden.py /tmp/calcio_orig

输出 tests/data/v1_scan_golden.csv（扫描结果）和 tests/data/v1_ledger_golden.csv（记进账本的行）。
2026-12-14 用改动前的代码生成一次；以后只在有意改变 v1 行为时才重新生成（那就不是 v1 了）。"""
import os
import sys
import tempfile
from pathlib import Path

os.environ["CALCIO_EDGE_NO_DOTENV"] = "1"
ORIG = sys.argv[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, ORIG)
sys.path.insert(1, str(HERE.parent))  # tests/_scan_scenario.py

import pandas as pd  # noqa: E402

import _scan_scenario as sc  # noqa: E402
from calcio_edge.data.history import add_proxy_xg, load_history  # noqa: E402
from calcio_edge.live import paper  # noqa: E402
from calcio_edge.live.scanner import LeagueRules, ScanConfig, scan  # noqa: E402
from calcio_edge.model.simulate import simulate_league, to_football_data  # noqa: E402

assert Path(sys.modules["calcio_edge"].__file__).resolve().is_relative_to(Path(ORIG).resolve()), "没有用到指定的旧代码"
from calcio_edge.backtest.real import FitParams  # noqa: E402


def history(tmp: Path) -> pd.DataFrame:
    """和 tests/conftest.py 的 history 夹具相同。"""
    for div, seed, base, pre in (("I1", 3, 0.12, "A"), ("I2", 4, 0.0, "B")):
        sim = simulate_league(n_teams=12, n_seasons=3, seed=seed, base=base, team_prefix=pre, start="2023-08-19")
        fd = to_football_data(sim, div, seed=seed)
        for s, code in enumerate(("2324", "2425", "2526")):
            txt = fd[sim.season.to_numpy() == s].to_csv(index=False)
            (tmp / f"{div}_{code}.csv").write_text("﻿" + txt + ",,,,\n", encoding="utf-8")
    return load_history(tmp)


def run(scan_fn, cfg_cls, rules_cls, fit_cls, hist) -> tuple[pd.DataFrame, list]:
    df, _ = add_proxy_xg(hist)
    now = hist.date.max() + pd.Timedelta(days=1)
    rules = {"serie_a": rules_cls(edge_min=0.04, max_per_market=0.03, max_per_match=0.06, allow_taker=True),
             "serie_b": rules_cls(edge_min=0.04, max_per_market=0.015, max_per_match=0.03, allow_taker=True)}
    fit = fit_cls(60.0, 0.7, 1.2, 45.0, 0.8, True, {"serie_a": 0.3, "serie_b": 0.2})
    outs, runs = [], []
    for variant in ("selective", "anytime", "loose"):
        for news in (False, True):
            cfg = cfg_cls(rules=rules, **sc.cfg_kwargs(variant))
            sig = scan_fn(df, sc.events(now), sc.book_fn, None, cfg, fit, now=now, adjust=sc.adjust() if news else None)
            runs.append((f"{variant}{'+news' if news else ''}", sig))
            outs.append(sig.assign(场景=f"{variant}{'+news' if news else ''}"))
    return pd.concat(outs, ignore_index=True), runs


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as d:
        hist = history(Path(d))
        allsig, runs = run(scan, ScanConfig, LeagueRules, FitParams, hist)
        led = Path(d) / "led.csv"
        for name, sig in runs:
            paper.record(sig, led, "规则·" + name)
            paper.record(sig, led, "规则·" + name)  # 第二次全部是重复，应当跳过
        allsig.to_csv(HERE / "v1_scan_golden.csv", index=False)
        pd.read_csv(led, dtype=str).to_csv(HERE / "v1_ledger_golden.csv", index=False)
    print(f"扫描 {len(allsig)} 行（动作分布 {allsig['动作'].value_counts().to_dict()}），账本 {len(pd.read_csv(HERE / 'v1_ledger_golden.csv'))} 行")
